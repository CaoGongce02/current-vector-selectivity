"""Private XStoryCloze-native prompt construction and unbatched A/B scoring."""
from __future__ import annotations
import hashlib
from typing import Any, Mapping
import numpy as np

SENDER_TEMPLATE = "Read the story context and the proposed ending.\n\nContext:\n{context}\n\nProposed ending:\n{ending}"
RECEIVER_TEMPLATE = "Read the story context and choose the ending that best completes it.\n\nContext:\n{context}\n\nA. {candidate_A}\n\nB. {candidate_B}\n\nAnswer with exactly A or B."
RENDERER_VERSION = "xsc96_native_ab_renderer_v1_2"

def require(ok:bool,message:str)->None:
 if not ok: raise RuntimeError(message)
def template_sha256()->str:
 return hashlib.sha256((RENDERER_VERSION+'\n'+SENDER_TEMPLATE+'\n'+RECEIVER_TEMPLATE).encode('utf-8')).hexdigest()
def sender_variant_messages(context:str,ending:str)->list[dict[str,str]]:
 require(bool(context.strip()) and bool(ending.strip()),'empty sender context or ending')
 return [{'role':'user','content':SENDER_TEMPLATE.format(context=context,ending=ending)}]
def receiver_messages(context:str,candidate_A:str,candidate_B:str)->list[dict[str,str]]:
 require(bool(context.strip()) and bool(candidate_A.strip()) and bool(candidate_B.strip()),'empty receiver field')
 require(candidate_A!=candidate_B,'candidate strings must differ')
 return [{'role':'user','content':RECEIVER_TEMPLATE.format(context=context,candidate_A=candidate_A,candidate_B=candidate_B)}]
def presented_pair(context:str,candidate_a:str,candidate_b:str,gold_index:int,swapped:bool)->dict[str,Any]:
 require(gold_index in (0,1),'bad official gold index')
 if swapped: candidate_a,candidate_b,gold_index=candidate_b,candidate_a,1-gold_index
 return {'messages':receiver_messages(context,candidate_a,candidate_b),'candidate_A':candidate_a,'candidate_B':candidate_b,'gold_display_label':'A' if gold_index==0 else 'B','presentation_id':'swapped_ba' if swapped else 'canonical_ab'}
def score_native_ab_unbatched(bundle:Any,messages:list[dict[str,str]],patch:np.ndarray,hook_layer_1based:int,max_prompt_tokens:int,latent:Any)->tuple[dict[str,float],dict[str,Any]]:
 """Exactly one model.forward per A/B sequence; force hook also for exact_zero."""
 import torch
 rendered,prompt_ids=latent.render_native_chat(bundle,messages,max_prompt_tokens)
 candidate_ids=[latent.candidate_continuation_ids(bundle,rendered,prompt_ids,label) for label in ('A','B')]
 require(candidate_ids[0]!=candidate_ids[1],'A/B answer token sequences collide')
 direction=torch.as_tensor(np.asarray(patch,dtype=np.float32),dtype=torch.float32,device='cuda:0');require(direction.ndim==1,'patch width invalid')
 scores={};fires={};changes={}
 for label,ids in zip(('A','B'),candidate_ids):
  full=prompt_ids+list(ids);input_ids=torch.tensor([full],dtype=torch.long,device='cuda:0');mask=torch.ones_like(input_ids);fire=[0];delta=[0.0]
  def hook(_m:Any,_i:Any,out:Any)->Any:
   hidden=out[0] if isinstance(out,tuple) else out;require(hidden.shape[-1]==direction.shape[0],'patch width mismatch');fire[0]+=1
   edited=hidden.clone();before=edited[:,len(prompt_ids)-1,:].clone();edited[:,len(prompt_ids)-1,:]+=direction.to(dtype=edited.dtype);delta[0]=float(torch.max(torch.abs(edited[:,len(prompt_ids)-1,:]-before)).item())
   return (edited,*out[1:]) if isinstance(out,tuple) else edited
  handle=bundle.layers[hook_layer_1based-1].register_forward_hook(hook)
  try:
   with torch.inference_mode(): logits=bundle.model(input_ids=input_ids,attention_mask=mask,use_cache=False,return_dict=True).logits.float()
  finally: handle.remove()
  require(fire[0]==1,'hook must fire exactly once');require(torch.isfinite(logits).all().item(),'nonfinite logits')
  logp=torch.log_softmax(logits,dim=-1);values=[logp[0,len(prompt_ids)+i-1,int(tok)] for i,tok in enumerate(ids)];scores[label]=float(torch.stack(values).mean().item());fires[label]=fire[0];changes[label]=delta[0]
 return scores,{'rendered_prompt_sha256':hashlib.sha256(rendered.encode('utf-8')).hexdigest(),'prompt_token_ids_sha256':hashlib.sha256(bytes(str(prompt_ids),'utf-8')).hexdigest(),'candidate_token_ids_sha256':{k:hashlib.sha256(bytes(str(v),'utf-8')).hexdigest() for k,v in zip(('A','B'),candidate_ids)},'prompt_token_count':len(prompt_ids),'hook_fire_count':fires,'hook_activation_change':changes,'physical_model_forwards':2,'renderer_template_sha256':template_sha256()}
