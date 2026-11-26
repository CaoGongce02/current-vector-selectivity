"""Runtime-only tokenizer/render identity audit; contains no model forward call."""
from __future__ import annotations
import hashlib
from typing import Any,Mapping
MAX_PROMPT_TOKENS=512
def _sha(value:object)->str:return hashlib.sha256(str(value).encode('utf-8')).hexdigest()
def _template_sha(bundle:Any)->str:
 value=getattr(bundle.tokenizer,'chat_template',None)
 if not isinstance(value,str) or not value:raise RuntimeError('missing tokenizer chat template')
 return hashlib.sha256(value.encode('utf-8')).hexdigest()
def audit_sender_prompt(bundle:Any,messages:list[dict[str,str]],latent:Any)->dict[str,object]:
 rendered,ids=latent.render_native_chat(bundle,messages,MAX_PROMPT_TOKENS)
 a=latent.candidate_continuation_ids(bundle,rendered,ids,'A');b=latent.candidate_continuation_ids(bundle,rendered,ids,'B')
 if len(ids)>MAX_PROMPT_TOKENS or a==b:raise RuntimeError('sender truncation/overlimit or A/B token collision')
 return {'model':bundle.name,'chat_template_sha256':_template_sha(bundle),'rendered_prompt_sha256':hashlib.sha256(rendered.encode('utf-8')).hexdigest(),'prompt_token_ids_sha256':_sha(ids),'prompt_token_count':len(ids),'answer_A_token_ids_sha256':_sha(a),'answer_B_token_ids_sha256':_sha(b),'AB_distinct':True,'truncation':False}
def audit_receiver_prompt(bundle:Any,messages:list[dict[str,str]],latent:Any)->dict[str,object]:
 rendered,ids=latent.render_native_chat(bundle,messages,MAX_PROMPT_TOKENS);a=latent.candidate_continuation_ids(bundle,rendered,ids,'A');b=latent.candidate_continuation_ids(bundle,rendered,ids,'B')
 if len(ids)>MAX_PROMPT_TOKENS or a==b:raise RuntimeError('receiver truncation/overlimit or A/B token collision')
 return {'model':bundle.name,'chat_template_sha256':_template_sha(bundle),'rendered_prompt_sha256':hashlib.sha256(rendered.encode('utf-8')).hexdigest(),'prompt_token_ids_sha256':_sha(ids),'prompt_token_count':len(ids),'answer_A_token_ids_sha256':_sha(a),'answer_B_token_ids_sha256':_sha(b),'AB_distinct':True,'truncation':False}
def verify_stage2_model_identity(stage1:Mapping[str,object],stage2:Mapping[str,object])->None:
 for key in ('model','chat_template_sha256','answer_A_token_ids_sha256','answer_B_token_ids_sha256'):
  if stage1.get(key)!=stage2.get(key):raise RuntimeError('stage2 tokenizer identity drift: '+key)
