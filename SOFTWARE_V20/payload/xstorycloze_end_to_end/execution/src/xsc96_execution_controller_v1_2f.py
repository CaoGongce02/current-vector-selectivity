"""Hash-gated two-stage XStoryCloze execution controller.

No model is imported or called on module import.  The controller is invoked
only by the literal-lease wrapper; it opens only the stage allowlisted JSONL
files after the hash-only payload verifier has passed.
"""
from __future__ import annotations
import hashlib, importlib.util, json, math, os, sys, time
from pathlib import Path
from typing import Any, Callable, Mapping
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from xsc96_alignment_adapter_v1_2 import fit_cohort, formation_target_norm, load_bound_sources, map_complete_direction, require
from xsc96_renderer_scorer_v1_2 import presented_pair, score_native_ab_unbatched, sender_variant_messages
from runtime_tokenizer_audit_v1_2 import audit_receiver_prompt, audit_sender_prompt, verify_stage2_model_identity

SEED=2026080303; MAX_PROMPT_TOKENS=512; PATCH_FRACTION=.5
MODELS=("gemma_3_12b_it","llama_3_2_3b_instruct","qwen3_8b","deepseek_r1_distill_qwen_7b","qwen3_14b")
COHORTS={"HET-3":("gemma_3_12b_it","llama_3_2_3b_instruct","qwen3_8b"),"Qwen-aligned":("deepseek_r1_distill_qwen_7b","qwen3_14b","qwen3_8b")}
ARMS=("exact_zero","generic_only","current","matched_donor")

def sha(path:Path)->str:
 h=hashlib.sha256()
 with path.open('rb') as f:
  for b in iter(lambda:f.read(1<<20),b''):h.update(b)
 return h.hexdigest()
def canonical(value:Any)->str:return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),ensure_ascii=False).encode()).hexdigest()
def read_json(path:Path)->Any:return json.loads(path.read_text(encoding='utf-8-sig'))
def read_jsonl(path:Path)->list[dict[str,Any]]:return [json.loads(x) for x in path.read_text(encoding='utf-8-sig').splitlines() if x.strip()]
def write_json_new(path:Path,value:Any)->None:
 path.parent.mkdir(parents=True,exist_ok=True)
 with path.open('x',encoding='utf-8',newline='\n') as f:json.dump(value,f,indent=2,sort_keys=True);f.write('\n')
def write_jsonl_new(path:Path,values:list[Mapping[str,Any]])->None:
 path.parent.mkdir(parents=True,exist_ok=True)
 with path.open('x',encoding='utf-8',newline='\n') as f:
  for value in values:f.write(json.dumps(value,sort_keys=True,separators=(',',':'))+'\n')
def event(log:Path,kind:str,**details:Any)->None:
 log.parent.mkdir(parents=True,exist_ok=True)
 with log.open('a',encoding='utf-8',newline='\n') as f:f.write(json.dumps({'utc_unix':time.time(),'event':kind,**details},sort_keys=True)+'\n')
def context(row:Mapping[str,Any])->str:
 x=row.get('context');require(isinstance(x,list) and len(x)==4 and all(isinstance(v,str) and v for v in x),'payload context invalid');return '\n'.join(x)
def candidates(row:Mapping[str,Any])->tuple[str,str,int]:
 require(isinstance(row.get('candidate1'),str) and isinstance(row.get('candidate2'),str),'payload candidate invalid')
 answer=int(row.get('official_answer'));require(answer in (1,2),'official label invalid')
 display=row.get('display');require(isinstance(display,Mapping),'display missing')
 order=display.get('display_candidate_order'); presented_one_based=int(display.get('presented_gold_index'))
 require(order in ([1,2],[2,1]) and presented_one_based in (1,2),'display metadata invalid')
 gold=presented_one_based-1
 pair=(str(row['candidate1']),str(row['candidate2'])) if order==[1,2] else (str(row['candidate2']),str(row['candidate1']))
 require(presented_one_based==(answer if order==[1,2] else 3-answer),'official/display sign mismatch');return pair[0],pair[1],gold
def sender_messages(row:Mapping[str,Any])->tuple[list[dict[str,str]],list[dict[str,str]]]:
 a,b,_=candidates(row);return sender_variant_messages(context(row),a),sender_variant_messages(context(row),b)
def receiver(row:Mapping[str,Any],swapped:bool)->dict[str,Any]:
 a,b,g=candidates(row);return presented_pair(context(row),a,b,g,swapped)
def oriented(delta:np.ndarray,gold:int)->np.ndarray:return np.asarray(delta,dtype=np.float32)*(1. if gold==1 else -1.)
def normed(direction:np.ndarray,target:float)->tuple[np.ndarray,float,float,float]:
 raw=float(np.linalg.norm(direction));require(math.isfinite(raw) and raw>1e-12,'mapped direction invalid')
 scale=float(target/raw);complete=np.asarray(direction,dtype=np.float32)*scale;patch=complete*PATCH_FRACTION
 return patch,raw,scale,float(np.linalg.norm(patch))
def mapped_with_decoder_audit(odd:Any,state:Mapping[str,Any],sender:str,receiver_model:str,values:np.ndarray,target:float)->tuple[np.ndarray,float,float]:
 """Exact odd decoder result plus its scientifically relevant first rescale."""
 latent=odd.encode_view_odd(state,f'T2__{sender}',np.asarray(values,dtype=np.float64))
 positive=odd.decode_view_odd(state,f'T2__{receiver_model}',latent);negative=odd.decode_view_odd(state,f'T2__{receiver_model}',-latent)
 raw=(.5*(positive.astype(np.float64)-negative.astype(np.float64))).astype(np.float32);raw_norm=float(np.linalg.norm(raw));require(raw_norm>1e-12 and math.isfinite(raw_norm),'odd decoder direction collapsed')
 first_scale=float(target/raw_norm);complete=(raw*first_scale).astype(np.float32);require(abs(float(np.linalg.norm(complete))-float(target))<=1e-5*max(1.,float(target)),'first odd rescale target-norm drift')
 expected=map_complete_direction(odd,state,sender,receiver_model,values,target);require(complete.shape[0]==1 and expected.shape[0]==1 and np.allclose(complete[0],expected[0],rtol=1e-6,atol=1e-6),'odd API/vector drift')
 return np.asarray(complete[0],dtype=np.float32),raw_norm,first_scale
def complete_audit(direction:np.ndarray,target:float)->tuple[np.ndarray,float,float]:
 raw=float(np.linalg.norm(direction));require(raw>1e-12 and math.isfinite(raw),'generic direction collapsed');scale=float(target/raw);complete=np.asarray(direction,dtype=np.float32)*scale;require(abs(float(np.linalg.norm(complete))-float(target))<=1e-5*max(1.,float(target)),'generic target-norm drift');return complete,raw,scale
def inject_complete(complete:np.ndarray,target:float,raw:float,scale:float)->tuple[np.ndarray,float,float,float,float]:
 complete=np.asarray(complete,dtype=np.float32);require(complete.ndim==1,'complete direction must be one-dimensional');complete_norm=float(np.linalg.norm(complete));require(abs(complete_norm-float(target))<=1e-5*max(1.,float(target)),'complete norm identity failed');patch=complete*PATCH_FRACTION;injected=float(np.linalg.norm(patch));require(patch.ndim==1 and abs(injected-PATCH_FRACTION*float(target))<=1e-5*max(1.,float(target)),'injected patch norm identity failed');return patch,raw,scale,complete_norm,injected
def require_patch_shape(patch:np.ndarray,hidden_size:int)->None:
 require(np.asarray(patch).ndim==1 and int(np.asarray(patch).shape[0])==int(hidden_size),'patch must be one-dimensional with receiver hidden size')
def arm_record(scores:Mapping[str,float],audit:Mapping[str,Any],gold:str,raw:float,scale:float,final:float,injected:float=0.)->dict[str,Any]:
 margin=float(scores[gold]-scores['B' if gold=='A' else 'A']);require(math.isfinite(margin),'nonfinite native margin')
 fires=audit['hook_fire_count'];require(all(int(v)==1 for v in fires.values()),'candidate hook count drift')
 return {'gold_candidate_margin':margin,'correct':bool(margin>0),'decided':True,'raw_norm':raw,'rescale_factor':scale,'final_norm':final,'injected_patch_norm':injected,'complete_direction_norm':final,'patch_fraction':PATCH_FRACTION,'hook_fire_count':1,'hook_fire_count_by_candidate':fires,'hook_activation_change':audit['hook_activation_change'],'prompt_token_sha256':audit['prompt_token_ids_sha256'],'candidate_token_sha256':audit['candidate_token_ids_sha256'],'physical_model_forwards':int(audit['physical_model_forwards'])}
def import_runtime(runtime_root:Path)->tuple[Any,Any]:
 # runtime_root is the historical iicp directory; its parent makes `iicp` importable.
 require((runtime_root/'latent_channel.py').is_file() and (runtime_root/'anchor_free_depth_delta.py').is_file(),'runtime source root invalid')
 sys.path.insert(0,str(runtime_root.parent))
 import iicp.latent_channel as latent
 spec=importlib.util.spec_from_file_location('xsc96_anchor_runtime',runtime_root/'anchor_free_depth_delta.py');require(spec and spec.loader,'anchor import unavailable')
 anchor=importlib.util.module_from_spec(spec);spec.loader.exec_module(anchor);return latent,anchor
def layer_cfg(config:Mapping[str,Any],model:str)->tuple[int,int]:
 x=config['models'][model];return int(x['T1']),int(x['T2'])
def extract_pair(anchor:Any,bundle:Any,row:Mapping[str,Any],config:Mapping[str,Any])->tuple[np.ndarray,np.ndarray,dict[str,Any],dict[str,Any]]:
 e,l=layer_cfg(config,bundle.name);m1,m2=sender_messages(row)
 a1,a2,aa=anchor.extract_depth_pair_chat(bundle,m1,ell_e_1based=e,ell_l_1based=l,max_tokens=MAX_PROMPT_TOKENS)
 b1,b2,bb=anchor.extract_depth_pair_chat(bundle,m2,ell_e_1based=e,ell_l_1based=l,max_tokens=MAX_PROMPT_TOKENS)
 return b1-a1,b2-a2,aa,bb
def save_npz_new(path:Path,values:Mapping[str,np.ndarray])->None:
 require(not path.exists(),'no-clobber state path exists');path.parent.mkdir(parents=True,exist_ok=True);np.savez(path,**values)
def load_npz(path:Path)->dict[str,np.ndarray]:
 require(path.is_file(),'state archive missing');x=np.load(path,allow_pickle=False);return {k:np.asarray(x[k]) for k in x.files}
def path_id(cohort:str,sender:str,receiver_model:str)->str:return f'{cohort}|{sender}|{receiver_model}'
def frozen_path_set()->set[str]:return {path_id(cohort,sender,receiver_model) for cohort,models in COHORTS.items() for sender in models for receiver_model in models if sender!=receiver_model}
def selected_dev(rows:list[Mapping[str,Any]],key:str)->Mapping[str,Any]:return min(rows,key=lambda r:hashlib.sha256((key+'|'+str(r['story_id'])).encode()).hexdigest())
def require_payload_rows(rows:list[Mapping[str,Any]],count:int,role:str)->None:
 require(len(rows)==count and len({str(x.get('story_id')) for x in rows})==count,f'{role} count/identity failure')
 for row in rows:candidates(row);context(row)

def stage1(args:Any)->dict[str,Any]:
 config=read_json(Path(args.config)); formation=read_jsonl(Path(args.export_root)/'formation_256.jsonl'); development=read_jsonl(Path(args.export_root)/'development_instrument_64.jsonl')
 require_payload_rows(formation,256,'formation');require_payload_rows(development,64,'development');out=Path(args.stage_output);require(not out.exists(),'no-clobber stage-1 output exists');out.mkdir(parents=True);log=out/'logs/events.jsonl';event(log,'stage1_start')
 latent,anchor=import_runtime(Path(args.runtime_root));e3,odd=load_bound_sources(Path(args.e3_source),Path(args.odd_source));latent.set_determinism(SEED)
 banks:dict[str,dict[str,np.ndarray]]={'formation':{},'development':{}};target_norms={};token_audit=[];physical={'extraction':0,'development_zero':0,'development_current':0};stage1_identities={}
 for model in MODELS:
  bundle=latent.load_frozen_bundle(model,args.registry,.5)
  try:
   # This audit precedes all forwards for this bundle.
   for row in formation:
    for msg in sender_messages(row):token_audit.append({'role':'formation_sender','story_id':str(row['story_id']),'variant':len(token_audit)%2,'record':audit_sender_prompt(bundle,msg,latent)})
   for row in development:
    for swapped in (False,True):
     p=receiver(row,swapped);rec=audit_receiver_prompt(bundle,p['messages'],latent);token_audit.append({'role':'development_receiver','story_id':str(row['story_id']),'presentation_id':p['presentation_id'],'record':rec});stage1_identities.setdefault(model,rec)
   fs=[];ds=[]
   for row in formation:
    t1,t2,_,_=extract_pair(anchor,bundle,row,config);fs.append((t1,t2));physical['extraction']+=2
   for row in development:
    t1,t2,_,_=extract_pair(anchor,bundle,row,config);ds.append((t1,t2));physical['extraction']+=2
   banks['formation'][model]=np.stack([x[1] for x in fs]);banks['development'][model]=np.stack([x[1] for x in ds]);target_norms[model]=formation_target_norm(banks['formation'][model]);save_npz_new(out/'states'/f'{model}_deltas.npz',{'formation_T1':np.stack([x[0] for x in fs]),'formation_T2':banks['formation'][model],'development_T1':np.stack([x[0] for x in ds]),'development_T2':banks['development'][model]})
  finally:latent.release_bundle(bundle)
 event(log,'stage1_extraction_complete',physical=physical)
 states={};generic:dict[str,np.ndarray]={};state_files={}
 for cohort,models in COHORTS.items():
  views={f'{depth}__{model}':banks['formation'][model] for model in models for depth in ('T1','T2')}
  # T1 must be distinct from T2: recover it from the persisted source bank.
  for model in models:views[f'T1__{model}']=load_npz(out/'states'/f'{model}_deltas.npz')['formation_T1']
  state,arrays,digest=fit_cohort(e3,views,models);states[cohort]=state;sp=out/'states'/f'{cohort}_gcca.npz';save_npz_new(sp,arrays);state_files[cohort]={'path':str(sp.relative_to(out)),'sha256':sha(sp),'array_bundle_sha256':digest}
  for sender in models:
   for recv in models:
    if sender==recv:continue
    values=[]
    for index,row in enumerate(formation):
     _,_,gold=candidates(row);mapped,_,_=mapped_with_decoder_audit(odd,state,sender,recv,banks['formation'][sender][index:index+1],target_norms[recv]);values.append((gold,oriented(mapped,gold)))
    for gold,label in ((0,'A'),(1,'B')):
     group=np.stack([v for g,v in values if g==gold]);mean=group.mean(0);generic[path_id(cohort,sender,recv)+'|'+label]=complete_audit(mean,target_norms[recv])[0]
 save_npz_new(out/'states'/'generic_complete_vectors.npz',generic)
 # Development instrument: zero across all receiver prompts, then exactly one hash-first row/path current probe.
 instrument=[];margins={m:[] for m in MODELS};probe_records=[]
 for model in MODELS:
  bundle=latent.load_frozen_bundle(model,args.registry,.5)
  try:
   zero=np.zeros(bundle.hidden_size,dtype=np.float32);require_patch_shape(zero,bundle.hidden_size)
   for row in development:
    for swapped in (False,True):
     p=receiver(row,swapped);scores,audit=score_native_ab_unbatched(bundle,p['messages'],zero,layer_cfg(config,model)[1],MAX_PROMPT_TOKENS,latent);physical['development_zero']+=2
     ar=arm_record(scores,audit,p['gold_display_label'],0.,1.,0.);margins[model].append(ar['gold_candidate_margin']);instrument.append({'story_id':str(row['story_id']),'model':model,'presentation_id':p['presentation_id'],'exact_zero':ar})
  finally:latent.release_bundle(bundle)
 for cohort,models in COHORTS.items():
  state=states[cohort]
  for sender in models:
   for recv in models:
    if sender==recv:continue
    row=selected_dev(development,path_id(cohort,sender,recv));index=next(i for i,x in enumerate(development) if x['story_id']==row['story_id']);_,_,gold=candidates(row);complete,raw,scale=mapped_with_decoder_audit(odd,state,sender,recv,banks['development'][sender][index:index+1],target_norms[recv]);complete=oriented(complete,gold);patch,raw,scale,final,injected=inject_complete(complete,target_norms[recv],raw,scale);bundle=latent.load_frozen_bundle(recv,args.registry,.5)
    try:
     require_patch_shape(patch,bundle.hidden_size)
     for swapped in (False,True):
      p=receiver(row,swapped);scores,audit=score_native_ab_unbatched(bundle,p['messages'],patch,layer_cfg(config,recv)[1],MAX_PROMPT_TOKENS,latent);physical['development_current']+=2;ar=arm_record(scores,audit,p['gold_display_label'],raw,scale,final,injected);require(ar['hook_fire_count']==1 and all(v>0 for v in ar['hook_activation_change'].values()),'current hook probe failed');probe_records.append({'cohort':cohort,'directed_path':path_id(cohort,sender,recv),'story_id':str(row['story_id']),'presentation_id':p['presentation_id'],'current':ar})
    finally:latent.release_bundle(bundle)
 gate={'finite_all':all(math.isfinite(x) for v in margins.values() for x in v),'no_truncation':all(x['record']['truncation'] is False for x in token_audit),'ab_distinct':all(x['record']['AB_distinct'] is True for x in token_audit),'margin_sd':{m:float(np.std(v)) for m,v in margins.items()},'absolute_margin_max':max(abs(x) for v in margins.values() for x in v),'hook_probe_rows':len(probe_records)}
 require(all(.001<=x<=50. for x in gate['margin_sd'].values()) and gate['absolute_margin_max']<=100. and gate['hook_probe_rows']==24,'development instrument gate failed')
 require(physical=={'extraction':3200,'development_zero':1280,'development_current':48},'stage-1 physical accounting drift')
 write_jsonl_new(out/'audit/tokenizer_audit.jsonl',token_audit);write_jsonl_new(out/'instrument/exact_zero_rows.jsonl',instrument);write_jsonl_new(out/'instrument/current_hook_probe_rows.jsonl',probe_records)
 manifest={'schema':'iicp_xsc96_stage1_state_manifest_v1_2f','status':'STAGE1_INSTRUMENT_PASS','seed':SEED,'target_norms':target_norms,'state_files':state_files,'generic_vectors_sha256':sha(out/'states'/'generic_complete_vectors.npz'),'stage1_tokenizer_identities':stage1_identities,'physical_forwards':physical,'total_physical_forwards':sum(physical.values()),'token_audit_records':len(token_audit),'development_gate':gate,'input_payload_hashes':{'formation_256':sha(Path(args.export_root)/'formation_256.jsonl'),'development_instrument_64':sha(Path(args.export_root)/'development_instrument_64.jsonl')}}
 write_json_new(out/'stage1_manifest.json',manifest);event(log,'stage1_complete',manifest_sha256=sha(out/'stage1_manifest.json'));return manifest

def stage2(args:Any)->dict[str,Any]:
 config=read_json(Path(args.config));final=read_json(Path(args.final_contract));require(final.get('status')=='COORDINATOR_FROZEN_FINAL_SCIENTIFIC_CONTRACT' and final.get('arms')==list(ARMS) and int(final.get('target_story_count',0))==96,'final scientific contract invalid');out=Path(args.stage_output);require(not out.exists(),'no-clobber stage-2 output exists');stage1=read_json(Path(args.stage1_manifest));require(stage1.get('status')=='STAGE1_INSTRUMENT_PASS' and int(stage1.get('total_physical_forwards',0))==4528,'unaccepted stage-1 state')
 targets=read_jsonl(Path(args.export_root)/'confirmation_targets_96.jsonl');donors=read_jsonl(Path(args.export_root)/'selected_assigned_donors_96.jsonl');require_payload_rows(targets,96,'targets');require_payload_rows(donors,96,'donors')
 assignment=read_jsonl(Path(args.donor_assignment));require(len(assignment)==96,'accepted donor assignment required');donor_for={str(x['target_story_id']):str(x['donor_story_id']) for x in assignment};require(len(donor_for)==96 and len(set(donor_for.values()))==96 and set(donor_for)=={str(x['story_id']) for x in targets},'donor assignment invalid')
 donor_by={str(x['story_id']):x for x in donors};require(set(donor_for.values())==set(donor_by),'donor payload/assignment mismatch')
 out.mkdir(parents=True);log=out/'logs/events.jsonl';event(log,'stage2_start',donor_assignment_sha256=sha(Path(args.donor_assignment)))
 latent,anchor=import_runtime(Path(args.runtime_root));e3,odd=load_bound_sources(Path(args.e3_source),Path(args.odd_source));latent.set_determinism(SEED)
 # Refit only from saved state arrays is prohibited; reload E3 state arrays through its exact serialization API is unavailable, so stage-2 requires the serialized state plus a hash-bound runtime decoder reconstruction supplied by stage1 package.
 # The state is reconstructed with the original E3 arrays API, not refit from confirmation.
 state_arrays={c:load_npz(Path(args.stage1_manifest).parent/info['path']) for c,info in stage1['state_files'].items()};require(hasattr(e3,'state_from_arrays'),'E3 source lacks state_from_arrays deserialization API required for stage2')
 states={c:e3.state_from_arrays(v) for c,v in state_arrays.items()};generic=load_npz(Path(args.stage1_manifest).parent/'states'/'generic_complete_vectors.npz');deltas={};stage2_audit=[];physical={'extraction':0,'zero':0,'nonzero':0};identities={}
 for model in MODELS:
  bundle=latent.load_frozen_bundle(model,args.registry,.5)
  try:
   for row in targets+donors:
    for msg in sender_messages(row):stage2_audit.append({'role':'confirmation_sender','story_id':str(row['story_id']),'record':audit_sender_prompt(bundle,msg,latent)})
   for row in targets:
    for swapped in (False,True):
     p=receiver(row,swapped);rec=audit_receiver_prompt(bundle,p['messages'],latent);verify_stage2_model_identity(stage1['stage1_tokenizer_identities'][model],rec);identities.setdefault(model,rec);stage2_audit.append({'role':'confirmation_receiver','story_id':str(row['story_id']),'presentation_id':p['presentation_id'],'record':rec})
   per={}
   for row in targets+donors:
    _,t2,_,_=extract_pair(anchor,bundle,row,config);per[str(row['story_id'])]=t2;physical['extraction']+=2
   deltas[model]=per
  finally:latent.release_bundle(bundle)
 rows=[];zero_cache={}
 for receiver_model in MODELS:
  bundle=latent.load_frozen_bundle(receiver_model,args.registry,.5)
  try:
   for cohort,models in COHORTS.items():
    if receiver_model not in models:continue
    state=states[cohort]
    for sender in models:
     if sender==receiver_model:continue
     for target in targets:
      target_id=str(target['story_id']);donor=donor_by[donor_for[target_id]];_,_,gold=candidates(target);label='B' if gold==1 else 'A';current,cr,cs=mapped_with_decoder_audit(odd,state,sender,receiver_model,deltas[sender][target_id][None,:],stage1['target_norms'][receiver_model]);current=oriented(current,gold);dgold=candidates(donor)[2];donor_raw,dr,ds=mapped_with_decoder_audit(odd,state,sender,receiver_model,deltas[sender][str(donor['story_id'])][None,:],stage1['target_norms'][receiver_model]);donor_raw=oriented(donor_raw,dgold);gvec,gr,gs=complete_audit(np.asarray(generic[path_id(cohort,sender,receiver_model)+'|'+label]),stage1['target_norms'][receiver_model])
      directions={'generic_only':(gvec,gr,gs),'current':(current,cr,cs),'matched_donor':(donor_raw,dr,ds)}
      for swapped in (False,True):
       p=receiver(target,swapped);key=(receiver_model,target_id,p['presentation_id'],canonical(p['messages']))
       cache_hit=key in zero_cache
       if not cache_hit:
        require_patch_shape(np.zeros(bundle.hidden_size,dtype=np.float32),bundle.hidden_size)
        scores,audit=score_native_ab_unbatched(bundle,p['messages'],np.zeros(bundle.hidden_size,dtype=np.float32),layer_cfg(config,receiver_model)[1],MAX_PROMPT_TOKENS,latent);zero_cache[key]=arm_record(scores,audit,p['gold_display_label'],0.,1.,0.);physical['zero']+=2
       arms={'exact_zero':dict(zero_cache[key])}
       for arm,(direction,raw,scale) in directions.items():
        patch,raw,scale,final,injected=inject_complete(direction,stage1['target_norms'][receiver_model],raw,scale);require_patch_shape(patch,bundle.hidden_size);scores,audit=score_native_ab_unbatched(bundle,p['messages'],patch,layer_cfg(config,receiver_model)[1],MAX_PROMPT_TOKENS,latent);physical['nonzero']+=2;arms[arm]=arm_record(scores,audit,p['gold_display_label'],raw,scale,final,injected)
       rows.append({'schema':'iicp_xsc96_receiver_result_row_v1','run_id':str(args.run_id),'story_id':target_id,'cohort':cohort,'sender_model':sender,'receiver_model':receiver_model,'directed_path':path_id(cohort,sender,receiver_model),'presentation_swap_id':p['presentation_id'],'readout_repetition_id':'native_ab_teacher_forced_v1','official_label_sha256':'7e746bb6bf00f9911d113b0d7221588303ad54900848d4059b23657a01a8fa0e','official_evaluator_id':'xstorycloze_official_candidate_margin_v1','candidate_order_sha256':canonical({'A':p['candidate_A'],'B':p['candidate_B']}),'answer_position_randomized':True,'base_answer_position_randomized':True,'base_display_swap':bool(target['display']['swap']),'presentation_swap_applied':bool(swapped),'target_norm':float(stage1['target_norms'][receiver_model]),'arms':arms,'zero_cache_key_sha256':canonical(key),'zero_cache_hit':cache_hit})
  finally:latent.release_bundle(bundle)
 require(len(rows)==2304 and {str(r['directed_path']) for r in rows}==frozen_path_set() and len(frozen_path_set())==12 and physical=={'extraction':1920,'zero':1920,'nonzero':13824},'stage-2 accounting/path set drift')
 write_jsonl_new(out/'results/receiver_rows.jsonl',rows);write_jsonl_new(out/'audit/tokenizer_audit.jsonl',stage2_audit)
 manifest={'schema':'iicp_xsc96_stage2_result_manifest_v1_2f','status':'RESULTS_PENDING_INDEPENDENT_VERIFICATION','run_id':str(args.run_id),'rows_path':'results/receiver_rows.jsonl','rows_sha256':sha(out/'results/receiver_rows.jsonl'),'rows':len(rows),'stage1_manifest_sha256':sha(Path(args.stage1_manifest)),'final_scientific_contract_sha256':sha(Path(args.final_contract)),'donor_assignment_sha256':sha(Path(args.donor_assignment)),'payload_binding_sha256':sha(Path(args.payload_binding)),'coordinator_lease_sha256':str(getattr(args,'coordinator_lease_sha256','MISSING_DIRECT_CONTROLLER_INVOCATION')),'physical_forwards':physical,'total_physical_forwards':sum(physical.values()),'zero_cache_entries':len(zero_cache),'zero_cache_hits':2304-len(zero_cache),'stage2_tokenizer_identities':identities,'token_audit_records':len(stage2_audit)}
 write_json_new(out/'stage2_manifest.json',manifest);event(log,'stage2_complete',manifest_sha256=sha(out/'stage2_manifest.json'));return manifest
