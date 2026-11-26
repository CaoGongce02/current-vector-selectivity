#!/usr/bin/env python3
"""Independent structural verifier for B v1.2f stage artifacts."""
from __future__ import annotations
import argparse,hashlib,json,math
from pathlib import Path
ARMS={'exact_zero','generic_only','current','matched_donor'}; COHORTS={'HET-3','Qwen-aligned'}
MODELS={'HET-3':{'gemma_3_12b_it','llama_3_2_3b_instruct','qwen3_8b'},'Qwen-aligned':{'deepseek_r1_distill_qwen_7b','qwen3_14b','qwen3_8b'}}
PATHS={f'{c}|{s}|{r}' for c,ms in MODELS.items() for s in ms for r in ms if s!=r}
def require(v:bool,m:str)->None:
 if not v:raise RuntimeError(m)
def sha(p:Path)->str:
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1<<20),b''):h.update(b)
 return h.hexdigest()
def rows(path:Path):return [json.loads(x) for x in path.read_text(encoding='utf-8').splitlines() if x]
def verify_stage1(root:Path)->dict:
 m=json.loads((root/'stage1_manifest.json').read_text(encoding='utf-8'));require(m['status']=='STAGE1_INSTRUMENT_PASS','stage1 status');require(m['total_physical_forwards']==4528 and m['physical_forwards']=={'extraction':3200,'development_zero':1280,'development_current':48},'stage1 calls');require(len(m['target_norms'])==5 and all(math.isfinite(float(x)) and float(x)>0 for x in m['target_norms'].values()),'target norms')
 for rec in m['state_files'].values():require(sha(root/rec['path'])==rec['sha256'],'state archive hash')
 require(sha(root/'states/generic_complete_vectors.npz')==m['generic_vectors_sha256'],'generic archive hash');require(m['token_audit_records']==3200 and m['development_gate']['hook_probe_rows']==24,'stage1 audit rows');return {'stage':'stage1','checks':6}
def verify_stage2(root:Path)->dict:
 m=json.loads((root/'stage2_manifest.json').read_text(encoding='utf-8'));p=root/m['rows_path'];require(sha(p)==m['rows_sha256'],'row hash');data=rows(p);require(len(data)==2304 and m['total_physical_forwards']==17664 and m['physical_forwards']=={'extraction':1920,'zero':1920,'nonzero':13824},'stage2 accounting');require(all(k in m and m[k] != 'MISSING_DIRECT_CONTROLLER_INVOCATION' for k in ('stage1_manifest_sha256','final_scientific_contract_sha256','donor_assignment_sha256','payload_binding_sha256','coordinator_lease_sha256')),'result input/lease bindings absent')
 seen=set()
 for r in data:
  require(r.get('schema')=='iicp_xsc96_receiver_result_row_v1' and r.get('cohort') in COHORTS and set(r.get('arms',{}))==ARMS and r.get('directed_path') in PATHS,'row schema/arms/path')
  require(r['sender_model'] in MODELS[r['cohort']] and r['receiver_model'] in MODELS[r['cohort']] and r['sender_model']!=r['receiver_model'] and r['directed_path']==f"{r['cohort']}|{r['sender_model']}|{r['receiver_model']}",'cohort membership drift')
  key=(r['story_id'],r['cohort'],r['directed_path'],r['presentation_swap_id'],r['readout_repetition_id']);require(key not in seen,'duplicate atomic row');seen.add(key)
  require(not any(k in r for k in ('story_text','candidate_text','gold_candidate_text','receiver_generation')),'raw text/generation leak')
  target=float(r.get('target_norm',float('nan')));require(math.isfinite(target) and target>0 and r.get('official_label_sha256')=='7e746bb6bf00f9911d113b0d7221588303ad54900848d4059b23657a01a8fa0e','row target/official label drift')
  for name,a in r['arms'].items():
   require(all(k in a for k in ('gold_candidate_margin','correct','decided','raw_norm','rescale_factor','final_norm','hook_fire_count','prompt_token_sha256')),'arm missing field');require(math.isfinite(float(a['gold_candidate_margin'])) and int(a['hook_fire_count'])==1,'nonfinite margin/hook')
   if name=='exact_zero':require(float(a['raw_norm'])==0. and float(a['final_norm'])==0. and float(a.get('injected_patch_norm',0.))==0.,'zero norm drift')
   else:require(abs(float(a['final_norm'])-target)<=1e-5*max(1.,target) and abs(float(a['raw_norm'])*float(a['rescale_factor'])-float(a['final_norm']))<=1e-5*max(1.,target) and abs(float(a.get('injected_patch_norm'))-.5*target)<=1e-5*max(1.,target),'nonzero norm audit drift')
 ids={str(r['story_id']) for r in data};require(len(ids)==96 and {str(r['directed_path']) for r in data}==PATHS and {str(r['presentation_swap_id']) for r in data}=={'canonical_ab','swapped_ba'} and len({str(r['readout_repetition_id']) for r in data})==1 and len(seen)==96*12*2,'exact coverage grid drift')
 require(m['zero_cache_entries']==960 and m['zero_cache_hits']==1344,'zero cache accounting');return {'stage':'stage2','checks':13,'rows':len(data)}
def main()->int:
 p=argparse.ArgumentParser();p.add_argument('--stage',choices=('stage1','stage2'),required=True);p.add_argument('--result-root',type=Path,required=True);a=p.parse_args()
 try:
  out=verify_stage1(a.result_root) if a.stage=='stage1' else verify_stage2(a.result_root);out['status']='PASS';print(json.dumps(out,sort_keys=True));return 0
 except Exception as e:print(json.dumps({'status':'FAIL_CLOSED','reason':str(e)},sort_keys=True));return 2
if __name__=='__main__':raise SystemExit(main())
