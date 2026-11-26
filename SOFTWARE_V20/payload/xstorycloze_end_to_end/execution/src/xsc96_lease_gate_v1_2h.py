"""Exact coordinator-stage-lease validation, before any payload read."""
from __future__ import annotations
import hashlib,json,os
from pathlib import Path
from typing import Any,Mapping
def sha(p:Path)->str:
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1<<20),b''):h.update(b)
 return h.hexdigest()
def require(v:bool,m:str)->None:
 if not v:raise RuntimeError(m)
def validate_lease(path:Path,expected_sha:str,*,literal:str,run_id:str,stage:str,final_contract:Path,payload_binding:Path,export_root:Path,package_manifest:Path,attempt:str,remote_run_root:str,stage1_manifest:Path|None)->Mapping[str,Any]:
 require(path.is_file() and sha(path)==expected_sha,'coordinator lease hash drift')
 x=json.loads(path.read_text(encoding='utf-8'));require(x.get('schema')=='iicp_xsc96_coordinator_stage_lease_v1','lease schema invalid')
 required={'literal':literal,'run_id':run_id,'stage':stage,'final_scientific_contract_sha256':sha(final_contract),'payload_binding_sha256':sha(payload_binding),'payload_export_root':str(export_root),'b_package_sha256':sha(package_manifest),'attempt':attempt,'remote_run_root':remote_run_root}
 for k,v in required.items():require(x.get(k)==v,'lease binding mismatch: '+k)
 physical=os.environ.get('IICP_PHYSICAL_GPU');require(physical is not None and int(x.get('physical_gpu',-1))==int(physical),'lease/GPU binding mismatch')
 if stage=='confirmation':require(stage1_manifest is not None and x.get('accepted_stage1_manifest_sha256')==sha(stage1_manifest),'lease stage1-manifest binding mismatch')
 require(literal==x.get('literal'),'lease literal must be exact equality')
 return x
