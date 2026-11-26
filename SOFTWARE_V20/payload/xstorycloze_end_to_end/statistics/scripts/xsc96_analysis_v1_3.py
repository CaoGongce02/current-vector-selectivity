#!/usr/bin/env python3
"""V1.3 classification adapter; immutable v1.2 supplies all statistical computation."""
from __future__ import annotations
import hashlib,json
from pathlib import Path
from typing import Any,Mapping,Sequence
import xsc96_analysis_v1 as base
ROOT=Path(__file__).resolve().parents[1]; CAMPAIGN=ROOT.parent
BASE_HASH="dc6c5733196fe961522c5a8bde7022fa477fd822ea472096d70e3d1decd9c15a"; ADJ="459fe156f0b6b30a034d811de24a0d69b812a2f9a105f192c7858a20f2051f91"; GATE="1f193ef8fac51a25e8068740d31680efde2f26413b7f8115763f75ad4dbdff59"; ALGO="19cfd2940c1c11823615854a7efee0bc820dc7a6e05b0392a4a6d76f0d81e862"
def sha(p):
 h=hashlib.sha256()
 with p.open("rb") as f:
  for b in iter(lambda:f.read(1048576),b""):h.update(b)
 return h.hexdigest()
def require(x,m):
 if not x:raise ValueError(m)
def status(row,t):
 lo,hi=row["simultaneous_ci95"]; mean=row["mean"]
 if lo>0 and mean>=t:return "POSITIVE"
 if lo>=-t and hi<=t:return "PRACTICALLY_NULL"
 if hi<=0:return "NEGATIVE"
 return "INCONCLUSIVE"
def classify(primary,gate):
 t=float(gate["cohort_min_margin"]); h=status(primary["HET_current_minus_matched_donor"],t);q=status(primary["Qwen_current_minus_matched_donor"],t);i=primary["HET_minus_Qwen_interaction"];lo,hi=i["simultaneous_ci95"]
 ib="HET_GREATER" if i["mean"]>=t and lo>0 else "QWEN_GREATER" if i["mean"]<=-t and hi<0 else "PRACTICALLY_NULL" if lo>=-t and hi<=t else "INCONCLUSIVE"
 overall="BOTH_SYSTEMS_CONFIRMED" if h==q=="POSITIVE" else "HET_ONLY" if h=="POSITIVE" and q!="POSITIVE" else "QWEN_ONLY" if q=="POSITIVE" and h!="POSITIVE" else "NEITHER_SUPPORTED" if h in {"NEGATIVE","PRACTICALLY_NULL"} and q in {"NEGATIVE","PRACTICALLY_NULL"} else "MIXED_OR_INCONCLUSIVE"
 return {"overall_branch":overall,"cohort_branches":{"HET-3":h,"Qwen-aligned":q},"interaction_branch":ib,"interaction_reporting":"separate_never_overrides_overall"}
def validate_final(final):
 parsed=base.validate_final_contract(final,{})
 require(final.get("role_c_interface_compatibility_adjudication_sha256")==ADJ and final.get("numeric_gate_freeze_sha256")==GATE and final.get("algorithm_interface_decision_sha256")==ALGO,"v1.3 binding missing")
 g=parsed["gate"];require(float(g["cohort_min_margin"])==.1 and float(g["interaction_min_absolute_margin"])==.1 and g["threshold_neighborhood"]==[.05,.1,.15],"frozen gate mismatch")
 return parsed
def analyze_rows(rows:Sequence[Mapping[str,Any]],final:Mapping[str,Any],assignment):
 result=base.analyze_rows(rows,validate_final(final),assignment);result["summary"]["decision"]=classify(result["summary"]["primary_family"]["contrasts"],validate_final(final)["gate"]);result["summary"]["classification_interface"]={"version":"v1.3","adjudication_sha256":ADJ,"numeric_gate_sha256":GATE};return result
