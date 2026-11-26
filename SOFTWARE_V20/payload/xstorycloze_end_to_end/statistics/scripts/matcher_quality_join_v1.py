#!/usr/bin/env python3
"""Outcome-handoff-only matcher-quality join; relative-nearest values are never used as absolute similarity."""
from __future__ import annotations
import argparse, json, math
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
RELEASE_AUTHORITY_SHA256 = "34f13656190e8db0f8352ee16723d2100d61722d018407b767794bf9f8801799"
RELEASE_COORDINATOR = "ANONYMOUS_COORDINATOR"
def loadl(path: Path): return [json.loads(x) for x in path.read_text(encoding="utf-8-sig").splitlines() if x.strip()]
def load(path: Path): return json.loads(path.read_text(encoding="utf-8-sig"))
def main() -> int:
    parser=argparse.ArgumentParser(); parser.add_argument("--outcome-release",type=Path,required=True); parser.add_argument("--matcher-rows",type=Path,required=True); parser.add_argument("--output",type=Path,required=True); args=parser.parse_args()
    release=load(args.outcome_release)
    if release.get("schema")!="iicp_xsc96_role_c_outcome_handoff_release_v1" or release.get("status")!="XSC96_ROLE_C_OUTCOME_HANDOFF_RELEASE" or release.get("release_coordinator")!=RELEASE_COORDINATOR or release.get("release_authority_sha256")!=RELEASE_AUTHORITY_SHA256: raise ValueError("hash-bound outcome release required before matcher join")
    matcher,argsout=loadl(args.matcher_rows),args.output.resolve(); argsout.relative_to(ROOT.resolve())
    output=[]
    for row in matcher:
        value=row.get("absolute_similarity")
        if not isinstance(value,(int,float)) or not math.isfinite(float(value)): raise ValueError("absolute_similarity is required; relative-nearest is not an absolute substitute")
        if not row.get("absolute_similarity_metric") or not isinstance(row.get("same_answer"),bool): raise ValueError("matcher quality fields missing")
        output.append({"story_id":row["target_story_id"],"donor_story_id":row["donor_story_id"],"same_answer":row["same_answer"],"absolute_similarity":float(value),"absolute_similarity_metric":row["absolute_similarity_metric"],"relative_nearest_present":"relative_nearest_rank" in row})
    with argsout.open("x",encoding="utf-8",newline="\n") as h: [h.write(json.dumps(x,sort_keys=True)+"\n") for x in output]
    return 0
if __name__=="__main__": raise SystemExit(main())
