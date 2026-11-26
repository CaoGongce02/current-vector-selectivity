#!/usr/bin/env python3
"""Independent v1.3 decision verifier layered on v1.2 raw-row verifier."""
from __future__ import annotations
from typing import Mapping,Sequence,Any
import verify_artifact_v1 as base
import xsc96_analysis_v1_3 as contract
def verify_analysis(rows,final,assignment,summary,forest):
 checked=base.verify_analysis(rows,final,assignment,summary,forest); expected=contract.classify(summary["primary_family"]["contrasts"],contract.validate_final(final)["gate"])
 checks=dict(checked["checks"]);checks["v1_3_decision_exact"]=summary.get("decision")==expected;checks["v1_3_interface_binding"]=summary.get("classification_interface",{}).get("adjudication_sha256")==contract.ADJ
 return {**checked,"status":"PASS" if all(checks.values()) else "FAIL","checks":checks,"check_count":len(checks),"pass_count":sum(checks.values()),"interface_version":"v1.3"}
