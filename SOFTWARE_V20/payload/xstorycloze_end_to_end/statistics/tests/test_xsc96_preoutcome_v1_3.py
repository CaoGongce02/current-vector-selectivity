import copy,importlib.util,sys,unittest
from pathlib import Path
R=Path(__file__).resolve().parents[1];sys.path.insert(0,str(R/"scripts"))
import xsc96_analysis_v1 as base
import xsc96_analysis_v1_3 as v3
import verify_artifact_v1_3 as verify
def load(path):
 s=importlib.util.spec_from_file_location("oldtests",path);m=importlib.util.module_from_spec(s);sys.modules["oldtests"]=m;s.loader.exec_module(m);return m
old=load(R/"tests/test_xsc96_preoutcome.py")
def ready():
 final,rows,assignment=old.synthetic_inputs();final.update({"role_c_interface_compatibility_adjudication_sha256":v3.ADJ,"numeric_gate_freeze_sha256":v3.GATE,"algorithm_interface_decision_sha256":v3.ALGO});return final,rows,assignment
class TestV13(unittest.TestCase):
 def test_both_positive_interaction_does_not_override(self):
  f,r,a=ready()
  for row in r:
   if row["cohort"]=="HET-3":row["arms"]["current"]["gold_candidate_margin"]+=.2
  x=v3.analyze_rows(r,f,a);self.assertEqual(x["summary"]["decision"]["overall_branch"],"BOTH_SYSTEMS_CONFIRMED");self.assertEqual(x["summary"]["decision"]["interaction_branch"],"HET_GREATER");self.assertEqual(verify.verify_analysis(r,f,a,x["summary"],x["forest_rows"])["status"],"PASS")
 def test_practically_null(self):
  f,r,a=ready()
  for row in r:row["arms"]["current"]["gold_candidate_margin"]=row["arms"]["matched_donor"]["gold_candidate_margin"]
  x=v3.analyze_rows(r,f,a);self.assertEqual(x["summary"]["decision"]["overall_branch"],"NEITHER_SUPPORTED");self.assertEqual(x["summary"]["decision"]["cohort_branches"]["HET-3"],"PRACTICALLY_NULL")
 def test_verifier_rejects_decision_tamper(self):
  f,r,a=ready();x=v3.analyze_rows(r,f,a);x["summary"]["decision"]["overall_branch"]="HET_ONLY";self.assertEqual(verify.verify_analysis(r,f,a,x["summary"],x["forest_rows"])["status"],"FAIL")
if __name__=="__main__":unittest.main()
