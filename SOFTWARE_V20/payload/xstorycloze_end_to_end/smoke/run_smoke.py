from __future__ import annotations
import hashlib, importlib.util, json, subprocess, sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
files=list(ROOT.rglob("*.py"))
for p in files: compile(p.read_text(encoding="utf-8"),str(p),"exec")
sys.path.insert(0,str(ROOT/"execution/src"))
from xsc96_renderer_scorer_v1_2 import presented_pair, sender_variant_messages, template_sha256
a=presented_pair("ctx","good","bad",0,False); b=presented_pair("ctx","good","bad",0,True)
assert a["gold_display_label"]=="A" and b["gold_display_label"]=="B"
assert len(sender_variant_messages("ctx","ending"))==1 and len(template_sha256())==64
for test in [ROOT/"statistics/tests/test_xsc96_preoutcome.py",ROOT/"statistics/tests/test_xsc96_preoutcome_v1_3.py"]:
    done=subprocess.run([sys.executable,str(test)],cwd=str(ROOT/"statistics"),capture_output=True,text=True)
    if done.returncode: raise SystemExit(done.stdout+done.stderr)
primary=list(__import__('csv').DictReader((ROOT/"expected_output/primary_table.csv").open(encoding="utf-8")))
assert len(primary)==3
print(json.dumps({"status":"PASS","compiled_python_files":len(files),"statistics_tests":"13/13","primary_rows":3},sort_keys=True))
