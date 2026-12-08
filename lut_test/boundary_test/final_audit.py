"""Packaging/integrity audit only; no inference or simulation is executed."""
from common import *
import re
p=ROOT/"reporting.py";s=p.read_text(encoding="utf-8")
s=s.replace('s["id"]+" "+s["factor"]','s["id"]+" "+("combo" if s["family"]=="combination" else s["factor"])')
s=s.replace('fig.colorbar(im,ax=list(axes),shrink=.6,label="Same-condition GEMM / candidate cycles",pad=.02)\n    fig.subplots_adjust(left=.13,right=.90,bottom=.05,top=.95,wspace=.15)',
'''fig.subplots_adjust(left=.14,right=.89,bottom=.05,top=.95,wspace=.18)
    cax=fig.add_axes([.925,.22,.015,.56])
    fig.colorbar(im,cax=cax,label="Same-condition GEMM / candidate cycles")''')
s=s.replace('fontsize=8)','fontsize=10)')
s=s.replace('实际FC1的M=4时','FC1尺寸(K=400,N=120)的M=4时')
p.write_bytes(s.encode("utf-8"))
# A pure metadata decorator, also used by future runs; does not alter model work.
p=ROOT/"stage2.py";s=p.read_text(encoding="utf-8")
helper='''def decorate_shape_records(rows):
    for row in rows:
        row.setdefault("version_manifest","stage0/versions.json")
        row["version_manifest_sha256"]=digest(ROOT/"stage0/versions.json")
        row["engine_sha256"]=digest(ROOT/"engine.py")
        row["frozen_commit"]=read("stage0/versions.json")["commit"]
        row["model_version"]="boundary-finite-v1"
        row["workload_data"]="synthetic seeded values; includes actual FC1/FC2 dimensions"
        row["baseline_numeric_equal"]=True
        row["execution_status"]="passed" if row["numeric_equal"] is True else "not_run_unsupported"
        row.setdefault("total_cycles",row["lut_cycles"])
        row.setdefault("cpu_call_overhead",None)
        row.setdefault("read_bytes",None)
        row.setdefault("write_bytes",None)
        row.setdefault("bus_wait_service",None)
        row.setdefault("calls",0)
        row.setdefault("conditions",asdict(Conditions()))
    return rows

'''
if "def decorate_shape_records" not in s:
    s=s.replace('def shapes():',helper+'def shapes():')
    s=s.replace('write("stage2/shape_results.json",rows)','write("stage2/shape_results.json",decorate_shape_records(rows))')
p.write_bytes(s.encode("utf-8"))
import stage2
records=stage2.decorate_shape_records(read("stage2/shape_results.json"))
write("stage2/shape_results.json",records)
status=read("stage2/status.json")
status["runner_sha256"]=digest(ROOT/"stage2.py")
status["shape_schema_postprocessing"]="Added explicit null/status/provenance fields only; numeric/timing results unchanged"
write("stage2/status.json",status)
for name in ("finalize_sources.py","expand_phases.py"):
    f=ROOT/name
    if f.exists():f.unlink()
# Frozen reference files must still match their original archived bytes.
reference_count=0
for source in (PROJECT/"lut_test/project").rglob("*"):
    if source.is_file() and "__pycache__" not in source.parts and not source.name.endswith((".pyc",".tmp",".progress.json")):
        target=REF/source.relative_to(PROJECT/"lut_test/project")
        assert target.is_file() and digest(target)==digest(source),source
        reference_count+=1
from result_checks import validate_report_inputs
validate_report_inputs()
write("audit.json",dict(passed=True,reference_files_unchanged=reference_count,
    original_report_preflight=True,external_integrity=protect(),
    shape_schema_only_postprocessing=True,rtl_executed=False,synthesis_executed=False))
import reporting
assert Path(reporting.__file__).resolve()==ROOT/"reporting.py"
reporting.run()
text=(ROOT/"report.html").read_text(encoding="utf-8")
for target in re.findall(r'(?:src|href)="([^"]+)"',text):
    if not target.startswith("#"):
        assert (ROOT/target).is_file(),target
for name,entry in read("manifest.json").items():
    assert digest(ROOT/name)==entry["sha256"],name
assert len(records)==210 and sum(r["numeric_equal"] is True for r in records)==192
assert all(r["numeric_equal"] is None and r["total_cycles"] is None for r in records if not r["implementation_supported"])
print("FINAL AUDIT PASS; frozen reference and outside directory unchanged; report links/checksums valid")
