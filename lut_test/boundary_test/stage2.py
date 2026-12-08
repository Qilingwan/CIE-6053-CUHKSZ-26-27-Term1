"""OAT first, then bounded combinations; no per-condition retuning."""
from common import *
from dataclasses import asdict,replace
import time,itertools,pickle,hashlib
import numpy as np
from engine import Conditions,Environment,capacity
from lenet.data import _read
from lenet.quant import int_forward

VARIANTS=("none","fc1","fc2","both")
CACHE={}
CACHE_HITS=0

def matrices():
    x=_read("t10k-images-idx3-ubyte").astype(np.float32)/255
    y=_read("t10k-labels-idx1-ubyte")
    models={};traces={}
    for cfg in ("int4","int2"):
        with (REF/f"checkpoints/int_qat_{cfg}.pkl").open("rb") as f:models[cfg]=pickle.load(f)
        trace=[];int_forward(models[cfg],x[:1],trace=trace);traces[cfg]=trace
    return x,y,models,traces

def kernel(cfg,name,A,B,bits,mode,cond,prefix):
    global CACHE_HITS
    phase=(cond.phase+prefix)%16
    if not cond.dma_percent:phase=0
    effective=replace(cond,phase=phase,budget=4096)
    key=(cfg,name,mode,effective.bus,effective.dma_percent,effective.pattern,phase,
         effective.ports if mode=="lut" else 16,
         effective.latency if mode=="lut" else 1,
         effective.strategy if mode=="lut" else "build")
    if key in CACHE:
        CACHE_HITS+=1
        return CACHE[key]
    env=Environment(cfg,"both" if mode=="lut" else "none",effective)
    out=env.matmul(A,B,mode,bits)
    np.testing.assert_array_equal(out.astype(np.int64),A@B)
    result=env.summary()
    result.update(numeric_equal=True,effective_phase=phase)
    CACHE[key]=result
    return result

def evaluate(cfg,variant,cond,trace):
    storage=capacity(cfg,variant)
    result=dict(cfg=cfg,variant=variant,conditions=asdict(cond),
        model_version="boundary-finite-v1",evidence_level="instruction_level_simulation",
        supported=True,native_supported=True,feasible=storage["total_bytes"]<=cond.budget,
        reserved_storage=storage,retuned=False,numeric_equal=None,cycles=None,
        cpu_call_overhead=None,module_elapsed=None,bus_wait_service=None,
        read_bytes=None,write_bytes=None,bus_requests=None,bus_grants=None,
        speedup=None,reason=None)
    if not result["feasible"]:
        result["reason"]="fixed_device_capacity_exceeds_budget; no spill or output tiling implemented"
        return result
    totals={k:0 for k in ("cycles","cpu_call_overhead","module_elapsed","bus_wait_service",
                           "read_bytes","write_bytes","bus_requests","bus_grants","dma_reserved_cycles",
                           "descriptor_launch_elapsed","lookup_requests","lookup_issue_batches","dma_wait_service","bus_queue_wait_service")}
    timeline={k:0 for k in ("compute","build","control","bus","wait","cpu")}
    details={}
    selected=("fc1","fc2") if variant=="both" else (variant,)
    for name,A,B,bits in trace:
        mode="lut" if name in selected else "gemm_hybrid"
        one=kernel(cfg,name,A,B,bits,mode,cond,totals["cycles"])
        details[name]=dict(mode=mode,cycles=one["cycles"],effective_phase=one["effective_phase"],
                           numeric_equal=True,call_overhead=one["cpu_call_overhead"],
                           bus_wait_service=one["bus_wait_service"],calls=one["calls"])
        for key in totals:totals[key]+=one[key]
        for key in timeline:timeline[key]+=one["timeline"][key]
    assert sum(timeline.values())==totals["cycles"]
    assert totals["cpu_call_overhead"]+totals["module_elapsed"]==totals["cycles"]
    result.update(totals,numeric_equal=True,layers=details,timeline=timeline)
    return result

def preview():
    _,_,_,traces=matrices()
    historical=read("stage0/baselines.json")
    rows=[]
    for cfg in ("int4","int2"):
        for variant in VARIANTS:
            row=evaluate(cfg,variant,Conditions(),traces[cfg])
            old=next(v["cycles"] for v in historical if v["cfg"]==cfg and v["variant"]==variant)
            rows.append(dict(cfg=cfg,variant=variant,historical_cycles=old,
                finite_buffer_cycles=row["cycles"],difference=row["cycles"]-old,
                cause="GEMM K=8 finite streaming: startup/drain and burst granularity; LUT default core unchanged",
                numeric_equal=row["numeric_equal"]))
            print("Model comparison",cfg,variant,old,"->",row["cycles"],"delta",row["cycles"]-old,flush=True)
    write("stage2/model_changes.json",rows)
    write("stage2/model_change_explanation.txt",
        "阶段0所有原周期已准确复现，原记录未改写。\n"
        "新模型不沿用GEMM整块理想重叠：K=8、A/B双缓冲明确限制首块加载和末块排空，"
        "子字节数据按每个流块独立占用总线beat，可能增加未用满beat。\n"
        "LUT默认核心数值和周期与原实现一致，但容量改按Nmax=128和控制状态预留。\n"
        "模型变化独立报告；后续加速比仅与同条件的新GEMM比较，不能混用历史周期。\n")
    return rows

def conditions():
    result=[];seen=set()
    def add(family,factor,**changes):
        c=replace(Conditions(),**changes)
        c.check()
        key=tuple(sorted(asdict(c).items()))
        if key not in seen:
            result.append(dict(id=f"S{len(result):03d}",family=family,factor=factor,conditions=asdict(c)))
            seen.add(key)
    add("reference","default")
    for v in (8,16):add("oat","bus",bus=v)
    for pct in (25,50):
        for pattern in ("spread","burst"):add("oat","dma",dma_percent=pct,pattern=pattern)
    for v in (256,1024,2048):add("oat","budget",budget=v)
    for v in (4,8):add("oat","ports",ports=v)
    for v in (2,3):add("oat","latency",latency=v)
    for v in ("serial","weight"):add("oat","strategy",strategy=v)
    combinations=[
        dict(bus=4,dma_percent=25,pattern="burst",ports=16,latency=2,strategy="build",budget=4096),
        dict(bus=4,dma_percent=50,pattern="burst",ports=16,latency=3,strategy="build",budget=4096),
        dict(bus=16,dma_percent=50,pattern="burst",ports=16,latency=1,strategy="build",budget=4096),
        dict(bus=8,dma_percent=25,pattern="spread",ports=16,latency=2,strategy="build",budget=1024),
        dict(bus=8,dma_percent=50,pattern="burst",ports=8,latency=3,strategy="weight",budget=2048),
        dict(bus=4,dma_percent=25,pattern="spread",ports=4,latency=3,strategy="serial",budget=4096),
        dict(bus=16,dma_percent=25,pattern="spread",ports=8,latency=2,strategy="build",budget=4096),
        dict(bus=8,dma_percent=50,pattern="spread",ports=16,latency=1,strategy="build",budget=4096),
        dict(bus=16,dma_percent=50,pattern="burst",ports=4,latency=3,strategy="serial",budget=1024),
        dict(bus=4,dma_percent=50,pattern="spread",ports=8,latency=2,strategy="weight",budget=4096),
    ]
    for c in combinations:add("combination","representative_boundary",**c)
    return result

def decorate_shape_records(rows):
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

def shapes():
    rows=[];rng=np.random.default_rng(6053)
    shapes=[(1,400,120),(1,120,84),(1,1,1),(1,7,17),(2,400,120),(4,400,120),(2,120,84),(4,120,84)]
    shapes+=list(itertools.product((1,2,4),(37,),(15,16,17,31,32,33,84,120,129)))
    for cfg in ("int4","int2"):
        bits=int(cfg[3:]);lim=1<<(bits-1)
        for idx,(M,K,N) in enumerate(shapes):
            A=rng.integers(0,lim,(M,K),dtype=np.int64)
            B=rng.integers(-lim,lim,(K,N),dtype=np.int64)
            for fixture in ("random","zeros","extreme"):
                if fixture=="zeros":A=np.zeros((M,K),np.int64)
                if fixture=="extreme":
                    A=np.full((M,K),lim-1,np.int64)
                    B=np.full((K,N),-lim,np.int64)
                input_hash=hashlib.sha256(A.tobytes()+B.tobytes()).hexdigest()
                baseline_env=Environment(cfg,"none",Conditions())
                actual=baseline_env.matmul(A,B,"gemm_hybrid",bits)
                np.testing.assert_array_equal(actual.astype(np.int64),A@B)
                base=baseline_env.summary()
                row=dict(cfg=cfg,shape=[M,K,N],fixture=fixture,input_sha256=input_hash,
                    native_lut_supported=M==1 and N<=128, supported=N<=128,capacity_feasible=True,
                    implementation_supported=N<=128,row_loop=M>1,feasible=True,
                    numeric_equal=None,lut_cycles=None,baseline_cycles=base["cycles"],speedup=None,
                    evidence_level="instruction_level_simulation",retuned=False,
                    reserved_storage=capacity(cfg,"both"),baseline_summary=base)
                if N>128:
                    row.update(implementation_supported=False,feasible=False,reason="N>128: output tiling unimplemented")
                else:
                    env=Environment(cfg,"both",Conditions())
                    out=np.concatenate([env.matmul(a[None,:],B,"lut",bits) for a in A])
                    np.testing.assert_array_equal(out.astype(np.int64),A@B)
                    s=env.summary()
                    row.update(numeric_equal=True,lut_cycles=s["cycles"],speedup=base["cycles"]/s["cycles"],
                               cpu_call_overhead=s["cpu_call_overhead"],read_bytes=s["read_bytes"],
                               write_bytes=s["write_bytes"],bus_wait_service=s["bus_wait_service"],
                               calls=len(env.calls),conditions=asdict(Conditions()),version_manifest="stage0/versions.json",
                               engine_sha256=digest(ROOT/"engine.py"),total_cycles=s["cycles"])
                    assert len(env.calls)==M
                    # Every row pays its own CPU address setup, descriptor and launch.
                    assert s["cpu_call_overhead"]==14*M
                rows.append(row)
    write("stage2/shape_results.json",decorate_shape_records(rows))
    return rows

def functional_gate(x,y,models,reference_rows,traces):
    ids=[int(np.flatnonzero(y==label)[0]) for label in range(10)]
    reports=[]
    for cfg in ("int4","int2"):
        for variant in VARIANTS:
            expected_cycle=next(r["finite_buffer_cycles"] for r in reference_rows if r["cfg"]==cfg and r["variant"]==variant)
            for idx in ids:
                env=Environment(cfg,variant,Conditions())
                selected=("fc1","fc2") if variant=="both" else (variant,)
                def mm(A,B,bits,name):
                    out=env.matmul(A,B,"lut" if name in selected else "gemm_hybrid",bits)
                    np.testing.assert_array_equal(out.astype(np.int64),A@B)
                    return out.astype(np.int64)
                actual=int_forward(models[cfg],x[idx:idx+1],matmul=mm)
                expected=int_forward(models[cfg],x[idx:idx+1])
                np.testing.assert_array_equal(actual,expected)
                assert env.offset==expected_cycle
                reports.append(dict(cfg=cfg,variant=variant,image=idx,label=int(y[idx]),
                                    exact_logits=True,cycles=env.offset,cache_used=False))
            print("Fresh finite-buffer e2e",cfg,variant,"10 classes PASS",flush=True)
    # Independently exercise global DMA phase continuity against cached composition.
    for cfg in ("int4","int2"):
        for variant,cond in (("both",Conditions(dma_percent=50,pattern="burst",phase=5,ports=4,latency=3)),
                             ("fc2",Conditions(dma_percent=25,pattern="spread",phase=9,ports=8,latency=2,strategy="weight"))):
            idx=ids[0];env=Environment(cfg,variant,cond,trace=True)
            def stress_mm(A,B,bits,name):
                out=env.matmul(A,B,"lut" if name in (("fc1","fc2") if variant=="both" else (variant,)) else "gemm_hybrid",bits)
                np.testing.assert_array_equal(out.astype(np.int64),A@B)
                return out.astype(np.int64)
            actual=int_forward(models[cfg],x[idx:idx+1],matmul=stress_mm)
            np.testing.assert_array_equal(actual,int_forward(models[cfg],x[idx:idx+1]))
            composed=evaluate(cfg,variant,cond,traces[cfg])
            assert composed["cycles"]==env.offset
            assert composed["read_bytes"]==env.bus.read_bytes
            write(f"stage2/traces/{cfg}_{variant}_phase{cond.phase}.json",
                  dict(cfg=cfg,variant=variant,conditions=asdict(cond),summary=env.summary(),events=env.bus.events))
            reports.append(dict(cfg=cfg,variant=variant,image=idx,label=int(y[idx]),exact_logits=True,
                cycles=env.offset,conditions=asdict(cond),stress=True,cache_used=False,composed_phase_model_verified=True))
    write("stage2/functional_e2e.json",reports)
    return reports

def run():
    if not read("stage1/status.json")["passed"]:raise RuntimeError("Stage1 gate missing")
    begin=time.perf_counter()
    refs=preview()
    # Explanation is persisted BEFORE resource scans proceed.
    x,y,models,traces=matrices()
    e2e=functional_gate(x,y,models,refs,traces)
    specs=conditions()
    write("config/scan_conditions.json",dict(oat_first=True,scenarios=specs,
        dma_phases=list(range(16)),retuned=False,
        selected_combinations="10 predefined representative boundaries, not Cartesian product"))
    rows=[]
    raw=ROOT/"stage2/scan.jsonl";raw.parent.mkdir(parents=True,exist_ok=True)
    with raw.open("wb") as file:
        for spec in specs:
            c=Conditions(**spec["conditions"])
            phases=tuple(range(16)) if c.dma_percent else (0,)
            for phase in phases:
                cphase=replace(c,phase=phase)
                for cfg in ("int4","int2"):
                    baseline=None
                    for variant in VARIANTS:
                        row=evaluate(cfg,variant,cphase,traces[cfg])
                        row.update(scenario_id=spec["id"],family=spec["family"],factor=spec["factor"],
                                   version_manifest="stage0/versions.json",
                                   version_manifest_sha256=digest(ROOT/"stage0/versions.json"),
                                   model_sha256=read("stage0/versions.json")["model_sha256"][cfg],
                                   frozen_commit=read("stage0/versions.json")["commit"],
                                   engine_sha256=digest(ROOT/"engine.py"),
                                   profile=read("config/fixed_profiles.json")["profiles"][cfg])
                        if variant=="none":baseline=row
                        if row["feasible"] and baseline["feasible"]:
                            row["speedup"]=baseline["cycles"]/row["cycles"]
                        elif row["feasible"]:
                            row["reason"]="same-condition baseline infeasible; no speedup reported"
                        rows.append(row)
                        file.write((json.dumps(row,ensure_ascii=False,allow_nan=False)+"\n").encode("utf-8"))
            print("Scanned",spec["id"],spec["family"],"records",len(rows),flush=True)
    shape_rows=shapes()
    ranges=[]
    for spec in specs:
        for cfg in ("int4","int2"):
            for variant in VARIANTS:
                points=[r for r in rows if r["scenario_id"]==spec["id"] and r["cfg"]==cfg and r["variant"]==variant]
                valid=[r for r in points if r["speedup"] is not None]
                ranges.append(dict(scenario_id=spec["id"],cfg=cfg,variant=variant,
                    conditions=spec["conditions"],family=spec["family"],factor=spec["factor"],
                    supported=all(r["supported"] for r in points),
                    feasible=all(r["feasible"] for r in points),phases=[r["conditions"]["phase"] for r in points],
                    cycles_min=min((r["cycles"] for r in points if r["cycles"] is not None),default=None),
                    cycles_max=max((r["cycles"] for r in points if r["cycles"] is not None),default=None),
                    speedup_min=min((r["speedup"] for r in valid),default=None),
                    speedup_max=max((r["speedup"] for r in valid),default=None),
                    interpretation="all_phases_faster" if valid and all(r["speedup"]>1 for r in valid)
                        else "all_phases_no_gain" if valid and all(r["speedup"]<=1 for r in valid)
                        else "phase_dependent" if valid else "infeasible_or_unsupported"))
    write("stage2/phase_ranges.json",ranges)
    write("stage2/status.json",dict(passed=True,records=len(rows),scenarios=len(specs),
        numeric_comparisons=sum(r["numeric_equal"] is True for r in rows),
        infeasible=sum(not r["feasible"] for r in rows),
        shape_records=len(shape_rows),shape_numeric_passes=sum(r["numeric_equal"] is True for r in shape_rows),
        fresh_e2e=len(e2e),kernel_cache_entries=len(CACHE),kernel_cache_hits=CACHE_HITS,
        cache_scope="Same trace input, fixed runtime version and DMA effective phase; completed exact kernel result reused across device variants",
        retuned=False,full_10000_new_model="not_run: targeted timing regression only in stages0-2",
        rtl_simulation="not_run",synthesis="not_requested",
        elapsed_seconds=time.perf_counter()-begin,external_integrity=protect()))
    print("Stage2 PASS",len(rows),"resource records,",len(shape_rows),"shape records",flush=True)

if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument("--preview",action="store_true")
    if parser.parse_args().preview:preview()
    else:run()
