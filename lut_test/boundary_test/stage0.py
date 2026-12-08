"""Hash-audited reuse and fresh reproduction of the immutable ISA baseline."""
from common import *
import importlib.metadata as md
import time

PROFILES = {
    "int4": {"bits": 4, "group": 8, "physical_lookup_lanes": 16, "builder_lanes": 4, "max_n": 128},
    "int2": {"bits": 2, "group": 4, "physical_lookup_lanes": 16, "builder_lanes": 1, "max_n": 128},
}
EXPECTED = {
    "int4": {"none": 58029, "fc1": 57326, "fc2": 57758, "both": 57055},
    "int2": {"none": 53866, "fc1": 53696, "fc2": 53758, "both": 53588},
}

def run():
    begin = time.perf_counter()
    pairs = freeze()
    import numpy as np
    from lenet.data import _read
    from lenet.quant import int_forward
    from rvsim.kernels import run_matmul
    import pickle
    from result_checks import validate_report_inputs
    validate_report_inputs()  # Read-only preflight on archived original records.
    records = [
        REF / "results/lut_rvsim/full_10000.json",
        REF / "results/lut_rvsim/single_10000.json",
    ]
    evidence = [json.loads(p.read_text(encoding="utf-8")) for p in records]
    for entry in evidence:
        for path, sha in entry["source_sha256"].items():
            assert digest(REF / path) == sha, path
        for path, sha in entry["dataset_sha256"].items():
            assert digest(REF / "data/mnist" / path) == sha, path
    full, singles = evidence
    assert {(c["cfg"],c["selected_lut_layer"]) for c in singles["cases"]} == {(c,l) for c in PROFILES for l in ("fc1","fc2")}
    for cfg in PROFILES:
        baseline=full["configs"][cfg]
        assert baseline["images"]==10000 and baseline["full_test_set"] and baseline["exact_logits"]
        assert baseline["model_sha256"]==digest(REF/f"checkpoints/int_qat_{cfg}.pkl")
        assert baseline["lut_matmul_cycles"]==EXPECTED[cfg]["both"]
        for case in singles["cases"]:
            if case["cfg"]==cfg:
                assert case["images"]==10000 and case["full_test_set"] and case["exact_logits"]
                assert case["model_sha256"]==baseline["model_sha256"]
                assert case["matmul_cycles"]==EXPECTED[cfg][case["selected_lut_layer"]]
                assert case["accuracy"]==baseline["accuracy"]
    source = {str(p.relative_to(REF).as_posix()): digest(p)
              for folder in ("rvsim", "lenet", "demos")
              for p in sorted((REF / folder).glob("*.py"))}
    models = {cfg: digest(REF / f"checkpoints/int_qat_{cfg}.pkl") for cfg in PROFILES}
    datasets = {p.name: digest(p) for p in sorted((REF / "data/mnist").glob("*.gz"))}
    tool_versions = {"python": platform.python_version(), "python_executable": sys.executable,
                     "numpy": np.__version__, "matplotlib": md.version("matplotlib"),
                     "git": subprocess.check_output(["git", "--version"], text=True).strip()}
    for tool in ("iverilog", "gtkwave", "verilator", "yosys"):
        tool_versions[tool] = {"path": shutil.which(tool), "executed": False}
    snapshot_blob = git("rev-parse", "HEAD:lut_test/project/rvsim/lut.py")
    versions = dict(commit=git("rev-parse", "HEAD"), remote=git("remote", "get-url", "origin"),
                    effective_source="frozen lut_test/project; working runtime Python files match",
                    commit_blob_lut=snapshot_blob, source_sha256=source, model_sha256=models,
                    dataset_sha256=datasets, tools=tool_versions,
                    git_status=git("status", "--short"), new_training=False,
                    original_report_preflight=True,
                    full_validation_reused=[{"path": p.relative_to(REF).as_posix(), "sha256": digest(p)}
                                            for p in records])
    rows = []
    x = _read("t10k-images-idx3-ubyte")[:1].astype(np.float32) / 255
    for cfg in PROFILES:
        with (REF / f"checkpoints/int_qat_{cfg}.pkl").open("rb") as file:
            model = pickle.load(file)
        trace = []
        int_forward(model, x, trace=trace)
        for selected in ("none", "fc1", "fc2", "both"):
            layers = {}
            for name, A, B, bits in trace:
                mode = "lut" if name in (("fc1","fc2") if selected == "both" else (selected,)) else "gemm_hybrid"
                actual, stats = run_matmul(A,B,mode,bits)
                np.testing.assert_array_equal(actual.astype(np.int64), A @ B)
                layers[name] = {"mode":mode, **stats.as_dict()}
            total = sum(v["cycles"] for v in layers.values())
            assert total == EXPECTED[cfg][selected], (cfg, selected, total, EXPECTED[cfg][selected])
            rows.append(dict(cfg=cfg, variant=selected, cycles=total, expected=EXPECTED[cfg][selected],
                             reproduced=True, numeric_equal=True, layers=layers,
                             evidence_level="instruction_level_simulation"))
    write("config/fixed_profiles.json", dict(profiles=PROFILES, stream_k=8,
        gemm_stream_buffers=2, lut_table_buffers=2, lut_weight_buffers=2,
        lookup_max_latency=3, lookup_pipeline_register_bytes=176, max_n=128, active_lookup_lanes=16, lookup_latency=1, lookup_initiation_interval=1,
        memory_budgets=[256,1024,2048,4096], dma_period=16, dma_phases=list(range(16)),
        retuned=False, variant_order=["none","fc1","fc2","both"]))
    write("stage0/versions.json", versions)
    write("stage0/baselines.json", rows)
    write("stage0/status.json", dict(passed=True, historical_cycles_reproduced=True,
                                    full_validation_reused=True, fresh_images=1,
                                    elapsed_seconds=time.perf_counter()-begin,
                                    external_integrity=protect()))
    print("Stage 0 PASS: all eight historical totals reproduced; evidence hashes valid.", flush=True)
