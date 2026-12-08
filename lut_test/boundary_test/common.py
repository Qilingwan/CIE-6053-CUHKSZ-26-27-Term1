"""Isolated boundary experiment utilities; never writes outside this directory."""
from pathlib import Path
import sys, os, json, hashlib, subprocess, shutil, platform
ROOT = Path(__file__).resolve().parent
PROJECT = next((p for p in ROOT.parents if (p / ".git").exists()),
               ROOT.parent.parent if ROOT.parent.name == "lut_test" else ROOT.parent)
REF = ROOT / "reference"
sys.dont_write_bytecode = True
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
os.environ["MPLCONFIGDIR"] = str(ROOT / ".cache/matplotlib")
(ROOT/".cache/tmp").mkdir(parents=True,exist_ok=True)
os.environ["TMP"] = os.environ["TEMP"] = str(ROOT/".cache/tmp")
if str(REF) not in sys.path:
    sys.path.insert(1, str(REF))

def digest(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def write(name, value):
    p = ROOT / name
    p.parent.mkdir(parents=True, exist_ok=True)
    raw = value if isinstance(value, str) else json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False)
    temp = p.with_suffix(p.suffix + ".tmp")
    temp.write_bytes(raw.encode("utf-8"))
    temp.replace(p)

def read(name):
    return json.loads((ROOT / name).read_text(encoding="utf-8"))

def external_files():
    result = {}
    for directory, folders, names in os.walk(PROJECT):
        folders[:] = [f for f in folders if f not in (".git", "boundary_test", "__pycache__")]
        for name in names:
            p = Path(directory) / name
            result[p.relative_to(PROJECT).as_posix()] = digest(p)
    return result

def freeze():
    if not (ROOT / "stage0/protected_files.json").exists():
        write("stage0/protected_files.json", external_files())
    if not REF.exists():
        shutil.copytree(PROJECT / "lut_test/project", REF,
                        ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.tmp", "*.progress.json"))
    import importlib
    importlib.invalidate_caches()
    # Effective runtime must equal the archived committed implementation.
    pairs = []
    for folder in ("rvsim", "lenet", "demos"):
        for p in sorted((REF / folder).glob("*.py")):
            original = PROJECT / "lut_test/project" / p.relative_to(REF)
            if digest(p) != digest(original):
                raise RuntimeError(f"Working source differs from archived reference: {original}")
            pairs.append(p.relative_to(REF).as_posix())
    return pairs

def protect():
    guard = "stage0/workspace_protection.json" if (ROOT / "stage0/workspace_protection.json").exists() else "stage0/protected_files.json"
    expected = read(guard)
    current = external_files()
    if current != expected:
        changed = [p for p in set(current) | set(expected) if current.get(p) != expected.get(p)]
        raise AssertionError(f"Files outside boundary_test changed: {changed[:10]}")
    return {"files": len(expected), "outside_directory_unchanged": True}

def git(*args):
    return subprocess.check_output(["git", *args], cwd=PROJECT, text=True, encoding="utf-8").strip()

def log_command(name, command, cwd=REF):
    p = ROOT / "logs" / name
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("wb") as output:
        done = subprocess.run(command, cwd=cwd, stdout=output, stderr=subprocess.STDOUT)
    if done.returncode:
        raise RuntimeError(f"Command failed ({done.returncode}); see {p}")
    return {"command": command, "exit_code": done.returncode, "log": str(p.relative_to(ROOT))}


def begin_workspace():
    """Per-invocation guard; preserve the historical experiment snapshot."""
    write("stage0/workspace_protection.json", external_files())
