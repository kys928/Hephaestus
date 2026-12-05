"""Exact pinned base image plus independently hash-locked grammar dependencies."""
import json,sys
from pathlib import Path
from importlib.metadata import version
from anvil_effective_environment import environment
from hashlib import sha256

ROOT=Path(__file__).resolve().parents[1]
def inspect(overlay):
    import xgrammar,ninja
    actual=environment(ROOT/"requirements-anvil-live.lock",overlay=overlay)
    expected=json.loads((ROOT/"configs/research/anvil_runtime_image_qualification.json").read_bytes())
    expected["packages"].update({"xgrammar":"0.1.23","ninja":"1.13.0"})
    if actual!=expected:
        diff={k:[expected["packages"].get(k),actual["packages"].get(k)] for k in expected["packages"].keys()|actual["packages"].keys() if expected["packages"].get(k)!=actual["packages"].get(k)}
        print("CTDE_ENVIRONMENT_DIFF="+json.dumps(diff,sort_keys=True),flush=True)
        raise ValueError("effective CTDE environment differs from pinned image")
    for mod in (xgrammar,ninja):
        if not Path(mod.__file__).resolve().is_relative_to(Path(overlay).resolve()):
            raise ValueError("grammar dependency outside qualified overlay")
    return {"schema":"anvil.ctde-image-qualification.v1","environment":actual,
            "grammar_lock_sha256":sha256((ROOT/"requirements-anvil-constrained-cpu.lock").read_bytes()).hexdigest()}
if __name__=="__main__":
    print("CTDE_EFFECTIVE_ENVIRONMENT="+json.dumps(inspect(Path(sys.argv[1])),sort_keys=True),flush=True)
