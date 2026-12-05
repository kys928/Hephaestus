"""Reproduce the exact evaluator replay failure on a CPU; no weights or credentials."""
from pathlib import Path
from hashlib import sha256
from urllib.request import urlopen
import json,sys,re
ROOT=Path(__file__).resolve().parents[1]
EXPECTED="sha256:2546acce2568b95aebdb1f0c648059a9aac4940dee36c1441e2fec331237c682"
ROLE="evaluator"

def stage(destination):
    entry=json.loads((ROOT/"configs/models/anvil_sequential_model_files.json").read_bytes())[ROLE]
    destination.mkdir(parents=True,exist_ok=False)
    for name,item in sorted(entry["files"].items()):
        if "safetensors" in name:continue
        if Path(name).name!=name or item["bytes"]>64*1024**2:raise ValueError("unexpected tokenizer metadata")
        with urlopen(f"https://huggingface.co/{entry['model_id']}/resolve/{entry['revision']}/{name}",timeout=60) as stream:
            raw=stream.read(item["bytes"]+1)
        if len(raw)!=item["bytes"] or sha256(raw).hexdigest()!=item["sha256"]:
            raise ValueError("exact metadata commitment differs")
        (destination/name).write_bytes(raw)
    print("CTDE_EVALUATOR_TOKENIZER_STAGED=true",flush=True)

def reproduce(destination):
    import torch
    from transformers import AutoTokenizer
    from hephaestus.production.original_cuda_identity import verified_original_roles,registry_digest
    from hephaestus.training.anvil_role_replay import OriginalRoleReplay
    assert not torch.cuda.is_available()
    torch.set_num_threads(1)
    _,contract=verified_original_roles(registry_digest())
    tok=AutoTokenizer.from_pretrained(destination,local_files_only=True,trust_remote_code=False)
    template=tok.chat_template
    pattern=r"""strftime_now\(\s*['"]%B %d, %Y['"]\s*\)"""
    if not isinstance(template,str) or len(re.findall(pattern,template))!=1:
        raise RuntimeError("pinned evaluator template does not have the expected date dependency")
    print("CTDE_EVALUATOR_DATE_DEPENDENCY=true",flush=True)
    observed={}
    for date in ("December 02, 2026","December 04, 2026"):
        tok.chat_template=re.sub(pattern,repr(date),template)
        replay=OriginalRoleReplay(ROOT,ROLE,contract,tok)
        observed[date]={"ref":replay.manifest_ref,"rows":len(replay.rows)}
    print("CTDE_EVALUATOR_DATE_REPRODUCTION="+json.dumps({"expected":EXPECTED,"observations":observed,
        "dec2_matches":observed["December 02, 2026"]["ref"]==EXPECTED,
        "dec4_differs":observed["December 04, 2026"]["ref"]!=EXPECTED},sort_keys=True),flush=True)
    if observed["December 02, 2026"]["ref"]!=EXPECTED or observed["December 04, 2026"]["ref"]==EXPECTED:
        raise RuntimeError("date drift hypothesis not reproduced")
if __name__=="__main__":
    if len(sys.argv)!=3:raise SystemExit("stage|reproduce <path>")
    {"stage":stage,"reproduce":reproduce}[sys.argv[1]](Path(sys.argv[2]))
