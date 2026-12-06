"""All five exact historical replay admissions through the production worker.
Fetch only metadata, then run offline in the pinned CPU image.
"""
from pathlib import Path
from hashlib import sha256
from urllib.request import urlopen
import json,sys
ROOT=Path(__file__).resolve().parents[1]
EXPECTED={
"judge":"sha256:5175cf51c446e02aed6b4413d2bfadd976047be0dd9d4d9425bdc58760998a70",
"diagnosis":"sha256:5bf7ffd6a3fb234066ba69921d47c8873e82131daf08776f896ed79a64eca7ef",
"planner":"sha256:5ab9b177641e1921879843eed45c60d14ad5974a9339f40fc6cbaf7e19535337",
"controller":"sha256:dafeef5d4a936e246746ef74dcaa252440f4c0d32d801da3e2bcfaf7860069b8",
"evaluator":"sha256:2546acce2568b95aebdb1f0c648059a9aac4940dee36c1441e2fec331237c682"}
def stage(destination):
    entries=json.loads((ROOT/"configs/models/anvil_sequential_model_files.json").read_bytes())
    for role,entry in entries.items():
        path=destination/role
        path.mkdir(parents=True,exist_ok=False)
        for name,item in sorted(entry["files"].items()):
            if "safetensors" in name:continue
            if Path(name).name!=name or item["bytes"]>64*1024**2:raise ValueError("unexpected metadata")
            with urlopen(f"https://huggingface.co/{entry['model_id']}/resolve/{entry['revision']}/{name}",timeout=60) as stream:
                raw=stream.read(item["bytes"]+1)
            if len(raw)!=item["bytes"] or sha256(raw).hexdigest()!=item["sha256"]:
                raise ValueError("metadata commitment differs")
            (path/name).write_bytes(raw)
    print("CTDE_ALL_TOKENIZER_METADATA_VERIFIED=true",flush=True)
def verify(destination):
    import torch
    from hephaestus.schemas.anvil_ctde import ROLES
    from hephaestus.production.original_cuda_identity import verified_original_roles,registry_digest
    from anvil_ctde_sequential_worker import admit_replay
    from hephaestus.llm.anvil_ctde_prompt_date import EVALUATOR_REPLAY_DATE,freeze_sequential_template
    from transformers import AutoTokenizer
    assert not torch.cuda.is_available()
    torch.set_num_threads(1)
    _,contract=verified_original_roles(registry_digest())
    rows={}
    for role in ROLES:
        replay=admit_replay(role,destination/role,contract,EXPECTED[role])
        rows[role]={"ref":replay.manifest_ref,"rows":len(replay.rows)}
    assert sum(x["rows"] for x in rows.values())==7200
    tok=AutoTokenizer.from_pretrained(destination/"evaluator",local_files_only=True,trust_remote_code=False)
    before=tok.chat_template
    freeze_sequential_template("evaluator",tok)
    assert EVALUATOR_REPLAY_DATE in tok.chat_template and "strftime_now" not in tok.chat_template
    assert before!=tok.chat_template
    print("CTDE_SEQUENTIAL_REPLAY_REPAIR="+json.dumps({"rows":rows,"all_original_refs_match":True,"prompt_date":EVALUATOR_REPLAY_DATE,"weights_loaded":False},sort_keys=True),flush=True)
if __name__=="__main__":
    {"stage":stage,"verify":verify}[sys.argv[1]](Path(sys.argv[2]))
