"""Synthetic CPU-only exact-library loader smoke under actual inference guard.
No retained/user models, no GPU, no inference or training. Exercise the
materialize + offline snapshot + strict real Transformers/PEFT loading APIs."""
import json,os,sys,tarfile,subprocess,tempfile
from pathlib import Path
from hashlib import sha256
from types import SimpleNamespace
from anvil_landlock_staging_20261226 import restrict_inference
from anvil_posthoc_split_worker_20261226 import runtime_paths
from hephaestus.llm.certified_runtime import VerifiedRoleAdapters
MODEL="fixture/tiny"
REV="a"*40
def spec(archive):
    raw=Path(archive).read_bytes()
    return SimpleNamespace(role="judge",model_id=MODEL,revision=REV,adapter=SimpleNamespace(sha256=sha256(raw).hexdigest(),bytes=len(raw),s3_key="fixture/archive"))
def fixture_source(archive):
    class Source:
        def get_object(self,*,Bucket,Key):
            assert Bucket=="local-fixture" and Key=="fixture/archive"
            return {"Body":Path(archive).open("rb")}
    return Source()
def child(staged,work):
    staged=Path(staged);work=Path(work);archive=staged/"adapter.tar.gz";s=spec(archive)
    os.environ.update(HOME=str(work),TMPDIR=str(work),HF_HOME=str(work/"hf"),TORCH_HOME=str(work/"torch"),HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",PYTHONDONTWRITEBYTECODE="1")
    ro,exe=runtime_paths()
    guard=restrict_inference(work,Path("/dev/shm"),runtime_ro=(*ro,staged),runtime_exec=exe,require_gpu=False)
    assert guard["global_open_read_write_denied"] and guard["proc_thread_comm_verified"]
    import torch
    from huggingface_hub import snapshot_download
    from transformers import AutoModelForCausalLM
    from peft import PeftModel
    adapter=VerifiedRoleAdapters(fixture_source(archive),"local-fixture",work/"adapters").materialize(s)
    assert adapter.is_relative_to(work) and adapter.joinpath("adapter_model.safetensors").is_file()
    snap=snapshot_download(repo_id=MODEL,revision=REV,cache_dir=str(staged/"base-cache"),local_files_only=True)
    assert Path(snap).name==REV
    base=AutoModelForCausalLM.from_pretrained(snap,local_files_only=True,trust_remote_code=False,torch_dtype=torch.float32)
    merged=PeftModel.from_pretrained(base,str(adapter),is_trainable=False,local_files_only=True).merge_and_unload()
    merged.requires_grad_(False);merged.eval()
    assert not merged.training and all(not p.requires_grad for p in merged.parameters())
    strict,info=AutoModelForCausalLM.from_pretrained(staged/"trained",local_files_only=True,trust_remote_code=False,dtype=torch.float32,output_loading_info=True)
    assert not any(info.get(k) for k in ("missing_keys","unexpected_keys","mismatched_keys","error_msgs"))
    print("PASS: actual guarded local archive lock/extract/hash, offline snapshot and strict tiny Transformers/PEFT load; no forward, update or GPU")
def parent():
    from transformers import GPT2Config,GPT2LMHeadModel
    from peft import LoraConfig,get_peft_model
    with tempfile.TemporaryDirectory() as root:
        root=Path(root);staged=root/"staged";work=root/"work";staged.mkdir(mode=0o700);work.mkdir(mode=0o700)
        snap=staged/"base-cache"/"models--fixture--tiny"/"snapshots"/REV;snap.mkdir(parents=True)
        model=GPT2LMHeadModel(GPT2Config(n_embd=8,n_layer=1,n_head=1,n_positions=16,vocab_size=16))
        model.save_pretrained(snap);model.save_pretrained(staged/"trained")
        adapter_dir=root/"adapter";adapter_dir.mkdir()
        peft=get_peft_model(model,LoraConfig(r=2,lora_alpha=2,target_modules=["c_attn"],task_type="CAUSAL_LM"))
        peft.save_pretrained(adapter_dir)
        config=adapter_dir/"adapter_config.json";d=json.loads(config.read_text());d["base_model_name_or_path"]=MODEL;d["revision"]=REV;config.write_text(json.dumps(d))
        with tarfile.open(staged/"adapter.tar.gz","w:gz") as t:
            for name in ("adapter_config.json","adapter_model.safetensors"):t.add(adapter_dir/name,arcname="adapter/"+name)
        before=sha256((staged/"adapter.tar.gz").read_bytes()).hexdigest()
        subprocess.run([sys.executable,__file__,"--child",str(staged),str(work)],check=True)
        assert sha256((staged/"adapter.tar.gz").read_bytes()).hexdigest()==before
if __name__=="__main__":
    if len(sys.argv)>1:child(*sys.argv[2:])
    else:parent()
