"""Read only public pinned HF file metadata for all five original roles."""
from hashlib import sha256
from pathlib import Path
import json,re
from urllib.request import urlopen
ROOT=Path(__file__).resolve().parents[1]
HF="https://huggingface.co"
AUX={"config.json","generation_config.json","tokenizer.json","tokenizer_config.json",
     "special_tokens_map.json","chat_template.jinja","tekken.json","processor_config.json",
     "params.json","vocab.json","merges.txt","tokenizer.model","added_tokens.json",
     "model.safetensors.index.json"}

def read(url,limit):
    with urlopen(url,timeout=45) as stream:data=stream.read(limit+1)
    if len(data)>limit:raise ValueError("metadata bound exceeded")
    return data

def build():
    registry=json.loads((ROOT/"configs/models/hephaestus_role_model_stack_v1.json").read_bytes())["roles"]
    previous=json.loads((ROOT/"configs/models/anvil_priority_model_files.json").read_bytes())
    output={}
    for role,entry in sorted(registry.items()):
        model,revision=entry["model_id"],entry["revision"]
        if not re.fullmatch(r"[a-f0-9]{40}",revision):raise ValueError("nonimmutable revision")
        tree=json.loads(read(f"{HF}/api/models/{model}/tree/{revision}",2<<20))
        files={}
        for item in tree:
            name=item["path"]
            is_weight=bool(re.fullmatch(r"model(?:-\d{5}-of-\d{5})?\.safetensors",name))
            if name not in AUX and not is_weight:continue
            if item.get("type")!="file" or name in files:raise ValueError("unexpected upstream file metadata")
            length=item["size"]
            if type(length) is not int or not 0<length<=20_000_000_000:
                raise ValueError("invalid upstream file length")
            if item.get("lfs"):
                if item["lfs"]["size"]!=length:raise ValueError("LFS size mismatch")
                checksum=item["lfs"]["oid"]
            else:
                if is_weight or length>64<<20:raise ValueError("unsupported payload metadata")
                raw=read(f"{HF}/{model}/resolve/{revision}/{name}",length)
                if len(raw)!=length:raise ValueError("pinned metadata length mismatch")
                checksum=sha256(raw).hexdigest()
            if not re.fullmatch(r"[a-f0-9]{64}",checksum):raise ValueError("invalid digest")
            files[name]={"bytes":length,"sha256":checksum}
        weights={n for n in files if n.endswith(".safetensors")}
        if not {"config.json","tokenizer_config.json"}<=set(files) or not weights or not (
            {"tokenizer.json","tekken.json","tokenizer.model"}&set(files)):
            raise ValueError("incomplete offline model file roster")
        if weights!={"model.safetensors"}:
            name="model.safetensors.index.json"
            if name not in files:raise ValueError("sharded model index absent")
            index_raw=read(f"{HF}/{model}/resolve/{revision}/{name}",files[name]["bytes"])
            if sha256(index_raw).hexdigest()!=files[name]["sha256"]:raise ValueError("index digest differs")
            if set(json.loads(index_raw)["weight_map"].values())!=weights:raise ValueError("weight roster differs")
        if role in previous:
            if any(files.get(n)!=value for n,value in previous[role]["files"].items()):
                raise ValueError("previous qualified pair manifest differs")
            # Retain exact previously qualified file roster.
            files=previous[role]["files"]
        output[role]={"model_id":model,"revision":revision,"files":files,
                       "payload_bytes":sum(x["bytes"] for x in files.values())}
    return output
if __name__=="__main__":
    print("CTDE_SEQUENTIAL_MODELS="+json.dumps(build(),sort_keys=True,separators=(",",":")),flush=True)
