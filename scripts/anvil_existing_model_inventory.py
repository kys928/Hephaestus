"""Read-only Czech S3 and private HF model inventory; no model weight reads."""
import json,os,re,sys,time
from pathlib import Path,PurePosixPath
from collections import defaultdict,Counter
from hashlib import sha256
from concurrent.futures import ThreadPoolExecutor
ROOT=Path(__file__).resolve().parents[1]
MANIFEST=json.loads((ROOT/"configs/models/anvil_sequential_model_files.json").read_bytes())
TARGETS={(r,n):f for r,e in MANIFEST.items() for n,f in e["files"].items()}
WEIGHTS={k:v for k,v in TARGETS.items() if k[1].endswith(".safetensors")}
BY_SIZE=defaultdict(list)
for k,v in TARGETS.items():BY_SIZE[v["bytes"]].append(k)
HF_REPO="DavidDulovic/hephaestus-trained-models"
BUCKET="cviwpryzao"
def matches(key,size):
    basename=PurePosixPath(key).name
    return [(role,name) for role,name in BY_SIZE.get(size,[]) if basename in (name,TARGETS[role,name]["sha256"]) or name.endswith(".safetensors") and size>10000000]
def summarize(rows,source):
    found=defaultdict(list)
    for row in rows:
        key,size=row["key"],row["size"]
        for role,name in matches(key,size):
            f=TARGETS[role,name]
            named=PurePosixPath(key).name==f["sha256"]
            sha=row.get("sha256")
            status="provider_lfs_sha256_match" if sha==f["sha256"] else "digest_named_size_match" if named else "size_candidate"
            if sha and sha!=f["sha256"]:continue
            if len(found[role,name])<20:
                found[role,name].append({"key":key,"bytes":size,"status":status})
    result={}
    for role,entry in MANIFEST.items():
        members={n:found[role,n] for n in entry["files"] if found[role,n]}
        shards={n:members[n] for n in members if n.endswith(".safetensors")}
        need=[n for n in entry["files"] if n.endswith(".safetensors")]
        result[role]={"candidate_shards":len(shards),"required_shards":len(need),
          "candidate_weight_bytes":sum(entry["files"][n]["bytes"] for n in shards),
          "required_weight_bytes":sum(entry["files"][n]["bytes"] for n in need),
          "missing_shards":[n for n in need if n not in shards],"members":members}
    return result
def s3(out):
    from hephaestus.providers.runpod.config import RunPodConfig
    from hephaestus.providers.runpod.storage import RunPodNetworkVolumeStorage
    from hephaestus.infrastructure.secrets import EnvironmentSecretsProvider
    config=RunPodConfig("EU-CZ-1",BUCKET,"https://s3api-eu-cz-1.runpod.io","https://api.runpod.io/v2")
    client=RunPodNetworkVolumeStorage.from_boto3(config,EnvironmentSecretsProvider()).client
    client.head_bucket(Bucket=BUCKET)
    # First read immutable historical inventory, then verify candidate keys live.
    historical=[]
    try:
        body=client.get_object(Bucket=BUCKET,Key="hephaestus/recovery-audit/source-inventory-43256848721.json")["Body"]
        raw=body.read(64*1024**2+1);body.close()
        if sha256(raw).hexdigest()!="046dde9ebe9a712665081794586d502de5722f7f815a61567377414b680f5fb8":raise ValueError("inventory digest differs")
        old=json.loads(raw)
        if old["source_volume_id"]!=BUCKET:raise ValueError("inventory identity differs")
        historical=[{"key":x["key"],"size":x["bytes"]} for x in old["objects"] if matches(x["key"],x["bytes"])]
    except Exception as e:print("HISTORICAL_INVENTORY_ERROR="+type(e).__name__,flush=True)
    def head(row):
        try:
            h=client.head_object(Bucket=BUCKET,Key=row["key"])
            return row if h.get("ContentLength")==row["size"] else None
        except Exception:return None
    with ThreadPoolExecutor(max_workers=12) as pool:
        verified=[r for r in pool.map(head,historical) if r]
    print("CZECH_HISTORICAL_CANDIDATES="+json.dumps(summarize(verified,"czech"),sort_keys=True),flush=True)
    if os.environ.get("CTDE_HISTORICAL_ONLY")=="1":
        report={"bucket":BUCKET,"complete":False,"historical_candidates":len(historical),"historical_live_candidates":len(verified),"roles":summarize(verified,"czech"),"read_only":True}
        out.write_text(json.dumps(report,indent=2));print("CZECH_MODEL_INVENTORY="+json.dumps(report,sort_keys=True),flush=True)
        return
    # Complete fresh list, retaining only relevant matches and aggregate sizes.
    rows={r["key"]:r for r in verified}; count=total=0;prefixes=Counter();cursor=None;seen=set();complete=False
    start=time.monotonic()
    for page in range(250):
        if time.monotonic()-start>420:break
        args={"Bucket":BUCKET,"MaxKeys":1000}
        if cursor:args["ContinuationToken"]=cursor
        data=client.list_objects_v2(**args)
        for obj in data.get("Contents",[]):
            key,size=obj["Key"],obj["Size"];count+=1;total+=size;prefixes[key.split("/")[0]]+=size
            if matches(key,size):rows[key]={"key":key,"size":size}
        if page%10==0:print(f"CZECH_LIST_PROGRESS={page+1}:{count}:{total}",flush=True)
        if not data.get("IsTruncated",False):complete=True;break
        cursor=data.get("NextContinuationToken")
        if not cursor or cursor in seen:raise ValueError("pagination invalid")
        seen.add(cursor)
    report={"bucket":BUCKET,"complete":complete,"objects":count,"listed_bytes":total,"historical_live_candidates":len(verified),"roles":summarize(rows.values(),"czech"),"read_only":True}
    out.write_text(json.dumps(report,indent=2));print("CZECH_MODEL_INVENTORY="+json.dumps(report,sort_keys=True),flush=True)
def hf(out):
    from huggingface_hub import HfApi
    token=os.environ.get("HF_TOKEN")
    if not token:raise RuntimeError("HF_TOKEN unavailable")
    api=HfApi(token=token)
    info=api.model_info(HF_REPO,files_metadata=True)
    rows=[]
    for f in info.siblings:
        if f.size is None:continue
        lfs=getattr(f,"lfs",None)
        digest=getattr(lfs,"sha256",None) if lfs else None
        rows.append({"key":f.rfilename,"size":f.size,"sha256":digest})
    report={"repo":HF_REPO,"revision":info.sha,"files":len(rows),"listed_bytes":sum(r["size"] for r in rows),"roles":summarize(rows,"hf"),"read_only":True}
    out.write_text(json.dumps(report,indent=2));print("HF_BACKUP_MODEL_INVENTORY="+json.dumps(report,sort_keys=True),flush=True)
if __name__=="__main__":
    {"s3":s3,"hf":hf}[sys.argv[1]](Path(sys.argv[2]))
