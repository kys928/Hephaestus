"""Read-only input archive audit, private extracted output, sanitized public receipt."""
import csv, hashlib, io, json, math, re, sys, tarfile
from pathlib import Path
from collections import Counter

def sha(b): return hashlib.sha256(b).hexdigest()
def need(x,reason):
    if not x: raise ValueError(reason)
def audit(root,selector,output):
    # Match exactly one operator-specified hashed run basename; never enumerate contents in logs.
    roots=[p for p in root.glob("*/*") if p.is_dir() and sha(p.name.encode())==selector]
    need(len(roots)==1,"run_identity")
    path=roots[0]
    archive=path/"evidence.tar.gz"
    need(archive.stat().st_size<=64*1024*1024,"archive_size")
    raw=archive.read_bytes()
    checks=(path/"SHA256SUMS").read_text().splitlines()
    need(len(checks)==1 and re.fullmatch(r"[a-f0-9]{64}  evidence\.tar\.gz",checks[0]),"checksum_format")
    need(sha(raw)==checks[0].split()[0],"archive_digest")
    with tarfile.open(fileobj=io.BytesIO(raw),mode="r:gz") as t:
        def read(name):
            m=t.getmember("evidence/"+name)
            need(m.isfile() and m.size<=8*1024*1024,"member_type_size")
            f=t.extractfile(m)
            need(f is not None,"missing_member")
            return f.read()
        csv_bytes=read("profile.csv")
        rows=list(csv.DictReader(io.StringIO(csv_bytes.decode())))
        mode=read("mode.txt").decode().strip()
        commit=read("duplex-commit.txt").decode().strip()
        need(mode=="profile-only" and re.fullmatch("[0-9a-f]{40}",commit),"source_mode")
        need(read("exit-code.txt").strip()==b"0","exit_status")
        need(not read("git-status.txt").strip(),"dirty_source")
        need(len(rows)==27,"row_count")
        expected={(s,f) for s in ("temporal","depth","joint") for f in (128,256,512)}
        groups=Counter()
        records=[]
        for row in rows:
            s=row["stage"]; f=int(row["frames"]); u=int(row["update"])
            need((s,f) in expected and 1<=u<=3 and row["cell"]==f"profile-{s}-{f}","cell_identity")
            need(row["status"]=="passed" and row["skipped"]=="False" and int(row["accumulation"])==8,"update_status")
            for key in ("elapsed_seconds","grad_norm","input_frames_per_second","audio_seconds_per_second","active_targets_per_second","peak_allocated_bytes","peak_reserved_bytes"):
                v=float(row[key]);need(math.isfinite(v) and v>0,"invalid_metric")
            need(int(row["peak_allocated_bytes"])<=int(row["peak_reserved_bytes"])<=47667740672,"memory_bounds")
            groups[(s,f,u)]+=1
        need(set(groups)=={(s,f,u) for s,f in expected for u in (1,2,3)} and all(v==1 for v in groups.values()),"matrix_coverage")
        for s,f in sorted(expected):
            result=json.loads(read(f"profile-{s}-{f}/result.json"))
            need(result["status"]=="passed" and result["mode"]=="cell" and result["stage"]==s and result["frames"]==f and result["accumulation"]==8 and result["synthetic_only"] is True,"result_identity")
            need(result["gpu"]=="NVIDIA L40S" and result["gpu_memory_bytes"]==47667740672 and result["cuda"]=="12.8","device_identity")
            need(result["base_parameters"]==8371408896 and result["adapter_parameters"]=={"temporal":272629760,"depth":51118080},"inventory")
            for k in ("zero_update_exact","frozen_base_unchanged","frozen_codec_unchanged","empty_batch_skipped","base_rollback_exact"):need(result[k] is True,"invariant")
            need(len(result["updates"])==3,"update_count")
            for i,update in enumerate(result["updates"],1):
                row=next(r for r in rows if r["cell"]==f"profile-{s}-{f}" and int(r["update"])==i)
                for k,v in update.items():
                    need(k in row,"missing_metric")
                    if v is None:need(row[k]=="","null_mismatch")
                    elif isinstance(v,bool):need(row[k]==str(v),"bool_mismatch")
                    elif isinstance(v,(int,float)):need(float(row[k])==float(v),"metric_mismatch")
                    else:need(row[k]==v,"value_mismatch")
            records.append(dict(stage=s,frames=f,peak_reserved_bytes=max(u["peak_reserved_bytes"] for u in result["updates"]),warm_audio_s_per_s=sum(u["audio_seconds_per_second"] for u in result["updates"][1:])/2))
        receipt=dict(schema=1,status="verified",source_run=path.name,source_archive_sha256=sha(raw),profile_sha256=sha(csv_bytes),source_commit=commit,mode=mode,cells=9,updates=27,records=records)
    output.mkdir(parents=False,exist_ok=False)
    (output/"profile.csv").write_bytes(csv_bytes)
    (output/"audit.json").write_text(json.dumps(receipt,sort_keys=True,indent=2)+"\n")
    need((output/"profile.csv").read_bytes()==csv_bytes,"output_readback")
    # Public workflow receives no raw CSV, values, names or private paths.
    print(json.dumps({"verified":True,"cells":9,"updates":27,"archive_sha256":sha(raw),"profile_sha256":sha(csv_bytes),"audit_sha256":sha((output/"audit.json").read_bytes())},sort_keys=True))
if __name__=="__main__":
    try: audit(Path(sys.argv[1]),sys.argv[2],Path(sys.argv[3]))
    except Exception as e:
        print("AUDIT_FAILED="+(str(e) if isinstance(e,ValueError) and re.fullmatch("[a-z_]+",str(e)) else type(e).__name__))
        sys.exit(1)
