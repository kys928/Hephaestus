"""Bounded numeric receipt validation for the inactive V3 probe."""
import json,math
from hephaestus.llm.anvil_likelihood_diagnostics import MEMORY_KEYS
PHASES=("original","bf16_sdpa","bf16_eager","fp32_sdpa","fp32_eager","fresh_candidate")
PREFIX="ANVIL_NUMERICS_PHASE="
def finite(value):
    return type(value) in (float,int) and math.isfinite(value)

def valid_memory(m):
    return isinstance(m,dict) and set(m)==MEMORY_KEYS and all(type(x) is int and 0<=x<2**63 for x in m.values()) and (
        0<m["total_bytes"] and m["free_bytes"]<=m["total_bytes"] and m["allocated_bytes"]<=m["reserved_bytes"]<=m["peak_reserved_bytes"]
        and m["allocated_bytes"]<=m["peak_allocated_bytes"]<=m["peak_reserved_bytes"])

def validate_data(phase,d):
    if not isinstance(d,dict):raise ValueError("invalid measurement")
    if phase=="fresh_candidate":
        keys={"mode","precision","attention","tokens","sample_ref","sampled_total","replay_total","absolute_delta","tolerance",
              "within_tolerance","backward_executed","finite_nonzero_grad","gradient_tensor_count","checkpoint_layers"}
        if set(d)!=keys:raise ValueError("candidate schema")
        import re
        if d["mode"] not in ("full","prefix") or d["precision"] not in ("fp32","bf16") or d["attention"] not in ("eager","sdpa"):
            raise ValueError("candidate profile")
        if type(d["tokens"]) is not int or not 1<=d["tokens"]<=32 or not re.fullmatch(r"sha256:[a-f0-9]{64}",d["sample_ref"]):raise ValueError("candidate identity")
        if not all(finite(d[k]) for k in ("sampled_total","replay_total","absolute_delta","tolerance")):
            raise ValueError("candidate arithmetic")
        err=abs(d["sampled_total"]-d["replay_total"])
        tol=max(.1,.002*d["tokens"])
        if not math.isclose(d["absolute_delta"],err,abs_tol=1e-8) or d["tolerance"]!=tol or d["within_tolerance"] is not (err<=tol):
            raise ValueError("candidate verdict")
        if any(type(d[k]) is not bool for k in ("backward_executed","finite_nonzero_grad")) or (d["backward_executed"] and not d["within_tolerance"]) or (d["finite_nonzero_grad"] and not d["backward_executed"]):
            raise ValueError("candidate gradient gate")
        if any(type(d[k]) is not int or not 0<=d[k]<=10000 for k in ("gradient_tensor_count","checkpoint_layers")):
            raise ValueError("candidate counts")
        return
    common={"cached_terms","full_terms","cached_total","full_total","absolute_delta"}
    extra={"attention","tf32_matmul","tf32_cudnn","matmul_precision"} if phase=="original" else {"precision","attention","max_token_delta","layer_differences"}
    if set(d)!=common|extra:raise ValueError("matrix schema")
    a,b=d["cached_terms"],d["full_terms"]
    if not isinstance(a,list) or not isinstance(b,list) or not 1<=len(a)==len(b)<=384 or any(not finite(x) or x>1e-5 for x in a+b):
        raise ValueError("likelihood terms")
    x,y=math.fsum(a),math.fsum(b)
    if any(not finite(d[k]) for k in ("cached_total","full_total","absolute_delta")) or not all(math.isclose(d[k],v,rel_tol=1e-8,abs_tol=1e-8) for k,v in (("cached_total",x),("full_total",y),("absolute_delta",abs(x-y)))):
        raise ValueError("matrix arithmetic")
    if phase=="original":
        if d["attention"] not in ("eager","sdpa") or d["matmul_precision"] not in ("highest","high","medium") or any(type(d[k]) is not bool for k in ("tf32_matmul","tf32_cudnn")):raise ValueError("original profile")
    else:
        if phase!=d["precision"]+"_"+d["attention"] or not finite(d["max_token_delta"]) or not math.isclose(d["max_token_delta"],max(abs(x-y) for x,y in zip(a,b)),abs_tol=1e-8):raise ValueError("matrix profile")
        rows=d["layer_differences"]
        if not isinstance(rows,list) or not 1<=len(rows)<=256*8:raise ValueError("layer bound")
        seen=set()
        for row in rows:
            if not isinstance(row,dict) or set(row)!={"layer","position","max_abs","relative_l2"} or type(row["layer"]) is not int or not 0<=row["layer"]<256 or type(row["position"]) is not int or not 1<=row["position"]<=len(a) or any(not finite(row[k]) or row[k]<0 for k in ("max_abs","relative_l2")):
                raise ValueError("layer evidence")
            key=(row["layer"],row["position"])
            if key in seen:raise ValueError("duplicate layer evidence")
            seen.add(key)

def collect_numerics(stdout):
    rows=[]
    for line in stdout.splitlines():
        if not line.startswith(PREFIX):continue
        if len(line)>400000 or len(rows)>=2*len(PHASES):raise ValueError("numerics receipt bound")
        row=json.loads(line[len(PREFIX):])
        if set(row)!={"phase","status","memory","seconds","data"} or row["phase"]!=PHASES[len(rows)//2] or row["status"]!=("completed" if len(rows)%2 else "started") or not valid_memory(row["memory"]):
            raise ValueError("numerics receipt ordering or memory")
        if row["status"]=="started":
            if row["data"] is not None or row["seconds"] is not None:raise ValueError("started data")
        else:
            if not finite(row["seconds"]) or not 0<=row["seconds"]<=900:raise ValueError("phase timing")
            validate_data(row["phase"],row["data"])
        rows.append(row)
    return rows
