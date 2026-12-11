"""Separate V6 receipts; V5 historical validators remain unchanged."""
import json,math,re
from hephaestus.llm.anvil_judge_numerics_receipts import finite,valid_memory
from hephaestus.llm.anvil_judge_fp32_candidate import PROFILE_REF
PHASES=("rollout","teacher_cache","joint_backward")
PREFIX="ANVIL_JUDGE_LENGTH_PHASE="
SAMPLE_PREFIX="ANVIL_JUDGE_LENGTH_SAMPLE="
from functools import lru_cache
from hephaestus.research.anvil_judge_length_coverage import frozen_opportunities, coverage_verdict, FROZEN_ROSTER_REF

@lru_cache(maxsize=1)
def roster():
    return frozen_opportunities()

def validate_sample(s,index):
    if not isinstance(s,dict) or set(s)!={"scenario_ref","prefix_ref","seed","sample_ref","prompt_tokens","tokens","finish","old_logprob","profile_ref"} or any(not ref(s[k]) for k in ("scenario_ref","prefix_ref","sample_ref")) or s["profile_ref"]!=PROFILE_REF:
        raise ValueError("sample identity")
    if not integer(s["seed"],0,2**63-1) or not integer(s["tokens"],1,384) or not integer(s["prompt_tokens"],1,8192) or s["tokens"]+s["prompt_tokens"]>8192 or s["finish"] not in ("eos","length","invalid") or not finite(s["old_logprob"]) or s["old_logprob"]>1e-5:
        raise ValueError("sample bounds")
    if not 0<=index<24:raise ValueError("sample ceiling")
    r=roster()[index]
    if (s["scenario_ref"],s["prefix_ref"],s["seed"])!=(r.spec.identity,r.prefix_ref,r.seed):raise PermissionError("frozen opportunity identity differs")
    return s

def ref(x):return isinstance(x,str) and re.fullmatch(r"sha256:[a-f0-9]{64}",x) is not None
def integer(x,lo,hi):return type(x) is int and lo<=x<=hi
def gradient(g):
    if not isinstance(g,dict) or set(g)!={"trainable_tensors","gradient_tensors","finite","nonzero","norm"}:
        raise ValueError("gradient schema")
    if not integer(g["trainable_tensors"],1,10000) or not integer(g["gradient_tensors"],0,g["trainable_tensors"]) or any(type(g[k]) is not bool for k in ("finite","nonzero")):
        raise ValueError("gradient counts")
    if g["finite"]:
        if not finite(g["norm"]) or g["norm"]<0 or g["nonzero"]!=(g["norm"]>0):raise ValueError("gradient norm")
    elif g["norm"] is not None or g["nonzero"]:raise ValueError("nonfinite gradient")
    return g["finite"] and g["nonzero"] and g["gradient_tensors"]>0
def validate_data(phase,d):
    if not isinstance(d,dict):raise ValueError("invalid receipt data")
    if phase=="rollout":
        if set(d)!={"samples","cap","roster_ref","coverage"} or d["cap"]!=384 or d["roster_ref"]!=FROZEN_ROSTER_REF or not isinstance(d["samples"],list) or len(d["samples"])!=24:raise ValueError("frozen roster")
        for i,s in enumerate(d["samples"]):validate_sample(s,i)
        if d["coverage"]!=coverage_verdict(d["samples"],roster()):raise ValueError("coverage verdict differs")
    elif phase=="teacher_cache":
        if set(d)!={"manifest_ref","cache_bytes","row_refs","input_tokens","assistant_tokens"} or d["manifest_ref"]!="sha256:5175cf51c446e02aed6b4413d2bfadd976047be0dd9d4d9425bdc58760998a70" or not integer(d["cache_bytes"],1,2**40):
            raise ValueError("teacher identity")
        if any(not isinstance(d[k],list) or len(d[k])!=4 for k in ("row_refs","input_tokens","assistant_tokens")) or len(set(d["row_refs"]))!=4 or any(not ref(r) for r in d["row_refs"]):
            raise ValueError("teacher rows")
        if any(not integer(n,1,1024) or not integer(a,1,n-1) for n,a in zip(d["input_tokens"],d["assistant_tokens"],strict=True)):raise ValueError("teacher token bounds")
    elif phase=="joint_backward":
        if set(d)!={"profile_ref","checkpoint_layers","likelihoods","cooperative_gradient","preservation_gradient","qualified","optimizer_steps"} or d["profile_ref"]!=PROFILE_REF or d["checkpoint_layers"]!=32 or d["optimizer_steps"]!=0 or type(d["qualified"]) is not bool or not isinstance(d["likelihoods"],list) or not 1<=len(d["likelihoods"])<=24:
            raise ValueError("joint schema")
        for r in d["likelihoods"]:
            if set(r)!={"tokens","absolute_delta","tolerance","within_tolerance","backward_executed"} or not integer(r["tokens"],1,384) or r["tolerance"]!=max(.1,.002*r["tokens"]):
                raise ValueError("likelihood gate")
            err=r["absolute_delta"];within=finite(err) and 0<=err<=r["tolerance"]
            if err is not None and (not finite(err) or err<0):raise ValueError("likelihood error")
            if r["within_tolerance"] is not within or r["backward_executed"] is not within:raise ValueError("backward gate")
        if d["cooperative_gradient"] is None or d["preservation_gradient"] is None:
            if d["qualified"] or d["cooperative_gradient"] is not None or d["preservation_gradient"] is not None or d["likelihoods"][-1]["within_tolerance"]:
                raise ValueError("partial joint verdict")
            return
        if len(d["likelihoods"])!=24 or not all(r["within_tolerance"] for r in d["likelihoods"]):raise ValueError("joint likelihood coverage")
        p=d["preservation_gradient"]
        if set(p)!={"rows","incoming_gradient","accumulated_gradient"} or not isinstance(p["rows"],list) or len(p["rows"])!=4:
            raise ValueError("preservation schema")
        for row in p["rows"]:
            if set(row)!={"nll","kl"} or not all(finite(v) for v in row.values()) or row["nll"]<0 or row["kl"]< -1e-5:raise ValueError("preservation loss")
        inc=p["incoming_gradient"]
        if set(inc)!={"tensors","finite","nonzero"} or not integer(inc["tensors"],0,40000) or any(type(inc[k]) is not bool for k in ("finite","nonzero")):
            raise ValueError("preservation gradient")
        co=gradient(d["cooperative_gradient"]);acc=gradient(p["accumulated_gradient"])
        passed=bool(co and acc and inc["tensors"]>0 and inc["finite"] and inc["nonzero"])
        if d["qualified"] is not passed:raise ValueError("joint verdict")
    else:raise ValueError("unknown phase")
def validate_row(r):
    if not isinstance(r,dict) or set(r)!={"phase","status","memory","seconds","data"} or r["phase"] not in PHASES or r["status"] not in ("started","completed") or not valid_memory(r["memory"]):
        raise ValueError("phase schema")
    if r["status"]=="started":
        if r["data"] is not None or r["seconds"] is not None:raise ValueError("started data")
    else:
        if not finite(r["seconds"]) or not 0<=r["seconds"]<=900:raise ValueError("phase time")
        validate_data(r["phase"],r["data"])
    return r
def emit_phase(phase,status,memory,*,data=None,seconds=None):
    row=validate_row(dict(phase=phase,status=status,memory=memory,data=data,seconds=seconds))
    print(PREFIX+json.dumps(row,sort_keys=True,allow_nan=False),flush=True)
def emit_sample(sample,index):
    validate_sample(sample,index)
    print(SAMPLE_PREFIX+json.dumps(sample,sort_keys=True,allow_nan=False),flush=True)

def collect_length(stdout):
    rows=[];samples=[];seen=set()
    for line in stdout.splitlines():
        if line.startswith(SAMPLE_PREFIX):
            if len(line)>2048 or len(rows)!=1:raise ValueError("sample phase or ceiling")
            s=validate_sample(json.loads(line[len(SAMPLE_PREFIX):]),len(samples))
            if s["sample_ref"] in seen:raise ValueError("duplicate sample")
            seen.add(s["sample_ref"]);samples.append(s)
            continue
        if not line.startswith(PREFIX):continue
        if len(rows)>=2*len(PHASES) or len(line)>40000:raise ValueError("receipt ceiling")
        row=validate_row(json.loads(line[len(PREFIX):]))
        if row["phase"]!=PHASES[len(rows)//2] or row["status"]!=("completed" if len(rows)%2 else "started"):
            raise ValueError("phase ordering")
        if rows and row["memory"]["total_bytes"]!=rows[0]["memory"]["total_bytes"]:raise ValueError("GPU identity")
        if len(rows)%2 and any(row["memory"][k]<rows[-1]["memory"][k] for k in ("peak_allocated_bytes","peak_reserved_bytes")):raise ValueError("peak regressed")
        if row["phase"]=="rollout" and row["status"]=="completed" and row["data"]["samples"]!=samples:raise ValueError("sample receipts differ")
        if row["phase"]=="joint_backward" and row["status"]=="completed":
            likelihoods=row["data"]["likelihoods"]
            if [r["tokens"] for r in likelihoods]!=[s["tokens"] for s in samples[:len(likelihoods)]]:raise ValueError("likelihood sample lengths differ")
        rows.append(row)
    return {"phase_receipts":rows,"sample_receipts":samples}

def verify_receipt_rows(phases,samples):
    """Independently replay the strict stream grammar from an envelope."""
    if not isinstance(phases,list) or len(phases)>6 or not isinstance(samples,list) or len(samples)>24:raise ValueError("receipt bounds")
    if samples and not phases:raise ValueError("samples without rollout")
    lines=[]
    for i,p in enumerate(phases):
        lines.append(PREFIX+json.dumps(p,allow_nan=False))
        if i==0:lines.extend(SAMPLE_PREFIX+json.dumps(s,allow_nan=False) for s in samples)
    out=collect_length("\n".join(lines))
    if out!={"phase_receipts":phases,"sample_receipts":samples}:raise ValueError("receipt reconstruction differs")
    return out
