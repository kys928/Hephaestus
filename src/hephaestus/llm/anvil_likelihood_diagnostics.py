"""Bounded numeric evidence for an inactive Judge replay diagnostic candidate.

The ledger never records prompts, token IDs, tensors, paths or exception text.
Each completed row is emitted before the next phase; a failed/terminated worker
can return the prefix without representing it as scientific qualification.
"""
import json
import math
import re

PHASES=("same_cached_no_grad","same_full_no_grad","cold_cached_no_grad",
        "cold_full_no_grad","teacher_cache","production_full_grad_checkpointed",
        "native_full_grad_checkpointed")
PREFIX="ANVIL_JUDGE_PHASE="
MEMORY_KEYS={"allocated_bytes","reserved_bytes","peak_allocated_bytes","peak_reserved_bytes","free_bytes","total_bytes"}
ROW_KEYS={"phase","status","memory","terms","total","backward_executed","finite_nonzero_grad"}
MAX_TOKENS=384

def memory_snapshot(torch):
    torch.cuda.synchronize()
    free,total=torch.cuda.mem_get_info()
    return dict(allocated_bytes=torch.cuda.memory_allocated(),
                reserved_bytes=torch.cuda.memory_reserved(),
                peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                peak_reserved_bytes=torch.cuda.max_memory_reserved(),
                free_bytes=free,total_bytes=total)

def validate_row(row):
    if not isinstance(row,dict) or set(row)!=ROW_KEYS or row["phase"] not in PHASES or row["status"] not in ("started","completed"):
        raise ValueError("invalid phase receipt")
    m=row["memory"]
    if not isinstance(m,dict) or set(m)!=MEMORY_KEYS or any(type(v) is not int or not 0<=v<=2**63-1 for v in m.values()):
        raise ValueError("invalid memory receipt")
    if not (0<m["total_bytes"] and m["free_bytes"]<=m["total_bytes"]
            and m["allocated_bytes"]<=m["reserved_bytes"]<=m["peak_reserved_bytes"]
            and m["allocated_bytes"]<=m["peak_allocated_bytes"]<=m["peak_reserved_bytes"]):
        raise ValueError("inconsistent memory receipt")
    terms=row["terms"];total=row["total"]
    if not isinstance(terms,list) or len(terms)>MAX_TOKENS or any(type(x) not in (int,float) or not math.isfinite(x) or x>1e-5 for x in terms):
        raise ValueError("invalid likelihood terms")
    if terms:
        if type(total) not in (int,float) or not math.isfinite(total) or not math.isclose(sum(terms),total,rel_tol=1e-6,abs_tol=1e-4):
            raise ValueError("inconsistent likelihood total")
    elif total is not None:raise ValueError("empty likelihood total")
    if type(row["backward_executed"]) is not bool or type(row["finite_nonzero_grad"]) is not bool or (row["finite_nonzero_grad"] and not row["backward_executed"]):
        raise ValueError("invalid gradient receipt")
    if row["status"]=="started" or row["phase"]=="teacher_cache":
        if terms or row["backward_executed"]:raise ValueError("unexpected evidence for phase")
    elif not terms:raise ValueError("completed likelihood missing")
    if row["phase"].endswith("no_grad") and row["backward_executed"]:raise ValueError("unexpected gradient")
    return row

def collect_receipts(stdout):
    """Only parse known numeric rows; reject malformed/duplicate/reordered evidence."""
    rows=[]
    for line in stdout.splitlines():
        if not line.startswith(PREFIX):continue
        if len(line)>18000 or len(rows)>=2*len(PHASES):raise ValueError("phase evidence exceeds bound")
        row=validate_row(json.loads(line[len(PREFIX):]))
        phase=PHASES[len(rows)//2]
        status="started" if len(rows)%2==0 else "completed"
        if row["phase"]!=phase or row["status"]!=status:raise ValueError("phase order differs")
        if rows and row["memory"]["total_bytes"]!=rows[0]["memory"]["total_bytes"]:raise ValueError("GPU memory identity differs")
        rows.append(row)
    return rows

def emit_phase(phase,status,memory,*,terms=None,total=None,backward=False,finite=False,emit=print):
    row=validate_row(dict(phase=phase,status=status,memory=memory,terms=[] if terms is None else terms,
                          total=total,backward_executed=backward,finite_nonzero_grad=finite))
    emit(PREFIX+json.dumps(row,sort_keys=True,separators=(",",":"),allow_nan=False),flush=True)
    return row

SAMPLE_PREFIX="ANVIL_JUDGE_SAMPLE="
SAMPLE_KEYS={"policy_ref","sample_ref","scenario_ref","prefix_ref","sample_seed","prompt_tokens","sample_tokens","old_logprob","tolerance","finish"}

def validate_sample(sample):
    if not isinstance(sample,dict) or set(sample)!=SAMPLE_KEYS:
        raise ValueError("invalid sample evidence")
    if any(not isinstance(sample[k],str) or not re.fullmatch(r"sha256:[0-9a-f]{64}",sample[k]) for k in ("policy_ref","sample_ref","scenario_ref","prefix_ref")):
        raise ValueError("invalid sample reference")
    n=sample["sample_tokens"];p=sample["prompt_tokens"];seed=sample["sample_seed"];old=sample["old_logprob"]
    if (type(n) is not int or not 1<=n<=MAX_TOKENS or type(p) is not int or not 1<=p<=8192
            or p+n>8192 or type(seed) is not int or not 0<=seed<2**63
            or type(old) not in (int,float) or not math.isfinite(old) or old>1e-5
            or sample["tolerance"]!=max(.1,.002*n) or sample["finish"] not in ("eos","length","invalid")):
        raise ValueError("invalid sample arithmetic or bounds")
    return sample

def emit_sample(sample,emit=print):
    emit(SAMPLE_PREFIX+json.dumps(validate_sample(sample),sort_keys=True,separators=(",",":"),allow_nan=False),flush=True)

def collect_sample(stdout):
    samples=[line[len(SAMPLE_PREFIX):] for line in stdout.splitlines() if line.startswith(SAMPLE_PREFIX)]
    if not samples:return None
    if len(samples)!=1 or len(samples[0])>2048:raise ValueError("duplicate or oversized sample evidence")
    return validate_sample(json.loads(samples[0]))

def validate_receipt_list(rows,sample):
    if not isinstance(rows,list) or len(rows)>2*len(PHASES):
        raise ValueError("invalid phase list")
    if sample is not None:validate_sample(sample)
    if rows and sample is None:raise ValueError("unbound phase evidence")
    for i,row in enumerate(rows):
        validate_row(row)
        if row["phase"]!=PHASES[i//2] or row["status"]!=("completed" if i%2 else "started"):
            raise ValueError("phase order differs")
        if row["memory"]["total_bytes"]!=rows[0]["memory"]["total_bytes"]:
            raise ValueError("GPU memory identity differs")
        if row["terms"] and len(row["terms"])!=sample["sample_tokens"]:
            raise ValueError("sample token count differs")
        if i%2:
            for k in ("peak_allocated_bytes","peak_reserved_bytes"):
                if row["memory"][k]<rows[i-1]["memory"][k]:
                    raise ValueError("phase peak regressed")
    return rows
