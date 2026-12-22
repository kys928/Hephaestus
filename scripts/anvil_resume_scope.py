"""Frozen scope and independent final-receipt checks for the one approved resume.

This module contains no provider mutation or credentials. The paid workflow is
not active by virtue of this module being present.
"""
import ast
from datetime import datetime, timezone, timedelta
from decimal import Decimal
from hashlib import sha256
import json
from pathlib import Path
import re

MISSION = "anvil-retained-resume-20261219-01"
RECOVERY = "b99b7440abf1491a9385245636890aa8097ba021"
SOURCE = "0cac5f6c272a06f4f5a4872507c9bee287ff4cf6"
IMAGE = "ghcr.io/kys928/hephaestus-anvil-runtime@sha256:101218d175fe3cd4ce71b6bc47a50708d44172ca899e53caa50dfea18f5a3cba"
AMD64 = "sha256:73377bf59d41b74a54a56d192f4b27370b613ebb7f369362470fda16559c708f"
MANIFEST_HASH = "83d3bb48012c41aac3b22612858e8f570e59a127d50545ce4c229922ebd37315"
GPU = "NVIDIA RTX PRO 6000 Blackwell Server Edition"
JOURNAL_REGION = "EU-CZ-1"
EXCLUDED_REGIONS = ("EU-CZ-1",)  # owner requested no Czech GPU allocation
PLACEMENT_POLICY = "live-catalog-global-volume-secure"
# Preserve the original one-shot allocation key across the placement repair.
ALLOCATION_REF = "sha256:6ed4e6eeb9d774e441249c023343ceb2013a9295f43ac614290d48ce27b23efb"
DISK = 600
DISK_MARGIN = Decimal("0.09")
RATE = Decimal("2.80")
COST = Decimal("6")
LEASE = 6000  # funded 100-minute lease; preserves 6-minute cleanup reserve
CLEANUP = 360
STARTUP = 300
MIN_WORK = 5400
GLOBAL = "cmw51pjsk000007l9a0mv1jga"
REGIONAL = "cviwpryzao"
BRANCH = "ops/anvil-resume-worldwide-reselect-20261222"
WORKFLOW = "anvil-autonomous-resume-20261219.yml"
QUALIFY = "anvil-resume-supervisor-cpu-20261219.yml"
APPROVAL = "configs/research/anvil_autonomous_resume_activation_20261219.json"
MAX_EXPORT = 360_000_000_000
ROLES = ("judge", "diagnosis", "planner", "controller", "evaluator")
EXISTING = {
    "judge": "sha256:de22aa4efb5492ad02a8e0c6edd2747d8dfe3a6062155127fe65c0bff67de308",
    "diagnosis": "sha256:6ea615f84e0c18e2fd994af435b6fee49e6843326a0830971c985293666ee22e",
    "planner": "sha256:bad20aa6fa09ff57653cb9ee75f8d8fc247915b12ca72cbdf528c08cdfb33178",
}
RUNTIME = "sha256:1f04f3ca5d2e88cd27621b0a348012313bf6687368fbf190bb7bcae8a8911419"
OPTIMIZER = "sha256:520cb74e29d46b535cfdf9e4f44391675f0ccaeccee6a7621b447fb0703d905f"
OPPORTUNITY = "sha256:bd99b62b5b63d9d70493939206cf908623220fb5b17d6e3b55e0470adaf17eec"

def canonical(doc):
    return json.dumps(doc, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode()

def digest(doc):
    return "sha256:" + sha256(canonical(doc)).hexdigest()

def is_ref(value):
    return isinstance(value, str) and re.fullmatch(r"sha256:[0-9a-f]{64}", value) is not None

SCOPE = {
    "schema": "anvil.autonomous-resume-scope.v1", "mission": MISSION,
    "recovery_id": RECOVERY, "source": SOURCE, "image": IMAGE, "placement_policy": PLACEMENT_POLICY, "excluded_regions": list(EXCLUDED_REGIONS),
    "journal_region": JOURNAL_REGION, "allocation_ref": ALLOCATION_REF,
    "gpu": GPU, "vram_gb": 96, "gpu_count": 1, "max_pods": 1, "disk_gb": DISK,
    "max_rate_usd": str(RATE), "max_compute_usd": str(COST), "lease_seconds": LEASE,
    "global_volume": GLOBAL, "max_persistent_bytes": MAX_EXPORT,
    "retained_rounds": 1, "protected_evaluation": False, "production_promotion": False,
}
PLAN_REF = digest(SCOPE)  # stable across activation commits and reruns

def utc_now():
    return datetime.now(timezone.utc)

def parse_time(value):
    if not isinstance(value, str):
        raise PermissionError("missing absolute deadline")
    at = datetime.fromisoformat(value)
    if at.tzinfo is None:
        raise PermissionError("naive deadline")
    return at.astimezone(timezone.utc)

def validate_activation(doc, env):
    expected = {"GITHUB_REPOSITORY": "kys928/Hephaestus",
                "GITHUB_REF": "refs/heads/" + BRANCH, "GITHUB_EVENT_NAME": "push",
                "GITHUB_RUN_ATTEMPT": "1", "GITHUB_ACTOR": "kys928"}
    if any(env.get(k) != v for k, v in expected.items()):
        raise PermissionError("not a fresh owner activation on the exact branch")
    if not re.fullmatch(r"[a-f0-9]{40}", env.get("GITHUB_SHA", "")):
        raise PermissionError("missing exact activation commit")
    if (set(doc) != {"schema", "scope", "scope_ref", "activation_authorized", "qualified_source", "qualification_run_id"}
            or doc["schema"] != "anvil.autonomous-resume-activation.v1"
            or canonical(doc["scope"]) != canonical(SCOPE) or doc["scope_ref"] != PLAN_REF
            or doc["activation_authorized"] is not True
            or not re.fullmatch(r"[a-f0-9]{40}", doc["qualified_source"])
            or type(doc["qualification_run_id"]) is not int or doc["qualification_run_id"] <= 0):
        raise PermissionError("activation does not bind exact authorized scope")

def valid_region(region):
    return (isinstance(region, str) and re.fullmatch(r"[A-Z0-9]{2,8}(?:-[A-Z0-9]{1,12}){1,4}", region) is not None
            and region not in EXCLUDED_REGIONS)

def admit_quote(account, quote, stock, *, region):
    if (quote.gpu_id != GPU or not valid_region(region) or quote.datacenter_id != region or quote.cloud != "SECURE"
            or quote.gpu_memory_gb != 96 or not stock):
        raise PermissionError("gpu_or_cloud_or_region_or_stock_mismatch")
    price = quote.price_usd_per_hour
    rate = price + DISK_MARGIN
    if not price.is_finite() or not 0 < price:
        raise PermissionError("invalid_price")
    hours = Decimal(LEASE) / Decimal(3600)
    if rate > RATE or rate * hours > COST:
        raise PermissionError("rate_exceeds_approval")
    if account.autopay_enabled is not False:
        raise PermissionError("autopay_not_disabled")
    if (not account.credit_balance_usd.is_finite() or not account.already_spending_usd_per_hour.is_finite()
            or account.already_spending_usd_per_hour < 0):
        raise PermissionError("invalid_funding_observation")
    if account.credit_balance_usd < (rate + account.already_spending_usd_per_hour) * hours + Decimal(".05"):
        raise PermissionError("prepaid_funding_insufficient")
    return rate

def worker_deadline(watchdog_start, now):
    hard = watchdog_start + timedelta(seconds=LEASE)
    work = hard - timedelta(seconds=CLEANUP)
    if not 0 <= (now-watchdog_start).total_seconds() <= 300 or (work-now).total_seconds() < MIN_WORK:
        raise PermissionError("insufficient active independent watchdog lease")
    return work, hard

def expected_worker_plan(launcher, pod_id, deadline):
    # Parse the literal plan from the pinned manual launcher instead of executing it.
    tree = ast.parse(Path(launcher).read_text())
    assignments = [node for node in ast.walk(tree) if isinstance(node, ast.Assign)
                   and any(isinstance(t, ast.Name) and t.id == "plan" for t in node.targets)]
    if len(assignments) != 1:
        raise PermissionError("manual launcher plan declaration differs")
    call = assignments[0].value
    if not (isinstance(call, ast.Call) and isinstance(call.func, ast.Attribute)
            and isinstance(call.func.value, ast.Name) and call.func.value.id == "json"
            and call.func.attr == "loads" and len(call.args) == 1 and not call.keywords
            and isinstance(call.args[0], ast.Constant) and isinstance(call.args[0].value, str)):
        raise PermissionError("manual launcher plan is not a frozen literal")
    plan = json.loads(call.args[0].value)
    if (plan["sku"] != GPU or plan["campaign"]["epochs"] != 1
            or plan["retention"]["maximum_export_bytes"] != MAX_EXPORT
            or plan["protected_evaluation"] is not False or plan["production_promotion"] is not False
            or plan["opportunity_protocol_ref"] != OPPORTUNITY):
        raise PermissionError("manual scientific scope differs")
    plan.update(pod_id=pod_id, deadline=deadline.isoformat(), training_runtime_ref=RUNTIME,
                manual_operator=True, resume=True, optimizer_profile_ref=OPTIMIZER)
    return plan

def validate_receipt(packet, *, plan, rate, region):
    if set(packet) != {"scope", "result"}:
        raise PermissionError("unexpected worker packet")
    scope, result = packet["scope"], packet["result"]
    if (scope["activation"] != RECOVERY or scope["pod_id"] != plan["pod_id"]
            or scope["plan_ref"] != digest(plan) or scope["deadline"] != plan["deadline"]
            or not valid_region(region) or scope["region_operator_declared"] != region
            or Decimal(scope["rate_operator_declared"]) != rate or Decimal(scope["max_usd"]) != COST
            or scope["max_persistent_bytes"] != MAX_EXPORT):
        raise PermissionError("manual launcher scope differs")
    if (result["schema"] != "anvil.ctde-sequential-real-result.v1"
            or result["pod_id"] != plan["pod_id"] or result["plan_ref"] != digest(plan)
            or result["gpu"] != GPU or result["seed"] != plan["campaign"]["seed"]
            or type(result["vram_bytes"]) is not int or not 96_000_000_000 <= result["vram_bytes"] <= 96*1024**3
            or result["rounds"] != 1 or len(result["result_refs"]) != 1
            or set(result["roles"]) != set(ROLES) or result["disposable"] is not False
            or result["weights_retained"] is not True or result["optimizer_retained"] is not True
            or result["production_promotion_authorized"] is not False):
        raise PermissionError("not the exact retained five-role round")
    evidence = result["evidence"]
    doc = evidence["document"]
    if (digest(doc) != evidence["sha256"] or len(canonical(doc)) != evidence["bytes"]
            or not 0 < evidence["bytes"] <= 1_500_000 or doc["scientific_claim"] is not False
            or doc["opportunity_protocol_ref"] != OPPORTUNITY
            or doc["result"]["actual_actor_optimizer_updates"] != 5
            or doc["result"]["result_ref"] != result["result_refs"][0]
            or digest({k:v for k,v in doc["result"].items() if k != "result_ref"}) != result["result_refs"][0]
            or doc["frontier"]["result_ref"] != result["result_refs"][0]
            or digest(doc["frontier"]) != doc["frontier_ref"]
            or set(doc["role_update_receipts"]) != set(ROLES)
            or set(doc["result"]["roles"]) != set(ROLES)):
        raise PermissionError("compact evidence binding differs")
    credits = doc["credit_records"]
    if (len(credits) != 5 or {x["anchor"] for x in credits.values()} != set(ROLES)
            or any(x["opportunity_protocol_ref"] != OPPORTUNITY or not x["alternatives"]
                   or x["scripted_prefix"]["scripted_actor_credit"] is not False
                   or digest(x) != ref for ref,x in credits.items())):
        raise PermissionError("cooperative credit evidence differs")
    refs = {}
    for role, row in result["roles"].items():
        receipt = doc["role_update_receipts"][role]
        rr, cp = receipt["receipt"], receipt["checkpoint"]
        result_row = doc["result"]["roles"][role]
        ref = row["checkpoint_ref"]
        if (not is_ref(ref) or (role in EXISTING and ref != EXISTING[role])
                or cp["policy_ref"] != ref or result_row["policy_ref"] != ref
                or digest(receipt) != row["receipt_ref"] or result_row["receipt_ref"] != row["receipt_ref"]
                or rr["role"] != role or rr["optimizer_updates"] != 1
                or type(rr["changed_parameters"]) is not int or rr["changed_parameters"] <= 0
                or rr["changed_parameters"] != row["changed_parameters"]
                or rr["training_runtime_ref"] != RUNTIME or rr["optimizer_profile_ref"] != OPTIMIZER
                or rr["role_replay_manifest_ref"] != plan["replay_refs"][role]
                or cp["cold_reload_verified"] is not True or row["cold_reload_verified"] is not True
                or rr["promotion_authorized"] is not False):
            raise PermissionError("role update or checkpoint evidence differs: " + role)
        refs[role] = ref
    if doc["frontier"]["current"] != refs:
        raise PermissionError("population frontier differs")
    export = result["export"]
    if (export["frontier_ref"] != doc["frontier_ref"] or export["readback_verified"] is not True
            or not is_ref(export["population_export_ref"])
            or type(export["total_bytes"]) is not int or not 0 < export["total_bytes"] <= MAX_EXPORT
            or export["destination"] != "/workspace-global/anvil-ctde-population-exports-v1/" + RECOVERY):
        raise PermissionError("retained export receipt differs")
    return {"role_refs": refs, "frontier_ref": doc["frontier_ref"], "export_ref": export["population_export_ref"]}

