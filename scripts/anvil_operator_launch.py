"""Validate one operator authorization and its CPU and provider prerequisites."""

import json
import os
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory

from anvil_global_audit_control import GITHUB, read_json
from anvil_neon_bootstrap import connect_runtime, verify_runtime
from hephaestus.infrastructure.secrets import EnvironmentSecretsProvider
from hephaestus.providers.runpod.anvil_dynamic_placement import discover
from hephaestus.providers.runpod.anvil_launch_journal import AnvilLaunchJournal
from hephaestus.providers.runpod.anvil_live_lease import GLOBAL, REGIONAL, REGION, AnvilPodIdentity
from hephaestus.providers.runpod.config import RunPodConfig
from hephaestus.providers.runpod.cost_intelligence import ReadOnlyRunPodPricing
from hephaestus.providers.runpod.execution import RunPodExecutionAdapter
from hephaestus.providers.runpod.anvil_placement_diagnostics import safe_failure
from hephaestus.providers.runpod.storage import RunPodNetworkVolumeStorage
from hephaestus.schemas.anvil_operator_launch import AnvilOperatorLaunch
from hephaestus.state.anvil_postgres import PostgresAnvilState

ROOT = Path(__file__).resolve().parents[1]
BUNDLE = ROOT / "configs/research/anvil_diagnosis_planner_first_live_v1.json"
SCIENTIFIC_BUNDLE = ROOT / "configs/research/anvil_diagnosis_planner_scientific_v2.json"
AUTHORIZATION = ROOT / "configs/research/anvil_operator_launch.json"
SOURCE_PATHS = (
    "src", "scripts", "configs/models", "docs/evidence/role-model-stack-v1/certification.json",
    "requirements-anvil-live.lock", "configs/research/anvil_runtime_image_qualification.json",
    str(BUNDLE.relative_to(ROOT)), str(SCIENTIFIC_BUNDLE.relative_to(ROOT)),
)


def bundle_for_plan(plan_ref):
    matches = [json.loads(path.read_bytes()) for path in (BUNDLE, SCIENTIFIC_BUNDLE)]
    matches = [bundle for bundle in matches if bundle["plan"]["ref"] == plan_ref]
    if len(matches) != 1 or matches[0].get("execution_authorized") is not False:
        raise PermissionError("launch does not select exactly one supported frozen input bundle")
    from hephaestus.control.anvil_live import digest
    if digest(matches[0]["plan"]["document"]) != plan_ref:
        raise PermissionError("selected frozen plan digest differs")
    return matches[0]


def require_operator_launch(*, qualified=True):
    if any(os.environ.get(key) != value for key, value in {
        "GITHUB_REPOSITORY": "kys928/Hephaestus",
        "GITHUB_REF": "refs/heads/feature/anvil-integration",
        "GITHUB_ACTOR": "kys928",
        "GITHUB_EVENT_NAME": "push",
        "GITHUB_RUN_ATTEMPT": "1",
    }.items()):
        raise PermissionError("fresh operator launch on the authorized integration branch required")
    launch = AnvilOperatorLaunch.read(AUTHORIZATION)
    if (
        launch.global_volume != GLOBAL
        or launch.regional_volume != REGIONAL
        or (qualified and launch.cpu_run_id is None)
    ):
        raise PermissionError("launch scope or required CPU qualification differs")
    bundle_for_plan(launch.plan_ref)
    return launch


def qualify_artifact_source(launch):
    run = read_json(f"{GITHUB}/actions/runs/{launch.cpu_run_id}", os.environ["GITHUB_TOKEN"])
    commit = run["head_sha"]
    if (
        run.get("conclusion") != "success" or run.get("event") != "push"
        or run.get("head_branch") != "feature/anvil-integration"
        or run.get("path") != ".github/workflows/anvil-prebuilt-overlay-qualification.yml"
        or not re.fullmatch(r"[0-9a-f]{40}", commit)
    ):
        raise PermissionError("referenced CPU qualification did not pass on the integration branch")
    subprocess.run(["git", "fetch", "--no-tags", "--depth=1", "origin", commit], cwd=ROOT, check=True)
    subprocess.run(["git", "diff", "--quiet", commit, "HEAD", "--", *SOURCE_PATHS], cwd=ROOT, check=True)
    with Path(os.environ["GITHUB_OUTPUT"]).open("a", encoding="utf-8") as output:
        output.write(f"run_id={launch.cpu_run_id}\n")
    print(f"ANVIL_CPU_QUALIFICATION_SOURCE={commit}", flush=True)


def preflight(launch):
    """Read existing authenticated state and placement without allocating or writing."""
    config = RunPodConfig(REGION, REGIONAL, "https://s3api-eu-cz-1.runpod.io", "https://api.runpod.io/v2")
    s3 = RunPodConfig("EU-CZ-1", REGIONAL, config.s3_endpoint_url, config.api_base_url)
    secrets = EnvironmentSecretsProvider()
    identity = AnvilPodIdentity(os.environ["GITHUB_SHA"])
    storage = RunPodNetworkVolumeStorage.from_boto3(s3, secrets)
    storage.head_volume()
    journal = AnvilLaunchJournal(storage.client, REGIONAL, identity.marker, launch)
    with TemporaryDirectory(prefix="anvil-operator-preflight-") as root:
        provider = RunPodExecutionAdapter(config, secrets, state_root=Path(root))
        journal.verify_previous(provider)
        if journal.allocation_intent(launch.plan_ref) is not None or identity.discover(provider):
            raise PermissionError("launch already consumed or exact worker still exists")
    bundle = bundle_for_plan(launch.plan_ref)
    investigation = bundle["plan"]["document"]["investigation"]
    verify_runtime(investigation)
    board = PostgresAnvilState(connect_runtime, investigation, 1, lambda _: False, lambda *_: False)
    board.replay(investigation, expected_frontier=bundle["expected_initial_frontier"])
    print("ANVIL_OPERATOR_PREFLIGHT_CLOSURE=" + json.dumps({
        "execution_id": launch.execution_id, "previous_pod": launch.predecessor.pod_id,
        "previous_pod_absent": True, "previous_review_signature_verified": True,
        "fresh_intent_unconsumed": True, "hosted_initial_frontier_verified": True,
    }, sort_keys=True), flush=True)
    pricing = ReadOnlyRunPodPricing(bearer_token=os.environ["RUNPOD_API_KEY"])
    candidates = discover(pricing, lambda document: print(
        "ANVIL_OPERATOR_PREFLIGHT_PLACEMENT=" + json.dumps(document, sort_keys=True), flush=True
    ), lease_seconds=launch.lease_seconds, budget=launch.budget)
    print(f"ANVIL_OPERATOR_PREFLIGHT_CANDIDATES={len(candidates)}", flush=True)


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode not in {"preflight", "qualification"}:
        raise SystemExit("expected preflight or qualification")
    try:
        if mode == "preflight":
            preflight(require_operator_launch(qualified=False))
        else:
            qualify_artifact_source(require_operator_launch())
    except Exception as error:
        print("ANVIL_OPERATOR_LAUNCH_FAILURE=" + json.dumps(safe_failure(mode, error), sort_keys=True), flush=True)
        raise SystemExit(1) from None
