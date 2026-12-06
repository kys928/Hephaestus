"""Sequential worker diagnostics survive both transport boundaries, without raw logs."""
import importlib.util
from pathlib import Path
from subprocess import CompletedProcess
from hephaestus.providers.runpod.anvil_live_transport import WorkerOperationFailure

def test_replay_diagnostic_survives_without_raw_secrets():
    spec=importlib.util.spec_from_file_location("gateway_diagnostic",Path(__file__).resolve().parents[1]/"scripts"/"anvil_live_pod_gateway.py")
    gateway=importlib.util.module_from_spec(spec);spec.loader.exec_module(gateway)
    expected="sha256:"+"a"*64;actual="sha256:"+"b"*64
    stderr=("secret=not-for-retention\nANVIL_WORKER_EXCEPTION=PermissionError:replay_manifest_mismatch\n"
            "ANVIL_WORKER_FRAME=anvil_ctde_sequential_worker.py:45:admit_replay\n"
            f"ANVIL_REPLAY_MISMATCH=evaluator:{expected}:{actual}\n").encode()
    failed=gateway.command_failure("cuda_qualification",CompletedProcess([],1,
        b"ANVIL_WORKER_STAGE=replay_evaluator_manifest\n",stderr))
    result=WorkerOperationFailure("qualify",{"detail":failed.detail}).diagnostic
    assert result["operation_stage"]=="replay_evaluator_manifest"
    assert result["worker_exception"]=="PermissionError"
    assert result["worker_reason"]=="replay_manifest_mismatch"
    assert result["worker_frames"]==["anvil_ctde_sequential_worker.py:45:admit_replay"]
    assert result["replay_mismatch"]=={"role":"evaluator","expected":expected,"actual":actual}
    assert "secret" not in repr(result)
    bad=dict(failed.detail,worker_frames=["/root/private.py:1:secret"],replay_mismatch={"role":"evaluator","expected":"secret","actual":actual})
    sanitized=WorkerOperationFailure("qualify",{"detail":bad}).diagnostic
    assert "worker_frames" not in sanitized and "replay_mismatch" not in sanitized
