"""Retain the exact bounded failure class, substage, frames and mismatch scalars."""
import importlib.util
from pathlib import Path
from subprocess import CompletedProcess
from hephaestus.providers.runpod.anvil_live_transport import WorkerOperationFailure

def test_distributed_likelihood_diagnostics():
    spec=importlib.util.spec_from_file_location("gateway_diagnostic",Path(__file__).resolve().parents[1]/"scripts"/"anvil_live_pod_gateway.py")
    gateway=importlib.util.module_from_spec(spec);spec.loader.exec_module(gateway)
    stderr=(b"secret=not-for-retention\nANVIL_WORKER_EXCEPTION=ValueError:likelihood_replay_mismatch\n"
            b"ANVIL_WORKER_FRAME=anvil_ctde_gpu_worker.py:65:sample_record\n"
            b'ANVIL_LIKELIHOOD_MISMATCH={"role":"diagnosis","tokens":100,"error":0.5,"tolerance":0.2}\n')
    failure=gateway.command_failure("cuda_qualification",CompletedProcess([],1,b"ANVIL_WORKER_STAGE=diagnosis_likelihood\n",stderr))
    result=WorkerOperationFailure("qualify",{"detail":failure.detail}).diagnostic
    assert result["operation_stage"]=="diagnosis_likelihood"
    assert result["worker_exception"]=="ValueError"
    assert result["worker_reason"]=="likelihood_replay_mismatch"
    assert result["worker_frames"]==["anvil_ctde_gpu_worker.py:65:sample_record"]
    assert result["likelihood_mismatch"]=={"role":"diagnosis","tokens":100,"error":.5,"tolerance":.2}
    assert "secret" not in repr(result)
    for row in ({"role":"diagnosis","tokens":100,"error":"secret","tolerance":.2},
                {"role":"diagnosis","tokens":100,"error":.1,"tolerance":.2},
                {"role":"diagnosis","tokens":100,"error":.5,"tolerance":.9}):
        bad=dict(failure.detail,likelihood_mismatch=row)
        assert "likelihood_mismatch" not in WorkerOperationFailure("qualify",{"detail":bad}).diagnostic
    assert gateway.diagnostic_reason(b"masked likelihood replay differs","nonzero_exit")=="likelihood_replay_mismatch"
    assert gateway.diagnostic_reason(b"sampled token outside grammar","nonzero_exit")=="grammar_mask_mismatch"
