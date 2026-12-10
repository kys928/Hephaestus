"""Transport fixtures, not CUDA or model behavior evidence."""
from datetime import datetime, timedelta, timezone
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
from io import BytesIO
import json
from pathlib import Path
import tarfile
from threading import Event
from time import sleep

import pytest

from hephaestus.providers.runpod.anvil_live_transport import AnvilGatewayClient
from urllib.error import URLError

SPEC = spec_from_file_location("gateway", Path(__file__).resolve().parents[1] / "scripts/anvil_live_pod_gateway.py")
gateway = module_from_spec(SPEC)
SPEC.loader.exec_module(gateway)


def archive(name):
    blob = BytesIO()
    with tarfile.open(fileobj=blob, mode="w:gz") as t:
        member = tarfile.TarInfo(name)
        member.size = 1
        t.addfile(member, BytesIO(b"x"))
    return blob.getvalue()


def test_archive_digest_and_path_fence(tmp_path):
    raw = archive("src/example.py")
    gateway.extract_source(raw, tmp_path / "ok", sha256(raw).hexdigest())
    assert (tmp_path / "ok/src/example.py").read_bytes() == b"x"
    with pytest.raises(ValueError, match="pinned"):
        gateway.extract_source(raw, tmp_path / "bad", "0" * 64)
    bad = archive("../escape")
    with pytest.raises(ValueError, match="unsafe"):
        gateway.extract_source(bad, tmp_path / "escape", sha256(bad).hexdigest())


def test_transport_consumes_once_and_requires_predecessor(tmp_path):
    release = Event()
    calls = []
    def executor(name, raw):
        calls.append(name)
        if name == "setup":
            assert release.wait(5)
        return {"fixture": True}
    deadline = datetime.now(timezone.utc) + timedelta(minutes=1)
    g = gateway.Gateway(tmp_path / "transport", "a" * 64, deadline, executor)
    assert g.authorized("Bearer " + "a" * 64) and not g.authorized("wrong")
    with pytest.raises(PermissionError):
        g.start("qualify", b"{}")
    assert g.start("setup", b"test")
    assert not g.start("setup", b"test")
    release.set()
    for _ in range(100):
        if g.status("setup")["status"] == "complete":
            break
        sleep(.01)
    assert g.status("setup")["status"] == "complete"
    reopened = gateway.Gateway(g.root, g.token, deadline, executor)
    assert not reopened.start("setup", b"test")
    assert calls == ["setup"]


def test_lost_post_acknowledgement_does_not_retry():
    client = AnvilGatewayClient("owned1234", "a" * 64, datetime.now(timezone.utc) + timedelta(seconds=5))
    calls = []
    def request(path, raw=None):
        calls.append((path, raw))
        if raw is not None:
            raise URLError("lost ack")
        return {"status": "complete", "result": {"fixture": True}}
    client.request = request
    assert client.execute("slot-0", b"fixture") == {"fixture": True}
    assert [p for p, raw in calls if raw is not None] == ["/execute/slot-0"]


def test_failed_worker_step_reports_only_allowlisted_categories(tmp_path):
    import subprocess
    from hephaestus.providers.runpod.anvil_live_transport import WorkerOperationFailure
    stderr = b"SECRET no space left on device"
    error=gateway.command_failure("pip_install",subprocess.CompletedProcess([],1,b"",stderr))
    assert error.detail == {"step": "pip_install", "reason": "disk_exhausted", "returncode": 1,
                            "stdout_bytes": 0, "stderr_bytes": len(stderr)}
    client=AnvilGatewayClient("fixture123","a"*64,datetime.now(timezone.utc)+timedelta(seconds=5))
    client.request=lambda path,raw=None:{"status":"consumed"} if raw is not None else {"status":"failed","detail":error.detail}
    with pytest.raises(WorkerOperationFailure) as exc:
        client.execute("setup",b"fixture")
    assert exc.value.diagnostic["worker_step"]=="pip_install"
    assert exc.value.diagnostic["worker_reason"]=="disk_exhausted"
    assert "SECRET" not in json.dumps(exc.value.diagnostic)


def test_offline_setup_payload_verifies_every_locked_wheel(tmp_path):
    import zipfile
    wheel=b"exact locked wheel"
    lock=("example==1.0 --hash=sha256:"+sha256(wheel).hexdigest()+"\n").encode()
    src=BytesIO()
    with tarfile.open(fileobj=src,mode="w:gz") as t:
        member=tarfile.TarInfo("requirements-anvil-live.lock")
        member.size=len(lock)
        t.addfile(member,BytesIO(lock))
    source=src.getvalue()
    wheels=tmp_path/"input";wheels.mkdir()
    w=wheels/"example-1.0-py3-none-any.whl";w.write_bytes(wheel)
    payload=gateway.make_setup_payload(source,wheels,lock)
    out=tmp_path/"output";out.mkdir()
    srcdir,wheelhouse=gateway.extract_setup_payload(payload,out,sha256(source).hexdigest(),
                    sha256(lock).hexdigest(),sha256(payload).hexdigest())
    assert (srcdir/"requirements-anvil-live.lock").read_bytes()==lock
    assert (wheelhouse/w.name).read_bytes()==wheel
    w.write_bytes(b"tampered")
    with pytest.raises(ValueError,match="wheel bytes"):
        gateway.make_setup_payload(source,wheels,lock)
    w.unlink()
    with pytest.raises(ValueError,match="incomplete"):
        gateway.make_setup_payload(source,wheels,lock)
    with pytest.raises(ValueError,match="pinned"):
        gateway.extract_setup_payload(payload,tmp_path/"bad",sha256(source).hexdigest(),
                     sha256(lock).hexdigest(),"0"*64)


def test_pep668_failure_classification():
    import subprocess
    error=gateway.command_failure("pip_install",subprocess.CompletedProcess([],1,b"",b"error: externally-managed-environment"))
    assert error.detail["step"] == "pip_install"
    assert error.detail["reason"] == "externally_managed_environment"


def test_cuda_subprocess_failure_keeps_stage_and_type_without_raw_data():
    import subprocess
    from hephaestus.providers.runpod.anvil_live_transport import WorkerOperationFailure

    stdout = b"ANVIL_WORKER_STAGE=planner_load\nprivate model input\n"
    stderr = b"secret path\nANVIL_WORKER_EXCEPTION=OutOfMemoryError:cuda_out_of_memory\n"
    child_failure = gateway.command_failure("cuda_qualification", subprocess.CompletedProcess([], 1, stdout, stderr))
    observed = WorkerOperationFailure("qualify", {"detail": child_failure.detail}).diagnostic
    assert observed["operation_stage"] == "planner_load"
    assert observed["worker_exception"] == "OutOfMemoryError"
    assert observed["worker_reason"] == "cuda_out_of_memory"
    assert observed["stderr_bytes"] == len(stderr)
    assert "secret path" not in json.dumps(observed)
    assert "private model input" not in json.dumps(observed)


def test_prebuilt_payload_extracts_without_package_manager(tmp_path):
    lock=b"fixture lock"
    def tar(files):
        b=BytesIO()
        with tarfile.open(fileobj=b,mode="w:gz") as t:
            for name,data in files.items():
                member=tarfile.TarInfo(name);member.size=len(data)
                t.addfile(member,BytesIO(data))
        return b.getvalue()
    src=tar({"requirements-anvil-live.lock":lock})
    overlay=tar({"example/__init__.py":b"x=1","example-1.0.dist-info/METADATA":b"Name: example"})
    payload=gateway.make_prebuilt_payload(src,overlay)
    root=tmp_path/"ok";root.mkdir()
    source,packages=gateway.extract_prebuilt_payload(payload,root,sha256(src).hexdigest(),
                    sha256(lock).hexdigest(),sha256(payload).hexdigest())
    assert (packages/"example/__init__.py").read_bytes()==b"x=1"
    bad=gateway.make_prebuilt_payload(src,tar({"../escape":b"x"}))
    root=tmp_path/"bad";root.mkdir()
    with pytest.raises(ValueError,match="unsafe"):
        gateway.extract_prebuilt_payload(bad,root,sha256(src).hexdigest(),sha256(lock).hexdigest(),sha256(bad).hexdigest())


def test_overlay_packaging_requires_runner_ownership_and_normalizes_archive(tmp_path, monkeypatch):
    import os

    monkeypatch.syspath_prepend(str(Path(SPEC.origin).parent))
    from anvil_build_overlay import package_overlay

    overlay = tmp_path / "overlay"
    overlay.mkdir()
    entry = overlay / "module.py"
    entry.write_text("value = 1\n")
    uid, gid = os.geteuid(), os.getegid()
    archive_one = tmp_path / "one.tar.gz"
    archive_two = tmp_path / "two.tar.gz"
    assert package_overlay(overlay, archive_one, uid=uid, gid=gid) == entry.stat().st_size
    os.utime(entry, (10_000, 10_000))
    package_overlay(overlay, archive_two, uid=uid, gid=gid)
    assert archive_one.read_bytes() == archive_two.read_bytes()
    with pytest.raises(PermissionError, match="owned by the build runner"):
        package_overlay(overlay, tmp_path / "foreign.tar.gz", uid=uid + 1, gid=gid)
