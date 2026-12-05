"""Generic verified public-release artifact cache for ephemeral Linux workers.

No project code, dataset, credential values, or private experiment results.
Unique publication directory, no rename/lock assumption on object-backed mounts.
The manifest is a commit marker, never a substitute for rehashing bytes.
"""
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import sys
import time
import urllib.request
from urllib.parse import urlsplit

CHUNK = 8 * 1024 * 1024
STATUS = Path("/tmp/verified-artifact-cache-status.json")


def report(**event):
    event["epoch"] = time.time()
    tmp = STATUS.with_suffix(".tmp")
    tmp.write_text(json.dumps(event, sort_keys=True, allow_nan=False))
    tmp.replace(STATUS)


def digest(path, expected_size, phase, key):
    h = hashlib.sha256()
    n = 0
    last = 0
    with path.open("rb") as stream:
        while block := stream.read(CHUNK):
            h.update(block)
            n += len(block)
            if n > expected_size:
                raise ValueError("size exceeds expected")
            if time.monotonic() - last >= 5:
                report(state="running", phase=phase, artifact=key, bytes_done=n, bytes_total=expected_size)
                last = time.monotonic()
    if n != expected_size:
        raise ValueError("size mismatch")
    return h.hexdigest()


class SafeRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if urlsplit(newurl).scheme != "https":
            raise ValueError("insecure redirect")
        out = super().redirect_request(req, fp, code, msg, headers, newurl)
        if out is not None and urlsplit(req.full_url).netloc != urlsplit(newurl).netloc:
            out.remove_header("Authorization")
        return out


def download(artifact, target):
    token = os.environ.get("HF_TOKEN")
    if not token:
        raise RuntimeError("credential_missing")
    url = artifact["url"]
    u = urlsplit(url)
    if u.scheme != "https" or u.hostname != "huggingface.co":
        raise ValueError("unexpected artifact origin")
    req = urllib.request.Request(url, headers={"Authorization": "Bearer " + token, "Accept-Encoding": "identity"})
    n = 0
    h = hashlib.sha256()
    last = 0
    with urllib.request.build_opener(SafeRedirect()).open(req, timeout=30) as src, target.open("xb") as dst:
        if src.headers.get("Content-Encoding", "identity").lower() != "identity":
            raise ValueError("content encoding")
        while block := src.read(CHUNK):
            n += len(block)
            if n > artifact["size"]:
                raise ValueError("download oversized")
            h.update(block)
            dst.write(block)
            if time.monotonic() - last >= 5:
                report(state="running", phase="download", artifact=artifact["key"], bytes_done=n, bytes_total=artifact["size"])
                last = time.monotonic()
        dst.flush()
        os.fsync(dst.fileno())
    if n != artifact["size"] or h.hexdigest() != artifact["sha256"]:
        raise ValueError("download integrity")


def publish(artifact, source, target):
    n = 0
    last = 0
    # Unique run prefix + single writer. No POSIX rename or flock on global mount.
    with source.open("rb") as inp, target.open("xb") as out:
        while block := inp.read(CHUNK):
            out.write(block)
            n += len(block)
            if time.monotonic() - last >= 5:
                report(state="running", phase="publish", artifact=artifact["key"], bytes_done=n, bytes_total=artifact["size"])
                last = time.monotonic()
    if n != artifact["size"]:
        raise ValueError("publication size")
    if digest(target, artifact["size"], "readback", artifact["key"]) != artifact["sha256"]:
        raise ValueError("publication integrity")


def alarm(*_):
    raise TimeoutError("artifact_deadline")


def verify():
    root = Path(sys.argv[2])
    expected = sys.argv[3]
    raw = (root / "manifest.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError("manifest hash mismatch")
    manifest = json.loads(raw)
    if manifest["status"] != "ready" or len(manifest["artifacts"]) != 3:
        raise ValueError("manifest incomplete")
    signal.signal(signal.SIGALRM, alarm)
    for a in manifest["artifacts"]:
        signal.setitimer(signal.ITIMER_REAL, 1200)
        try:
            if digest(root / a["filename"], a["size"], "fresh_verify", a["key"]) != a["sha256"]:
                raise ValueError("fresh verification mismatch")
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0)
    report(state="verified",phase="fresh_verify",manifest_sha256=expected,artifact_count=3)


def copy_verify():
    root, expected, local = Path(sys.argv[2]), sys.argv[3], Path(sys.argv[4])
    raw = (root / "manifest.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError("manifest hash mismatch")
    manifest = json.loads(raw)
    if manifest["status"] != "ready" or len(manifest["artifacts"]) != 3:
        raise ValueError("manifest incomplete")
    if local.exists() or shutil.disk_usage(local.parent).free < sum(a["size"] for a in manifest["artifacts"]) + 1024**3:
        raise ValueError("local storage not eligible")
    local.mkdir(mode=0o700, exist_ok=False)
    signal.signal(signal.SIGALRM, alarm)
    for a in manifest["artifacts"]:
        signal.setitimer(signal.ITIMER_REAL, 1200)
        try:
            src = root / a["filename"]
            dest = local / "sha256" / a["sha256"] / a["filename"]
            dest.parent.mkdir(parents=True, exist_ok=False)
            publish(a, src, dest)
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0)
    report(state="verified", phase="local_materialization", manifest_sha256=expected, artifact_count=3)


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "--copy-verify":
        copy_verify()
        return
    if len(sys.argv) > 1 and sys.argv[1] == "--verify":
        verify()
        return
    mount, root, manifest = Path(sys.argv[1]), Path(sys.argv[2]), json.loads(sys.argv[3])
    start = time.monotonic()
    report(state="running", phase="preflight")
    if not any(line.split()[4] == str(mount) for line in Path("/proc/self/mountinfo").read_text().splitlines()):
        raise RuntimeError("mount_not_present")
    if root.parent != mount / "validation" or root.exists():
        raise ValueError("publication root invalid")
    sizes = [a["size"] for a in manifest]
    scratch = Path("/tmp") / root.name
    scratch.mkdir(mode=0o700, exist_ok=False)
    required = sum(sizes) + max(sizes) + 1024**3
    available = shutil.disk_usage(scratch).free
    if available < required:
        raise RuntimeError("insufficient_local_disk")
    # Prove close/reopen before large transfers; no existing data touched.
    root.mkdir(parents=True, exist_ok=False)
    probe = root / "publication-probe.bin"
    with probe.open("xb") as f:
        f.write(b"immutable-publication-probe-v1")
    if probe.read_bytes() != b"immutable-publication-probe-v1":
        raise RuntimeError("publication_probe_failed")
    signal.signal(signal.SIGALRM, alarm)
    entries = []
    for a in manifest:
        signal.setitimer(signal.ITIMER_REAL, 1200)
        try:
            t = time.monotonic()
            local = scratch / a["filename"]
            dest = root / a["filename"]
            report(state="running", phase="download", artifact=a["key"], bytes_done=0, bytes_total=a["size"])
            download(a, local)
            report(state="running", phase="publish", artifact=a["key"], bytes_done=0, bytes_total=a["size"])
            publish(a, local, dest)
            entries.append({k: a[k] for k in ("key", "filename", "size", "sha256", "revision")})
            entries[-1]["elapsed_seconds"] = round(time.monotonic()-t, 3)
            local.unlink()
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0)
    # Publish manifest only after per-artifact close and hash readback.
    receipt = {"schema":1,"status":"ready","artifacts":entries,"local_free_bytes":available,"required_local_bytes":required,"elapsed_seconds":round(time.monotonic()-start,3)}
    raw = json.dumps(receipt,sort_keys=True,allow_nan=False).encode()
    with (root/"manifest.json").open("xb") as f:
        f.write(raw)
    if (root/"manifest.json").read_bytes() != raw:
        raise RuntimeError("manifest_readback")
    report(state="ready",phase="published",manifest_sha256=hashlib.sha256(raw).hexdigest(),artifact_count=len(entries),total_bytes=sum(sizes))


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        previous = json.loads(STATUS.read_text()) if STATUS.is_file() else {}
        report(state="failed", phase=previous.get("phase","preflight"), artifact=previous.get("artifact"), failure_type=type(exc).__name__)
        sys.exit(1)
