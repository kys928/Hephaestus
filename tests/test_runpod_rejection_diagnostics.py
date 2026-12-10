"""Real urllib HTTPError boundary, finite labels, no secrets or duplicate POST."""
import io
import json
import traceback
from urllib.error import HTTPError

import pytest

from hephaestus.providers.runpod.execution import (
    AmbiguousRunPodOperation, RunPodApiError, UrllibRunPodTransport,
)
from hephaestus.providers.runpod.rejection_diagnostics import (
    MAX_ERROR_BYTES, classify_error_bytes, read_http_error,
)
from test_external_allocation_recovery import _adapter, _create
from hephaestus.state.external_operation_store import EXTERNAL_OPERATIONS
from hephaestus.storage.sqlite import SQLiteStateRepository


@pytest.mark.parametrize("detail,hint", [
    ("No available GPUs in selected datacenter", "capacity_hint"),
    ("Invalid request: cmd too long", "validation_hint"),
    ("Insufficient credit balance", "funding_hint"),
    ("Permission denied", "authorization_hint"),
    ("Too many requests", "rate_limit_hint"),
    ("Image not found", "image_hint"),
    ("Volume not found", "storage_hint"),
    ("Invalid datacenter", "region_hint"),
])
def test_provider_message_categories(detail, hint):
    d = classify_error_bytes(json.dumps({"detail": detail}).encode()).as_dict()
    assert hint in d["hints"]
    assert d["authoritative"] is False


def test_unknown_echo_never_persisted():
    secret = "PRIVATE-CREDENTIAL-DO-NOT-RETAIN"
    body = json.dumps({"detail": "Invalid request: cmd too long " + secret,
                       "error": {"message": "invalid value " + secret, "token": secret},
                       "errors": [{"message": "invalid field env " + secret}],
                       "env": {"TOKEN": secret}, "requestId": secret,
                       "code": secret}).encode()
    out = classify_error_bytes(body).as_dict()
    assert set(out["fields"]) == {"command", "environment"}
    assert out["hints"] == ["validation_hint"]
    assert secret not in json.dumps(out)
    assert classify_error_bytes(json.dumps({"detail": secret}).encode()).hints == ()


@pytest.mark.parametrize("raw,kind", [
    (b"", "empty"), (b"x" * (MAX_ERROR_BYTES + 1), "oversize"),
    (b"\xff", "unreadable"), (b"<html>no available GPUs</html>", "text"),
    (b'{"detail":', "text"),
])
def test_empty_oversize_malformed_binary(raw, kind):
    d = classify_error_bytes(raw)
    assert d.body_kind == kind and d.hints == () and d.fields == ()


def test_bounded_read_and_close():
    class Body:
        closed = False
        def read(self, n):
            assert n == MAX_ERROR_BYTES + 1
            return b"x" * n
        def close(self): self.closed = True
    b = Body()
    assert read_http_error(b).body_kind == "oversize" and b.closed


def test_unreadable_body_does_not_replace_http_failure():
    class Body:
        def read(self, n): raise OSError("private body")
        def close(self): raise OSError("private close")
    assert read_http_error(Body()).body_kind == "unreadable"


def test_real_transport_suppresses_raw_http_error_trace(monkeypatch):
    secret = "SECRET-RESPONSE-AND-REASON"
    def fail(request, timeout):
        raise HTTPError(request.full_url, 400, secret, {},
                        io.BytesIO(json.dumps({"detail": "Invalid request: cmd too long " + secret}).encode()))
    monkeypatch.setattr("urllib.request.urlopen", fail)
    with pytest.raises(RunPodApiError) as caught:
        UrllibRunPodTransport().request("POST", "https://api.runpod.io/v2/pods",
                                       headers={"Authorization": "Bearer " + secret},
                                       json_body={"env": {"TOKEN": secret}})
    e = caught.value
    assert e.status_code == 400
    assert e.rejection.as_dict()["fields"] == ["command"]
    assert secret not in str(e) and secret not in repr(e.rejection)
    assert secret not in "".join(traceback.format_exception(e))


def test_400_preserves_diagnostic_and_consumes_one_post(tmp_path, monkeypatch):
    calls = []
    def fail(request, timeout):
        calls.append(request.get_method())
        if request.get_method() == "POST":
            raise HTTPError(request.full_url, 400, "private reason", {},
                            io.BytesIO(b'{"detail":"No available GPUs","env":{"SECRET":"private-value"}}'))
        return _EmptyList()
    class _EmptyList:
        status = 200
        def __enter__(self): return self
        def __exit__(self, *args): pass
        def read(self):
            return b'{"pods":[],"pagination":{"hasNextPage":false,"nextCursor":null}}'
    monkeypatch.setattr("urllib.request.urlopen", fail)
    with pytest.raises(AmbiguousRunPodOperation) as caught:
        _create(_adapter(tmp_path, UrllibRunPodTransport()))
    assert caught.value.status_code == 400
    assert caught.value.rejection.hints == ("capacity_hint",)
    assert caught.value.resumable is True
    with pytest.raises(AmbiguousRunPodOperation):
        _create(_adapter(tmp_path, UrllibRunPodTransport()))
    assert calls.count("POST") == 1
    rows = SQLiteStateRepository(tmp_path / "runpod-operations.sqlite3").all(EXTERNAL_OPERATIONS)
    assert any(row["status"] == "uncertain" for row in rows)
    assert "private-value" not in str(rows)
