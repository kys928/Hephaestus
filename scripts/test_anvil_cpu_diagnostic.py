"""Offline regression for the CPU diagnostic. No provider credentials or allocation."""
import os
import unittest
from unittest.mock import patch

import anvil_cpu_diagnostic as d


class DiagnosticTest(unittest.TestCase):
    def setUp(self):
        self.m = d.manifest()
        self.inventory = {
            "mount_verified": True,
            "payload_hashes_verified": False,
            "receipt": {"present": False, "sha256": None},
            "files": [
                {"role": r, "file": n, "expected_bytes": f["bytes"],
                 "observed_bytes": None, "state": "missing"}
                for r in d.ROLES for n, f in self.m[r]["files"].items()
            ],
        }

    def event(self, seq):
        return {
            "status": "running", "phase": "final_readback",
            "expected_bytes": 32101346632, "published_bytes": 0,
            "elapsed_seconds": 10.0 * seq, "diagnostic": d.SCOPE["schema"],
            "heartbeat_seq": seq, "fault_pending": seq >= 9, "inventory": self.inventory,
            "startup_audit": {k: True for k in ("credential_clean", "scratch_ok", "global_mount", "loopback_ok", "python_pip", "hf_https", "pypi_https", "pinned_dependencies", "isolated_reexec")},
        }

    def test_exact_bootstrap_and_inventory(self):
        source = (d.ROOT / "scripts/anvil_cpu_diagnostic_worker.py").read_text().replace(
            "__EMBEDDED_MANIFEST__", repr(self.m), 1)
        _, cmd = d.cpu_gateway_launch(source.encode())
        self.assertEqual(len(cmd), 1)
        self.assertLess(len(cmd[0]), 16384)
        with patch.dict(os.environ, {"ANVIL_STAGE_TOKEN": "fixture"}):
            scope = {"__name__": "diagnostic_fixture"}
            exec(compile(source, "diagnostic-worker", "exec"), scope)
        self.assertEqual(scope["M"], self.m)
        self.assertTrue(d.validate_inventory(self.inventory, self.m))
        self.assertFalse(d.validate_inventory(dict(self.inventory, files=self.inventory["files"][:-1]), self.m))

    def test_stale_reports_and_dual_channel_gate(self):
        a, b = d.new_channel(), d.new_channel()
        channels = {"native": a, "direct": b}
        for seq in (1, 5, 10):
            self.assertTrue(d.accept(a, self.event(seq), self.m))
        self.assertFalse(d.accept(a, self.event(10), self.m))
        self.assertFalse(d.accept(a, self.event(1), self.m))
        self.assertFalse(d.qualified(channels, 180, True))
        for seq in (2, 6, 11):
            self.assertTrue(d.accept(b, self.event(seq), self.m))
        self.assertFalse(d.qualified(channels, 179.99, True))
        self.assertFalse(d.qualified(channels, 180, False))
        self.assertFalse(d.qualified(channels, 226, True))
        self.assertTrue(d.qualified(channels, 180, True))
        b["startup_audit"]["credential_clean"] = False
        self.assertFalse(d.qualified(channels, 180, True))


    def test_preheartbeat_exception_is_sanitized_and_terminal(self):
        import io
        import json
        import subprocess
        import sys
        from datetime import timedelta
        from unittest.mock import Mock
        import anvil_parallel_stage_control as c
        from hephaestus.providers.runpod.anvil_live_startup import cpu_bootstrap_failure
        _, cmd = d.cpu_gateway_launch(b"raise RuntimeError('NEVER_RETAIN_THIS_MESSAGE')")
        p = subprocess.run([sys.executable, "-c"] + cmd, capture_output=True, text=True, timeout=10)
        self.assertEqual(p.returncode, 1)
        self.assertNotIn("NEVER_RETAIN_THIS_MESSAGE", p.stdout + p.stderr)
        doc = cpu_bootstrap_failure(p.stdout.strip())
        self.assertEqual(doc["error_type"], "RuntimeError")
        self.assertIsNone(cpu_bootstrap_failure("ANVIL_CPU_BOOTSTRAP_FAILURE=" + json.dumps(dict(doc, secret="x"))))
        stream = io.BytesIO(b"data: " + json.dumps({"source": "container", "line": p.stdout.strip()}).encode() + b"\n")
        stream.status = 200
        opener = Mock()
        opener.open.return_value = stream
        deadline = d.now() + timedelta(seconds=30)
        with patch("urllib.request.build_opener", return_value=opener), patch.dict(os.environ, {"RUNPOD_API_KEY": "fixture"}):
            observed = c.observe_worker_logs("fixture", deadline)
        self.assertEqual(observed["bootstrap_failure"], doc)
        self.assertIsNone(observed["report"])
        with patch.object(c, "observe_worker_logs", return_value=dict(observed)), patch.object(c.time, "sleep", side_effect=AssertionError("unexpected sleep")):
            result = c.observe_worker(Mock(), "fixture", lambda: {}, deadline)
        self.assertEqual(result["bootstrap_failure"], doc)
        self.assertEqual(result["status"], "failed")
        with patch.object(d, "observe_worker_logs", return_value=dict(observed)), patch.object(d, "proxy_observation", return_value={"report": None}), patch.object(d, "startup_log_signals", return_value=[]), patch.dict(os.environ, {"RUNPOD_API_KEY": "fixture"}):
            result = d.observe(Mock(), "fixture", lambda: {}, deadline, self.m)
        self.assertEqual(result["bootstrap_failure"], doc)
        self.assertFalse(result["qualified"])
        self.assertEqual(result["channels"]["native"]["fresh_reports"], 0)


    def test_credential_guard_reports_only_fixed_presence_booleans(self):
        import json
        import subprocess
        import sys
        from hephaestus.providers.runpod.anvil_live_startup import CPU_CONTROL_ENV_KEYS, cpu_bootstrap_failure
        _, cmd = d.cpu_gateway_launch(b"raise PermissionError('SECRET_MESSAGE')")
        env = {k: v for k, v in os.environ.items() if k not in CPU_CONTROL_ENV_KEYS}
        env["RUNPOD_API_KEY"] = "SECRET_FIXTURE_VALUE"
        env["HF_TOKEN"] = ""
        p = subprocess.run([sys.executable, "-c"] + cmd, env=env, capture_output=True, text=True, timeout=10)
        self.assertEqual(p.returncode, 1)
        self.assertNotIn("SECRET_MESSAGE", p.stdout + p.stderr)
        self.assertNotIn("SECRET_FIXTURE_VALUE", p.stdout + p.stderr)
        doc = cpu_bootstrap_failure(p.stdout.strip())
        states = doc["control_env_presence"]
        self.assertEqual(states["RUNPOD_API_KEY"], {"present": True, "nonempty": True})
        self.assertEqual(states["HF_TOKEN"], {"present": True, "nonempty": False})
        self.assertEqual(states["GITHUB_TOKEN"], {"present": False, "nonempty": False})
        states["RUNPOD_API_KEY"]["value"] = "SECRET_FIXTURE_VALUE"
        self.assertIsNone(cpu_bootstrap_failure("ANVIL_CPU_BOOTSTRAP_FAILURE=" + json.dumps(doc)))


    def test_isolated_reexec_drops_provider_key_and_inherited_env(self):
        import json
        import subprocess
        import sys
        from hephaestus.providers.runpod.anvil_live_startup import CPU_CONTROL_ENV_KEYS, cpu_bootstrap_failure
        payload = b"import os,sys,json; print('CLEAN='+json.dumps({'isolated':sys.flags.isolated,'keys':sorted(os.environ),'evidence':json.loads(os.environ['ANVIL_ISOLATION_EVIDENCE'])}))"
        _, cmd = d.cpu_isolated_gateway_launch(payload)
        env = {k: v for k, v in os.environ.items() if k not in CPU_CONTROL_ENV_KEYS}
        env.update(RUNPOD_API_KEY="FAKE_POD_KEY_12345", RUNPOD_POD_ID="fixturepod123",
                   ANVIL_STAGE_TOKEN="fixture", ANVIL_LIVE_ACTIVATION="a"*40, RANDOM_INHERITED="NOT_ALLOWED")
        p = subprocess.run([sys.executable, "-c"] + cmd, env=env, capture_output=True, text=True, timeout=10)
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertNotIn("FAKE_POD_KEY_12345", p.stdout + p.stderr)
        doc = json.loads(next(l[6:] for l in p.stdout.splitlines() if l.startswith("CLEAN=")))
        self.assertEqual(doc["isolated"], 1)
        self.assertEqual(set(doc["keys"]), {"PATH", "LANG", "HOME", "ANVIL_STAGE_TOKEN", "ANVIL_LIVE_ACTIVATION", "ANVIL_ISOLATION_EVIDENCE"})
        self.assertTrue(doc["evidence"]["pre_exec_presence"]["RUNPOD_API_KEY"]["nonempty"])
        env["GITHUB_TOKEN"] = "FAKE_CONTROL_TOKEN_67890"
        p = subprocess.run([sys.executable, "-c"] + cmd, env=env, capture_output=True, text=True, timeout=10)
        self.assertEqual(p.returncode, 1)
        self.assertNotIn("FAKE_CONTROL_TOKEN_67890", p.stdout + p.stderr)
        self.assertNotIn("CLEAN=", p.stdout)
        self.assertEqual(cpu_bootstrap_failure(p.stdout.strip())["error_type"], "PermissionError")


    def test_exact_tls_worker_loopback(self):
        import json
        import ssl
        import subprocess
        import sys
        import time
        import urllib.request
        from datetime import timedelta
        from hephaestus.providers.runpod.anvil_live_startup import CPU_CONTROL_ENV_KEYS
        cert, tls = d.new_session_tls(d.now() + timedelta(minutes=5))
        source = (d.ROOT / "scripts/anvil_cpu_diagnostic_worker.py").read_text().replace(
            "__EMBEDDED_MANIFEST__", repr(self.m), 1)
        _, cmd = d.cpu_isolated_gateway_launch(source.encode())
        self.assertLess(len(cmd[0]), 16384)
        env = {k: v for k, v in os.environ.items() if k not in CPU_CONTROL_ENV_KEYS}
        env.update(tls, ANVIL_STAGE_TOKEN="a"*64, ANVIL_LIVE_ACTIVATION="b"*40)
        ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
        ctx.check_hostname = False
        ctx.verify_mode = ssl.CERT_REQUIRED
        ctx.load_verify_locations(cadata=cert.decode("ascii"))
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), urllib.request.HTTPSHandler(context=ctx))
        req = urllib.request.Request("https://127.0.0.1:8787/health", headers={"Authorization": "Bearer " + "a"*64})
        p = subprocess.Popen([sys.executable, "-c"] + cmd, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        try:
            for _ in range(50):
                try:
                    with opener.open(req, timeout=1) as r:
                        self.assertEqual(json.load(r), {"status": "ready"})
                    break
                except OSError:
                    time.sleep(.1)
            else:
                self.fail("actual isolated diagnostic TLS listener did not become ready")
        finally:
            p.terminate()
            p.wait(timeout=10)


    def test_controller_full_dual_channel_observation_and_silence(self):
        from datetime import timedelta
        from unittest.mock import Mock
        clock = [0.0]
        def advance(_):
            clock[0] += 60
        sequences = [1, 5, 16, 16, 16, 16]
        native = [{"report": self.event(seq), "http_status": 200} for seq in sequences]
        direct = [{"report": self.event(seq), "http_status": 200} for seq in sequences[:3]]
        direct += [{"report": None, "http_status": 503} for _ in range(3)]
        with patch.object(d, "observe_worker_logs", side_effect=native), \
             patch.object(d, "proxy_observation", side_effect=direct), \
             patch.object(d.time, "monotonic", side_effect=lambda: clock[0]), \
             patch.object(d.time, "sleep", side_effect=advance), \
             patch.object(d, "startup_log_signals", return_value=[]), \
             patch.dict(os.environ, {"RUNPOD_API_KEY": "fixture"}):
            result = d.observe(Mock(), "fixture", lambda: {}, d.now()+timedelta(seconds=30), self.m)
        self.assertTrue(result["qualified"], result)
        self.assertEqual(result["channels"]["native"]["fresh_reports"], 3)
        self.assertEqual(result["channels"]["direct"]["fresh_reports"], 3)
        self.assertTrue(result["direct_503_after_fault"])
        self.assertEqual(result["silence_timeout_seconds"], 180)


if __name__ == "__main__":
    unittest.main()
