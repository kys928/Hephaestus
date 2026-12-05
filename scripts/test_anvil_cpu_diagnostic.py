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
        }

    def test_exact_bootstrap_and_inventory(self):
        source = (d.ROOT / "scripts/anvil_cpu_diagnostic_worker.py").read_text().replace(
            "__EMBEDDED_MANIFEST__", repr(self.m), 1)
        _, cmd = d.gateway_launch(source.encode())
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
        channels = {"native": a, "proxy": b}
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


if __name__ == "__main__":
    unittest.main()
