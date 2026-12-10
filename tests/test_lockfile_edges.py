"""Edge-path tests for lockfile drift classification and ML-BOM lockfile integration."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import hardonian_foundry as hf


def _write(path: Path, obj: object) -> None:
    path.write_text(json.dumps(obj), encoding="utf-8")


class WormReplayTests(unittest.TestCase):
    def test_worm_replay_ignores_timestamp_but_blocks_content_change(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            sink = hf.WormDirectoryAnchorSink(Path(tmp) / "worm")
            base = {"head": "c" * 64, "count": 3, "run_id": "r1", "anchored_at": "20261210T000000Z"}
            first = sink.publish(dict(base))  # type: ignore[arg-type]
            later = sink.publish({**base, "anchored_at": "20261210T000001Z"})  # type: ignore[arg-type]
            self.assertEqual(first["receipt_sha256"], later["receipt_sha256"])
            with self.assertRaises(ValueError):
                sink.publish({**base, "count": 4})  # type: ignore[arg-type]


class LockfileEdgeTests(unittest.TestCase):
    def test_contract_kinds_and_threshold_and_mcp_modification_drift(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            spec = root / "spec.json"
            tools = root / "tools.json"
            policy = root / "policy.json"
            other = root / "other.json"
            arr = root / "arr.json"
            bad = root / "bad.json"
            prompt = root / "prompt.txt"
            blob = root / "blob.bin"
            _write(spec, {"task_id": "t", "labels": ["A", "B"], "thresholds": {"macro_f1_min": 0.8}})
            _write(tools, {"tools": [{"name": "read", "description": "v1"}]})
            _write(policy, {"policy_id": "p1", "min_macro_f1": 0.9})
            _write(other, {"x": 1})
            _write(arr, [1, 2])
            bad.write_text("{not json", encoding="utf-8")
            prompt.write_text("line1\nline2\n", encoding="utf-8")
            blob.write_bytes(b"\xff\xfe\x00\x81")

            lock = hf.create_lockfile(
                ["spec.json", "tools.json", "policy.json", "other.json", "arr.json", "bad.json", "prompt.txt", "blob.bin"],
                out_path="foundry.lock.json",
                base_dir=root,
            )
            kinds = {e["path"]: e["contract_summary"]["kind"] for e in lock["entries"]}
            self.assertEqual(kinds["spec.json"], "foundry_task_spec")
            self.assertEqual(kinds["tools.json"], "mcp_tools_schema")
            self.assertEqual(kinds["policy.json"], "foundry_policy_bundle")
            self.assertEqual(kinds["other.json"], "json_object")
            self.assertEqual(kinds["arr.json"], "json_value")
            self.assertEqual(kinds["bad.json"], "binary_or_invalid_json")
            self.assertEqual(kinds["prompt.txt"], "text_or_binary")
            self.assertEqual(kinds["blob.bin"], "binary")

            _write(spec, {"task_id": "t", "labels": ["A", "B"], "thresholds": {"macro_f1_min": 0.5}})
            _write(tools, {"tools": [{"name": "read", "description": "v2"}]})
            res = hf.verify_lockfile(root / "foundry.lock.json")
            self.assertEqual(res["status"], "DRIFT_DETECTED")
            drift = {d["path"]: d["kind"] for d in res["drift_items"]}
            self.assertEqual(drift["spec.json"], "SPEC_THRESHOLDS_CHANGED")
            self.assertEqual(drift["tools.json"], "MCP_TOOLS_CHANGED")

    def test_invalid_inputs_fail_closed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with self.assertRaises(ValueError):
                hf.create_lockfile(["../escape.json"], out_path=None, base_dir=root)
            with self.assertRaises(ValueError):
                hf.create_lockfile("spec.json", out_path=None, base_dir=root)  # type: ignore[arg-type]
            with self.assertRaises(FileNotFoundError):
                hf.create_lockfile(["missing.json"], out_path=None, base_dir=root)

            broken = root / "broken.lock.json"
            broken.write_text("{oops", encoding="utf-8")
            self.assertEqual(hf.verify_lockfile(broken)["status"], "TAMPERED")

            arr_lock = root / "arr.lock.json"
            _write(arr_lock, [1])
            self.assertEqual(hf.verify_lockfile(arr_lock)["status"], "TAMPERED")

            with self.assertRaises(TypeError):
                hf.verify_lockfile(42)  # type: ignore[arg-type]

            wrong = hf.verify_lockfile({"schema_version": "9", "lockfile_type": "x", "entries": []}, base_dir=root)
            self.assertFalse(wrong["verified"])
            self.assertTrue(any("schema_version" in e for e in wrong["errors"]))

    def test_unsigned_lockfile_blocked_when_keyring_required(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write(root / "spec.json", {"task_id": "t", "labels": ["A"]})
            lock = hf.create_lockfile(["spec.json"], out_path=None, base_dir=root)
            keyring = {"trusted_keys": [{"public_key_hex": "a" * 64, "key_id": "k1"}]}
            res = hf.verify_lockfile(lock, base_dir=root, keyring=keyring)
            self.assertFalse(res["verified"])
            self.assertEqual(res["status"], "TAMPERED")

    def test_ml_bom_includes_real_lockfile_entries(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write(root / "spec.json", {"task_id": "t", "labels": ["A"]})
            _write(root / "tools.json", {"tools": [{"name": "read"}]})
            lock = hf.create_lockfile(["spec.json", "tools.json"], out_path=None, base_dir=root)
            bom = hf.export_ml_bom(
                {"run_id": "r1", "promoted": False, "status": "BLOCKED"},
                model_id="org/m",
                base_model="base/m",
                lockfile=lock,
            )
            lock_comps = [c for c in bom["components"] if c["bom-ref"].startswith("lock:")]
            self.assertEqual([c["name"] for c in lock_comps], ["spec.json", "tools.json"])
            self.assertTrue(all(len(c["hashes"][0]["content"]) == 64 for c in lock_comps))
            kinds = {c["name"]: c["properties"][0]["value"] for c in lock_comps}
            self.assertEqual(kinds["tools.json"], "mcp_tools_schema")
