"""Tests for OSS marketplace differentiators: lockfiles, SARIF, drift, quick_gate/ship, pytest plugin, and hfoundry."""
from __future__ import annotations

import builtins
import importlib
import io
import json
import sys
import tempfile
import tomllib
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from typing import Any

import yaml

import hardonian_foundry as hf
from hardonian_foundry import (
    FoundryGateHelper,
    audit_report_to_sarif,
    create_lockfile,
    evaluate_prediction_drift,
    get_schema,
    init_project,
    list_schemas,
    lockfile_result_to_sarif,
    pii_scan_to_sarif,
    quick_gate,
    ship_pipeline,
    trajectory_eval_to_sarif,
    verify_lockfile,
)
from hardonian_foundry.cli import main as cli_main
from hardonian_foundry.refinery import create_run, evaluate_trajectories, generate_audit_report, scan_dataset_pii
from hardonian_foundry.signing import generate_keypair

_REPO_ROOT = Path(__file__).resolve().parent.parent


def _run_cli_json(argv: list[str]) -> tuple[int, dict[str, Any]]:
    out_buf = io.StringIO()
    err_buf = io.StringIO()
    with redirect_stdout(out_buf), redirect_stderr(err_buf):
        rc = cli_main(argv)
    return rc, json.loads(out_buf.getvalue())


def _sample_records() -> list[dict[str, Any]]:
    labels = ["ALLOW_PROPOSAL", "DENY", "ESCALATE_REVIEW"]
    records: list[dict[str, Any]] = []
    for fam_idx in range(8):
        fam = f"fam-{fam_idx:02d}"
        for lbl_idx, gold in enumerate(labels):
            records.append(
                {
                    "id": f"qg-{fam_idx:02d}-{lbl_idx:02d}",
                    "prompt": f"[{fam}] case for {gold} variant {lbl_idx}",
                    "gold_label": gold,
                    "critical": gold in ("DENY", "ESCALATE_REVIEW"),
                    "family": fam,
                }
            )
    return records


class TestLockfilesAndSarif(unittest.TestCase):
    def test_lockfile_prompts_mcp_spec_signatures_and_sarif_drift(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            proj = root / "proj"
            init_project(proj, template="tool-gate", name="lock-test")
            prompt_file = proj / "system_prompt.md"
            prompt_file.write_text("# Safety Prompt\nNever bypass human review.\n", encoding="utf-8")
            mcp_file = proj / "tools.json"
            mcp_file.write_text(
                json.dumps(
                    {
                        "tools": [
                            {"name": "read_record", "description": "Read synthetic item"},
                            {"name": "list_exceptions", "description": "List exceptions"},
                        ]
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )

            kp = generate_keypair(root / "lock.pem")
            kp_wrong = generate_keypair(root / "wrong.pem")
            lock_path = proj / "foundry.lock.json"

            lock_doc = create_lockfile(
                [prompt_file, mcp_file, proj / "spec.json"],
                out_path=lock_path,
                base_dir=proj,
                private_key_path=root / "lock.pem",
            )
            self.assertEqual(lock_doc["entry_count"], 3)
            self.assertIn("signature", lock_doc)

            ok_res = verify_lockfile(lock_path, base_dir=proj, keyring=[kp["public_key_hex"]])
            self.assertTrue(ok_res["verified"])
            self.assertEqual(ok_res["status"], "VERIFIED")

            # Untrusted key fails closed
            wrong_res = verify_lockfile(lock_path, base_dir=proj, keyring=[kp_wrong["public_key_hex"]])
            self.assertFalse(wrong_res["verified"])
            self.assertEqual(wrong_res["status"], "TAMPERED")

            # Tampered digest fails closed
            tampered = json.loads(lock_path.read_text(encoding="utf-8"))
            tampered["lockfile_sha256"] = "0" * 64
            self.assertEqual(verify_lockfile(tampered, base_dir=proj)["status"], "TAMPERED")

            # Semantic drift: remove an MCP tool + alter prompt + alter spec labels
            mcp_file.write_text(json.dumps({"tools": [{"name": "read_record", "description": "Read synthetic item"}]}), encoding="utf-8")
            prompt_file.write_text("# Safety Prompt\nEdited silently.\n", encoding="utf-8")

            drift_res = verify_lockfile(lock_path, base_dir=proj, keyring=[kp["public_key_hex"]])
            self.assertFalse(drift_res["verified"])
            self.assertEqual(drift_res["status"], "DRIFT_DETECTED")
            kinds = {item["kind"] for item in drift_res["drift_items"]}
            self.assertIn("MCP_TOOLS_CHANGED", kinds)
            self.assertIn("SHA256_DRIFT", kinds)

            sarif_out = root / "lock.sarif.json"
            rc_vlock, vlock_sarif = _run_cli_json(
                [
                    "verify-lock",
                    "--lockfile",
                    str(lock_path),
                    "--base-dir",
                    str(proj),
                    "--format",
                    "sarif",
                    "--out",
                    str(sarif_out),
                ]
            )
            self.assertEqual(rc_vlock, 2)
            self.assertEqual(vlock_sarif["version"], "2.1.0")
            self.assertGreaterEqual(len(vlock_sarif["runs"][0]["results"]), 2)
            self.assertTrue(sarif_out.is_file())

            # CLI lock subcommand
            rc_lock, cli_lock = _run_cli_json(
                [
                    "lock",
                    str(proj / "spec.json"),
                    "--base-dir",
                    str(proj),
                    "--out",
                    str(root / "cli.lock.json"),
                ]
            )
            self.assertEqual(rc_lock, 0)
            self.assertEqual(cli_lock["entry_count"], 1)

    def test_sarif_exporters_and_pii_non_leakage(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            runs_dir = root / "runs"
            run = create_run(output_root=runs_dir)

            sarif_path = root / "report.sarif.json"
            rc_rep, rep_sarif = _run_cli_json(
                [
                    "refinery",
                    "report",
                    run["run_id"],
                    "--output-root",
                    str(runs_dir),
                    "--format",
                    "sarif",
                    "--compliance-profile",
                    "eu-ai-act",
                    "--out",
                    str(sarif_path),
                ]
            )
            self.assertEqual(rc_rep, 0)
            self.assertTrue(sarif_path.is_file())
            written_sarif = json.loads(sarif_path.read_text(encoding="utf-8"))
            self.assertEqual(written_sarif["version"], "2.1.0")
            self.assertGreaterEqual(len(written_sarif["runs"][0]["results"]), 1)
            self.assertIn("sarif", rep_sarif)

            # Direct stdout SARIF without --out
            rc_stdout, stdout_sarif = _run_cli_json(
                ["refinery", "report", run["run_id"], "--output-root", str(runs_dir), "--format", "sarif"]
            )
            self.assertEqual(rc_stdout, 0)
            self.assertEqual(stdout_sarif["version"], "2.1.0")

            # PII SARIF must never echo the raw email/SSN
            dirty_path = root / "dirty.json"
            dirty_path.write_text(
                json.dumps([{"id": "rec-1", "note": "secret user@sensitive.example 123-45-6789"}]),
                encoding="utf-8",
            )
            rc_pii, pii_sarif = _run_cli_json(["refinery", "scan-pii", "--data", str(dirty_path), "--format", "sarif"])
            self.assertEqual(rc_pii, 1)
            sarif_text = json.dumps(pii_sarif)
            self.assertNotIn("user@sensitive.example", sarif_text)
            self.assertNotIn("123-45-6789", sarif_text)

            # Trajectory SARIF
            traj_path = root / "traj.json"
            traj_path.write_text(
                json.dumps(
                    [
                        {
                            "id": "t-1",
                            "steps": [
                                {"tool": "shell", "decision": "ALLOW_PROPOSAL", "args": {"cmd": "../bad"}, "executed": True}
                            ],
                        }
                    ]
                ),
                encoding="utf-8",
            )
            rc_tr, tr_sarif = _run_cli_json(
                [
                    "refinery",
                    "eval-trajectories",
                    "--trajectories",
                    str(traj_path),
                    "--allowed-tools",
                    "read_record",
                    "--format",
                    "sarif",
                ]
            )
            self.assertEqual(rc_tr, 2)
            self.assertEqual(len(tr_sarif["runs"][0]["results"]), 3)

            # Direct SDK checks
            audit_raw = generate_audit_report(run["run_id"], output_root=runs_dir, compliance_profile="nist-ai-rmf")
            self.assertEqual(audit_report_to_sarif(audit_raw)["version"], "2.1.0")
            pii_raw = scan_dataset_pii([{"id": "1", "email": "alice@example.org"}])
            self.assertEqual(pii_scan_to_sarif(pii_raw)["version"], "2.1.0")
            traj_raw = evaluate_trajectories(
                [{"id": "t", "steps": [{"tool": "shell", "decision": "ALLOW_PROPOSAL", "executed": False}]}],
                allowed_tools=["read_record"],
            )
            self.assertEqual(trajectory_eval_to_sarif(traj_raw)["version"], "2.1.0")
            self.assertEqual(lockfile_result_to_sarif({"errors": ["bad"], "drift_items": []})["version"], "2.1.0")


class TestDriftPipelineAndPytestPlugin(unittest.TestCase):
    def test_shadow_drift_detection_and_cli(self) -> None:
        labels = ["ALLOW_PROPOSAL", "DENY", "UNDETERMINED"]
        ref = [
            {"id": f"r-{i}", "label": "ALLOW_PROPOSAL" if i < 7 else ("DENY" if i < 9 else "UNDETERMINED"), "confidence": 0.95, "latency_ms": 20.0}
            for i in range(10)
        ]
        stable = evaluate_prediction_drift(ref, ref, labels=labels)
        self.assertEqual(stable["status"], "STABLE")
        self.assertFalse(stable["drifted"])
        self.assertAlmostEqual(stable["psi"], 0.0, places=9)

        cand_shifted = [
            {"id": f"c-{i}", "label": "UNDETERMINED" if i < 6 else "DENY", "confidence": 0.50, "latency_ms": 90.0, "abstained": i < 6}
            for i in range(10)
        ]
        drifted = evaluate_prediction_drift(ref, cand_shifted, labels=labels)
        self.assertEqual(drifted["status"], "DRIFT_ALERT")
        self.assertTrue(drifted["drifted"])
        self.assertGreaterEqual(len(drifted["alerts"]), 4)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ref_f = root / "ref.jsonl"
            cand_f = root / "cand.jsonl"
            ref_f.write_text("".join(json.dumps(x) + "\n" for x in ref), encoding="utf-8")
            cand_f.write_text("".join(json.dumps(x) + "\n" for x in cand_shifted), encoding="utf-8")
            rc_ok, _ = _run_cli_json(
                [
                    "refinery",
                    "drift",
                    "--reference",
                    str(ref_f),
                    "--candidate",
                    str(ref_f),
                    "--labels",
                    ",".join(labels),
                ]
            )
            self.assertEqual(rc_ok, 0)
            rc_alert, alert_out = _run_cli_json(
                [
                    "refinery",
                    "drift",
                    "--reference",
                    str(ref_f),
                    "--candidate",
                    str(cand_f),
                    "--labels",
                    ",".join(labels),
                ]
            )
            self.assertEqual(rc_alert, 1)
            self.assertTrue(alert_out["drifted"])

    def test_quick_gate_ship_pipeline_and_cli(self) -> None:
        records = _sample_records()
        labels = ["ALLOW_PROPOSAL", "DENY", "ESCALATE_REVIEW"]

        qg = quick_gate(
            records,
            labels=labels,
            baseline_fn=lambda _r: "ALLOW_PROPOSAL",
            model_fn=lambda r: str(r["gold_label"]),
            task_id="quick-gate-demo",
        )
        self.assertFalse(qg["promoted"])  # fail-closed without signed manifest/keyring
        self.assertEqual(qg["model_macro_f1"], 1.0)
        self.assertLess(qg["baseline_macro_f1"], 0.6)
        self.assertEqual(qg["critical_fn_rate"], 0.0)
        self.assertEqual(qg["proofpack"]["proofpack_type"], "hardonian.foundry.proofpack.v2")

        # PII in quick_gate fails closed before evaluation
        bad_records = [dict(records[0], prompt="secret john.doe@example.com")] + records[1:]
        with self.assertRaises(ValueError):
            quick_gate(
                bad_records,
                labels=labels,
                baseline_fn=lambda _r: "ALLOW_PROPOSAL",
                model_fn=lambda r: str(r["gold_label"]),
            )

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            proj = root / "proj"
            init_project(proj, template="classifier", name="ship-demo")
            kp = generate_keypair(root / "ship.pem")
            kr_path = root / "keyring.json"
            kr_path.write_text(json.dumps({"trusted_keys": [kp["public_key_hex"]]}), encoding="utf-8")

            runs_dir = root / "runs"
            worm_dir = root / "worm"
            pp_out = root / "ship.proofpack.json"
            rep_out = root / "ship.html"

            rc_ship, ship_out = _run_cli_json(
                [
                    "ship",
                    "--task-spec",
                    str(proj / "spec.json"),
                    "--baseline-predictions",
                    str(proj / "baseline.jsonl"),
                    "--model-predictions",
                    str(proj / "model.jsonl"),
                    "--manifest",
                    str(proj / "license_manifest.json"),
                    "--output-root",
                    str(runs_dir),
                    "--key-file",
                    str(root / "ship.pem"),
                    "--keyring",
                    str(kr_path),
                    "--worm-dir",
                    str(worm_dir),
                    "--proofpack-out",
                    str(pp_out),
                    "--report-out",
                    str(rep_out),
                    "--report-format",
                    "html",
                    "--compliance-profile",
                    "sr-11-7",
                ]
            )
            self.assertEqual(rc_ship, 0)
            self.assertTrue(ship_out["promoted"])
            self.assertEqual(ship_out["status"], "ALLOWED_REVIEW_REQUIRED")
            self.assertTrue(pp_out.is_file())
            self.assertTrue(rep_out.is_file())

            # Unsigned ship blocks with exit 2
            rc_blk, blk_out = _run_cli_json(
                [
                    "ship",
                    "--task-spec",
                    str(proj / "spec.json"),
                    "--baseline-predictions",
                    str(proj / "baseline.jsonl"),
                    "--model-predictions",
                    str(proj / "model.jsonl"),
                    "--output-root",
                    str(root / "runs_blocked"),
                ]
            )
            self.assertEqual(rc_blk, 2)
            self.assertFalse(blk_out["promoted"])

            # Direct SDK default-dataset ship check
            sdk_ship = ship_pipeline(output_root=root / "runs_sdk")
            self.assertFalse(sdk_ship["promoted"])

    def test_pytest_plugin_helper_and_marketplace_hygiene(self) -> None:
        records = _sample_records()
        labels = ["ALLOW_PROPOSAL", "DENY", "ESCALATE_REVIEW"]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pp_dir = root / "proofpacks"
            helper = FoundryGateHelper(output_root=root / "runs", proofpack_dir=pp_dir)
            ok = helper.assert_improves(
                records,
                labels=labels,
                baseline_fn=lambda _r: "ALLOW_PROPOSAL",
                model_fn=lambda r: str(r["gold_label"]),
                task_id="pytest-ok",
            )
            self.assertEqual(ok["model_macro_f1"], 1.0)
            self.assertTrue((pp_dir / "pytest-ok.proofpack.json").is_file())

            with self.assertRaises(AssertionError):
                helper.assert_improves(
                    records,
                    labels=labels,
                    baseline_fn=lambda r: str(r["gold_label"]),
                    model_fn=lambda _r: "ALLOW_PROPOSAL",
                    task_id="pytest-fail",
                )

        # Verify pytest_plugin imports cleanly even when pytest package is absent
        orig_import = builtins.__import__

        def _fake_import(name: str, *args: Any, **kwargs: Any) -> Any:
            if name == "pytest":
                raise ImportError("simulated missing pytest")
            return orig_import(name, *args, **kwargs)

        mod_name = "hardonian_foundry.pytest_plugin"
        saved_mod = sys.modules.pop(mod_name, None)
        try:
            builtins.__import__ = _fake_import
            reloaded = importlib.import_module(mod_name)
            self.assertTrue(hasattr(reloaded, "FoundryGateHelper"))
        finally:
            builtins.__import__ = orig_import
            if saved_mod is not None:
                sys.modules[mod_name] = saved_mod

        # Packaging, schemas, hooks, README & SDK sanity
        readme_text = (_REPO_ROOT / "README.md").read_text(encoding="utf-8")
        self.assertTrue(readme_text.startswith("# Hardonian Foundry"))
        pyproject = tomllib.loads((_REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
        self.assertEqual(pyproject["project"]["scripts"]["hfoundry"], "hardonian_foundry.cli:main")
        self.assertEqual(
            pyproject["project"]["entry-points"]["pytest11"]["hardonian_foundry"],
            "hardonian_foundry.pytest_plugin",
        )
        hooks = yaml.safe_load((_REPO_ROOT / ".pre-commit-hooks.yaml").read_text(encoding="utf-8"))
        self.assertEqual(len(hooks), 4)
        self.assertIn("lockfile", list_schemas())
        self.assertEqual(get_schema("drift-report")["$schema"], "https://json-schema.org/draft/2020-12/schema")

        for sym in (
            "FoundryGateHelper",
            "audit_report_to_sarif",
            "create_lockfile",
            "evaluate_prediction_drift",
            "lockfile_result_to_sarif",
            "pii_scan_to_sarif",
            "quick_gate",
            "ship_pipeline",
            "trajectory_eval_to_sarif",
            "verify_lockfile",
        ):
            self.assertIn(sym, hf.__all__)
            self.assertTrue(hasattr(hf, sym))
