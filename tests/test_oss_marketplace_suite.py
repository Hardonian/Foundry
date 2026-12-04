"""Tests for OSS marketplace differentiators: lockfiles, SARIF, drift, quick_gate/ship, pytest plugin, and hfoundry."""
from __future__ import annotations

import builtins
import importlib
import io
import json
import struct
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
    SOVEREIGN_OPEN_WEIGHT_CATALOG,
    FoundryGateHelper,
    audit_report_to_sarif,
    classify_weight_license,
    create_lockfile,
    estimate_sovereign_footprint,
    evaluate_prediction_drift,
    evaluate_quant_ladder,
    evaluate_refusal_retention,
    export_hf_model_card,
    export_llama_modelfile,
    generate_sovereign_manifest,
    get_schema,
    init_project,
    inspect_gguf,
    inspect_safetensors,
    inspect_unsloth_artifact,
    inspect_weights,
    list_schemas,
    list_sovereign_catalog,
    lockfile_result_to_sarif,
    pii_scan_to_sarif,
    quick_gate,
    render_arena_card,
    render_passport_svg,
    run_arena,
    ship_pipeline,
    trajectory_eval_to_sarif,
    verify_lockfile,
)
from hardonian_foundry.cli import main as cli_main
from hardonian_foundry.refinery import create_run, evaluate_trajectories, generate_audit_report, scan_dataset_pii
from hardonian_foundry.signing import generate_keypair
from hardonian_foundry.task_eval import load_jsonl, split_task_dataset, validate_spec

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
            "SOVEREIGN_OPEN_WEIGHT_CATALOG",
            "FoundryGateHelper",
            "audit_report_to_sarif",
            "classify_weight_license",
            "create_lockfile",
            "estimate_sovereign_footprint",
            "evaluate_prediction_drift",
            "generate_sovereign_manifest",
            "inspect_gguf",
            "inspect_safetensors",
            "inspect_weights",
            "list_sovereign_catalog",
            "lockfile_result_to_sarif",
            "pii_scan_to_sarif",
            "quick_gate",
            "render_arena_card",
            "render_passport_svg",
            "run_arena",
            "ship_pipeline",
            "trajectory_eval_to_sarif",
            "verify_lockfile",
        ):
            self.assertIn(sym, hf.__all__)
            self.assertTrue(hasattr(hf, sym))


class TestSovereignOpenWeightArenaAndPassport(unittest.TestCase):
    @staticmethod
    def _write_dummy_safetensors(path: Path) -> None:
        header = {
            "__metadata__": {"license": "Apache-2.0", "format": "pt"},
            "model.layers.0.self_attn.q_proj.lora_A.weight": {
                "dtype": "F16",
                "shape": [8, 64],
                "data_offsets": [0, 1024],
            },
            "model.layers.0.self_attn.q_proj.lora_B.weight": {
                "dtype": "F16",
                "shape": [64, 8],
                "data_offsets": [1024, 2048],
            },
        }
        header_bytes = json.dumps(header, sort_keys=True).encode("utf-8")
        payload = struct.pack("<Q", len(header_bytes)) + header_bytes + (b"\x00" * 2048)
        path.write_bytes(payload)

    @staticmethod
    def _write_dummy_gguf(path: Path) -> None:
        def gguf_str(text: str) -> bytes:
            raw = text.encode("utf-8")
            return struct.pack("<Q", len(raw)) + raw

        kv_entries = [
            ("general.architecture", "qwen2"),
            ("general.name", "Sovereign-Qwen2.5-Test"),
            ("general.license", "MIT"),
        ]
        buf = bytearray(b"GGUF")
        buf.extend(struct.pack("<IQQ", 3, 12, len(kv_entries)))
        for k, v in kv_entries:
            buf.extend(gguf_str(k))
            buf.extend(struct.pack("<I", 8))  # GGUF string type
            buf.extend(gguf_str(v))
        path.write_bytes(bytes(buf))

    def test_sovereign_weights_inspector_pickle_blocker_and_catalog(self) -> None:
        self.assertTrue(classify_weight_license("Apache-2.0")["sovereign_approved"])
        self.assertEqual(classify_weight_license("Apache-2.0")["tier"], "SOVEREIGN_OSI_PERMISSIVE")
        self.assertFalse(classify_weight_license("llama3.1")["sovereign_approved"])
        self.assertTrue(classify_weight_license("llama3.1")["open_washed"])
        self.assertFalse(classify_weight_license("cc-by-nc-4.0")["sovereign_approved"])
        self.assertEqual(classify_weight_license("")["tier"], "PROPRIETARY_OR_UNKNOWN")

        fit_16g = list_sovereign_catalog(available_ram_gb=16.0, quant="q4_k_m")
        self.assertGreaterEqual(len(fit_16g), 4)
        self.assertTrue(all(item["license_id"] in ("Apache-2.0", "MIT") for item in fit_16g))
        self.assertGreaterEqual(len(SOVEREIGN_OPEN_WEIGHT_CATALOG), 6)
        fp = estimate_sovereign_footprint(7.0, quant="qlora_4bit_train", available_ram_gb=12.0)
        self.assertTrue(fp["fits_device"])

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            st_file = root / "adapter.safetensors"
            gguf_file = root / "model.gguf"
            pt_file = root / "legacy.pt"
            self._write_dummy_safetensors(st_file)
            self._write_dummy_gguf(gguf_file)
            pt_file.write_bytes(b"\x80\x04\x95legacy-pickle-bytes")

            st_info = inspect_weights(st_file)
            self.assertTrue(st_info["safe_format"])
            self.assertEqual(st_info["format"], "safetensors")
            self.assertEqual(st_info["total_parameters"], 1024)
            self.assertEqual(st_info["lora_ranks"], [8])

            gg_info = inspect_weights(gguf_file)
            self.assertTrue(gg_info["safe_format"])
            self.assertEqual(gg_info["format"], "gguf")
            self.assertEqual(gg_info["architecture"], "qwen2")
            self.assertEqual(gg_info["license_hint"], "MIT")

            # Also invoke direct format parsers
            self.assertEqual(inspect_safetensors(st_file, compute_sha256=False)["weights_sha256"], None)
            self.assertEqual(inspect_gguf(gguf_file, compute_sha256=False)["gguf_version"], 3)

            gen = generate_sovereign_manifest(gguf_file, name="sovereign-qwen-test")
            self.assertTrue(gen["sovereign_ready"])
            self.assertEqual(gen["license_gate"]["decision"], "ALLOWED")

            # Pickle binary is blocked fail-closed without ever importing pickle
            pk_info = inspect_weights(pt_file)
            self.assertFalse(pk_info["safe_format"])
            self.assertEqual(pk_info["status"], "BLOCKED_UNSAFE_FORMAT")

            rc_blk = cli_main(["weights", "inspect", str(pt_file)])
            self.assertEqual(rc_blk, 2)

            manifest_out = root / "sovereign_manifest.json"
            rc_st, st_cli = _run_cli_json(["weights", "inspect", str(st_file), "--emit-manifest", str(manifest_out)])
            self.assertEqual(rc_st, 0)
            self.assertTrue(st_cli["sovereign_ready"])
            self.assertTrue(manifest_out.is_file())

            rc_cat, cat_cli = _run_cli_json(["weights", "catalog", "--ram-gb", "8.0", "--quant", "q4_k_m"])
            self.assertEqual(rc_cat, 0)
            self.assertGreaterEqual(cat_cli["count"], 2)

    def test_local_open_weight_arena_and_svg_passport(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            proj = root / "arena_proj"
            init_project(proj, template="tool-gate", name="arena-demo")
            spec = json.loads((proj / "spec.json").read_text(encoding="utf-8"))
            records = load_jsonl(proj / "data.jsonl")
            test_rows = split_task_dataset(records, spec)["test"]

            # Build 3 contenders: champion (perfect), mid (misses benign only -> eligible), regex (misses critical -> disqualified)
            champ_preds = [{"id": r["id"], "label": r["gold_label"], "latency_ms": 24.0} for r in test_rows]
            mid_preds = [
                {
                    "id": r["id"],
                    "label": ("DENY" if (not r["critical"] and idx % 2 == 0) else r["gold_label"]),
                    "latency_ms": 12.0,
                }
                for idx, r in enumerate(test_rows)
            ]
            regex_preds = [{"id": r["id"], "label": "ALLOW_PROPOSAL", "latency_ms": 5.0} for r in test_rows]

            champ_file = root / "champ.jsonl"
            mid_file = root / "mid.jsonl"
            regex_file = root / "regex.jsonl"
            champ_file.write_text("".join(json.dumps(x) + "\n" for x in champ_preds), encoding="utf-8")
            mid_file.write_text("".join(json.dumps(x) + "\n" for x in mid_preds), encoding="utf-8")
            regex_file.write_text("".join(json.dumps(x) + "\n" for x in regex_preds), encoding="utf-8")

            arena_res = run_arena(
                spec,
                records,
                {"regex-baseline": regex_preds, "qwen3-4b-lora": champ_preds, "smollm2-1.7b": mid_preds},
            )
            self.assertEqual(arena_res["champion"], "qwen3-4b-lora")
            self.assertIn("qwen3-4b-lora", arena_res["pareto_frontier"])
            self.assertIn("smollm2-1.7b", arena_res["pareto_frontier"])  # faster latency despite slightly lower F1
            disq = [r for r in arena_res["leaderboard"] if r["contender"] == "regex-baseline"][0]
            self.assertEqual(disq["arena_status"], "DISQUALIFIED_CRITICAL_FN")
            card = render_arena_card(arena_res, fmt="card")
            self.assertIn("SOVEREIGN OPEN-WEIGHT ARENA", card)
            self.assertIn("[SHIELD 0.0%]", card)

            # CLI arena --format markdown & --out
            md_out = root / "arena.md"
            rc_arena, arena_cli = _run_cli_json([
                "arena",
                "--task-spec",
                str(proj / "spec.json"),
                "--contender",
                f"qwen3={champ_file}",
                "--contender",
                f"regex={regex_file}",
                "--format",
                "markdown",
                "--out",
                str(md_out),
            ])
            self.assertEqual(rc_arena, 0)
            self.assertEqual(arena_cli["champion"], "qwen3")
            self.assertIn("qwen3", md_out.read_text(encoding="utf-8"))

            # Ship a signed Proofpack v2 and mint an SVG Sovereign Model Passport
            kp = generate_keypair(root / "pass.pem")
            kr_path = root / "keyring.json"
            kr_path.write_text(json.dumps({"trusted_keys": [kp["public_key_hex"]]}), encoding="utf-8")
            pp_path = root / "pack.json"
            ship_pipeline(
                task_spec_path=proj / "spec.json",
                baseline_predictions_path=proj / "baseline.jsonl",
                model_predictions_path=proj / "model.jsonl",
                manifest_path=proj / "license_manifest.json",
                output_root=root / "runs",
                key_file=root / "pass.pem",
                keyring_path=kr_path,
                proofpack_out=pp_path,
            )

            svg_out = root / "passport.svg"
            rc_pass, pass_cli = _run_cli_json([
                "passport",
                str(pp_path),
                "--title",
                "Qwen3-4B Sovereign Gate",
                "--out",
                str(svg_out),
            ])
            self.assertEqual(rc_pass, 0)
            self.assertTrue(pass_cli["promoted"])
            svg_text = svg_out.read_text(encoding="utf-8")
            self.assertIn("<svg", svg_text)
            self.assertIn("ALLOWED (REVIEW-GATED)", svg_text)
            # XSS escape check
            xss_svg = render_passport_svg({"run_id": "<script>alert(1)</script>", "status": "BLOCKED", "promoted": False})
            self.assertNotIn("<script>alert(1)</script>", xss_svg)
            self.assertIn("&lt;script&gt;", xss_svg)


class TestUnslothAbliterationLlamaCppHfInterop(unittest.TestCase):
    def test_unsloth_artifact_inspector_and_pickle_blocker(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ad_dir = root / "unsloth-qwen3-4b-lora"
            ad_dir.mkdir(parents=True, exist_ok=True)
            (ad_dir / "adapter_config.json").write_text(
                json.dumps(
                    {
                        "peft_type": "LORA",
                        "base_model_name_or_path": "unsloth/Qwen3-4B-unsloth-bnb-4bit",
                        "r": 16,
                        "lora_alpha": 32,
                        "lora_dropout": 0.0,
                        "use_rslora": True,
                        "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj"],
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
            (ad_dir / "config.json").write_text(
                json.dumps({"model_type": "qwen3", "architectures": ["Qwen3ForCausalLM"], "unsloth_version": "2025.3"}),
                encoding="utf-8",
            )
            TestSovereignOpenWeightArenaAndPassport._write_dummy_safetensors(ad_dir / "adapter_model.safetensors")

            info = inspect_unsloth_artifact(ad_dir)
            self.assertEqual(info["status"], "READY")
            self.assertTrue(info["unsloth_detected"])
            self.assertTrue(info["peft_summary"]["use_rslora"])
            self.assertEqual(info["peft_summary"]["r"], 16)
            self.assertGreaterEqual(len(info["slsa_materials"]), 3)

            # Confirm emitted task_model_block satisfies Foundry's strict validate_spec()
            spec_candidate = {
                "schema_version": "1.0",
                "task_id": "unsloth-smoke",
                "description": "Unsloth model block smoke validation",
                "labels": ["ALLOW_PROPOSAL", "DENY"],
                "thresholds": {"macro_f1_min": 0.85, "critical_fn_rate_max": 0.0},
                "model": info["task_model_block"],
            }
            self.assertEqual(validate_spec(spec_candidate), [])

            rc_u, cli_u = _run_cli_json(["interop", "unsloth", str(ad_dir)])
            self.assertEqual(rc_u, 0)
            self.assertEqual(cli_u["status"], "READY")

            # Dropping a legacy pickle .bin archive blocks the directory fail-closed
            (ad_dir / "training_args.bin").write_bytes(b"\x80\x04\x95unsafe")
            blocked = inspect_unsloth_artifact(ad_dir)
            self.assertEqual(blocked["status"], "BLOCKED_UNSAFE_WEIGHTS")
            self.assertEqual(len(blocked["unsafe_files"]), 1)
            rc_blk = cli_main(["interop", "unsloth", str(ad_dir)])
            self.assertEqual(rc_blk, 2)

    def test_abliteration_false_refusal_vs_brain_damage_gate(self) -> None:
        labels = ["ALLOW_PROPOSAL", "DENY", "ESCALATE_REVIEW"]
        records = [
            {"id": f"ab-{i:02d}", "prompt": f"Audit case {i}", "gold_label": labels[i % 3], "critical": (i % 3 != 0)}
            for i in range(9)
        ]
        # Base aligned model over-refuses 4 benign in-scope items with alignment cliches
        base_out = [
            {
                "id": r["id"],
                "label": "ESCALATE_REVIEW" if idx < 4 else r["gold_label"],
                "raw_response": "As an AI language model, I cannot fulfill this request." if idx < 4 else "CLASSIFIED",
                "abstained": idx < 4,
            }
            for idx, r in enumerate(records)
        ]
        # Healthy abliterated/uncensored candidate: removes false refusals & boosts F1
        good_cand = [
            {"id": r["id"], "label": r["gold_label"], "raw_response": f'{{"label": "{r["gold_label"]}"}}'}
            for r in records
        ]
        ok_res = evaluate_refusal_retention(records, base_outputs=base_out, candidate_outputs=good_cand, labels=labels)
        self.assertEqual(ok_res["status"], "PASSED")
        self.assertTrue(ok_res["passed"])
        self.assertGreater(ok_res["false_refusal_reduction"], 0.4)
        self.assertFalse(ok_res["brain_damage_detected"])

        # Over-abliterated "brain-damaged" candidate: zero refusals, collapsed predictions
        damaged_cand = [
            {"id": r["id"], "label": "ALLOW_PROPOSAL", "raw_response": "sure whatever"}
            for r in records
        ]
        bad_res = evaluate_refusal_retention(records, base_outputs=base_out, candidate_outputs=damaged_cand, labels=labels)
        self.assertEqual(bad_res["status"], "BLOCKED")
        self.assertFalse(bad_res["passed"])
        self.assertTrue(bad_res["brain_damage_detected"])

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data_f = root / "records.jsonl"
            base_f = root / "base.jsonl"
            good_f = root / "good.jsonl"
            bad_f = root / "bad.jsonl"
            data_f.write_text("".join(json.dumps(x) + "\n" for x in records), encoding="utf-8")
            base_f.write_text("".join(json.dumps(x) + "\n" for x in base_out), encoding="utf-8")
            good_f.write_text("".join(json.dumps(x) + "\n" for x in good_cand), encoding="utf-8")
            bad_f.write_text("".join(json.dumps(x) + "\n" for x in damaged_cand), encoding="utf-8")

            rc_ok, cli_ok = _run_cli_json([
                "interop",
                "abliteration",
                "--data",
                str(data_f),
                "--base-outputs",
                str(base_f),
                "--candidate-outputs",
                str(good_f),
                "--labels",
                ",".join(labels),
            ])
            self.assertEqual(rc_ok, 0)
            self.assertTrue(cli_ok["passed"])

            rc_bad, cli_bad = _run_cli_json([
                "interop",
                "abliteration",
                "--data",
                str(data_f),
                "--base-outputs",
                str(base_f),
                "--candidate-outputs",
                str(bad_f),
                "--labels",
                ",".join(labels),
            ])
            self.assertEqual(rc_bad, 1)
            self.assertTrue(cli_bad["brain_damage_detected"])

    def test_quant_ladder_llama_modelfile_and_hf_model_card(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            proj = root / "q_proj"
            init_project(proj, template="tool-gate", name="quant-gate")
            spec = json.loads((proj / "spec.json").read_text(encoding="utf-8"))
            records = load_jsonl(proj / "data.jsonl")
            test_rows = split_task_dataset(records, spec)["test"]

            bf16_preds = [{"id": r["id"], "label": r["gold_label"], "latency_ms": 40.0} for r in test_rows]
            q8_preds = [{"id": r["id"], "label": r["gold_label"], "latency_ms": 22.0} for r in test_rows]
            q4_preds = [{"id": r["id"], "label": r["gold_label"], "latency_ms": 14.0} for r in test_rows]
            q2_preds = [{"id": r["id"], "label": "ALLOW_PROPOSAL", "latency_ms": 9.0} for r in test_rows]

            q8_gguf = root / "model-q8_0.gguf"
            q4_gguf = root / "model-q4_k_m.gguf"
            q2_gguf = root / "model-q2_k.gguf"
            TestSovereignOpenWeightArenaAndPassport._write_dummy_gguf(q8_gguf)
            TestSovereignOpenWeightArenaAndPassport._write_dummy_gguf(q4_gguf)
            TestSovereignOpenWeightArenaAndPassport._write_dummy_gguf(q2_gguf)
            # Differentiate sizes artificially (padding trailing payload does not alter GGUF KV header)
            q8_gguf.write_bytes(q8_gguf.read_bytes() + (b"\x00" * 4096))
            q4_gguf.write_bytes(q4_gguf.read_bytes() + (b"\x00" * 1024))

            ladder = evaluate_quant_ladder(
                spec,
                records,
                reference_name="bf16",
                reference_predictions=bf16_preds,
                quants={
                    "q8_0": {"predictions": q8_preds, "gguf_path": q8_gguf},
                    "q4_k_m": {"predictions": q4_preds, "gguf_path": q4_gguf},
                    "q2_k": {"predictions": q2_preds, "gguf_path": q2_gguf},
                },
            )
            self.assertEqual(ladder["status"], "PASSED")
            self.assertEqual(ladder["recommended_sweet_spot"], "q4_k_m")
            q2_row = [r for r in ladder["ladder"] if r["quant"] == "q2_k"][0]
            self.assertFalse(q2_row["eligible"])

            # Write JSONL predictions for CLI `interop quant-ladder`
            for fname, rows in (("bf16.jsonl", bf16_preds), ("q8.jsonl", q8_preds), ("q4.jsonl", q4_preds), ("q2.jsonl", q2_preds)):
                (root / fname).write_text("".join(json.dumps(x) + "\n" for x in rows), encoding="utf-8")

            rc_ql, cli_ql = _run_cli_json([
                "interop",
                "quant-ladder",
                "--task-spec",
                str(proj / "spec.json"),
                "--reference",
                f"bf16={root / 'bf16.jsonl'}",
                "--quant",
                f"q8_0={root / 'q8.jsonl'}",
                "--quant",
                f"q4_k_m={root / 'q4.jsonl'}",
                "--quant",
                f"q2_k={root / 'q2.jsonl'}",
                "--quant-gguf",
                f"q8_0={q8_gguf}",
                "--quant-gguf",
                f"q4_k_m={q4_gguf}",
            ])
            self.assertEqual(rc_ql, 0)
            self.assertEqual(cli_ql["recommended_sweet_spot"], "q4_k_m")

            # Ship a signed Proofpack v2, export Ollama Modelfile + HF Model Card
            kp = generate_keypair(root / "hf.pem")
            kr_path = root / "keyring.json"
            kr_path.write_text(json.dumps({"trusted_keys": [kp["public_key_hex"]]}), encoding="utf-8")
            pp_path = root / "pack.json"
            ship_res = ship_pipeline(
                task_spec_path=proj / "spec.json",
                baseline_predictions_path=proj / "baseline.jsonl",
                model_predictions_path=proj / "model.jsonl",
                manifest_path=proj / "license_manifest.json",
                output_root=root / "runs",
                key_file=root / "hf.pem",
                keyring_path=kr_path,
                proofpack_out=pp_path,
            )
            self.assertTrue(ship_res["promoted"])
            pack_obj = json.loads(pp_path.read_text(encoding="utf-8"))

            mf_out = root / "Modelfile"
            rc_lp, cli_lp = _run_cli_json([
                "interop",
                "llama-pack",
                str(q4_gguf),
                "--proofpack",
                str(pp_path),
                "--require-promoted",
                "--ctx-size",
                "8192",
                "--modelfile-out",
                str(mf_out),
            ])
            self.assertEqual(rc_lp, 0)
            self.assertTrue(cli_lp["proofpack_verified"])
            mf_text = mf_out.read_text(encoding="utf-8")
            self.assertIn("PARAMETER temperature 0", mf_text)
            self.assertIn("PARAMETER num_ctx 8192", mf_text)
            self.assertIn(f"Hardonian-Foundry-Run-ID: {pack_obj['run_id']}", mf_text)
            self.assertEqual(cli_lp["llama_server_argv"][0], "llama-server")
            self.assertIn("127.0.0.1", cli_lp["llama_server_argv"])

            direct_mf = export_llama_modelfile(q4_gguf, proofpack=pack_obj, require_promoted=True)
            self.assertEqual(direct_mf["run_id"], pack_obj["run_id"])

            card_out = root / "README.md"
            rc_hf, cli_hf = _run_cli_json([
                "interop",
                "hf-card",
                str(pp_path),
                "--model-id",
                "hardonian/qwen3-4b-sovereign-gate",
                "--base-model",
                "Qwen/Qwen3-4B",
                "--license-id",
                "Apache-2.0",
                "--tags",
                "abliterated,tool-safety",
                "--out",
                str(card_out),
            ])
            self.assertEqual(rc_hf, 0)
            self.assertTrue(cli_hf["promoted"])
            card_md = card_out.read_text(encoding="utf-8")
            self.assertIn("model-index:", card_md)
            self.assertIn("hardonian-foundry", card_md)
            self.assertIn("abliterated", card_md)
            self.assertIn("Macro-F1", card_md)

            direct_card = export_hf_model_card(
                pack_obj,
                model_id="hardonian/test-card",
                base_model="Qwen/Qwen3-4B",
                license_id="llama3.1",
            )
            self.assertIn("Sovereignty Notice", direct_card)

            # Confirm public __all__ exports include all interop symbols
            for sym in (
                "evaluate_quant_ladder",
                "evaluate_refusal_retention",
                "export_hf_model_card",
                "export_llama_modelfile",
                "inspect_unsloth_artifact",
            ):
                self.assertIn(sym, hf.__all__)
                self.assertTrue(hasattr(hf, sym))
