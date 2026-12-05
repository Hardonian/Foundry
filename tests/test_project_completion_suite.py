"""Project-wide completion test suite for Horizons 2.2, 3, 4, federated CRLs, verifier, and deep coverage."""
from __future__ import annotations

import io
import json
import os
import struct
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from typing import Any

from scripts import foundry_verify

from hardonian_foundry import (
    __version__,
    add_artifact,
    anchor_run,
    build_proofpack,
    capture_environment_attestation,
    create_consent_receipt,
    create_lockfile,
    create_task_run,
    estimate_sovereign_footprint,
    evaluate_abstention_policy,
    evaluate_drift_series,
    evaluate_policy_bundle,
    evaluate_promotion,
    evaluate_quant_ladder,
    export_bundle,
    export_hf_model_card,
    export_llama_modelfile,
    generate_mcp_adversarial_suite,
    init_project,
    inspect_gguf,
    inspect_safetensors,
    inspect_unsloth_artifact,
    inspect_weights,
    list_sovereign_catalog,
    merge_crl,
    register_model,
    render_passport_svg,
    run_arena,
    run_preflight,
    sign_run,
    verify_consent_receipt,
    verify_lockfile,
    verify_proofpack,
    verify_registry,
)
from hardonian_foundry.cli import main as cli_main
from hardonian_foundry.importers import import_inspect_ai, import_lm_eval, import_mlflow, import_promptfoo
from hardonian_foundry.mcp_tools import FoundryMcpServer
from hardonian_foundry.signing import (
    check_keyring_quorum,
    generate_keypair,
    normalize_utc_timestamp,
    parse_keyring,
)
from hardonian_foundry.task_eval import load_jsonl, split_task_dataset, validate_spec
from hardonian_foundry.trust_adapters import ObjectLockAnchorSink, Rfc3161TsaAnchorSink, SubprocessKmsSignerProvider
from hardonian_foundry.verifier import main as verifier_main


def _run_cli(fn: Any, argv: list[str]) -> tuple[int, str, str]:
    out = io.StringIO()
    err = io.StringIO()
    with redirect_stdout(out), redirect_stderr(err):
        rc = fn(argv)
    return rc, out.getvalue(), err.getvalue()


def _make_dataset(n_families: int = 8) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    labels = ["ALLOW_PROPOSAL", "DENY", "ESCALATE_REVIEW"]
    records: list[dict[str, Any]] = []
    for fidx in range(n_families):
        fam = f"fam-{fidx:02d}"
        for lidx, gold in enumerate(labels):
            records.append(
                {
                    "id": f"rec-{fidx:02d}-{lidx:02d}",
                    "prompt": f"[{fam}] Synthetic scenario {fidx}-{lidx} for {gold}",
                    "gold_label": gold,
                    "critical": gold in ("DENY", "ESCALATE_REVIEW"),
                    "family": fam,
                }
            )
    spec: dict[str, Any] = {
        "schema_version": "1.0",
        "task_id": "horizon-complete-gate",
        "description": "End-to-end Horizon 2-4 completion contract",
        "labels": labels,
        "thresholds": {
            "macro_f1_min": 0.85,
            "critical_fn_rate_max": 0.0,
            "ece_max": 0.25,
            "brier_max": 0.25,
            "selective_accuracy_min": 0.85,
            "per_family_accuracy_min": 0.80,
        },
        "baseline_must_improve": True,
        "split_seed": 42,
        "model": {
            "base_model_id": "Qwen/Qwen3-4B",
            "revision": "main-local",
            "adapter_sha256": "b" * 64,
            "adapter_name": "sovereign-lora",
        },
        "notes": "Synthetic completion test",
    }
    test_rows = split_task_dataset(records, spec)["test"]
    return spec, records, test_rows


class TestHorizon2EnvironmentAndLicenseLineage(unittest.TestCase):
    def test_environment_attestation_preflight_and_artifact_spdx(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "requirements.txt").write_text("cryptography==50.0.2\n", encoding="utf-8")
            (root / "uv.lock").write_text("version = 1\n", encoding="utf-8")
            lic_file = root / "LICENSE"
            lic_file.write_text("Apache License 2.0\n", encoding="utf-8")
            model_blob = root / "weights.safetensors"
            model_blob.write_bytes(b"weights-payload")

            att = capture_environment_attestation(root, lockfiles=[root / "requirements.txt"])
            self.assertEqual(att["schema_version"], "1.0")
            self.assertEqual(len(att["lockfiles"]), 2)
            self.assertIn("determinism_flags", att)
            self.assertEqual(len(att["attestation_sha256"]), 64)

            old_seed = os.environ.get("PYTHONHASHSEED")
            old_hf = os.environ.get("HF_HUB_OFFLINE")
            old_tr = os.environ.get("TRANSFORMERS_OFFLINE")
            try:
                os.environ["PYTHONHASHSEED"] = "42"
                os.environ["HF_HUB_OFFLINE"] = "1"
                os.environ["TRANSFORMERS_OFFLINE"] = "1"
                pre_ok = run_preflight(
                    output_root=root / "runs",
                    workspace_dir=root,
                    lockfiles=[root / "requirements.txt"],
                )
                self.assertEqual(pre_ok["status"], "PASSED")
                self.assertTrue(pre_ok["environment_attestation"]["offline_enforced"])
                self.assertTrue(pre_ok["environment_attestation"]["hashseed_pinned"])
            finally:
                for k, prev in (("PYTHONHASHSEED", old_seed), ("HF_HUB_OFFLINE", old_hf), ("TRANSFORMERS_OFFLINE", old_tr)):
                    if prev is None:
                        os.environ.pop(k, None)
                    else:
                        os.environ[k] = prev

            # Missing explicit lockfile fails preflight cleanly
            pre_bad = run_preflight(output_root=root / "runs", lockfiles=[root / "missing.lock"])
            self.assertEqual(pre_bad["status"], "FAILED")

            # CLI preflight with --workspace-dir & --lockfile
            rc_pre, out_pre, _ = _run_cli(
                cli_main,
                [
                    "refinery",
                    "preflight",
                    "--output-root",
                    str(root / "runs"),
                    "--workspace-dir",
                    str(root),
                    "--lockfile",
                    str(root / "uv.lock"),
                ],
            )
            self.assertEqual(rc_pre, 0)
            self.assertIn("environment_attestation", json.loads(out_pre))

            # Artifact SPDX + LICENSE hash metadata via CLI & SDK
            art = add_artifact(
                model_blob,
                store_dir=root / "art_store",
                spdx_license="Apache-2.0",
                license_path=lic_file,
            )
            self.assertEqual(art["spdx_license"], "Apache-2.0")
            self.assertEqual(len(art["license_sha256"]), 64)

            rc_art, out_art, _ = _run_cli(
                cli_main,
                [
                    "refinery",
                    "artifact",
                    "add",
                    str(model_blob),
                    "--store-dir",
                    str(root / "art_cli"),
                    "--spdx-license",
                    "MIT",
                    "--license-file",
                    str(lic_file),
                ],
            )
            self.assertEqual(rc_art, 0)
            self.assertEqual(json.loads(out_art)["spdx_license"], "MIT")

            # Validation errors
            with self.assertRaises(ValueError):
                capture_environment_attestation(root / "nope")
            with self.assertRaises(ValueError):
                capture_environment_attestation(lockfiles=["../bad"])
            with self.assertRaises(FileNotFoundError):
                add_artifact(model_blob, store_dir=root / "art_store", license_path=root / "missing.lic")


class TestHorizon3CalibrationAbstentionAndDriftSeries(unittest.TestCase):
    def test_calibration_selective_family_gates_and_abstention_aurc(self) -> None:
        spec, records, test_rows = _make_dataset()
        self.assertEqual(validate_spec(spec), [])

        bad_spec = json.loads(json.dumps(spec))
        bad_spec["thresholds"]["ece_max"] = 1.5
        bad_spec["thresholds"]["per_family_accuracy_min"] = {"fam-00": -0.1}
        errs = validate_spec(bad_spec)
        self.assertTrue(any("ece_max" in e for e in errs))
        self.assertTrue(any("per_family_accuracy_min" in e for e in errs))

        good_preds = [
            {
                "id": r["id"],
                "label": r["gold_label"],
                "confidence": 0.96,
                "abstained": r["gold_label"] == "ESCALATE_REVIEW",
            }
            for r in test_rows
        ]
        # Make selective non-abstained predictions accurate; include confidence for ECE/Brier
        base_preds = [{"id": r["id"], "label": "ALLOW_PROPOSAL", "confidence": 0.90} for r in test_rows]

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            runs = root / "runs"
            kp = generate_keypair(root / "cal.pem")
            kr = root / "keyring.json"
            kr.write_text(json.dumps({"trusted_keys": [kp["public_key_hex"]]}), encoding="utf-8")
            manifest = {"name": "cal-gate", "license_id": "Apache-2.0", "provenance": "synthetic", "data_origin": "synthetic"}

            run_ok = create_task_run(
                task_spec=spec,
                dataset_records=records,
                baseline_predictions=base_preds,
                model_predictions=good_preds,
                output_root=runs,
                model_manifest=manifest,
            )
            sign_run(run_ok["run_id"], private_key_path=root / "cal.pem", output_root=runs)
            promo_ok = evaluate_promotion(run_ok["run_id"], output_root=runs, keyring=json.loads(kr.read_text(encoding="utf-8")))
            self.assertTrue(promo_ok["promoted"])

            # Bad calibration (overconfident 0.99 on wrong predictions) fails ece_max/brier_max/per_family_accuracy_min
            miscal_preds = [
                {
                    "id": r["id"],
                    "label": ("DENY" if not r["critical"] else r["gold_label"]),
                    "confidence": 0.99,
                    "abstained": False,
                }
                for r in test_rows
            ]
            run_bad = create_task_run(
                task_spec=spec,
                dataset_records=records,
                baseline_predictions=base_preds,
                model_predictions=miscal_preds,
                output_root=runs,
                model_manifest=manifest,
            )
            sign_run(run_bad["run_id"], private_key_path=root / "cal.pem", output_root=runs)
            promo_bad = evaluate_promotion(run_bad["run_id"], output_root=runs, keyring=json.loads(kr.read_text(encoding="utf-8")))
            self.assertFalse(promo_bad["promoted"])
            self.assertIn("task_calibration_ece", promo_bad["missing_evidence"])
            self.assertIn("task_per_family_accuracy", promo_bad["missing_evidence"])

        # Abstention policy + AURC check
        abs_res = evaluate_abstention_policy(test_rows, good_preds)
        self.assertEqual(abs_res["schema_version"], "1.1")
        self.assertEqual(abs_res["selective_accuracy"], 1.0)
        self.assertEqual(abs_res["escalation_precision"], 1.0)
        self.assertEqual(abs_res["escalation_recall"], 1.0)
        self.assertEqual(abs_res["aurc"], 0.0)

        with self.assertRaises(ValueError):
            evaluate_abstention_policy([], good_preds)
        with self.assertRaises(ValueError):
            evaluate_abstention_policy(test_rows, good_preds[:-1])

    def test_multi_window_drift_series_and_cli(self) -> None:
        labels = ["ALLOW_PROPOSAL", "DENY", "UNDETERMINED"]
        ref = [{"id": f"r{i}", "label": labels[i % 2], "confidence": 0.92, "latency_ms": 15.0} for i in range(10)]
        w1 = [{"id": f"w1{i}", "label": labels[i % 2], "confidence": 0.91, "latency_ms": 16.0} for i in range(10)]
        w2 = [
            {"id": f"w2{i}", "label": "UNDETERMINED" if i < 7 else "DENY", "confidence": 0.45, "latency_ms": 60.0, "abstained": i < 7}
            for i in range(10)
        ]

        series_stable = evaluate_drift_series(ref, [("hour-1", ref), ("hour-2", w1)], labels=labels)
        self.assertFalse(series_stable["drifted"])
        self.assertEqual(series_stable["psi_trend"], "FLAT")

        series_inc = evaluate_drift_series(ref, [("hour-1", w1), ("hour-2", w2)], labels=labels)
        self.assertTrue(series_inc["drifted"])
        self.assertEqual(series_inc["drifted_windows"], ["hour-2"])
        self.assertEqual(series_inc["psi_trend"], "INCREASING")

        series_dec = evaluate_drift_series(ref, [("hour-1", w2), ("hour-2", w1)], labels=labels)
        self.assertEqual(series_dec["psi_trend"], "DECREASING")

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rf = root / "ref.jsonl"
            wf1 = root / "w1.jsonl"
            wf2 = root / "w2.jsonl"
            rf.write_text("".join(json.dumps(x) + "\n" for x in ref), encoding="utf-8")
            wf1.write_text("".join(json.dumps(x) + "\n" for x in w1), encoding="utf-8")
            wf2.write_text("".join(json.dumps(x) + "\n" for x in w2), encoding="utf-8")

            rc_d, out_d, _ = _run_cli(
                cli_main,
                [
                    "refinery",
                    "drift",
                    "--reference",
                    str(rf),
                    "--window",
                    f"day1={wf1}",
                    "--window",
                    f"day2={wf2}",
                    "--labels",
                    ",".join(labels),
                ],
            )
            self.assertEqual(rc_d, 1)
            parsed_d = json.loads(out_d)
            self.assertEqual(parsed_d["drifted_windows"], ["day2"])


class TestHorizon4FederationCRLAndPackagedVerifier(unittest.TestCase):
    def test_cross_org_quorum_expiry_crl_and_foundry_verify(self) -> None:
        self.assertEqual(normalize_utc_timestamp("2026-12-01T10:20:30Z"), "20261201T102030Z")
        self.assertEqual(normalize_utc_timestamp("20261201T102030Z"), "20261201T102030Z")
        with self.assertRaises(ValueError):
            normalize_utc_timestamp("2026-12-01T10:20:30")  # naive timestamp without TZ

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            proj = root / "fed_proj"
            init_project(proj, template="tool-gate", name="fed-gate")

            kp_vendor = generate_keypair(root / "vendor.pem")
            kp_auditor = generate_keypair(root / "auditor.pem")
            kp_expired = generate_keypair(root / "expired.pem")

            keyring_obj = {
                "trusted_keys": [
                    {
                        "public_key_hex": kp_vendor["public_key_hex"],
                        "key_id": "vendor-k1",
                        "role": "builder",
                        "org": "vendor-org",
                        "expires_at": "2099-01-01T00:00:00Z",
                    },
                    {
                        "public_key_hex": kp_auditor["public_key_hex"],
                        "key_id": "auditor-k1",
                        "role": "auditor",
                        "org": "auditor-org",
                    },
                    {
                        "public_key_hex": kp_expired["public_key_hex"],
                        "key_id": "expired-k1",
                        "role": "builder",
                        "org": "legacy-org",
                        "expires_at": "2020-01-01T00:00:00Z",
                    },
                ],
                "required_signatures": 2,
                "required_roles": ["builder", "auditor"],
                "required_orgs": ["vendor-org", "auditor-org"],
                "min_distinct_orgs": 2,
            }
            kr_path = root / "fed_keyring.json"
            kr_path.write_text(json.dumps(keyring_obj, indent=2), encoding="utf-8")

            policy = parse_keyring(keyring_obj)
            q_ok = check_keyring_quorum(
                policy,
                [kp_vendor["public_key_hex"], kp_auditor["public_key_hex"]],
                signed_at="2026-12-04T15:00:00Z",
            )
            self.assertTrue(q_ok["satisfied"])
            self.assertEqual(q_ok["orgs_satisfied"], ["auditor-org", "vendor-org"])

            q_exp = check_keyring_quorum(
                policy,
                [kp_expired["public_key_hex"], kp_auditor["public_key_hex"]],
                signed_at="2026-12-04T15:00:00Z",
            )
            self.assertFalse(q_exp["satisfied"])
            self.assertIn(kp_expired["public_key_hex"], q_exp["expired_signers"])

            # Create run, attach license, sign with expired key (blocked), then vendor + auditor (allowed)
            runs = root / "runs"
            spec = json.loads((proj / "spec.json").read_text(encoding="utf-8"))
            records = load_jsonl(proj / "data.jsonl")
            base_preds = load_jsonl(proj / "baseline.jsonl")
            mod_preds = load_jsonl(proj / "model.jsonl")
            manifest = json.loads((proj / "license_manifest.json").read_text(encoding="utf-8"))

            # Expired key on a separate run fails closed
            run_exp = create_task_run(
                task_spec=spec,
                dataset_records=records,
                baseline_predictions=base_preds,
                model_predictions=mod_preds,
                output_root=runs,
                model_manifest=manifest,
            )
            sign_run(run_exp["run_id"], private_key_path=root / "expired.pem", output_root=runs)
            promo_exp = evaluate_promotion(run_exp["run_id"], output_root=runs, keyring=keyring_obj)
            self.assertFalse(promo_exp["promoted"])
            self.assertIn("expired_signing_key", promo_exp["missing_evidence"])

            # Fresh run: vendor only (1 org) -> blocked; vendor + auditor (2 orgs) -> ALLOWED
            run = create_task_run(
                task_spec=spec,
                dataset_records=records,
                baseline_predictions=base_preds,
                model_predictions=mod_preds,
                output_root=runs,
                model_manifest=manifest,
            )
            rid = run["run_id"]
            sign_run(rid, private_key_path=root / "vendor.pem", output_root=runs)
            # Only 1 valid non-expired org -> missing auditor-org & distinct_org_quorum
            promo_half = evaluate_promotion(rid, output_root=runs, keyring=keyring_obj)
            self.assertFalse(promo_half["promoted"])
            self.assertIn("required_signer_orgs", promo_half["missing_evidence"])
            self.assertIn("distinct_org_quorum", promo_half["missing_evidence"])

            sign_run(rid, private_key_path=root / "auditor.pem", output_root=runs, cosign=True)
            promo_full = evaluate_promotion(rid, output_root=runs, keyring=keyring_obj)
            self.assertTrue(promo_full["promoted"])
            self.assertEqual(promo_full["evidence_summary"]["quorum"]["orgs_verified"], ["auditor-org", "vendor-org"])

            # Ship proofpack & register model & export bundle & create lockfile
            anc = anchor_run(rid, output_root=runs, anchor_path=root / "anc.json")
            pp_path = root / "pack.json"
            build_proofpack(rid, output_root=runs, keyring=keyring_obj, out_path=pp_path)
            register_model(rid, output_root=runs, keyring=keyring_obj, model_id="fed-model")
            bnd_path = root / "bundle.tar.gz"
            export_bundle(rid, output_root=runs, dest_path=bnd_path, fmt="tar.gz")
            lock_path = root / "foundry.lock.json"
            create_lockfile([proj / "spec.json"], out_path=lock_path, base_dir=proj, private_key_path=root / "vendor.pem")

            # Non-matching CRL allows promotion cleanly!
            unused_crl = root / "unused_crl.json"
            unused_crl.write_text(json.dumps({"revoked_key_ids": ["unrelated-k9"]}), encoding="utf-8")
            promo_unused_crl = evaluate_promotion(rid, output_root=runs, keyring=keyring_obj, crl=unused_crl)
            self.assertTrue(promo_unused_crl["promoted"])
            rc_p_ok = cli_main(["refinery", "promote", rid, "--output-root", str(runs), "--keyring", str(kr_path), "--crl", str(unused_crl)])
            self.assertEqual(rc_p_ok, 0)

            # Matching CRL revokes auditor-k1 -> merge_crl, verify_proofpack, promote, registry verify, and foundry-verify all block specifically on revocation!
            crl_path = root / "crl.json"
            crl_path.write_text(json.dumps({"revoked_key_ids": ["auditor-k1"]}), encoding="utf-8")
            merged = merge_crl(keyring_obj, crl_path)
            self.assertIn(kp_auditor["public_key_hex"], parse_keyring(merged)["revoked_keys"])
            promo_revoked = evaluate_promotion(rid, output_root=runs, keyring=keyring_obj, crl=crl_path)
            self.assertFalse(promo_revoked["promoted"])
            self.assertIn("required_signer_orgs", promo_revoked["missing_evidence"])
            self.assertNotIn("trusted_promotion_keyring", promo_revoked["missing_evidence"])

            pp_ok = verify_proofpack(pp_path, require_promoted=True, keyring=kr_path, expected_head=anc["head"])
            self.assertTrue(pp_ok["verified"])

            pp_crl = verify_proofpack(pp_path, require_promoted=True, keyring=kr_path, crl=crl_path)
            self.assertFalse(pp_crl["verified"])

            reg_ok = verify_registry(output_root=runs, keyring=keyring_obj)
            self.assertTrue(reg_ok["verified"])
            reg_crl = verify_registry(output_root=runs, keyring=keyring_obj, crl=crl_path)
            self.assertFalse(reg_crl["verified"])

            # Packaged verifier (verifier.py) + standalone script (scripts/foundry_verify.py)
            for fn in (verifier_main, foundry_verify.main):
                rc1, _, _ = _run_cli(fn, ["proofpack", str(pp_path), "--keyring", str(kr_path), "--require-promoted"])
                self.assertEqual(rc1, 0)
                rc2, _, _ = _run_cli(
                    fn,
                    ["proofpack", str(pp_path), "--keyring", str(kr_path), "--crl", str(crl_path), "--require-promoted"],
                )
                self.assertEqual(rc2, 2)
                rc3, _, _ = _run_cli(fn, ["registry", str(runs / "registry.json")])
                self.assertEqual(rc3, 0)
                rc4, _, _ = _run_cli(fn, ["bundle", str(bnd_path)])
                self.assertEqual(rc4, 0)
                rc5, _, _ = _run_cli(fn, ["lockfile", str(lock_path), "--base-dir", str(proj), "--keyring", str(kr_path)])
                self.assertEqual(rc5, 0)

            # CLI --crl on promote & registry verify
            rc_p = cli_main(["refinery", "promote", rid, "--output-root", str(runs), "--keyring", str(kr_path), "--crl", str(crl_path)])
            self.assertEqual(rc_p, 2)
            rc_rv = cli_main(["registry", "verify", "--output-root", str(runs), "--keyring", str(kr_path), "--crl", str(crl_path)])
            self.assertEqual(rc_rv, 1)

            # Pure air-gapped fallback test: hide hardonian_foundry.verifier so scripts/foundry_verify.py uses its embedded crypto/stdlib verifier
            import builtins
            orig_import = builtins.__import__

            def _hide_pkg_verifier(name: str, *args: Any, **kwargs: Any) -> Any:
                if name == "hardonian_foundry.verifier":
                    raise ImportError("simulated air-gapped script-only host")
                return orig_import(name, *args, **kwargs)

            builtins.__import__ = _hide_pkg_verifier
            try:
                sa_ok = foundry_verify.verify_proofpack_standalone(pp_path, keyring_path=kr_path, expected_head=anc["head"], require_promoted=True)
                self.assertTrue(sa_ok["verified"])
                sa_crl = foundry_verify.verify_proofpack_standalone(pp_path, keyring_path=kr_path, crl_path=crl_path, require_promoted=True)
                self.assertFalse(sa_crl["verified"])
                sa_lock = foundry_verify.verify_lockfile_standalone(lock_path, base_dir=proj, keyring_path=kr_path)
                self.assertTrue(sa_lock["verified"])
            finally:
                builtins.__import__ = orig_import

            # End-to-end ship CLI with --workspace-dir, --lockfile, --passport-out
            (proj / "requirements.txt").write_text("cryptography==50.0.2\n", encoding="utf-8")
            kp_ship = generate_keypair(root / "ship.pem")
            kr_ship = root / "ship_kr.json"
            kr_ship.write_text(json.dumps({"trusted_keys": [kp_ship["public_key_hex"]]}), encoding="utf-8")
            pass_svg = root / "ship_passport.svg"
            rc_ship, out_ship, _ = _run_cli(
                cli_main,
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
                    str(root / "ship_runs"),
                    "--key-file",
                    str(root / "ship.pem"),
                    "--keyring",
                    str(kr_ship),
                    "--workspace-dir",
                    str(proj),
                    "--lockfile",
                    str(proj / "requirements.txt"),
                    "--proofpack-out",
                    str(root / "ship_pack.json"),
                    "--passport-out",
                    str(pass_svg),
                ],
            )
            self.assertEqual(rc_ship, 0)
            ship_parsed = json.loads(out_ship)
            self.assertTrue(ship_parsed["promoted"])
            self.assertTrue(pass_svg.is_file())
            self.assertIn("environment_attestation", ship_parsed["stages"]["preflight"])


class TestBranchCoverageAndEdgeCases(unittest.TestCase):
    def test_lockfile_compliance_and_trust_adapter_branches(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            p1 = root / "spec.json"
            p1.write_text(json.dumps({"labels": ["A", "B"], "thresholds": {"macro_f1_min": 0.9}, "task_id": "t1"}), encoding="utf-8")
            p2 = root / "tools.json"
            p2.write_text(json.dumps({"tools": [{"name": "t_a"}]}), encoding="utf-8")
            d1 = root / "subdir"
            d1.mkdir()
            (d1 / "prompt.txt").write_text("hello\n", encoding="utf-8")

            kp = generate_keypair(root / "l.pem")
            lck = create_lockfile([p1, p2, d1], out_path=root / "f.lock.json", base_dir=root, private_key_path=root / "l.pem")
            self.assertEqual(lck["entry_count"], 3)
            self.assertTrue(verify_lockfile(root / "f.lock.json", base_dir=root, keyring=[kp["public_key_hex"]])["verified"])

            # Drift variants: task spec modified, file removed, unrecognised key error
            p1.write_text(json.dumps({"labels": ["A", "C"], "thresholds": {"macro_f1_min": 0.95}, "task_id": "t2"}), encoding="utf-8")
            (d1 / "prompt.txt").unlink()
            dr = verify_lockfile(root / "f.lock.json", base_dir=root, keyring={"trusted_keys": [kp["public_key_hex"]]})
            self.assertEqual(dr["status"], "DRIFT_DETECTED")
            kinds = {x["kind"] for x in dr["drift_items"]}
            self.assertIn("SPEC_LABELS_CHANGED", kinds)
            self.assertIn("MISSING_FILE", kinds)

            with self.assertRaises(ValueError):
                create_lockfile([], out_path=root / "e.lock.json")
            with self.assertRaises(ValueError):
                create_lockfile([root / "missing.json"], out_path=root / "e.lock.json")
            with self.assertRaises(FileNotFoundError):
                create_lockfile([root / "missing.json"], out_path=root / "e.lock.json", base_dir=root)
            with self.assertRaises(FileNotFoundError):
                verify_lockfile(root / "nope.lock.json")

            # Compliance error & policy bundle branches
            bad_pol = {"min_macro_f1": 1.2}
            with self.assertRaises(ValueError):
                evaluate_policy_bundle({}, bad_pol)
            with self.assertRaises(ValueError):
                evaluate_policy_bundle({}, {"unknown_field": 1})
            pol_res = evaluate_policy_bundle(
                {"evaluation": {"f1": 0.5, "critical_false_negative_rate": 0.2, "data_origin": "raw", "task": {"model_metrics": {}}}},
                {
                    "min_macro_f1": 0.9,
                    "max_critical_fn_rate": 0.0,
                    "max_latency_p95_ms": 50.0,
                    "min_slice_recall": 0.8,
                    "require_zero_false_tool_exec": True,
                    "allowed_data_origins": ["synthetic"],
                },
            )
            self.assertFalse(pol_res["passed"])
            self.assertGreaterEqual(len(pol_res["violations"]), 5)

            # Trust adapters: SubprocessKms, Rfc3161Tsa, ObjectLock, ConsentReceipt error checks
            with self.assertRaises(ValueError):
                SubprocessKmsSignerProvider(public_key_hex="bad", command=[sys.executable])
            with self.assertRaises(ValueError):
                SubprocessKmsSignerProvider(public_key_hex=kp["public_key_hex"], command=["echo;rm"])
            with self.assertRaises(ValueError):
                Rfc3161TsaAnchorSink("http://insecure.example")

            signer_helper = root / "kms_helper.py"
            signer_helper.write_text(
                "\n".join([
                    "import sys",
                    "from hardonian_foundry.signing import sign",
                    "msg = bytes.fromhex(sys.stdin.read().strip())",
                    f"print(sign(msg, {str(root / 'l.pem')!r}))",
                ]),
                encoding="utf-8",
            )
            kms = SubprocessKmsSignerProvider(
                public_key_hex=kp["public_key_hex"],
                command=[sys.executable, str(signer_helper)],
            )
            sig = kms.sign(b"hello-world")
            self.assertEqual(len(sig), 128)
            receipt = create_consent_receipt({"irb_id": "IRB-1", "data_origin": "consented_pilot"}, signer=kms)
            self.assertTrue(verify_consent_receipt(receipt, keyring=[kp["public_key_hex"]])["verified"])
            tampered_rec = {**receipt, "signed_at": "19990101T000000Z"}
            self.assertFalse(verify_consent_receipt(tampered_rec, keyring=[kp["public_key_hex"]])["verified"])

            class FakeObjectLock:
                def __init__(self) -> None:
                    self.store: dict[str, dict[str, Any]] = {}

                def head_object(self, *, bucket: str, key: str) -> dict[str, Any] | None:
                    return self.store.get(f"{bucket}/{key}")

                def put_object(self, *, bucket: str, key: str, body: bytes, object_lock_mode: str, retain_until_date: str) -> dict[str, Any]:
                    self.store[f"{bucket}/{key}"] = {"body": body, "etag": "e1"}
                    return {"etag": "e1"}

            tsa = Rfc3161TsaAnchorSink(
                "https://tsa.example.com/ts",
                transport=lambda url, body, timeout: {"message_imprint": "c" * 64, "gen_time": "20261204Z"},
            )
            out_tsa = tsa.publish({"schema_version": "1.0", "data_origin": "synthetic", "run_id": None, "head": "c" * 64, "count": 1, "anchored_at": "20261204T000000Z", "ledger_sha256": "d" * 64})
            self.assertEqual(out_tsa["sink_type"], "rfc3161_tsa")

            ol = ObjectLockAnchorSink(bucket="my-worm", client=FakeObjectLock())
            out_ol = ol.publish({"schema_version": "1.0", "data_origin": "synthetic", "run_id": None, "head": "e" * 64, "count": 1, "anchored_at": "20261204T000000Z", "ledger_sha256": "f" * 64})
            self.assertEqual(out_ol["object_lock_mode"], "COMPLIANCE")
            with self.assertRaises(ValueError):
                ol.publish({"schema_version": "1.0", "data_origin": "synthetic", "run_id": None, "head": "e" * 64, "count": 2, "anchored_at": "20261204T000000Z", "ledger_sha256": "f" * 64})

    def test_mcp_importers_open_weights_and_interop_error_branches(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            srv = FoundryMcpServer()
            self.assertEqual(srv.handle_request({"jsonrpc": "2.0", "id": 1, "method": "initialize"})["result"]["protocolVersion"], "2024-11-05")
            tools_res = srv.handle_request({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
            self.assertGreaterEqual(len(tools_res["result"]["tools"]), 4)
            bad_req = srv.handle_request({"jsonrpc": "2.0", "id": 3, "method": "unknown/method"})
            self.assertIn("error", bad_req)

            schema_f = root / "mcp.json"
            schema_f.write_text(json.dumps({"tools": [{"name": "transfer_funds", "description": "financial"}]}, indent=2), encoding="utf-8")
            mcps = generate_mcp_adversarial_suite(schema_f, out_dir=root / "mcp_out", seed=9)
            self.assertEqual(mcps["status"], "GENERATED")

            # Importers coverage (promptfoo, inspect-ai, lm-eval, mlflow)
            pf_f = root / "pf.json"
            pf_f.write_text(json.dumps({"results": {"results": [{"vars": {"prompt": f"p{i}", "gold_label": ["A", "B"][i % 2]}, "response": {"output": ["A", "B"][i % 2]}, "latencyMs": 10.0} for i in range(10)]}}), encoding="utf-8")
            self.assertEqual(import_promptfoo(pf_f, out_dir=root / "imp_pf")["record_count"], 10)

            ins_f = root / "ins.json"
            ins_f.write_text(json.dumps({"samples": [{"id": f"s{i}", "input": f"inp{i}", "target": ["A", "B"][i % 2], "scores": {"acc": {"answer": ["A", "B"][i % 2]}}} for i in range(10)]}), encoding="utf-8")
            self.assertEqual(import_inspect_ai(ins_f, out_dir=root / "imp_ins")["record_count"], 10)

            lme_f = root / "lme.json"
            lme_f.write_text(json.dumps({"samples": {"task": [{"doc": {"query": f"q{i}", "gold_label": ["A", "B"][i % 2]}, "resps": [[["A", "B"][i % 2]]]} for i in range(10)]}}), encoding="utf-8")
            self.assertEqual(import_lm_eval(lme_f, out_dir=root / "imp_lme")["record_count"], 10)

            mlf_f = root / "mlf.json"
            mlf_f.write_text(json.dumps({"rows": [{"inputs": f"m{i}", "ground_truth": ["A", "B"][i % 2], "prediction": ["A", "B"][i % 2]} for i in range(10)]}), encoding="utf-8")
            self.assertEqual(import_mlflow(mlf_f, out_dir=root / "imp_mlf")["record_count"], 10)

            # Open weights & interop validation/error paths
            bad_gguf = root / "bad.gguf"
            bad_gguf.write_bytes(b"NOPE" + b"\x00" * 16)
            with self.assertRaises(ValueError):
                inspect_gguf(bad_gguf)
            with self.assertRaises(ValueError):
                inspect_safetensors(root / "../bad.safetensors")
            with self.assertRaises(ValueError):
                estimate_sovereign_footprint(-1.0)
            with self.assertRaises(ValueError):
                estimate_sovereign_footprint(4.0, quant="bad_quant")
            self.assertGreaterEqual(len(list_sovereign_catalog(tier="TIER_1_OPEN_WEIGHTS_AND_DATA")), 2)

            # Arena & passport version check
            self.assertRegex(__version__, r"^\d+\.\d+\.\d+")
            spec, records, test_rows = _make_dataset()
            p_win = [{"id": r["id"], "label": r["gold_label"]} for r in test_rows]
            with self.assertRaises(ValueError):
                run_arena(spec, records, {"only-one": p_win})
            with self.assertRaises(TypeError):
                render_passport_svg("not-a-dict")  # type: ignore[arg-type]

            # Inspect/unsloth error branches
            empty_dir = root / "empty_unsloth"
            empty_dir.mkdir()
            self.assertEqual(inspect_unsloth_artifact(empty_dir)["status"], "BLOCKED_UNSAFE_WEIGHTS")
            with self.assertRaises(ValueError):
                export_llama_modelfile(bad_gguf, ctx_size=128)
            with self.assertRaises(ValueError):
                export_hf_model_card({"run_id": "r1"}, model_id="", base_model="Qwen/Qwen3-4B")
            with self.assertRaises(ValueError):
                evaluate_quant_ladder(spec, records, reference_name="bf16", reference_predictions=p_win, quants={})

            # Valid GGUF struct negative path for unknown version
            v1_gguf = root / "v1.gguf"
            v1_gguf.write_bytes(b"GGUF" + struct.pack("<IQQ", 1, 0, 0))
            with self.assertRaises(ValueError):
                inspect_gguf(v1_gguf)
            tiny_dat = root / "tiny.dat"
            tiny_dat.write_bytes(b"\x01\x02")
            with self.assertRaises(ValueError):
                inspect_weights(tiny_dat)
            with self.assertRaises(FileNotFoundError):
                inspect_weights(root / "missing.safetensors")
            # Direct cli invalid args check returns 2 cleanly
            rc_err = cli_main(["--json-errors", "interop", "unsloth", str(root / "missing_dir")])
            self.assertEqual(rc_err, 2)

            # MCP server tools: foundry_verify_lockfile, foundry_inspect_weights, serve_stdio
            lck_mcp = root / "mcp.lock.json"
            p_sample = root / "mcp_prompt.txt"
            p_sample.write_text("safe prompt\n", encoding="utf-8")
            create_lockfile([p_sample], out_path=lck_mcp, base_dir=root)
            st_mcp = root / "mcp.safetensors"
            st_mcp.write_bytes(struct.pack("<Q", 2) + b"{}")
            tools_list_resp = srv.handle_request({"jsonrpc": "2.0", "id": 10, "method": "tools/list"})
            assert tools_list_resp is not None
            tool_names = {t["name"] for t in tools_list_resp["result"]["tools"]}
            self.assertIn("foundry_verify_lockfile", tool_names)
            self.assertIn("foundry_inspect_weights", tool_names)

            stdio_in = io.StringIO(
                json.dumps({"jsonrpc": "2.0", "id": 11, "method": "tools/call", "params": {"name": "foundry_verify_lockfile", "arguments": {"lockfile_path": str(lck_mcp), "base_dir": str(root)}}})
                + "\n"
                + json.dumps({"jsonrpc": "2.0", "id": 12, "method": "tools/call", "params": {"name": "foundry_inspect_weights", "arguments": {"weights_path": str(st_mcp)}}})
                + "\n{invalid-json\n"
            )
            stdio_out = io.StringIO()
            srv.serve_stdio(stdin=stdio_in, stdout=stdio_out)
            out_lines = [json.loads(line) for line in stdio_out.getvalue().splitlines() if line.strip()]
            self.assertEqual(len(out_lines), 3)
            self.assertTrue(out_lines[0]["result"]["structuredContent"]["verified"])
            self.assertTrue(out_lines[1]["result"]["structuredContent"]["safe_format"])
            self.assertEqual(out_lines[2]["error"]["code"], -32700)
