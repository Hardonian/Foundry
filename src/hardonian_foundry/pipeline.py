"""Zero-ceremony Python quick_gate and end-to-end atomic `foundry ship` orchestrator."""
from __future__ import annotations

import json
import tempfile
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from . import signing
from .canonical import digest
from .proofpack import build_proofpack
from .refinery_attestation import anchor_run, load_keyring, sign_run
from .refinery_gates import evaluate_promotion
from .refinery_preflight import run_preflight
from .refinery_runs import create_run, create_task_run, generate_audit_report
from .refinery_validation import validate_dataset
from .task_eval import (
    compare_task_predictions,
    load_jsonl,
    load_predictor_dataset,
    scan_dataset_pii,
    split_task_dataset,
    validate_spec,
    validate_task_dataset,
)
from .tenancy import TenantContext


def quick_gate(
    records: Sequence[dict[str, Any]],
    *,
    labels: Sequence[str],
    baseline_fn: Callable[[dict[str, Any]], str] | None = None,
    model_fn: Callable[[dict[str, Any]], str] | None = None,
    baseline_predictions: Sequence[dict[str, Any]] | None = None,
    model_predictions: Sequence[dict[str, Any]] | None = None,
    task_id: str = "quick-gate",
    macro_f1_min: float = 0.85,
    critical_fn_rate_max: float = 0.0,
    split_seed: int = 42,
    output_root: str | Path | None = None,
    model_manifest: dict[str, Any] | None = None,
    private_key_path: str | Path | None = None,
    signer: signing.SignerProvider | None = None,
    keyring: Any = None,
) -> dict[str, Any]:
    """Run dataset validation, PII pre-gate, family-disjoint split eval, ledger run, and Proofpack v2 in one call."""
    record_list = list(records)
    label_list = list(labels)
    spec: dict[str, Any] = {
        "schema_version": "1.0",
        "task_id": task_id,
        "description": f"Quick gate evaluation for {task_id}",
        "labels": label_list,
        "thresholds": {
            "macro_f1_min": macro_f1_min,
            "critical_fn_rate_max": critical_fn_rate_max,
        },
        "baseline_must_improve": True,
        "split_seed": split_seed,
        "model": {
            "base_model_id": f"quick-gate/{task_id}",
            "revision": "v1.0.0",
            "adapter_sha256": digest({"task_id": task_id, "labels": label_list}),
            "adapter_name": f"{task_id}-candidate",
        },
    }
    spec_errors = validate_spec(spec)
    if spec_errors:
        raise ValueError(f"invalid quick_gate task spec: {'; '.join(spec_errors)}")

    val = validate_task_dataset(record_list, spec)
    if val["status"] != "VALID":
        raise ValueError(f"dataset validation failed: {'; '.join(val['errors'])}")

    pii = scan_dataset_pii(record_list)
    if not pii["clean"]:
        raise ValueError(f"PII/secret pre-gate blocked run ({pii['violation_count']} finding(s))")

    splits = split_task_dataset(record_list, spec)
    test_rows = splits["test"]

    if baseline_predictions is not None:
        base_preds = list(baseline_predictions)
    elif callable(baseline_fn):
        base_preds = [{"id": row["id"], "label": str(baseline_fn(row))} for row in test_rows]
    else:
        raise ValueError("either baseline_fn or baseline_predictions must be provided")

    if model_predictions is not None:
        mod_preds = list(model_predictions)
    elif callable(model_fn):
        mod_preds = [{"id": row["id"], "label": str(model_fn(row))} for row in test_rows]
    else:
        raise ValueError("either model_fn or model_predictions must be provided")

    comparison = compare_task_predictions(spec, record_list, base_preds, mod_preds, n_bootstrap=100)

    def _execute_in_root(root_dir: str | Path) -> dict[str, Any]:
        run_rec = create_task_run(
            task_spec=spec,
            dataset_records=record_list,
            baseline_predictions=base_preds,
            model_predictions=mod_preds,
            output_root=root_dir,
            model_manifest=model_manifest,
        )
        run_id = run_rec["run_id"]
        if (private_key_path is not None or signer is not None) and model_manifest is not None:
            sign_run(run_id, private_key_path=private_key_path, signer=signer, output_root=root_dir)
        promo = evaluate_promotion(run_id, output_root=root_dir, keyring=keyring)
        pack = build_proofpack(run_id, output_root=root_dir, keyring=keyring)

        raw_eval = run_rec.get("evaluation") or {}
        raw_task = raw_eval.get("task") if isinstance(raw_eval, dict) else {}
        base_f1 = ((raw_task or {}).get("baseline") or {}).get("macro_f1")
        mod_f1 = ((raw_task or {}).get("model_metrics") or {}).get("macro_f1")
        cfn = (raw_eval or {}).get("critical_false_negative_rate") if isinstance(raw_eval, dict) else None
        return {
            "run_id": run_id,
            "status": promo["status"],
            "promoted": promo["promoted"],
            "review_required": True,
            "pii_clean": True,
            "baseline_macro_f1": base_f1,
            "model_macro_f1": mod_f1,
            "critical_fn_rate": cfn,
            "comparison": comparison,
            "promotion": promo,
            "proofpack": pack,
        }

    if output_root is not None:
        return _execute_in_root(output_root)
    with tempfile.TemporaryDirectory(prefix="foundry-quick-gate-") as tmp:
        return _execute_in_root(tmp)


def ship_pipeline(
    *,
    task_spec_path: str | Path | None = None,
    data_path: str | Path | None = None,
    baseline_predictions_path: str | Path | None = None,
    model_predictions_path: str | Path | None = None,
    ood_predictions_path: str | Path | None = None,
    manifest_path: str | Path | None = None,
    output_root: str | Path | None = None,
    key_file: str | Path | None = None,
    signer: signing.SignerProvider | None = None,
    keyring_path: str | Path | None = None,
    crl_path: str | Path | None = None,
    worm_dir: str | Path | None = None,
    anchor_out: str | Path | None = None,
    proofpack_out: str | Path | None = None,
    report_out: str | Path | None = None,
    report_format: str = "json",
    compliance_profile: str | None = None,
    workspace_dir: str | Path | None = None,
    lockfiles: Sequence[str | Path] | None = None,
    passport_out: str | Path | None = None,
    tenant_context: TenantContext | None = None,
) -> dict[str, Any]:
    """Execute full fail-closed promotion pipeline: validate -> PII scan -> preflight -> run -> sign -> anchor -> promote -> proofpack -> report."""
    manifest: dict[str, Any] | None = None
    if manifest_path is not None:
        manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))

    keyring: Any = load_keyring(keyring_path) if keyring_path is not None else None
    if crl_path is not None and keyring is not None:
        keyring = signing.merge_crl(keyring, crl_path)
    stages: dict[str, Any] = {}

    if task_spec_path is not None:
        if baseline_predictions_path is None or model_predictions_path is None:
            raise ValueError("task-mode ship requires baseline_predictions_path and model_predictions_path")
        spec_file = Path(task_spec_path).resolve()
        spec = json.loads(spec_file.read_text(encoding="utf-8"))
        spec_errors = validate_spec(spec)
        if spec_errors:
            raise ValueError(f"invalid task spec: {'; '.join(spec_errors)}")
        if data_path is not None:
            records = load_jsonl(data_path)
        else:
            records, _ = load_predictor_dataset(spec, spec_file.parent)
        val = validate_task_dataset(records, spec)
        stages["validate_dataset"] = val
        if val["status"] != "VALID":
            raise ValueError(f"dataset validation failed: {'; '.join(val['errors'])}")
        pii = scan_dataset_pii(records)
        stages["scan_pii"] = pii
        if not pii["clean"]:
            raise ValueError(f"PII/secret scan blocked ship ({pii['violation_count']} finding(s))")

        pre = run_preflight(
            dataset=records,
            output_root=output_root,
            model_manifest=manifest,
            task_spec=spec,
            lockfiles=lockfiles,
            workspace_dir=workspace_dir,
        )
        stages["preflight"] = pre
        if pre["status"] != "PASSED":
            raise ValueError("training/safety preflight failed")

        base_preds = load_jsonl(baseline_predictions_path)
        mod_preds = load_jsonl(model_predictions_path)
        ood_preds = load_jsonl(ood_predictions_path) if ood_predictions_path is not None else None
        run_rec = create_task_run(
            task_spec=spec,
            dataset_records=records,
            baseline_predictions=base_preds,
            model_predictions=mod_preds,
            output_root=output_root,
            model_manifest=manifest,
            ood_challenge_predictions=ood_preds,
            tenant_context=tenant_context,
        )
    else:
        custom_records = json.loads(Path(data_path).read_text(encoding="utf-8")) if data_path is not None else None
        if custom_records is not None:
            val_std = validate_dataset(custom_records)
            stages["validate_dataset"] = val_std
            if val_std["status"] != "VALID":
                raise ValueError("dataset validation failed")
            pii = scan_dataset_pii(custom_records)
            stages["scan_pii"] = pii
            if not pii["clean"]:
                raise ValueError(f"PII/secret scan blocked ship ({pii['violation_count']} finding(s))")
        pre = run_preflight(
            dataset=custom_records,
            output_root=output_root,
            model_manifest=manifest,
            lockfiles=lockfiles,
            workspace_dir=workspace_dir,
        )
        stages["preflight"] = pre
        run_rec = create_run(
            output_root=output_root,
            dataset=custom_records,
            model_manifest=manifest,
            tenant_context=tenant_context,
        )

    run_id = run_rec["run_id"]
    stages["run_id"] = run_id

    if key_file is not None or signer is not None:
        stages["sign"] = sign_run(run_id, private_key_path=key_file, signer=signer, output_root=output_root)

    exp_head: str | None = None
    exp_count: int | None = None
    if worm_dir is not None or anchor_out is not None:
        anc = anchor_run(run_id, output_root=output_root, anchor_path=anchor_out, worm_dir=worm_dir)
        stages["anchor"] = anc
        exp_head = str(anc["head"])
        exp_count = int(anc["count"])

    promo = evaluate_promotion(
        run_id,
        output_root=output_root,
        keyring=keyring,
        expected_head=exp_head,
        expected_count=exp_count,
        tenant_context=tenant_context,
    )
    stages["promote"] = promo

    if proofpack_out is not None:
        stages["proofpack"] = build_proofpack(
            run_id,
            output_root=output_root,
            keyring=keyring,
            expected_head=exp_head,
            expected_count=exp_count,
            tenant_context=tenant_context,
            out_path=proofpack_out,
        )

    rep = generate_audit_report(
        run_id,
        output_root=output_root,
        keyring=keyring,
        expected_head=exp_head,
        expected_count=exp_count,
        tenant_context=tenant_context,
        fmt=report_format,
        out_path=report_out,
        compliance_profile=compliance_profile,
    )
    stages["report"] = {
        "status": rep["status"],
        "ledger_head": rep.get("ledger_head"),
        "saved_path": rep.get("saved_path"),
    }
    if compliance_profile is not None:
        stages["compliance"] = rep.get("compliance")

    passport_path: str | None = None
    if passport_out is not None:
        from .open_weights import render_passport_svg

        raw_pp = stages.get("proofpack")
        pass_source: dict[str, Any] = raw_pp if isinstance(raw_pp, dict) else rep
        svg = render_passport_svg(pass_source)
        p_dest = Path(passport_out).resolve()
        p_dest.parent.mkdir(parents=True, exist_ok=True)
        p_dest.write_text(svg + "\n", encoding="utf-8")
        passport_path = str(p_dest)

    return {
        "run_id": run_id,
        "status": promo["status"],
        "promoted": promo["promoted"],
        "review_required": True,
        "ledger_head": rep.get("ledger_head"),
        "missing_evidence": promo["missing_evidence"],
        "reasons": promo["reasons"],
        "proofpack_path": stages.get("proofpack", {}).get("saved_path") if isinstance(stages.get("proofpack"), dict) else None,
        "report_path": rep.get("saved_path"),
        "passport_path": passport_path,
        "stages": stages,
    }
