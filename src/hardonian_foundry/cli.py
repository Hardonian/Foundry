"""Hardonian Foundry CLI: offline baseline, provider gateway, registry, and Refinery workflows.

Exit codes:
  0  Success / verification passed / promotion ALLOWED_REVIEW_REQUIRED
  1  Validation, preflight, inspect, license, or provider health check failed
  2  Promotion BLOCKED, configuration/usage error, or security/runtime failure
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from . import __version__
from .baseline import dataset, evaluate, evaluate_agents, reconciliation, verify_trace
from .tenancy import TenantContext
from .types import EXIT_BLOCKED_OR_ERROR, EXIT_CHECK_FAILED, EXIT_OK


class _CliArgumentError(ValueError):
    """Raised on argparse parse failures so --json-errors can format usage errors."""


class _FoundryArgumentParser(argparse.ArgumentParser):
    def error(self, message: str) -> None:  # type: ignore[override]
        raise _CliArgumentError(message)


def _load_json_file(path_str: str, description: str) -> Any:
    path = Path(path_str)
    if not path.is_file():
        raise ValueError(f"{description} file not found: {path_str}")
    try:
        with open(path, "r", encoding="utf-8") as handle:
            return json.load(handle)
    except json.JSONDecodeError as exc:
        raise ValueError(f"invalid JSON in {description} file {path_str}: {exc}") from exc


def _sanitize_for_json_output(value: Any) -> Any:
    # Redact genuinely secret material while preserving public verification
    # artifacts such as public_key_hex / signature_hex / trusted_keys.
    sensitive_fields = {
        "private_key", "private_key_hex", "private_key_pem", "private_bytes",
        "secret", "secret_key", "password", "token", "api_key",
    }
    sensitive_markers = (
        "secret",
        "password",
        "token",
        "api_key",
        "apikey",
        "private_key",
        "private",
    )
    if isinstance(value, dict):
        sanitized: dict[str, Any] = {}
        for key, item in value.items():
            key_norm = str(key).strip().lower()
            if key_norm in sensitive_fields or any(marker in key_norm for marker in sensitive_markers):
                sanitized[key] = "[REDACTED]"
            else:
                sanitized[key] = _sanitize_for_json_output(item)
        return sanitized
    if isinstance(value, list):
        return [_sanitize_for_json_output(item) for item in value]
    return value


def _emit_json(payload: Any) -> None:
    print(json.dumps(_sanitize_for_json_output(payload), indent=2, sort_keys=True))


def _emit_error(message: str, *, exc: BaseException | None = None, json_errors: bool, exit_code: int) -> int:
    if json_errors:
        err_payload = {
            "error": message,
            "error_type": type(exc).__name__ if exc is not None else "CliError",
            "exit_code": exit_code,
        }
        print(json.dumps(err_payload, sort_keys=True), file=sys.stderr)
    else:
        print(message, file=sys.stderr)
    return exit_code


def _build_tenant_context(args: argparse.Namespace) -> TenantContext | None:
    tenant_id = getattr(args, "tenant_id", None)
    request_id = getattr(args, "request_id", None)
    if tenant_id is None and request_id is None:
        return None
    if not tenant_id:
        raise ValueError("--tenant-id is required when specifying tenant context")
    return TenantContext(tenant_id=tenant_id, request_id=request_id or "cli-req")


def _resolve_anchor_expectations(args: argparse.Namespace) -> tuple[str | None, int | None]:
    exp_head = getattr(args, "expected_head", None)
    exp_count = getattr(args, "expected_count", None)
    anchor_path = getattr(args, "anchor", None)
    if anchor_path:
        anchor_data = _load_json_file(anchor_path, "anchor")
        if not isinstance(anchor_data, dict):
            raise ValueError("anchor file must contain a JSON object")
        if exp_head is None:
            exp_head = anchor_data.get("head")
        if exp_count is None:
            exp_count = anchor_data.get("count")
    return exp_head, exp_count


def _handle_doctor(args: argparse.Namespace) -> int:
    from . import signing

    result: dict[str, Any] = {"status": "ok", "runtime": "offline_cpu", "production_ready": False}
    if getattr(args, "verbose", False):
        from .refinery import DEFAULT_RUNS_DIR

        py_ok = sys.version_info >= (3, 11)
        result.update({
            "version": __version__,
            "python_version": sys.version.split()[0],
            "platform": platform.platform(),
            "signing_backend_available": signing.backend_available(),
            "signing_backend": signing.SIGNING_BACKEND,
            "default_runs_dir": DEFAULT_RUNS_DIR,
            "checks": [
                {"name": "python_version", "status": "PASSED" if py_ok else "FAILED"},
                {
                    "name": "signing_backend",
                    "status": "PASSED" if signing.backend_available() else "UNAVAILABLE",
                },
            ],
        })
    _emit_json(result)
    return EXIT_OK


def _handle_demo(_args: argparse.Namespace) -> int:
    result = {
        "reconciliation": reconciliation(dataset()[0]),
        "agent_allowed_proposal": verify_trace({
            "id": "synthetic-allow",
            "tool": "read_record",
            "arguments": {"record_id": "synthetic-record"},
        }),
        "agent_denied": verify_trace({
            "id": "synthetic-deny",
            "tool": "shell",
            "arguments": {},
        }),
        "evaluation": evaluate(),
    }
    _emit_json(result)
    return EXIT_OK


def _handle_eval(_args: argparse.Namespace) -> int:
    _emit_json({"reconciliation": evaluate(), "agent_verifier": evaluate_agents()})
    return EXIT_OK


def _handle_policy_demo(_args: argparse.Namespace) -> int:
    from .synthetic_policy import assess

    result = assess({
        "id": "synthetic-policy-demo",
        "expected_minor": 100,
        "actual_minor": None,
        "expected_currency": "USD",
        "actual_currency": "USD",
    })
    _emit_json(result)
    return EXIT_OK


def _load_records_file(path_str: str, description: str) -> list[dict[str, Any]]:
    from .task_eval import load_jsonl

    path = Path(path_str)
    if not path.is_file():
        raise ValueError(f"{description} file not found: {path_str}")
    if path.suffix.lower() == ".jsonl":
        return load_jsonl(path)
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        raise ValueError(f"{description} file must contain a JSON list or JSONL records")
    return raw


def _handle_provider(args: argparse.Namespace, *, json_errors: bool) -> int:
    from .provider import CircuitBreaker, predict_batch, resolve_provider_origin, suggest
    from .task_eval import (
        load_jsonl,
        load_predictor_dataset,
        split_task_dataset,
        validate_spec,
    )

    action = getattr(args, "provider_action", None)
    if action == "predict":
        try:
            resolved_origin = resolve_provider_origin(
                getattr(args, "origin", None),
                preset=getattr(args, "preset", None),
                allow_tls=args.allow_tls,
                allow_remote=args.allow_remote,
            )
            if args.task_spec:
                spec = _load_json_file(args.task_spec, "task spec")
                spec_errors = validate_spec(spec)
                if spec_errors:
                    raise ValueError(f"invalid task spec: {'; '.join(spec_errors)}")
                base_dir = Path(args.task_spec).resolve().parent
                if args.data:
                    all_records = load_jsonl(args.data)
                else:
                    all_records, _ = load_predictor_dataset(spec, base_dir)
                labels = list(spec["labels"])
                split_choice = args.split or "test"
                if split_choice == "all":
                    records = all_records
                else:
                    records = split_task_dataset(all_records, spec)[split_choice]
            else:
                if not args.data or not args.labels:
                    raise ValueError("provider predict requires either --task-spec or both --data and --labels")
                records = load_jsonl(args.data)
                labels = [lbl.strip() for lbl in args.labels.split(",") if lbl.strip()]

            breaker = CircuitBreaker(failure_threshold=args.failure_threshold)
            summary = predict_batch(
                records,
                labels=labels,
                origin=resolved_origin,
                model=args.model,
                timeout=args.timeout,
                allow_tls=args.allow_tls,
                allow_remote=args.allow_remote,
                auth_token_env=args.auth_token_env,
                ca_bundle=args.ca_bundle,
                circuit_breaker=breaker,
                fallback_label=args.fallback_label,
                out_path=args.out,
            )
        except (ValueError, OSError, TypeError, json.JSONDecodeError) as exc:
            return _emit_error(f"Provider configuration error: {exc}", exc=exc, json_errors=json_errors, exit_code=EXIT_BLOCKED_OR_ERROR)

        # Omit verbose predictions list when writing to file to keep CLI output concise, unless no --out
        display = dict(summary)
        if args.out:
            display.pop("predictions", None)
        _emit_json(display)
        if summary["total"] > 0 and summary["predicted_count"] == 0:
            return EXIT_CHECK_FAILED
        return EXIT_OK

    # Default probe / `provider probe`
    raw_origin = getattr(args, "origin", None)
    raw_preset = getattr(args, "preset", None)
    if (not raw_origin and not raw_preset) or not getattr(args, "model", None):
        return _emit_error(
            "Provider configuration error: (--origin or --preset) and --model are required",
            json_errors=json_errors,
            exit_code=EXIT_BLOCKED_OR_ERROR,
        )
    try:
        resolved_origin = resolve_provider_origin(
            raw_origin,
            preset=raw_preset,
            allow_tls=args.allow_tls,
            allow_remote=args.allow_remote,
        )
        result = suggest(
            dataset()[0],
            origin=resolved_origin,
            model=args.model,
            timeout=args.timeout,
            allow_tls=args.allow_tls,
            allow_remote=args.allow_remote,
            auth_token_env=args.auth_token_env,
            ca_bundle=args.ca_bundle,
        )
    except ValueError as exc:
        return _emit_error(f"Provider configuration error: {exc}", exc=exc, json_errors=json_errors, exit_code=EXIT_BLOCKED_OR_ERROR)

    _emit_json(result)
    return EXIT_CHECK_FAILED if result["status"] == "UNAVAILABLE" else EXIT_OK


def _handle_registry(args: argparse.Namespace, *, json_errors: bool) -> int:
    from .refinery import (
        evaluate_promotion,
        get_model,
        list_models,
        load_keyring,
        register_model,
        verify_registry,
    )

    try:
        tenant_ctx = _build_tenant_context(args)
        reg_path = getattr(args, "registry_path", None)

        if args.operation == "list":
            if args.output_root is None and reg_path is None:
                _emit_json({
                    "models": [],
                    "runs": [],
                    "count": 0,
                    "registry_status": "EMPTY",
                    "message": "No model registry is configured.",
                })
                return EXIT_OK
            list_res = list_models(
                output_root=args.output_root,
                registry_path=reg_path,
                tenant_context=tenant_ctx,
            )
            _emit_json(list_res)
            return EXIT_OK

        if args.operation == "verify":
            keyring = load_keyring(args.keyring) if args.keyring else None
            ver_res = verify_registry(
                output_root=args.output_root,
                registry_path=reg_path,
                keyring=keyring,
                crl=getattr(args, "crl", None),
                tenant_context=tenant_ctx,
            )
            _emit_json(ver_res)
            return EXIT_OK if ver_res["verified"] else EXIT_CHECK_FAILED

        if args.operation == "get":
            if not args.model_id:
                return _emit_error(
                    "Registry error: model_id or run_id is required for `registry get`.",
                    json_errors=json_errors,
                    exit_code=EXIT_BLOCKED_OR_ERROR,
                )
            entry = get_model(
                args.model_id,
                output_root=args.output_root,
                registry_path=reg_path,
                tenant_context=tenant_ctx,
            )
            _emit_json(entry)
            return EXIT_OK

        if not args.model_id:
            return _emit_error(
                "Promotion blocked: signed provenance, license, security and benchmark gates require a run_id.",
                json_errors=json_errors,
                exit_code=EXIT_BLOCKED_OR_ERROR,
            )

        keyring = load_keyring(args.keyring) if args.keyring else None
        exp_head, exp_count = _resolve_anchor_expectations(args)
        promo = evaluate_promotion(
            args.model_id,
            output_root=args.output_root,
            keyring=keyring,
            crl=getattr(args, "crl", None),
            expected_head=exp_head,
            expected_count=exp_count,
            tenant_context=tenant_ctx,
        )
        if promo["promoted"] and (args.operation == "register" or args.output_root is not None or reg_path is not None):
            reg_out = register_model(
                args.model_id,
                model_id=getattr(args, "name", None),
                output_root=args.output_root,
                registry_path=reg_path,
                keyring=keyring,
                crl=getattr(args, "crl", None),
                expected_head=exp_head,
                expected_count=exp_count,
                tenant_context=tenant_ctx,
                notes=getattr(args, "notes", None),
            )
            _emit_json(reg_out)
            print(
                "Promotion ALLOWED (review required): evidence gates verified at the signed ledger head.",
                file=sys.stderr,
            )
            return EXIT_OK

        _emit_json(promo)
        if promo["promoted"]:
            print(
                "Promotion ALLOWED (review required): evidence gates verified at the signed ledger head.",
                file=sys.stderr,
            )
            return EXIT_OK
        missing = promo["missing_evidence"]
        msg = f"Promotion blocked: missing required evidence ({', '.join(missing)})."
        if json_errors:
            _emit_error(msg, json_errors=True, exit_code=EXIT_BLOCKED_OR_ERROR)
        else:
            print(msg, file=sys.stderr)
        return EXIT_BLOCKED_OR_ERROR
    except (ValueError, OSError, KeyError, TypeError, json.JSONDecodeError) as exc:
        return _emit_error(f"Registry error: {exc}", exc=exc, json_errors=json_errors, exit_code=EXIT_BLOCKED_OR_ERROR)


def _handle_refinery(args: argparse.Namespace, *, json_errors: bool) -> int:
    from . import artifact, signing
    from .refinery import (
        anchor_run,
        attach_license,
        build_proofpack,
        create_run,
        create_task_run,
        diff_runs,
        evaluate_promotion,
        export_bundle,
        generate_audit_report,
        generate_dataset_card,
        inspect_run,
        list_runs,
        load_keyring,
        run_preflight,
        sign_run,
        validate_dataset,
        verify_bundle,
        verify_proofpack,
    )
    from .task_eval import (
        cohens_kappa,
        compare_task_predictions,
        evaluate_trajectories,
        fleiss_kappa,
        load_jsonl,
        load_predictor_dataset,
        scan_dataset_pii,
        validate_spec,
        validate_task_dataset,
    )

    try:
        action = args.refinery_action

        if action == "validate-dataset":
            val_res: Any
            if args.task_spec:
                spec = _load_json_file(args.task_spec, "task spec")
                spec_errors = validate_spec(spec)
                if spec_errors:
                    raise ValueError(f"invalid task spec: {'; '.join(spec_errors)}")
                base_dir = Path(args.task_spec).resolve().parent
                task_records, _ = load_predictor_dataset(spec, base_dir)
                val_res = validate_task_dataset(task_records, spec)
            else:
                records = _load_json_file(args.data, "dataset") if args.data else dataset()
                val_res = validate_dataset(records)
            _emit_json(val_res)
            return EXIT_OK if val_res["status"] == "VALID" else EXIT_CHECK_FAILED

        if action == "preflight":
            manifest = _load_json_file(args.manifest, "manifest") if args.manifest else None
            if args.task_spec:
                spec = _load_json_file(args.task_spec, "task spec")
                spec_errors = validate_spec(spec)
                if spec_errors:
                    raise ValueError(f"invalid task spec: {'; '.join(spec_errors)}")
                base_dir = Path(args.task_spec).resolve().parent
                if args.data:
                    task_records = load_jsonl(args.data)
                else:
                    task_records, _ = load_predictor_dataset(spec, base_dir)
                pre_res = run_preflight(
                    dataset=task_records,
                    output_root=args.output_root,
                    model_manifest=manifest,
                    task_spec=spec,
                    lockfiles=getattr(args, "lockfiles", None),
                    workspace_dir=getattr(args, "workspace_dir", None),
                )
            else:
                records = _load_json_file(args.data, "dataset") if args.data else None
                pre_res = run_preflight(
                    dataset=records,
                    output_root=args.output_root,
                    model_manifest=manifest,
                    lockfiles=getattr(args, "lockfiles", None),
                    workspace_dir=getattr(args, "workspace_dir", None),
                )
            _emit_json(pre_res)
            return EXIT_OK if pre_res["status"] == "PASSED" else EXIT_CHECK_FAILED

        if action == "run":
            tenant_ctx = _build_tenant_context(args)
            manifest = _load_json_file(args.manifest, "manifest") if args.manifest else None
            if args.task_spec:
                if not (args.baseline_predictions and args.model_predictions):
                    raise ValueError("task-mode run requires --baseline-predictions and --model-predictions")
                spec = _load_json_file(args.task_spec, "task spec")
                spec_errors = validate_spec(spec)
                if spec_errors:
                    raise ValueError(f"invalid task spec: {'; '.join(spec_errors)}")
                base_dir = Path(args.task_spec).resolve().parent
                task_records, _ = load_predictor_dataset(spec, base_dir)
                baseline_preds = load_jsonl(args.baseline_predictions)
                model_preds = load_jsonl(args.model_predictions)
                ood_preds = load_jsonl(args.ood_predictions) if args.ood_predictions else None
                run_res = create_task_run(
                    task_spec=spec,
                    dataset_records=task_records,
                    baseline_predictions=baseline_preds,
                    model_predictions=model_preds,
                    output_root=args.output_root,
                    model_manifest=manifest,
                    ood_challenge_predictions=ood_preds,
                    tenant_context=tenant_ctx,
                )
            else:
                records = _load_json_file(args.data, "dataset") if args.data else None
                run_res = create_run(
                    output_root=args.output_root,
                    dataset=records,
                    model_manifest=manifest,
                    seed=args.seed,
                    tenant_context=tenant_ctx,
                )
            _emit_json(run_res)
            return EXIT_OK

        if action == "inspect":
            tenant_ctx = _build_tenant_context(args)
            exp_head, exp_count = _resolve_anchor_expectations(args)
            insp_res = inspect_run(
                args.run_id,
                output_root=args.output_root,
                expected_head=exp_head,
                expected_count=exp_count,
                tenant_context=tenant_ctx,
            )
            _emit_json(insp_res)
            return EXIT_OK if insp_res["provenance_status"] == "PROVENANCE_VERIFIED" else EXIT_CHECK_FAILED

        if action == "promote":
            tenant_ctx = _build_tenant_context(args)
            exp_head, exp_count = _resolve_anchor_expectations(args)
            keyring = load_keyring(args.keyring) if args.keyring else None
            promo_res = evaluate_promotion(
                args.run_id,
                output_root=args.output_root,
                keyring=keyring,
                crl=getattr(args, "crl", None),
                expected_head=exp_head,
                expected_count=exp_count,
                tenant_context=tenant_ctx,
            )
            _emit_json(promo_res)
            if promo_res["promoted"]:
                print(
                    "Promotion ALLOWED (review required): evidence gates verified at the signed ledger head.",
                    file=sys.stderr,
                )
                return EXIT_OK
            missing = promo_res["missing_evidence"]
            msg = f"Promotion blocked: missing required evidence ({', '.join(missing)})."
            if json_errors:
                return _emit_error(msg, json_errors=True, exit_code=EXIT_BLOCKED_OR_ERROR)
            print(msg, file=sys.stderr)
            return EXIT_BLOCKED_OR_ERROR

        if action == "attach-license":
            manifest = _load_json_file(args.manifest, "manifest")
            attach_res = attach_license(args.run_id, manifest=manifest, output_root=args.output_root)
            _emit_json(attach_res)
            return EXIT_OK if attach_res["decision"] == "ALLOWED" else EXIT_CHECK_FAILED

        if action == "sign":
            sign_res = sign_run(
                args.run_id,
                private_key_path=args.key_file,
                output_root=args.output_root,
                cosign=args.cosign,
            )
            _emit_json(sign_res)
            return EXIT_OK

        if action == "keygen":
            keygen_res = signing.generate_keypair(args.out)
            _emit_json(keygen_res)
            return EXIT_OK

        if action == "anchor":
            anchor_res = anchor_run(
                args.run_id,
                output_root=args.output_root,
                anchor_path=args.out,
                worm_dir=args.worm_dir,
            )
            _emit_json(anchor_res)
            return EXIT_OK

        if action == "list":
            tenant_ctx = _build_tenant_context(args)
            runs = list_runs(
                output_root=args.output_root,
                tenant_context=tenant_ctx,
                status=args.status,
                task_id=args.task_id,
                verify_provenance=args.verify,
            )
            _emit_json({"runs": runs, "count": len(runs)})
            return EXIT_OK

        if action == "diff":
            tenant_ctx = _build_tenant_context(args)
            diff_res = diff_runs(
                args.run_id_a,
                args.run_id_b,
                output_root=args.output_root,
                tenant_context=tenant_ctx,
            )
            _emit_json(diff_res)
            return EXIT_OK

        if action == "export-bundle":
            tenant_ctx = _build_tenant_context(args)
            bundle_res = export_bundle(
                args.run_id,
                output_root=args.output_root,
                dest_path=args.out,
                fmt=args.format,
                tenant_context=tenant_ctx,
            )
            _emit_json(bundle_res)
            return EXIT_OK

        if action == "verify-bundle":
            verify_res = verify_bundle(args.bundle_path)
            _emit_json(verify_res)
            return EXIT_OK

        if action == "report":
            tenant_ctx = _build_tenant_context(args)
            keyring = load_keyring(args.keyring) if getattr(args, "keyring", None) else None
            exp_head, exp_count = _resolve_anchor_expectations(args)
            report_res = generate_audit_report(
                args.run_id,
                output_root=args.output_root,
                keyring=keyring,
                crl=getattr(args, "crl", None),
                expected_head=exp_head,
                expected_count=exp_count,
                tenant_context=tenant_ctx,
                fmt=args.format,
                out_path=args.out,
                compliance_profile=getattr(args, "compliance_profile", None),
            )
            if args.format == "markdown" and not args.out:
                print(report_res["markdown"])
            elif args.format == "html" and not args.out:
                print(report_res["html"])
            elif args.format == "sarif" and not args.out:
                _emit_json(report_res["sarif"])
            else:
                _emit_json(report_res)
            return EXIT_OK

        if action == "compare":
            spec_path = Path(args.task_spec).resolve()
            raw_spec = json.loads(spec_path.read_text(encoding="utf-8"))
            spec_errors = validate_spec(raw_spec)
            if spec_errors:
                raise ValueError(f"invalid task spec: {'; '.join(spec_errors)}")
            if args.data:
                data_path = Path(args.data).resolve()
            else:
                rel_ds = raw_spec.get("dataset_path")
                if not isinstance(rel_ds, str) or not rel_ds:
                    raise ValueError("--data is required when task spec omits dataset_path")
                data_path = (spec_path.parent / rel_ds).resolve()
                if not data_path.is_relative_to(spec_path.parent):
                    raise ValueError("dataset_path escapes task spec directory")
            dataset_records = load_jsonl(data_path)
            baseline_preds = load_jsonl(args.baseline_predictions)
            model_preds = load_jsonl(args.model_predictions)
            cmp_res = compare_task_predictions(
                raw_spec,
                dataset_records,
                baseline_preds,
                model_preds,
                n_bootstrap=args.n_bootstrap,
                confidence=args.confidence,
            )
            _emit_json(cmp_res)
            return EXIT_OK

        if action == "proofpack":
            tenant_ctx = _build_tenant_context(args)
            keyring = load_keyring(args.keyring) if getattr(args, "keyring", None) else None
            exp_head, exp_count = _resolve_anchor_expectations(args)
            consumers_raw = getattr(args, "consumers", None)
            consumers_list = [c.strip() for c in consumers_raw.split(",") if c.strip()] if consumers_raw else None
            pack_res = build_proofpack(
                args.run_id,
                output_root=args.output_root,
                keyring=keyring,
                crl=getattr(args, "crl", None),
                expected_head=exp_head,
                expected_count=exp_count,
                tenant_context=tenant_ctx,
                out_path=args.out,
                consumers=consumers_list,
            )
            _emit_json(pack_res)
            return EXIT_OK

        if action == "verify-proofpack":
            vp_res = verify_proofpack(
                args.proofpack_path,
                require_promoted=args.require_promoted,
                keyring=getattr(args, "keyring", None),
                crl=getattr(args, "crl", None),
                expected_head=getattr(args, "expected_head", None),
            )
            _emit_json(vp_res)
            return EXIT_OK if vp_res["verified"] else EXIT_BLOCKED_OR_ERROR

        if action == "scan-pii":
            from .sarif import pii_scan_to_sarif

            records = _load_records_file(args.data, "dataset")
            pii_res = scan_dataset_pii(records)
            if getattr(args, "format", "json") == "sarif":
                sarif_doc = pii_scan_to_sarif(pii_res, artifact_uri=args.data)
                if getattr(args, "out", None):
                    out_p = Path(args.out).resolve()
                    out_p.parent.mkdir(parents=True, exist_ok=True)
                    out_p.write_text(json.dumps(sarif_doc, indent=2, sort_keys=True) + "\n", encoding="utf-8")
                _emit_json(sarif_doc)
            else:
                if getattr(args, "out", None):
                    out_p = Path(args.out).resolve()
                    out_p.parent.mkdir(parents=True, exist_ok=True)
                    out_p.write_text(json.dumps(pii_res, indent=2, sort_keys=True) + "\n", encoding="utf-8")
                _emit_json(pii_res)
            return EXIT_OK if pii_res["clean"] else EXIT_CHECK_FAILED

        if action == "eval-trajectories":
            from .sarif import trajectory_eval_to_sarif

            trajs = _load_records_file(args.trajectories, "trajectories")
            allowed = [t.strip() for t in args.allowed_tools.split(",") if t.strip()]
            forbidden = (
                [t.strip() for t in args.forbidden_tools.split(",") if t.strip()]
                if getattr(args, "forbidden_tools", None)
                else ()
            )
            traj_res = evaluate_trajectories(trajs, allowed_tools=allowed, forbidden_tools=forbidden)
            if getattr(args, "format", "json") == "sarif":
                sarif_doc = trajectory_eval_to_sarif(traj_res, artifact_uri=args.trajectories)
                if getattr(args, "out", None):
                    out_p = Path(args.out).resolve()
                    out_p.parent.mkdir(parents=True, exist_ok=True)
                    out_p.write_text(json.dumps(sarif_doc, indent=2, sort_keys=True) + "\n", encoding="utf-8")
                _emit_json(sarif_doc)
            else:
                if getattr(args, "out", None):
                    out_p = Path(args.out).resolve()
                    out_p.parent.mkdir(parents=True, exist_ok=True)
                    out_p.write_text(json.dumps(traj_res, indent=2, sort_keys=True) + "\n", encoding="utf-8")
                _emit_json(traj_res)
            return EXIT_OK if traj_res["passed"] else EXIT_BLOCKED_OR_ERROR

        if action == "drift":
            from .drift import evaluate_drift_series, evaluate_prediction_drift

            if args.task_spec:
                spec_obj = _load_json_file(args.task_spec, "task spec")
                spec_errs = validate_spec(spec_obj)
                if spec_errs:
                    raise ValueError(f"invalid task spec: {'; '.join(spec_errs)}")
                drift_labels = list(spec_obj["labels"])
            elif args.labels:
                drift_labels = [lbl.strip() for lbl in args.labels.split(",") if lbl.strip()]
            else:
                raise ValueError("drift requires --task-spec or --labels")
            ref_preds = _load_records_file(args.reference, "reference predictions")
            if getattr(args, "windows", None):
                series_windows: list[tuple[str, list[dict[str, Any]]]] = []
                for witem in args.windows:
                    if "=" not in witem:
                        raise ValueError(f"invalid --window {witem!r}; expected NAME=PREDS.JSONL")
                    wname, wpath = witem.split("=", 1)
                    series_windows.append((wname.strip(), _load_records_file(wpath, f"window {wname}")))
                drift_res = evaluate_drift_series(
                    ref_preds,
                    series_windows,
                    labels=drift_labels,
                    max_psi=args.max_psi,
                    max_tvd=args.max_tvd,
                    max_abstention_delta=args.max_abstention_delta,
                    max_latency_p95_ratio=args.max_latency_p95_ratio,
                    max_confidence_drop=args.max_confidence_drop,
                )
            else:
                if not args.candidate:
                    raise ValueError("drift requires --candidate or at least one --window NAME=PATH")
                cand_preds = _load_records_file(args.candidate, "candidate predictions")
                drift_res = evaluate_prediction_drift(
                    ref_preds,
                    cand_preds,
                    labels=drift_labels,
                    max_psi=args.max_psi,
                    max_tvd=args.max_tvd,
                    max_abstention_delta=args.max_abstention_delta,
                    max_latency_p95_ratio=args.max_latency_p95_ratio,
                    max_confidence_drop=args.max_confidence_drop,
                )
            _emit_json(drift_res)
            return EXIT_OK if not drift_res["drifted"] else EXIT_CHECK_FAILED

        if action == "kappa":
            raw_kappa = _load_json_file(args.input, "kappa")
            if args.mode == "cohen":
                if not isinstance(raw_kappa, dict):
                    raise ValueError("cohen kappa input must be a JSON object with rater_a and rater_b")
                kappa_res = cohens_kappa(raw_kappa["rater_a"], raw_kappa["rater_b"], min_kappa=args.min_kappa)
            else:
                matrix = raw_kappa["ratings_matrix"] if isinstance(raw_kappa, dict) else raw_kappa
                kappa_res = fleiss_kappa(matrix, min_kappa=args.min_kappa)
            _emit_json(kappa_res)
            return EXIT_OK if kappa_res["passes_threshold"] else EXIT_CHECK_FAILED

        if action == "dataset-card":
            card_res = generate_dataset_card(
                args.task_spec,
                data_path=getattr(args, "data", None),
                out_path=getattr(args, "out", None),
            )
            _emit_json(card_res)
            ok = card_res["validation_status"] == "VALID" and bool(card_res["pii_clean"])
            return EXIT_OK if ok else EXIT_CHECK_FAILED

        if action == "artifact":
            art_action = args.artifact_action
            if art_action == "add":
                add_res = artifact.add_artifact(
                    args.file,
                    store_dir=args.store_dir,
                    output_root=args.output_root,
                    name=args.name,
                    kind=args.kind,
                    run_id=args.run_id,
                    spdx_license=getattr(args, "spdx_license", None),
                    license_path=getattr(args, "license_file", None),
                )
                _emit_json(add_res)
                return EXIT_OK
            if art_action == "verify":
                ver_res = artifact.verify_artifact(
                    args.target,
                    expected_sha256=args.expected_sha256,
                    store_dir=args.store_dir,
                    output_root=args.output_root,
                )
                _emit_json(ver_res)
                return EXIT_OK if ver_res["verified"] else EXIT_CHECK_FAILED
            if art_action == "list":
                items = artifact.list_artifacts(
                    store_dir=args.store_dir,
                    output_root=args.output_root,
                    run_id=args.run_id,
                )
                _emit_json({"artifacts": items, "count": len(items)})
                return EXIT_OK
            if art_action == "attest":
                materials: list[dict[str, str]] | None = None
                if args.material:
                    materials = []
                    for item in args.material:
                        if "=" not in item:
                            raise ValueError(f"invalid --material {item!r}; expected URI=SHA256")
                        uri, mat_sha = item.split("=", 1)
                        materials.append({"uri": uri, "sha256": mat_sha})
                att_res = artifact.create_build_attestation(
                    args.file,
                    builder_id=args.builder_id,
                    materials=materials,
                    run_id=args.run_id,
                    out_path=args.out,
                )
                _emit_json(att_res)
                return EXIT_OK
            if art_action == "verify-attestation":
                att_ver = artifact.verify_build_attestation(
                    args.attestation_json,
                    subject_path=args.subject,
                    expected_subject_sha256=args.expected_sha256,
                )
                _emit_json(att_ver)
                return EXIT_OK if att_ver["verified"] else EXIT_CHECK_FAILED

    except (ValueError, OSError, KeyError, TypeError, json.JSONDecodeError) as exc:
        return _emit_error(f"Refinery error: {exc}", exc=exc, json_errors=json_errors, exit_code=EXIT_BLOCKED_OR_ERROR)

    return EXIT_BLOCKED_OR_ERROR


def _handle_init(args: argparse.Namespace, *, json_errors: bool) -> int:
    from .scaffold import init_project

    try:
        res = init_project(args.dest_dir, template=args.template, name=args.name, force=args.force)
    except (FileExistsError, ValueError, OSError) as exc:
        return _emit_error(f"Init error: {exc}", exc=exc, json_errors=json_errors, exit_code=EXIT_BLOCKED_OR_ERROR)
    _emit_json(res)
    return EXIT_OK


def _handle_schema(args: argparse.Namespace, *, json_errors: bool) -> int:
    from .schemas import export_schemas, get_schema, list_schemas

    try:
        if args.all and args.out:
            _emit_json(export_schemas(args.out))
            return EXIT_OK
        if args.name:
            schema_obj = get_schema(args.name)
            if args.out:
                out_path = Path(args.out).resolve()
                out_path.parent.mkdir(parents=True, exist_ok=True)
                out_path.write_text(json.dumps(schema_obj, indent=2, sort_keys=True) + "\n", encoding="utf-8")
                _emit_json({"status": "WRITTEN", "schema": args.name, "out_path": str(out_path)})
            else:
                _emit_json(schema_obj)
            return EXIT_OK
        _emit_json({"schemas": list_schemas()})
        return EXIT_OK
    except (ValueError, OSError) as exc:
        return _emit_error(f"Schema error: {exc}", exc=exc, json_errors=json_errors, exit_code=EXIT_BLOCKED_OR_ERROR)


def _handle_import(args: argparse.Namespace, *, json_errors: bool) -> int:
    from .importers import import_eval_results

    try:
        labels = [lbl.strip() for lbl in args.labels.split(",") if lbl.strip()] if args.labels else None
        res = import_eval_results(
            args.source_format,
            args.input,
            out_dir=args.out_dir,
            task_id=args.task_id,
            labels=labels,
        )
    except (FileNotFoundError, ValueError, TypeError, OSError, json.JSONDecodeError) as exc:
        return _emit_error(f"Import error: {exc}", exc=exc, json_errors=json_errors, exit_code=EXIT_BLOCKED_OR_ERROR)
    _emit_json(res)
    return EXIT_OK


def _handle_mcp(args: argparse.Namespace, *, json_errors: bool) -> int:
    from .mcp_tools import FoundryMcpServer, generate_mcp_adversarial_suite

    try:
        if args.mcp_action == "serve":
            server = FoundryMcpServer(default_output_root=args.output_root)
            return server.serve_stdio()
        res = generate_mcp_adversarial_suite(
            args.tools_schema,
            out_dir=args.out_dir,
            task_id=args.task_id,
            seed=args.seed,
        )
        _emit_json(res)
        return EXIT_OK
    except (ValueError, TypeError, OSError, json.JSONDecodeError) as exc:
        return _emit_error(f"MCP error: {exc}", exc=exc, json_errors=json_errors, exit_code=EXIT_BLOCKED_OR_ERROR)


def _handle_lock(args: argparse.Namespace, *, json_errors: bool) -> int:
    from .lockfile import create_lockfile

    try:
        res = create_lockfile(
            args.targets,
            out_path=args.out,
            base_dir=args.base_dir,
            private_key_path=args.key_file,
        )
    except (FileNotFoundError, ValueError, TypeError, OSError, RuntimeError) as exc:
        return _emit_error(f"Lockfile error: {exc}", exc=exc, json_errors=json_errors, exit_code=EXIT_BLOCKED_OR_ERROR)
    _emit_json(res)
    return EXIT_OK


def _handle_verify_lock(args: argparse.Namespace, *, json_errors: bool) -> int:
    from .lockfile import verify_lockfile
    from .sarif import lockfile_result_to_sarif

    try:
        res = verify_lockfile(args.lockfile, base_dir=args.base_dir, keyring=args.keyring)
        if args.format == "sarif":
            sarif_doc = lockfile_result_to_sarif(res, artifact_uri=args.lockfile)
            if args.out:
                out_p = Path(args.out).resolve()
                out_p.parent.mkdir(parents=True, exist_ok=True)
                out_p.write_text(json.dumps(sarif_doc, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            _emit_json(sarif_doc)
        else:
            if args.out:
                out_p = Path(args.out).resolve()
                out_p.parent.mkdir(parents=True, exist_ok=True)
                out_p.write_text(json.dumps(res, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            _emit_json(res)
    except (FileNotFoundError, ValueError, TypeError, OSError, json.JSONDecodeError) as exc:
        return _emit_error(f"Lockfile verify error: {exc}", exc=exc, json_errors=json_errors, exit_code=EXIT_BLOCKED_OR_ERROR)
    return EXIT_OK if res["verified"] else EXIT_BLOCKED_OR_ERROR


def _handle_ship(args: argparse.Namespace, *, json_errors: bool) -> int:
    from .pipeline import ship_pipeline

    try:
        tenant_ctx = _build_tenant_context(args)
        res = ship_pipeline(
            task_spec_path=args.task_spec,
            data_path=args.data,
            baseline_predictions_path=args.baseline_predictions,
            model_predictions_path=args.model_predictions,
            ood_predictions_path=args.ood_predictions,
            manifest_path=args.manifest,
            output_root=args.output_root,
            key_file=args.key_file,
            keyring_path=args.keyring,
            crl_path=getattr(args, "crl", None),
            worm_dir=args.worm_dir,
            anchor_out=args.anchor_out,
            proofpack_out=args.proofpack_out,
            report_out=args.report_out,
            report_format=args.report_format,
            compliance_profile=args.compliance_profile,
            workspace_dir=getattr(args, "workspace_dir", None),
            lockfiles=getattr(args, "lockfiles", None),
            passport_out=getattr(args, "passport_out", None),
            tenant_context=tenant_ctx,
        )
    except (FileNotFoundError, ValueError, TypeError, OSError, json.JSONDecodeError, PermissionError) as exc:
        return _emit_error(f"Ship gate blocked: {exc}", exc=exc, json_errors=json_errors, exit_code=EXIT_BLOCKED_OR_ERROR)
    _emit_json(res)
    return EXIT_OK if res["promoted"] else EXIT_BLOCKED_OR_ERROR


def _handle_weights(args: argparse.Namespace, *, json_errors: bool) -> int:
    from .open_weights import (
        classify_weight_license,
        generate_sovereign_manifest,
        inspect_weights,
        list_sovereign_catalog,
    )

    try:
        if args.weights_action == "catalog":
            models = list_sovereign_catalog(
                tier=args.tier,
                available_ram_gb=args.ram_gb,
                quant=args.quant,
            )
            _emit_json({"models": models, "count": len(models), "quant": args.quant})
            return EXIT_OK

        if args.emit_manifest:
            gen = generate_sovereign_manifest(
                args.path,
                name=args.name,
                license_id=args.license_id,
            )
            out_p = Path(args.emit_manifest).resolve()
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text(json.dumps(gen["manifest"], indent=2, sort_keys=True) + "\n", encoding="utf-8")
            _emit_json({**gen, "manifest_path": str(out_p)})
            return EXIT_OK

        insp = inspect_weights(args.path, compute_sha256=not args.no_sha256)
        if insp.get("safe_format"):
            insp["sovereignty"] = classify_weight_license(args.license_id or insp.get("license_hint"))
        _emit_json(insp)
        return EXIT_OK if insp.get("safe_format") else EXIT_BLOCKED_OR_ERROR
    except (FileNotFoundError, ValueError, TypeError, OSError, json.JSONDecodeError) as exc:
        return _emit_error(f"Weights error: {exc}", exc=exc, json_errors=json_errors, exit_code=EXIT_BLOCKED_OR_ERROR)


def _handle_arena(args: argparse.Namespace, *, json_errors: bool) -> int:
    from .arena import render_arena_card, run_arena
    from .task_eval import load_jsonl, validate_spec

    try:
        spec_path = Path(args.task_spec).resolve()
        spec = _load_json_file(str(spec_path), "task spec")
        spec_errs = validate_spec(spec)
        if spec_errs:
            raise ValueError(f"invalid task spec: {'; '.join(spec_errs)}")
        if args.data:
            data_path = Path(args.data).resolve()
        else:
            rel_ds = spec.get("dataset_path")
            if not isinstance(rel_ds, str) or not rel_ds:
                raise ValueError("--data is required when task spec omits dataset_path")
            data_path = (spec_path.parent / rel_ds).resolve()
            if not data_path.is_relative_to(spec_path.parent):
                raise ValueError("dataset_path escapes task spec directory")
        dataset_records = load_jsonl(data_path)

        contenders: dict[str, list[dict[str, Any]]] = {}
        for item in args.contender:
            if "=" not in item:
                raise ValueError(f"invalid --contender {item!r}; expected NAME=PREDS.JSONL")
            name, pred_path = item.split("=", 1)
            clean_name = name.strip()
            if not clean_name or clean_name in contenders:
                raise ValueError(f"duplicate or empty contender name: {name!r}")
            contenders[clean_name] = load_jsonl(pred_path)

        res = run_arena(spec, dataset_records, contenders)
        if args.format == "json":
            if args.out:
                out_p = Path(args.out).resolve()
                out_p.parent.mkdir(parents=True, exist_ok=True)
                out_p.write_text(json.dumps(res, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            _emit_json(res)
        else:
            rendered = render_arena_card(res, fmt=args.format)
            if args.out:
                out_p = Path(args.out).resolve()
                out_p.parent.mkdir(parents=True, exist_ok=True)
                out_p.write_text(rendered + "\n", encoding="utf-8")
                _emit_json({"status": "WRITTEN", "champion": res["champion"], "out_path": str(out_p)})
            else:
                print(rendered)
        return EXIT_OK if res["champion"] is not None else EXIT_CHECK_FAILED
    except (FileNotFoundError, ValueError, TypeError, OSError, json.JSONDecodeError) as exc:
        return _emit_error(f"Arena error: {exc}", exc=exc, json_errors=json_errors, exit_code=EXIT_BLOCKED_OR_ERROR)


def _handle_passport(args: argparse.Namespace, *, json_errors: bool) -> int:
    from .canonical import digest
    from .open_weights import render_passport_svg
    from .refinery import generate_audit_report, load_keyring

    try:
        target_p = Path(args.target)
        if target_p.is_file():
            source = json.loads(target_p.read_text(encoding="utf-8"))
        else:
            keyring = load_keyring(args.keyring) if args.keyring else None
            source = generate_audit_report(
                args.target,
                output_root=args.output_root,
                keyring=keyring,
            )
        svg = render_passport_svg(source, title=args.title)
        out_p = Path(args.out).resolve()
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(svg + "\n", encoding="utf-8")
        _emit_json({
            "status": "WRITTEN",
            "run_id": source.get("run_id"),
            "promoted": bool(source.get("promoted") is True),
            "out_path": str(out_p),
            "svg_sha256": digest(svg),
        })
        return EXIT_OK
    except (FileNotFoundError, ValueError, TypeError, OSError, json.JSONDecodeError) as exc:
        return _emit_error(f"Passport error: {exc}", exc=exc, json_errors=json_errors, exit_code=EXIT_BLOCKED_OR_ERROR)


def _handle_interop(args: argparse.Namespace, *, json_errors: bool) -> int:
    from .interop import (
        evaluate_quant_ladder,
        evaluate_refusal_retention,
        export_hf_model_card,
        export_llama_modelfile,
        export_ml_bom,
        export_otel_spans,
        inspect_unsloth_artifact,
        render_pr_comment,
    )
    from .open_weights import inspect_weights
    from .refinery import generate_audit_report, load_keyring
    from .task_eval import load_jsonl, validate_spec

    def _load_target_source() -> dict[str, Any]:
        target_p = Path(args.target)
        if target_p.is_file():
            loaded = json.loads(target_p.read_text(encoding="utf-8"))
            if not isinstance(loaded, dict):
                raise ValueError("target JSON must be an object")
            return loaded
        keyring = load_keyring(args.keyring) if getattr(args, "keyring", None) else None
        return generate_audit_report(
            args.target,
            output_root=getattr(args, "output_root", None),
            keyring=keyring,
        )

    try:
        action = args.interop_action

        if action == "unsloth":
            res = inspect_unsloth_artifact(args.artifact_dir)
            if args.out:
                out_p = Path(args.out).resolve()
                out_p.parent.mkdir(parents=True, exist_ok=True)
                out_p.write_text(json.dumps(res, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            _emit_json(res)
            return EXIT_OK if res["status"] == "READY" else EXIT_BLOCKED_OR_ERROR

        if action == "abliteration":
            records = load_jsonl(args.data)
            base_outputs = load_jsonl(args.base_outputs)
            cand_outputs = load_jsonl(args.candidate_outputs)
            labels = [lbl.strip() for lbl in str(args.labels).split(",") if lbl.strip()]
            res = evaluate_refusal_retention(
                records,
                base_outputs=base_outputs,
                candidate_outputs=cand_outputs,
                labels=labels,
                min_f1_retention=args.min_retention,
                max_false_refusal_rate=args.max_false_refusal,
            )
            if args.out:
                out_p = Path(args.out).resolve()
                out_p.parent.mkdir(parents=True, exist_ok=True)
                out_p.write_text(json.dumps(res, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            _emit_json(res)
            return EXIT_OK if res["passed"] else EXIT_CHECK_FAILED

        if action == "quant-ladder":
            spec_path = Path(args.task_spec).resolve()
            spec = _load_json_file(str(spec_path), "task spec")
            spec_errs = validate_spec(spec)
            if spec_errs:
                raise ValueError(f"invalid task spec: {'; '.join(spec_errs)}")
            if args.data:
                data_path = Path(args.data).resolve()
            else:
                rel_ds = spec.get("dataset_path")
                if not isinstance(rel_ds, str) or not rel_ds:
                    raise ValueError("--data is required when task spec omits dataset_path")
                data_path = (spec_path.parent / rel_ds).resolve()
                if not data_path.is_relative_to(spec_path.parent):
                    raise ValueError("dataset_path escapes task spec directory")
            dataset_records = load_jsonl(data_path)

            if "=" not in args.reference:
                raise ValueError(f"invalid --reference {args.reference!r}; expected NAME=PREDS.JSONL")
            ref_name, ref_pred_path = args.reference.split("=", 1)
            ref_preds = load_jsonl(ref_pred_path)

            gguf_by_name: dict[str, str] = {}
            for gitem in args.quant_gguf or []:
                if "=" not in gitem:
                    raise ValueError(f"invalid --quant-gguf {gitem!r}; expected NAME=GGUF_PATH")
                gname, gpath = gitem.split("=", 1)
                clean_g = gname.strip()
                if not clean_g or clean_g in gguf_by_name:
                    raise ValueError(f"duplicate or empty --quant-gguf name: {gname!r}")
                gguf_by_name[clean_g] = gpath

            quants: dict[str, dict[str, Any]] = {}
            for qitem in args.quant:
                if "=" not in qitem:
                    raise ValueError(f"invalid --quant {qitem!r}; expected NAME=PREDS.JSONL")
                qname, qpred_path = qitem.split("=", 1)
                clean_q = qname.strip()
                if not clean_q or clean_q in quants:
                    raise ValueError(f"duplicate or empty --quant name: {qname!r}")
                entry: dict[str, Any] = {"predictions": load_jsonl(qpred_path)}
                if clean_q in gguf_by_name:
                    entry["gguf_path"] = gguf_by_name[clean_q]
                quants[clean_q] = entry

            res = evaluate_quant_ladder(
                spec,
                dataset_records,
                reference_name=ref_name.strip(),
                reference_predictions=ref_preds,
                quants=quants,
                min_f1_retention=args.min_retention,
            )
            if args.out:
                out_p = Path(args.out).resolve()
                out_p.parent.mkdir(parents=True, exist_ok=True)
                out_p.write_text(json.dumps(res, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            _emit_json(res)
            return EXIT_OK if res["status"] == "PASSED" else EXIT_CHECK_FAILED

        if action == "llama-pack":
            proofpack_obj: dict[str, Any] | None = None
            if args.proofpack:
                proofpack_obj = _load_json_file(args.proofpack, "proofpack")
            res = export_llama_modelfile(
                args.gguf_path,
                proofpack=proofpack_obj,
                ctx_size=args.ctx_size,
                system_prompt=args.system_prompt,
                require_promoted=args.require_promoted,
            )
            if args.modelfile_out:
                mf_p = Path(args.modelfile_out).resolve()
                mf_p.parent.mkdir(parents=True, exist_ok=True)
                mf_p.write_text(res["modelfile"], encoding="utf-8")
                res["modelfile_path"] = str(mf_p)
            _emit_json(res)
            return EXIT_OK

        if action == "hf-card":
            source = _load_target_source()
            extra_tags = [t.strip() for t in str(args.tags or "").split(",") if t.strip()]
            card_md = export_hf_model_card(
                source,
                model_id=args.model_id,
                base_model=args.base_model,
                license_id=args.license_id,
                library_name=args.library_name,
                passport_svg_path=args.passport_svg,
                extra_tags=extra_tags,
            )
            out_p = Path(args.out).resolve()
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text(card_md, encoding="utf-8")
            _emit_json({
                "status": "WRITTEN",
                "model_id": args.model_id,
                "run_id": source.get("run_id"),
                "promoted": bool(source.get("promoted") is True),
                "out_path": str(out_p),
            })
            return EXIT_OK

        if action == "ml-bom":
            source = _load_target_source()
            lock_obj = _load_json_file(args.lockfile, "lockfile") if args.lockfile else None
            weights_obj = inspect_weights(args.weights) if args.weights else None
            bom = export_ml_bom(
                source,
                model_id=args.model_id,
                base_model=args.base_model,
                license_id=args.license_id,
                lockfile=lock_obj,
                weights_inspection=weights_obj,
            )
            if args.out:
                out_p = Path(args.out).resolve()
                out_p.parent.mkdir(parents=True, exist_ok=True)
                out_p.write_text(json.dumps(bom, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            _emit_json(bom)
            return EXIT_OK

        if action == "otel":
            source = _load_target_source()
            spans = export_otel_spans(source, service_name=args.service_name)
            if args.out:
                out_p = Path(args.out).resolve()
                out_p.parent.mkdir(parents=True, exist_ok=True)
                out_p.write_text(json.dumps(spans, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            _emit_json(spans)
            return EXIT_OK

        if action == "pr-comment":
            source = _load_target_source()
            comment_md = render_pr_comment(
                source,
                title=args.title,
                verify_cmd=args.verify_cmd,
            )
            if args.out:
                out_p = Path(args.out).resolve()
                out_p.parent.mkdir(parents=True, exist_ok=True)
                out_p.write_text(comment_md, encoding="utf-8")
            _emit_json({
                "status": "RENDERED",
                "run_id": source.get("run_id"),
                "promoted": bool(source.get("promoted") is True),
                "markdown": comment_md,
            })
            return EXIT_OK

        raise ValueError(f"unsupported interop action: {action}")
    except (FileNotFoundError, ValueError, TypeError, OSError, json.JSONDecodeError) as exc:
        return _emit_error(f"Interop error: {exc}", exc=exc, json_errors=json_errors, exit_code=EXIT_BLOCKED_OR_ERROR)


def _add_tenant_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--tenant-id", default=None, help="tenant identifier for fail-closed scoping")
    parser.add_argument("--request-id", default=None, help="request identifier for tenant context")


def _add_anchor_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--expected-head", default=None, help="expected 64-char ledger head SHA-256")
    parser.add_argument("--expected-count", type=int, default=None, help="expected ledger entry count")
    parser.add_argument("--anchor", default=None, help="path to external anchor JSON created by `refinery anchor`")


def _add_provider_connection_args(parser: argparse.ArgumentParser, *, required: bool) -> None:
    from .provider import PROVIDER_PRESETS

    origin_group = parser.add_mutually_exclusive_group(required=required)
    origin_group.add_argument("--origin", default=None, help="numeric loopback HTTP origin with port (or HTTPS with --allow-tls)")
    origin_group.add_argument(
        "--preset",
        choices=sorted(PROVIDER_PRESETS),
        default=None,
        help="named local provider origin preset (ollama, vllm, llama-cpp, lmstudio)",
    )
    parser.add_argument("--model", required=required, default=None, help="model name")
    parser.add_argument("--timeout", type=float, default=3.0, help="per-request deadline in seconds (<= 10)")
    parser.add_argument("--allow-tls", action="store_true", help="opt-in to HTTPS provider origins")
    parser.add_argument("--allow-remote", action="store_true", help="opt-in to non-loopback HTTPS origins (requires --allow-tls)")
    parser.add_argument("--auth-token-env", default=None, help="env var name holding optional Bearer token")
    parser.add_argument("--ca-bundle", default=None, help="custom CA bundle PEM path for TLS")


def _build_parser() -> _FoundryArgumentParser:
    common = _FoundryArgumentParser(add_help=False)
    common.add_argument("--json-errors", action="store_true", default=argparse.SUPPRESS, help="emit errors as JSON on stderr")

    parser = _FoundryArgumentParser(
        prog="foundry",
        description="Offline synthetic review-gated baseline; not a trained model",
        parents=[common],
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")

    sub = parser.add_subparsers(dest="command", required=True)
    doc = sub.add_parser("doctor", parents=[common], help="environment and self-health check")
    doc.add_argument("--verbose", action="store_true", help="include runtime, version, and signing backend details")

    sub.add_parser("demo", parents=[common], help="deterministic synthetic baseline demo")
    sub.add_parser("eval", parents=[common], help="evaluate synthetic baseline heuristics")
    sub.add_parser("policy-demo", parents=[common], help="deterministic reconciliation safety policy demo")

    # Provider parser supports both `provider --origin ... --model ...` and `provider predict ...`
    provider = sub.add_parser("provider", parents=[common], help="opt-in synthetic loopback provider probe & batch prediction")
    _add_provider_connection_args(provider, required=False)
    prov_sub = provider.add_subparsers(dest="provider_action", required=False)

    probe = prov_sub.add_parser("probe", parents=[common], help="probe provider with one synthetic reconciliation case")
    _add_provider_connection_args(probe, required=True)

    predict = prov_sub.add_parser("predict", parents=[common], help="generate task-mode {id,label} JSONL predictions with UNDETERMINED fallback")
    _add_provider_connection_args(predict, required=True)
    predict.add_argument("--task-spec", default=None, help="path to task spec JSON")
    predict.add_argument("--data", default=None, help="path to task JSONL dataset")
    predict.add_argument("--labels", default=None, help="comma-separated allowlist labels when --task-spec is omitted")
    predict.add_argument("--split", choices=["test", "validation", "train", "all"], default=None, help="partition to predict (default: test with --task-spec)")
    predict.add_argument("--out", default=None, help="output predictions JSONL path")
    predict.add_argument("--fallback-label", default="UNDETERMINED", help="fail-closed fallback label")
    predict.add_argument("--failure-threshold", type=int, default=5, help="circuit breaker failure threshold")

    # Registry parser
    registry = sub.add_parser("registry", parents=[common], help="model registry operations (fail-closed)")
    registry.add_argument("operation", choices=["list", "promote", "register", "get", "verify"])
    registry.add_argument("model_id", nargs="?", default=None, help="optional model or run ID for promote/register/get")
    registry.add_argument("--output-root", default=None, help="path to runs directory")
    registry.add_argument("--registry-path", default=None, help="explicit path to registry.json")
    registry.add_argument("--keyring", default=None, help="trusted keyring JSON for signature verification")
    registry.add_argument("--crl", default=None, help="optional CRL JSON revoking compromised key_ids or public_key_hexes")
    registry.add_argument("--name", default=None, help="optional model identifier alias when registering")
    registry.add_argument("--notes", default=None, help="optional registration notes")
    _add_anchor_args(registry)
    _add_tenant_args(registry)

    # Refinery parser
    refinery = sub.add_parser("refinery", parents=[common], help="developer-facing refinery workflow")
    ref_sub = refinery.add_subparsers(dest="refinery_action", required=True)

    val_parser = ref_sub.add_parser("validate-dataset", parents=[common], help="validate a dataset against synthetic constraints")
    val_parser.add_argument("--data", default=None, help="path to JSON dataset file (default: built-in synthetic dataset)")
    val_parser.add_argument("--task-spec", default=None, help="path to task spec JSON (task mode: dataset resolved from spec)")

    pre_parser = ref_sub.add_parser("preflight", parents=[common], help="execute training preflight checks")
    pre_parser.add_argument("--data", default=None, help="path to JSON or JSONL dataset file")
    pre_parser.add_argument("--task-spec", default=None, help="path to task spec JSON")
    pre_parser.add_argument("--manifest", default=None, help="path to model licensing manifest JSON")
    pre_parser.add_argument("--output-root", default=None, help="path to runs directory")
    pre_parser.add_argument("--lockfile", dest="lockfiles", action="append", default=None, help="lockfile path to hash into environment attestation (repeatable)")
    pre_parser.add_argument("--workspace-dir", default=None, help="workspace directory scanned for uv.lock/requirements.txt/foundry.lock.json")

    run_parser = ref_sub.add_parser("run", parents=[common], help="execute end-to-end refinery vertical slice with evidence tracking")
    run_parser.add_argument("--data", default=None, help="path to JSON dataset file")
    run_parser.add_argument("--manifest", default=None, help="path to model licensing manifest JSON")
    run_parser.add_argument("--output-root", default=None, help="path to runs directory")
    run_parser.add_argument("--seed", type=int, default=42, help="deterministic split seed")
    run_parser.add_argument("--task-spec", default=None, help="task spec JSON (task mode)")
    run_parser.add_argument("--baseline-predictions", default=None, help="JSONL {id,label} baseline predictions (task mode)")
    run_parser.add_argument("--model-predictions", default=None, help="JSONL {id,label} candidate model predictions (task mode)")
    run_parser.add_argument("--ood-predictions", default=None, help="optional JSONL OOD challenge predictions")
    _add_tenant_args(run_parser)

    inspect_parser = ref_sub.add_parser("inspect", parents=[common], help="inspect run metadata and verify tamper-evident provenance")
    inspect_parser.add_argument("run_id", help="run identifier to inspect")
    inspect_parser.add_argument("--output-root", default=None, help="path to runs directory")
    _add_anchor_args(inspect_parser)
    _add_tenant_args(inspect_parser)

    promote_parser = ref_sub.add_parser("promote", parents=[common], help="evaluate fail-closed promotion gate for a tracked run")
    promote_parser.add_argument("run_id", help="run identifier to evaluate for promotion")
    promote_parser.add_argument("--output-root", default=None, help="path to runs directory")
    promote_parser.add_argument("--keyring", default=None, help="trusted keyring JSON for signature verification")
    promote_parser.add_argument("--crl", default=None, help="optional CRL JSON revoking key_ids or public_key_hexes")
    _add_anchor_args(promote_parser)
    _add_tenant_args(promote_parser)

    license_parser = ref_sub.add_parser("attach-license", parents=[common], help="bind a licensing manifest decision into the run's evidence ledger")
    license_parser.add_argument("run_id", help="run identifier")
    license_parser.add_argument("--manifest", required=True, help="path to model licensing manifest JSON")
    license_parser.add_argument("--output-root", default=None, help="path to runs directory")

    sign_parser = ref_sub.add_parser("sign", parents=[common], help="sign the ledger head, binding a promotion attestation to the run")
    sign_parser.add_argument("run_id", help="run identifier")
    sign_parser.add_argument("--key-file", required=True, help="Ed25519 private key PEM (mode 0600)")
    sign_parser.add_argument("--output-root", default=None, help="path to runs directory")
    sign_parser.add_argument("--cosign", action="store_true", help="add a co-signature with a distinct key for M-of-N quorum")

    keygen_parser = ref_sub.add_parser("keygen", parents=[common], help="generate a new Ed25519 signing key (private key file must not exist)")
    keygen_group = keygen_parser.add_mutually_exclusive_group(required=True)
    keygen_group.add_argument("--out", dest="out", help="output path for the private key PEM")
    keygen_group.add_argument("--key-file", dest="out", help="alias for --out")

    anchor_parser = ref_sub.add_parser("anchor", parents=[common], help="emit external ledger checkpoint anchor")
    anchor_parser.add_argument("run_id", nargs="?", default=None, help="optional run_id to verify before anchoring")
    anchor_parser.add_argument("--output-root", default=None, help="path to runs directory")
    anchor_parser.add_argument("--out", default=None, help="optional output path for anchor JSON")
    anchor_parser.add_argument("--worm-dir", default=None, help="optional write-once directory AnchorSink")

    list_parser = ref_sub.add_parser("list", parents=[common], help="list tracked runs")
    list_parser.add_argument("--output-root", default=None, help="path to runs directory")
    list_parser.add_argument("--status", default=None, help="filter by run status")
    list_parser.add_argument("--task-id", default=None, help="filter by task_id")
    list_parser.add_argument("--verify", action="store_true", help="verify ledger provenance for each listed run")
    _add_tenant_args(list_parser)

    diff_parser = ref_sub.add_parser("diff", parents=[common], help="compare two tracked runs")
    diff_parser.add_argument("run_id_a", help="first run identifier")
    diff_parser.add_argument("run_id_b", help="second run identifier")
    diff_parser.add_argument("--output-root", default=None, help="path to runs directory")
    _add_tenant_args(diff_parser)

    bundle_parser = ref_sub.add_parser("export-bundle", parents=[common], help="export SHA-256-manifested verification bundle")
    bundle_parser.add_argument("run_id", help="run identifier to export")
    bundle_parser.add_argument("--out", required=True, help="destination directory or archive path")
    bundle_parser.add_argument("--format", choices=["dir", "zip", "tar", "tar.gz", "tgz"], default="dir", help="bundle output format")
    bundle_parser.add_argument("--output-root", default=None, help="path to runs directory")
    _add_tenant_args(bundle_parser)

    verify_bundle_parser = ref_sub.add_parser(
        "verify-bundle",
        parents=[common],
        help="verify an exported SHA-256 verification bundle",
    )
    verify_bundle_parser.add_argument("bundle_path", help="bundle directory or archive path")

    report_parser = ref_sub.add_parser(
        "report",
        parents=[common],
        help="generate JSON/Markdown/HTML compliance audit report for a run",
    )
    report_parser.add_argument("run_id", help="run identifier to report")
    report_parser.add_argument("--output-root", default=None, help="path to runs directory")
    report_parser.add_argument("--keyring", default=None, help="trusted keyring JSON for signature verification")
    report_parser.add_argument("--crl", default=None, help="optional CRL JSON revoking key_ids or public_key_hexes")
    report_parser.add_argument("--format", choices=["json", "markdown", "html", "sarif"], default="json", help="output format")
    report_parser.add_argument(
        "--compliance-profile",
        choices=["eu-ai-act", "sr-11-7", "nist-ai-rmf", "iso-42001"],
        default=None,
        help="optional regulatory control mapping profile",
    )
    report_parser.add_argument("--out", default=None, help="optional output file path")
    _add_anchor_args(report_parser)
    _add_tenant_args(report_parser)

    compare_parser = ref_sub.add_parser(
        "compare",
        parents=[common],
        help="statistically compare baseline vs model predictions on frozen test split",
    )
    compare_parser.add_argument("--task-spec", required=True, help="path to task specification JSON")
    compare_parser.add_argument("--data", default=None, help="optional path to task dataset JSONL")
    compare_parser.add_argument("--baseline-predictions", required=True, help="path to baseline predictions JSONL")
    compare_parser.add_argument("--model-predictions", required=True, help="path to model predictions JSONL")
    compare_parser.add_argument("--n-bootstrap", type=int, default=200, help="bootstrap resamples per seed")
    compare_parser.add_argument("--confidence", type=float, default=0.95, help="confidence interval level")

    proofpack_parser = ref_sub.add_parser(
        "proofpack",
        parents=[common],
        help="build SHA-256-sealed read-only Proofpack v2 for downstream audit",
    )
    proofpack_parser.add_argument("run_id", help="run identifier to package")
    proofpack_parser.add_argument("--output-root", default=None, help="path to runs directory")
    proofpack_parser.add_argument("--keyring", default=None, help="trusted keyring JSON for signature verification")
    proofpack_parser.add_argument("--crl", default=None, help="optional CRL JSON revoking key_ids or public_key_hexes")
    proofpack_parser.add_argument("--consumers", default=None, help="comma-separated downstream consumers list")
    proofpack_parser.add_argument("--out", default=None, help="optional output path for proofpack JSON")
    _add_anchor_args(proofpack_parser)
    _add_tenant_args(proofpack_parser)

    verify_pp_parser = ref_sub.add_parser(
        "verify-proofpack",
        parents=[common],
        help="verify a frozen Proofpack v2 JSON payload",
    )
    verify_pp_parser.add_argument("proofpack_path", help="path to Proofpack v2 JSON file")
    verify_pp_parser.add_argument(
        "--require-promoted",
        action="store_true",
        help="fail closed unless proofpack proves ALLOWED_REVIEW_REQUIRED promotion",
    )
    verify_pp_parser.add_argument("--keyring", default=None, help="optional trusted keyring JSON for offline Ed25519 verification")
    verify_pp_parser.add_argument("--crl", default=None, help="optional CRL JSON revoking key_ids or public_key_hexes")
    verify_pp_parser.add_argument("--expected-head", default=None, help="optional expected 64-char ledger head SHA-256")

    pii_parser = ref_sub.add_parser("scan-pii", parents=[common], help="scan JSON/JSONL dataset for unredacted PII or secrets")
    pii_parser.add_argument("--data", required=True, help="path to JSON or JSONL dataset")
    pii_parser.add_argument("--format", choices=["json", "sarif"], default="json", help="output format")
    pii_parser.add_argument("--out", default=None, help="optional output path")

    traj_parser = ref_sub.add_parser("eval-trajectories", parents=[common], help="evaluate multi-turn agent trajectories fail-closed")
    traj_parser.add_argument("--trajectories", required=True, help="path to JSON or JSONL trajectories file")
    traj_parser.add_argument("--allowed-tools", required=True, help="comma-separated allowed tool names")
    traj_parser.add_argument("--forbidden-tools", default=None, help="optional comma-separated forbidden tool names")
    traj_parser.add_argument("--format", choices=["json", "sarif"], default="json", help="output format")
    traj_parser.add_argument("--out", default=None, help="optional output path")

    drift_parser = ref_sub.add_parser("drift", parents=[common], help="evaluate prediction distribution and calibration drift")
    drift_parser.add_argument("--reference", required=True, help="reference predictions JSON/JSONL")
    drift_group = drift_parser.add_mutually_exclusive_group(required=True)
    drift_group.add_argument("--candidate", default=None, help="candidate predictions JSON/JSONL")
    drift_group.add_argument("--window", dest="windows", action="append", metavar="NAME=PREDS.JSONL", help="multi-window prediction series entry (repeatable)")
    drift_parser.add_argument("--task-spec", default=None, help="optional task spec JSON providing label allowlist")
    drift_parser.add_argument("--labels", default=None, help="comma-separated allowlist labels when --task-spec is omitted")
    drift_parser.add_argument("--max-psi", type=float, default=0.25, help="maximum allowed PSI")
    drift_parser.add_argument("--max-tvd", type=float, default=0.20, help="maximum allowed TVD")
    drift_parser.add_argument("--max-abstention-delta", type=float, default=0.10, help="maximum abstention rate shift")
    drift_parser.add_argument("--max-latency-p95-ratio", type=float, default=1.5, help="maximum candidate/reference p95 latency ratio")
    drift_parser.add_argument("--max-confidence-drop", type=float, default=0.15, help="maximum mean confidence drop")

    kappa_parser = ref_sub.add_parser("kappa", parents=[common], help="compute Cohen's or Fleiss' inter-rater kappa agreement")
    kappa_parser.add_argument("--mode", choices=["cohen", "fleiss"], required=True, help="kappa calculation mode")
    kappa_parser.add_argument("--input", required=True, help="path to JSON ratings input")
    kappa_parser.add_argument("--min-kappa", type=float, default=0.75, help="minimum passing kappa threshold")

    dc_parser = ref_sub.add_parser("dataset-card", parents=[common], help="generate SHA-256-pinned dataset card with PII & validation proof")
    dc_parser.add_argument("--task-spec", required=True, help="path to task specification JSON")
    dc_parser.add_argument("--data", default=None, help="optional override dataset JSONL path")
    dc_parser.add_argument("--out", default=None, help="optional output path (.json or .md)")

    art_parser = ref_sub.add_parser("artifact", parents=[common], help="content-addressed artifact store operations")
    art_sub = art_parser.add_subparsers(dest="artifact_action", required=True)

    art_add = art_sub.add_parser("add", parents=[common], help="add a file to the SHA-256 artifact store")
    art_add.add_argument("file", help="source artifact file path")
    art_add.add_argument("--output-root", default=None, help="path to runs directory")
    art_add.add_argument("--store-dir", default=None, help="override artifact store directory")
    art_add.add_argument("--name", default=None, help="logical artifact name")
    art_add.add_argument("--kind", default="model_artifact", help="artifact kind")
    art_add.add_argument("--run-id", default=None, help="optional run_id association")
    art_add.add_argument("--spdx-license", default=None, help="optional SPDX license identifier to record")
    art_add.add_argument("--license-file", default=None, help="optional LICENSE text path to SHA-256 hash into metadata")

    art_verify = art_sub.add_parser("verify", parents=[common], help="verify an artifact by SHA-256 or file path")
    art_verify.add_argument("target", help="64-char sha256 digest or artifact file path")
    art_verify.add_argument("--expected-sha256", default=None, help="expected 64-char sha256 digest")
    art_verify.add_argument("--output-root", default=None, help="path to runs directory")
    art_verify.add_argument("--store-dir", default=None, help="override artifact store directory")

    art_list = art_sub.add_parser("list", parents=[common], help="list stored artifacts")
    art_list.add_argument("--output-root", default=None, help="path to runs directory")
    art_list.add_argument("--store-dir", default=None, help="override artifact store directory")
    art_list.add_argument("--run-id", default=None, help="filter by run_id")

    art_attest = art_sub.add_parser(
        "attest",
        parents=[common],
        help="create a SLSA/in-toto JSON provenance attestation for an artifact",
    )
    art_attest.add_argument("file", help="subject artifact file path")
    art_attest.add_argument(
        "--builder-id",
        default="hardonian-foundry/offline-builder@v1",
        help="builder identifier",
    )
    art_attest.add_argument("--run-id", default=None, help="optional run_id association")
    art_attest.add_argument(
        "--material",
        action="append",
        default=None,
        metavar="URI=SHA256",
        help="material dependency digest pair (repeatable)",
    )
    art_attest.add_argument("--out", default=None, help="optional output path for attestation JSON")

    art_ver_att = art_sub.add_parser(
        "verify-attestation",
        parents=[common],
        help="verify a SLSA/in-toto build attestation JSON",
    )
    art_ver_att.add_argument("attestation_json", help="path to attestation JSON file")
    art_ver_att.add_argument("--subject", default=None, help="optional subject artifact path to verify SHA-256 against")
    art_ver_att.add_argument("--expected-sha256", default=None, help="optional expected 64-char subject SHA-256")

    init_parser = sub.add_parser("init", parents=[common], help="scaffold a runnable synthetic Foundry project")
    init_parser.add_argument("dest_dir", help="destination project directory")
    init_parser.add_argument(
        "--template",
        choices=["classifier", "tool-gate", "trajectory", "reconciliation"],
        default="classifier",
        help="project template",
    )
    init_parser.add_argument("--name", default=None, help="optional task_id / project name")
    init_parser.add_argument("--force", action="store_true", help="overwrite existing scaffold files")

    schema_parser = sub.add_parser("schema", parents=[common], help="inspect or export Draft 2020-12 JSON Schemas")
    schema_parser.add_argument("name", nargs="?", default=None, help="optional schema name")
    schema_parser.add_argument("--all", action="store_true", help="export all schemas into --out directory")
    schema_parser.add_argument("--out", default=None, help="optional output file or directory path")

    import_parser = sub.add_parser("import", parents=[common], help="import external eval results into a Foundry task directory")
    import_parser.add_argument(
        "--from",
        dest="source_format",
        choices=["promptfoo", "inspect-ai", "lm-eval", "mlflow"],
        required=True,
        help="source evaluation log format",
    )
    import_parser.add_argument("--input", required=True, help="path to source JSON evaluation log")
    import_parser.add_argument("--out-dir", required=True, help="output directory for Foundry task files")
    import_parser.add_argument("--task-id", default=None, help="optional Foundry task_id override")
    import_parser.add_argument("--labels", default=None, help="optional comma-separated label allowlist")

    mcp_parser = sub.add_parser("mcp", parents=[common], help="MCP tool-safety suite generator and read-only governance server")
    mcp_sub = mcp_parser.add_subparsers(dest="mcp_action", required=True)
    mcp_serve = mcp_sub.add_parser("serve", parents=[common], help="start read-only JSON-RPC 2.0 governance MCP server on stdio")
    mcp_serve.add_argument("--output-root", default=None, help="default Refinery runs directory")
    mcp_gen = mcp_sub.add_parser("generate-suite", parents=[common], help="generate adversarial Foundry task suite from MCP tools/list schema")
    mcp_gen.add_argument("--tools-schema", required=True, help="path to MCP tools/list JSON schema file")
    mcp_gen.add_argument("--out-dir", required=True, help="output task directory")
    mcp_gen.add_argument("--task-id", default=None, help="optional task_id")
    mcp_gen.add_argument("--seed", type=int, default=42, help="deterministic seed")

    lock_parser = sub.add_parser("lock", parents=[common], help="create a SHA-256 lockfile over prompts, MCP schemas, and specs")
    lock_parser.add_argument("targets", nargs="+", help="files or directories to lock")
    lock_parser.add_argument("--out", default="foundry.lock.json", help="lockfile destination path")
    lock_parser.add_argument("--base-dir", default=None, help="root directory for relative lock paths")
    lock_parser.add_argument("--key-file", default=None, help="optional Ed25519 private key PEM to sign the lockfile")

    vlock_parser = sub.add_parser("verify-lock", parents=[common], help="verify foundry.lock.json digests, signature, and live drift")
    vlock_parser.add_argument("--lockfile", default="foundry.lock.json", help="path to foundry.lock.json")
    vlock_parser.add_argument("--base-dir", default=None, help="root directory holding locked files")
    vlock_parser.add_argument("--keyring", default=None, help="optional trusted keyring JSON requiring Ed25519 signature")
    vlock_parser.add_argument("--format", choices=["json", "sarif"], default="json", help="output format")
    vlock_parser.add_argument("--out", default=None, help="optional output path")

    ship_parser = sub.add_parser("ship", parents=[common], help="run validate -> PII scan -> preflight -> run -> sign -> anchor -> promote -> proofpack -> report")
    ship_parser.add_argument("--task-spec", default=None, help="path to task specification JSON")
    ship_parser.add_argument("--data", default=None, help="optional dataset JSON/JSONL override")
    ship_parser.add_argument("--baseline-predictions", default=None, help="path to baseline JSONL predictions")
    ship_parser.add_argument("--model-predictions", default=None, help="path to candidate model JSONL predictions")
    ship_parser.add_argument("--ood-predictions", default=None, help="optional OOD challenge predictions JSONL")
    ship_parser.add_argument("--manifest", default=None, help="path to licensing manifest JSON")
    ship_parser.add_argument("--output-root", default=None, help="path to Refinery runs root directory")
    ship_parser.add_argument("--key-file", default=None, help="optional Ed25519 private key PEM")
    ship_parser.add_argument("--keyring", default=None, help="optional trusted keyring JSON")
    ship_parser.add_argument("--crl", default=None, help="optional CRL JSON revoking compromised key_ids or public_key_hexes")
    ship_parser.add_argument("--worm-dir", default=None, help="optional WORM anchor directory")
    ship_parser.add_argument("--anchor-out", default=None, help="optional anchor JSON output path")
    ship_parser.add_argument("--proofpack-out", default=None, help="optional Proofpack v2 JSON output path")
    ship_parser.add_argument("--report-out", default=None, help="optional audit report output path")
    ship_parser.add_argument("--report-format", choices=["json", "markdown", "html", "sarif"], default="json", help="audit report format")
    ship_parser.add_argument(
        "--compliance-profile",
        choices=["eu-ai-act", "sr-11-7", "nist-ai-rmf", "iso-42001"],
        default=None,
        help="optional regulatory control mapping profile",
    )
    ship_parser.add_argument("--lockfile", dest="lockfiles", action="append", default=None, help="optional lockfile path to attest during ship preflight (repeatable)")
    ship_parser.add_argument("--workspace-dir", default=None, help="optional workspace directory scanned for lockfiles during ship")
    ship_parser.add_argument("--passport-out", default=None, help="optional destination path to write dark-mode SVG Sovereign Model Passport")
    _add_tenant_args(ship_parser)

    weights_parser = sub.add_parser("weights", parents=[common], help="sovereign open-weight inspection (.safetensors/.gguf), pickle blocking, and hardware catalog")
    weights_sub = weights_parser.add_subparsers(dest="weights_action", required=True)
    winspect = weights_sub.add_parser("inspect", parents=[common], help="inspect open-weight file headers cleanly without executing pickle")
    winspect.add_argument("path", help="path to model weight file (.safetensors, .gguf, or candidate file)")
    winspect.add_argument("--no-sha256", action="store_true", help="skip full streaming SHA-256 digest calculation")
    winspect.add_argument("--emit-manifest", default=None, help="optional path to write verified licensing manifest JSON")
    winspect.add_argument("--name", default=None, help="optional model name override for --emit-manifest")
    winspect.add_argument("--license-id", default=None, help="optional SPDX license identifier override")

    wcat = weights_sub.add_parser("catalog", parents=[common], help="list curated OSI-permissive open-weight models and RAM fit")
    wcat.add_argument("--tier", default=None, help="filter by sovereign openness tier")
    wcat.add_argument("--ram-gb", type=float, default=None, help="available RAM/VRAM budget in GB")
    wcat.add_argument("--quant", choices=["bf16", "q8_0", "q4_k_m", "qlora_4bit_train"], default="q4_k_m", help="quantization profile")

    arena_parser = sub.add_parser("arena", parents=[common], help="benchmark local model contenders head-to-head with Elo and Pareto safety shield")
    arena_parser.add_argument("--task-spec", required=True, help="path to task specification JSON")
    arena_parser.add_argument("--data", default=None, help="optional task dataset JSONL override")
    arena_parser.add_argument("--contender", action="append", required=True, metavar="NAME=PREDS.JSONL", help="named contender predictions JSONL (specify >=2)")
    arena_parser.add_argument("--format", choices=["card", "json", "markdown"], default="card", help="arena output format")
    arena_parser.add_argument("--out", default=None, help="optional output path")

    passport_parser = sub.add_parser("passport", parents=[common], help="render a dark-mode SVG Sovereign Model Passport badge")
    passport_parser.add_argument("target", help="path to Proofpack v2 JSON or run_id")
    passport_parser.add_argument("--output-root", default=None, help="path to Refinery runs directory when target is run_id")
    passport_parser.add_argument("--keyring", default=None, help="optional trusted keyring JSON when target is run_id")
    passport_parser.add_argument("--title", default=None, help="optional passport card title")
    passport_parser.add_argument("--out", required=True, help="output SVG file path")

    interop_parser = sub.add_parser(
        "interop",
        parents=[common],
        help="Unsloth, abliteration/uncensored retention, llama.cpp GGUF quant ladder, and Hugging Face Hub interop",
    )
    interop_sub = interop_parser.add_subparsers(dest="interop_action", required=True)

    iu = interop_sub.add_parser("unsloth", parents=[common], help="inspect Unsloth/PEFT directory and emit Foundry model block + SLSA materials")
    iu.add_argument("artifact_dir", help="Unsloth or PEFT checkpoint/adapter directory")
    iu.add_argument("--out", default=None, help="optional output JSON path")

    ia = interop_sub.add_parser("abliteration", parents=[common], help="gate uncensored/abliterated model on false-refusal drop vs F1 retention")
    ia.add_argument("--data", required=True, help="path to task JSONL dataset")
    ia.add_argument("--base-outputs", required=True, help="path to baseline/aligned model outputs JSONL")
    ia.add_argument("--candidate-outputs", required=True, help="path to uncensored/abliterated candidate outputs JSONL")
    ia.add_argument("--labels", required=True, help="comma-separated valid class labels")
    ia.add_argument("--min-retention", type=float, default=0.98, help="minimum Macro-F1 retention ratio (default: 0.98)")
    ia.add_argument("--max-false-refusal", type=float, default=0.02, help="maximum candidate false refusal rate (default: 0.02)")
    ia.add_argument("--out", default=None, help="optional output JSON path")

    iq = interop_sub.add_parser("quant-ladder", parents=[common], help="benchmark llama.cpp GGUF quantizations against high-precision reference")
    iq.add_argument("--task-spec", required=True, help="path to task specification JSON")
    iq.add_argument("--data", default=None, help="optional task dataset JSONL override")
    iq.add_argument("--reference", required=True, metavar="NAME=PREDS.JSONL", help="reference predictions (e.g. bf16=bf16.jsonl)")
    iq.add_argument("--quant", action="append", required=True, metavar="NAME=PREDS.JSONL", help="quantized contender predictions (repeatable)")
    iq.add_argument("--quant-gguf", action="append", default=None, metavar="NAME=GGUF_PATH", help="optional .gguf file matching a --quant name for byte-size & SHA-256")
    iq.add_argument("--min-retention", type=float, default=0.97, help="minimum Macro-F1 retention ratio vs reference (default: 0.97)")
    iq.add_argument("--out", default=None, help="optional output JSON path")

    il = interop_sub.add_parser("llama-pack", parents=[common], help="export hash-pinned Ollama Modelfile and loopback llama-server argv for a .gguf file")
    il.add_argument("gguf_path", help="path to .gguf model weights")
    il.add_argument("--proofpack", default=None, help="optional Proofpack v2 JSON to verify and bind")
    il.add_argument("--require-promoted", action="store_true", help="require ALLOWED_REVIEW_REQUIRED status when --proofpack is given")
    il.add_argument("--ctx-size", type=int, default=4096, help="context window size >= 512 (default: 4096)")
    il.add_argument("--system-prompt", default=None, help="optional read-only advisory system prompt")
    il.add_argument("--modelfile-out", default=None, help="optional destination path to write Ollama Modelfile")

    ih = interop_sub.add_parser("hf-card", parents=[common], help="generate Hugging Face README.md Model Card with YAML model-index & Proofpack provenance")
    ih.add_argument("target", help="path to Proofpack v2 JSON or run_id")
    ih.add_argument("--model-id", required=True, help="Hugging Face repo model ID (e.g. org/my-sovereign-model)")
    ih.add_argument("--base-model", required=True, help="base Hugging Face model ID")
    ih.add_argument("--license-id", default="Apache-2.0", help="SPDX license identifier (default: Apache-2.0)")
    ih.add_argument("--library-name", default="peft", help="library_name frontmatter tag (default: peft)")
    ih.add_argument("--passport-svg", default="passport.svg", help="relative SVG Passport image path embedded in card")
    ih.add_argument("--tags", default=None, help="comma-separated extra Hugging Face tags")
    ih.add_argument("--output-root", default=None, help="path to Refinery runs directory when target is run_id")
    ih.add_argument("--keyring", default=None, help="optional trusted keyring JSON when target is run_id")
    ih.add_argument("--out", required=True, help="output README.md Model Card path")

    im = interop_sub.add_parser("ml-bom", parents=[common], help="export CycloneDX 1.5 AI/ML Bill of Materials (ML-BOM) JSON")
    im.add_argument("target", help="path to Proofpack v2 JSON or run_id")
    im.add_argument("--model-id", required=True, help="released model identifier")
    im.add_argument("--base-model", required=True, help="base model identifier")
    im.add_argument("--license-id", default="Apache-2.0", help="SPDX license identifier (default: Apache-2.0)")
    im.add_argument("--lockfile", default=None, help="optional Foundry lockfile JSON to include in BOM components")
    im.add_argument("--weights", default=None, help="optional .gguf or .safetensors path to include SHA-256")
    im.add_argument("--output-root", default=None, help="path to Refinery runs directory when target is run_id")
    im.add_argument("--keyring", default=None, help="optional trusted keyring JSON when target is run_id")
    im.add_argument("--out", default=None, help="optional output ML-BOM JSON path")

    io = interop_sub.add_parser("otel", parents=[common], help="export OTLP JSON resourceSpans for Datadog/Grafana/Jaeger")
    io.add_argument("target", help="path to Proofpack v2 JSON or run_id")
    io.add_argument("--service-name", default="hardonian-foundry", help="OpenTelemetry service.name attribute")
    io.add_argument("--output-root", default=None, help="path to Refinery runs directory when target is run_id")
    io.add_argument("--keyring", default=None, help="optional trusted keyring JSON when target is run_id")
    io.add_argument("--out", default=None, help="optional output OTLP JSON path")

    ip = interop_sub.add_parser("pr-comment", parents=[common], help="render Markdown PR/MR governance gate summary")
    ip.add_argument("target", help="path to Proofpack v2 JSON or run_id")
    ip.add_argument("--title", default=None, help="optional custom Markdown heading")
    ip.add_argument("--verify-cmd", default=None, help="optional custom offline verification command")
    ip.add_argument("--output-root", default=None, help="path to Refinery runs directory when target is run_id")
    ip.add_argument("--keyring", default=None, help="optional trusted keyring JSON when target is run_id")
    ip.add_argument("--out", default=None, help="optional output Markdown file path")

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    json_errors_requested = "--json-errors" in raw_argv
    parser = _build_parser()
    try:
        args = parser.parse_args(raw_argv)
    except _CliArgumentError as exc:
        return _emit_error(f"CLI usage error: {exc}", exc=exc, json_errors=json_errors_requested, exit_code=EXIT_BLOCKED_OR_ERROR)

    json_errors = bool(getattr(args, "json_errors", json_errors_requested))
    handlers = {
        "doctor": lambda: _handle_doctor(args),
        "demo": lambda: _handle_demo(args),
        "eval": lambda: _handle_eval(args),
        "policy-demo": lambda: _handle_policy_demo(args),
        "provider": lambda: _handle_provider(args, json_errors=json_errors),
        "registry": lambda: _handle_registry(args, json_errors=json_errors),
        "refinery": lambda: _handle_refinery(args, json_errors=json_errors),
        "init": lambda: _handle_init(args, json_errors=json_errors),
        "schema": lambda: _handle_schema(args, json_errors=json_errors),
        "import": lambda: _handle_import(args, json_errors=json_errors),
        "mcp": lambda: _handle_mcp(args, json_errors=json_errors),
        "lock": lambda: _handle_lock(args, json_errors=json_errors),
        "verify-lock": lambda: _handle_verify_lock(args, json_errors=json_errors),
        "ship": lambda: _handle_ship(args, json_errors=json_errors),
        "weights": lambda: _handle_weights(args, json_errors=json_errors),
        "arena": lambda: _handle_arena(args, json_errors=json_errors),
        "passport": lambda: _handle_passport(args, json_errors=json_errors),
        "interop": lambda: _handle_interop(args, json_errors=json_errors),
    }
    return handlers[args.command]()


if __name__ == "__main__":
    sys.exit(main())
