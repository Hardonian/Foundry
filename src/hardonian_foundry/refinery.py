"""Developer-facing Refinery workflow: backward-compatible facade over modular Refinery subsystems.

Synthetic-only research baseline. Never deploy for real financial data or autonomous tool execution.
"""
from __future__ import annotations

from . import signing
from .arena import render_arena_card, run_arena
from .artifact import create_build_attestation, verify_build_attestation
from .baseline import (
    dataset as default_dataset,
)
from .baseline import (
    reconciliation,
    split,
)
from .canonical import canonical, digest
from .compliance import (
    evaluate_compliance_profile,
    evaluate_policy_bundle,
    render_audit_html,
)
from .drift import evaluate_drift_series, evaluate_prediction_drift
from .evidence import _append_with_builder as evidence_append_with_builder
from .evidence import append as evidence_append
from .evidence import verify_entries as evidence_verify_entries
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
from .licensing import evaluate as evaluate_license
from .lockfile import create_lockfile, verify_lockfile
from .open_weights import (
    SOVEREIGN_OPEN_WEIGHT_CATALOG,
    classify_weight_license,
    estimate_sovereign_footprint,
    generate_sovereign_manifest,
    inspect_gguf,
    inspect_safetensors,
    inspect_weights,
    list_sovereign_catalog,
    render_passport_svg,
)
from .pipeline import quick_gate, ship_pipeline
from .proofpack import build_proofpack, verify_proofpack
from .pytest_plugin import FoundryGateHelper
from .refinery_attestation import (
    AnchorSink,
    WormDirectoryAnchorSink,
    _find_ledger_entry,
    _iter_ledger_entries,
    anchor_run,
    attach_license,
    extract_verified_license_attachment,
    load_keyring,
    load_keyring_policy,
    parse_keyring,
    sign_run,
)
from .refinery_gates import evaluate_promotion
from .refinery_preflight import capture_environment_attestation, run_preflight
from .refinery_runs import (
    create_run,
    create_task_run,
    diff_runs,
    evaluate_dataset,
    export_bundle,
    generate_audit_report,
    generate_dataset_card,
    inspect_run,
    list_runs,
    verify_bundle,
)
from .refinery_validation import (
    DEFAULT_RUNS_DIR,
    _code_digest,
    resolve_ledger_path,
    resolve_run_dir,
    validate_and_split_dataset,
    validate_dataset,
    validate_run_id,
)
from .registry import (
    get_model,
    list_models,
    register_model,
    verify_registry,
)
from .sarif import (
    audit_report_to_sarif,
    lockfile_result_to_sarif,
    pii_scan_to_sarif,
    trajectory_eval_to_sarif,
)
from .signing import (
    CallbackSignerProvider,
    LocalPemSignerProvider,
    SignerProvider,
    merge_crl,
)
from .task_eval import (
    cohens_kappa,
    compare_task_predictions,
    evaluate_abstention_policy,
    evaluate_trajectories,
    fleiss_kappa,
    scan_dataset_pii,
    score_predictions,
    split_task_dataset,
    validate_spec,
    validate_task_dataset,
)

__all__ = [
    "AnchorSink",
    "CallbackSignerProvider",
    "DEFAULT_RUNS_DIR",
    "FoundryGateHelper",
    "LocalPemSignerProvider",
    "SOVEREIGN_OPEN_WEIGHT_CATALOG",
    "SignerProvider",
    "WormDirectoryAnchorSink",
    "_code_digest",
    "_find_ledger_entry",
    "_iter_ledger_entries",
    "anchor_run",
    "attach_license",
    "audit_report_to_sarif",
    "build_proofpack",
    "canonical",
    "capture_environment_attestation",
    "classify_weight_license",
    "cohens_kappa",
    "compare_task_predictions",
    "create_build_attestation",
    "create_lockfile",
    "create_run",
    "create_task_run",
    "default_dataset",
    "diff_runs",
    "digest",
    "estimate_sovereign_footprint",
    "evaluate_abstention_policy",
    "evaluate_compliance_profile",
    "evaluate_dataset",
    "evaluate_drift_series",
    "evaluate_license",
    "evaluate_policy_bundle",
    "evaluate_prediction_drift",
    "evaluate_promotion",
    "evaluate_quant_ladder",
    "evaluate_refusal_retention",
    "evaluate_trajectories",
    "evidence_append",
    "evidence_append_with_builder",
    "evidence_verify_entries",
    "export_bundle",
    "export_hf_model_card",
    "export_llama_modelfile",
    "export_ml_bom",
    "export_otel_spans",
    "extract_verified_license_attachment",
    "fleiss_kappa",
    "generate_audit_report",
    "generate_dataset_card",
    "generate_sovereign_manifest",
    "get_model",
    "inspect_gguf",
    "inspect_run",
    "inspect_safetensors",
    "inspect_unsloth_artifact",
    "inspect_weights",
    "list_models",
    "list_runs",
    "list_sovereign_catalog",
    "load_keyring",
    "load_keyring_policy",
    "lockfile_result_to_sarif",
    "merge_crl",
    "parse_keyring",
    "pii_scan_to_sarif",
    "quick_gate",
    "reconciliation",
    "register_model",
    "render_arena_card",
    "render_audit_html",
    "render_passport_svg",
    "render_pr_comment",
    "resolve_ledger_path",
    "resolve_run_dir",
    "run_arena",
    "run_preflight",
    "scan_dataset_pii",
    "score_predictions",
    "ship_pipeline",
    "sign_run",
    "signing",
    "split",
    "split_task_dataset",
    "trajectory_eval_to_sarif",
    "validate_and_split_dataset",
    "validate_dataset",
    "validate_run_id",
    "validate_spec",
    "validate_task_dataset",
    "verify_build_attestation",
    "verify_bundle",
    "verify_lockfile",
    "verify_proofpack",
    "verify_registry",
]
