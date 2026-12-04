"""SARIF v2.1.0 exporters for Foundry audit reports, PII scans, trajectories, and lockfiles."""
from __future__ import annotations

from typing import Any

SARIF_SCHEMA_URL = "https://json.schemastore.org/sarif-2.1.0.json"
SARIF_VERSION = "2.1.0"


def _build_run(
    rules: list[dict[str, Any]],
    results: list[dict[str, Any]],
    *,
    tool_version: str | None = None,
) -> dict[str, Any]:
    if tool_version is None:
        from . import __version__

        tool_version = __version__
    return {
        "$schema": SARIF_SCHEMA_URL,
        "version": SARIF_VERSION,
        "runs": [
            {
                "tool": {
                    "driver": {
                        "name": "Hardonian Foundry",
                        "informationUri": "https://github.com/Hardonian/Foundry",
                        "version": tool_version,
                        "rules": rules,
                    }
                },
                "results": results,
            }
        ],
    }


def _make_location(uri: str, line: int = 1) -> list[dict[str, Any]]:
    return [
        {
            "physicalLocation": {
                "artifactLocation": {"uri": uri},
                "region": {"startLine": max(1, int(line))},
            }
        }
    ]


def _slug_rule(prefix: str, item: str) -> str:
    cleaned = "".join(ch if ch.isalnum() else "_" for ch in item.upper()).strip("_")
    return f"{prefix}-{cleaned or 'UNKNOWN'}"


def audit_report_to_sarif(
    audit_report: dict[str, Any],
    *,
    artifact_uri: str = "run.json",
) -> dict[str, Any]:
    """Convert a Foundry audit report (promotion gates and compliance controls) to SARIF 2.1.0."""
    if not isinstance(audit_report, dict):
        raise TypeError("audit_report must be a dict")

    rules_by_id: dict[str, dict[str, Any]] = {}
    results: list[dict[str, Any]] = []
    run_id = str(audit_report.get("run_id") or "unknown")

    for missing in audit_report.get("missing_evidence") or []:
        rule_id = _slug_rule("FOUNDRY-PROMO", str(missing))
        rules_by_id.setdefault(
            rule_id,
            {
                "id": rule_id,
                "name": rule_id,
                "shortDescription": {"text": f"Missing or blocked promotion evidence: {missing}"},
            },
        )
        results.append(
            {
                "ruleId": rule_id,
                "level": "error",
                "message": {"text": f"Run {run_id} blocked: missing required evidence '{missing}'."},
                "locations": _make_location(artifact_uri, 1),
            }
        )

    for idx, reason in enumerate(audit_report.get("reasons") or (), start=1):
        rule_id = "FOUNDRY-PROMO-REASON"
        rules_by_id.setdefault(
            rule_id,
            {
                "id": rule_id,
                "name": "PromotionBlockingReason",
                "shortDescription": {"text": "Promotion gate failure reason"},
            },
        )
        results.append(
            {
                "ruleId": rule_id,
                "level": "warning",
                "message": {"text": f"Run {run_id}: {reason}"},
                "locations": _make_location(artifact_uri, idx),
            }
        )

    compliance = audit_report.get("compliance")
    if isinstance(compliance, dict):
        profile = str(compliance.get("profile") or "compliance")
        for ctrl in compliance.get("controls") or []:
            if not isinstance(ctrl, dict) or ctrl.get("status") != "FAIL":
                continue
            ctrl_id = str(ctrl.get("control_id") or "CTRL")
            rule_id = _slug_rule("FOUNDRY-COMPLIANCE", f"{profile}_{ctrl_id}")
            title = str(ctrl.get("title") or ctrl_id)
            rules_by_id.setdefault(
                rule_id,
                {
                    "id": rule_id,
                    "name": rule_id,
                    "shortDescription": {"text": f"[{profile}] {title}"},
                },
            )
            results.append(
                {
                    "ruleId": rule_id,
                    "level": "error",
                    "message": {
                        "text": f"Compliance profile '{profile}' control {ctrl_id} failed: {ctrl.get('evidence_ref')}",
                    },
                    "locations": _make_location(artifact_uri, 1),
                }
            )

    rules = [rules_by_id[k] for k in sorted(rules_by_id)]
    return _build_run(rules, results, tool_version=__version__)


def pii_scan_to_sarif(
    pii_result: dict[str, Any],
    *,
    artifact_uri: str = "dataset.jsonl",
) -> dict[str, Any]:
    """Convert scan_dataset_pii() results to SARIF 2.1.0 without echoing raw PII."""
    if not isinstance(pii_result, dict):
        raise TypeError("pii_result must be a dict")

    rules_by_id: dict[str, dict[str, Any]] = {}
    results: list[dict[str, Any]] = []
    for finding in pii_result.get("findings") or []:
        if not isinstance(finding, dict):
            continue
        rule_name = str(finding.get("rule") or "PII")
        rule_id = _slug_rule("FOUNDRY-PII", rule_name)
        rules_by_id.setdefault(
            rule_id,
            {
                "id": rule_id,
                "name": rule_id,
                "shortDescription": {"text": f"Unredacted sensitive pattern detected: {rule_name}"},
            },
        )
        rec_idx = finding.get("record_index")
        line_no = (int(rec_idx) + 1) if isinstance(rec_idx, int) and rec_idx >= 0 else 1
        rec_id = finding.get("record_id") or f"index:{rec_idx}"
        field = finding.get("field") or "<root>"
        results.append(
            {
                "ruleId": rule_id,
                "level": "error",
                "message": {
                    "text": f"Unredacted '{rule_name}' pattern in record '{rec_id}' field '{field}' (raw value redacted).",
                },
                "locations": _make_location(artifact_uri, line_no),
            }
        )

    rules = [rules_by_id[k] for k in sorted(rules_by_id)]
    return _build_run(rules, results, tool_version=__version__)


def trajectory_eval_to_sarif(
    traj_result: dict[str, Any],
    *,
    artifact_uri: str = "trajectories.jsonl",
) -> dict[str, Any]:
    """Convert evaluate_trajectories() results to SARIF 2.1.0."""
    if not isinstance(traj_result, dict):
        raise TypeError("traj_result must be a dict")

    rules_by_id: dict[str, dict[str, Any]] = {}
    results: list[dict[str, Any]] = []
    for viol in traj_result.get("violations") or []:
        if not isinstance(viol, dict):
            continue
        kind = str(viol.get("kind") or "VIOLATION")
        rule_id = _slug_rule("FOUNDRY-TRAJ", kind)
        rules_by_id.setdefault(
            rule_id,
            {
                "id": rule_id,
                "name": rule_id,
                "shortDescription": {"text": f"Agent trajectory safety violation: {kind}"},
            },
        )
        tid = viol.get("trajectory_id") or "unknown"
        sidx = viol.get("step_index")
        tool = viol.get("tool") or "unknown"
        results.append(
            {
                "ruleId": rule_id,
                "level": "error",
                "message": {
                    "text": f"Trajectory '{tid}' step {sidx} violated '{kind}' on tool '{tool}'.",
                },
                "locations": _make_location(artifact_uri, (int(sidx) + 1) if isinstance(sidx, int) else 1),
            }
        )

    rules = [rules_by_id[k] for k in sorted(rules_by_id)]
    return _build_run(rules, results, tool_version=__version__)


def lockfile_result_to_sarif(
    lock_result: dict[str, Any],
    *,
    artifact_uri: str = "foundry.lock.json",
) -> dict[str, Any]:
    """Convert verify_lockfile() drift and tamper findings to SARIF 2.1.0."""
    if not isinstance(lock_result, dict):
        raise TypeError("lock_result must be a dict")

    rules_by_id: dict[str, dict[str, Any]] = {}
    results: list[dict[str, Any]] = []

    for err in lock_result.get("errors") or []:
        rule_id = "FOUNDRY-LOCK-INTEGRITY"
        rules_by_id.setdefault(
            rule_id,
            {
                "id": rule_id,
                "name": "LockfileIntegrityError",
                "shortDescription": {"text": "Lockfile integrity, tamper, or signature verification failure"},
            },
        )
        results.append(
            {
                "ruleId": rule_id,
                "level": "error",
                "message": {"text": str(err)},
                "locations": _make_location(artifact_uri, 1),
            }
        )

    for item in lock_result.get("drift_items") or []:
        if not isinstance(item, dict):
            continue
        kind = str(item.get("kind") or "DRIFT")
        rule_id = _slug_rule("FOUNDRY-LOCK", kind)
        target_path = str(item.get("path") or artifact_uri)
        detail = str(item.get("detail") or kind)
        rules_by_id.setdefault(
            rule_id,
            {
                "id": rule_id,
                "name": rule_id,
                "shortDescription": {"text": f"Lockfile drift detected: {kind}"},
            },
        )
        results.append(
            {
                "ruleId": rule_id,
                "level": "error",
                "message": {"text": f"Locked artifact '{target_path}' drift ({kind}): {detail}"},
                "locations": _make_location(target_path, 1),
            }
        )

    rules = [rules_by_id[k] for k in sorted(rules_by_id)]
    return _build_run(rules, results, tool_version=__version__)
