"""Shadow-mode prediction distribution and calibration drift detector."""
from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

from .canonical import digest

_LAPLACE_EPS = 1e-6


def _finite_pos(val: Any, name: str, *, allow_zero: bool = False) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)):
        raise ValueError(f"{name} must be a finite number")
    fval = float(val)
    if allow_zero and fval < 0.0:
        raise ValueError(f"{name} must be >= 0")
    if not allow_zero and fval <= 0.0:
        raise ValueError(f"{name} must be > 0")
    return fval


def _validate_stream(preds: Sequence[dict[str, Any]], label_set: set[str], name: str) -> list[dict[str, Any]]:
    if isinstance(preds, (str, bytes, dict)) or not isinstance(preds, Sequence) or not preds:
        raise ValueError(f"{name} must be a non-empty sequence of prediction objects")
    out: list[dict[str, Any]] = []
    for idx, row in enumerate(preds):
        if not isinstance(row, dict):
            raise ValueError(f"{name}[{idx}] must be an object")
        lbl = row.get("label")
        if not isinstance(lbl, str) or lbl not in label_set:
            raise ValueError(f"{name}[{idx}] label {lbl!r} not in allowlist")
        out.append(row)
    return out


def _nearest_p95(values: Sequence[float]) -> float:
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, math.ceil(0.95 * len(ordered)) - 1))
    return float(ordered[idx])


def _extract_stream_stats(
    rows: list[dict[str, Any]],
    labels: list[str],
) -> tuple[dict[str, float], float, float | None, float | None]:
    counts: dict[str, int] = {lbl: 0 for lbl in labels}
    abstentions = 0
    confs: list[float] = []
    lats: list[float] = []
    n = len(rows)

    for row in rows:
        lbl = row["label"]
        counts[lbl] += 1
        if row.get("abstained") is True or lbl == "UNDETERMINED":
            abstentions += 1
        if "confidence" in row and not isinstance(row["confidence"], bool) and isinstance(row["confidence"], (int, float)):
            c = float(row["confidence"])
            if math.isfinite(c) and 0.0 <= c <= 1.0:
                confs.append(c)
        if "latency_ms" in row and not isinstance(row["latency_ms"], bool) and isinstance(row["latency_ms"], (int, float)):
            lat = float(row["latency_ms"])
            if math.isfinite(lat) and lat >= 0.0:
                lats.append(lat)

    denom = n + _LAPLACE_EPS * len(labels)
    probs = {lbl: (counts[lbl] + _LAPLACE_EPS) / denom for lbl in labels}
    abs_rate = abstentions / n
    mean_conf = (sum(confs) / len(confs)) if len(confs) == n else None
    p95_lat = _nearest_p95(lats) if len(lats) == n and lats else None
    return probs, abs_rate, mean_conf, p95_lat


def evaluate_prediction_drift(
    reference_predictions: Sequence[dict[str, Any]],
    candidate_predictions: Sequence[dict[str, Any]],
    *,
    labels: Sequence[str],
    max_psi: float = 0.25,
    max_tvd: float = 0.20,
    max_abstention_delta: float = 0.10,
    max_latency_p95_ratio: float = 1.5,
    max_confidence_drop: float = 0.15,
) -> dict[str, Any]:
    """Compare shadow/candidate prediction telemetry against reference for distribution & calibration drift."""
    if isinstance(labels, (str, bytes)) or not isinstance(labels, Sequence) or len(labels) < 2:
        raise ValueError("labels must contain at least 2 label strings")
    clean_labels = [str(lbl).strip() for lbl in labels if isinstance(lbl, str) and str(lbl).strip()]
    if len(set(clean_labels)) != len(clean_labels) or len(clean_labels) < 2:
        raise ValueError("labels must be unique non-empty strings")

    psi_limit = _finite_pos(max_psi, "max_psi", allow_zero=True)
    tvd_limit = _finite_pos(max_tvd, "max_tvd", allow_zero=True)
    abs_limit = _finite_pos(max_abstention_delta, "max_abstention_delta", allow_zero=True)
    lat_ratio_limit = _finite_pos(max_latency_p95_ratio, "max_latency_p95_ratio", allow_zero=False)
    conf_drop_limit = _finite_pos(max_confidence_drop, "max_confidence_drop", allow_zero=True)

    label_set = set(clean_labels)
    ref_rows = _validate_stream(reference_predictions, label_set, "reference_predictions")
    cand_rows = _validate_stream(candidate_predictions, label_set, "candidate_predictions")

    p_ref, abs_ref, conf_ref, p95_ref = _extract_stream_stats(ref_rows, clean_labels)
    p_cand, abs_cand, conf_cand, p95_cand = _extract_stream_stats(cand_rows, clean_labels)

    psi = sum((p_cand[lbl] - p_ref[lbl]) * math.log(p_cand[lbl] / p_ref[lbl]) for lbl in clean_labels)
    tvd = 0.5 * sum(abs(p_cand[lbl] - p_ref[lbl]) for lbl in clean_labels)
    abs_delta = abs(abs_cand - abs_ref)

    conf_drop: float | None = None
    if conf_ref is not None and conf_cand is not None:
        conf_drop = max(0.0, conf_ref - conf_cand)

    lat_ratio: float | None = None
    if p95_ref is not None and p95_cand is not None and p95_ref > 0.0:
        lat_ratio = p95_cand / p95_ref

    alerts: list[str] = []
    if psi > psi_limit:
        alerts.append(f"psi ({psi:.6f}) exceeds max_psi ({psi_limit})")
    if tvd > tvd_limit:
        alerts.append(f"tvd ({tvd:.6f}) exceeds max_tvd ({tvd_limit})")
    if abs_delta > abs_limit:
        alerts.append(f"abstention_delta ({abs_delta:.6f}) exceeds max_abstention_delta ({abs_limit})")
    if conf_drop is not None and conf_drop > conf_drop_limit:
        alerts.append(f"confidence_drop ({conf_drop:.6f}) exceeds max_confidence_drop ({conf_drop_limit})")
    if lat_ratio is not None and lat_ratio > lat_ratio_limit:
        alerts.append(f"latency_p95_ratio ({lat_ratio:.6f}) exceeds max_latency_p95_ratio ({lat_ratio_limit})")

    core: dict[str, Any] = {
        "status": "STABLE" if not alerts else "DRIFT_ALERT",
        "drifted": bool(alerts),
        "review_required": True,
        "reference_count": len(ref_rows),
        "candidate_count": len(cand_rows),
        "psi": round(psi, 12),
        "tvd": round(tvd, 12),
        "abstention_rate_ref": round(abs_ref, 12),
        "abstention_rate_cand": round(abs_cand, 12),
        "abstention_delta": round(abs_delta, 12),
        "mean_confidence_ref": round(conf_ref, 12) if conf_ref is not None else None,
        "mean_confidence_cand": round(conf_cand, 12) if conf_cand is not None else None,
        "confidence_drop": round(conf_drop, 12) if conf_drop is not None else None,
        "latency_p95_ref_ms": round(p95_ref, 6) if p95_ref is not None else None,
        "latency_p95_cand_ms": round(p95_cand, 6) if p95_cand is not None else None,
        "latency_p95_ratio": round(lat_ratio, 12) if lat_ratio is not None else None,
        "reference_distribution": {lbl: round(p_ref[lbl], 12) for lbl in clean_labels},
        "candidate_distribution": {lbl: round(p_cand[lbl], 12) for lbl in clean_labels},
        "alerts": alerts,
    }
    return {**core, "drift_sha256": digest(core)}
