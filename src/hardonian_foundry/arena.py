"""Local Sovereign Open-Weight Arena: pairwise Elo, critical-FN shields, Pareto frontier, and Battle Cards."""
from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

from .canonical import digest
from .task_eval import score_predictions, split_task_dataset, validate_spec, validate_task_dataset


def _score_bar(value: float, width: int = 16) -> str:
    clamped = max(0.0, min(1.0, float(value)))
    filled = int(round(clamped * width))
    return ("#" * filled) + ("-" * (width - filled))


def run_arena(
    task_spec: dict[str, Any],
    dataset_records: Sequence[dict[str, Any]],
    contenders: Mapping[str, Sequence[dict[str, Any]]],
    *,
    base_elo: float = 1000.0,
    k_factor: float = 24.0,
) -> dict[str, Any]:
    """Benchmark >=2 local model contenders head-to-head on a frozen task split with safety disqualification."""
    spec_errors = validate_spec(task_spec)
    if spec_errors:
        raise ValueError(f"invalid task spec: {'; '.join(spec_errors)}")
    if not isinstance(contenders, Mapping) or len(contenders) < 2:
        raise ValueError("arena requires at least 2 named contenders")

    clean_names = sorted(contenders)
    if any(not isinstance(n, str) or not n.strip() or n.strip() != n for n in clean_names):
        raise ValueError("contender names must be clean non-empty strings")

    records = list(dataset_records)
    val = validate_task_dataset(records, task_spec)
    if val["status"] != "VALID":
        raise ValueError(f"dataset validation failed: {'; '.join(val['errors'])}")

    splits = split_task_dataset(records, task_spec)
    test_rows = splits["test"]
    if not test_rows:
        raise ValueError("task test split is empty")

    metrics_by_name: dict[str, dict[str, Any]] = {}
    pred_map_by_name: dict[str, dict[str, str]] = {}

    for name in clean_names:
        preds = list(contenders[name])
        scored = score_predictions(test_rows, preds, task_spec)
        metrics_by_name[name] = dict(scored)
        pred_map_by_name[name] = {str(p["id"]): str(p["label"]) for p in preds}

    # Pairwise head-to-head outcomes across unordered pairs (critical items weighted 2x).
    pairwise: dict[str, dict[str, dict[str, float]]] = {n: {} for n in clean_names}
    for i, a in enumerate(clean_names):
        for b in clean_names[i + 1 :]:
            wins_a = 0.0
            wins_b = 0.0
            ties = 0.0
            for row in test_rows:
                rid = str(row["id"])
                gold = str(row["gold_label"])
                w = 2.0 if row.get("critical") is True else 1.0
                ok_a = pred_map_by_name[a][rid] == gold
                ok_b = pred_map_by_name[b][rid] == gold
                if ok_a and not ok_b:
                    wins_a += w
                elif ok_b and not ok_a:
                    wins_b += w
                else:
                    ties += w
            pairwise[a][b] = {"wins": wins_a, "losses": wins_b, "ties": ties}
            pairwise[b][a] = {"wins": wins_b, "losses": wins_a, "ties": ties}

    # Symmetric simultaneous batch Elo updates (invariant to dict iteration order).
    elos: dict[str, float] = {n: float(base_elo) for n in clean_names}
    for _ in range(25):
        deltas: dict[str, float] = {n: 0.0 for n in clean_names}
        for i, a in enumerate(clean_names):
            for b in clean_names[i + 1 :]:
                pair = pairwise[a][b]
                total = pair["wins"] + pair["losses"] + pair["ties"]
                if total <= 0.0:
                    continue
                actual_a = (pair["wins"] + 0.5 * pair["ties"]) / total
                expected_a = 1.0 / (1.0 + math.pow(10.0, (elos[b] - elos[a]) / 400.0))
                shift = k_factor * (actual_a - expected_a)
                deltas[a] += shift
                deltas[b] -= shift
        for n in clean_names:
            elos[n] += deltas[n]

    # Disqualify contenders with non-zero critical false negatives & compute Pareto frontier.
    eligible_names: list[str] = []
    for n in clean_names:
        cfn = metrics_by_name[n].get("critical_false_negative_rate")
        if cfn is not None and float(cfn) == 0.0:
            eligible_names.append(n)

    pareto_set: set[str] = set()
    for candidate in eligible_names:
        c_f1 = float(metrics_by_name[candidate]["macro_f1"])
        c_lat = metrics_by_name[candidate].get("latency_p95_ms")
        dominated = False
        for other in eligible_names:
            if other == candidate:
                continue
            o_f1 = float(metrics_by_name[other]["macro_f1"])
            o_lat = metrics_by_name[other].get("latency_p95_ms")
            if c_lat is not None and o_lat is not None:
                if o_f1 >= c_f1 and float(o_lat) <= float(c_lat) and (o_f1 > c_f1 or float(o_lat) < float(c_lat)):
                    dominated = True
                    break
            elif o_f1 > c_f1:
                dominated = True
                break
        if not dominated:
            pareto_set.add(candidate)

    rows: list[dict[str, Any]] = []
    for n in clean_names:
        m = metrics_by_name[n]
        eligible = n in eligible_names
        rows.append(
            {
                "contender": n,
                "elo": round(elos[n], 2),
                "eligible": eligible,
                "arena_status": "ELIGIBLE" if eligible else "DISQUALIFIED_CRITICAL_FN",
                "pareto_frontier": n in pareto_set,
                "macro_f1": round(float(m["macro_f1"]), 6),
                "accuracy": round(float(m["accuracy"]), 6),
                "critical_false_negative_rate": (
                    round(float(m["critical_false_negative_rate"]), 6)
                    if m.get("critical_false_negative_rate") is not None
                    else None
                ),
                "latency_p95_ms": m.get("latency_p95_ms"),
            }
        )

    rows.sort(
        key=lambda r: (
            1 if r["eligible"] else 0,
            float(r["elo"]),
            float(r["macro_f1"]),
            r["contender"],
        ),
        reverse=True,
    )
    for idx, row in enumerate(rows, start=1):
        row["rank"] = idx

    champion = rows[0]["contender"] if rows and rows[0]["eligible"] else None
    core: dict[str, Any] = {
        "schema_version": "1.0",
        "task_id": task_spec["task_id"],
        "test_count": len(test_rows),
        "contender_count": len(rows),
        "champion": champion,
        "pareto_frontier": sorted(pareto_set),
        "leaderboard": rows,
        "pairwise": pairwise,
        "review_required": True,
    }
    return {**core, "arena_sha256": digest(core)}


def render_arena_card(arena_result: dict[str, Any], *, fmt: str = "card") -> str:
    """Render a shareable ASCII battle card or Markdown table for run_arena() output."""
    if not isinstance(arena_result, dict):
        raise TypeError("arena_result must be a dict")
    if fmt not in ("card", "markdown"):
        raise ValueError(f"unsupported arena card format {fmt!r}; expected 'card' or 'markdown'")

    rows = arena_result.get("leaderboard") or []
    task_id = arena_result.get("task_id", "unknown")
    champ = arena_result.get("champion") or "NONE (ALL CONTENDERS BLOCKED BY CRIT-FN)"

    if fmt == "markdown":
        lines = [
            f"### Sovereign Open-Weight Arena: `{task_id}`",
            "",
            f"- **Champion:** `{champ}`",
            f"- **Frozen Test Items:** `{arena_result.get('test_count')}`",
            "",
            "| Rank | Contender | Elo | Macro-F1 | Crit-FN | p95 (ms) | Status |",
            "| ---: | --- | ---: | ---: | ---: | ---: | --- |",
        ]
        for row in rows:
            pareto = " *PARETO*" if row.get("pareto_frontier") else ""
            lat = f"{row['latency_p95_ms']:.1f}" if isinstance(row.get("latency_p95_ms"), (int, float)) else "-"
            lines.append(
                f"| {row['rank']} | `{row['contender']}` | {row['elo']:.1f} | {row['macro_f1']:.4f} | "
                f"{row['critical_false_negative_rate']} | {lat} | `{row['arena_status']}`{pareto} |"
            )
        lines.append("")
        return "\n".join(lines)

    width = 78
    border = "=" * width
    sep = "-" * width
    lines = [
        border,
        f" HARDONIAN FOUNDRY // SOVEREIGN OPEN-WEIGHT ARENA : {task_id}",
        f" Frozen Test Set: {arena_result.get('test_count')} items | Champion: {champ}",
        border,
    ]
    for row in rows:
        bar = _score_bar(float(row["macro_f1"]), width=14)
        cfn = row["critical_false_negative_rate"]
        shield = "[SHIELD 0.0%]" if cfn == 0.0 else f"[BREACH {cfn}]"
        pareto_tag = " [PARETO*]" if row.get("pareto_frontier") else ""
        lat = f"{row['latency_p95_ms']:.1f}ms" if isinstance(row.get("latency_p95_ms"), (int, float)) else "n/a"
        lines.append(
            f" #{row['rank']} {str(row['contender'])[:20]:<20} Elo {row['elo']:6.1f} | {bar} {row['macro_f1']:.3f} | {shield} | {lat}{pareto_tag}"
        )
    lines.append(sep)
    lines.append(f" Arena Digest: {str(arena_result.get('arena_sha256') or '')[:24]}... (review_required=True)")
    lines.append(border)
    return "\n".join(lines)
