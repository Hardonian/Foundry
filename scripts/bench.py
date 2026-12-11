"""Micro-benchmark for hot evaluation paths. Usage: python scripts/bench.py [n_rows]."""
from __future__ import annotations

import json
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from hardonian_foundry import task_eval  # noqa: E402
from hardonian_foundry.canonical import digest  # noqa: E402

LABELS = ["ALLOW_PROPOSAL", "DENY", "ESCALATE_REVIEW"]


def _build(n: int) -> tuple[dict, list[dict], list[dict], list[dict]]:
    rng = random.Random(7)
    spec = {"task_id": "bench", "labels": LABELS, "split_seed": 1}
    rows = [
        {
            "id": f"r{i:06d}",
            "prompt": f"synthetic prompt number {i} " + "x" * rng.randrange(20, 200),
            "gold_label": rng.choice(LABELS),
            "critical": rng.random() < 0.2,
            "family": f"fam{i % 97}",
        }
        for i in range(n)
    ]
    preds = [
        {"id": r["id"], "label": r["gold_label"] if rng.random() < 0.9 else rng.choice(LABELS)}
        for r in rows
    ]
    return spec, rows, preds, rows


def _time(label: str, fn, repeat: int = 3) -> float:
    best = float("inf")
    for _ in range(repeat):
        start = time.perf_counter()
        fn()
        best = min(best, time.perf_counter() - start)
    print(f"{label:<28} {best * 1000:10.1f} ms")
    return best


def main() -> None:
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 3000
    spec, rows, preds, _ = _build(n)
    split = task_eval.split_task_dataset(rows, spec)
    test_rows = split["test"]
    test_ids = {r["id"] for r in test_rows}
    test_preds = [p for p in preds if p["id"] in test_ids]
    print(f"rows={n} test_rows={len(test_rows)}")
    _time("digest(dataset)", lambda: digest(rows))
    _time("validate_task_dataset", lambda: task_eval.validate_task_dataset(rows, spec))
    _time("split_task_dataset", lambda: task_eval.split_task_dataset(rows, spec))
    _time("score_predictions", lambda: task_eval.score_predictions(test_rows, test_preds, spec))
    _time(
        "bootstrap_ci (200x1)",
        lambda: task_eval.bootstrap_ci(test_rows, test_preds, spec, n_bootstrap=200),
        repeat=1,
    )
    _time("scan_dataset_pii", lambda: task_eval.scan_dataset_pii(rows))
    out = task_eval.bootstrap_ci(test_rows, test_preds, spec, n_bootstrap=50, seeds=(1, 2))
    print("fingerprint", digest(json.loads(json.dumps(out))))


if __name__ == "__main__":
    main()
