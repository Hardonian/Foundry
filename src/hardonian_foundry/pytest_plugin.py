"""Pytest plugin (`foundry_gate` fixture) bringing Foundry evaluation gates into normal CI tests."""
from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .signing import SignerProvider

try:
    import pytest as _pytest
except ImportError:  # pragma: no cover - optional runtime when pytest is absent
    _pytest = None  # type: ignore[assignment]


def _identity_decorator(fn: Any) -> Any:
    return fn


_fixture = getattr(_pytest, "fixture", _identity_decorator)


class FoundryGateHelper:
    """Helper exposed via the `foundry_gate` pytest fixture."""

    def __init__(self, *, output_root: Path, proofpack_dir: Path | None = None) -> None:
        self.output_root = output_root
        self.proofpack_dir = proofpack_dir

    def run(
        self,
        records: Sequence[dict[str, Any]],
        *,
        labels: Sequence[str],
        baseline_fn: Callable[[dict[str, Any]], str] | None = None,
        model_fn: Callable[[dict[str, Any]], str] | None = None,
        baseline_predictions: Sequence[dict[str, Any]] | None = None,
        model_predictions: Sequence[dict[str, Any]] | None = None,
        task_id: str = "pytest-gate",
        macro_f1_min: float = 0.85,
        critical_fn_rate_max: float = 0.0,
        split_seed: int = 42,
        model_manifest: dict[str, Any] | None = None,
        private_key_path: str | Path | None = None,
        signer: SignerProvider | None = None,
        keyring: Any = None,
    ) -> dict[str, Any]:
        """Run Foundry quick_gate using pytest's configured output root and optional proofpack export."""
        from .pipeline import quick_gate
        from .refinery_runs import _write_json_atomic

        res = quick_gate(
            records,
            labels=labels,
            baseline_fn=baseline_fn,
            model_fn=model_fn,
            baseline_predictions=baseline_predictions,
            model_predictions=model_predictions,
            task_id=task_id,
            macro_f1_min=macro_f1_min,
            critical_fn_rate_max=critical_fn_rate_max,
            split_seed=split_seed,
            output_root=self.output_root,
            model_manifest=model_manifest,
            private_key_path=private_key_path,
            signer=signer,
            keyring=keyring,
        )
        if self.proofpack_dir is not None and isinstance(res.get("proofpack"), dict):
            dest = (self.proofpack_dir / f"{task_id}.proofpack.json").resolve()
            _write_json_atomic(dest, res["proofpack"])
            res["proofpack_path"] = str(dest)
        return res

    def assert_improves(
        self,
        records: Sequence[dict[str, Any]],
        *,
        labels: Sequence[str],
        baseline_fn: Callable[[dict[str, Any]], str] | None = None,
        model_fn: Callable[[dict[str, Any]], str] | None = None,
        baseline_predictions: Sequence[dict[str, Any]] | None = None,
        model_predictions: Sequence[dict[str, Any]] | None = None,
        task_id: str = "pytest-gate",
        macro_f1_min: float = 0.85,
        critical_fn_rate_max: float = 0.0,
        split_seed: int = 42,
    ) -> dict[str, Any]:
        """Run Foundry quick_gate and raise AssertionError if safety, improvement, or macro-F1 thresholds fail."""
        res = self.run(
            records,
            labels=labels,
            baseline_fn=baseline_fn,
            model_fn=model_fn,
            baseline_predictions=baseline_predictions,
            model_predictions=model_predictions,
            task_id=task_id,
            macro_f1_min=macro_f1_min,
            critical_fn_rate_max=critical_fn_rate_max,
            split_seed=split_seed,
        )
        base_f1 = res.get("baseline_macro_f1")
        mod_f1 = res.get("model_macro_f1")
        cfn = res.get("critical_fn_rate")
        failures: list[str] = []
        if mod_f1 is None or float(mod_f1) < float(macro_f1_min):
            failures.append(f"model_macro_f1 ({mod_f1}) < macro_f1_min ({macro_f1_min})")
        if mod_f1 is None or base_f1 is None or float(mod_f1) <= float(base_f1):
            failures.append(f"model_macro_f1 ({mod_f1}) did not beat baseline_macro_f1 ({base_f1})")
        if cfn is None or float(cfn) > float(critical_fn_rate_max):
            failures.append(f"critical_fn_rate ({cfn}) > critical_fn_rate_max ({critical_fn_rate_max})")
        if failures:
            raise AssertionError(f"Foundry gate '{task_id}' failed: {'; '.join(failures)}")
        return res


def pytest_addoption(parser: Any) -> None:
    """Register Foundry CLI options on pytest's parser cleanly."""
    group = parser.getgroup("hardonian-foundry")
    group.addoption(
        "--foundry-output-root",
        action="store",
        default=None,
        help="Optional directory root for Foundry runs produced during pytest.",
    )
    group.addoption(
        "--foundry-proofpack-dir",
        action="store",
        default=None,
        help="Optional directory where Proofpack v2 JSON artifacts are written during pytest.",
    )


@_fixture
def foundry_gate(request: Any, tmp_path: Path) -> FoundryGateHelper:
    """Fixture returning a FoundryGateHelper scoped to tmp_path or --foundry-output-root."""
    out_opt = request.config.getoption("--foundry-output-root")
    pp_opt = request.config.getoption("--foundry-proofpack-dir")
    out_root = Path(out_opt).resolve() if out_opt else (tmp_path / "foundry_runs")
    pp_dir = Path(pp_opt).resolve() if pp_opt else None
    return FoundryGateHelper(output_root=out_root, proofpack_dir=pp_dir)
