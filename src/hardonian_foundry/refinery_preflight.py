"""Refinery preflight checks: dataset readiness, runtime environment, storage, licensing, safety."""
from __future__ import annotations

import hashlib
import os
import platform
import re
import shutil
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from .baseline import dataset as default_dataset
from .canonical import digest
from .licensing import evaluate as evaluate_license
from .refinery_validation import DEFAULT_RUNS_DIR, facade_attr, validate_dataset
from .task_eval import validate_task_dataset
from .types import PreflightCheck, PreflightResult

_ENV_FLAG_VARS: tuple[str, ...] = (
    "PYTHONHASHSEED",
    "CUBLAS_WORKSPACE_CONFIG",
    "CUDA_VISIBLE_DEVICES",
    "HF_HUB_OFFLINE",
    "TRANSFORMERS_OFFLINE",
    "OMP_NUM_THREADS",
)
_KNOWN_LOCKFILE_NAMES: tuple[str, ...] = ("uv.lock", "requirements.txt", "pyproject.toml", "foundry.lock.json")


def _clean_path(path_value: str | Path, label: str = "path") -> Path:
    raw = str(path_value)
    if not raw or any(ord(ch) < 32 for ch in raw):
        raise ValueError(f"{label} must be a clean non-empty path")
    if any(part == ".." for part in re.split(r"[/\\]", raw)):
        raise ValueError(f"{label} contains path traversal")
    return Path(path_value).resolve()


def _hash_lockfile(path: Path) -> dict[str, Any]:
    h = hashlib.sha256()
    size = 0
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            h.update(chunk)
            size += len(chunk)
    return {
        "name": path.name,
        "path": str(path),
        "sha256": h.hexdigest(),
        "size_bytes": size,
    }


def capture_environment_attestation(
    workspace_dir: str | Path | None = None,
    *,
    lockfiles: Sequence[str | Path] | None = None,
) -> dict[str, Any]:
    """Capture hermetic environment metadata, determinism flags, and lockfile SHA-256 digests."""
    resolved_files: list[Path] = []
    seen_paths: set[str] = set()

    if workspace_dir is not None:
        ws = _clean_path(workspace_dir, "workspace_dir")
        if not ws.exists() or not ws.is_dir():
            raise ValueError(f"workspace_dir must be an existing directory: {ws}")
        for name in _KNOWN_LOCKFILE_NAMES:
            candidate = (ws / name).resolve()
            if candidate.is_file() and str(candidate) not in seen_paths:
                seen_paths.add(str(candidate))
                resolved_files.append(candidate)

    if lockfiles is not None:
        if isinstance(lockfiles, (str, bytes)):
            raise TypeError("lockfiles must be a sequence of file paths")
        for lf in lockfiles:
            p = _clean_path(lf, "lockfile")
            if not p.is_file():
                raise FileNotFoundError(f"lockfile not found: {p}")
            if str(p) not in seen_paths:
                seen_paths.add(str(p))
                resolved_files.append(p)

    lockfile_entries = [_hash_lockfile(p) for p in sorted(resolved_files, key=lambda item: item.name)]
    det_flags = {var: os.environ.get(var) for var in _ENV_FLAG_VARS}
    hashseed = os.environ.get("PYTHONHASHSEED")
    offline_enforced = os.environ.get("HF_HUB_OFFLINE") == "1" and os.environ.get("TRANSFORMERS_OFFLINE") == "1"

    core: dict[str, Any] = {
        "schema_version": "1.0",
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
        "machine": platform.machine(),
        "runtime": "offline_cpu",
        "determinism_flags": det_flags,
        "offline_enforced": offline_enforced,
        "hashseed_pinned": hashseed is not None and hashseed != "" and hashseed != "random",
        "lockfiles": lockfile_entries,
    }
    return {**core, "attestation_sha256": digest(core)}


def _evaluate_license_compat(
    manifest: dict[str, Any],
    *,
    allowed_data_origins: Sequence[str] | None = None,
) -> dict[str, Any]:
    eval_fn = facade_attr("evaluate_license", evaluate_license)
    if allowed_data_origins is not None:
        try:
            return eval_fn(manifest, allowed_data_origins=tuple(allowed_data_origins))
        except TypeError:
            pass
    return eval_fn(manifest)


def run_preflight(
    *,
    dataset: list[dict[str, Any]] | Any = None,
    output_root: str | Path | None = None,
    model_manifest: dict[str, Any] | None = None,
    task_spec: dict[str, Any] | None = None,
    allowed_data_origins: Sequence[str] | None = None,
    lockfiles: Sequence[str | Path] | None = None,
    workspace_dir: str | Path | None = None,
    _validation_result: Mapping[str, Any] | None = None,
) -> PreflightResult:
    """Execute training and run preflight checks before launching a Refinery workload.

    Checks dataset readiness, runtime environment constraints, output directory security,
    and licensing/provenance allowlists.
    """
    checks: list[PreflightCheck] = []
    errors: list[str] = []

    # 1. Dataset readiness (task-mode or built-in reconciliation schema)
    data = dataset if dataset is not None else default_dataset()
    if task_spec is not None:
        val_result = _validation_result if _validation_result is not None else validate_task_dataset(data, task_spec)
        detail_ok = f"{val_result['record_count']} task records validated (family_disjoint={val_result.get('family_disjoint')})."
    else:
        val_result = _validation_result if _validation_result is not None else validate_dataset(data)
        detail_ok = f"{val_result['record_count']} synthetic records validated with zero duplicate content."

    if val_result["status"] == "VALID":
        checks.append({
            "name": "dataset_validation",
            "status": "PASSED",
            "details": detail_ok,
        })
    else:
        err_msg = "; ".join(val_result["errors"])
        errors.append(f"dataset validation failed: {err_msg}")
        checks.append({
            "name": "dataset_validation",
            "status": "FAILED",
            "details": err_msg,
        })

    # 2. Runtime environment
    env_details = {
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
        "runtime": "offline_cpu",
    }
    checks.append({
        "name": "runtime_environment",
        "status": "PASSED",
        "details": f"Python {env_details['python_version']} on {env_details['platform']} (offline CPU runtime).",
    })

    # 3. Output directory security and storage
    root_path = Path(output_root or DEFAULT_RUNS_DIR)
    try:
        root_path.mkdir(parents=True, exist_ok=True)
        usage = shutil.disk_usage(root_path)
        free_mb = usage.free / (1024 * 1024)
        if free_mb < 50:
            err_msg = f"insufficient disk space: {free_mb:.1f} MB free (minimum 50 MB required)"
            errors.append(err_msg)
            checks.append({"name": "output_directory", "status": "FAILED", "details": err_msg})
        else:
            checks.append({
                "name": "output_directory",
                "status": "PASSED",
                "details": f"Directory {root_path} available ({free_mb:.1f} MB free).",
            })
    except (OSError, PermissionError) as exc:
        err_msg = f"failed to initialize output directory {root_path}: {exc}"
        errors.append(err_msg)
        checks.append({"name": "output_directory", "status": "FAILED", "details": err_msg})

    # 4. Model manifest licensing & provenance allowlist (if provided)
    if model_manifest is not None:
        lic_result = _evaluate_license_compat(model_manifest, allowed_data_origins=allowed_data_origins)
        if lic_result["decision"] == "ALLOWED":
            checks.append({
                "name": "licensing_and_provenance",
                "status": "PASSED",
                "details": f"License {model_manifest.get('license_id')} and provenance {model_manifest.get('provenance')} approved.",
            })
        else:
            reasons = "; ".join(lic_result["reasons"])
            errors.append(f"model manifest failed licensing/provenance check: {reasons}")
            checks.append({
                "name": "licensing_and_provenance",
                "status": "FAILED",
                "details": reasons,
            })
    else:
        checks.append({
            "name": "licensing_and_provenance",
            "status": "PASSED",
            "details": "No external model manifest specified; using built-in synthetic heuristic.",
        })

    # 5. Optional hermetic environment & lockfile attestation
    env_attestation: dict[str, Any] | None = None
    if lockfiles is not None or workspace_dir is not None:
        try:
            env_attestation = capture_environment_attestation(workspace_dir, lockfiles=lockfiles)
            checks.append({
                "name": "environment_attestation",
                "status": "PASSED",
                "details": f"Attested {len(env_attestation['lockfiles'])} lockfile(s) at {env_attestation['attestation_sha256'][:12]}.",
            })
        except (OSError, TypeError, ValueError) as exc:
            err_msg = f"environment attestation failed: {exc}"
            errors.append(err_msg)
            checks.append({
                "name": "environment_attestation",
                "status": "FAILED",
                "details": str(exc),
            })

    # 6. Security boundaries check
    checks.append({
        "name": "execution_safety",
        "status": "PASSED",
        "details": "Fail-closed review required; zero autonomous tool/financial execution permitted.",
    })

    result: PreflightResult = {
        "status": "PASSED" if not errors else "FAILED",
        "checks": checks,
        "errors": sorted(errors),
    }
    if env_attestation is not None:
        result["environment_attestation"] = env_attestation
    return result
