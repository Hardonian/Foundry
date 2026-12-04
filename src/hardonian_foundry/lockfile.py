"""Cryptographic lockfiles (`foundry.lock.json`) for prompts, MCP schemas, and task specs."""
from __future__ import annotations

import hashlib
import json
import os
import re
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from . import signing
from .canonical import canonical, digest
from .refinery_attestation import parse_keyring
from .refinery_runs import _write_json_atomic

LOCKFILE_SCHEMA_VERSION = "1.0"
LOCKFILE_TYPE = "hardonian.foundry.lockfile.v1"


def _validate_clean_path(path_value: str | Path, label: str) -> Path:
    raw = str(path_value)
    if not raw or any(ord(ch) < 32 for ch in raw):
        raise ValueError(f"{label} must be a clean non-empty path")
    if any(part == ".." for part in re.split(r"[/\\]", raw)):
        raise ValueError(f"{label} must not contain path traversal")
    return Path(path_value).resolve()


def _summarize_contract(file_path: Path, raw_bytes: bytes) -> dict[str, Any]:
    if file_path.suffix.lower() == ".json":
        try:
            obj = json.loads(raw_bytes.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            return {"kind": "binary_or_invalid_json"}
        if isinstance(obj, dict):
            if isinstance(obj.get("tools"), list):
                tool_hashes: dict[str, str] = {}
                tool_names: list[str] = []
                for entry in obj["tools"]:
                    if isinstance(entry, dict) and isinstance(entry.get("name"), str) and entry["name"]:
                        name = entry["name"]
                        tool_names.append(name)
                        tool_hashes[name] = digest(entry)
                return {
                    "kind": "mcp_tools_schema",
                    "tool_names": sorted(set(tool_names)),
                    "tool_hashes": tool_hashes,
                }
            if isinstance(obj.get("task_id"), str) and isinstance(obj.get("labels"), list):
                return {
                    "kind": "foundry_task_spec",
                    "task_id": obj["task_id"],
                    "labels": list(obj["labels"]),
                    "thresholds": obj.get("thresholds"),
                }
            if "policy_id" in obj or "min_macro_f1" in obj or "max_critical_fn_rate" in obj:
                return {
                    "kind": "foundry_policy_bundle",
                    "policy_sha256": digest(obj),
                }
            return {"kind": "json_object", "keys": sorted(str(k) for k in obj)}
        return {"kind": "json_value"}
    try:
        text = raw_bytes.decode("utf-8")
        return {"kind": "text_or_binary", "line_count": len(text.splitlines())}
    except UnicodeDecodeError:
        return {"kind": "binary"}


def create_lockfile(
    targets: Sequence[str | Path],
    *,
    out_path: str | Path | None = "foundry.lock.json",
    base_dir: str | Path | None = None,
    private_key_path: str | Path | None = None,
    signer: signing.SignerProvider | None = None,
) -> dict[str, Any]:
    """Build (and optionally Ed25519-sign) a deterministic SHA-256 lockfile over prompts, MCP schemas, and specs."""
    if isinstance(targets, (str, bytes, Path)) or not isinstance(targets, Sequence) or not targets:
        raise ValueError("targets must be a non-empty sequence of file or directory paths")
    if signer is not None and not isinstance(signer, signing.SignerProvider):
        raise TypeError("signer must satisfy SignerProvider protocol")

    root_dir = _validate_clean_path(base_dir, "base_dir") if base_dir is not None else Path.cwd().resolve()
    out_resolved: Path | None = None
    if out_path is not None:
        raw_out = str(out_path)
        if not raw_out or any(ord(ch) < 32 for ch in raw_out):
            raise ValueError("out_path must be a clean non-empty path")
        if any(part == ".." for part in re.split(r"[/\\]", raw_out)):
            raise ValueError("out_path must not contain path traversal")
        out_p = Path(out_path)
        out_resolved = (out_p if out_p.is_absolute() else (root_dir / out_p)).resolve()

    collected: dict[str, Path] = {}
    for raw_target in targets:
        raw_str = str(raw_target)
        if not raw_str or any(ord(ch) < 32 for ch in raw_str):
            raise ValueError("target path must be a clean non-empty path")
        if any(part == ".." for part in re.split(r"[/\\]", raw_str)):
            raise ValueError(f"target path must not contain path traversal: {raw_target}")
        cand = Path(raw_target)
        resolved = (cand if cand.is_absolute() else (root_dir / cand)).resolve()
        if not resolved.is_relative_to(root_dir):
            raise ValueError(f"target escapes base_dir: {raw_target}")
        if not resolved.exists():
            raise FileNotFoundError(f"lock target not found: {raw_target}")

        file_list = [resolved] if resolved.is_file() else sorted(p for p in resolved.rglob("*") if p.is_file())
        for fp in file_list:
            fp_resolved = fp.resolve()
            if not fp_resolved.is_relative_to(root_dir):
                raise ValueError(f"target entry escapes base_dir: {fp}")
            if out_resolved is not None and fp_resolved == out_resolved:
                continue
            rel_posix = fp_resolved.relative_to(root_dir).as_posix()
            if rel_posix == "foundry.lock.json":
                continue
            collected[rel_posix] = fp_resolved

    if not collected:
        raise ValueError("no files found across lock targets")

    entries: list[dict[str, Any]] = []
    for rel_path in sorted(collected):
        fp = collected[rel_path]
        raw_bytes = fp.read_bytes()
        entries.append(
            {
                "path": rel_path,
                "size_bytes": len(raw_bytes),
                "sha256": hashlib.sha256(raw_bytes).hexdigest(),
                "contract_summary": _summarize_contract(fp, raw_bytes),
            }
        )

    core: dict[str, Any] = {
        "schema_version": LOCKFILE_SCHEMA_VERSION,
        "lockfile_type": LOCKFILE_TYPE,
        "created_at": datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ"),
        "entry_count": len(entries),
        "entries": entries,
    }
    lockfile_sha256 = digest(core)
    lock_doc: dict[str, Any] = {**core, "lockfile_sha256": lockfile_sha256}

    if signer is not None or private_key_path is not None:
        if not signing.backend_available():
            raise signing.SigningUnavailable("signing backend unavailable: install hardonian-foundry[signing]")
        msg = canonical(core).encode("utf-8")
        if signer is not None:
            pub = signer.public_key_hex()
            sig_hex = signer.sign(msg)
            backend: str | None = signer.backend_name()
        else:
            assert private_key_path is not None
            pub = signing.public_key_hex(os.fspath(private_key_path))
            sig_hex = signing.sign(msg, os.fspath(private_key_path))
            backend = signing.SIGNING_BACKEND
        lock_doc["signature"] = {
            "version": "1",
            "public_key_hex": pub,
            "signature_hex": sig_hex,
            "signing_backend": backend,
            "signed_at": datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ"),
        }

    if out_resolved is not None:
        _write_json_atomic(out_resolved, lock_doc)
        return {**lock_doc, "saved_path": str(out_resolved)}
    return lock_doc


def _resolve_keyring_policy(keyring: Any) -> dict[str, Any]:
    if isinstance(keyring, (str, Path)):
        raw = json.loads(Path(keyring).read_text(encoding="utf-8"))
        return parse_keyring(raw)
    return parse_keyring(keyring)


def verify_lockfile(
    lockfile_or_path: dict[str, Any] | str | Path = "foundry.lock.json",
    *,
    base_dir: str | Path | None = None,
    keyring: Any = None,
) -> dict[str, Any]:
    """Verify a Foundry lockfile digest, optional Ed25519 signature, and live file/contract drift."""
    root_dir: Path
    if isinstance(lockfile_or_path, (str, Path)):
        lock_path = _validate_clean_path(lockfile_or_path, "lockfile_path")
        if not lock_path.is_file():
            raise FileNotFoundError(f"lockfile not found: {lockfile_or_path}")
        root_dir = _validate_clean_path(base_dir, "base_dir") if base_dir is not None else lock_path.parent
        try:
            data = json.loads(lock_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            return {
                "status": "TAMPERED",
                "verified": False,
                "entry_count": 0,
                "drift_items": [],
                "errors": [f"invalid lockfile JSON: {exc}"],
                "lockfile_sha256": None,
            }
    elif isinstance(lockfile_or_path, dict):
        data = lockfile_or_path
        root_dir = _validate_clean_path(base_dir, "base_dir") if base_dir is not None else Path.cwd().resolve()
    else:
        raise TypeError("lockfile_or_path must be a dict or path")

    if not isinstance(data, dict):
        return {
            "status": "TAMPERED",
            "verified": False,
            "entry_count": 0,
            "drift_items": [],
            "errors": ["lockfile must be a JSON object"],
            "lockfile_sha256": None,
        }

    errors: list[str] = []
    if data.get("schema_version") != LOCKFILE_SCHEMA_VERSION:
        errors.append(f"schema_version must equal {LOCKFILE_SCHEMA_VERSION!r}")
    if data.get("lockfile_type") != LOCKFILE_TYPE:
        errors.append(f"lockfile_type must equal {LOCKFILE_TYPE!r}")

    core = {
        k: v
        for k, v in data.items()
        if k in ("schema_version", "lockfile_type", "created_at", "entry_count", "entries")
    }
    actual_sha = data.get("lockfile_sha256")
    try:
        expected_sha = digest(core)
    except (TypeError, ValueError) as exc:
        expected_sha = None
        errors.append(f"lockfile payload non-canonical: {exc}")
    if expected_sha is not None and (not isinstance(actual_sha, str) or actual_sha != expected_sha):
        errors.append("lockfile_sha256 mismatch with canonical lockfile payload")

    entries = data.get("entries")
    if not isinstance(entries, list) or data.get("entry_count") != len(entries):
        errors.append("entries must be a list matching entry_count")

    if keyring is not None:
        if not signing.backend_available():
            errors.append("signing backend unavailable: install hardonian-foundry[signing] to verify lockfile")
        else:
            try:
                policy = _resolve_keyring_policy(keyring)
            except (OSError, TypeError, ValueError, json.JSONDecodeError) as exc:
                policy = None
                errors.append(f"invalid keyring: {exc}")
            if policy is not None:
                sig = data.get("signature")
                if not isinstance(sig, dict):
                    errors.append("lockfile is missing Ed25519 signature required by keyring")
                else:
                    pub = sig.get("public_key_hex")
                    key_by_hex = {k["public_key_hex"]: k for k in policy["keys"]}
                    if not isinstance(pub, str) or pub not in key_by_hex:
                        errors.append("lockfile signer key is not in trusted keyring")
                    elif key_by_hex[pub].get("revoked"):
                        errors.append(f"lockfile signer key {pub[:12]} has been revoked")
                    else:
                        msg = canonical(core).encode("utf-8")
                        if not signing.verify(msg, sig.get("signature_hex"), [pub]):
                            errors.append("lockfile Ed25519 signature verification failed")

    if errors:
        return {
            "status": "TAMPERED",
            "verified": False,
            "entry_count": len(entries) if isinstance(entries, list) else 0,
            "drift_items": [],
            "errors": sorted(errors),
            "lockfile_sha256": actual_sha if isinstance(actual_sha, str) else None,
        }

    assert isinstance(entries, list)
    drift_items: list[dict[str, Any]] = []
    for entry in entries:
        if not isinstance(entry, dict) or not isinstance(entry.get("path"), str):
            drift_items.append({"path": "<unknown>", "kind": "INVALID_ENTRY", "detail": "malformed entry"})
            continue
        rel = entry["path"]
        if any(part == ".." for part in re.split(r"[/\\]", rel)):
            drift_items.append({"path": rel, "kind": "INVALID_ENTRY", "detail": "path traversal in lock entry"})
            continue
        fp = (root_dir / rel).resolve()
        if not fp.is_relative_to(root_dir):
            drift_items.append({"path": rel, "kind": "INVALID_ENTRY", "detail": "locked path escapes base_dir"})
            continue
        if not fp.is_file():
            drift_items.append({"path": rel, "kind": "MISSING_FILE", "detail": "locked file is missing on disk"})
            continue

        raw_bytes = fp.read_bytes()
        live_sha = hashlib.sha256(raw_bytes).hexdigest()
        if live_sha != entry.get("sha256"):
            raw_old = entry.get("contract_summary")
            old_sum: dict[str, Any] = raw_old if isinstance(raw_old, dict) else {}
            new_sum = _summarize_contract(fp, raw_bytes)
            if old_sum.get("kind") == "mcp_tools_schema" and new_sum.get("kind") == "mcp_tools_schema":
                old_tools = set(old_sum.get("tool_names") or [])
                new_tools = set(new_sum.get("tool_names") or [])
                if old_tools != new_tools:
                    drift_items.append(
                        {
                            "path": rel,
                            "kind": "MCP_TOOLS_CHANGED",
                            "detail": f"removed={sorted(old_tools - new_tools)}, added={sorted(new_tools - old_tools)}",
                        }
                    )
                else:
                    drift_items.append(
                        {
                            "path": rel,
                            "kind": "MCP_TOOLS_CHANGED",
                            "detail": "MCP tool schema definition modified",
                        }
                    )
            elif old_sum.get("kind") == "foundry_task_spec" and new_sum.get("kind") == "foundry_task_spec":
                if old_sum.get("labels") != new_sum.get("labels"):
                    drift_items.append(
                        {
                            "path": rel,
                            "kind": "SPEC_LABELS_CHANGED",
                            "detail": f"expected={old_sum.get('labels')}, actual={new_sum.get('labels')}",
                        }
                    )
                elif old_sum.get("thresholds") != new_sum.get("thresholds"):
                    drift_items.append(
                        {
                            "path": rel,
                            "kind": "SPEC_THRESHOLDS_CHANGED",
                            "detail": "task spec thresholds modified",
                        }
                    )
                else:
                    drift_items.append(
                        {"path": rel, "kind": "SHA256_DRIFT", "detail": f"expected {entry.get('sha256')}, got {live_sha}"}
                    )
            else:
                drift_items.append(
                    {"path": rel, "kind": "SHA256_DRIFT", "detail": f"expected {entry.get('sha256')}, got {live_sha}"}
                )

    ok = not drift_items
    return {
        "status": "VERIFIED" if ok else "DRIFT_DETECTED",
        "verified": ok,
        "entry_count": len(entries),
        "drift_items": drift_items,
        "errors": [],
        "lockfile_sha256": actual_sha,
    }
