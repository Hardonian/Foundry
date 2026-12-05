"""Air-gapped standalone Foundry verifier for Proofpack v2, bundles, lockfiles, and registry.json.

Uses Python standard library plus optional PyCA `cryptography` (or `hardonian_foundry`
when installed) so air-gapped compliance enclaves can audit artifacts completely offline
even with a single copied Python file.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

_COMPACT_UTC_RE = re.compile(r"^\d{8}T\d{6}Z$")

try:
    from cryptography.exceptions import InvalidSignature
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

    _CRYPTO_AVAILABLE = True
except ImportError:  # pragma: no cover - pure stdlib fallback when cryptography is absent
    InvalidSignature = Exception  # type: ignore[misc,assignment]
    Ed25519PublicKey = None  # type: ignore[misc,assignment]
    _CRYPTO_AVAILABLE = False


def _canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def _sha256_canonical(obj: Any) -> str:
    return hashlib.sha256(_canonical_json(obj).encode("utf-8")).hexdigest()


def _normalize_utc(ts: str) -> str:
    raw = ts.strip()
    if _COMPACT_UTC_RE.fullmatch(raw):
        return raw
    iso_cand = raw[:-1] + "+00:00" if raw.endswith("Z") else raw
    dt = datetime.fromisoformat(iso_cand)
    if dt.tzinfo is None:
        raise ValueError(f"UTC timezone offset required on {ts!r}")
    return dt.astimezone(UTC).strftime("%Y%m%dT%H%M%SZ")


def _standalone_verify_ed25519(msg: bytes, sig_hex: Any, pub_hex: Any) -> bool:
    if not _CRYPTO_AVAILABLE or Ed25519PublicKey is None:
        return False
    if not isinstance(sig_hex, str) or len(sig_hex) != 128 or not isinstance(pub_hex, str) or len(pub_hex) != 64:
        return False
    try:
        Ed25519PublicKey.from_public_bytes(bytes.fromhex(pub_hex)).verify(bytes.fromhex(sig_hex), msg)
        return True
    except (InvalidSignature, ValueError, OSError):
        return False


def _load_revoked_ids(crl_path: str | Path | None) -> set[str]:
    if crl_path is None:
        return set()
    raw = json.loads(Path(crl_path).read_text(encoding="utf-8"))
    if isinstance(raw, list):
        items = raw
    elif isinstance(raw, dict):
        items = raw.get("revoked_key_ids") or raw.get("revoked") or raw.get("revoked_keys") or []
    else:
        raise ValueError("CRL must be a JSON object or list")
    out: set[str] = set()
    for entry in items:
        if isinstance(entry, dict):
            ident = entry.get("key_id") or entry.get("public_key_hex")
        else:
            ident = entry
        if isinstance(ident, str) and ident.strip():
            out.add(ident.strip())
    return out


def verify_proofpack_standalone(
    path: str | Path,
    *,
    keyring_path: str | Path | None = None,
    crl_path: str | Path | None = None,
    expected_head: str | None = None,
    require_promoted: bool = False,
) -> dict[str, Any]:
    """Verify Proofpack v2 offline using hardonian_foundry when available or pure stdlib+cryptography fallback."""
    try:
        from hardonian_foundry.verifier import verify_proofpack_standalone as _pkg_verify

        return _pkg_verify(
            path,
            keyring_path=keyring_path,
            crl_path=crl_path,
            expected_head=expected_head,
            require_promoted=require_promoted,
        )
    except ImportError:
        pass

    pack = json.loads(Path(path).read_text(encoding="utf-8"))
    errors: list[str] = []
    if not isinstance(pack, dict):
        return {"status": "INVALID", "verified": False, "errors": ["proofpack must be a JSON object"]}
    if pack.get("schema_version") != "2.0" or pack.get("proofpack_type") != "hardonian.foundry.proofpack.v2":
        errors.append("invalid proofpack schema_version or proofpack_type")
    if pack.get("review_required") is not True or pack.get("financial_write") is not False or pack.get("executed") is not False:
        errors.append("safety invariant violation")
    core = {k: v for k, v in pack.items() if k not in ("proofpack_sha256", "saved_path")}
    if pack.get("proofpack_sha256") != _sha256_canonical(core):
        errors.append("proofpack_sha256 mismatch")
    if expected_head is not None and pack.get("ledger_head") != expected_head:
        errors.append("expected_head mismatch")
    if require_promoted and (pack.get("promoted") is not True or pack.get("status") != "ALLOWED_REVIEW_REQUIRED"):
        errors.append("proofpack not promoted")

    if crl_path is not None and keyring_path is None:
        errors.append("--crl requires --keyring")

    if keyring_path is not None:
        if not _CRYPTO_AVAILABLE:
            errors.append("install cryptography / hardonian-foundry[signing] to verify Ed25519 keyring signatures")
        else:
            kr_raw = json.loads(Path(keyring_path).read_text(encoding="utf-8"))
            revoked_ids = _load_revoked_ids(crl_path)
            if isinstance(kr_raw, dict):
                revoked_ids.update(x for x in kr_raw.get("revoked_key_ids", []) if isinstance(x, str))
                raw_keys = kr_raw.get("trusted_keys", [])
                req_sigs = int(kr_raw.get("required_signatures", 1))
                req_roles = set(kr_raw.get("required_roles", []))
                req_orgs = set(kr_raw.get("required_orgs", []))
                min_orgs = int(kr_raw.get("min_distinct_orgs", 0))
            elif isinstance(kr_raw, list):
                raw_keys, req_sigs, req_roles, req_orgs, min_orgs = kr_raw, 1, set(), set(), 0
            else:
                raw_keys, req_sigs, req_roles, req_orgs, min_orgs = [], 1, set(), set(), 0
                errors.append("invalid keyring JSON")

            key_meta: dict[str, dict[str, Any]] = {}
            for kitem in raw_keys:
                if isinstance(kitem, str):
                    key_meta[kitem] = {"public_key_hex": kitem, "revoked": kitem in revoked_ids}
                elif isinstance(kitem, dict) and isinstance(kitem.get("public_key_hex"), str):
                    pub = kitem["public_key_hex"]
                    kid = kitem.get("key_id")
                    rev = bool(kitem.get("revoked_at")) or (pub in revoked_ids) or (isinstance(kid, str) and kid in revoked_ids)
                    key_meta[pub] = {**kitem, "revoked": rev}

            receipt = pack.get("cryptographic_receipt")
            if not isinstance(receipt, dict) or not isinstance(receipt.get("signatures"), list) or not receipt["signatures"]:
                errors.append("cryptographic_receipt missing embedded signatures")
            else:
                verified_signers: list[str] = []
                verified_roles: set[str] = set()
                verified_orgs: set[str] = set()
                for sig in receipt["signatures"]:
                    if not isinstance(sig, dict):
                        continue
                    pub = sig.get("public_key_hex")
                    if not isinstance(pub, str) or pub not in key_meta:
                        continue
                    km = key_meta[pub]
                    if km.get("revoked"):
                        errors.append(f"embedded signature key {pub[:12]} has been revoked")
                        continue
                    if km.get("expires_at") is not None:
                        sig_ts = sig.get("created_at")
                        if not isinstance(sig_ts, str) or _normalize_utc(sig_ts) > _normalize_utc(str(km["expires_at"])):
                            errors.append(f"embedded signature key {pub[:12]} expired")
                            continue
                    msg = _canonical_json({
                        "version": sig.get("version", "2"),
                        "run_id": pack.get("run_id"),
                        "signed_head": sig.get("signed_head"),
                        "created_at": sig.get("created_at"),
                        "run_sha256": sig.get("run_sha256"),
                    }).encode("utf-8")
                    if _standalone_verify_ed25519(msg, sig.get("signature_hex"), pub) and pub not in verified_signers:
                        verified_signers.append(pub)
                        if isinstance(km.get("role"), str):
                            verified_roles.add(km["role"])
                        if isinstance(km.get("org"), str):
                            verified_orgs.add(km["org"])
                if len(verified_signers) < req_sigs:
                    errors.append(f"offline signature quorum not met: verified {len(verified_signers)}, required {req_sigs}")
                if req_roles - verified_roles:
                    errors.append("offline signature missing required roles")
                if req_orgs - verified_orgs:
                    errors.append("offline signature missing required orgs")
                if len(verified_orgs) < min_orgs:
                    errors.append("offline signature distinct org quorum not met")

    ok = not errors
    return {
        "status": "VERIFIED" if ok else "INVALID",
        "verified": ok,
        "run_id": pack.get("run_id"),
        "proofpack_sha256": pack.get("proofpack_sha256"),
        "errors": sorted(errors),
        "review_required": True,
    }


def verify_registry_standalone(path: str | Path) -> dict[str, Any]:
    """Verify whole-file SHA-256 integrity of a Foundry registry.json offline."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not isinstance(data.get("models"), list):
        return {"status": "TAMPERED", "verified": False, "errors": ["invalid registry structure"]}
    core = {"schema_version": data.get("schema_version"), "models": data.get("models")}
    expected = _sha256_canonical(core)
    actual = data.get("registry_sha256")
    ok = isinstance(actual, str) and actual == expected
    return {
        "status": "VERIFIED" if ok else "TAMPERED",
        "verified": ok,
        "model_count": len(data["models"]),
        "registry_sha256": actual,
        "errors": [] if ok else ["registry_sha256 mismatch"],
    }


def verify_lockfile_standalone(
    path: str | Path,
    *,
    base_dir: str | Path | None = None,
    keyring_path: str | Path | None = None,
) -> dict[str, Any]:
    """Verify foundry.lock.json using hardonian_foundry when installed or pure stdlib+cryptography fallback."""
    try:
        from hardonian_foundry.verifier import verify_lockfile_standalone as _pkg_lock

        return _pkg_lock(path, base_dir=base_dir, keyring_path=keyring_path)
    except ImportError:
        pass

    lock = json.loads(Path(path).read_text(encoding="utf-8"))
    errors: list[str] = []
    if not isinstance(lock, dict):
        return {"status": "INVALID", "verified": False, "errors": ["lockfile must be a JSON object"]}
    core = {k: v for k, v in lock.items() if k not in ("lockfile_sha256", "signature", "saved_path")}
    if lock.get("lockfile_sha256") != _sha256_canonical(core):
        errors.append("lockfile_sha256 mismatch")

    if keyring_path is not None:
        sig_block = lock.get("signature")
        if not isinstance(sig_block, dict):
            errors.append("lockfile missing signature")
        elif not _CRYPTO_AVAILABLE:
            errors.append("install cryptography to verify lockfile Ed25519 signature")
        else:
            kr_raw = json.loads(Path(keyring_path).read_text(encoding="utf-8"))
            keys_raw = kr_raw.get("trusted_keys", []) if isinstance(kr_raw, dict) else kr_raw
            pubs = {
                k if isinstance(k, str) else k.get("public_key_hex")
                for k in (keys_raw or [])
                if isinstance(k, (str, dict))
            }
            pub = sig_block.get("public_key_hex")
            if pub not in pubs or not _standalone_verify_ed25519(
                _canonical_json(core).encode("utf-8"),
                sig_block.get("signature_hex"),
                pub,
            ):
                errors.append("lockfile Ed25519 signature verification failed")

    if base_dir is not None and isinstance(lock.get("entries"), list):
        root = Path(base_dir).resolve()
        for entry in lock["entries"]:
            if not isinstance(entry, dict) or not isinstance(entry.get("path"), str):
                continue
            target = (root / entry["path"]).resolve()
            if not target.is_relative_to(root) or not target.is_file():
                errors.append(f"locked file missing or invalid: {entry['path']}")
                continue
            actual_sha = hashlib.sha256(target.read_bytes()).hexdigest()
            if actual_sha != entry.get("sha256"):
                errors.append(f"locked file SHA-256 mismatch: {entry['path']}")

    ok = not errors
    return {"status": "VERIFIED" if ok else "TAMPERED", "verified": ok, "errors": sorted(errors)}


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="foundry-verify", description="Air-gapped offline verifier for Foundry artifacts")
    sub = parser.add_subparsers(dest="kind", required=True)

    pp = sub.add_parser("proofpack", help="Verify a Proofpack v2 JSON file offline")
    pp.add_argument("path")
    pp.add_argument("--keyring", default=None)
    pp.add_argument("--crl", default=None)
    pp.add_argument("--expected-head", default=None)
    pp.add_argument("--require-promoted", action="store_true")

    reg = sub.add_parser("registry", help="Verify a registry.json digest offline")
    reg.add_argument("path")

    bnd = sub.add_parser("bundle", help="Verify an exported verification bundle (dir/zip/tar.gz)")
    bnd.add_argument("path")

    lck = sub.add_parser("lockfile", help="Verify a foundry.lock.json file offline")
    lck.add_argument("path")
    lck.add_argument("--base-dir", default=None)
    lck.add_argument("--keyring", default=None)

    args = parser.parse_args(list(argv) if argv is not None else None)
    if args.kind == "proofpack":
        res = verify_proofpack_standalone(
            args.path,
            keyring_path=args.keyring,
            crl_path=args.crl,
            expected_head=args.expected_head,
            require_promoted=args.require_promoted,
        )
    elif args.kind == "registry":
        res = verify_registry_standalone(args.path)
    elif args.kind == "lockfile":
        res = verify_lockfile_standalone(args.path, base_dir=args.base_dir, keyring_path=args.keyring)
    else:
        from hardonian_foundry.refinery import verify_bundle

        res = dict(verify_bundle(args.path))

    print(json.dumps(res, indent=2, sort_keys=True))
    return 0 if res.get("verified") else 2


if __name__ == "__main__":
    sys.exit(main())
