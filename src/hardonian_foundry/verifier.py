"""Air-gapped verifier package module (`foundry-verify` console script)."""
from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from .canonical import canonical, digest
from .lockfile import verify_lockfile
from .proofpack import verify_proofpack
from .refinery_runs import verify_bundle


def verify_proofpack_standalone(
    path: str | Path,
    *,
    keyring_path: str | Path | None = None,
    crl_path: str | Path | None = None,
    expected_head: str | None = None,
    require_promoted: bool = False,
) -> dict[str, Any]:
    """Verify a Proofpack v2 JSON file offline with optional keyring, CRL, and anchor head."""
    return verify_proofpack(
        path,
        require_promoted=require_promoted,
        keyring=keyring_path,
        crl=crl_path,
        expected_head=expected_head,
    )


def verify_registry_standalone(path: str | Path) -> dict[str, Any]:
    """Verify whole-file SHA-256 integrity of a Foundry registry.json offline."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not isinstance(data.get("models"), list):
        return {"status": "TAMPERED", "verified": False, "errors": ["invalid registry structure"], "review_required": True}
    core = {"schema_version": data.get("schema_version"), "models": data.get("models")}
    expected = digest(core)
    actual = data.get("registry_sha256")
    ok = isinstance(actual, str) and actual == expected
    return {
        "status": "VERIFIED" if ok else "TAMPERED",
        "verified": ok,
        "model_count": len(data["models"]),
        "registry_sha256": actual,
        "errors": [] if ok else ["registry_sha256 mismatch"],
        "review_required": True,
    }


def verify_lockfile_standalone(
    path: str | Path,
    *,
    base_dir: str | Path | None = None,
    keyring_path: str | Path | None = None,
) -> dict[str, Any]:
    """Verify foundry.lock.json digests, signature, and live file drift offline."""
    keyring_obj: Any = None
    if keyring_path is not None:
        keyring_obj = json.loads(Path(keyring_path).read_text(encoding="utf-8"))
    return verify_lockfile(path, base_dir=base_dir, keyring=keyring_obj)


def _canonical_dump(obj: Any) -> str:
    return json.dumps(json.loads(canonical(obj)), indent=2, sort_keys=True)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for `foundry-verify`."""
    parser = argparse.ArgumentParser(
        prog="foundry-verify",
        description="Air-gapped offline verifier for Hardonian Foundry Proofpack v2, registry, bundles, and lockfiles",
    )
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
        res = verify_lockfile_standalone(
            args.path,
            base_dir=args.base_dir,
            keyring_path=args.keyring,
        )
    else:
        res = dict(verify_bundle(args.path))

    print(_canonical_dump(res))
    return 0 if res.get("verified") else 2


if __name__ == "__main__":
    sys.exit(main())
