"""Reference enterprise trust SPI adapters (KMS subprocess signer, RFC 3161 TSA, Object Lock, signed consent)."""
from __future__ import annotations

import base64
import binascii
import hashlib
import json
import os
import re
import subprocess  # nosec B404 - shell=False with validated argv only
import urllib.request
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from . import signing
from .canonical import canonical, digest
from .refinery_attestation import parse_keyring
from .types import AnchorRecord

_SHELL_META = re.compile(r"[;&|`$><\r\n\x00]")


class SubprocessKmsSignerProvider:
    """Fail-closed SignerProvider invoking an external KMS/HSM CLI helper via shell=False."""

    def __init__(
        self,
        *,
        public_key_hex: str,
        command: Sequence[str],
        provider_name: str = "subprocess_kms",
        timeout: float = 10.0,
    ) -> None:
        if not isinstance(public_key_hex, str) or not signing.HEX64.fullmatch(public_key_hex):
            raise ValueError("public_key_hex must be a 64-char lowercase ed25519 hex string")
        if isinstance(command, (str, bytes)) or not isinstance(command, Sequence) or not command:
            raise ValueError("command must be a non-empty sequence of argv strings")
        argv: list[str] = []
        for idx, token in enumerate(command):
            if not isinstance(token, str) or not token or _SHELL_META.search(token):
                raise ValueError(f"unsafe command token at index {idx}")
            argv.append(token)
        if not isinstance(provider_name, str) or not provider_name.strip() or len(provider_name) > 64:
            raise ValueError("provider_name must be a clean string <= 64 chars")
        if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or timeout <= 0:
            raise ValueError("timeout must be > 0")

        self._public_key_hex = public_key_hex
        self._command = tuple(argv)
        self._provider_name = provider_name.strip()
        self._timeout = float(timeout)

    def public_key_hex(self) -> str:
        return self._public_key_hex

    def backend_name(self) -> str:
        return self._provider_name

    def sign(self, message_bytes: bytes) -> str:
        if not signing.backend_available():
            raise signing.SigningUnavailable("signing backend unavailable")
        payload_hex = message_bytes.hex()
        proc = subprocess.run(  # nosec B603 - validated non-shell argv sequence
            list(self._command),
            input=payload_hex,
            capture_output=True,
            text=True,
            timeout=self._timeout,
            check=False,
        )
        if proc.returncode != 0:
            raise ValueError(f"external KMS signer command failed (exit {proc.returncode}): {proc.stderr.strip()}")
        sig_hex = proc.stdout.strip().splitlines()[-1].strip() if proc.stdout.strip() else ""
        if not signing.verify(message_bytes, sig_hex, [self._public_key_hex]):
            raise ValueError("subprocess KMS signer returned invalid or unverifiable Ed25519 signature")
        return sig_hex


class Rfc3161TsaAnchorSink:
    """AnchorSink submitting canonical head imprints to an RFC 3161 TSA (or injectable transport)."""

    def __init__(
        self,
        tsa_url: str,
        *,
        transport: Callable[[str, bytes, float], dict[str, Any]] | None = None,
        timeout: float = 5.0,
    ) -> None:
        if not isinstance(tsa_url, str) or not tsa_url.startswith("https://"):
            raise ValueError("tsa_url must be an https:// URL")
        if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or timeout <= 0:
            raise ValueError("timeout must be > 0")
        self._tsa_url = tsa_url
        self._transport = transport
        self._timeout = float(timeout)

    def _default_transport(self, url: str, payload: bytes, timeout: float) -> dict[str, Any]:
        req = urllib.request.Request(
            url,
            data=payload,
            method="POST",
            headers={"Content-Type": "application/timestamp-query", "Accept": "application/json"},
        )
        # HTTPS enforced by constructor; timeout bounded.
        with urllib.request.urlopen(req, timeout=timeout) as resp:  # nosec B310
            raw = resp.read(65536).decode("utf-8")
        return dict(json.loads(raw))

    def publish(self, anchor: AnchorRecord) -> dict[str, Any]:
        head = anchor.get("head")
        if not isinstance(head, str) or not signing.HEX64.fullmatch(head):
            raise ValueError("anchor head must be a 64-char lowercase hex string")
        request_envelope = {
            "protocol": "rfc3161-sha256-json",
            "hash_algorithm": "sha256",
            "message_imprint": head,
            "run_id": anchor.get("run_id"),
            "count": anchor.get("count"),
        }
        body = canonical(request_envelope).encode("utf-8")
        fn = self._transport if self._transport is not None else self._default_transport
        reply = fn(self._tsa_url, body, self._timeout)
        if not isinstance(reply, dict) or reply.get("message_imprint") != head:
            raise ValueError("RFC 3161 TSA receipt message_imprint mismatch")
        token_sha256 = reply.get("token_sha256") or digest(reply)
        if not isinstance(token_sha256, str) or not signing.HEX64.fullmatch(token_sha256):
            raise ValueError("RFC 3161 TSA receipt token_sha256 must be 64-char hex")
        return {
            "sink_type": "rfc3161_tsa",
            "immutable": True,
            "tsa_url": self._tsa_url,
            "head": head,
            "count": anchor.get("count"),
            "gen_time": reply.get("gen_time"),
            "serial_number": reply.get("serial_number"),
            "token_sha256": token_sha256,
            "receipt_sha256": digest(dict(anchor)),
        }


@runtime_checkable
class ObjectLockClient(Protocol):
    """Minimal protocol for S3/GCS Object Lock WORM storage clients."""

    def head_object(self, *, bucket: str, key: str) -> dict[str, Any] | None:
        ...

    def put_object(
        self,
        *,
        bucket: str,
        key: str,
        body: bytes,
        object_lock_mode: str,
        retain_until_date: str,
    ) -> dict[str, Any]:
        ...


class ObjectLockAnchorSink:
    """AnchorSink writing COMPLIANCE-locked anchor objects via an ObjectLockClient."""

    def __init__(
        self,
        *,
        bucket: str,
        client: ObjectLockClient,
        prefix: str = "foundry-anchors",
        retention_days: int = 365,
    ) -> None:
        if not isinstance(bucket, str) or not bucket.strip():
            raise ValueError("bucket must be a non-empty string")
        if not isinstance(client, ObjectLockClient):
            raise TypeError("client must satisfy ObjectLockClient protocol")
        if isinstance(retention_days, bool) or not isinstance(retention_days, int) or retention_days < 1:
            raise ValueError("retention_days must be an integer >= 1")
        self._bucket = bucket.strip()
        self._prefix = prefix.strip("/")
        self._client = client
        self._retention_days = retention_days

    def publish(self, anchor: AnchorRecord) -> dict[str, Any]:
        head = anchor.get("head")
        if not isinstance(head, str) or not signing.HEX64.fullmatch(head):
            raise ValueError("anchor head must be a 64-char lowercase hex string")
        key = f"{self._prefix}/anchor-{head}.json" if self._prefix else f"anchor-{head}.json"
        payload = dict(anchor)
        receipt_sha256 = digest(payload)

        existing = self._client.head_object(bucket=self._bucket, key=key)
        if existing is not None:
            existing_sha = existing.get("receipt_sha256")
            if existing_sha != receipt_sha256:
                raise ValueError("ObjectLock WORM immutability violation: conflicting anchor exists for head")
            return {
                "sink_type": "object_lock",
                "immutable": True,
                "bucket": self._bucket,
                "key": key,
                "object_lock_mode": "COMPLIANCE",
                "head": head,
                "receipt_sha256": receipt_sha256,
            }

        retain_until = datetime.fromtimestamp(
            datetime.now(UTC).timestamp() + (self._retention_days * 86400),
            tz=UTC,
        ).strftime("%Y-%m-%dT%H:%M:%SZ")
        put_res = self._client.put_object(
            bucket=self._bucket,
            key=key,
            body=canonical(payload).encode("utf-8"),
            object_lock_mode="COMPLIANCE",
            retain_until_date=retain_until,
        )
        return {
            "sink_type": "object_lock",
            "immutable": True,
            "bucket": self._bucket,
            "key": key,
            "object_lock_mode": "COMPLIANCE",
            "retain_until_date": retain_until,
            "etag": put_res.get("etag"),
            "head": head,
            "receipt_sha256": receipt_sha256,
        }


def create_consent_receipt(
    attestation: dict[str, Any],
    *,
    private_key_path: str | os.PathLike[str] | None = None,
    signer: signing.SignerProvider | None = None,
) -> dict[str, Any]:
    """Sign a governance_attestation payload with Ed25519 for consented_pilot / redacted_eval runs."""
    if not isinstance(attestation, dict):
        raise TypeError("attestation must be a dict")
    if signer is not None and not isinstance(signer, signing.SignerProvider):
        raise TypeError("signer must satisfy SignerProvider protocol")
    if signer is None and private_key_path is None:
        raise ValueError("either private_key_path or signer must be provided")
    if not signing.backend_available():
        raise signing.SigningUnavailable("signing backend unavailable")

    signed_at = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    core = {
        "schema_version": "1.0",
        "receipt_type": "hardonian.foundry.consent_receipt.v1",
        "signed_at": signed_at,
        "attestation": attestation,
    }
    msg = canonical(core).encode("utf-8")
    if signer is not None:
        pub = signer.public_key_hex()
        sig_hex = signer.sign(msg)
        backend = signer.backend_name()
    else:
        assert private_key_path is not None
        pub = signing.public_key_hex(private_key_path)
        sig_hex = signing.sign(msg, private_key_path)
        backend = signing.SIGNING_BACKEND or "cryptography"

    return {
        **core,
        "public_key_hex": pub,
        "signature_hex": sig_hex,
        "signing_backend": backend,
        "receipt_sha256": digest(core),
    }


def verify_consent_receipt(receipt: dict[str, Any], *, keyring: Any) -> dict[str, Any]:
    """Verify an Ed25519-signed governance_attestation consent receipt against a trusted keyring."""
    if not isinstance(receipt, dict):
        raise TypeError("receipt must be a dict")
    if not signing.backend_available():
        return {"verified": False, "status": "UNAVAILABLE", "errors": ["signing backend unavailable"]}

    if isinstance(keyring, (str, Path)):
        raw_kr = json.loads(Path(keyring).read_text(encoding="utf-8"))
        policy = parse_keyring(raw_kr)
    else:
        policy = parse_keyring(keyring)

    errors: list[str] = []
    if receipt.get("receipt_type") != "hardonian.foundry.consent_receipt.v1":
        errors.append("invalid receipt_type")
    if not isinstance(receipt.get("attestation"), dict):
        errors.append("missing attestation object")

    core = {
        "schema_version": receipt.get("schema_version"),
        "receipt_type": receipt.get("receipt_type"),
        "signed_at": receipt.get("signed_at"),
        "attestation": receipt.get("attestation"),
    }
    if receipt.get("receipt_sha256") != digest(core):
        errors.append("receipt_sha256 mismatch")

    pub = receipt.get("public_key_hex")
    key_by_hex = {k["public_key_hex"]: k for k in policy["keys"]}
    if not isinstance(pub, str) or pub not in key_by_hex:
        errors.append("signer public_key_hex not in trusted keyring")
    elif key_by_hex[pub].get("revoked"):
        errors.append("signer key has been revoked")
    else:
        msg = canonical(core).encode("utf-8")
        if not signing.verify(msg, receipt.get("signature_hex"), [pub]):
            errors.append("Ed25519 signature verification failed")

    ok = not errors
    return {
        "verified": ok,
        "status": "VERIFIED" if ok else "INVALID",
        "signer_public_key_hex": pub if isinstance(pub, str) else None,
        "receipt_sha256": receipt.get("receipt_sha256"),
        "errors": sorted(errors),
    }


@runtime_checkable
class CloudKmsClient(Protocol):
    """Minimal Protocol for AWS/GCP/Azure KMS or PKCS#11 HSM Ed25519 signing clients."""

    def public_key_hex(self) -> str: ...
    def sign_digest(self, payload: bytes) -> bytes | str: ...


class CloudKmsSignerProvider:
    """SignerProvider delegating Ed25519 signing to an injectable Cloud KMS / HSM client."""

    def __init__(
        self,
        *,
        client: CloudKmsClient,
        provider_name: str = "cloud_kms",
    ) -> None:
        if not isinstance(client, CloudKmsClient):
            raise TypeError("client must implement CloudKmsClient (public_key_hex, sign_digest)")
        if not isinstance(provider_name, str) or not provider_name.strip() or len(provider_name) > 64:
            raise ValueError("provider_name must be a clean string <= 64 chars")
        pub = client.public_key_hex()
        if not isinstance(pub, str) or not signing.HEX64.fullmatch(pub):
            raise ValueError("CloudKmsClient.public_key_hex() must return 64-char lowercase hex")
        self._client = client
        self._pub = pub
        self._provider_name = provider_name.strip()

    def public_key_hex(self) -> str:
        return self._pub

    def backend_name(self) -> str:
        return self._provider_name

    def sign(self, message_bytes: bytes) -> str:
        raw_sig = self._client.sign_digest(bytes(message_bytes))
        if isinstance(raw_sig, (bytes, bytearray)):
            if len(raw_sig) != 64:
                raise ValueError("CloudKmsClient.sign_digest() bytes must be 64-byte Ed25519 signature")
            sig_hex = bytes(raw_sig).hex()
        elif isinstance(raw_sig, str):
            sig_hex = raw_sig.strip().lower()
        else:
            raise ValueError("CloudKmsClient.sign_digest() must return bytes or hex string")
        if len(sig_hex) != 128:
            raise ValueError("CloudKmsClient returned invalid Ed25519 signature length")
        if not signing.verify(bytes(message_bytes), sig_hex, [self._pub]):
            raise ValueError("CloudKmsClient returned invalid Ed25519 signature for public key")
        return sig_hex


class HttpWebhookAnchorSink:
    """HTTPS-only fail-closed AnchorSink for SIEM / Splunk / Datadog / transparency webhooks."""

    def __init__(
        self,
        webhook_url: str,
        *,
        transport: Callable[[str, bytes, dict[str, str], float], dict[str, Any]] | None = None,
        timeout: float = 5.0,
        headers: dict[str, str] | None = None,
    ) -> None:
        if not isinstance(webhook_url, str) or not webhook_url.startswith("https://"):
            raise ValueError("webhook_url must use https://")
        if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or timeout <= 0:
            raise ValueError("timeout must be > 0")
        self._url = webhook_url
        self._transport = transport
        self._timeout = float(timeout)
        self._headers = dict(headers) if headers else {}

    def publish_anchor(self, payload: AnchorRecord) -> dict[str, Any]:
        body = canonical(dict(payload)).encode("utf-8")
        req_headers = {"Content-Type": "application/json", **self._headers}
        if self._transport is not None:
            resp = self._transport(self._url, body, req_headers, self._timeout)
        else:  # pragma: no cover - live network path
            req = urllib.request.Request(self._url, data=body, headers=req_headers, method="POST")
            with urllib.request.urlopen(req, timeout=self._timeout) as response:  # nosec B310 - https:// validated
                raw = response.read().decode("utf-8", errors="replace")
                resp = json.loads(raw) if raw.strip() else {"status_code": response.status}
        if not isinstance(resp, dict):
            raise ValueError("Webhook anchor transport must return a JSON object")
        return {
            "backend": "https_webhook",
            "location": self._url,
            "payload_sha256": digest(dict(payload)),
            "webhook_receipt": resp,
        }


def _dsse_pae(payload_type: str, payload_bytes: bytes) -> bytes:
    pt_bytes = payload_type.encode("utf-8")
    header = f"DSSEv1 {len(pt_bytes)} ".encode("ascii") + pt_bytes + f" {len(payload_bytes)} ".encode("ascii")
    return header + payload_bytes


def create_dsse_envelope(
    payload: dict[str, Any] | bytes,
    *,
    payload_type: str = "application/vnd.hardonian.foundry.proofpack+json",
    private_key_path: Path | None = None,
    signer: signing.SignerProvider | None = None,
    keyid: str | None = None,
    rekor_log_id: str | None = None,
) -> dict[str, Any]:
    """Wrap a Foundry Proofpack or attestation payload in a Sigstore/in-toto DSSEv1 envelope."""
    if not isinstance(payload_type, str) or not payload_type.strip():
        raise ValueError("payload_type must be a non-empty string")
    raw_bytes = bytes(payload) if isinstance(payload, (bytes, bytearray)) else canonical(payload).encode("utf-8")
    pae = _dsse_pae(payload_type, raw_bytes)

    if signer is not None:
        if not isinstance(signer, signing.SignerProvider):
            raise TypeError("signer must implement SignerProvider")
        pub_hex = signer.public_key_hex()
        sig_hex = signer.sign(pae)
    elif private_key_path is not None:
        pub_hex = signing.load_public_key_hex(private_key_path)
        sig_hex = signing.sign(pae, private_key_path)
    else:
        raise ValueError("Either signer or private_key_path must be provided")

    sig_b64 = base64.b64encode(bytes.fromhex(sig_hex)).decode("ascii")
    effective_keyid = keyid if isinstance(keyid, str) and keyid.strip() else pub_hex[:16]
    envelope: dict[str, Any] = {
        "payloadType": payload_type,
        "payload": base64.b64encode(raw_bytes).decode("ascii"),
        "signatures": [
            {
                "keyid": effective_keyid,
                "public_key_hex": pub_hex,
                "algorithm": "ed25519",
                "sig": sig_b64,
                "sig_hex": sig_hex,
            }
        ],
    }
    if isinstance(rekor_log_id, str) and rekor_log_id.strip():
        envelope["rekor"] = {
            "log_id": rekor_log_id.strip(),
            "integrated_time": datetime.now(UTC).isoformat(),
        }
    return envelope


def verify_dsse_envelope(
    envelope: dict[str, Any],
    *,
    keyring: dict[str, Any],
) -> dict[str, Any]:
    """Fail-closed offline verification of a DSSEv1 envelope against a trusted Foundry keyring."""
    errors: list[str] = []
    if not isinstance(envelope, dict):
        return {
            "verified": False,
            "status": "INVALID",
            "payload_type": None,
            "payload_sha256": None,
            "verified_key_ids": [],
            "errors": ["envelope must be a dict"],
        }

    payload_type = envelope.get("payloadType")
    payload_b64 = envelope.get("payload")
    sigs = envelope.get("signatures")
    if not isinstance(payload_type, str) or not payload_type.strip():
        errors.append("missing or invalid payloadType")
    if not isinstance(payload_b64, str) or not payload_b64:
        errors.append("missing or invalid base64 payload")
    if not isinstance(sigs, list) or not sigs:
        errors.append("DSSE envelope has no signatures")

    raw_bytes = b""
    if isinstance(payload_b64, str) and payload_b64:
        try:
            raw_bytes = base64.b64decode(payload_b64.encode("ascii"), validate=True)
        except (ValueError, binascii.Error, UnicodeEncodeError):
            errors.append("payload is not valid base64")

    policy = parse_keyring(keyring)
    key_by_hex = {k["public_key_hex"]: k for k in policy["keys"]}
    key_by_id = {k["key_id"]: k for k in policy["keys"]}
    verified_key_ids: list[str] = []

    if not errors and isinstance(payload_type, str) and isinstance(sigs, list):
        pae = _dsse_pae(payload_type, raw_bytes)
        for idx, entry in enumerate(sigs):
            if not isinstance(entry, dict):
                errors.append(f"signature entry {idx} must be a dict")
                continue
            pub_raw = entry.get("public_key_hex")
            kid_raw = entry.get("keyid")
            key_meta = (
                key_by_hex.get(pub_raw)
                if isinstance(pub_raw, str)
                else (key_by_id.get(kid_raw) if isinstance(kid_raw, str) else None)
            )
            if key_meta is None:
                errors.append(f"signature {idx} signer not in trusted keyring")
                continue
            if key_meta.get("revoked"):
                errors.append(f"signature {idx} key {key_meta['key_id']} is revoked")
                continue

            sig_hex = entry.get("sig_hex")
            if not isinstance(sig_hex, str) and isinstance(entry.get("sig"), str):
                try:
                    sig_hex = base64.b64decode(entry["sig"].encode("ascii"), validate=True).hex()
                except (ValueError, binascii.Error, UnicodeEncodeError):
                    sig_hex = ""
            if not isinstance(sig_hex, str) or not signing.verify(pae, sig_hex, [key_meta["public_key_hex"]]):
                errors.append(f"signature {idx} Ed25519 verification failed")
                continue
            verified_key_ids.append(str(key_meta["key_id"]))

    ok = not errors and len(verified_key_ids) > 0
    return {
        "verified": ok,
        "status": "VERIFIED" if ok else "INVALID",
        "payload_type": payload_type if isinstance(payload_type, str) else None,
        "payload_sha256": hashlib.sha256(raw_bytes).hexdigest() if raw_bytes else None,
        "verified_key_ids": sorted(set(verified_key_ids)),
        "errors": sorted(errors),
    }
