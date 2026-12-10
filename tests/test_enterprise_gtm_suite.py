"""Unit and CLI integration tests for enterprise custody, interoperability, and GTM readiness."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from typing import Any

import hardonian_foundry as hf
from hardonian_foundry import cli, signing


def _sample_proofpack(*, promoted: bool = True) -> dict[str, Any]:
    return {
        "schema_version": "2.0",
        "run_id": "run-enterprise-001",
        "status": "ALLOWED_REVIEW_REQUIRED" if promoted else "BLOCKED",
        "promoted": promoted,
        "ledger_head": "a" * 64,
        "proofpack_sha256": "b" * 64,
        "evaluation_summary": {
            "task_id": "risk-triage-gate",
            "f1": 0.9625,
            "critical_false_negative_rate": 0.0,
        },
        "review_required": True,
        "financial_write": False,
        "executed": False,
    }


class _FakeCloudKmsClient:
    def __init__(self, key_path: Path, *, return_hex: bool = False, corrupt: bool = False) -> None:
        self._key_path = key_path
        self._pub = signing.public_key_hex(key_path)
        self._return_hex = return_hex
        self._corrupt = corrupt

    def public_key_hex(self) -> str:
        return self._pub

    def sign_digest(self, payload: bytes) -> bytes | str:
        sig_hex = signing.sign(payload, self._key_path)
        if self._corrupt:
            sig_hex = ("0" if sig_hex[0] != "0" else "1") + sig_hex[1:]
        return sig_hex if self._return_hex else bytes.fromhex(sig_hex)


class EnterpriseGtmSuiteTests(unittest.TestCase):
    def test_cloud_kms_signer_provider_bytes_hex_and_fail_closed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            key_path = Path(tmp) / "kms.pem"
            signing.generate_keypair(key_path)
            payload = b"foundry-kms-test-payload"

            bytes_provider = hf.CloudKmsSignerProvider(
                client=_FakeCloudKmsClient(key_path, return_hex=False),
                provider_name="aws-kms-ed25519",
            )
            self.assertEqual(bytes_provider.backend_name(), "aws-kms-ed25519")
            sig_hex = bytes_provider.sign(payload)
            self.assertTrue(signing.verify(payload, sig_hex, [bytes_provider.public_key_hex()]))

            hex_provider = hf.CloudKmsSignerProvider(
                client=_FakeCloudKmsClient(key_path, return_hex=True),
                provider_name="gcp-kms-ed25519",
            )
            sig_hex_2 = hex_provider.sign(payload)
            self.assertTrue(signing.verify(payload, sig_hex_2, [hex_provider.public_key_hex()]))

            bad_provider = hf.CloudKmsSignerProvider(
                client=_FakeCloudKmsClient(key_path, corrupt=True),
            )
            with self.assertRaises(ValueError):
                bad_provider.sign(payload)

            with self.assertRaises(TypeError):
                hf.CloudKmsSignerProvider(client="not-a-client")  # type: ignore[arg-type]

    def test_http_webhook_anchor_sink_https_and_transport(self) -> None:
        with self.assertRaises(ValueError):
            hf.HttpWebhookAnchorSink("http://insecure.example.com/hook")

        captured: dict[str, Any] = {}

        def _fake_transport(url: str, body: bytes, headers: dict[str, str], timeout: float) -> dict[str, Any]:
            captured["url"] = url
            captured["body"] = json.loads(body.decode("utf-8"))
            captured["headers"] = headers
            captured["timeout"] = timeout
            return {"accepted": True, "event_id": "evt-42"}

        sink = hf.HttpWebhookAnchorSink(
            "https://siem.example.internal/foundry/anchor",
            transport=_fake_transport,
            timeout=3.5,
            headers={"X-Foundry-Env": "prod"},
        )
        record = {
            "schema_version": "1.0",
            "run_id": "run-enterprise-001",
            "ledger_head": "a" * 64,
            "entry_count": 3,
            "anchored_at": "2026-12-09T00:00:00Z",
        }
        receipt = sink.publish_anchor(record)  # type: ignore[arg-type]
        self.assertEqual(receipt["backend"], "https_webhook")
        self.assertEqual(receipt["webhook_receipt"]["event_id"], "evt-42")
        self.assertEqual(captured["headers"]["X-Foundry-Env"], "prod")
        self.assertEqual(captured["timeout"], 3.5)

    def test_dsse_envelope_sign_verify_tamper_and_revocation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            key_path = Path(tmp) / "release.pem"
            signing.generate_keypair(key_path)
            pub = signing.public_key_hex(key_path)
            keyring = {
                "schema_version": "1.0",
                "trusted_keys": [{"key_id": "org-release-1", "public_key_hex": pub, "role": "release"}],
            }

            pack = _sample_proofpack(promoted=True)
            env = hf.create_dsse_envelope(
                pack,
                private_key_path=key_path,
                keyid="org-release-1",
                rekor_log_id="rekor-log-001",
            )
            self.assertEqual(env["payloadType"], "application/vnd.hardonian.foundry.proofpack+json")
            self.assertEqual(env["rekor"]["log_id"], "rekor-log-001")

            verified = hf.verify_dsse_envelope(env, keyring=keyring)
            self.assertTrue(verified["verified"])
            self.assertEqual(verified["status"], "VERIFIED")
            self.assertEqual(verified["verified_key_ids"], ["org-release-1"])

            tampered = dict(env)
            tampered["payload"] = "eyJ0YW1wZXJlZCI6dHJ1ZX0="
            tampered_res = hf.verify_dsse_envelope(tampered, keyring=keyring)
            self.assertFalse(tampered_res["verified"])
            self.assertEqual(tampered_res["status"], "INVALID")

            revoked_keyring = {
                "schema_version": "1.0",
                "trusted_keys": [
                    {
                        "key_id": "org-release-1",
                        "public_key_hex": pub,
                        "revoked_at": "2026-12-09T00:00:00Z",
                    }
                ],
            }
            revoked_res = hf.verify_dsse_envelope(env, keyring=revoked_keyring)
            self.assertFalse(revoked_res["verified"])
            self.assertTrue(any("revoked" in err for err in revoked_res["errors"]))

    def test_ml_bom_otel_and_pr_comment_exports_and_schema(self) -> None:
        pack = _sample_proofpack(promoted=True)
        lockfile = {"artifacts": {"spec.json": {"sha256": "c" * 64}}}
        weights_info = {"path": "model-q4_k_m.gguf", "sha256": "d" * 64, "format": "gguf"}

        bom = hf.export_ml_bom(
            pack,
            model_id="hardonian/risk-triage-v2",
            base_model="Qwen/Qwen3-4B",
            license_id="Apache-2.0",
            lockfile=lockfile,
            weights_inspection=weights_info,
        )
        self.assertEqual(bom["bomFormat"], "CycloneDX")
        self.assertEqual(bom["specVersion"], "1.5")
        props = {p["name"]: p["value"] for p in bom["metadata"]["component"]["properties"]}
        self.assertEqual(props["foundry:review_required"], "true")
        self.assertEqual(props["foundry:financial_write"], "false")
        self.assertEqual(props["foundry:executed"], "false")
        self.assertEqual(props["foundry:promoted"], "true")
        self.assertEqual(len(bom["components"]), 3)

        self.assertIn("ml-bom", hf.list_schemas())
        schema = hf.get_schema("ml-bom")
        self.assertEqual(schema["properties"]["bomFormat"]["const"], "CycloneDX")

        otel = hf.export_otel_spans(pack, service_name="foundry-ci")
        span = otel["resourceSpans"][0]["scopeSpans"][0]["spans"][0]
        self.assertEqual(span["name"], "foundry.governance_gate")
        self.assertEqual(span["status"]["code"], 1)
        attr_map = {a["key"]: a["value"] for a in span["attributes"]}
        self.assertEqual(attr_map["foundry.promoted"]["boolValue"], True)
        self.assertEqual(attr_map["foundry.review_required"]["boolValue"], True)

        pr_md = hf.render_pr_comment(pack)
        self.assertIn("PASS (PROMOTED)", pr_md)
        self.assertIn("`review_required=true`, `financial_write=false`, `executed=false`", pr_md)
        self.assertIn("foundry-verify proofpack proofpack.json --require-promoted", pr_md)

        blocked_md = hf.render_pr_comment(_sample_proofpack(promoted=False))
        self.assertIn("BLOCKED (BLOCKED)", blocked_md)

    def test_cli_interop_ml_bom_otel_pr_comment_and_docs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            pack_p = tmp_p / "proofpack.json"
            bom_p = tmp_p / "bom.cdx.json"
            otel_p = tmp_p / "otel.json"
            pr_p = tmp_p / "pr.md"
            pack_p.write_text(json.dumps(_sample_proofpack(promoted=True)), encoding="utf-8")

            rc_bom = cli.main([
                "interop",
                "ml-bom",
                str(pack_p),
                "--model-id",
                "org/triage",
                "--base-model",
                "Qwen/Qwen3-4B",
                "--out",
                str(bom_p),
            ])
            self.assertEqual(rc_bom, 0)
            self.assertEqual(json.loads(bom_p.read_text(encoding="utf-8"))["specVersion"], "1.5")

            rc_otel = cli.main([
                "interop",
                "otel",
                str(pack_p),
                "--service-name",
                "foundry-gate",
                "--out",
                str(otel_p),
            ])
            self.assertEqual(rc_otel, 0)
            self.assertIn("resourceSpans", json.loads(otel_p.read_text(encoding="utf-8")))

            rc_pr = cli.main([
                "interop",
                "pr-comment",
                str(pack_p),
                "--out",
                str(pr_p),
            ])
            self.assertEqual(rc_pr, 0)
            self.assertIn("PASS (PROMOTED)", pr_p.read_text(encoding="utf-8"))

        repo_root = Path(__file__).resolve().parents[1]
        self.assertTrue((repo_root / "docs" / "enterprise-guide.md").is_file())
        self.assertIn("docs/enterprise-guide.md", (repo_root / "README.md").read_text(encoding="utf-8"))
