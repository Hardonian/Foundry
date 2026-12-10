# Enterprise GTM & Interoperability Guide

Hardonian Foundry (`hardonian-foundry`) is a zero-dependency, offline-first governance and cryptographic evidence layer for AI model promotion. This guide covers enterprise rollout, hardware/cloud custody adapters, CI/CD observability, and compliance mapping.

## 5-Minute Enterprise Rollout

1. **Install & Verify Toolchain**

   ```sh
   pip install "hardonian-foundry[signing]"
   hfoundry doctor --verbose
   ```

2. **Pin Prompts, Specs & MCP Tool Schemas**

   ```sh
   hfoundry lock spec.json prompts/ mcp_tools.json --out foundry.lock.json --key-file org-release.pem
   hfoundry verify-lock --lockfile foundry.lock.json --keyring keyring.json --format sarif
   ```

3. **Run One-Command Signed Pipeline (`hfoundry ship`)**

   ```sh
   hfoundry ship \
     --task-spec spec.json \
     --baseline-predictions baseline.jsonl \
     --model-predictions model.jsonl \
     --manifest manifest.json \
     --key-file org-release.pem \
     --keyring keyring.json \
     --worm-dir /var/audit/foundry-worm \
     --lockfile foundry.lock.json \
     --proofpack-out proofpack.json \
     --report-out audit.html \
     --report-format html
   ```

   For a regulator-mapped dossier, render the report separately with
   `hfoundry refinery report <run_id> --format html --compliance-profile eu-ai-act`.

4. **Air-Gapped Verification Before Deployment**

   ```sh
   foundry-verify proofpack proofpack.json --keyring keyring.json --crl crl.json --require-promoted
   ```

## Enterprise Custody & Transparency Adapters

Foundry keeps `[project] dependencies = []` empty in `pyproject.toml` by exposing `@runtime_checkable` Protocols and pure-stdlib adapters in `hardonian_foundry.trust_adapters`:

| Adapter / Function | Purpose |
| --- | --- |
| `CloudKmsSignerProvider` + `CloudKmsClient` | Delegates Ed25519 signing to AWS/GCP/Azure KMS or PKCS#11 HSM clients and verifies signatures fail-closed offline |
| `SubprocessKmsSignerProvider` | Executes external KMS/HSM CLI signers with `shell=False` and strict token validation |
| `create_dsse_envelope` / `verify_dsse_envelope` | Wraps Proofpack v2 or attestation JSON in Sigstore/in-toto DSSEv1 PAE envelopes with Ed25519 + optional Rekor metadata |
| `HttpWebhookAnchorSink` | HTTPS-only fail-closed `AnchorSink` posting canonical anchor receipts to SIEM, Splunk, or Datadog webhooks |
| `Rfc3161TsaAnchorSink` & `ObjectLockAnchorSink` | Timestamping Authority (RFC 3161) and S3 Object Lock WORM anti-rollback sinks |

## Enterprise Interoperability Exports

Foundry exports signed evaluation evidence directly into standard security, telemetry, and PR review pipelines:

- **CycloneDX 1.5 AI/ML Bill of Materials (`ml-bom`):**

  ```sh
  hfoundry interop ml-bom proofpack.json \
    --model-id org/risk-triage-v2 \
    --base-model Qwen/Qwen3-4B \
    --license-id Apache-2.0 \
    --lockfile foundry.lock.json \
    --out bom.cdx.json
  ```

- **OpenTelemetry OTLP Resource Spans (`otel`):**

  ```sh
  hfoundry interop otel proofpack.json --service-name risk-triage-ci --out otel-spans.json
  ```

- **PR / MR Governance Gate Comment (`pr-comment`):**

  ```sh
  hfoundry interop pr-comment proofpack.json --out pr-comment.md
  ```

## Regulatory & Compliance Matrix

| Framework | Foundry Artifacts & Gates |
| --- | --- |
| **EU AI Act (High-Risk / GPAI)** | `evaluate_compliance_profile("eu-ai-act")`, dataset cards, PII scan SARIF, human-in-the-loop `review_required=true`, CycloneDX ML-BOM |
| **Federal Reserve SR 11-7** | Baseline vs challenger McNemar + bootstrap CI, calibration drift (PSI/TVD), immutable hash-chained ledger, M-of-N keyring quorum |
| **NIST AI RMF 1.0** | `preflight` risk/license gates, critical false-negative shield, trajectory safety evaluation, OTLP telemetry |
| **ISO/IEC 42001** | Signed `Proofpack v2` contracts, CRL revocation (`--crl`), WORM/TSA/webhook external anchoring, HTML audit dossier |

## Deployment Boundary Guarantees

- **Advisory-only:** Every gate and export preserves `review_required=true`, `financial_write=false`, and `executed=false`.
- **Fail-closed:** Missing keys, revoked certificates, ledger head mismatches, or unverified evidence return `BLOCKED` (exit `2`).
- **Offline-first:** Core evaluation, signing verification, ML-BOM, OTLP, SARIF, and `foundry-verify` run without network egress.
