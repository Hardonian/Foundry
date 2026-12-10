# Hardonian Foundry — Long-Term Product Roadmap

Hardonian Foundry is a fail-closed, offline-first refinery and promotion gate for specialized local models. Every release prioritizes **verifiable provenance**, **deterministic evaluation**, and **mandatory human review** over convenience or automation velocity.

---

## Permanent Non-Negotiable Invariants

Every milestone on this roadmap preserves the following invariants without exception:

| Invariant | Contract | Enforcement |
| --- | --- | --- |
| **Fail-Closed Promotion** | Incomplete evidence, broken hash chains, anchor mismatches, revoked keys, or missed quorums never promote. | Exit code `2`, `promoted: false`, `status: "BLOCKED"`. |
| **Mandatory Human Review** | Foundry never auto-deploys, never executes financial writes, and never approves autonomous decisions. | `review_required: true`, `coverage_automatic_decision: 0.0`, `financial_write: false`. |
| **Offline Verification Determinism** | Any third party with a bundle (`export-bundle`) and trusted public keys can verify runs offline. | Canonical JSON + SHA-256 + Ed25519 / standardized signature envelopes. |
| **Zero Silent Fallbacks** | Missing or failing providers never fall back to keyword/regex heuristics. | Explicit `UNDETERMINED` / `UNAVAILABLE` fail-closed records. |
| **Downstream Decoupling** | Foundry does not import settlement engines, financial ledgers, or live routing state (`Settler`, `SAT-Frontier`). | Schema-versioned read-only artifacts and bundles only. |

---

## Roadmap Overview

```mermaid
flowchart LR
    H1["Horizon 1: v1.0.0 (Shipped)\nProductized Suite & Local Registry\n- Public SDK + py.typed + __main__\n- Persistent SHA-256 registry.json\n- compare & JSON/MD audit reports\n- verify-bundle CLI + 3 case studies"]
    H2["Horizon 2: Custody, WORM & SLSA (Shipped)\n- SignerProvider + Subprocess/Callback KMS\n- WORM / RFC 3161 / ObjectLock Anchors\n- SLSA/in-toto + SPDX + Env Attestations"]
    H3["Horizon 3: Agentic & Pilot Governance (Shipped)\n- evaluate_trajectories + MCP suite gates\n- ECE/Brier/slice + abstention AURC\n- scan_dataset_pii + drift series + IRB receipts"]
    H4["Horizon 4: Federated Proofpacks (Shipped)\n- Signed Proofpack v2 + EU/SR11-7/NIST\n- Cross-org keyrings, expiry & CRL\n- Packaged foundry-verify verifier"]

    H1 --> H2 --> H3 --> H4
```

---

## Target Architecture Evolution (v1.x -> v2.0)

```mermaid
flowchart LR
    Run["Refinery Run\n(preflight + task_eval)"] --> Ledger["Tamper-Evident Ledger\n(evidence.jsonl / SQLite WAL)"]
    Ledger --> Reg["Fail-Closed Model Registry\n(registry.json + SHA-256)"]
    Ledger --> Bundle["Verification Bundle\n(dir / zip / tar.gz)"]

    subgraph Pluggable Trust Backends (Horizon 2+)
        KMS["SignerProvider SPI\n(Local Ed25519 / KMS / HSM / Sigstore)"]
        Anchor["AnchorSink SPI\n(anchor.json / RFC 3161 TSA / WORM Log)"]
    end

    KMS -. "Verifiable offline via public keyring" .-> Ledger
    Anchor -. "Anti-rollback head checkpoint" .-> Ledger
    Reg --> Gate["Human-Gated Promotion & Audit Report\n(ALLOWED_REVIEW_REQUIRED | BLOCKED)"]
    Bundle --> AirGap["Offline Auditor / Downstream Interop\n(Read-Only Proofpack)"]
```

---

## Horizon 1 — `v1.0.0`: Productized Suite & Fail-Closed Local Registry (Shipped)

**Goal:** Deliver a complete, cleanly packaged, strictly typed, cross-platform (`Linux`, `macOS`, `Windows`) developer suite with stable Python SDK and CLI interfaces.

- **Packaging & Developer Ergonomics**
  - PEP 561 `py.typed` marker and strict `mypy` type checking across all package modules.
  - Standard `python -m hardonian_foundry` entrypoint alongside the `foundry` console script.
  - Lazy optional dependencies so core verification and CLI tooling import cleanly without `[signing]` (`cryptography`) or `[train]` (`torch`) extras installed.
- **Persistent SHA-256 Model Registry (`registry.py`)**
  - Fail-closed model registration (`register_model`), discovery (`list_models`), lookup (`get_model`), promotion (`registry promote`), and full integrity verification (`verify_registry`).
  - Whole-file `registry_sha256` checksum, atomic temp-file writes, tenant isolation (`TenantContext`), and re-verification against each backing run's immutable ledger snapshot and signature gate.
- **Statistical Model Comparison & Compliance Reporting**
  - `compare_task_predictions` and `foundry refinery compare`: deterministic pairing on frozen test splits with McNemar paired tests, multi-seed bootstrap confidence intervals, and `macro_f1` / `accuracy` deltas.
  - `generate_audit_report` and `foundry refinery report`: deterministic JSON and Markdown human-review audit summaries for governance sign-off.
  - `foundry refinery verify-bundle`: standalone CLI verification for exported `dir`, `zip`, `tar`, and `tar.gz`/`tgz` verification bundles.

---

## Horizon 2 — `v1.1` to `v1.2`: Enterprise Key Custody, Remote Anchoring & Build Attestation

**Goal:** Remove single-operator PEM custody and local filesystem anchoring as production trust bottlenecks while keeping offline bundle verification zero-trust.

### `v1.1` — Pluggable Custody & Transparency Anchoring

1. **`SignerProvider` Service Provider Interface (`signing.py` & `trust_adapters.py`) — Core SPI, Subprocess KMS, Cloud KMS & DSSE Shipped**
   - Shipped `@runtime_checkable class SignerProvider`, `LocalPemSignerProvider`, `CallbackSignerProvider`, `SubprocessKmsSignerProvider` (`shell=False`, offline Ed25519 signature verification), `CloudKmsClient` / `CloudKmsSignerProvider` (injectable AWS/GCP/Azure KMS / PKCS#11 HSM adapter), and `create_dsse_envelope` / `verify_dsse_envelope` (Sigstore/in-toto DSSEv1 PAE) plus `sign_run(..., signer=...)`.
2. **External Anti-Rollback `AnchorSink` Integrations — Core SPI, WORM, RFC 3161 TSA, Object Lock & HTTPS Webhook Shipped**
   - Shipped `@runtime_checkable class AnchorSink`, `WormDirectoryAnchorSink`, `Rfc3161TsaAnchorSink`, `ObjectLockAnchorSink`, `HttpWebhookAnchorSink`, `anchor_run(..., sink=..., worm_dir=...)`, and CLI `foundry refinery anchor --worm-dir <dir>`.

### `v1.2` — Hermetic Execution & Artifact Lineage (Shipped)

1. **Supply-Chain Provenance for Weights & Datasets (`artifact.py`) — Shipped**
   - Shipped `create_build_attestation` and `verify_build_attestation` plus CLI `foundry refinery artifact attest` and `verify-attestation` emitting SHA-256-sealed `https://in-toto.io/Statement/v1` + `https://slsa.dev/provenance/v1` JSON documents binding subject weights and materials.
   - Shipped SPDX identifier & LICENSE SHA-256 metadata recording on `add_artifact` (`--spdx-license`, `--license-file`).
2. **Reproducible Environment Attestations (`refinery_preflight.py`) — Shipped**
   - Shipped `capture_environment_attestation` and `run_preflight(..., lockfiles=..., workspace_dir=...)` (`--lockfile`, `--workspace-dir`) hashing `uv.lock`, `requirements.txt`, `pyproject.toml`, and `foundry.lock.json` alongside Python/platform metadata and determinism env flags (`PYTHONHASHSEED`, `HF_HUB_OFFLINE`, `TRANSFORMERS_OFFLINE`, `CUBLAS_WORKSPACE_CONFIG`).

---

## Horizon 3 — `v1.3` to `v1.5`: Agentic Trajectory Evaluation, Calibration Drift & Pilot Governance (Shipped)

**Goal:** Expand Foundry from single-turn classification specs to multi-step tool-using specialist models and governed real-world pilot calibration.

### `v1.3` — Multi-Turn & Tool-Use Task Specs — Shipped

- Shipped `evaluate_trajectories` (`task_eval.py`) enforcing `false_tool_execution_rate == 0.0`, tool allowlists/forbidden-tool checks, and traversal/control-character argument safety across multi-turn step lists.
- Integrated adversarial MCP & prompt-injection suite generation (`foundry mcp generate-suite`) alongside the repository's `promptfoo` red-team test matrix.
- Shipped `evaluate_abstention_policy` (`task_eval.py` schema `1.1`) computing abstention rate, selective accuracy, escalation precision/recall, and Area Under Risk-Coverage Curve (`aurc`).

### `v1.4` — Continuous Calibration, Slicing & Multi-Rater Agreement — Shipped

- **Calibration & Slice Gates:** Shipped `ece_max`, `brier_max`, `selective_accuracy_min`, and `per_family_accuracy_min` thresholds in `validate_spec` and `_evaluate_task_thresholds` (`refinery_gates.py`).
- **Human Agreement Benchmarks:** Shipped `cohens_kappa` and `fleiss_kappa` (`task_eval.py`) to gate dual- and multi-rater adjudication sets aligned with [docs/dataset-card.md](dataset-card.md).
- **Shadow-Mode Drift Watchlists:** Shipped single-window `evaluate_prediction_drift` and multi-window `evaluate_drift_series` (`drift.py`, `foundry refinery drift --window NAME=PATH`) computing Laplace-smoothed PSI trends, TVD, abstention deltas, confidence drops, and latency p95 regressions.

### `v1.5` — Consented Pilot & Privacy Verification Automation — Shipped

- **Signed Consent Receipts:** Shipped `create_consent_receipt` and `verify_consent_receipt` (`trust_adapters.py`) signing `governance_attestation` payloads with Ed25519 against a trusted keyring.
- **Pre-Ingestion PII & Canary Scanners:** Shipped `scan_dataset_pii` (`task_eval.py`) blocking residual emails, US SSNs, IBANs, and API secret tokens before `consented_pilot` or `redacted_eval` ingestion without echoing sensitive text into logs.

---

## Horizon 4 — `v2.0`: Multi-Organization Federation & Downstream Proofpack Interop (Shipped)

**Goal:** Enable mutually distrustful organizations (model vendor, validator, auditor, operator) to verify specialized model promotions cleanly across organizational boundaries.

1. **Cross-Organization Threshold Keyrings & CRLs (`signing.py`, `refinery_gates.py`, `proofpack.py`) — Shipped**
   - Extended keyrings with `org`, `expires_at`, `required_orgs`, `min_distinct_orgs`, and `revoked_key_ids` plus `merge_crl` and `--crl` across `promote`, `report`, `proofpack`, `verify-proofpack`, `ship`, and `registry` (`register`, `verify`).
2. **Packaged Air-Gapped Verifier (`verifier.py`, `scripts/foundry_verify.py`) — Shipped**
   - Packaged `foundry-verify` console script (`[project.scripts]`) alongside standalone `scripts/foundry_verify.py` (`proofpack`, `registry`, `bundle`, `lockfile`, supporting `--keyring`, `--crl`, and `--expected-head`).
3. **Versioned Proofpack Contract for Downstream Consumers — Shipped**
   - Shipped `proofpack.py` (`build_proofpack`, `verify_proofpack`) and CLI `foundry refinery proofpack` / `verify-proofpack` emitting and verifying SHA-256-sealed + Ed25519-receipted `hardonian.foundry.proofpack.v2` JSON payloads (`--keyring`, `--crl`, `--expected-head`, `--consumers`) plus `compliance.py` regulatory control profiles (`eu-ai-act`, `sr-11-7`, `nist-ai-rmf`, `iso-42001`), HTML/SARIF dossiers, `scaffold.py`, `schemas.py`, `importers.py`, `mcp_tools.py`, and `interop.py`.

---

## Versioning, Compatibility & Exit Criteria

- **Semantic Versioning:** Public Python API (`hardonian_foundry.__all__`), CLI flags/exit codes (`0` OK, `1` validation/preflight/unavailable, `2` fail-closed block/input error), and JSON `schema_version: "1.0"` payloads remain backward compatible across all `v1.x` releases.
- **Fail-Closed Legacy Posture:** Legacy `v1` signature formats, un-anchored runs when `--expected-head` is supplied, and runs lacking SPDX license proof before signing remain permanently `BLOCKED` across all versions.
- **Horizon Promotion Criteria:** Every Horizon release must pass:
  1. Full cross-platform CI matrix (`Linux`, `macOS`, `Windows`) with Python `3.11+`, including zero-extra `no-signing-extra` smoke tests.
  2. Static analysis & security gates (`ruff`, strict `mypy`, `bandit`, `pip-audit`, secret scanning, and `promptfoo` red-team checks).
  3. Committed signed case-study replay verification proving zero regressions on historical audit bundles.
