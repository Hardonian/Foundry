# Changelog

All notable changes to Foundry are documented here. The format is loosely
based on Keep a Changelog; this project uses Semantic Versioning.

## [Unreleased]

### Added (Unreleased)

- **Enterprise Custody, Interoperability & GTM Readiness (`trust_adapters.py`, `interop.py`, `schemas.py`, `cli.py`, `docs/enterprise-guide.md`):**
  - Added `CloudKmsClient` / `CloudKmsSignerProvider`, `HttpWebhookAnchorSink`, and Sigstore/in-toto DSSEv1 envelope signing/verification (`create_dsse_envelope`, `verify_dsse_envelope`).
  - Added CycloneDX 1.5 AI/ML Bill of Materials (`export_ml_bom`, `hfoundry interop ml-bom`, `"ml-bom"` schema), OpenTelemetry OTLP `resourceSpans` (`export_otel_spans`, `hfoundry interop otel`), and Markdown PR governance summaries (`render_pr_comment`, `hfoundry interop pr-comment`).
  - Added [docs/enterprise-guide.md](docs/enterprise-guide.md) covering 5-minute enterprise rollout, KMS/DSSE custody, CI telemetry, and EU AI Act / SR 11-7 / NIST AI RMF / ISO 42001 compliance mapping.
- **Distribution & CI Adoption (`.github/workflows/release.yml`, `action.yml`):**
  - Added automated tag-triggered PyPI OIDC Trusted Publishing + GitHub Release checksum workflow and a drop-in composite GitHub Action (`Hardonian/Foundry@v1` / `./`) emitting `$GITHUB_STEP_SUMMARY` audit reports and fail-closed exit-2 checks.
- **Scaffolder & JSON Schemas (`scaffold.py`, `schemas.py`, `foundry init`, `foundry schema`):**
  - Added `init_project` across `classifier`, `tool-gate`, `trajectory`, and `reconciliation` templates and Draft 2020-12 JSON Schema export (`task-spec`, `keyring`, `license-manifest`, `proofpack-v2`, `registry`, `slsa-attestation`, `policy-bundle`).
- **Signed `Proofpack v2` & Air-Gapped Verifier (`proofpack.py`, `scripts/foundry_verify.py`):**
  - Embedded `cryptographic_receipt` (run digest + Ed25519 signature metadata) and configurable `consumers` inside `Proofpack v2`; extended `verify_proofpack(..., keyring=..., expected_head=...)` and CLI `--keyring` / `--expected-head` / `--consumers`; added standalone `scripts/foundry_verify.py`.
- **External Eval Importers & Local Provider Presets (`importers.py`, `provider.py`, `foundry import`):**
  - Added pure-stdlib importers for `promptfoo`, `inspect-ai`, `lm-eval`, and `mlflow` plus `PROVIDER_PRESETS` (`ollama`, `vllm`, `llama-cpp`, `lmstudio`) and `resolve_provider_origin`.
- **Compliance Mapping, HTML Audit Dossier & Policy Bundles (`compliance.py`, `refinery_runs.py`):**
  - Added `evaluate_compliance_profile` (`eu-ai-act`, `sr-11-7`, `nist-ai-rmf`, `iso-42001`), XSS-safe single-file HTML dossiers (`foundry refinery report --format html --compliance-profile`), `evaluate_policy_bundle`, and `generate_dataset_card` (`foundry refinery dataset-card`).
  - Wired `scan-pii`, `eval-trajectories`, `kappa`, and `dataset-card` into `foundry refinery` CLI.
- **MCP Safety Generator & Read-Only Governance MCP Server (`mcp_tools.py`, `foundry mcp`):**
  - Added `generate_mcp_adversarial_suite` and read-only JSON-RPC 2.0 `FoundryMcpServer` (`foundry mcp serve` / `generate-suite`).
- **Enterprise Trust SPI Reference Adapters (`trust_adapters.py`):**
  - Added `SubprocessKmsSignerProvider`, `Rfc3161TsaAnchorSink`, `ObjectLockAnchorSink`, `create_consent_receipt`, and `verify_consent_receipt`.
- **OSS Marketplace Disambiguation & Daily-Driver DX (`pyproject.toml`, `.pre-commit-hooks.yaml`, `sarif.py`, `lockfile.py`, `drift.py`, `pipeline.py`, `pytest_plugin.py`):**
  - Added collision-free `hfoundry` console script alias alongside `foundry` and clarified README positioning against unrelated "Foundry" ecosystem tools.
  - Added `.pre-commit-hooks.yaml` (`hfoundry-scan-pii`, `hfoundry-verify-lock`, `hfoundry-validate-dataset`, `hfoundry-verify-proofpack`).
  - Added `sarif.py` emitting SARIF v2.1.0 across `refinery report --format sarif`, `scan-pii --format sarif`, `eval-trajectories --format sarif`, and `verify-lock --format sarif` (with strict zero raw PII leakage).
  - Added `lockfile.py` (`create_lockfile`, `verify_lockfile`, `foundry lock`, `foundry verify-lock`) with semantic MCP tool-schema / task-spec drift detection and optional Ed25519 lock signatures.
  - Added `drift.py` (`evaluate_prediction_drift`, `foundry refinery drift`) computing Laplace-smoothed PSI, TVD, abstention deltas, confidence drops, and latency p95 regressions.
  - Added `pipeline.py` (`quick_gate`, `ship_pipeline`, `foundry ship`) and built-in `pytest11` plugin `pytest_plugin.py` (`foundry_gate` fixture / `FoundryGateHelper`).
  - Added `"lockfile"` and `"drift-report"` Draft 2020-12 JSON Schemas in `schemas.py`.
- **Sovereign Open-Weight Tooling (`open_weights.py`, `arena.py`, `interop.py`, `hfoundry weights`, `arena`, `passport`, `interop`):**
  - Added zero-dependency `.safetensors` and `.gguf` v2/v3 header parsers + fail-closed pickle RCE blocker (`inspect_weights`, `inspect_safetensors`, `inspect_gguf`), OSI-permissive vs. open-washed license classifier (`classify_weight_license`), curated open-weight catalog + RAM fit (`list_sovereign_catalog`, `estimate_sovereign_footprint`), and SVG Sovereign Model Passport renderer (`render_passport_svg`).
  - Added head-to-head local contender benchmarking (`run_arena`, `render_arena_card`) with symmetric batch Elo updates, critical-FN disqualification shields, and safety-constrained Pareto frontier ranking.
  - Added Unsloth PEFT/LoRA adapter & SLSA materials extractor (`inspect_unsloth_artifact`), uncensored/abliterated false-refusal vs. capability-retention gate (`evaluate_refusal_retention`), `llama.cpp` GGUF quant-ladder evaluator (`evaluate_quant_ladder`), hash-pinned Ollama `Modelfile` / loopback `llama-server` exporter (`export_llama_modelfile`), and Hugging Face Hub `model-index` Model Card generator (`export_hf_model_card`), wired via `hfoundry interop`.
- **Horizons 2.2, 3 & 4 Completion (`refinery_preflight.py`, `artifact.py`, `task_eval.py`, `drift.py`, `signing.py`, `refinery_gates.py`, `proofpack.py`, `verifier.py`):**
  - Added hermetic `capture_environment_attestation` (lockfile SHA-256 digests + determinism env flags + offline enforcement) and SPDX/LICENSE SHA-256 metadata (`--spdx-license`, `--license-file`) on `artifact add`.
  - Added calibration/slice/selective gates (`ece_max`, `brier_max`, `selective_accuracy_min`, `per_family_accuracy_min`), `evaluate_abstention_policy` (escalation precision/recall + AURC), and multi-window `evaluate_drift_series` (`foundry refinery drift --window ...`).
  - Added federated cross-organization keyrings (`org`, `required_orgs`, `min_distinct_orgs`, key `expires_at`), external CRLs (`merge_crl`, `revoked_key_ids`, `--crl`), Draft 2020-12 `"crl"` schema, and packaged `foundry-verify` verifier (`verifier.py` + standalone Ed25519/CRL-capable `scripts/foundry_verify.py`).
  - Upgraded `FoundryMcpServer` with `foundry_verify_lockfile` and `foundry_inspect_weights` read-only tools, wired `--workspace-dir` / `--lockfile` / `--passport-out` into `ship`, updated `action.yml` with `crl` / `proofpack-out` / `sarif-out` inputs & outputs, and expanded `evals/promptfoo.licensing.yaml` with open-washed license red-team cases.

## [1.0.0] - 2026-11-14

### Added (1.0.0)

- **Productized Public Python SDK & Packaging (`v1.0.0`):**
  - Exported a cohesive public SDK via `hardonian_foundry.__all__` (`artifact`, `canonical`, `evidence`, `provider`, `refinery`, `registry`, `task_eval`, `tenancy`) while preserving zero-extra imports without `[signing]` or `[train]` installed.
  - Added PEP 561 `py.typed` marker (`package-data` + `MANIFEST.in`), `python -m hardonian_foundry` entrypoint (`__main__.py`), and PEP 621 `keywords`, `classifiers`, and `[project.urls]` metadata in `pyproject.toml`.
- **Persistent Fail-Closed Model Registry (`registry.py`):**
  - Added `resolve_registry_path`, `register_model`, `list_models`, `get_model`, and `verify_registry` backed by atomic SHA-256-checksummed `registry.json` snapshots (`registry_sha256`), tenant isolation (`TenantContext`), and fail-closed `evaluate_promotion` + `inspect_run` verification.
  - Expanded CLI `foundry registry` with `register`, `get`, and `verify` operations (`--registry-path`, `--name`, `--notes`) and persisted `registry promote` approvals into `registry.json` when an explicit storage target is configured.
- **Statistical Comparison, Audit Reports & Bundle Verification:**
  - Added `compare_task_predictions` (`task_eval.py`) and CLI `foundry refinery compare` running paired McNemar tests and multi-seed bootstrap confidence intervals on the frozen test split.
  - Added `generate_audit_report` (`refinery_runs.py`) and CLI `foundry refinery report` rendering deterministic JSON and Markdown human-review compliance audit reports (`--format json|markdown`, `--out`).
  - Added CLI `foundry refinery verify-bundle` for standalone SHA-256 manifest + ledger chain verification of exported `dir`, `zip`, `tar`, and `tar.gz`/`tgz` bundles.
- **Long-Term Roadmap (`docs/roadmap.md`):**
  - Documented Horizon 1 (`v1.0.0` shipped) through Horizon 4 (`v2.0`: KMS/HSM/Sigstore `SignerProvider`, RFC 3161/WORM `AnchorSink`, multi-turn agentic trajectory gates, calibration/kappa drift monitoring, and federated cross-org proofpack interop).
- **Extended Horizon Contracts (Custody, Lineage, Trajectory/Kappa/PII, Proofpack v2):**
  - `signing.py` & `refinery_attestation.py`: Added `@runtime_checkable class SignerProvider`, `LocalPemSignerProvider`, `CallbackSignerProvider` (fail-closed verified external signing), `AnchorSink`, `WormDirectoryAnchorSink`, `sign_run(..., signer=...)`, `anchor_run(..., sink=..., worm_dir=...)`, and CLI `--worm-dir`.
  - `artifact.py` & `cli.py`: Added `create_build_attestation` and `verify_build_attestation` (SLSA/in-toto v1 provenance) plus `foundry refinery artifact {attest,verify-attestation}`.
  - `task_eval.py`: Added `cohens_kappa`, `fleiss_kappa`, `evaluate_trajectories` (`false_tool_execution_rate == 0.0` & unsafe arg/tool gates), and `scan_dataset_pii` (pre-ingestion PII/secret scanner without raw leak echoes).
  - `proofpack.py` & `cli.py`: Added frozen read-only `Proofpack v2` (`build_proofpack`, `verify_proofpack`, `foundry refinery {proofpack,verify-proofpack}`) for downstream audit consumers.

### Changed (1.0.0)

- Bumped package version to `1.0.0` in `pyproject.toml`, `src/hardonian_foundry/__init__.py`, and `scripts/make_social_preview.py`.
- Updated `README.md`, `docs/architecture.md`, and `docs/refinery.md` to reflect `1.0.0` CLI/SDK contracts and link `docs/roadmap.md`.

## [0.3.0] - 2026-11-12

Cross-platform Windows/macOS/Linux hardening, modular Refinery architecture,
external rollback anchoring, M-of-N keyring quorum, batched offline training
utilities, and two new zero-weight runnable case studies.

### Added (0.3.0)

- **Core Ledger & Canonical Serialization:**
  - `canonical.py`: single-pass canonical JSON serializer (`canonical`) and SHA-256 digest (`digest`) rejecting non-string keys, circular refs, and `NaN`/`Infinity`.
  - `evidence.py`: `EvidenceStore` protocol, `JsonlEvidenceStore`, WAL-backed `SQLiteEvidenceStore`, `checkpoint()` helper, and `allowed_origins` policy gating (defaulting strictly to `("synthetic",)`).
  - `signing.py`: `parse_keyring` / `load_keyring_policy` with optional `key_id`, `role`, `revoked_at`, `required_signatures` M-of-N quorum, and `required_roles`.
  - `licensing.py`: bounded `notes` validation (`<= 1024` chars), local `verify_weights_path` SHA-256 verification, and `consented_pilot` / `redacted_eval` governance tiers gated on explicit `governance_attestation`.
  - `tenancy.py`: fail-closed `authorize_run` and `scope_ledger_query` helpers.
- **Refinery, Evaluation, Artifacts & CLI:**
  - Modularized `refinery.py` facade backed by `refinery_validation.py`, `refinery_preflight.py`, `refinery_runs.py`, `refinery_gates.py`, `refinery_attestation.py`, `types.py`, and `artifact.py` (content-addressed local store).
  - `refinery` CLI commands & flags: `list` (`--status`, `--task-id`, `--verify`), `diff`, `anchor`, `export-bundle` (`--format`), `artifact {add,verify,list}` (`--store-dir`), `preflight --task-spec`, `--expected-head`, `--expected-count`, `--anchor`, `--tenant-id`, `--request-id`, `--ood-predictions`, `--version`, `doctor --verbose`, `--json-errors`, `provider predict`, and `registry promote --keyring`.
  - `task_eval.py`: single-pass `O(|T|)` scoring, confusion matrix, per-family breakdown, optional `confidence` calibration (`ece`, `brier`, abstention), `latency_ms` / `latency_p95_ms`, optional thresholds, bootstrap CI, and McNemar significance helpers.
- **Training & Case Studies:**
  - `training_utils.py`: shared offline snapshot/Git-blob verification, `auto_map` rejection, cross-platform `verify_private_dir` & `available_ram_bytes`, cooperative locking, JSON model registry config, padded micro-batching, and `sft`/`qlora`/`dpo`/`rlvr` adapter hooks.
  - `examples/case-study-exception-codes/generate_dataset.py`: `--profile adversarial-noisy`, `--profile imbalanced` (4% critical), and `--seed` while preserving exact `standard` parity.
  - `examples/case-study-agent-tool-gate/`: offline case study #2 (`ALLOW_PROPOSAL`, `DENY`, `ESCALATE_REVIEW`) with prompt injection, path traversal, and argument smuggling.
  - `examples/case-study-reconciliation-policy/`: offline case study #3 integrating `synthetic_policy.assess` / `assess_with_suggestion` to override untrusted model suggestions deterministically.
  - Documentation: [docs/dataset-card.md](docs/dataset-card.md), expanded [docs/architecture.md](docs/architecture.md) (Mermaid diagrams & threat model), updated [docs/refinery.md](docs/refinery.md) and [docs/training.md](docs/training.md).
- **Packaging & CI:**
  - `pyproject.toml` extras (`dev`, `train`, `all`) plus `[tool.ruff]`, `[tool.pytest.ini_options]`, `[tool.mypy]`, and `[tool.coverage]` configuration.
  - Multi-OS × Python (`ubuntu-latest`, `windows-latest`, `macos-latest` × `3.11`, `3.12`, `3.13`) CI matrix, `mypy src`, `pytest --cov`, `no-signing-extra` fail-closed job, wheel install smoke, cloned case-study replay smoke, and expanded `bandit`.

### Changed (0.3.0)

- **Performance & Portability:** Replaced `O(N^2)` ledger rewrite on append with crash-safe tail append; replaced per-call `python -I` subprocess spawns in `provider.py` with deadline-enforced socket/HTTP connection handling, circuit breaker, and structured `UNAVAILABLE` codes; stored portable relative `"evidence.jsonl"` on new runs while resolving `root_dir / "evidence.jsonl"` safely for cloned legacy runs.
- **Training Scripts:** Fixed `grad_accum` trailing remainder step and silent truncation in `train_lora.py`, fixed `to_label()` prefix collisions and added batched inference in `model_predict.py`, and fixed split range leaks plus added validation monitoring in `experiment_balanced_lora.py`.

### Fixed (0.3.0)

- **Windows Compatibility:** Fixed `signing.py` POSIX-only `0o077` permission checks, `evidence.py` `msvcrt.LK_LOCK` retry limits, `training_utils.py` `os.getuid()` / `os.sysconf` crashes, and `task_eval.validate_spec` Windows traversal (`\`, drive letters).
- **Security Hardening:** Verified `run.json` against seq-1 `run_record_sha256` before `sign_run`; strictly rejected traversal in `run_id`; fixed `docs/refinery.md` `keygen --out` flag reference; replaced `time.monotonic()` in `run_id` generation with `secrets.token_hex(6)`.

### Known Gaps / Boundaries (0.3.0)

- Synthetic datasets remain the default; `consented_pilot` / `redacted_eval` origins require explicit `governance_attestation` and human review (`ALLOWED_REVIEW_REQUIRED` never auto-deploys).
- Remote KMS/HSM signing, write-once remote anchoring, and production serving gateways remain external to Foundry.

## [0.2.1] - 2026-11-10

### Security (0.2.1)

- Fix promotion evidence validation: version 2 signatures bind the complete
  canonical run record and the ledger head at signing, including prior license
  evidence. A trusted keyring is required for signature verification.
- **The v0.2.0 release remains vulnerable:** its promotion gate can accept
  inadequately bound evidence. Do not rely on its promotion decisions; upgrade
  and reassess them under v0.2.1.
- Legacy signatures are blocked, not upgraded. Signing is once per run: create
  a new run, supply or attach an allowed license before signing, and sign the
  new run before promoting it.
- Signatures bind supplied evidence, not actual model weights, predictor
  execution, or the truth of license claims. The ledger alone cannot prevent
  rollback; detection requires a trusted external head/checkpoint.

## [0.2.0] - 2026-11-10

**Security warning:** v0.2.0 promotion is vulnerable; see v0.2.1 above. The
following describes the historical release, not a security guarantee.

Task-mode evaluation and cryptographic promotion signing. The promotion gate
can now say ALLOWED — but only when every piece of evidence verifies, and the
decision is still `ALLOWED_REVIEW_REQUIRED` (a human signs off; nothing
auto-promotes).

### Added (0.2.0)

- Task-mode evaluation (`task_eval.py`): frozen task-spec contracts, JSONL
  datasets/predictions, deterministic group-disjoint 60/15/25 splits,
  per-class P/R/F1 + macro-F1 + critical-false-negative scoring
- `refinery validate-dataset --task-spec` and
  `refinery run --task-spec --baseline-predictions --model-predictions`
- Ed25519 promotion signing (`signing.py`): `refinery keygen`,
  `refinery sign`, `refinery promote --keyring`; the original signature
  binding was incomplete, as corrected in v0.2.1
- `refinery attach-license` binds the SPDX allowlist decision into the ledger
- Optional `signing` extra (`pip install hardonian-foundry[signing]`);
  without it, signing fails closed and promotion reports the missing evidence
- Task-mode benchmark gate: macro-F1 floor (>= 0.8 enforced minimum) plus
  strict baseline improvement when `baseline_must_improve` is set
- 23 new tests (109 total), including tamper-after-sign, untrusted-key,
  no-improvement, denied-license and world-readable-key rejection paths

### Changed (0.2.0)

- Promotion gate: `ALLOWED_REVIEW_REQUIRED` (exit 0) replaces always-BLOCKED
  when all evidence verifies; any missing/unverified item still exits 2 with
  exact `missing_evidence` reasons
- CI installs `cryptography==50.0.2`; ruff coverage extended to the new modules

## [0.1.0] - 2026-11-10

First public baseline release. Everything in this version is offline,
CPU-only, and synthetic; see README "Honest status".

### Added (0.1.0)

- `refinery` workflow: `validate-dataset`, `preflight`, `run`, `inspect`, `promote`
- Hash-chained, tamper-evident run ledger (`evidence.jsonl`) with per-run provenance
- Fail-closed promotion gate with explicit missing-evidence reasons (always BLOCKED at 0.1.0, by design)
- Deterministic synthetic baseline (`demo`), environment health check (`doctor`)
- Opt-in synthetic-only OpenAI-compatible loopback provider adapter (`provider`)
- Offline CPU LoRA training smoke with pinned, bounded preflight (docs/training.md)
- Cross-platform `fcntl` guards for evidence and training scripts
- `foundry` console script entry point
- CI (`offline-baseline`): 86 unit tests, synthetic smoke, refinery smoke, compileall,
  ruff, bandit, pip-audit, gitleaks — all actions pinned to full commit SHAs

### Known gaps (0.1.0 — intentionally loud, not hidden)

- No signed provenance, licensing-manifest or benchmark promotion gates yet
  → `refinery promote` fails closed with the exact missing artifacts listed
- No production API, tenant isolation, inference server or model registry
