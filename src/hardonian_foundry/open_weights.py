"""Sovereign open-weight inspector (.safetensors / .gguf), pickle RCE guard, catalog, and SVG Passport."""
from __future__ import annotations

import hashlib
import html
import json
import math
import re
import struct
from pathlib import Path
from typing import Any, BinaryIO

from . import licensing

_MAX_SAFETENSORS_HEADER = 64 * 1024 * 1024
_MAX_GGUF_KV_COUNT = 4096
_MAX_GGUF_STR_LEN = 1024 * 1024
_MAX_GGUF_ARRAY_ITEMS = 65536

_UNSAFE_PICKLE_SUFFIXES = frozenset({".pkl", ".pickle", ".pt", ".pth", ".bin", ".ckpt"})

_OSI_PERMISSIVE_LICENSES: dict[str, str] = {
    "apache-2.0": "Apache-2.0",
    "mit": "MIT",
    "bsd-3-clause": "BSD-3-Clause",
    "bsd-2-clause": "BSD-2-Clause",
    "cc0-1.0": "CC0-1.0",
    "ofl-1.1": "OFL-1.1",
}

_OPEN_WASHED_MARKERS: dict[str, str] = {
    "llama3": "MAU cap, attribution, and acceptable-use restrictions override full open-source freedoms",
    "llama3.1": "MAU cap, Built with Llama naming clause, and field-of-use restrictions",
    "llama3.2": "MAU cap, multimodal exclusion regions, and acceptable-use restrictions",
    "llama3.3": "MAU cap, naming clause, and acceptable-use restrictions",
    "gemma": "Google Gemma Terms of Use prohibit certain uses outside OSI freedoms",
    "qwen-research": "Non-commercial research-only weight license",
    "cc-by-nc-4.0": "Non-commercial restriction incompatible with commercial sovereign deployment",
    "openrail-m": "Behavioral use-based restrictions incompatible with OSI open-source definition",
}

_GGUF_SCALAR_STRUCTS: dict[int, tuple[str, int]] = {
    0: ("<B", 1),   # uint8
    1: ("<b", 1),   # int8
    2: ("<H", 2),   # uint16
    3: ("<h", 2),   # int16
    4: ("<I", 4),   # uint32
    5: ("<i", 4),   # int32
    6: ("<f", 4),   # float32
    7: ("<?", 1),   # bool
    10: ("<Q", 8),  # uint64
    11: ("<q", 8),  # int64
    12: ("<d", 8),  # float64
}

SOVEREIGN_OPEN_WEIGHT_CATALOG: tuple[dict[str, Any], ...] = (
    {
        "model_id": "Qwen/Qwen2.5-Coder-0.5B-Instruct",
        "params_b": 0.49,
        "license_id": "Apache-2.0",
        "tier": "TIER_2_SOVEREIGN_PERMISSIVE_WEIGHTS",
        "context_k": 32,
        "recommended_lora_targets": ["q_proj", "k_proj", "v_proj", "o_proj"],
        "notes": "Default CPU-trainable specialist code/classifier baseline pinned in Foundry training_utils.",
    },
    {
        "model_id": "HuggingFaceTB/SmolLM2-1.7B-Instruct",
        "params_b": 1.71,
        "license_id": "Apache-2.0",
        "tier": "TIER_1_OPEN_WEIGHTS_AND_DATA",
        "context_k": 8,
        "recommended_lora_targets": ["q_proj", "k_proj", "v_proj", "o_proj"],
        "notes": "Compact Apache-2.0 SLM trained on open SmolLM corpora.",
    },
    {
        "model_id": "Qwen/Qwen3-4B",
        "params_b": 4.02,
        "license_id": "Apache-2.0",
        "tier": "TIER_2_SOVEREIGN_PERMISSIVE_WEIGHTS",
        "context_k": 128,
        "recommended_lora_targets": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        "notes": "High reasoning-density 4B Apache-2.0 model fitting local 8 GiB workstations.",
    },
    {
        "model_id": "Qwen/Qwen2.5-7B-Instruct",
        "params_b": 7.62,
        "license_id": "Apache-2.0",
        "tier": "TIER_2_SOVEREIGN_PERMISSIVE_WEIGHTS",
        "context_k": 128,
        "recommended_lora_targets": ["q_proj", "k_proj", "v_proj", "o_proj"],
        "notes": "Apache-2.0 7B general/structured JSON tool-calling workhorse.",
    },
    {
        "model_id": "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B",
        "params_b": 7.62,
        "license_id": "MIT",
        "tier": "TIER_2_SOVEREIGN_PERMISSIVE_WEIGHTS",
        "context_k": 128,
        "recommended_lora_targets": ["q_proj", "k_proj", "v_proj", "o_proj"],
        "notes": "MIT-licensed reasoning-distilled 7B open weights.",
    },
    {
        "model_id": "allenai/OLMo-2-1124-7B-Instruct",
        "params_b": 7.30,
        "license_id": "Apache-2.0",
        "tier": "TIER_1_OPEN_WEIGHTS_AND_DATA",
        "context_k": 4,
        "recommended_lora_targets": ["q_proj", "k_proj", "v_proj", "o_proj"],
        "notes": "Fully open weights, training code, Dolma data recipes, and checkpoints (Apache-2.0).",
    },
    {
        "model_id": "mistralai/Mistral-Small-24B-Instruct-2501",
        "params_b": 23.60,
        "license_id": "Apache-2.0",
        "tier": "TIER_2_SOVEREIGN_PERMISSIVE_WEIGHTS",
        "context_k": 32,
        "recommended_lora_targets": ["q_proj", "k_proj", "v_proj", "o_proj"],
        "notes": "24B Apache-2.0 local powerhouse for single 24 GB GPU / Apple Silicon unified memory.",
    },
)

_QUANT_BYTES_PER_PARAM: dict[str, tuple[float, float]] = {
    "bf16": (2.00, 1.2),
    "q8_0": (1.10, 0.9),
    "q4_k_m": (0.62, 0.7),
    "qlora_4bit_train": (0.85, 2.2),
}


def _validate_clean_path(path_value: str | Path, label: str = "path") -> Path:
    raw = str(path_value)
    if not raw or any(ord(ch) < 32 for ch in raw):
        raise ValueError(f"{label} must be a clean non-empty path")
    if any(part == ".." for part in re.split(r"[/\\]", raw)):
        raise ValueError(f"{label} must not contain path traversal")
    return Path(path_value).resolve()


def classify_weight_license(license_id: Any) -> dict[str, Any]:
    """Classify a model/weight license into sovereign OSI-permissive vs open-washed or proprietary."""
    if not isinstance(license_id, str) or not license_id.strip():
        return {
            "license_id": None,
            "tier": "PROPRIETARY_OR_UNKNOWN",
            "sovereign_approved": False,
            "open_washed": False,
            "reason": "Missing or empty license identifier; fail-closed denial.",
        }
    clean = license_id.strip()
    lower = clean.lower()
    if lower in _OSI_PERMISSIVE_LICENSES:
        canonical_spdx = _OSI_PERMISSIVE_LICENSES[lower]
        return {
            "license_id": canonical_spdx,
            "tier": "SOVEREIGN_OSI_PERMISSIVE",
            "sovereign_approved": True,
            "open_washed": False,
            "reason": f"{canonical_spdx} grants unrestricted local execution, modification, and commercial rights.",
        }
    for marker, explanation in _OPEN_WASHED_MARKERS.items():
        if marker in lower:
            return {
                "license_id": clean,
                "tier": "RESTRICTED_OPEN_WASHED",
                "sovereign_approved": False,
                "open_washed": True,
                "reason": explanation,
            }
    return {
        "license_id": clean,
        "tier": "PROPRIETARY_OR_UNKNOWN",
        "sovereign_approved": False,
        "open_washed": False,
        "reason": f"License {clean!r} is outside Foundry's OSI-permissive allowlist.",
    }


def _looks_like_pickle_or_zip(head: bytes, suffix: str) -> bool:
    if suffix.lower() in _UNSAFE_PICKLE_SUFFIXES:
        return True
    # Pickle protocol 2..5 opcodes (\x80\x02 .. \x80\x05) or Torch PK zip container
    if len(head) >= 2 and head[0] == 0x80 and head[1] in (2, 3, 4, 5):
        return True
    return head.startswith(b"PK\x03\x04")


def _read_exact(handle: BinaryIO, size: int, label: str) -> bytes:
    buf = handle.read(size)
    if len(buf) != size:
        raise ValueError(f"truncated binary stream reading {label}")
    return buf


def _read_gguf_string(handle: BinaryIO) -> str:
    (slen,) = struct.unpack("<Q", _read_exact(handle, 8, "gguf string length"))
    if slen > _MAX_GGUF_STR_LEN:
        raise ValueError("gguf string exceeds bounded safety limit")
    raw = _read_exact(handle, slen, "gguf string bytes")
    return raw.decode("utf-8", errors="replace")


def _read_gguf_value(handle: BinaryIO, vtype: int, depth: int = 0) -> Any:
    if depth > 4:
        raise ValueError("gguf metadata nesting exceeds maximum depth")
    if vtype in _GGUF_SCALAR_STRUCTS:
        fmt, width = _GGUF_SCALAR_STRUCTS[vtype]
        return struct.unpack(fmt, _read_exact(handle, width, "gguf scalar"))[0]
    if vtype == 8:  # string
        return _read_gguf_string(handle)
    if vtype == 9:  # array
        elem_type, count = struct.unpack("<IQ", _read_exact(handle, 12, "gguf array header"))
        if count > _MAX_GGUF_ARRAY_ITEMS:
            raise ValueError("gguf array count exceeds bounded safety limit")
        items = [_read_gguf_value(handle, elem_type, depth + 1) for _ in range(min(count, 64))]
        # Skip remaining array elements when compactly summarizing large tokenizer arrays.
        if count > 64:
            for _ in range(count - 64):
                _read_gguf_value(handle, elem_type, depth + 1)
        return items if count <= 64 else {"truncated_array_len": count, "sample": items[:8]}
    raise ValueError(f"unsupported GGUF metadata value type: {vtype}")


def inspect_safetensors(path: str | Path, *, compute_sha256: bool = True) -> dict[str, Any]:
    """Parse SafeTensors 8-byte header + JSON metadata safely without loading tensor payloads into RAM."""
    resolved = _validate_clean_path(path, "weights_path")
    if not resolved.is_file():
        raise FileNotFoundError(f"weights file not found: {path}")

    file_size = resolved.stat().st_size
    with resolved.open("rb") as handle:
        head = _read_exact(handle, 8, "safetensors header size")
        if _looks_like_pickle_or_zip(head, resolved.suffix):
            raise ValueError("pickle or PK zip header detected; refusing unsafe non-SafeTensors artifact")
        (header_len,) = struct.unpack("<Q", head)
        if header_len == 0 or header_len > _MAX_SAFETENSORS_HEADER or header_len > (file_size - 8):
            raise ValueError(f"invalid SafeTensors header length: {header_len}")
        header_raw = _read_exact(handle, header_len, "safetensors JSON header")
        header = json.loads(header_raw.decode("utf-8"))
        if not isinstance(header, dict):
            raise ValueError("SafeTensors header must be a JSON object")

    raw_meta = header.get("__metadata__")
    metadata: dict[str, Any] = raw_meta if isinstance(raw_meta, dict) else {}
    dtype_counts: dict[str, int] = {}
    tensor_count = 0
    total_params = 0
    lora_ranks: set[int] = set()

    for key, val in header.items():
        if key == "__metadata__":
            continue
        if not isinstance(val, dict):
            raise ValueError(f"invalid SafeTensors tensor entry for {key!r}")
        shape = val.get("shape")
        dtype = str(val.get("dtype") or "UNKNOWN")
        if not isinstance(shape, list) or any(isinstance(d, bool) or not isinstance(d, int) or d < 0 for d in shape):
            raise ValueError(f"invalid tensor shape for {key!r}")
        tensor_count += 1
        dtype_counts[dtype] = dtype_counts.get(dtype, 0) + 1
        total_params += math.prod(shape) if shape else 1
        if "lora_A" in key and len(shape) == 2:
            lora_ranks.add(min(shape))

    sha256: str | None = None
    if compute_sha256:
        with resolved.open("rb") as handle:
            sha256 = hashlib.file_digest(handle, "sha256").hexdigest()

    return {
        "format": "safetensors",
        "safe_format": True,
        "status": "SAFE_VERIFIED",
        "path": str(resolved),
        "file_size_bytes": file_size,
        "header_bytes": header_len,
        "tensor_count": tensor_count,
        "total_parameters": total_params,
        "dtype_counts": dtype_counts,
        "lora_ranks": sorted(lora_ranks),
        "metadata": metadata,
        "license_hint": metadata.get("license") or metadata.get("license_id"),
        "weights_sha256": sha256,
    }


def inspect_gguf(path: str | Path, *, compute_sha256: bool = True) -> dict[str, Any]:
    """Parse GGUF v2/v3 header and KV metadata safely using stdlib struct."""
    resolved = _validate_clean_path(path, "weights_path")
    if not resolved.is_file():
        raise FileNotFoundError(f"weights file not found: {path}")

    file_size = resolved.stat().st_size
    with resolved.open("rb") as handle:
        magic = _read_exact(handle, 4, "gguf magic")
        if magic != b"GGUF":
            raise ValueError(f"invalid GGUF magic bytes: {magic!r}")
        (version,) = struct.unpack("<I", _read_exact(handle, 4, "gguf version"))
        if version not in (2, 3):
            raise ValueError(f"unsupported GGUF version: {version}")
        tensor_count, kv_count = struct.unpack("<QQ", _read_exact(handle, 16, "gguf counts"))
        if kv_count > _MAX_GGUF_KV_COUNT:
            raise ValueError(f"GGUF kv_count ({kv_count}) exceeds safety limit ({_MAX_GGUF_KV_COUNT})")

        kv_meta: dict[str, Any] = {}
        for _ in range(kv_count):
            key = _read_gguf_string(handle)
            (vtype,) = struct.unpack("<I", _read_exact(handle, 4, "gguf value type"))
            val = _read_gguf_value(handle, vtype)
            if not isinstance(val, dict):
                kv_meta[key] = val

    sha256: str | None = None
    if compute_sha256:
        with resolved.open("rb") as handle:
            sha256 = hashlib.file_digest(handle, "sha256").hexdigest()

    return {
        "format": "gguf",
        "safe_format": True,
        "status": "SAFE_VERIFIED",
        "path": str(resolved),
        "file_size_bytes": file_size,
        "gguf_version": version,
        "tensor_count": tensor_count,
        "kv_count": kv_count,
        "architecture": kv_meta.get("general.architecture"),
        "model_name": kv_meta.get("general.name"),
        "size_label": kv_meta.get("general.size_label"),
        "file_type": kv_meta.get("general.file_type"),
        "license_hint": kv_meta.get("general.license") or kv_meta.get("general.license.name"),
        "metadata": kv_meta,
        "weights_sha256": sha256,
    }


def inspect_weights(path: str | Path, *, compute_sha256: bool = True) -> dict[str, Any]:
    """Inspect an open-weight file (.safetensors or .gguf) and block pickle-based RCE formats."""
    resolved = _validate_clean_path(path, "weights_path")
    if not resolved.is_file():
        raise FileNotFoundError(f"weights file not found: {path}")

    with resolved.open("rb") as handle:
        head = handle.read(8)

    if head.startswith(b"GGUF") and resolved.suffix.lower() == ".gguf":
        return inspect_gguf(resolved, compute_sha256=compute_sha256)
    if head.startswith(b"GGUF"):
        return inspect_gguf(resolved, compute_sha256=compute_sha256)

    if _looks_like_pickle_or_zip(head, resolved.suffix):
        return {
            "format": "unsafe_pickle",
            "safe_format": False,
            "status": "BLOCKED_UNSAFE_FORMAT",
            "path": str(resolved),
            "file_size_bytes": resolved.stat().st_size,
            "reason": "Pickle-based weight archives (.pt/.pth/.pkl/.bin/.ckpt) can execute arbitrary code on load; convert to .safetensors or .gguf.",
        }

    if resolved.suffix.lower() == ".safetensors" or resolved.stat().st_size >= 8:
        return inspect_safetensors(resolved, compute_sha256=compute_sha256)

    raise ValueError(f"unrecognized weight format for {path}")


def generate_sovereign_manifest(
    weights_path: str | Path,
    *,
    name: str | None = None,
    license_id: str | None = None,
    data_origin: str = "synthetic",
) -> dict[str, Any]:
    """Inspect weights cleanly, classify open-source sovereignty, and build + evaluate a Foundry manifest."""
    insp = inspect_weights(weights_path, compute_sha256=True)
    if not insp.get("safe_format"):
        raise ValueError(str(insp.get("reason") or "unsafe weight format blocked"))

    resolved_license = license_id or insp.get("license_hint") or "Apache-2.0"
    sovereignty = classify_weight_license(resolved_license)
    model_name = name or insp.get("model_name") or Path(insp["path"]).stem
    manifest = {
        "name": str(model_name)[:128],
        "license_id": str(resolved_license),
        "provenance": "public_research",
        "data_origin": data_origin,
        "weights_sha256": insp["weights_sha256"],
    }
    gate = licensing.evaluate(manifest, verify_weights_path=weights_path)
    return {
        "manifest": manifest,
        "inspection": insp,
        "sovereignty": sovereignty,
        "license_gate": gate,
        "sovereign_ready": bool(sovereignty["sovereign_approved"] and gate["decision"] == "ALLOWED"),
    }


def estimate_sovereign_footprint(
    params_b: float,
    *,
    quant: str = "q4_k_m",
    context_tokens: int = 4096,
    available_ram_gb: float | None = None,
) -> dict[str, Any]:
    """Estimate local RAM/VRAM footprint for sovereign inference or QLoRA fine-tuning."""
    if isinstance(params_b, bool) or not isinstance(params_b, (int, float)) or not math.isfinite(float(params_b)) or float(params_b) <= 0.0:
        raise ValueError("params_b must be a positive finite number")
    if quant not in _QUANT_BYTES_PER_PARAM:
        supported = ", ".join(sorted(_QUANT_BYTES_PER_PARAM))
        raise ValueError(f"unknown quant {quant!r}; expected one of: {supported}")
    if isinstance(context_tokens, bool) or not isinstance(context_tokens, int) or context_tokens < 512:
        raise ValueError("context_tokens must be an integer >= 512")

    bytes_per_param, overhead_gb = _QUANT_BYTES_PER_PARAM[quant]
    kv_gb = (context_tokens / 4096.0) * (0.18 * math.sqrt(float(params_b)))
    est_gb = round(float(params_b) * bytes_per_param + overhead_gb + kv_gb, 2)

    fits: bool | None = None
    if available_ram_gb is not None:
        if isinstance(available_ram_gb, bool) or not isinstance(available_ram_gb, (int, float)) or float(available_ram_gb) <= 0.0:
            raise ValueError("available_ram_gb must be > 0")
        fits = est_gb <= float(available_ram_gb)

    return {
        "params_b": float(params_b),
        "quant": quant,
        "context_tokens": context_tokens,
        "estimated_memory_gb": est_gb,
        "fits_device": fits,
    }


def list_sovereign_catalog(
    *,
    tier: str | None = None,
    available_ram_gb: float | None = None,
    quant: str = "q4_k_m",
) -> list[dict[str, Any]]:
    """Return curated OSI-permissive open-weight models optionally filtered by tier or RAM budget."""
    results: list[dict[str, Any]] = []
    for entry in SOVEREIGN_OPEN_WEIGHT_CATALOG:
        if tier is not None and entry["tier"] != tier:
            continue
        fit = estimate_sovereign_footprint(
            entry["params_b"],
            quant=quant,
            available_ram_gb=available_ram_gb,
        )
        if available_ram_gb is not None and not fit["fits_device"]:
            continue
        results.append({**entry, "footprint": fit})
    return results


def render_passport_svg(source: dict[str, Any], *, title: str | None = None) -> str:
    """Render a self-contained dark-mode cyber SVG Sovereign Model Passport badge."""
    if not isinstance(source, dict):
        raise TypeError("source must be a Proofpack v2 or audit report dict")

    def esc(val: Any) -> str:
        return html.escape("" if val is None else str(val), quote=True)

    run_id = str(source.get("run_id") or "unknown-run")
    status = str(source.get("status") or "BLOCKED")
    promoted = source.get("promoted") is True
    raw_eval_sum = source.get("evaluation_summary")
    eval_sum: dict[str, Any] = raw_eval_sum if isinstance(raw_eval_sum, dict) else {}
    f1 = eval_sum.get("f1")
    cfn = eval_sum.get("critical_false_negative_rate")
    head = str(source.get("ledger_head") or "UNANCHORED")[:16]
    header_title = title or eval_sum.get("task_id") or "SOVEREIGN OPEN-WEIGHT PASSPORT"

    accent = "#10b981" if promoted else "#ef4444"
    badge_text = "ALLOWED (REVIEW-GATED)" if promoted else "BLOCKED (FAIL-CLOSED)"
    f1_str = f"{float(f1):.4f}" if isinstance(f1, (int, float)) and not isinstance(f1, bool) else "N/A"
    cfn_str = f"{float(cfn):.4f}" if isinstance(cfn, (int, float)) and not isinstance(cfn, bool) else "N/A"
    signed = "YES (Ed25519)" if source.get("cryptographic_receipt") else ("YES" if promoted else "NO")

    return "\n".join([
        '<svg xmlns="http://www.w3.org/2000/svg" width="560" height="220" viewBox="0 0 560 220" role="img">',
        f"  <title>Hardonian Foundry Passport — {esc(run_id)}</title>",
        '  <rect width="560" height="220" rx="14" fill="#0b1020" stroke="#1e293b" stroke-width="2"/>',
        f'  <rect x="0" y="0" width="8" height="220" rx="4" fill="{accent}"/>',
        '  <text x="24" y="34" fill="#94a3b8" font-family="ui-monospace,Consolas,monospace" font-size="11" letter-spacing="1.5">HARDONIAN FOUNDRY // CRYPTOGRAPHIC MODEL PASSPORT</text>',
        f'  <text x="24" y="60" fill="#f8fafc" font-family="system-ui,Segoe UI,sans-serif" font-size="18" font-weight="700">{esc(header_title)}</text>',
        f'  <rect x="24" y="74" width="215" height="26" rx="13" fill="{accent}"/>',
        f'  <text x="36" y="91" fill="#041014" font-family="ui-monospace,Consolas,monospace" font-size="11" font-weight="700">{esc(badge_text)}</text>',
        f'  <text x="252" y="91" fill="#cbd5e1" font-family="ui-monospace,Consolas,monospace" font-size="11">RUN: {esc(run_id)}</text>',
        '  <rect x="24" y="114" width="122" height="56" rx="8" fill="#111827" stroke="#1f2937"/>',
        '  <text x="34" y="133" fill="#94a3b8" font-family="ui-monospace,Consolas,monospace" font-size="10">MACRO-F1</text>',
        f'  <text x="34" y="157" fill="#38bdf8" font-family="ui-monospace,Consolas,monospace" font-size="18" font-weight="700">{esc(f1_str)}</text>',
        '  <rect x="156" y="114" width="122" height="56" rx="8" fill="#111827" stroke="#1f2937"/>',
        '  <text x="166" y="133" fill="#94a3b8" font-family="ui-monospace,Consolas,monospace" font-size="10">CRIT FN RATE</text>',
        f'  <text x="166" y="157" fill="{accent}" font-family="ui-monospace,Consolas,monospace" font-size="18" font-weight="700">{esc(cfn_str)}</text>',
        '  <rect x="288" y="114" width="248" height="56" rx="8" fill="#111827" stroke="#1f2937"/>',
        '  <text x="298" y="133" fill="#94a3b8" font-family="ui-monospace,Consolas,monospace" font-size="10">LEDGER HEAD (SHA-256)</text>',
        f'  <text x="298" y="157" fill="#e2e8f0" font-family="ui-monospace,Consolas,monospace" font-size="14" font-weight="600">{esc(head)}...</text>',
        f'  <text x="24" y="198" fill="#94a3b8" font-family="ui-monospace,Consolas,monospace" font-size="11">STATUS: {esc(status)} | SIGNED: {esc(signed)} | REVIEW_REQUIRED: TRUE | EXEC: FALSE</text>',
        "</svg>",
    ])
