#!/usr/bin/env python3
"""Post-process NVFP4 checkpoint: pack bf16 MoE expert weights to FP4.

Reads each safetensors shard, finds bf16 3D MoE weight tensors that the
ModelOpt exporter missed, quantizes them per-expert using ModelOpt's own
NVFP4QTensor, and rewrites the shards in-place.  Updates the safetensors
index afterwards.

Produces tensors compatible with vLLM's ModelOptNvFp4FusedMoE weight loader:
  - weight:         uint8 [num_experts, out, in//2]     (packed FP4)
  - weight_scale:   fp8   [num_experts, out, in//16]    (per-block scale)
  - weight_scale_2: fp32  [num_experts]                 (per-expert global scale)
  - input_scale:    fp32  [num_experts]                 (activation scale)

Usage:
    python repack_moe_fp4.py --ckpt-dir ./stepfun-nvfp4-ckpt
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
log = logging.getLogger(__name__)

BLOCK_SIZE = 16
DEFAULT_INPUT_SCALE = torch.tensor(0.5 / (6.0 * 448.0), dtype=torch.float32)


def is_moe_bf16_weight(name: str, tensor: torch.Tensor) -> bool:
    """Identify bf16 3D MoE expert weight tensors that need repacking."""
    return (
        tensor.dtype == torch.bfloat16
        and tensor.ndim == 3
        and "moe" in name.lower()
        and "weight" in name.lower()
        and "scale" not in name.lower()
        and "norm" not in name.lower()
        and ".gate." not in name.lower()
        and "share_expert" not in name.lower()
    )


def quantize_tensor_nvfp4(weight: torch.Tensor):
    """Quantize a 3D MoE weight tensor to NVFP4, per-expert.

    Quantizes each expert slice independently so that weight_scale_2 is
    per-expert [num_experts] rather than a single global scalar.
    """
    from modelopt.torch.quantization.qtensor import NVFP4QTensor

    device = "cuda" if torch.cuda.is_available() else "cpu"
    num_experts = weight.shape[0]

    packed_list, scale_list, scale_2_list = [], [], []

    for i in range(num_experts):
        w = weight[i].to(device).float()
        qtensor, w_scale, w_scale_2 = NVFP4QTensor.quantize(
            w,
            block_size=BLOCK_SIZE,
            weights_scaling_factor=None,
            weights_scaling_factor_2=None,
        )
        packed_list.append(qtensor._quantized_data.cpu())
        scale_list.append(w_scale.cpu())
        scale_2_list.append(w_scale_2.cpu().reshape(1))

    packed = torch.stack(packed_list)
    w_scale = torch.stack(scale_list)
    w_scale_2 = torch.cat(scale_2_list)

    return packed, w_scale, w_scale_2


def _load_calibrated_input_amax(ckpt_dir: Path) -> dict[str, torch.Tensor]:
    """Load per-expert input amax from calibration, if available."""
    calib_path = ckpt_dir / "_calib" / "expert_input_amax.pt"
    if not calib_path.exists():
        log.warning("No calibrated expert_input_amax.pt found at %s — using fallback.", calib_path)
        return {}
    data = torch.load(str(calib_path), map_location="cpu", weights_only=True)
    log.info("Loaded calibrated input_amax for %d MoELinear projections.", len(data))
    return data


def _get_input_scale(calib_amax: dict[str, torch.Tensor], tensor_name: str, num_experts: int) -> torch.Tensor:
    """Get per-expert input_scale [num_experts] from calibration data."""
    module_name = tensor_name.replace(".weight", "")
    if module_name in calib_amax:
        amax = calib_amax[module_name]
        scale = amax.clamp(min=1e-12).float()
        calibrated = (scale > 0).sum().item()
        if calibrated > 0:
            median_scale = scale[scale > 0].median()
            scale[scale == 0] = median_scale
            return scale
    return DEFAULT_INPUT_SCALE.expand(num_experts).clone()


def repack_shard(shard_path: Path, calib_amax: dict[str, torch.Tensor] | None = None) -> dict[str, str]:
    """Repack a single safetensors shard. Returns the weight_map entries.

    gate_proj (w1) and up_proj (w3) within the same layer are quantized with
    a shared weight_scale_2 so vLLM can fuse them into w13 without scale
    mismatch.
    """
    if calib_amax is None:
        calib_amax = {}
    log.info("Processing %s …", shard_path.name)

    tensors: dict[str, torch.Tensor] = {}
    with safe_open(str(shard_path), framework="pt") as f:
        for key in f.keys():
            tensors[key] = f.get_tensor(key)

    moe_weights: dict[str, torch.Tensor] = {}
    passthrough: dict[str, torch.Tensor] = {}

    for name in sorted(tensors.keys()):
        t = tensors[name]
        if is_moe_bf16_weight(name, t):
            moe_weights[name] = t
        else:
            passthrough[name] = t

    if not moe_weights:
        log.info("  No MoE bf16 weights in this shard — skipping.")
        return {k: shard_path.name for k in passthrough}

    # Group gate_proj + up_proj by layer so they share weight_scale_2
    layer_groups: dict[str, dict[str, torch.Tensor]] = {}
    for name, t in moe_weights.items():
        # e.g. "model.layers.3.moe.up_proj.weight" -> "model.layers.3.moe"
        layer_prefix = name.rsplit(".", 2)[0]
        if layer_prefix not in layer_groups:
            layer_groups[layer_prefix] = {}
        layer_groups[layer_prefix][name] = t

    new_tensors = dict(passthrough)
    repacked = 0

    for layer_prefix, group in sorted(layer_groups.items()):
        # Quantize each weight independently first
        quant_results: dict[str, tuple] = {}
        for name, t in group.items():
            t0 = time.time()
            packed, w_scale, w_scale_2 = quantize_tensor_nvfp4(t)
            elapsed = time.time() - t0
            quant_results[name] = (packed, w_scale, w_scale_2, t, elapsed)

        # Find gate_proj and up_proj to compute shared scale_2
        w1_name = next((n for n in quant_results if "gate_proj" in n), None)
        w3_name = next((n for n in quant_results if "up_proj" in n), None)

        if w1_name and w3_name:
            w1_s2 = quant_results[w1_name][2]
            w3_s2 = quant_results[w3_name][2]
            shared_s2 = torch.max(w1_s2, w3_s2)
            quant_results[w1_name] = (*quant_results[w1_name][:2], shared_s2, *quant_results[w1_name][3:])
            quant_results[w3_name] = (*quant_results[w3_name][:2], shared_s2, *quant_results[w3_name][3:])
            log.info("  %s: shared w13_scale_2 (max of gate_proj + up_proj)", layer_prefix)

        for name, (packed, w_scale, w_scale_2, orig_t, elapsed) in quant_results.items():
            bf16_mb = orig_t.nelement() * orig_t.element_size() / 1e6
            packed_mb = packed.nelement() * packed.element_size() / 1e6

            new_tensors[name] = packed
            new_tensors[name.replace(".weight", ".weight_scale")] = w_scale
            new_tensors[name.replace(".weight", ".weight_scale_2")] = w_scale_2
            num_experts = orig_t.shape[0]
            input_scale = _get_input_scale(calib_amax, name, num_experts)
            new_tensors[name.replace(".weight", ".input_scale")] = input_scale

            repacked += 1
            log.info(
                "  %-60s bf16 %.0f MB → uint8 %.0f MB  scale_2=%s  (%.1fs)",
                name, bf16_mb, packed_mb, list(w_scale_2.shape), elapsed,
            )

    save_file(new_tensors, str(shard_path))
    new_size_mb = shard_path.stat().st_size / 1e6
    log.info(
        "  Rewrote %s: %d tensor(s) repacked, new size %.0f MB",
        shard_path.name, repacked, new_size_mb,
    )

    return {k: shard_path.name for k in new_tensors}


def update_index(ckpt_dir: Path, full_weight_map: dict[str, str]):
    """Rewrite the safetensors index with updated weight map."""
    idx_path = ckpt_dir / "model.safetensors.index.json"
    if not idx_path.exists():
        log.warning("No index file found — skipping index update.")
        return

    with open(idx_path) as f:
        idx = json.load(f)

    idx["weight_map"] = dict(sorted(full_weight_map.items()))

    total_size = 0
    for shard_name in set(full_weight_map.values()):
        shard_path = ckpt_dir / shard_name
        if shard_path.exists():
            total_size += shard_path.stat().st_size
    idx["metadata"] = {"total_size": total_size}

    with open(idx_path, "w") as f:
        json.dump(idx, f, indent=2)
    log.info("Updated index: %d keys, total size %.1f GB", len(full_weight_map), total_size / 1e9)


def main():
    parser = argparse.ArgumentParser(description="Repack bf16 MoE weights to NVFP4")
    parser.add_argument("--ckpt-dir", required=True, help="Path to the NVFP4 checkpoint")
    args = parser.parse_args()

    ckpt_dir = Path(args.ckpt_dir)
    shards = sorted(ckpt_dir.glob("model-*.safetensors"))
    log.info("Found %d shard(s) in %s", len(shards), ckpt_dir)

    calib_amax = _load_calibrated_input_amax(ckpt_dir)

    full_weight_map: dict[str, str] = {}
    total_t0 = time.time()

    for shard_path in shards:
        shard_map = repack_shard(shard_path, calib_amax)
        full_weight_map.update(shard_map)

    update_index(ckpt_dir, full_weight_map)

    elapsed = time.time() - total_t0
    log.info("Done in %.0f seconds.", elapsed)

    total_gb = sum(
        s.stat().st_size for s in shards if s.exists()
    ) / 1e9
    log.info("Total checkpoint size: %.1f GB", total_gb)


if __name__ == "__main__":
    main()
