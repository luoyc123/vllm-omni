"""Local inference fallback for Ascend910ProB (runtime SoC 103).

Remove when torch-npu SDPA supports this device. No A2 kernels are used.
"""

import json
import math
import os

import torch
import torch.nn.functional as F
from prob_checks import DeferredChecks

_ORIGINAL_SDPA = F.scaled_dot_product_attention
_FP16_COMPUTE = os.environ.get("H3_PROB_ATTN_FP16", "0") == "1"
_CHECK_FP16 = os.environ.get("H3_PROB_ATTN_FP16_CHECK", "0") == "1"
_DIAGNOSTICS_DIR = os.environ.get("H3_PROB_ATTN_DIAGNOSTICS_DIR")
_OBSERVED_SHAPES = set()


def _qk_scaled_half(tensor, label, checks=None):
    # Bound each operand by 8. For H3 head_dim=128, the absolute dot-product
    # bound is then 8192, even before the normal attention scale is applied.
    # Powers of two avoid introducing a general rescaling rounding error.
    wide = tensor.float()
    maximum = float(wide.abs().max().item()) if tensor.numel() else 0.0
    if not math.isfinite(maximum):
        raise FloatingPointError(f"ProB FP16 attention: non-finite {label} input")
    divisor = 2.0 ** max(0, math.ceil(math.log2(maximum / 8.0))) if maximum > 8.0 else 1.0
    result = (wide / divisor).to(torch.float16)
    if checks is not None:
        checks.require_finite(result, label + " after scaling", fp16_range=True)
    return result, divisor, maximum


def scaled_dot_product_attention(
    query,
    key,
    value,
    attn_mask=None,
    dropout_p=0.0,
    is_causal=False,
    scale=None,
    enable_gqa=False,
):
    if query.device.type != "npu" or torch.npu.get_soc_version() != 103:
        return _ORIGINAL_SDPA(
            query,
            key,
            value,
            attn_mask=attn_mask,
            dropout_p=dropout_p,
            is_causal=is_causal,
            scale=scale,
            enable_gqa=enable_gqa,
        )
    if dropout_p:
        raise NotImplementedError(
            "ProB attention fallback is inference-only; dropout must be zero"
        )
    if is_causal and attn_mask is not None:
        raise ValueError("Specify either causal attention or an explicit mask")
    if enable_gqa:
        if key.shape[-3] != value.shape[-3] or query.shape[-3] % key.shape[-3]:
            raise ValueError("GQA requires matching KV heads that divide query heads")
        repeats = query.shape[-3] // key.shape[-3]
        key = key.repeat_interleave(repeats, dim=-3)
        value = value.repeat_interleave(repeats, dim=-3)
    factor = query.shape[-1] ** -0.5 if scale is None else scale
    output_dtype = query.dtype
    fp16_compute = _FP16_COMPUTE and all(
        tensor.dtype == torch.bfloat16 for tensor in (query, key, value)
    )
    shape_key = (tuple(query.shape), tuple(key.shape), tuple(value.shape))
    record = None
    checks = DeferredChecks("ProB FP16 attention") if fp16_compute and _CHECK_FP16 else None
    qk_maxima = []
    pv_maxima = []
    qk_restore_scale = 1.0
    pv_restore_scale = 1.0
    if fp16_compute:
        # Keep the model's BF16 interface; opt in only for the two matmuls.
        # This narrows the exponent range, so validation must check real activations.
        original_qkv = (query, key, value)
        query, q_divisor, q_maximum = _qk_scaled_half(query, "Q", checks)
        key, k_divisor, k_maximum = _qk_scaled_half(key, "K", checks)
        value, v_divisor, v_maximum = _qk_scaled_half(value, "V", checks)
        qk_restore_scale = q_divisor * k_divisor
        pv_restore_scale = v_divisor
        if _DIAGNOSTICS_DIR and shape_key not in _OBSERVED_SHAPES:
            record = {
                "pid": os.getpid(), "qkv_shapes": [list(t.shape) for t in original_qkv],
                "input_dtype": str(output_dtype), "matmul_input_dtype": "torch.float16",
                "softmax_dtype": "torch.float32", "output_dtype": str(output_dtype),
                "q_divisor": q_divisor, "k_divisor": k_divisor, "v_divisor": v_divisor,
                "qkv_absmax": [q_maximum, k_maximum, v_maximum],
                "qk_fp16_absmax": 0.0, "pv_fp16_absmax": 0.0,
            }
    outputs = []
    direct_output = None
    use_direct = False
    if fp16_compute and checks is not None and os.environ.get("H3_PROB_ATTN_DIRECT_STORE", "1") == "1":
        from prob_direct_output import enabled, prepare, store
        use_direct = enabled(query, value, fp16_compute, output_dtype) and not key.requires_grad
    key_t = key.transpose(-1, -2)
    for start in range(0, query.shape[-2], 128):
        end = min(start + 128, query.shape[-2])
        qk = torch.matmul(query[..., start:end, :], key_t)
        if checks is not None:
            checks.require_finite(qk, f"QK result before scale at chunk {start}", fp16_range=True)
        if record is not None and qk.numel():
            qk_maxima.append(qk.abs().max().float())
        scores = qk.float() * (factor * qk_restore_scale)
        if checks is not None:
            checks.require_finite(scores, f"restored FP32 scores at chunk {start}")
        if is_causal:
            rows = torch.arange(start, end, device=query.device).unsqueeze(-1)
            cols = torch.arange(key.shape[-2], device=query.device).unsqueeze(0)
            scores = scores.masked_fill(cols > rows, float("-inf"))
        elif attn_mask is not None:
            mask = attn_mask
            if mask.ndim >= 2 and mask.shape[-2] != 1:
                mask = mask[..., start:end, :]
            if mask.dtype == torch.bool:
                scores = scores.masked_fill(~mask, float("-inf"))
            else:
                scores = scores + mask
        # Fully masked rows have a zero output under SDPA's public contract.
        probs = torch.softmax(scores, dim=-1)
        probs = torch.where(probs == probs, probs, torch.zeros_like(probs))  # noqa: PLR0124
        pv = torch.matmul(probs.to(value.dtype), value)
        if fp16_compute:
            # Restore the V scale in FP32; the returned model interface stays BF16.
            pv = pv.float() * pv_restore_scale
        if checks is not None:
            checks.require_finite(pv, f"restored PV result at chunk {start}")
        if record is not None and pv.numel():
            pv_maxima.append(pv.abs().max())
        if use_direct:
            if direct_output is None:
                shape = list(pv.shape)
                shape[-2] = query.shape[-2]
                prepare(math.prod(shape[:-2]), shape[-2], shape[-1])
                direct_output = torch.empty(shape, device=pv.device, dtype=output_dtype)
            store(pv.contiguous(), direct_output, start)
        else:
            outputs.append(pv.to(output_dtype) if fp16_compute else pv)
    result = direct_output if use_direct else torch.cat(outputs, dim=-2)
    if checks is not None:
        checks.finish()
    if record is not None:
        maxima = [torch.stack(values).max() for values in (qk_maxima, pv_maxima) if values]
        if len(maxima) == 2:
            record["qk_fp16_absmax"], record["pv_fp16_absmax"] = torch.stack(maxima).cpu().tolist()
        record["finite_checks_enabled"] = _CHECK_FP16
        record["direct_store"] = use_direct
        record["direct_store_writes"] = (query.shape[-2] + 127) // 128 if use_direct else 0
        os.makedirs(_DIAGNOSTICS_DIR, exist_ok=True)
        with open(os.path.join(_DIAGNOSTICS_DIR, f"attention-{os.getpid()}.jsonl"), "a") as stream:
            stream.write(json.dumps(record) + "\n")
        _OBSERVED_SHAPES.add(shape_key)
    return result


def install():
    F.scaled_dot_product_attention = scaled_dot_product_attention
