"""Opt-in local FP16 H3 DiT projections; keep registered BF16 weights."""

import functools
import json
import math
import os
import re

import torch
import torch.nn.functional as F
from prob_checks import DeferredChecks

_CHECK = os.environ.get("H3_PROB_QKV_FP16_CHECK", "1") == "1"
_DIAGNOSTICS = os.environ.get("H3_PROB_QKV_DIAGNOSTICS_DIR")
_QKV_ENABLED = os.environ.get("H3_PROB_QKV_FP16", "0") == "1"
_MLP_UP_ENABLED = os.environ.get("H3_PROB_MLP_UP_FP16", "0") == "1"
_MLP_UP_CHECK = os.environ.get("H3_PROB_MLP_UP_FP16_CHECK", "1") == "1"
_MLP_UP_DIAGNOSTICS = os.environ.get("H3_PROB_MLP_UP_DIAGNOSTICS_DIR")
_MLP_UP_REFERENCE = os.environ.get("H3_PROB_MLP_UP_REFERENCE_DIR")
_MLP_DOWN_ENABLED = os.environ.get("H3_PROB_MLP_DOWN_FP16", "0") == "1"
_MLP_DOWN_CHECK = os.environ.get("H3_PROB_MLP_DOWN_FP16_CHECK", "1") == "1"
_MLP_DOWN_DIAGNOSTICS = os.environ.get("H3_PROB_MLP_DOWN_DIAGNOSTICS_DIR")
_MLP_DOWN_REFERENCE = os.environ.get("H3_PROB_MLP_DOWN_REFERENCE_DIR")
_ATTN_OUT_ENABLED = os.environ.get("H3_PROB_ATTN_OUT_FP16", "0") == "1"
_ATTN_OUT_CHECK = os.environ.get("H3_PROB_ATTN_OUT_FP16_CHECK", "1") == "1"
_ATTN_OUT_DIAGNOSTICS = os.environ.get("H3_PROB_ATTN_OUT_DIAGNOSTICS_DIR")
_ATTN_OUT_REFERENCE = os.environ.get("H3_PROB_ATTN_OUT_REFERENCE_DIR")
_REPORTED = set()
_REFERENCED = set()
_ORIGINAL_LINEAR = F.linear


def _scaled_half(tensor, target, label, *, maximum=None, checks=None):
    wide = tensor.float()
    if checks is not None:
        checks.require_finite(wide, label)
    if maximum is None:
        maximum = float(wide.abs().max().item()) if wide.numel() else 0.0
    if not math.isfinite(maximum):
        raise FloatingPointError(f"ProB local FP16 linear: non-finite range in {label}")
    divisor = 2.0 ** max(0, math.ceil(math.log2(maximum / target))) if maximum > target else 1.0
    return (wide / divisor).to(torch.float16), divisor, maximum


def scaled_fp16_linear(x, weight, bias=None, *, prefix="standalone"):
    """FP16 matmul with conservative absolute-product bound and FP32 restore."""
    inner = weight.shape[-1]
    target = math.sqrt(8192.0 / inner)
    mlp_up = re.fullmatch(r"blocks\.\d+\.mlp\.fc1", prefix) is not None
    mlp_down = re.fullmatch(r"blocks\.\d+\.mlp\.fc2", prefix) is not None
    check_enabled = _MLP_DOWN_CHECK if mlp_down else (_MLP_UP_CHECK if mlp_up else _CHECK)
    diagnostics = _MLP_DOWN_DIAGNOSTICS if mlp_down else (_MLP_UP_DIAGNOSTICS if mlp_up else _DIAGNOSTICS)
    context = "ProB MLP down" if mlp_down else ("ProB MLP up/gate" if mlp_up else "ProB QKV")
    attn_out = re.fullmatch(r"blocks\.\d+\.attn\.out_proj", prefix) is not None
    if attn_out:
        check_enabled = _ATTN_OUT_CHECK
        diagnostics = _ATTN_OUT_DIAGNOSTICS
        context = "ProB attention output"
    checks = DeferredChecks(context) if check_enabled else None
    wh, ws, wmax = _scaled_half(weight, target, "weight", checks=checks)
    flat = x.reshape(-1, inner)
    input_maxima = [flat[start:start + 512].float().abs().max()
                    for start in range(0, flat.shape[0], 512)]
    input_maxima = torch.stack(input_maxima).cpu().tolist() if input_maxima else []
    output = torch.empty((*x.shape[:-1], weight.shape[0]), device=x.device, dtype=x.dtype)
    flat_output = output.reshape(-1, weight.shape[0])
    observed = {"pid": os.getpid(), "prefix": prefix, "input_shape": list(x.shape),
                "weight_shape": list(weight.shape), "registered_weight_dtype": str(weight.dtype),
                "matmul_dtype": "torch.float16", "restore_dtype": "torch.float32",
                "output_dtype": str(x.dtype), "weight_absmax": wmax, "weight_divisor": ws,
                "input_absmax": 0.0, "input_divisors": [], "half_output_absmax": 0.0,
                "restored_output_absmax": 0.0, "checks_enabled": check_enabled}
    report = diagnostics and prefix not in _REPORTED
    half_maxima = []
    restored_maxima = []
    for start in range(0, flat.shape[0], 512):
        end = min(start + 512, flat.shape[0])
        xh, xs, xmax = _scaled_half(flat[start:end], target, f"input at chunk {start}",
                                  maximum=input_maxima[start // 512], checks=checks)
        half_output = _ORIGINAL_LINEAR(xh, wh)
        if checks is not None:
            checks.require_finite(half_output, f"FP16 product at chunk {start}", fp16_range=True)
        restored = half_output.float() * (xs * ws)
        if bias is not None:
            restored = restored + bias.float()
        if checks is not None:
            checks.require_finite(restored, f"restored FP32 output at chunk {start}")
        converted = restored.to(x.dtype)
        if checks is not None:
            checks.require_finite(converted, f"model output at chunk {start}")
        flat_output[start:end].copy_(converted)
        if report:
            observed["input_absmax"] = max(observed["input_absmax"], xmax)
            observed["input_divisors"].append(xs)
            half_maxima.append(half_output.float().abs().max())
            restored_maxima.append(restored.abs().max())
    if checks is not None:
        checks.finish()
    if (_MLP_UP_REFERENCE and mlp_up and x.device.index == 0
            and prefix not in _REPORTED
            and prefix in {"blocks.0.mlp.fc1", "blocks.25.mlp.fc1", "blocks.49.mlp.fc1"}):
        from prob_linear_reference import validate_mlp_up

        validate_mlp_up(x, weight, bias, output, prefix, _MLP_UP_REFERENCE)
    if (_MLP_DOWN_REFERENCE and mlp_down and x.device.index == 0
            and prefix not in _REFERENCED
            and prefix in {"blocks.0.mlp.fc2", "blocks.25.mlp.fc2", "blocks.49.mlp.fc2"}):
        from prob_linear_reference import validate_mlp_down

        validate_mlp_down(x, weight, bias, output, prefix, _MLP_DOWN_REFERENCE)
        _REFERENCED.add(prefix)
    if (_ATTN_OUT_REFERENCE and attn_out and x.device.index == 0
            and prefix not in _REFERENCED
            and prefix in {"blocks.0.attn.out_proj", "blocks.25.attn.out_proj", "blocks.49.attn.out_proj"}):
        from prob_linear_reference import validate_row_projection

        validate_row_projection(x, weight, bias, output, prefix, _ATTN_OUT_REFERENCE,
                                stem="attention-out", context=context)
        _REFERENCED.add(prefix)
    if report:
        if half_maxima:
            observed["half_output_absmax"], observed["restored_output_absmax"] = torch.stack(
                [torch.stack(values).max() for values in (half_maxima, restored_maxima)]
            ).cpu().tolist()
        os.makedirs(diagnostics, exist_ok=True)
        stem = "mlp-down" if mlp_down else ("mlp-up" if mlp_up else "qkv")
        if attn_out:
            stem = "attention-out"
        with open(os.path.join(diagnostics, f"{stem}-{os.getpid()}.jsonl"), "a") as stream:
            stream.write(json.dumps(observed) + "\n")
        _REPORTED.add(prefix)
    return output


def install():
    from vllm.model_executor.layers.linear import UnquantizedLinearMethod

    if getattr(UnquantizedLinearMethod, "_prob_qkv_fp16_installed", False):
        return
    original = UnquantizedLinearMethod.apply

    @functools.wraps(original)
    def apply(method, layer, x, bias=None):
        prefix = getattr(layer, "prefix", "")
        selected = ((_QKV_ENABLED and re.fullmatch(r"blocks\.\d+\.attn\.qkv_proj", prefix))
                    or (_MLP_UP_ENABLED and re.fullmatch(r"blocks\.\d+\.mlp\.fc1", prefix))
                    or (_MLP_DOWN_ENABLED and re.fullmatch(r"blocks\.\d+\.mlp\.fc2", prefix))
                    or (_ATTN_OUT_ENABLED and re.fullmatch(r"blocks\.\d+\.attn\.out_proj", prefix)))
        if (selected
                and x.device.type == "npu" and torch.npu.get_soc_version() == 103
                and x.dtype == torch.bfloat16 and layer.weight.dtype == torch.bfloat16
                and type(method) is UnquantizedLinearMethod):
            return scaled_fp16_linear(x, layer.weight, bias, prefix=prefix)
        return original(method, layer, x, bias)

    UnquantizedLinearMethod.apply = apply
    UnquantizedLinearMethod._prob_qkv_fp16_installed = True
