# Enabled only by h3-prob/env.sh. Spawned Omni workers inherit this path.
from prob_attention import install

install()

# torch 2.10's generic allocator API does not dispatch to torch-npu post4.
# Route cache release through the registered NPU API in this NPU-only venv.
import torch

if hasattr(torch, "npu"):
    torch.accelerator.empty_cache = torch.npu.empty_cache

# The H3 NPU encoder calls SwiGlu through torch-npu, whose ACLNN binary
# excludes ascend910. Use its exact elementary definition on this SoC.
import torch_npu
from torch.nn import functional

_original_swiglu = torch_npu.npu_swiglu


def _prob_swiglu(x, dim=-1):
    if x.device.type == "npu" and torch.npu.get_soc_version() == 103:
        gate, up = x.chunk(2, dim=dim)
        from prob_layout_paths import contiguous

        return functional.silu(contiguous(gate, 'MLP_LAYOUT_CORE')) * contiguous(up, 'MLP_LAYOUT_CORE')
    return _original_swiglu(x, dim=dim)


torch_npu.npu_swiglu = _prob_swiglu

# The checkpoint video VAE calls Tensor.nan_to_num after SDPA. Its ProB
# NanToNum kernel is unavailable. Preserve exact replacements through CPU.
_original_nan_to_num = torch.Tensor.nan_to_num


def _prob_nan_to_num(x, nan=0.0, posinf=None, neginf=None):
    if x.device.type == "npu" and torch.npu.get_soc_version() == 103:
        return _original_nan_to_num(x.cpu(), nan=nan, posinf=posinf, neginf=neginf).to(x.device)
    return _original_nan_to_num(x, nan=nan, posinf=posinf, neginf=neginf)


torch.Tensor.nan_to_num = _prob_nan_to_num

# Separate opt-in from attention. Registered parameters and H3 interfaces stay BF16.
import os

from prob_layout_paths import install as install_layout_paths

install_layout_paths()

if (os.environ.get("H3_PROB_MODULATION_FP32_GATHER", "0") == "1"
        or os.environ.get("H3_PROB_MODULATION_FUSION", "off") != "off"):
    from prob_modulation import install as install_modulation

    install_modulation()

if (os.environ.get("H3_PROB_QKV_FP16", "0") == "1"
        or os.environ.get("H3_PROB_MLP_UP_FP16", "0") == "1"
        or os.environ.get("H3_PROB_MLP_DOWN_FP16", "0") == "1"
        or os.environ.get("H3_PROB_ATTN_OUT_FP16", "0") == "1"):
    from prob_linear import install as install_qkv_fp16

    install_qkv_fp16()

if os.environ.get("H3_PROB_DENOISE_TIMING_DIR"):
    from prob_denoise_timing import install as install_denoise_timing

    install_denoise_timing(os.environ["H3_PROB_DENOISE_TIMING_DIR"])

if os.environ.get("H3_PROB_T2VA_IDLE_CPU", "0") == "1":
    from prob_t2va_idle_cpu import install as install_t2va_idle_cpu

    install_t2va_idle_cpu()

if os.environ.get("H3_PROB_NATIVE_ATTN", "0") == "1":
    from prob_native_attention import install as install_native_attention

    install_native_attention()

if int(os.environ.get("H3_PROB_FINAL_NORM_CHUNK_ROWS", "0")) > 0:
    from prob_final_norm import install as install_final_norm

    install_final_norm()

if os.environ.get("H3_PROB_PRECOMPILED_NORM", "0") == "1":
    from prob_precompiled_norm import install as install_precompiled_norm
    install_precompiled_norm()

if (os.environ.get("H3_PROB_RUNTIME_MOVEMENT", "0") == "1"
        or os.environ.get("H3_PROB_RUNTIME_CAST", "0") == "1"):
    from prob_runtime_movement import install as install_runtime_movement
    install_runtime_movement()

if os.environ.get("H3_PROB_RUNTIME_ROPE", "0") == "1":
    from prob_runtime_rope import install as install_runtime_rope
    install_runtime_rope()

if os.environ.get("H3_PROB_CANN_CACHE_DIR"):
    torch_npu.npu.set_option({"ACL_OP_COMPILER_CACHE_MODE": "enable",
                              "ACL_OP_COMPILER_CACHE_DIR": os.environ["H3_PROB_CANN_CACHE_DIR"]})
