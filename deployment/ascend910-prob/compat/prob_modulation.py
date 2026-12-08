"""Opt-in FP32 condition gathering for original-910 indexed modulation."""

import importlib.abc
import importlib.machinery
import os
import sys

import torch

_TARGET = 'vllm_omni.diffusion.layers.indexed_modulation'
_ROWS = 512


def _supported(x):
    return x.device.type == 'npu' and x.dtype == torch.bfloat16 and torch.npu.get_soc_version() == 103


def _chunks(count):
    for start in range(0, count, _ROWS):
        yield slice(start, min(count, start + _ROWS))


def _norm_affine(x, weight, shift, scale, indices, eps):
    values = x.float()
    normalized = values * torch.rsqrt(values.square().mean(-1, keepdim=True) + eps)
    normalized = normalized * weight
    return (normalized * (1.0 + scale.index_select(0, indices)) + shift.index_select(0, indices)).to(x.dtype)


def _patch(module):
    if getattr(module, '_prob_fp32_condition_gather_installed', False):
        return
    old_norm = module.rms_norm_indexed_scale_shift
    old_gate = module.indexed_gate
    old_combined = module.indexed_gate_rms_norm_scale_shift
    old_shift = module.indexed_scale_shift_

    def norm(x, weight, shift, scale, indices, eps):
        if not _supported(x):
            return old_norm(x, weight, shift, scale, indices, eps)
        output = torch.empty_like(x)
        if x.shape[0] == 0:
            return output
        # Conditions contain only a few rows; widen before gathering instead
        # of casting a [chunk_rows, hidden] gathered BF16 tensor every chunk.
        weight_f, shift_f, scale_f = weight.float(), shift.float(), scale.float()
        for rows in _chunks(x.shape[0]):
            output[rows].copy_(_norm_affine(x[rows], weight_f, shift_f, scale_f, indices[rows], eps))
        return output

    def gate(x, condition, other, indices):
        if not _supported(x):
            return old_gate(x, condition, other, indices)
        output = torch.empty_like(x)
        if x.shape[0] == 0:
            return output
        condition_f = condition.float()
        for rows in _chunks(x.shape[0]):
            values = x[rows].float() + condition_f.index_select(0, indices[rows]) * other[rows].float()
            output[rows].copy_(values.to(x.dtype))
        return output

    def combined(residual, condition, branch, weight, shift, scale, indices, eps):
        if not _supported(residual):
            return old_combined(residual, condition, branch, weight, shift, scale, indices, eps)
        residual_out, modulated_out = torch.empty_like(residual), torch.empty_like(residual)
        if residual.shape[0] == 0:
            return residual_out, modulated_out
        condition_f, weight_f, shift_f, scale_f = condition.float(), weight.float(), shift.float(), scale.float()
        for rows in _chunks(residual.shape[0]):
            selected = indices[rows]
            values = residual[rows].float() + condition_f.index_select(0, selected) * branch[rows].float()
            # Preserve the existing BF16 residual rounding before FP32 RMSNorm.
            updated = values.to(residual.dtype)
            residual_out[rows].copy_(updated)
            modulated_out[rows].copy_(_norm_affine(updated, weight_f, shift_f, scale_f, selected, eps))
        return residual_out, modulated_out

    def shift_inplace(x, shift, scale, indices):
        if not _supported(x):
            return old_shift(x, shift, scale, indices)
        if x.shape[0] == 0:
            return x
        shift_f, scale_f = shift.float(), scale.float()
        for rows in _chunks(x.shape[0]):
            values = x[rows].float() * (1.0 + scale_f.index_select(0, indices[rows]))
            x[rows].copy_((values + shift_f.index_select(0, indices[rows])).to(x.dtype))
        return x

    directory = os.environ.get('H3_PROB_MODULATION_AB_DIR')
    if directory:
        from prob_operator_ab import sampled_pair

        norm = sampled_pair(old_norm, norm, 'rms_norm_indexed_scale_shift', directory)
        gate = sampled_pair(old_gate, gate, 'indexed_gate', directory)
        combined = sampled_pair(old_combined, combined, 'indexed_gate_rms_norm_scale_shift', directory)
    module.rms_norm_indexed_scale_shift = norm
    module.indexed_gate = gate
    module.indexed_gate_rms_norm_scale_shift = combined
    module.indexed_scale_shift_ = shift_inplace
    module._prob_fp32_condition_gather_installed = True
    if os.environ.get('H3_PROB_MODULATION_FUSION', 'off') != 'off':
        from prob_modulation_fusion import patch

        patch(module)


class _Loader(importlib.abc.Loader):
    def __init__(self, original):
        self.original = original

    def create_module(self, spec):
        return self.original.create_module(spec)

    def exec_module(self, module):
        self.original.exec_module(module)
        _patch(module)


class _Finder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        if fullname != _TARGET:
            return None
        spec = importlib.machinery.PathFinder.find_spec(fullname, path)
        if spec is not None and spec.loader is not None:
            spec.loader = _Loader(spec.loader)
        return spec


def install():
    if _TARGET in sys.modules:
        _patch(sys.modules[_TARGET])
    else:
        sys.meta_path.insert(0, _Finder())
