import importlib.util
import os
from pathlib import Path
import sys

import torch

_FUSIONS = {}


def _fusion():
    key = (os.getpid(), torch.npu.current_device())
    if key not in _FUSIONS:
        package_name = 'prob_modulation_fusion_kernels'
        if package_name not in sys.modules:
            directory = Path(__file__).resolve().parent / 'modulation_fusion'
            spec = importlib.util.spec_from_file_location(package_name, directory / '__init__.py',
                                                          submodule_search_locations=[str(directory)])
            package = importlib.util.module_from_spec(spec)
            sys.modules[package_name] = package
            spec.loader.exec_module(package)
        from prob_modulation_fusion_kernels.fusion import Fusion

        _FUSIONS[key] = Fusion()
    return _FUSIONS[key]


def _supported(source, indices):
    return (source.device.type == 'npu' and source.dtype == torch.bfloat16 and source.ndim == 2
            and source.is_contiguous() and source.shape[0] > 0 and source.shape[0] % 8 == 0
            and source.shape[1] > 0 and source.shape[1] % 256 == 0 and source.data_ptr() % 32 == 0
            and indices.dtype == torch.int64 and indices.device == source.device
            and indices.shape == source.shape[:1] and indices.is_contiguous() and indices.data_ptr() % 32 == 0
            and not torch.is_grad_enabled() and not source.requires_grad
            and torch.npu.current_device() == source.device.index and torch.npu.get_soc_version() == 103)


def _parameter(tensor, source):
    return (tensor.device == source.device and tensor.dtype == torch.bfloat16
            and tensor.data_ptr() % 32 == 0)


def _condition(tensor, source):
    return (_parameter(tensor, source) and tensor.ndim == 2 and tensor.shape[0] > 0
            and tensor.shape[1] == source.shape[1] and tensor.stride(1) == 1
            and tensor.stride(0) >= source.shape[1] and tensor.stride(0) % 16 == 0)


def _norm_supported(source, weight, shift, scale, indices):
    return (_supported(source, indices) and _parameter(weight, source)
            and weight.shape == source.shape[1:] and weight.is_contiguous()
            and _condition(shift, source) and _condition(scale, source)
            and shift.shape == scale.shape and shift.stride() == scale.stride())


def _gate_supported(source, condition, branch, indices):
    return (_supported(source, indices) and _condition(condition, source)
            and _parameter(branch, source) and branch.shape == source.shape and branch.is_contiguous())


def patch(module):
    mode = os.environ.get('H3_PROB_MODULATION_FUSION', 'off')
    if mode == 'off' or getattr(module, '_prob_modulation_fusion_installed', False):
        return
    if mode not in {'gate', 'norm1', 'all'}:
        raise ValueError('H3_PROB_MODULATION_FUSION must be off, gate, norm1 or all')
    old_gate = module.indexed_gate
    old_norm = module.rms_norm_indexed_scale_shift
    old_combined = module.indexed_gate_rms_norm_scale_shift

    def gate(source, condition, branch, indices):
        if not _gate_supported(source, condition, branch, indices):
            return old_gate(source, condition, branch, indices)
        return _fusion().gate(source, condition, branch, indices)

    def norm(source, weight, shift, scale, indices, eps):
        if not _norm_supported(source, weight, shift, scale, indices):
            return old_norm(source, weight, shift, scale, indices, eps)
        return _fusion().norm(source, weight, shift, scale, indices, eps)

    def combined(source, condition, branch, weight, shift, scale, indices, eps):
        if (not _gate_supported(source, condition, branch, indices)
                or not _norm_supported(source, weight, shift, scale, indices)):
            return old_combined(source, condition, branch, weight, shift, scale, indices, eps)
        return _fusion().combined(source, condition, branch, weight, shift, scale, indices, eps)

    module.indexed_gate = gate
    if mode in {'norm1', 'all'}:
        module.rms_norm_indexed_scale_shift = norm
    if mode == 'all':
        module.indexed_gate_rms_norm_scale_shift = combined
    module._prob_modulation_fusion_installed = True
