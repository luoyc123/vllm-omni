"""Opt-in native C100 SDPA routing before quadratic mask materialization."""
import contextlib
import contextvars
import functools
import importlib.abc
import importlib.machinery
import json
import os
from pathlib import Path
import sys
import threading
import time

import torch

ROOT = Path(__file__).resolve().parent.parent
TARGET = 'vllm_omni.diffusion.attention.backends.sdpa'
_OPERATORS = {}
_LOCK = threading.RLock()
_OVERRIDE = contextvars.ContextVar('prob_native_attention_enabled', default=None)
_MODULES = {}
COUNTS = {'native': 0, 'fallback': 0}


@contextlib.contextmanager
def mode_override(enabled):
    token = _OVERRIDE.set(enabled)
    try:
        yield
    finally:
        _OVERRIDE.reset(token)


def enabled():
    override = _OVERRIDE.get()
    return os.environ.get('H3_PROB_NATIVE_ATTN', '0') == '1' if override is None else override


def _module():
    variant = os.environ.get('H3_PROB_NATIVE_ROWMAX', 'off')
    if variant not in {'off', 'row_native_transpose_tree_offsets', 'postmax_vector_broadcast', 'query64_split'}:
        raise ValueError('Unsupported Attention variant')
    if variant not in _MODULES:
        if variant == 'off':
            from native_attention import native_operator
            _MODULES[variant] = native_operator
        else:
            from native_attention import optimized_operator
            _MODULES[variant] = optimized_operator
    return _MODULES[variant]


def _record(status, **fields):
    COUNTS[status] += 1
    directory = os.environ.get('H3_PROB_NATIVE_DIAGNOSTICS_DIR')
    if directory:
        destination = Path(directory)
        destination.mkdir(parents=True, exist_ok=True)
        record = {'pid': os.getpid(), 'rank': os.environ.get('RANK'), 'time': time.time(),
                  'device': torch.npu.current_device(), 'status': status, 'count': COUNTS[status], **fields}
        with (destination / f'native-{os.getpid()}.jsonl').open('a') as stream:
            stream.write(json.dumps(record) + '\n')


def _eligible(query, key, value, causal, metadata):
    if (causal or torch.is_grad_enabled() or query.device.type != 'npu' or torch.npu.get_soc_version() != 103
            or any(tensor.requires_grad or tensor.dtype != torch.bfloat16 or tensor.device != query.device
                   or tensor.ndim != 4 for tensor in (query, key, value))):
        return None
    if (query.shape[0] != 1 or key.shape[0] != 1 or value.shape[0] != 1
            or not 128 <= query.shape[1] <= 37760 or not 512 <= key.shape[1] <= 37760
            or key.shape[1] != value.shape[1] or not 1 <= query.shape[2] <= 8
            or query.shape[2] != key.shape[2] or key.shape[2] != value.shape[2]
            or any(tensor.shape[-1] != 128 for tensor in (query, key, value))
            or query.device.index != torch.npu.current_device()):
        return None
    mask = None if metadata is None else metadata.attn_mask
    if mask is None:
        return key.shape[1]
    extra = getattr(metadata, 'extra', {}) or {}
    valid = extra.get('valid_kv_length')
    if (isinstance(valid, bool) or not isinstance(valid, int) or not 0 <= valid <= key.shape[1]
            or mask.dtype != torch.bool or tuple(mask.shape) != (1, key.shape[1])
            or mask.device != query.device):
        return None
    expected = torch.arange(key.shape[1], device=key.device).reshape(1, -1) < valid
    if not bool((mask == expected).all().item()):
        return None
    return valid


def run(implementation, query, key, value, metadata, original):
    if not enabled():
        return original(implementation, query, key, value, metadata)
    valid_keys = _eligible(query, key, value, implementation.causal, metadata)
    if valid_keys is None:
        _record('fallback', query_shape=list(query.shape), key_shape=list(key.shape))
        return original(implementation, query, key, value, metadata)
    shape = (query.shape[2], query.shape[1], key.shape[1], valid_keys)
    cache_key = (os.getpid(), query.device.index, os.environ.get('H3_PROB_NATIVE_ROWMAX', 'off'), *shape)
    with _LOCK:
        if cache_key not in _OPERATORS:
            _OPERATORS[cache_key] = _module().NativeAttention(*shape)
        operator = _OPERATORS[cache_key]
    output = operator(*(tensor.permute(0, 2, 1, 3) for tensor in (query, key, value)),
                      scale=implementation.softmax_scale,
                      direct_store=os.environ.get('H3_PROB_ATTN_DIRECT_STORE', '1') == '1')
    if (os.environ.get('H3_PROB_NATIVE_VALIDATE', '0') == '1' and query.device.index == 0
            and COUNTS['native'] + 1 in {1, 26, 50}):
        began = time.perf_counter()
        start = min((COUNTS['native'] // 25) * max(128, query.shape[1] // 2), max(0, query.shape[1] - 128))
        selected = query[:, start:start + 128]
        expected_output = original(implementation, selected, key, value, metadata).float().cpu()
        actual_output = output.permute(0, 2, 1, 3)[:, start:start + 128].float().cpu()
        relative = float((actual_output - expected_output).norm() / expected_output.norm().clamp_min(1e-20))
        if not torch.isfinite(actual_output).all() or relative > .005:
            raise FloatingPointError(f'Native attention real-layer reference mismatch: {relative}')
        from prob_attention import _ORIGINAL_SDPA
        cpu = _ORIGINAL_SDPA(selected[:, :, :1].permute(0, 2, 1, 3).float().cpu(),
                            key[:, :valid_keys, :1].permute(0, 2, 1, 3).float().cpu(),
                            value[:, :valid_keys, :1].permute(0, 2, 1, 3).float().cpu(),
                            scale=implementation.softmax_scale) if valid_keys else torch.zeros_like(actual_output[:, :, :1].permute(0, 2, 1, 3))
        actual_head = actual_output[:, :, :1].permute(0, 2, 1, 3)
        cpu_relative = float((actual_head - cpu).norm() / cpu.norm().clamp_min(1e-20))
        if cpu_relative > .02:
            raise FloatingPointError(f'Native attention CPU reference mismatch: {cpu_relative}')
        directory = Path(os.environ.get('H3_PROB_NATIVE_DIAGNOSTICS_DIR', str(ROOT / 'logs/native-validation')))
        directory.mkdir(parents=True, exist_ok=True)
        with (directory / f'validation-{os.getpid()}.jsonl').open('a') as stream:
            stream.write(json.dumps({'call': COUNTS['native'] + 1, 'query_start': start,
                'relative_rms_vs_retained': relative, 'relative_rms_vs_cpu': cpu_relative,
                'seconds': time.perf_counter() - began, 'passed': True}) + '\n')
    _record('native', query_shape=list(query.shape), key_shape=list(key.shape), valid_keys=valid_keys)
    return output.permute(0, 2, 1, 3)


def _patch(module):
    implementation = module.SDPAImpl
    if getattr(implementation, '_prob_native_installed', False):
        return
    original = implementation.forward_npu

    @functools.wraps(original)
    def forward(instance, query, key, value, attn_metadata=None):
        return run(instance, query, key, value, attn_metadata, original)

    implementation.forward_npu = forward
    implementation._prob_native_installed = True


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
        if fullname != TARGET:
            return None
        spec = importlib.machinery.PathFinder.find_spec(fullname, path)
        if spec is not None and spec.loader is not None:
            spec.loader = _Loader(spec.loader)
        return spec


def install():
    if TARGET in sys.modules:
        _patch(sys.modules[TARGET])
    else:
        sys.meta_path.insert(0, _Finder())


def close():
    with _LOCK:
        device = torch.npu.current_device()
        for key, operator in list(_OPERATORS.items()):
            if key[:2] == (os.getpid(), device):
                operator.close()
                del _OPERATORS[key]
