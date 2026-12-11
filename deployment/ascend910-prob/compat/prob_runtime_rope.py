"""Opt-in H3 RoPE hooks with runtime-length kernels and guarded fallbacks."""

import functools
import importlib.abc
import importlib.util
import os
import sys

from prob_layout_io import enabled as layout_enabled
from runtime_rope import runtime

_TARGET = 'vllm_omni.platforms.npu.models.minimax_h3'
_MINDIESD_INSTALLED = importlib.util.find_spec('mindiesd') is not None


def enabled():
    return os.environ.get('H3_PROB_RUNTIME_ROPE', '0') == '1'


def text_supported(source, cosine, sine, unsqueeze_dim):
    return (unsqueeze_dim == 1 and source.ndim == 4 and source.shape[0] * source.shape[1] <= source.shape[2] * 8
            and runtime.supported(source, cosine, sine, 128, True))


def dit_supported(source, table, rotary_dim):
    return (layout_enabled('QK_LAYOUT_CORE') and not _MINDIESD_INSTALLED
            and rotary_dim == 96 and source.ndim == 3 and source.shape[-1] == 128
            and table.ndim == 2 and tuple(table.shape) == (source.shape[0], 96)
            and runtime.supported(source.unsqueeze(0), table[:, :48].unsqueeze(0), table[:, 48:].unsqueeze(0), 96, False))


def dit_forward(source, table):
    return runtime.forward(source.unsqueeze(0), table[:, :48].unsqueeze(0), table[:, 48:].unsqueeze(0),
                           96, head_first=False).squeeze(0)


def patch(module):
    original = module.npu_rotary_mul_with_bsnd_fallback
    if getattr(original, '_prob_runtime_rope', False):
        return

    @functools.wraps(original)
    def call(source, cosine, sine, unsqueeze_dim):
        if enabled() and text_supported(source, cosine, sine, unsqueeze_dim):
            return runtime.forward(source, cosine, sine, 128, head_first=True)
        return original(source, cosine, sine, unsqueeze_dim)

    call._prob_runtime_rope = True
    module.npu_rotary_mul_with_bsnd_fallback = call


class _Loader(importlib.abc.Loader):
    def __init__(self, original):
        self.original = original

    def create_module(self, spec):
        return self.original.create_module(spec)

    def exec_module(self, module):
        self.original.exec_module(module)
        patch(module)


class _Finder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        if fullname != _TARGET:
            return None
        position = sys.meta_path.index(self)
        for finder in sys.meta_path[position + 1:]:
            find_spec = getattr(finder, 'find_spec', None)
            if find_spec is None:
                continue
            spec = find_spec(fullname, path, target)
            if spec is not None:
                if spec.loader is not None:
                    spec.loader = _Loader(spec.loader)
                return spec
        return None


def install():
    if _TARGET in sys.modules:
        patch(sys.modules[_TARGET])
    if not any(isinstance(finder, _Finder) for finder in sys.meta_path):
        sys.meta_path.insert(0, _Finder())
