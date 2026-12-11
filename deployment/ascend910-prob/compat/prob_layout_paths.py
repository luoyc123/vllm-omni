import functools
import importlib.abc
import importlib.machinery
import os
import sys

import torch

from prob_layout_io import enabled

_TARGET = 'vllm_omni.diffusion.layers.fused_qk_norm_rope'


def contiguous(source, flag):
    if not enabled(flag) or source.dtype != torch.bfloat16 or source.device.type != 'npu':
        return source.contiguous()
    from bf16_io.runtime import copy_view

    return copy_view(source)


def patch(module):
    if getattr(module, '_prob_layout_io_installed', False):
        return
    old_norm = module._npu_qk_norm_rope
    old_rope = module._npu_apply_rope_table

    @functools.wraps(old_norm)
    def norm(q, k, q_weight, k_weight, rope_table, eps, rotary_dim):
        if not enabled('QK_LAYOUT_CORE'):
            return old_norm(q, k, q_weight, k_weight, rope_table, eps, rotary_dim)
        q = contiguous(q, 'QK_LAYOUT_CORE')
        k = contiguous(k, 'QK_LAYOUT_CORE')
        return old_norm(q, k, q_weight, k_weight, rope_table, eps, rotary_dim)

    @functools.wraps(old_rope)
    def rope(source, rope_table, rotary_dim):
        if os.environ.get('H3_PROB_RUNTIME_ROPE', '0') == '1':
            from prob_runtime_rope import dit_forward, dit_supported

            if dit_supported(source, rope_table, rotary_dim):
                return dit_forward(source, rope_table)
        if (not enabled('QK_LAYOUT_CORE') or source.device.type != 'npu' or source.dtype != torch.bfloat16
                or source.ndim != 3 or source.shape[-1] != 128 or rotary_dim != 96):
            return old_rope(source, rope_table, rotary_dim)
        from bf16_io.runtime import copy_view

        selected = copy_view(source[..., :rotary_dim])
        rotated = old_rope(selected, rope_table, rotary_dim)
        output = torch.empty_like(source)
        rows = source.shape[0] * source.shape[1]
        output_rows = output.view(rows, 128)
        rotated_rows = rotated.reshape(rows, rotary_dim)
        source_rows = source.reshape(rows, 128)
        copy_view(rotated_rows, output_rows[:, :rotary_dim])
        copy_view(source_rows[:, rotary_dim:], output_rows[:, rotary_dim:])
        return output

    module._npu_qk_norm_rope = norm
    module._npu_apply_rope_table = rope
    module._prob_layout_io_installed = True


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
        spec = importlib.machinery.PathFinder.find_spec(fullname, path)
        if spec is not None and spec.loader is not None:
            spec.loader = _Loader(spec.loader)
        return spec


def install():
    if _TARGET in sys.modules:
        patch(sys.modules[_TARGET])
    else:
        sys.meta_path.insert(0, _Finder())
