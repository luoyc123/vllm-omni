"""Opt-in movement dispatch confined to H3 text and embedding construction."""

import contextlib
import functools
import importlib.abc
import os
import sys

import torch
from runtime_movement import runtime
from torch.overrides import TorchFunctionMode

_TARGETS = {
    'vllm_omni.diffusion.models.minimax_h3.encoder': [('MiniMaxH3Qwen3VLTextModel', 'forward', False)],
    'vllm_omni.diffusion.models.minimax_h3.minimax_h3_transformer': [('MiniMaxH3DiTModel', '_embed', True)],
}


class MovementMode(TorchFunctionMode):
    def __init__(self, valid_embed_indices=False):
        super().__init__()
        self.valid_embed_indices = valid_embed_indices

    def __torch_function__(self, function, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        if function in (torch.Tensor.contiguous, torch.Tensor.clone, torch.clone):
            source = args[0] if args else kwargs['input']
            memory_format = kwargs.get('memory_format', torch.preserve_format)
            if function == torch.Tensor.contiguous:
                memory_format = kwargs.get('memory_format', torch.contiguous_format)
                if source.is_contiguous(memory_format=memory_format):
                    return source
            if (runtime.supported(source) and
                    (memory_format == torch.contiguous_format or
                     (memory_format in (None, torch.preserve_format) and source.is_contiguous()))):
                return runtime.copy_view(source)
        if self.valid_embed_indices and function in (torch.Tensor.index_select, torch.index_select) and 'out' not in kwargs:
            source = args[0] if args else kwargs['input']
            dimension = args[1] if len(args) > 1 else kwargs['dim']
            indices = args[2] if len(args) > 2 else kwargs['index']
            return runtime.index_select_valid(source, dimension, indices)
        return function(*args, **kwargs)


def patch(module):
    for class_name, method_name, valid_embed_indices in _TARGETS.get(module.__name__, []):
        owner = getattr(module, class_name)
        original = getattr(owner, method_name)
        if getattr(original, '_prob_runtime_movement', False):
            continue

        def wrap(original, valid_embed_indices):
            @functools.wraps(original)
            def call(*args, **kwargs):
                movement = runtime.enabled()
                casts = os.environ.get('H3_PROB_RUNTIME_CAST', '0') == '1'
                if not (movement or casts) or torch.is_grad_enabled():
                    return original(*args, **kwargs)
                with contextlib.ExitStack() as stack:
                    if movement:
                        stack.enter_context(MovementMode(valid_embed_indices))
                    if casts:
                        from prob_runtime_cast import CastMode

                        stack.enter_context(CastMode())
                    return original(*args, **kwargs)
            call._prob_runtime_movement = True
            return call

        setattr(owner, method_name, wrap(original, valid_embed_indices))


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
        if fullname not in _TARGETS:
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
    for name in _TARGETS:
        if name in sys.modules:
            patch(sys.modules[name])
    if not any(isinstance(finder, _Finder) for finder in sys.meta_path):
        sys.meta_path.insert(0, _Finder())
