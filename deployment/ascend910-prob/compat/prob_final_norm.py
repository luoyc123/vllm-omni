"""Opt-in row chunking of the original final-head RMSNorm."""

import functools
import json
import os
from pathlib import Path

import torch


def chunked_norm(original, source, rows):
    if (rows <= 0 or source.device.type != 'npu' or source.dtype != torch.bfloat16
            or source.ndim != 2 or source.shape[1] != 5376 or not source.is_contiguous()
            or source.shape[0] <= rows or torch.is_grad_enabled() or source.requires_grad
            or torch.npu.get_soc_version() != 103):
        return original(source)
    output = torch.empty_like(source)
    for start in range(0, source.shape[0], rows):
        output[start:start + rows].copy_(original(source[start:start + rows]))
    return output


def attach(pipeline):
    component = pipeline.transformer.final_layer.norm
    if getattr(component, '_prob_final_norm_chunked', False):
        return
    rows = int(os.environ.get('H3_PROB_FINAL_NORM_CHUNK_ROWS', '0'))
    if rows <= 0:
        return
    original = component.forward

    @functools.wraps(original)
    def forward(source, *args, **kwargs):
        if args or kwargs:
            return original(source, *args, **kwargs)
        verify = os.environ.get('H3_PROB_FINAL_NORM_VERIFY_DIR')
        expected = original(source).view(torch.int16).cpu() if verify else None
        actual = chunked_norm(original, source, rows)
        if verify:
            equal = torch.equal(expected, actual.view(torch.int16).cpu())
            directory = Path(verify)
            directory.mkdir(parents=True, exist_ok=True)
            record = {'rank': torch.npu.current_device(), 'rows': rows,
                      'shape': list(source.shape), 'bitwise_equal': equal}
            with (directory / f'rank-{torch.npu.current_device()}.jsonl').open('a') as stream:
                stream.write(json.dumps(record) + '\n')
            if not equal:
                raise AssertionError('Chunked final Norm differs from original')
        return actual

    component.forward = forward
    component._prob_final_norm_chunked = True


def patch(module):
    cls = module.MiniMaxH3Pipeline
    if getattr(cls, '_prob_final_norm_installed', False):
        return
    original = cls.forward

    @functools.wraps(original)
    def forward(pipeline, *args, **kwargs):
        attach(pipeline)
        return original(pipeline, *args, **kwargs)

    cls.forward = forward
    cls._prob_final_norm_installed = True


_TARGET = 'vllm_omni.diffusion.models.minimax_h3.pipeline_minimax_h3'


def install():
    import importlib.abc
    import sys

    if _TARGET in sys.modules:
        patch(sys.modules[_TARGET])
        return
    if any(getattr(finder, '_prob_final_norm_finder', False) for finder in sys.meta_path):
        return

    class Loader(importlib.abc.Loader):
        def __init__(self, original):
            self.original = original

        def create_module(self, spec):
            return self.original.create_module(spec)

        def exec_module(self, module):
            self.original.exec_module(module)
            patch(module)

    class Finder(importlib.abc.MetaPathFinder):
        _prob_final_norm_finder = True

        def find_spec(self, fullname, path, target=None):
            if fullname != _TARGET:
                return None
            remaining = sys.meta_path[sys.meta_path.index(self) + 1:]
            for finder in remaining:
                find = getattr(finder, 'find_spec', None)
                spec = find(fullname, path, target) if find else None
                if spec is not None:
                    if spec.loader is not None:
                        spec.loader = Loader(spec.loader)
                    return spec
            return None

    sys.meta_path.insert(0, Finder())
