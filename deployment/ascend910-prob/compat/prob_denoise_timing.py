"""Opt-in synchronized wall timings of H3 DiT blocks without forward hooks."""

import functools
import importlib.abc
import importlib.machinery
import json
import os
import sys
import time
from pathlib import Path

import torch

_CALLS = {}
_TARGET = 'vllm_omni.diffusion.models.minimax_h3.minimax_h3_transformer'


def _wrap(module, label, directory):
    original = module.forward

    @functools.wraps(original)
    def forward(*args, **kwargs):
        source = args[0] if args else kwargs.get('x', kwargs.get('query'))
        if not isinstance(source, torch.Tensor) or source.device.type != 'npu':
            return original(*args, **kwargs)
        torch.npu.synchronize()
        started = time.perf_counter()
        started_unix = time.time()
        result = original(*args, **kwargs)
        torch.npu.synchronize()
        elapsed = time.perf_counter() - started
        call = _CALLS.get(label, 0) + 1
        _CALLS[label] = call
        record = {'pid': os.getpid(), 'device': source.device.index, 'label': label,
                  'call': call, 'started_at_unix': started_unix,
                  'seconds': elapsed, 'input_shape': list(source.shape),
                  'input_dtype': str(source.dtype),
                  'timing': 'Synchronized CPU wall time including device execution; nested rows overlap.'}
        with (directory / f'denoise-{os.getpid()}.jsonl').open('a') as stream:
            stream.write(json.dumps(record) + '\n')
        return result

    module.forward = forward


def _patch(model_module, directory):
    MiniMaxH3DiTBlock = model_module.MiniMaxH3DiTBlock
    if getattr(MiniMaxH3DiTBlock, '_prob_denoise_timing_installed', False):
        return
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    original = MiniMaxH3DiTBlock.__init__

    @functools.wraps(original)
    def initialize(block, *args, **kwargs):
        original(block, *args, **kwargs)
        prefix = block.attn._prefix.rsplit('.attn', 1)[0]
        modules = {
            'adaln': block.adaln_proj,
            'qkv': block.attn.qkv_proj,
            'attention_kernel': block.attn.attention,
            'attention_out': block.attn.out_proj,
            'attention_total': block.attn,
            'mlp_up_gate': block.mlp.fc1,
            'mlp_activation': block.mlp.act_fn,
            'mlp_down': block.mlp.fc2,
            'mlp_total': block.mlp,
            'block_total': block,
        }
        for name, module in modules.items():
            _wrap(module, prefix + '.' + name, directory)

    MiniMaxH3DiTBlock.__init__ = initialize
    MiniMaxH3DiTBlock._prob_denoise_timing_installed = True


class _Loader(importlib.abc.Loader):
    def __init__(self, original, directory):
        self.original = original
        self.directory = directory

    def create_module(self, spec):
        return self.original.create_module(spec)

    def exec_module(self, module):
        self.original.exec_module(module)
        _patch(module, self.directory)


class _Finder(importlib.abc.MetaPathFinder):
    def __init__(self, directory):
        self.directory = directory

    def find_spec(self, fullname, path, target=None):
        if fullname != _TARGET:
            return None
        spec = importlib.machinery.PathFinder.find_spec(fullname, path)
        if spec is not None and spec.loader is not None:
            spec.loader = _Loader(spec.loader, self.directory)
        return spec


def install(directory):
    # Import H3 only when the server itself needs it. Eagerly importing H3 in
    # sitecustomize also affects short-lived dependency-probe subprocesses.
    if _TARGET in sys.modules:
        _patch(sys.modules[_TARGET], directory)
    else:
        sys.meta_path.insert(0, _Finder(directory))
