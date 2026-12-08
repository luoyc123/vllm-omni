"""Move completed-stage DiT/text weights to CPU immediately before VAE."""

from __future__ import annotations

import functools
import importlib.abc
import importlib.machinery
import json
import os
import sys
import time
from pathlib import Path

import torch

TARGET = "vllm_omni.diffusion.models.minimax_h3.pipeline_minimax_h3"
OUT = Path(os.environ.get("H3_PROB_STAGE_RELEASE_DIR", "/tmp/h3-stage-release"))


def _memory(pipeline, stage):
    torch.npu.synchronize()
    free, total = torch.npu.mem_get_info()
    values = {
        "pid": os.getpid(),
        "device": torch.npu.current_device(),
        "stage": stage,
        "time": time.time(),
        "allocated_bytes": torch.npu.memory_allocated(),
        "reserved_bytes": torch.npu.memory_reserved(),
        "free_bytes": free,
        "total_bytes": total,
    }
    for name, module in (("transformer", pipeline.transformer),
                         ("text_model", pipeline.text_encoder.text_model)):
        amounts = {}
        for tensor in module.parameters():
            key = f"{tensor.device}/{tensor.dtype}"
            amounts[key] = amounts.get(key, 0) + tensor.numel() * tensor.element_size()
        values[name] = amounts
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / f"stage-release-{os.getpid()}.jsonl").open("a") as stream:
        stream.write(json.dumps(values) + "\n")


def _release(pipeline):
    _memory(pipeline, "before_release")
    torch.npu.synchronize()
    # No later request step uses these modules. Moving the local rank's shard
    # avoids any collective and preserves the TP topology during denoising.
    pipeline.transformer.to("cpu")
    pipeline.text_encoder.text_model.to("cpu")
    torch.npu.empty_cache()
    _memory(pipeline, "after_release")


def patch(module):
    cls = module.MiniMaxH3Pipeline
    if getattr(cls, "_prob_stage_release", False):
        return
    original = cls.decode

    @functools.wraps(original)
    def decode(pipeline, *args, **kwargs):
        _release(pipeline)
        return original(pipeline, *args, **kwargs)

    cls.decode = decode
    cls._prob_stage_release = True
    if int(os.environ.get("H3_PROB_FINAL_NORM_CHUNK_ROWS", "0")) > 0:
        from prob_final_norm import patch as patch_final_norm

        patch_final_norm(module)


class Loader(importlib.abc.Loader):
    def __init__(self, original):
        self.original = original

    def create_module(self, spec):
        return self.original.create_module(spec)

    def exec_module(self, module):
        self.original.exec_module(module)
        # The base sitecustomize registered the idle-CPU adapter's finder. Since
        # this finder wins, invoke that patch explicitly before this adapter.
        from prob_t2va_idle_cpu import patch as patch_idle
        patch_idle(module)
        patch(module)


class Finder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        if fullname != TARGET:
            return None
        spec = importlib.machinery.PathFinder.find_spec(fullname, path)
        if spec is not None and spec.loader is not None:
            spec.loader = Loader(spec.loader)
        return spec


def install():
    if TARGET in sys.modules:
        patch(sys.modules[TARGET])
    else:
        sys.meta_path.insert(0, Finder())
