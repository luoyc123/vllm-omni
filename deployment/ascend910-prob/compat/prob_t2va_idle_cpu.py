"""Opt-in CPU placement of components unused by pure T2VA experiments."""

import functools
import importlib.abc
import importlib.machinery
import json
import os
import sys
import time
from pathlib import Path

import torch


TARGET = 'vllm_omni.diffusion.models.minimax_h3.pipeline_minimax_h3'


def idle_modules(pipeline):
    modules = {'text_encoder.vision': pipeline.text_encoder.vision}
    for component, names in [('video_vae', ['encoder', 'quant_conv']),
                             ('audio_vae', ['encoder', 'pre_block', 'mean_proj'])]:
        model = getattr(pipeline, component).model
        for name in names:
            module = getattr(model, name, None)
            if module is not None:
                modules[component + '.' + name] = module
    return modules


def assert_cpu_idle(pipeline):
    for name, module in idle_modules(pipeline).items():
        for tensor in [*module.parameters(), *module.buffers()]:
            if tensor.device.type != 'cpu':
                raise RuntimeError(f'T2VA idle component moved off CPU: {name}, {tensor.device}')


def record(pipeline, stage):
    assert_cpu_idle(pipeline)
    torch.npu.synchronize()
    free_bytes, total_bytes = torch.npu.mem_get_info()
    selected = idle_modules(pipeline)
    selected.update({'text_encoder.language': pipeline.text_encoder.text_model,
                     'video_vae.decoder': pipeline.video_vae.model.decoder,
                     'audio_vae.decoder': pipeline.audio_vae.model.decoder})
    selected['dit'] = pipeline.transformer
    placement = {}
    for name, module in selected.items():
        amounts = {}
        for tensor in module.parameters():
            key = str(tensor.device) + '/' + str(tensor.dtype)
            amounts[key] = amounts.get(key, 0) + tensor.numel() * tensor.element_size()
        placement[name] = amounts
    value = {'pid': os.getpid(), 'device': torch.npu.current_device(),
             'stage': stage, 'time': time.time(), 'parameters': placement,
             'allocated_bytes': torch.npu.memory_allocated(),
             'reserved_bytes': torch.npu.memory_reserved(),
             'free_bytes': free_bytes, 'total_bytes': total_bytes}
    directory = Path(os.environ['H3_PROB_T2VA_IDLE_DIAGNOSTICS_DIR'])
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / f'placement-{os.getpid()}.jsonl').open('a') as stream:
        stream.write(json.dumps(value) + '\n')


def reject_idle_forward(module, args):
    raise RuntimeError('T2VA-only CPU-idle experiment cannot execute reference media encoders.')


def patch(module):
    pipeline_class = module.MiniMaxH3Pipeline
    if getattr(pipeline_class, '_prob_t2va_idle_cpu', False):
        return
    original_initialize = pipeline_class.__init__
    original_forward = pipeline_class.forward
    original_decode = pipeline_class.decode

    @functools.wraps(original_initialize)
    def initialize(pipeline, *args, **kwargs):
        original_initialize(pipeline, *args, **kwargs)
        if pipeline.device.type != 'npu':
            raise RuntimeError('CPU-idle experiment requires the existing NPU deployment.')
        encoder = pipeline.text_encoder
        if getattr(encoder, '_omni_layerwise_enabled', False):
            raise RuntimeError('CPU-idle experiment does not support layerwise text offload.')
        for idle in idle_modules(pipeline).values():
            idle.to('cpu')
            idle.register_forward_pre_hook(reject_idle_forward)
        vision = encoder._modules.pop('vision')
        encoder._modules['vision'] = vision

        def load_text_to_device():
            encoder.text_model.to(encoder.device_target)
            if any(tensor.device.type != 'cpu' for tensor in encoder.vision.parameters()):
                raise RuntimeError('T2VA vision tower must remain on CPU.')

        encoder.load_to_device = load_text_to_device
        torch.npu.empty_cache()
        record(pipeline, 'initialized_cpu_idle')

    @functools.wraps(original_forward)
    def forward(pipeline, *args, **kwargs):
        record(pipeline, 'before_request')
        try:
            result = original_forward(pipeline, *args, **kwargs)
        except BaseException:
            record(pipeline, 'request_failed')
            raise
        record(pipeline, 'request_complete')
        return result

    @functools.wraps(original_decode)
    def decode(pipeline, *args, **kwargs):
        record(pipeline, 'before_video_decode')
        result = original_decode(pipeline, *args, **kwargs)
        record(pipeline, 'after_video_audio_decode')
        return result

    pipeline_class.__init__ = initialize
    pipeline_class.forward = forward
    pipeline_class.decode = decode
    pipeline_class._prob_t2va_idle_cpu = True


class Loader(importlib.abc.Loader):
    def __init__(self, original):
        self.original = original

    def create_module(self, spec):
        return self.original.create_module(spec)

    def exec_module(self, module):
        self.original.exec_module(module)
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
