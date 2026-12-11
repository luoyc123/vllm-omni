"""Sequential H3 component residency; fixed startup policy, unchanged model math."""

import functools
import hashlib
import importlib.abc
import importlib.machinery
import json
import os
from pathlib import Path
import sys
import threading
import time

import torch

TARGET = 'vllm_omni.diffusion.models.minimax_h3.pipeline_minimax_h3'


def components(pipeline):
    return {'dit': pipeline.transformer, 'text': pipeline.text_encoder.text_model}


def tensors(module):
    return [*module.named_parameters(), *module.named_buffers()]


def assert_device(module, device):
    wrong = [f'{name}={tensor.device}' for name, tensor in tensors(module) if tensor.device != device]
    if wrong:
        raise RuntimeError('Incomplete component movement: ' + ', '.join(wrong[:6]))


def memory():
    free, total = torch.npu.mem_get_info()
    stats = torch.npu.memory_stats()
    return {'allocated_bytes': torch.npu.memory_allocated(),
            'reserved_bytes': torch.npu.memory_reserved(),
            'peak_allocated_bytes': torch.npu.max_memory_allocated(),
            'peak_reserved_bytes': torch.npu.max_memory_reserved(),
            'free_bytes': free, 'total_bytes': total,
            'num_alloc_retries': stats.get('num_alloc_retries', 0),
            'num_ooms': stats.get('num_ooms', 0)}


def cache_stats(pipeline):
    cache = getattr(pipeline.transformer, 'adaln_cache', None)
    return {name: getattr(cache, name, None) for name in ['hits', 'misses', '_bytes']}


def parameter_addresses(module):
    data = [(n, str(t.device), str(t.dtype), t.data_ptr(), tuple(t.shape))
            for n, t in module.named_parameters()]
    return hashlib.sha256(repr(data).encode()).hexdigest()


def event(pipeline, action, **details):
    directory = Path(os.environ.get('H3_PROB_STAGE_RELEASE_DIR', '/tmp/h3-residency'))
    directory.mkdir(parents=True, exist_ok=True)
    row = {'action': action, 'pid': os.getpid(), 'rank': os.environ.get('RANK'),
           'device': torch.npu.current_device(), 'time': time.time(),
           'request': getattr(pipeline, '_prob_request_count', 0),
           'policy': getattr(pipeline, '_prob_policy', None),
           'states': dict(getattr(pipeline, '_prob_component_states', {})), **details}
    with (directory / f'events-rank-{torch.npu.current_device()}.jsonl').open('a') as stream:
        stream.write(json.dumps(row) + '\n')


def state(pipeline):
    if getattr(pipeline, '_prob_stage_failed', False):
        raise RuntimeError('Previous stage transition failed; restart worker')
    if not hasattr(pipeline, '_prob_component_states'):
        pipeline._prob_component_states = {'dit': 'npu', 'text': 'npu'}
        pipeline._prob_original_device = torch.device('npu', torch.npu.current_device())
    if pipeline._prob_original_device != torch.device('npu', torch.npu.current_device()):
        raise RuntimeError('Component must stay on its original worker device')
    return pipeline._prob_component_states


def move(pipeline, selected, target, boundary):
    states = state(pipeline)
    selected = [name for name in selected if states[name] != target]
    if not selected:
        return
    started = time.perf_counter()
    try:
        torch.npu.synchronize()
        before = memory()
        if target == 'npu':
            torch.npu.empty_cache()
        device = pipeline._prob_original_device if target == 'npu' else torch.device('cpu')
        modules = components(pipeline)
        for name in selected:
            modules[name].to(device)
        if target == 'cpu':
            torch.npu.empty_cache()
        torch.npu.synchronize()
        for name in selected:
            assert_device(modules[name], device)
            states[name] = target
        event(pipeline, 'restore' if target == 'npu' else 'release', components=selected,
              boundary=boundary, seconds=time.perf_counter() - started,
              before=before, after=memory(), cache=cache_stats(pipeline))
    except BaseException as error:
        pipeline._prob_stage_failed = True
        event(pipeline, 'transition_failed', components=selected, boundary=boundary,
              error_type=type(error).__name__)
        raise


def patch(module):
    cls = module.MiniMaxH3Pipeline
    if getattr(cls, '_prob_stage_release', False):
        return
    policy = os.environ.get('H3_PROB_STAGE_POLICY', 'text')
    if policy not in {'full', 'text'}:
        raise ValueError('H3_PROB_STAGE_POLICY must be text or full')
    original_forward = cls.forward

    @functools.wraps(original_forward)
    def forward(pipeline, *args, **kwargs):
        lock = pipeline.__dict__.setdefault('_prob_stage_request_lock', threading.Lock())
        if not lock.acquire(blocking=False):
            raise RuntimeError('Stage policy requires sequential requests')
        try:
            pipeline._prob_policy = policy
            pipeline._prob_request_count = getattr(pipeline, '_prob_request_count', 0) + 1
            before_cache = cache_stats(pipeline)
            before_memory = memory()
            move(pipeline, ['dit', 'text'], 'npu', 'request')
            dit_addresses = parameter_addresses(pipeline.transformer)
            event(pipeline, 'request_begin', before=before_memory, memory=memory(),
                  cache=before_cache, dit_addresses=dit_addresses)
            result = original_forward(pipeline, *args, **kwargs)
            if pipeline._prob_policy == 'text':
                assert_device(pipeline.transformer, pipeline._prob_original_device)
                assert_device(pipeline.text_encoder.text_model, torch.device('cpu'))
                if parameter_addresses(pipeline.transformer) != dit_addresses:
                    raise RuntimeError('Resident DiT parameter addresses changed')
            event(pipeline, 'request_complete', memory=memory(), cache=cache_stats(pipeline),
                  dit_addresses=parameter_addresses(pipeline.transformer))
            return result
        except BaseException as error:
            pipeline._prob_stage_failed = True
            event(pipeline, 'request_failed', error_type=type(error).__name__)
            raise
        finally:
            lock.release()

    cls.forward = forward
    original_encode = cls.encode_prompt

    @functools.wraps(original_encode)
    def encode_prompt(pipeline, *args, **kwargs):
        move(pipeline, ['text'], 'npu', 'encode_prompt')
        output = original_encode(pipeline, *args, **kwargs)
        if pipeline._prob_policy == 'text':
            move(pipeline, ['text'], 'cpu', 'text_complete')
        return output

    cls.encode_prompt = encode_prompt
    original_diffuse = cls.diffuse

    @functools.wraps(original_diffuse)
    def diffuse(pipeline, *args, **kwargs):
        if pipeline._prob_policy == 'text':
            move(pipeline, ['dit'], 'npu', 'diffuse')
            # External/reused text conditioning can bypass encode_prompt.
            move(pipeline, ['text'], 'cpu', 'diffuse')
        else:
            move(pipeline, ['dit', 'text'], 'npu', 'diffuse')
        return original_diffuse(pipeline, *args, **kwargs)

    cls.diffuse = diffuse

    def wrap_decode(original):
        @functools.wraps(original)
        def decode(pipeline, *args, **kwargs):
            selected = ['dit', 'text'] if pipeline._prob_policy == 'full' else ['text']
            move(pipeline, selected, 'cpu', 'decode')
            torch.npu.synchronize()
            before = memory()
            event(pipeline, 'decode_begin', memory=before, cache=cache_stats(pipeline))
            output = original(pipeline, *args, **kwargs)
            torch.npu.synchronize()
            after = memory()
            event(pipeline, 'decode_complete', before=before, memory=after,
                  allocator_retries_delta=after['num_alloc_retries'] - before['num_alloc_retries'],
                  ooms_delta=after['num_ooms'] - before['num_ooms'])
            return output
        return decode

    for name in ['decode', 'decode_to_mp4']:
        if hasattr(cls, name):
            setattr(cls, name, wrap_decode(getattr(cls, name)))
    cls._prob_stage_release = True
    if int(os.environ.get('H3_PROB_FINAL_NORM_CHUNK_ROWS', '0')) > 0:
        from prob_final_norm import patch as patch_final_norm
        patch_final_norm(module)


class Loader(importlib.abc.Loader):
    def __init__(self, original):
        self.original = original

    def create_module(self, spec):
        return self.original.create_module(spec)

    def exec_module(self, module):
        self.original.exec_module(module)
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
