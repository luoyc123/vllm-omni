"""Enable the isolated small-text RMSNorm experiment without global JIT changes."""

import json
import os
import time
from pathlib import Path

import torch
import torch_npu


def install():
    if getattr(torch_npu.npu_rms_norm, '_prob_precompiled_experiment', False):
        return
    from precompiled_norm import queued_rmsnorm

    original = torch_npu.npu_rms_norm
    counts = {}

    def norm(source, gamma, epsilon=1e-6):
        if not queued_rmsnorm.supported(source, gamma):
            return original(source, gamma=gamma, epsilon=epsilon)
        use_precompiled = os.environ.get('H3_PROB_PRECOMPILED_NORM', '0') == '1'
        result = (queued_rmsnorm.forward(source, gamma, epsilon) if use_precompiled else
                  original(source, gamma=gamma, epsilon=epsilon))
        key = (tuple(source.shape), tuple(source.stride()), float(epsilon))
        counts[key] = counts.get(key, 0) + 1
        directory = os.environ.get('H3_PROB_PRECOMPILED_NORM_DIR')
        if directory and counts[key] in {1, 2, 64}:
            destination = Path(directory)
            destination.mkdir(parents=True, exist_ok=True)
            with (destination / f'pid-{os.getpid()}.jsonl').open('a') as stream:
                stream.write(json.dumps({'time': time.time(), 'shape': key[0], 'stride': key[1],
                    'epsilon': epsilon, 'calls': counts[key],
                    'layout_enabled': os.environ.get('H3_PROB_PRECOMPILED_NORM_LAYOUT', '0') == '1',
                    'layout_used': (os.environ.get('H3_PROB_PRECOMPILED_NORM_LAYOUT', '0') == '1'
                                    and not source.is_contiguous() and queued_rmsnorm.layout_supported(source)),
                    'implementation': 'queued-aclnn-fp32' if use_precompiled else 'original'}) + '\n')
        capture = os.environ.get('H3_PROB_PRECOMPILED_NORM_CAPTURE_DIR')
        if capture and counts[key] == 1:
            destination = Path(capture) / f'rank-{source.device.index}'
            destination.mkdir(parents=True, exist_ok=True)
            label = '-'.join(str(value) for value in source.shape) + f'-eps-{epsilon}'
            payload = {'epsilon': epsilon, 'stride': list(source.stride()),
                       'implementation': 'queued-aclnn-fp32' if use_precompiled else 'original'}
            for name, tensor in [('source', source), ('gamma', gamma), ('output', result[0])]:
                payload[name] = tensor.detach().view(torch.int16).cpu().view(torch.bfloat16)
            payload['rstd'] = result[1].detach().cpu()
            torch.save(payload, destination / (label + '.pt'))
        return result

    norm._prob_precompiled_experiment = True
    torch_npu.npu_rms_norm = norm
