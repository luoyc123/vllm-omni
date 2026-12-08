"""Optional same-input A/B sampling for read-only small modulation calls."""

import functools
import json
import os
import time
from pathlib import Path

import torch


def sampled_pair(original, candidate, name, directory):
    count = 0

    @functools.wraps(candidate)
    def forward(*args, **kwargs):
        nonlocal count
        count += 1
        if count not in {1, 26, 50} or args[0].device.type != 'npu':
            return candidate(*args, **kwargs)
        result = None
        snapshots = {}
        timings = []
        for repeat in range(3):
            variants = [('original', original), ('candidate', candidate)]
            if repeat % 2:
                variants.reverse()
            for label, function in variants:
                torch.npu.synchronize()
                started = time.perf_counter()
                output = function(*args, **kwargs)
                torch.npu.synchronize()
                elapsed = time.perf_counter() - started
                if repeat > 0:
                    timings.append({'implementation': label, 'repeat': repeat, 'seconds': elapsed})
                if repeat == 2:
                    values = output if isinstance(output, tuple) else (output,)
                    snapshots[label] = [value.cpu() for value in values]
                if label == 'candidate':
                    result = output
        equal = all(torch.equal(left, right) for left, right in
                    zip(snapshots['original'], snapshots['candidate'], strict=True))
        record = {'pid': os.getpid(), 'device': args[0].device.index, 'operation': name,
                  'call': count, 'input_shape': list(args[0].shape),
                  'input_dtype': str(args[0].dtype), 'timings': timings,
                  'bitwise_equal': equal,
                  'scope': 'Same real inputs and weights, two warm samples per variant; '
                           'extra calls and CPU checks inflate sampled block timings.'}
        destination = Path(directory)
        destination.mkdir(parents=True, exist_ok=True)
        with (destination / f'modulation-ab-{os.getpid()}.jsonl').open('a') as stream:
            stream.write(json.dumps(record) + '\n')
        if not equal:
            raise FloatingPointError('Modulation A/B output differs: ' + name)
        return result

    return forward
