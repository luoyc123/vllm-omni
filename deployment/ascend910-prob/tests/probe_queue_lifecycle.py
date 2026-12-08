"""Verify queue ordering, early-release and cross-stream tensor ownership."""

import gc
import json
from pathlib import Path

import torch
import torch_npu

from bf16_direct_store.queued_store import QueuedStore, extension, OUT

torch.set_num_threads(4)
torch.npu.set_device(1)
extension()
operators = [QueuedStore(7, 128, 2432, 128, start) for start in [0, 128, 2304]]
rows = []
with torch.inference_mode():
    for name in ['same_stream', 'secondary_stream', 'released_inputs', 'released_output']:
        stream = torch.npu.Stream() if name == 'secondary_stream' else torch.npu.current_stream()
        for repeat in range(12):
            with torch.npu.stream(stream):
                storage = torch.full((7 * 2432 * 128 + 512,), 0x5A5A, dtype=torch.int16, device='npu')
                output = storage[256:-256].view(torch.bfloat16).reshape(7, 2432, 128)
                expected = torch.full((7, 2432, 128), 0x5A5A, dtype=torch.int16)
                for index, operator in enumerate(operators):
                    value = (repeat + index + 1) * 0.125
                    source = torch.full(operator.shape, value, device='npu', dtype=torch.float32)
                    source = source * 1.5 + 0.25
                    operator.enqueue(source, output)
                    expected[:, operator.start:operator.start + 128] = torch.full(
                        operator.shape, value * 1.5 + 0.25, dtype=torch.bfloat16).view(torch.int16)
                    del source
                    if name in ['released_inputs', 'released_output']:
                        for churn in range(4):
                            trash = torch.full(operator.shape, -100 - churn, device='npu', dtype=torch.float32)
                            del trash
                if name == 'released_output':
                    observed = output.float() * 2
                    del output, storage
                    gc.collect()
                    for churn in range(8):
                        trash = torch.zeros(7, 2432, 128, device='npu', dtype=torch.bfloat16)
                        del trash
                    assert torch.equal(observed.cpu(), expected.view(torch.bfloat16).float() * 2)
                else:
                    assert torch.equal(output.view(torch.int16).cpu(), expected)
                    assert bool((storage[:256].cpu() == 0x5A5A).all())
                    assert bool((storage[-256:].cpu() == 0x5A5A).all())
        rows.append({'case': name, 'repeats': 12, 'passed': True,
                     'per_chunk_synchronization': False})
        print(json.dumps(rows[-1]), flush=True)
    for operator in operators:
        operator.close()
(OUT / 'queue-validation.json').write_text(json.dumps({'passed': True, 'cases': rows,
    'new_model_run': False, 'mechanism': 'OpCommand::RunOpApi, tensor captures, allocator recordStream'}, indent=2) + '\n')
