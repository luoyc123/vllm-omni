"""Eight concurrent native ranks, guarded real-input replay and HCCL collectives."""
import argparse
from datetime import timedelta
import json
import os
from pathlib import Path
import statistics
import time

import torch
import torch.distributed as distributed
import torch_npu
import prob_native_attention



def compare(actual, expected):
    actual, expected = actual.float().cpu(), expected.float().cpu()
    assert torch.isfinite(actual).all(), 'Non-finite output'
    difference = actual - expected
    return {'relative_rms': float(difference.norm() / expected.norm().clamp_min(1e-12)),
            'maximum_absolute': float(difference.abs().max()), 'bitwise_equal': torch.equal(actual, expected)}

def reference(values, valid_keys, scale=None):
    import prob_attention
    prob_attention._FP16_COMPUTE = prob_attention._CHECK_FP16 = True
    prob_attention._DIAGNOSTICS_DIR = None
    mask = (torch.arange(values[1].shape[-2], device=values[0].device) < valid_keys).reshape(1, 1, 1, -1)
    return prob_attention.scaled_dot_product_attention(*values, attn_mask=mask, scale=scale)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--capture', type=Path, help='Optional saved query/key/value/kwargs input; no capture is bundled.')
    arguments = parser.parse_args()
    rank = int(os.environ['LOCAL_RANK'])
    world = int(os.environ['WORLD_SIZE'])
    assert world == 8
    torch.set_num_threads(2)
    torch.npu.set_device(rank)
    torch.manual_seed(1208 + rank)
    distributed.init_process_group('hccl', timeout=timedelta(seconds=900))
    arguments.output_dir.mkdir(parents=True, exist_ok=True)
    records = []
    operators = []

    def save():
        (arguments.output_dir / f'rank-{rank}.json').write_text(json.dumps(records, indent=2) + '\n')

    try:
        with torch.inference_mode():
            phases = ['synthetic'] + (['real_full'] if bool(arguments.capture) else [])
            for phase in phases:
                if phase == 'synthetic':
                    heads, queries, keys, valid = 7, 129, 512, 497
                    values = [torch.randn(1, heads, length, 128, device='npu', dtype=torch.bfloat16)
                              for length in [queries, keys, keys]]
                else:
                    heads, queries, keys, valid = 7, 37760, 37760, 37745
                    capture = arguments.capture
                    saved = torch.load(capture, map_location='cpu', weights_only=True, mmap=True)
                    prefix = torch.arange(keys) < valid
                    for start in range(0, queries, 128):
                        assert torch.all(saved['kwargs']['attn_mask'][..., start:start + 128, :] == prefix)
                    values = [saved[name].npu() for name in ['query', 'key', 'value']]
                operator = prob_native_attention._module().NativeAttention(heads, queries, keys, valid)
                operators.append(operator)
                expected = reference(values, valid).cpu()
                actual = operator(*values, direct_store=True).cpu()
                error = compare(actual, expected)
                assert error['relative_rms'] < .005, (rank, phase, error)
                projection = torch.randn(heads * 128, 64, dtype=torch.float16, device='npu') * .01

                def reduce_output(output, projection):
                    local = output.permute(0, 2, 1, 3).reshape(queries, heads * 128).half()
                    projected = torch.matmul(local, projection).float()
                    distributed.all_reduce(projected)
                    return projected

                reference_reduced = reduce_output(expected.npu(), projection).cpu()
                native_reduced = reduce_output(actual.npu(), projection).cpu()
                reduction_error = compare(native_reduced, reference_reduced)
                assert reduction_error['relative_rms'] < .005, (rank, reduction_error)
                del actual, expected, native_reduced, reference_reduced
                distributed.barrier()
                samples = {'retained': [], 'native': []}
                for repeat in range(4):
                    modes = list(samples)
                    if repeat % 2:
                        modes.reverse()
                    for mode in modes:
                        distributed.barrier()
                        torch.npu.synchronize()
                        began = time.perf_counter()
                        output = reference(values, valid) if mode == 'retained' else operator(*values, direct_store=True)
                        reduced = reduce_output(output, projection)
                        torch.npu.synchronize()
                        elapsed = (time.perf_counter() - began) * 1000
                        maximum = torch.tensor([elapsed], dtype=torch.float32, device='npu')
                        distributed.all_reduce(maximum, op=distributed.ReduceOp.MAX)
                        if repeat >= 1:
                            samples[mode].append(float(maximum.item()))
                        del output, reduced
                record = {'rank': rank, 'device': torch.npu.current_device(), 'phase': phase,
                          'shape': [1, heads, queries, 128], 'valid_keys': valid,
                          'vs_retained': error, 'hccl_projection_reduce_error': reduction_error,
                          'timings_max_rank_ms': {name: {'median_ms': statistics.median(timings), 'samples_ms': timings}
                                                  for name, timings in samples.items()},
                          'existing_bf16_direct_store': True, 'real_inputs_same_saved_rank_on_each_device': phase == 'real_full'}
                records.append(record)
                save()
                print(json.dumps(record), flush=True)
                operator.close()
                del values, operator, projection
            passed = torch.ones(1, dtype=torch.int32, device='npu')
            gathered = [torch.empty_like(passed) for _ in range(world)]
            distributed.all_gather(gathered, passed)
            assert all(int(value.item()) == 1 for value in gathered)
            distributed.barrier()
            if rank == 0:
                (arguments.output_dir / 'validation.json').write_text(json.dumps({
                    'passed': True, 'ranks': world, 'hccl': True, 'real_full_tested': bool(arguments.capture),
                    'scope': 'Concurrent rank-local attention plus synthetic projection/all-reduce, not model service'}, indent=2) + '\n')
    finally:
        for operator in operators:
            operator.close()
        distributed.destroy_process_group()


if __name__ == '__main__':
    main()
