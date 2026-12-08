import argparse
import json
from pathlib import Path
import statistics
import time
from unittest.mock import patch

import torch
import torch_npu

from modulation_fusion.fusion import Fusion
from prob_modulation import _norm_affine
from validate_gate import original as original_gate


def original_norm(source, weight, shift, scale, indices, eps):
    output = torch.empty_like(source)
    weight_f, shift_f, scale_f = weight.float(), shift.float(), scale.float()
    for start in range(0, source.shape[0], 512):
        end = start + 512
        output[start:end].copy_(_norm_affine(source[start:end], weight_f, shift_f, scale_f, indices[start:end], eps))
    return output


def original_combined(residual, condition, branch, weight, shift, scale, indices, eps):
    residual_out, output = torch.empty_like(residual), torch.empty_like(residual)
    condition_f, weight_f, shift_f, scale_f = condition.float(), weight.float(), shift.float(), scale.float()
    for start in range(0, residual.shape[0], 512):
        end = start + 512
        selected = indices[start:end]
        values = residual[start:end].float() + condition_f.index_select(0, selected) * branch[start:end].float()
        updated = values.bfloat16()
        residual_out[start:end].copy_(updated)
        output[start:end].copy_(_norm_affine(updated, weight_f, shift_f, scale_f, selected, eps))
    return residual_out, output


def compare(actual, expected):
    if not isinstance(actual, tuple):
        actual, expected = (actual,), (expected,)
    results = []
    for result, reference in zip(actual, expected):
        result, reference = result.cpu(), reference.cpu()
        finite = torch.isfinite(reference)
        results.append({'finite_exact': torch.equal(result[finite].view(torch.int16), reference[finite].view(torch.int16)),
                        'same_finite': torch.equal(torch.isfinite(result), finite),
                        'same_nan': torch.equal(torch.isnan(result), torch.isnan(reference)),
                        'same_inf': torch.equal(result[torch.isinf(reference)], reference[torch.isinf(reference)])})
    return results


def shared_inverse_compare(old, new, values):
    saved = []
    original_rsqrt = torch.rsqrt

    def record(value):
        result = original_rsqrt(value)
        saved.append(result)
        return result

    with patch.object(torch, 'rsqrt', record):
        reference = old(*values)
    position = 0

    def replay(value):
        nonlocal position
        result = saved[position]
        position += 1
        if result.shape != value.shape:
            raise AssertionError('Normalization chunk shape differs')
        return result

    with patch.object(torch, 'rsqrt', replay):
        actual = new(*values)
    if position != len(saved):
        raise AssertionError('Normalization chunk count differs')
    return compare(actual, reference)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--capture-dir', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    arguments = parser.parse_args()
    arguments.output_dir.mkdir(exist_ok=False, parents=True)
    torch.npu.set_device(0)
    torch.set_num_threads(4)
    torch.manual_seed(1101)
    validations, timings = [], []
    fusion = Fusion()
    with torch.inference_mode():
        for kind, old, new in [('norm', original_norm, fusion.norm), ('combined', original_combined, fusion.combined)]:
            values = torch.load(arguments.capture_dir / f'real-{kind}-input.pt', weights_only=False, map_location='cpu')
            values = [value.to('npu') if isinstance(value, torch.Tensor) else value for value in values]
            actual, reference = new(*values), old(*values)
            independent = compare(actual, reference)
            validations.append({'case': f'real-{kind}', 'independent_outputs': independent,
                                'outputs': shared_inverse_compare(old, new, values)})
            (arguments.output_dir / 'validation-progress.json').write_text(json.dumps(validations, indent=2) + '\n')
            if not all(all(item.values()) for item in validations[-1]['outputs']):
                raise AssertionError(str(validations[-1]))
            del actual, reference
            for _ in range(2):
                actual = new(*values)
                del actual
                reference = old(*values)
                del reference
            for repeat in range(6):
                for candidate in ([False, True] if repeat % 2 == 0 else [True, False]):
                    torch.npu.synchronize()
                    torch.npu.reset_peak_memory_stats()
                    allocated = torch.npu.memory_allocated()
                    started = time.perf_counter()
                    output = new(*values) if candidate else old(*values)
                    torch.npu.synchronize()
                    timings.append({'kind': kind, 'candidate': candidate, 'repeat': repeat,
                                    'ms': (time.perf_counter() - started) * 1000,
                                    'peak_extra_bytes': torch.npu.max_memory_allocated() - allocated})
                    del output
            del values
        for case in ['random', 'zero', 'extreme', 'nan_inf']:
            rows, width = 16, 5376
            source = torch.randn(rows, width, device='npu').bfloat16()
            branch = torch.randn_like(source)
            storage = torch.randn(3, width * 6, device='npu').bfloat16()
            gate, shift, scale = storage[:, :width], storage[:, width:width * 2], storage[:, width * 2:width * 3]
            weight = torch.randn(width, device='npu').bfloat16()
            indices = (torch.arange(rows, device='npu') % 3).long()
            if case == 'zero':
                source.zero_()
                branch.zero_()
            elif case == 'extreme':
                source.fill_(torch.finfo(torch.bfloat16).max)
                branch.fill_(1.)
                gate.fill_(1.)
            elif case == 'nan_inf':
                source[0].fill_(float('nan'))
                branch[1].fill_(float('inf'))
            norm_args = (source, weight, shift, scale, indices, 1e-6)
            combined_args = (source, gate, branch, weight, shift, scale, indices, 1e-6)
            for kind, old, new, values in [('norm', original_norm, fusion.norm, norm_args),
                                           ('combined', original_combined, fusion.combined, combined_args)]:
                validations.append({'case': f'{case}-{kind}',
                                    'independent_outputs': compare(new(*values), old(*values)),
                                    'original_repeat_outputs': compare(old(*values), old(*values)),
                                    'outputs': shared_inverse_compare(old, new, values)})
            (arguments.output_dir / 'validation-progress.json').write_text(json.dumps(validations, indent=2) + '\n')
            print(json.dumps(validations[-2:]), flush=True)
        stream = torch.npu.Stream()
        with torch.npu.stream(stream):
            output = fusion.combined(*combined_args)
        torch.npu.current_stream().wait_stream(stream)
        with torch.npu.stream(stream):
            comparisons = shared_inverse_compare(original_combined, fusion.combined, combined_args)
        torch.npu.current_stream().wait_stream(stream)
        validations.append({'case': 'nondefault-stream', 'outputs': comparisons})
        fusion.close()
    if not all(all(all(output.values()) for output in item.get('outputs', [])) for item in validations):
        raise AssertionError('Validation mismatch; see validation-progress.json')
    summary = []
    for kind in ['norm', 'combined']:
        for candidate in [False, True]:
            samples = [row for row in timings if row['kind'] == kind and row['candidate'] == candidate]
            summary.append({'kind': kind, 'candidate': candidate, 'median_ms': statistics.median(row['ms'] for row in samples),
                            'min_ms': min(row['ms'] for row in samples), 'max_ms': max(row['ms'] for row in samples),
                            'peak_extra_bytes': max(row['peak_extra_bytes'] for row in samples)})
    (arguments.output_dir / 'validation.json').write_text(json.dumps({'passed': True, 'cases': validations}, indent=2) + '\n')
    (arguments.output_dir / 'timings.json').write_text(json.dumps(timings, indent=2) + '\n')
    (arguments.output_dir / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == '__main__':
    main()
