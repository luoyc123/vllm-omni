import json
from pathlib import Path
import statistics
import time

import torch
import torch_npu

from modulation_fusion.runtime import Gate

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'logs/modulation-fusion-20261204/single-card'


def original(residual, gate, branch, indices):
    output = torch.empty_like(residual)
    gate_wide = gate.float()
    for start in range(0, residual.shape[0], 512):
        values = residual[start:start + 512].float() + gate_wide.index_select(0, indices[start:start + 512]) * branch[start:start + 512].float()
        output[start:start + 512].copy_(values.bfloat16())
    return output


def main():
    OUT.mkdir(exist_ok=False, parents=True)
    torch.npu.set_device(0)
    torch.set_num_threads(4)
    torch.manual_seed(1101)
    validations = []
    timings = []
    with torch.inference_mode():
        for rows, width, stride in [(8, 256, 256), (12, 512, 3072), (512, 5376, 32256), (37760, 5376, 32256)]:
            residual = torch.randn(rows, width, device='npu').bfloat16()
            branch = torch.randn(rows, width, device='npu').bfloat16()
            storage = torch.randn(3, stride, device='npu').bfloat16()
            gate = storage[:, :width]
            indices = (torch.arange(rows, device='npu') % 3).long()
            operator = Gate(rows, width, 3, stride)
            for case in ['random', 'cancellation', 'zeros', 'large', 'nonfinite']:
                if case == 'cancellation':
                    gate.fill_(1.)
                    branch.copy_(-residual)
                elif case == 'zeros':
                    residual.zero_()
                    branch.zero_()
                    gate.zero_()
                elif case == 'large':
                    residual.fill_(torch.finfo(torch.bfloat16).max)
                    branch.fill_(1.)
                    gate.fill_(torch.finfo(torch.bfloat16).max)
                elif case == 'nonfinite':
                    residual[:1].fill_(float('nan'))
                    branch[-1:].fill_(float('inf'))
                expected = original(residual, gate, branch, indices).cpu()
                actual = operator(residual, gate, branch, indices).cpu()
                same_finite = torch.equal(torch.isfinite(expected), torch.isfinite(actual))
                finite = torch.isfinite(expected)
                exact = torch.equal(expected[finite].view(torch.int16), actual[finite].view(torch.int16))
                nan = torch.equal(torch.isnan(expected), torch.isnan(actual))
                inf = torch.equal(expected[torch.isinf(expected)], actual[torch.isinf(expected)])
                record = {'rows': rows, 'width': width, 'stride': stride, 'case': case,
                          'finite_exact': exact, 'same_finite': same_finite, 'same_nan': nan, 'same_inf': inf}
                validations.append(record)
                (OUT / 'validation-progress.json').write_text(json.dumps(validations, indent=2) + '\n')
                print(json.dumps(record), flush=True)
                if not (same_finite and exact and nan and inf):
                    raise AssertionError('Fused gate output mismatch')
            residual.normal_()
            branch.normal_()
            gate.normal_()
            for _ in range(3):
                output = original(residual, gate, branch, indices)
                del output
                output = operator(residual, gate, branch, indices)
                del output
            for repeat in range(10):
                for candidate in ([False, True] if repeat % 2 == 0 else [True, False]):
                    torch.npu.synchronize()
                    torch.npu.reset_peak_memory_stats()
                    allocated = torch.npu.memory_allocated()
                    started = time.perf_counter()
                    output = operator(residual, gate, branch, indices) if candidate else original(residual, gate, branch, indices)
                    torch.npu.synchronize()
                    timings.append({'rows': rows, 'width': width, 'candidate': candidate, 'repeat': repeat,
                        'ms': (time.perf_counter() - started) * 1000,
                        'peak_extra_bytes': torch.npu.max_memory_allocated() - allocated})
                    del output
            indices[-1:].fill_(3)
            try:
                operator(residual, gate, branch, indices)
            except IndexError:
                pass
            else:
                raise AssertionError('Invalid index accepted')
            operator.close()
    summary = []
    for rows, width in sorted({(row['rows'], row['width']) for row in timings}):
        for candidate in [False, True]:
            samples = [row for row in timings if row['rows'] == rows and row['width'] == width and row['candidate'] == candidate]
            values = [row['ms'] for row in samples]
            summary.append({'rows': rows, 'width': width, 'candidate': candidate, 'median_ms': statistics.median(values),
                            'min_ms': min(values), 'max_ms': max(values),
                            'peak_extra_bytes': max(row['peak_extra_bytes'] for row in samples)})
    (OUT / 'validation.json').write_text(json.dumps({'passed': True, 'cases': validations}, indent=2) + '\n')
    (OUT / 'timings.json').write_text(json.dumps(timings, indent=2) + '\n')
    (OUT / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == '__main__':
    main()
