import argparse
import json
from pathlib import Path
import statistics
import time

import torch
import torch_npu

from bf16_io.runtime import convert, copy_view, close_all


def exact(actual, expected):
    actual, expected = actual.view(torch.int16).cpu(), expected.view(torch.int16).cpu()
    result = torch.equal(actual, expected)
    if not result:
        different = actual != expected
        raise AssertionError({'different': int(different.sum()),
                              'actual': actual[different][:12].tolist(),
                              'expected': expected[different][:12].tolist()})
    return True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=False)
    torch.npu.set_device(0)
    torch.set_num_threads(4)
    torch.manual_seed(1101)
    results, timings = [], []

    def save():
        (args.output_dir / 'progress.json').write_text(json.dumps(results, indent=2) + '\n')

    with torch.inference_mode():
        high = torch.arange(65536, dtype=torch.int64)
        for low in [0, 1, 32767, 32768, 32769, 65535]:
            bits = ((high << 16) | low).to(torch.int32)
            source = bits.view(torch.float32).to('npu')
            results.append({'case': f'all-high-bits-low-{low}', 'bitwise_equal': exact(convert(source, torch.bfloat16, enabled=True), source.bfloat16())})
            save()
        for rows, width in [(512, 2688), (512, 3584), (512, 5376), (384, 5376)]:
            source = torch.randn(rows, width, device='npu')
            results.append({'case': f'round-{rows}-{width}', 'bitwise_equal': exact(convert(source, torch.bfloat16, enabled=True), source.bfloat16())})
            for _ in range(2):
                convert(source, torch.bfloat16, enabled=True)
                source.bfloat16()
            for repeat in range(8):
                for candidate in ([False, True] if repeat % 2 == 0 else [True, False]):
                    torch.npu.synchronize()
                    started = time.perf_counter()
                    for _ in range(10):
                        output = convert(source, torch.bfloat16, enabled=candidate)
                    torch.npu.synchronize()
                    timings.append({'kind': 'round', 'rows': rows, 'width': width, 'candidate': candidate,
                                    'ms': (time.perf_counter() - started) * 1000 / 10})
            save()
        for rows, width, stride in [(32, 256, 512), (37760, 1792, 3584), (37760, 896, 2688), (264320, 96, 128), (264320, 32, 128)]:
            cpu_storage = torch.randint(-32768, 32768, (rows, stride), dtype=torch.int16)
            storage = cpu_storage.to('npu')
            source = storage.view(torch.bfloat16)[:, :width]
            expected = cpu_storage[:, :width].clone().view(torch.bfloat16)
            results.append({'case': f'copy-{rows}-{width}-{stride}', 'bitwise_equal': exact(copy_view(source), expected)})
            destination = torch.full((rows, width + 32), 123., dtype=torch.bfloat16, device='npu')
            output = destination[:, 16:16 + width]
            results.append({'case': f'copy-output-stride-{rows}-{width}', 'bitwise_equal': exact(copy_view(source, output), expected)})
            assert bool((destination[:, :16] == 123.).all().item()) and bool((destination[:, -16:] == 123.).all().item())
            for repeat in range(6):
                for candidate in ([False, True] if repeat % 2 == 0 else [True, False]):
                    torch.npu.synchronize()
                    started = time.perf_counter()
                    output = copy_view(source) if candidate else source.contiguous()
                    torch.npu.synchronize()
                    timings.append({'kind': 'copy', 'rows': rows, 'width': width, 'candidate': candidate,
                                    'ms': (time.perf_counter() - started) * 1000})
            save()
        stream = torch.npu.Stream()
        for repeat in range(16):
            cpu = torch.randn(512, 5376)
            expected = cpu.bfloat16()
            with torch.npu.stream(stream):
                source = cpu.to('npu')
                output = convert(source, torch.bfloat16, enabled=True)
                del source
            pressure = [torch.empty((512, 5376), dtype=torch.float32, device='npu').fill_(7.) for _ in range(8)]
            del pressure
            torch.npu.current_stream().wait_stream(stream)
            results.append({'case': f'async-round-{repeat}', 'bitwise_equal': exact(output, expected)})
        close_all()
    summary = []
    for kind, rows, width in sorted({(item['kind'], item['rows'], item['width']) for item in timings}):
        for candidate in [False, True]:
            values = [item['ms'] for item in timings if (item['kind'], item['rows'], item['width'], item['candidate']) == (kind, rows, width, candidate)]
            summary.append({'kind': kind, 'rows': rows, 'width': width, 'candidate': candidate,
                            'median_ms': statistics.median(values), 'min_ms': min(values), 'max_ms': max(values)})
    for name, value in [('validation', {'passed': True, 'cases': results}), ('timings', timings), ('summary', summary)]:
        (args.output_dir / (name + '.json')).write_text(json.dumps(value, indent=2) + '\n')
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == '__main__':
    main()
