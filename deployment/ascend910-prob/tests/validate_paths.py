import argparse
import json
from pathlib import Path
import statistics
import time

import torch
import torch_npu

from bf16_io.runtime import close_all
from prob_layout_io import mode_override
from prob_linear import scaled_fp16_linear
from prob_bf16_checks import mode_override as finite_mode


def compare(actual, expected):
    if not isinstance(actual, tuple):
        actual, expected = (actual,), (expected,)
    return all(torch.equal(a.cpu().view(torch.int16), b.cpu().view(torch.int16)) for a, b in zip(actual, expected))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=False)
    torch.npu.set_device(0)
    torch.set_num_threads(4)
    torch.manual_seed(1101)
    from vllm_omni.diffusion.layers.fused_qk_norm_rope import _npu_qk_norm_rope

    results, timings = [], []
    with torch.inference_mode(), finite_mode(True):
        cases = []
        for prefix, inner, out in [('blocks.1.attn.qkv_proj', 5376, 2688), ('blocks.1.attn.out_proj', 896, 5376),
                                    ('blocks.1.mlp.fc1', 5376, 3584), ('blocks.1.mlp.fc2', 1792, 5376)]:
            source = torch.randn(1024, inner, device='npu').bfloat16()
            weight = (torch.randn(out, inner, device='npu') * .02).bfloat16()
            bias = (torch.randn(out, device='npu') * .01).bfloat16()
            cases.append((prefix, {'LINEAR_OUTPUT_CORE'}, lambda source=source, weight=weight, bias=bias, prefix=prefix:
                          scaled_fp16_linear(source, weight, bias, prefix=prefix)))
        source = torch.randn(37760, 3584, device='npu').bfloat16()
        cases.append(('mlp-layout', {'MLP_LAYOUT_CORE'}, lambda: torch_npu.npu_swiglu(source)))
        combined = torch.randn(37760, 21, 128, device='npu').bfloat16()
        query, key = combined[:, :7], combined[:, 7:14]
        weight = torch.ones(128, device='npu', dtype=torch.bfloat16)
        angles = torch.randn(37760, 48, device='npu')
        table = torch.cat((angles.cos(), angles.sin()), dim=-1).bfloat16()
        cases.append(('qk-layout', {'QK_LAYOUT_CORE'}, lambda: _npu_qk_norm_rope(query, key, weight, weight, table, 1e-6, 96)))
        for name, flags, operation in cases:
            with mode_override(set()):
                expected = operation()
            with mode_override(flags):
                actual = operation()
            equal = compare(actual, expected)
            results.append({'case': name, 'bitwise_equal': equal})
            (args.output_dir / 'progress.json').write_text(json.dumps(results, indent=2) + '\n')
            print(results[-1], flush=True)
            assert equal, name
            del actual, expected
            for _ in range(2):
                for enabled in [False, True]:
                    with mode_override(flags if enabled else set()):
                        output = operation()
                        del output
            for repeat in range(6):
                for enabled in ([False, True] if repeat % 2 == 0 else [True, False]):
                    torch.npu.synchronize()
                    started = time.perf_counter()
                    with mode_override(flags if enabled else set()):
                        output = operation()
                    torch.npu.synchronize()
                    timings.append({'case': name, 'candidate': enabled, 'repeat': repeat,
                                    'ms': (time.perf_counter() - started) * 1000})
                    del output
        close_all()
    summary = []
    for name in sorted({record['case'] for record in timings}):
        for enabled in [False, True]:
            values = [record['ms'] for record in timings if record['case'] == name and record['candidate'] == enabled]
            summary.append({'case': name, 'candidate': enabled, 'median_ms': statistics.median(values)})
    for name, value in [('validation', {'passed': True, 'cases': results}), ('timings', timings), ('summary', summary)]:
        (args.output_dir / (name + '.json')).write_text(json.dumps(value, indent=2) + '\n')
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == '__main__':
    main()
