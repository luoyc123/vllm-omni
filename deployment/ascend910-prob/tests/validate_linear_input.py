import argparse
import json
import os
from pathlib import Path
import statistics
import time

import torch
import torch_npu

from prob_layout_io import mode_override
from prob_linear import scaled_fp16_linear


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=False)
    torch.npu.set_device(0)
    torch.set_num_threads(4)
    torch.manual_seed(1101)
    assert os.environ.get('H3_PROB_LINEAR_REUSE_FP32_INPUT') == '1'
    cases, timings = [], []
    baseline = {'LINEAR_OUTPUT_CORE', 'MLP_LAYOUT_CORE', 'QK_LAYOUT_CORE'}
    with torch.inference_mode():
        for prefix, inner, width in [('blocks.1.attn.qkv_proj', 5376, 2688),
                                      ('blocks.1.attn.out_proj', 896, 5376),
                                      ('blocks.1.mlp.fc1', 5376, 3584), ('blocks.1.mlp.fc2', 1792, 5376)]:
            source = torch.randn(2432, inner, dtype=torch.bfloat16).to('npu')
            weight = (torch.randn(width, inner) * .02).bfloat16().to('npu')
            bias = (torch.randn(width) * .01).bfloat16().to('npu')
            for candidate in [False, True]:
                with mode_override(baseline | ({'LINEAR_INPUT_CORE'} if candidate else set())):
                    output = scaled_fp16_linear(source, weight, bias, prefix=prefix)
                if candidate:
                    assert torch.equal(output.view(torch.int16).cpu(), expected)
                else:
                    expected = output.view(torch.int16).cpu()
                del output
            cases.append({'prefix': prefix, 'shape': list(source.shape), 'bitwise_equal': True})
            for repeat in range(6):
                for candidate in ([False, True] if repeat % 2 == 0 else [True, False]):
                    torch.npu.synchronize()
                    started = time.perf_counter()
                    with mode_override(baseline | ({'LINEAR_INPUT_CORE'} if candidate else set())):
                        output = scaled_fp16_linear(source, weight, bias, prefix=prefix)
                    torch.npu.synchronize()
                    timings.append({'prefix': prefix, 'repeat': repeat, 'candidate': candidate,
                                    'ms': (time.perf_counter() - started) * 1000})
                    del output
            del source, weight, bias, expected
            print(cases[-1], flush=True)
    summary = {'passed': True, 'cases': cases, 'timings': timings,
               'medians_ms': {case['prefix']: {str(candidate): statistics.median(row['ms'] for row in timings
                   if row['prefix'] == case['prefix'] and row['candidate'] == candidate)
                   for candidate in [False, True]} for case in cases}}
    (args.output_dir / 'validation.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary['medians_ms']), flush=True)


if __name__ == '__main__':
    main()
