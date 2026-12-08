import argparse
import json
from pathlib import Path
import statistics
import time

import torch
import torch_npu
from safetensors import safe_open

from prob_final_norm import chunked_norm


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=False)
    torch.npu.set_device(0)
    torch.set_num_threads(4)
    torch.manual_seed(1101)
    with safe_open('/models/MiniMax-H3/FL2VA/transformer/model-00013-of-00013.safetensors',
                   framework='pt', device='cpu') as checkpoint:
        weight = checkpoint.get_tensor('final_layer.norm.weight').to('npu')
    config = json.loads(Path('/models/MiniMax-H3/FL2VA/transformer/config.json').read_text())
    original = lambda source: torch_npu.npu_rms_norm(source, weight, config['final_norm_eps'])[0]
    cases, timings = [], []
    with torch.inference_mode():
        for count in [1, 511, 512, 513, 2048, 8193, 37760]:
            source = torch.randn(count, 5376, dtype=torch.bfloat16).to('npu')
            source[0].zero_()
            expected = original(source).view(torch.int16).cpu()
            for rows in [512, 2048, 8192]:
                actual = chunked_norm(original, source, rows)
                equal = torch.equal(expected, actual.view(torch.int16).cpu())
                cases.append({'shape': list(source.shape), 'chunk_rows': rows, 'bitwise_equal': equal})
                print(cases[-1], flush=True)
                assert equal, cases[-1]
                del actual
            if count == 37760:
                for repeat in range(4):
                    for rows in ([0, 512, 2048, 8192] if repeat % 2 == 0 else [8192, 2048, 512, 0]):
                        torch.npu.synchronize()
                        started = time.perf_counter()
                        output = chunked_norm(original, source, rows)
                        torch.npu.synchronize()
                        timings.append({'repeat': repeat, 'chunk_rows': rows,
                                        'ms': (time.perf_counter() - started) * 1000})
                        del output
            del source, expected
    summary = {'passed': True, 'cases': cases, 'timings': timings,
               'final_norm_eps': config['final_norm_eps'],
               'median_ms': {str(rows): statistics.median(record['ms'] for record in timings
                              if record['chunk_rows'] == rows) for rows in [0, 512, 2048, 8192]}}
    (args.output_dir / 'validation.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary['median_ms']), flush=True)


if __name__ == '__main__':
    main()
