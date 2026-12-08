import argparse
import json
import os
from pathlib import Path

import torch
import torch_npu

from prob_checks import DeferredChecks


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=False)
    torch.npu.set_device(0)
    torch.set_num_threads(4)
    os.environ['H3_PROB_BF16_FINITE_BITS'] = '1'
    results = []
    with torch.inference_mode():
        cases = [('finite', None), ('nan', float('nan')), ('positive-inf', float('inf')),
                 ('negative-inf', -float('inf')), ('fp16-boundary', 65504.0)]
        for name, invalid in cases:
            messages = []
            for batch in [False, True]:
                os.environ['H3_PROB_BATCH_FINITE_FLAGS'] = str(int(batch))
                checks = DeferredChecks('batch-validation')
                for index, size in enumerate([16, 4096, 512 * 5376, 384 * 5376]):
                    source = torch.zeros(size, dtype=torch.bfloat16, device='npu')
                    if index == 2 and invalid is not None and name != 'fp16-boundary':
                        source[-1] = invalid
                    checks.require_finite(source, f'chunk-{index}')
                checks.require_finite(torch.tensor([invalid if name == 'fp16-boundary' else 1.0],
                                      dtype=torch.float16, device='npu'), 'half', fp16_range=True)
                checks.require_finite(torch.ones(256, dtype=torch.float32, device='npu'), 'wide')
                try:
                    checks.finish()
                    messages.append(None)
                except FloatingPointError as error:
                    messages.append(str(error))
            assert messages[0] == messages[1], (name, messages)
            assert (messages[0] is None) == (name == 'finite'), (name, messages)
            results.append({'case': name, 'same_result_and_label': True, 'error': messages[0]})
            print(results[-1], flush=True)
    (args.output_dir / 'validation.json').write_text(json.dumps({'passed': True, 'cases': results}, indent=2) + '\n')


if __name__ == '__main__':
    main()
