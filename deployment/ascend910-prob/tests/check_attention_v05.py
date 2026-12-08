"""Check exact packaged kernel replacement and retained guard flags."""
import argparse
import json
import os
from pathlib import Path

import torch
import torch_npu

from native_attention import native_operator, optimized_operator


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--capture', type=Path)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(4)
    torch.npu.set_device(1)
    torch.manual_seed(1206)
    operators = []
    cases = []
    shapes = [(1, 17, 143, 0), (1, 17, 143, 1), (1, 17, 143, 113)]
    if args.capture:
        shapes.append((7, 37760, 37760, 37745))
    try:
        with torch.inference_mode():
            for shape in shapes:
                baseline = native_operator.NativeAttention(*shape)
                operators.append(baseline)
                if shape[1] == 37760:
                    saved = torch.load(args.capture, weights_only=True, mmap=True, map_location='cpu')
                    values = [saved[name].to('npu') for name in ['query', 'key', 'value']]
                else:
                    values = [torch.randn(1, shape[0], length, 128, device='npu').bfloat16()
                              for length in [shape[1], shape[2], shape[2]]]
                for variant in optimized_operator.BUILDERS:
                    os.environ['H3_PROB_NATIVE_ROWMAX'] = variant
                    candidate = optimized_operator.NativeAttention(*shape)
                    operators.append(candidate)
                    for scale in [None, 0., -.08838834764831845]:
                        prepared = baseline.prepare(*values, scale=scale)
                        before, before_flags = baseline.launch(prepared)
                        after, after_flags = candidate.launch(prepared)
                        assert torch.equal(before.view(torch.int32).cpu(), after.view(torch.int32).cpu())
                        assert torch.equal(before_flags.cpu(), after_flags.cpu())
                        assert torch.equal(baseline.finish(before, before_flags, True).view(torch.int16).cpu(),
                                           candidate.finish(after, after_flags, True).view(torch.int16).cpu())
                        cases.append({'shape': shape, 'variant': variant, 'scale': scale,
                                      'fp32_exact': True, 'bf16_exact': True, 'packed_flags_exact': True})
                    if shape == (1, 17, 143, 113):
                        for operand in range(3):
                            for invalid in [float('nan'), float('inf'), -float('inf')]:
                                changed = [tensor.clone() for tensor in values]
                                changed[operand][..., 0, 0] = invalid
                                try:
                                    candidate.prepare(*changed)
                                except FloatingPointError:
                                    cases.append({'variant': variant, 'input_rejected': True,
                                                  'operand': operand, 'value': str(invalid)})
                                else:
                                    raise AssertionError('Nonfinite input accepted')
                        prepared = baseline.prepare(*values)
                        for operand, invalid in [(0, 65504.), (3, float('nan')),
                                                 (3, float('inf')), (3, -float('inf'))]:
                            changed = [tensor.clone() for tensor in prepared]
                            if operand == 3:
                                changed[3][0] = invalid
                            else:
                                changed[operand].fill_(invalid)
                            _, before_flags = baseline.launch(changed)
                            after, after_flags = candidate.launch(changed)
                            assert torch.equal(before_flags.cpu(), after_flags.cpu())
                            try:
                                candidate.finish(after, after_flags)
                            except FloatingPointError:
                                cases.append({'variant': variant, 'internal_guard_rejected': True,
                                              'operand': operand, 'value': str(invalid)})
                            else:
                                raise AssertionError('Internal guard accepted unsafe operands')
                    if shape[3]:
                        stream = torch.npu.Stream()
                        expected = baseline(*values, direct_store=True)
                        torch.npu.synchronize()
                        with torch.npu.stream(stream):
                            cloned = [tensor.clone() for tensor in values]
                            actual = candidate(*cloned, direct_store=True)
                            consumed = actual.float() + 1.
                            del cloned, actual
                        stream.synchronize()
                        assert torch.equal(consumed.cpu(), (expected.float() + 1.).cpu())
                        cases.append({'shape': shape, 'variant': variant, 'nondefault_stream_exact': True})
                    print('Exact packaged replacement', shape, variant, flush=True)
                    candidate.close()
                baseline.close()
            args.output_dir.joinpath('validation.json').write_text(json.dumps({
                'passed': True, 'cases': cases, 'full_real_capture_tested': bool(args.capture),
                'packaged_runtime': str(Path(optimized_operator.__file__).resolve()),
                'baseline_prepare_launch_finish_reused': True,
            }, indent=2) + '\n')
    finally:
        for operator in operators:
            operator.close()


if __name__ == '__main__':
    main()
