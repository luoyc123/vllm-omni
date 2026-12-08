import argparse
import json
import os
from pathlib import Path
from types import SimpleNamespace

import torch
import torch_npu

from prob_modulation_fusion import patch, _FUSIONS
from validate_chain import original_norm, original_combined, shared_inverse_compare, compare
from validate_gate import original as original_gate


def module():
    return SimpleNamespace(indexed_gate=original_gate, rms_norm_indexed_scale_shift=original_norm,
                           indexed_gate_rms_norm_scale_shift=original_combined)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    arguments = parser.parse_args()
    torch.npu.set_device(0)
    torch.set_num_threads(4)
    results = []
    with torch.inference_mode():
        source = torch.randn(16, 5376, device='npu').bfloat16()
        branch = torch.randn_like(source)
        storage = torch.randn(3, 32256, device='npu').bfloat16()
        gate, shift, scale = storage[:, :5376], storage[:, 5376:10752], storage[:, 10752:16128]
        weight = torch.nn.Parameter(torch.randn(5376, device='npu').bfloat16())
        indices = (torch.arange(16, device='npu') % 3).long()
        norm_args = (source, weight, shift, scale, indices, 1e-6)
        combined_args = (source, gate, branch, weight, shift, scale, indices, 1e-6)
        for mode in ['off', 'gate', 'norm1', 'all']:
            os.environ['H3_PROB_MODULATION_FUSION'] = mode
            target = module()
            patch(target)
            checks = {'gate_selected': (target.indexed_gate is not original_gate) == (mode != 'off'),
                      'norm_selected': (target.rms_norm_indexed_scale_shift is not original_norm) == (mode in ['norm1', 'all']),
                      'combined_selected': (target.indexed_gate_rms_norm_scale_shift is not original_combined) == (mode == 'all')}
            comparisons = compare(target.indexed_gate(source, gate, branch, indices), original_gate(source, gate, branch, indices))
            comparisons += shared_inverse_compare(original_norm, target.rms_norm_indexed_scale_shift, norm_args)
            comparisons += shared_inverse_compare(original_combined, target.indexed_gate_rms_norm_scale_shift, combined_args)
            checks['outputs_exact_with_shared_inverse'] = all(all(record.values()) for record in comparisons)
            results.append({'case': 'mode-' + mode, **checks})
            assert all(checks.values()), results[-1]
        os.environ['H3_PROB_MODULATION_FUSION'] = 'all'
        sentinel = object()
        fallback = SimpleNamespace(indexed_gate=lambda *values: sentinel,
                                   rms_norm_indexed_scale_shift=lambda *values: sentinel,
                                   indexed_gate_rms_norm_scale_shift=lambda *values: sentinel)
        patch(fallback)
        checks = {
            'cpu': fallback.indexed_gate(source.cpu(), gate.cpu(), branch.cpu(), indices.cpu()) is sentinel,
            'wrong_dtype': fallback.indexed_gate(source.float(), gate, branch, indices) is sentinel,
            'unaligned_rows': fallback.indexed_gate(source[:15], gate, branch[:15], indices[:15]) is sentinel,
            'strided_source': fallback.indexed_gate(source[:, ::2], gate[:, ::2], branch[:, ::2], indices) is sentinel,
            'weight_dtype': fallback.rms_norm_indexed_scale_shift(source, weight.float(), shift, scale, indices, 1e-6) is sentinel,
        }
        with torch.inference_mode(False), torch.enable_grad():
            checks['gradient_mode'] = fallback.indexed_gate(source, gate, branch, indices) is sentinel
        assert all(checks.values()), checks
        results.append({'case': 'fallback', **checks})
        target = module()
        patch(target)
        for operation, values in [(target.indexed_gate, (source, gate, branch, indices)),
                                  (target.rms_norm_indexed_scale_shift, norm_args)]:
            invalid = indices.clone()
            invalid[-1] = 3
            changed = tuple(invalid if value is indices else value for value in values)
            try:
                operation(*changed)
            except IndexError:
                results.append({'case': 'invalid-index-' + operation.__name__, 'passed': True})
            else:
                raise AssertionError('Invalid index accepted')
        import vllm_omni.diffusion.layers.indexed_modulation as installed

        assert getattr(installed, '_prob_fp32_condition_gather_installed', False)
        assert getattr(installed, '_prob_modulation_fusion_installed', False)
        comparisons = compare(installed.indexed_gate(source, gate, branch, indices),
                              original_gate(source, gate, branch, indices))
        comparisons += shared_inverse_compare(original_norm, installed.rms_norm_indexed_scale_shift, norm_args)
        comparisons += shared_inverse_compare(original_combined, installed.indexed_gate_rms_norm_scale_shift, combined_args)
        assert all(all(record.values()) for record in comparisons), comparisons
        results.append({'case': 'sitecustomize-real-module', 'passed': True})
        for fusion in _FUSIONS.values():
            fusion.close()
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    arguments.output.write_text(json.dumps({'passed': True, 'cases': results}, indent=2) + '\n')
    print(json.dumps(results, indent=2), flush=True)


if __name__ == '__main__':
    main()
