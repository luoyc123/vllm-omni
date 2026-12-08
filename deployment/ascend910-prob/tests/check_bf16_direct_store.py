"""Hardware regression for the integrated GIL-safe BF16 output path."""
import argparse
import json
from pathlib import Path

import torch
import torch_npu
import prob_attention as attention
import prob_direct_output as direct

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'logs/bf16-direct-store-validation'


def main():
    global OUT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, default=OUT)
    arguments = parser.parse_args()
    OUT = arguments.output_dir.resolve()
    assert Path(attention.__file__).resolve() == ROOT / 'compat/prob_attention.py'
    assert Path(direct.__file__).resolve() == ROOT / 'compat/prob_direct_output.py'
    OUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    torch.manual_seed(1202)
    torch.npu.set_device(1)
    attention._FP16_COMPUTE = attention._CHECK_FP16 = True
    attention._DIAGNOSTICS_DIR = None
    records = []
    cases = ['dense', 'causal', 'bool_mask', 'additive_mask', 'gqa', 'strided',
             'value_width', 'broadcast', 'large_value', 'short_query']
    with torch.inference_mode():
        for case in cases:
            q = torch.randn(1, 4, 65 if case == 'short_query' else 129, 64).bfloat16()
            k = torch.randn(1, 2 if case == 'gqa' else 4, 144, 64).bfloat16()
            v = torch.randn(*k.shape[:-1], 24 if case == 'value_width' else 64).bfloat16()
            if case == 'broadcast':
                q = q.expand(2, -1, -1, -1).clone()
            if case == 'strided':
                q = q.transpose(-1, -2).contiguous().transpose(-1, -2)
            if case == 'large_value':
                v *= 100000
            options = {'is_causal': case == 'causal', 'enable_gqa': case == 'gqa'}
            mask = None
            if case in ['bool_mask', 'additive_mask']:
                mask = torch.ones(1, 1, 129, 144, dtype=torch.bool)
                mask[..., 30:] = False
                mask[..., 0, :] = False
                if case == 'additive_mask':
                    mask = torch.where(mask, 0., float('-inf'))
            cpu = attention._ORIGINAL_SDPA(q.float(), k.float(), v.float(), attn_mask=mask, **options)
            tensors = [x.npu() for x in [q, k, v]]
            if mask is not None:
                options['attn_mask'] = mask.npu()
            direct._ENABLED = False
            expected = attention.scaled_dot_product_attention(*tensors, **options).cpu()
            direct._ENABLED = True
            actual = attention.scaled_dot_product_attention(*tensors, **options).cpu()
            assert torch.equal(expected, actual), case
            assert torch.isfinite(actual).all(), case
            if mask is not None:
                assert not actual[..., 0, :].any()
            rms = float((actual.float() - cpu).norm() / cpu.norm().clamp_min(1e-20))
            assert rms <= .02, (case, rms)
            fused = case not in ['value_width', 'short_query']
            assert direct.enabled(tensors[0], tensors[2], True, torch.bfloat16) == fused
            records.append({'case': case, 'bitwise_equal_to_retained': True,
                            'relative_rms_vs_cpu_fp32': rms, 'direct_eligible': fused})
            (OUT / 'attention-regression.json').write_text(json.dumps(records, indent=2) + '\n')
        guards = []
        for operand in range(3):
            for bad in [float('nan'), float('inf'), float('-inf')]:
                values = [torch.ones(1, 1, 129, 64, device='npu', dtype=torch.bfloat16) for _ in range(3)]
                values[operand][..., -1, -1] = bad
                try:
                    attention.scaled_dot_product_attention(*values)
                except FloatingPointError:
                    guards.append({'operand': operand, 'value': str(bad), 'rejected': True})
                else:
                    raise AssertionError('Unsafe QKV accepted')
        (OUT / 'input-guards.json').write_text(json.dumps(guards, indent=2) + '\n')
        from bf16_direct_store import queued_store
        import sys
        previous = sys.modules.get('queued_store')
        sys.modules['queued_store'] = queued_store
        import runpy
        try:
            runpy.run_path(str(ROOT / 'tests/probe_queue_lifecycle.py'), run_name='__main__')
        finally:
            if previous is None:
                del sys.modules['queued_store']
            else:
                sys.modules['queued_store'] = previous
        lifecycle = json.loads((queued_store.OUT / 'queue-validation.json').read_text())
        (OUT / 'queue-validation.json').write_text(json.dumps(lifecycle, indent=2) + '\n')
        direct.close()
    (OUT / 'validation.json').write_text(json.dumps({'passed': True, 'device': 1,
        'attention_cases': len(records), 'input_guards': len(guards),
        'lifecycle_repeats': 48, 'model_run': False, 'qk_softmax_pv_fusion': False, 'runtime_source': 'compat/prob_attention.py'}, indent=2) + '\n')
    print('Integrated BF16 direct-output regression passed', flush=True)


if __name__ == '__main__':
    main()
