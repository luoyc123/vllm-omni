"""Validate native BSHD routing, prefix checks and semantic fallback."""
import argparse
import json
import os
from pathlib import Path

import torch
import torch_npu

from native_helpers import compare


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output-dir', type=Path, required=True)
    arguments = parser.parse_args()
    arguments.output_dir.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(4)
    torch.npu.set_device(1)
    torch.manual_seed(1207)
    import prob_native_attention as native
    import prob_attention
    prob_attention._FP16_COMPUTE = prob_attention._CHECK_FP16 = True
    from vllm_omni.diffusion.attention.backends.sdpa import SDPAImpl
    from vllm_omni.diffusion.attention.backends.abstract import AttentionMetadata
    root = Path(__file__).resolve().parents[1]
    assert Path(native.__file__).resolve() == root / 'compat/prob_native_attention.py'
    assert getattr(SDPAImpl, '_prob_native_installed', False), 'Enable H3_PROB_NATIVE_ATTN before Python startup'
    implementation = SDPAImpl(num_heads=7, head_size=128, softmax_scale=128 ** -.5, causal=False)
    rows = []
    with torch.inference_mode():
        for case in ['dense', 'prefix', 'all_masked', 'nonprefix', 'wrong_metadata', 'full_mask', 'short', 'causal', 'gqa', 'fp32']:
            heads, queries, keys = 7, 128, 512
            tensors = [torch.randn(1, length, heads, 128, device='npu', dtype=torch.bfloat16)
                       for length in [queries, keys, keys]]
            metadata = AttentionMetadata()
            implementation.causal = case == 'causal'
            expected_native = case in ['dense', 'prefix', 'all_masked']
            if case in ['prefix', 'all_masked', 'nonprefix', 'wrong_metadata', 'full_mask']:
                valid = 0 if case == 'all_masked' else 497
                mask = (torch.arange(keys, device='npu') < valid).reshape(1, keys)
                if case == 'nonprefix':
                    mask[..., 10] = False
                if case == 'full_mask':
                    mask = mask[:, None, None, :].expand(1, 1, queries, keys)
                metadata = AttentionMetadata(attn_mask=mask, extra={'valid_kv_length': valid - 1 if case == 'wrong_metadata' else valid})
            if case == 'short':
                tensors[0] = tensors[0][:, :17, :, :]
            if case == 'gqa':
                tensors[1] = tensors[1][:, :, :1, :]
                tensors[2] = tensors[2][:, :, :1, :]
            if case == 'fp32':
                tensors = [tensor.float() for tensor in tensors]
            with native.mode_override(False):
                expected = implementation.forward_npu(*tensors, metadata).cpu()
            before = dict(native.COUNTS)
            with native.mode_override(True):
                actual = implementation.forward_npu(*tensors, metadata).cpu()
            error = compare(actual, expected)
            delta = {name: native.COUNTS[name] - before[name] for name in before}
            assert delta['native'] == int(expected_native) and delta['fallback'] == int(not expected_native), (case, delta)
            assert error['relative_rms'] < .005, (case, error)
            if not expected_native:
                assert torch.equal(actual, expected), case
            if case == 'all_masked':
                assert not actual.any()
            rows.append({'case': case, 'native': expected_native, 'error': error, 'counters': delta})
            (arguments.output_dir / 'cases.json').write_text(json.dumps(rows, indent=2) + '\n')
            print(json.dumps(rows[-1]), flush=True)
        implementation.causal = False
        rejected = []
        for operand in range(3):
            for bad in [float('nan'), float('inf'), float('-inf')]:
                values = [torch.ones(1, length, 7, 128, device='npu', dtype=torch.bfloat16)
                          for length in [128, 512, 512]]
                values[operand][..., -1, -1] = bad
                with native.mode_override(True):
                    try:
                        implementation.forward_npu(*values, AttentionMetadata())
                    except FloatingPointError:
                        rejected.append({'operand': operand, 'value': str(bad), 'rejected': True})
                    else:
                        raise AssertionError('Non-finite input accepted')
        (arguments.output_dir / 'input-guards.json').write_text(json.dumps(rejected, indent=2) + '\n')
        values = [torch.randn(1, length, 7, 128, device='npu', dtype=torch.bfloat16)
                  for length in [128, 512, 512]]
        before = dict(native.COUNTS)
        os.environ['H3_PROB_NATIVE_ATTN'] = '0'
        disabled = implementation.forward_npu(*values, AttentionMetadata()).cpu()
        assert native.COUNTS == before
        with native.mode_override(False):
            expected = implementation.forward_npu(*values, AttentionMetadata()).cpu()
        assert torch.equal(disabled, expected)
        os.environ['H3_PROB_NATIVE_ATTN'] = '1'
        filename = ('native_operator.py' if os.environ.get('H3_PROB_NATIVE_ROWMAX', 'off') == 'off'
                    else 'optimized_operator.py')
        assert Path(native._module().__file__).resolve() == root / 'compat/native_attention' / filename
        (arguments.output_dir / 'validation.json').write_text(json.dumps({'passed': True,
            'cases': len(rows), 'nonfinite_inputs_rejected': len(rejected),
            'environment_disable_bitwise_equal': True, 'installed_via_sitecustomize': True,
            'runtime_package': 'compat/native_attention/'}, indent=2) + '\n')
    native.close()


if __name__ == '__main__':
    main()
