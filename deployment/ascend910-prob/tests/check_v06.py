"""Package integration: exact Attention, guards, streams and peripheral contracts."""
import argparse
import json
import os
from pathlib import Path

import torch
import torch_npu

from native_attention import optimized_operator


def bits(tensor):
    return tensor.detach().contiguous().view(torch.int16 if tensor.dtype == torch.bfloat16 else torch.int32).cpu()


def visible(output, config):
    return output.permute(0, 2, 3, 1, 4).reshape(config['heads'], config['query_padded'], 128)[:, :config['queries']].contiguous()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--capture', type=Path)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(4)
    torch.npu.set_device(1)
    torch.manual_seed(1210)
    report = {'passed': False, 'cases': [], 'full_real_capture': bool(args.capture)}
    operators = []

    def record(category, **fields):
        report['cases'].append({'category': category, **fields})
        (args.output_dir / 'validation.json').write_text(json.dumps(report, indent=2) + '\n')
        print(category, fields, flush=True)

    with torch.inference_mode():
        try:
            shapes = [(1, 17, 143, 0), (1, 17, 143, 1), (1, 17, 143, 113),
                      (2, 33, 256, 256), (1, 65, 385, 385), (2, 129, 769, 767)]
            if args.capture:
                shapes.append((7, 37760, 37760, 37745))
            for shape in shapes:
                pair = []
                for variant in ['postmax_vector_broadcast', 'query64_split']:
                    os.environ['H3_PROB_NATIVE_ROWMAX'] = variant
                    operator = optimized_operator.NativeAttention(*shape)
                    pair.append(operator)
                    operators.append(operator)
                if shape[1] == 37760:
                    saved = torch.load(args.capture, weights_only=True, mmap=True, map_location='cpu')
                    values = [saved[key].to('npu') for key in ['query', 'key', 'value']]
                else:
                    values = [torch.randn(1, shape[0], n, 128, device='npu', dtype=torch.bfloat16)
                              for n in [shape[1], shape[2], shape[2]]]
                for scale in [None, 0., -.08838834764831845]:
                    results = [op.launch(op.prepare(*values, scale=scale)) for op in pair]
                    accepted = [bool((flags.cpu() == -1).all()) for _, flags in results]
                    assert accepted == [True, True]
                    assert torch.equal(bits(visible(results[0][0], pair[0].config)), bits(visible(results[1][0], pair[1].config)))
                    record('attention_fp32', shape=shape, scale=scale, exact=True, accepted=True)
                expected = pair[0](*values, direct_store=True).cpu()
                stream = torch.npu.Stream()
                with torch.npu.stream(stream):
                    copied = [value.clone() for value in values]
                    actual = pair[1](*copied, direct_store=True).clone()
                    del copied
                stream.synchronize()
                assert torch.equal(bits(actual), bits(expected))
                record('attention_bf16_stream', shape=shape, exact=True)
                if shape == (2, 129, 769, 767):
                    for operand, bad in [(0, 65504.), (3, float('nan')), (3, float('inf')), (3, -float('inf'))]:
                        accepted = []
                        for op in pair:
                            prepared = [value.clone() for value in op.prepare(*values)]
                            if operand == 3:
                                prepared[3][0] = bad
                            else:
                                prepared[operand].fill_(bad)
                            _, flags = op.launch(prepared)
                            accepted.append(bool((flags.cpu() == -1).all()))
                        assert accepted[0] == accepted[1]
                        record('internal_guard', operand=operand, value=str(bad), acceptance_exact=True)
                    for bad in [float('nan'), float('inf'), -float('inf')]:
                        invalid = [value.clone() for value in values]
                        invalid[0][..., 0, 0] = bad
                        try:
                            pair[1].prepare(*invalid)
                        except FloatingPointError:
                            record('nonfinite_input', value=str(bad), rejected=True)
                        else:
                            raise AssertionError('Invalid input accepted')
                for op in pair:
                    op.close()
                del pair, values, results, expected, actual
            from precompiled_norm import queued_rmsnorm
            for length in [31, 46, 53]:
                for width in [128, 5120, 5376]:
                    value = torch.randn(length, width, device='npu', dtype=torch.bfloat16)
                    gamma = torch.randn(width, device='npu', dtype=torch.bfloat16)
                    reference = torch_npu.npu_rms_norm(value, gamma=gamma, epsilon=1e-6)
                    candidate = queued_rmsnorm.forward(value, gamma, 1e-6)
                    assert torch.equal(bits(candidate[0]), bits(reference[0]))
                    assert torch.equal(bits(candidate[1]), bits(reference[1]))
                    record('text_norm', shape=list(value.shape), bf16_and_rstd_exact=True)
                backing = torch.randn(length, 3 * 7 * 128, device='npu', dtype=torch.bfloat16)
                for offset in [0, 896, 1792]:
                    view = backing[:, offset:offset + 896].view(length, 7, 128)
                    gamma = torch.ones(128, device='npu', dtype=torch.bfloat16)
                    original_bits = bits(backing)
                    reference = torch_npu.npu_rms_norm(view, gamma=gamma, epsilon=1e-6)
                    candidate = queued_rmsnorm.forward(view, gamma, 1e-6, layout=True)
                    assert torch.equal(bits(reference[0]), bits(candidate[0]))
                    assert torch.equal(bits(reference[1]), bits(candidate[1]))
                    assert torch.equal(bits(backing), original_bits)
                    record('text_norm_layout', rows=length, offset=offset, exact=True)
            from runtime_movement import runtime as movement
            from runtime_cast import runtime as cast
            from runtime_rope import runtime as rope
            for length in [17, 46, 53]:
                host_bits = torch.randint(-32768, 32768, (length, 3, 128), dtype=torch.int16)
                source = host_bits.to('npu').view(torch.bfloat16)
                actual = movement.copy_view(source[:, 1])
                assert torch.equal(bits(actual), host_bits[:, 1])
                record('movement', rows=length, offset_view_exact=True)
                source = torch.randn(length, 128, device='npu', dtype=torch.bfloat16)
                expanded = cast.convert(source, torch.float32)
                rounded = cast.convert(expanded, torch.bfloat16)
                assert torch.equal(bits(expanded), bits(source.float()))
                assert torch.equal(bits(rounded), bits(source))
                record('cast', rows=length, expand_and_round_exact=True)
                for dimension in [96, 128]:
                    head_first = dimension == 128
                    shape = (1, 3, length, 128) if head_first else (1, length, 3, 128)
                    x = torch.randn(shape).bfloat16()
                    angles = torch.randn(1, length, dimension // 2)
                    cosine, sine = angles.cos().bfloat16(), angles.sin().bfloat16()
                    if head_first:
                        cosine, sine = [torch.cat((v, v), -1) for v in (cosine, sine)]
                    cos, sin = [v.unsqueeze(1 if head_first else 2) for v in (cosine, sine)]
                    if dimension == 96:
                        cos, sin = [torch.cat((v, v), -1) for v in (cos, sin)]
                    rotated = torch.cat((-x[..., dimension // 2:dimension], x[..., :dimension // 2]), -1)
                    expected = ((x[..., :dimension].float() * cos.float() + rotated.float() * sin.float()).bfloat16()
                                if head_first else x[..., :dimension] * cos + rotated * sin)
                    expected = torch.cat((expected, x[..., dimension:]), -1)
                    actual = rope.forward(x.to('npu'), cosine.to('npu'), sine.to('npu'), dimension, head_first=head_first)
                    assert torch.equal(bits(actual), bits(expected))
                    record('rope', rows=length, rotary_dim=dimension, exact=True)
            import prob_native_attention as route
            from types import SimpleNamespace
            query = torch.randn(1, 128, 1, 128, dtype=torch.bfloat16, device='npu')
            key = torch.randn(1, 512, 1, 128, dtype=torch.bfloat16, device='npu')
            value = torch.randn_like(key)
            fallback = object()
            impl = SimpleNamespace(causal=False, softmax_scale=None)
            os.environ['H3_PROB_NATIVE_ATTN'] = '1'
            os.environ['H3_PROB_NATIVE_ROWMAX'] = 'query64_split'
            mask = torch.zeros(1, 512, dtype=torch.bool, device='npu')
            mask[:, :400] = True
            mask[:, 450] = True
            metadata = SimpleNamespace(attn_mask=mask, extra={'valid_kv_length': 400})
            assert route.run(impl, query, key, value, metadata, lambda *args: fallback) is fallback
            impl.causal = True
            assert route.run(impl, query, key, value, None, lambda *args: fallback) is fallback
            record('router_fallback', nonprefix_mask_and_causal=True)
            report['passed'] = True
        finally:
            for operator in operators:
                operator.close()
            (args.output_dir / 'validation.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({'passed': report['passed'], 'checks': len(report['cases'])}), flush=True)


if __name__ == '__main__':
    main()
