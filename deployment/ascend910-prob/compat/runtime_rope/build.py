"""Fixed BF16 H3 RoPE kernels preserving the two observed rounding contracts."""

import argparse
import hashlib
import json
from pathlib import Path

MAX_ELEMENTS = 1 << 30


def configuration(rotary_dim):
    if rotary_dim not in (96, 128):
        raise ValueError('H3 rotary dimensions 96/128 required')
    revision = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:12]
    return {'rotary_dim': rotary_dim, 'head_dim': 128, 'max_elements': MAX_ELEMENTS,
            'name': f'prob_runtime_rope_d{rotary_dim}_{revision}'}


def build(rotary_dim):
    from tbe import tik
    from tbe.common.platform import set_current_compile_soc_info

    set_current_compile_soc_info('Ascend910')
    config = configuration(rotary_dim)
    instance = tik.Tik()
    source = instance.Tensor('uint16', (MAX_ELEMENTS,), name='source', scope=tik.scope_gm)
    cosine = instance.Tensor('uint16', (MAX_ELEMENTS,), name='cosine', scope=tik.scope_gm)
    sine = instance.Tensor('uint16', (MAX_ELEMENTS,), name='sine', scope=tik.scope_gm)
    output = instance.Tensor('uint16', (MAX_ELEMENTS,), name='output', scope=tik.scope_gm)
    names = ['rows', 'length', 'heads', 'source_batch', 'source_sequence', 'source_head',
             'coefficient_batch', 'coefficient_sequence', 'head_first']
    parameters = [instance.InputScalar('int64', name=name) for name in names]
    rows, length, heads, source_batch, source_sequence, source_head, coefficient_batch, coefficient_sequence, head_first = parameters
    half = rotary_dim // 2

    def expand(raw, wide, temporary, zeros):
        instance.vnchwconv(False, False, [temporary[32 * index] for index in range(16)],
                          [raw[16 * index] for index in range(16)], 1, 0, 0)
        halves = wide.reinterpret_cast_to('uint16')
        instance.vnchwconv(False, False, [halves[32 * index] for index in range(16)],
                          [zeros[0] if index % 2 == 0 else temporary[32 * (index // 2)]
                           for index in range(16)], 2, 1, 16)

    def pack(words, destination, temporary):
        halves = words.reinterpret_cast_to('uint16')
        instance.vnchwconv(False, False, [temporary[32 * index] for index in range(16)],
                          [halves[32 * index] for index in range(16)], 2, 1, 1)
        instance.vnchwconv(False, False, [destination[16 * index] for index in range(16)],
                          [temporary[32 * (2 * (index % 8) + 1) + 16 * (index // 8)]
                           for index in range(16)], 1, 0, 0)

    with instance.for_range(0, 32, block_num=32) as core:
        raw_source = instance.Tensor('uint16', (256,), name='raw_source', scope=tik.scope_ubuf)
        raw_cosine = instance.Tensor('uint16', (256,), name='raw_cosine', scope=tik.scope_ubuf)
        raw_sine = instance.Tensor('uint16', (256,), name='raw_sine', scope=tik.scope_ubuf)
        values = instance.Tensor('float32', (256,), name='values', scope=tik.scope_ubuf)
        cos_values = instance.Tensor('float32', (256,), name='cos_values', scope=tik.scope_ubuf)
        sin_values = instance.Tensor('float32', (256,), name='sin_values', scope=tik.scope_ubuf)
        rotated = instance.Tensor('float32', (256,), name='rotated', scope=tik.scope_ubuf)
        high = instance.Tensor('uint16', (256,), name='high', scope=tik.scope_ubuf)
        temporary = instance.Tensor('uint16', (512,), name='temporary', scope=tik.scope_ubuf)
        zeros = instance.Tensor('uint16', (512,), name='zeros', scope=tik.scope_ubuf)
        ones = instance.Tensor('uint16', (256,), name='ones', scope=tik.scope_ubuf)
        parity = instance.Tensor('int32', (256,), name='parity', scope=tik.scope_ubuf)
        bias = instance.Tensor('int32', (256,), name='bias', scope=tik.scope_ubuf)
        rounded = instance.Tensor('int32', (256,), name='rounded', scope=tik.scope_ubuf)
        magnitude = instance.Tensor('float32', (256,), name='magnitude', scope=tik.scope_ubuf)
        bound = instance.Tensor('float32', (256,), name='bound', scope=tik.scope_ubuf)
        infinity = instance.Tensor('float32', (256,), name='infinity', scope=tik.scope_ubuf)
        nan = instance.Tensor('int32', (256,), name='nan', scope=tik.scope_ubuf)
        instance.vector_dup(128, zeros, 0, 4, 1, 8)
        instance.vector_dup(64, bias, 32767, 4, 1, 8)
        instance.vector_dup(64, bound, 3.4028234663852886e38, 4, 1, 8)
        instance.vector_dup(64, infinity, float('inf'), 4, 1, 8)

        def round_bits(value):
            pack(value, high, temporary)
            instance.vector_dup(128, ones, 1, 2, 1, 8)
            instance.vand(128, high, high, ones, 2, 1, 1, 1, 8, 8, 8)
            instance.vnchwconv(False, False, [temporary[32 * index] for index in range(16)],
                              [high[16 * index] for index in range(16)], 1, 0, 0)
            halves = parity.reinterpret_cast_to('uint16')
            instance.vnchwconv(False, False, [halves[32 * index] for index in range(16)],
                              [temporary[32 * (index // 2)] if index % 2 == 0 else zeros[0]
                               for index in range(16)], 2, 1, 16)
            instance.vadd(64, parity, parity, bias, 4, 1, 1, 1, 8, 8, 8)
            instance.vadd(64, rounded, value.reinterpret_cast_to('int32'), parity, 4, 1, 1, 1, 8, 8, 8)
            pack(value, high, temporary)
            instance.vector_dup(128, ones, 32768, 2, 1, 8)
            instance.vand(128, high, high, ones, 2, 1, 1, 1, 8, 8, 8)
            instance.vector_dup(128, ones, 32704, 2, 1, 8)
            instance.vor(128, high, high, ones, 2, 1, 1, 1, 8, 8, 8)
            instance.vnchwconv(False, False, [temporary[32 * index] for index in range(16)],
                              [high[16 * index] for index in range(16)], 1, 0, 0)
            nan_halves = nan.reinterpret_cast_to('uint16')
            instance.vnchwconv(False, False, [nan_halves[32 * index] for index in range(16)],
                              [zeros[0] if index % 2 == 0 else temporary[32 * (index // 2)]
                               for index in range(16)], 2, 1, 16)
            instance.vabs(64, magnitude, value, 4, 1, 1, 8, 8)
            for section in range(4):
                offset = section * 64
                infinite = instance.vcmp_eq(64, magnitude[offset], infinity, 1, 1)
                instance.vsel(64, 0, nan.reinterpret_cast_to('float32')[offset], infinite,
                              value[offset], nan.reinterpret_cast_to('float32')[offset], 1, 1, 1, 1, 8, 8, 8)
                finite = instance.vcmp_le(64, magnitude[offset], bound, 1, 1)
                instance.vsel(64, 0, rounded.reinterpret_cast_to('float32')[offset], finite,
                              rounded.reinterpret_cast_to('float32')[offset], nan.reinterpret_cast_to('float32')[offset],
                              1, 1, 1, 1, 8, 8, 8)
            pack(rounded, high, temporary)

        tasks = (rows + 1) // 2
        with instance.for_range(0, (tasks + 31) // 32) as iteration:
            task = iteration * 32 + core
            with instance.if_scope(task < tasks):
                for buffer in [raw_source, raw_cosine, raw_sine]:
                    instance.vector_dup(128, buffer, 0, 2, 1, 8)
                for local in range(2):
                    row = task * 2 + local
                    with instance.if_scope(row < rows):
                        batch = row // (heads * length)
                        sequence = instance.Scalar('int64', name=f'sequence_{local}')
                        head = instance.Scalar('int64', name=f'head_{local}')
                        with instance.if_scope(head_first == 1):
                            sequence.set_as(row % length)
                            head.set_as(row // length % heads)
                        with instance.else_scope():
                            sequence.set_as(row // heads % length)
                            head.set_as(row % heads)
                        source_offset = batch * source_batch + sequence * source_sequence + head * source_head
                        coefficient_offset = batch * coefficient_batch + sequence * coefficient_sequence
                        instance.data_move(raw_source[local * 128], source[source_offset], 0, 1, 8, 0, 0)
                        if rotary_dim == 128:
                            instance.data_move(raw_cosine[local * 128], cosine[coefficient_offset], 0, 1, 8, 0, 0)
                            instance.data_move(raw_sine[local * 128], sine[coefficient_offset], 0, 1, 8, 0, 0)
                        else:
                            for offset in [0, half]:
                                instance.data_move(raw_cosine[local * 128 + offset], cosine[coefficient_offset],
                                                   0, 1, half // 16, 0, 0)
                                instance.data_move(raw_sine[local * 128 + offset], sine[coefficient_offset],
                                                   0, 1, half // 16, 0, 0)
                expand(raw_source, values, temporary, zeros)
                expand(raw_cosine, cos_values, temporary, zeros)
                expand(raw_sine, sin_values, temporary, zeros)
                instance.vector_dup(64, rotated, 0, 4, 1, 8)
                for local in range(2):
                    offset = local * 128
                    instance.data_move(rotated[offset], values[offset + half], 0, 1, half // 8, 0, 0)
                    instance.data_move(rotated[offset + half], values[offset], 0, 1, half // 8, 0, 0)
                    instance.vmuls(half, rotated[offset], rotated[offset], -1.0, 1, 1, 1, 8, 8)
                instance.vmul(64, values, values, cos_values, 4, 1, 1, 1, 8, 8, 8)
                instance.vmul(64, rotated, rotated, sin_values, 4, 1, 1, 1, 8, 8, 8)
                if rotary_dim == 96:
                    round_bits(values)
                    expand(high, values, temporary, zeros)
                    round_bits(rotated)
                    expand(high, rotated, temporary, zeros)
                instance.vadd(64, values, values, rotated, 4, 1, 1, 1, 8, 8, 8)
                round_bits(values)
                if rotary_dim == 96:
                    for local in range(2):
                        instance.data_move(high[local * 128 + 96], raw_source[local * 128 + 96], 0, 1, 2, 0, 0)
                valid_rows = instance.Scalar('int64', name='valid_rows', init_value=2)
                with instance.if_scope(task * 2 + 1 == rows):
                    valid_rows.set_as(1)
                instance.data_move(output[task * 256], high, 0, 1, valid_rows * 8, 0, 0)
    instance.BuildCCE(kernel_name=config['name'], inputs=[source, cosine, sine], outputs=[output], flowtable=parameters)
    return config


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--rotary-dim', type=int, choices=[96, 128], required=True)
    arguments = parser.parse_args()
    print(json.dumps(build(arguments.rotary_dim)), flush=True)
