"""Build fixed original-910 bit conversion kernels; length is an ABI scalar."""

import argparse
import hashlib
import json
from pathlib import Path

MAX_ELEMENTS = 1 << 30


def configuration(mode, tile):
    if (mode, tile) not in {('expand', 256), ('expand', 4096), ('round', 256)}:
        raise ValueError('Unsupported fixed conversion variant')
    revision = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:12]
    return {'mode': mode, 'tile': tile, 'max_elements': MAX_ELEMENTS,
            'name': f'prob_runtime_cast_{mode}_t{tile}_{revision}'}


def build(mode, tile):
    from tbe import tik
    from tbe.common.platform import set_current_compile_soc_info

    set_current_compile_soc_info('Ascend910')
    config = configuration(mode, tile)
    instance = tik.Tik()
    source = instance.Tensor('uint16' if mode == 'expand' else 'float32',
                             (MAX_ELEMENTS,), name='source', scope=tik.scope_gm)
    output = instance.Tensor('float32' if mode == 'expand' else 'uint16',
                             (MAX_ELEMENTS,), name='output', scope=tik.scope_gm)
    count = instance.InputScalar('int64', name='count')
    tasks = (count + tile - 1) // tile

    def pack(words, destination, temporary):
        halves = words.reinterpret_cast_to('uint16')
        instance.vnchwconv(False, False, [temporary[32 * index] for index in range(16)],
                          [halves[32 * index] for index in range(16)], 2, 1, 1)
        instance.vnchwconv(False, False, [destination[16 * index] for index in range(16)],
                          [temporary[32 * (2 * (index % 8) + 1) + 16 * (index // 8)]
                           for index in range(16)], 1, 0, 0)

    with instance.for_range(0, 32, block_num=32) as core:
        temporary = instance.Tensor('uint16', (512,), name='temporary', scope=tik.scope_ubuf)
        zeros = instance.Tensor('uint16', (512,), name='zeros', scope=tik.scope_ubuf)
        instance.vector_dup(128, zeros, 0, 4, 1, 8)
        if mode == 'expand':
            raw = instance.Tensor('uint16', (tile,), name='raw', scope=tik.scope_ubuf)
            wide = instance.Tensor('float32', (tile,), name='wide', scope=tik.scope_ubuf)
            halves = wide.reinterpret_cast_to('uint16')
        else:
            values = instance.Tensor('float32', (256,), name='values', scope=tik.scope_ubuf)
            high = instance.Tensor('uint16', (256,), name='high', scope=tik.scope_ubuf)
            ones = instance.Tensor('uint16', (256,), name='ones', scope=tik.scope_ubuf)
            parity = instance.Tensor('int32', (256,), name='parity', scope=tik.scope_ubuf)
            bias = instance.Tensor('int32', (256,), name='bias', scope=tik.scope_ubuf)
            rounded = instance.Tensor('int32', (256,), name='rounded', scope=tik.scope_ubuf)
            magnitude = instance.Tensor('float32', (256,), name='magnitude', scope=tik.scope_ubuf)
            bound = instance.Tensor('float32', (256,), name='bound', scope=tik.scope_ubuf)
            infinity = instance.Tensor('float32', (256,), name='infinity', scope=tik.scope_ubuf)
            nan = instance.Tensor('int32', (256,), name='nan', scope=tik.scope_ubuf)
            instance.vector_dup(128, ones, 1, 2, 1, 8)
            instance.vector_dup(64, bias, 32767, 4, 1, 8)
            instance.vector_dup(64, bound, 3.4028234663852886e38, 4, 1, 8)
            instance.vector_dup(64, infinity, float('inf'), 4, 1, 8)
            instance.vector_dup(64, nan, 2143289344, 4, 1, 8)
        with instance.for_range(0, (tasks + 31) // 32) as iteration:
            task = iteration * 32 + core
            with instance.if_scope(task < tasks):
                valid = instance.Scalar('int64', name='valid', init_value=tile)
                with instance.if_scope(task == tasks - 1):
                    valid.set_as(count - task * tile)
                if mode == 'expand':
                    instance.vector_dup(128, raw, 0, tile // 128, 1, 8)
                    instance.data_move(raw, source[task * tile], 0, 1, valid // 16, 0, 0)
                    for chunk in range(tile // 256):
                        instance.vnchwconv(False, False, [temporary[32 * index] for index in range(16)],
                                          [raw[chunk * 256 + 16 * index] for index in range(16)], 1, 0, 0)
                        instance.vnchwconv(False, False, [halves[chunk * 512 + 32 * index] for index in range(16)],
                                          [zeros[0] if index % 2 == 0 else temporary[32 * (index // 2)]
                                           for index in range(16)], 2, 1, 16)
                    instance.data_move(output[task * tile], wide, 0, 1, valid // 8, 0, 0)
                else:
                    instance.vector_dup(64, values, 0, 4, 1, 8)
                    instance.data_move(values, source[task * tile], 0, 1, valid // 8, 0, 0)
                    pack(values, high, temporary)
                    instance.vector_dup(128, ones, 1, 2, 1, 8)
                    instance.vand(128, high, high, ones, 2, 1, 1, 1, 8, 8, 8)
                    instance.vnchwconv(False, False, [temporary[32 * index] for index in range(16)],
                                      [high[16 * index] for index in range(16)], 1, 0, 0)
                    parity_halves = parity.reinterpret_cast_to('uint16')
                    instance.vnchwconv(False, False, [parity_halves[32 * index] for index in range(16)],
                                      [temporary[32 * (index // 2)] if index % 2 == 0 else zeros[0]
                                       for index in range(16)], 2, 1, 16)
                    instance.vadd(64, parity, parity, bias, 4, 1, 1, 1, 8, 8, 8)
                    instance.vadd(64, rounded, values.reinterpret_cast_to('int32'), parity, 4, 1, 1, 1, 8, 8, 8)
                    pack(values, high, temporary)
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
                    instance.vabs(64, magnitude, values, 4, 1, 1, 8, 8)
                    for section in range(4):
                        offset = section * 64
                        infinite = instance.vcmp_eq(64, magnitude[offset], infinity, 1, 1)
                        instance.vsel(64, 0, nan.reinterpret_cast_to('float32')[offset], infinite,
                                      values[offset], nan.reinterpret_cast_to('float32')[offset],
                                      1, 1, 1, 1, 8, 8, 8)
                        finite = instance.vcmp_le(64, magnitude[offset], bound, 1, 1)
                        instance.vsel(64, 0, rounded.reinterpret_cast_to('float32')[offset], finite,
                                      rounded.reinterpret_cast_to('float32')[offset], nan.reinterpret_cast_to('float32')[offset],
                                      1, 1, 1, 1, 8, 8, 8)
                    pack(rounded, high, temporary)
                    instance.data_move(output[task * tile], high, 0, 1, valid // 16, 0, 0)
    instance.BuildCCE(kernel_name=config['name'], inputs=[source], outputs=[output], flowtable=[count])
    return config


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=['expand', 'round'], required=True)
    parser.add_argument('--tile', type=int, required=True)
    arguments = parser.parse_args()
    print(json.dumps(build(arguments.mode, arguments.tile)), flush=True)
