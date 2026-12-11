"""Compile an isolated finite-FP32 to BF16-bit direct store for original 910."""

import argparse
import json
from pathlib import Path


def build(heads, rows, total_rows, width, start):
    from tbe import tik
    from tbe.common.platform import set_current_compile_soc_info

    set_current_compile_soc_info('Ascend910')
    assert heads > 0 and rows > 0 and total_rows >= start + rows and start >= 0
    assert width > 0 and width % 16 == 0
    instance = tik.Tik()
    source = instance.Tensor('uint32', (heads, rows, width), name='source', scope=tik.scope_gm)
    destination = instance.Tensor('uint16', (heads, total_rows, width), name='destination', scope=tik.scope_gm)
    per_head = rows * width
    tiles_per_head = (per_head + 255) // 256
    tasks = heads * tiles_per_head
    cores = min(32, tasks)

    def pack_high(words, packed, transpose):
        halves = words.reinterpret_cast_to('uint16')
        instance.vnchwconv(False, False,
            [transpose[32 * index] for index in range(16)],
            [halves[32 * index] for index in range(16)], 2, 1, 1)
        instance.vnchwconv(False, False,
            [packed[16 * index] for index in range(16)],
            [transpose[32 * (2 * (index % 8) + 1) + 16 * (index // 8)]
             for index in range(16)], 1, 0, 0)

    with instance.for_range(0, cores, block_num=cores) as core:
        raw = instance.Tensor('uint32', (256,), name='raw', scope=tik.scope_ubuf)
        high = instance.Tensor('uint16', (256,), name='high', scope=tik.scope_ubuf)
        ones = instance.Tensor('uint16', (256,), name='ones', scope=tik.scope_ubuf)
        zeros = instance.Tensor('uint16', (512,), name='zeros', scope=tik.scope_ubuf)
        temporary = instance.Tensor('uint16', (512,), name='temporary', scope=tik.scope_ubuf)
        parity = instance.Tensor('int32', (256,), name='parity', scope=tik.scope_ubuf)
        bias = instance.Tensor('int32', (256,), name='bias', scope=tik.scope_ubuf)
        rounded = instance.Tensor('int32', (256,), name='rounded', scope=tik.scope_ubuf)
        instance.vector_dup(128, ones, 1, 2, 1, 8)
        instance.vector_dup(128, zeros, 0, 4, 1, 8)
        instance.vector_dup(64, bias, 32767, 4, 1, 8)
        with instance.for_range(0, (tasks + cores - 1) // cores) as iteration:
            task = iteration * cores + core
            with instance.if_scope(task < tasks):
                head = task // tiles_per_head
                tile = task % tiles_per_head
                valid = instance.Scalar('int32', name='valid', init_value=256)
                with instance.if_scope(tile == tiles_per_head - 1):
                    valid.set_as(per_head - (tiles_per_head - 1) * 256)
                instance.vector_dup(64, raw.reinterpret_cast_to('int32'), 0, 4, 1, 8)
                instance.data_move(raw, source[head * per_head + tile * 256], 0, 1, valid // 8, 0, 0)
                pack_high(raw, high, temporary)
                instance.vand(128, high, high, ones, 2, 1, 1, 1, 8, 8, 8)
                instance.vnchwconv(False, False,
                    [temporary[32 * index] for index in range(16)],
                    [high[16 * index] for index in range(16)], 1, 0, 0)
                parity_halves = parity.reinterpret_cast_to('uint16')
                instance.vnchwconv(False, False,
                    [parity_halves[32 * index] for index in range(16)],
                    [temporary[32 * (index // 2)] if index % 2 == 0 else zeros[0]
                     for index in range(16)], 2, 1, 16)
                instance.vadd(64, parity, parity, bias, 4, 1, 1, 1, 8, 8, 8)
                instance.vadd(64, rounded, raw.reinterpret_cast_to('int32'), parity,
                              4, 1, 1, 1, 8, 8, 8)
                pack_high(rounded, high, temporary)
                target_offset = head * total_rows * width + start * width + tile * 256
                instance.data_move(destination[target_offset], high, 0, 1, valid // 16, 0, 0)
    name = f'prob_bf16_store_h{heads}_r{rows}_t{total_rows}_w{width}_s{start}'
    instance.BuildCCE(kernel_name=name, inputs=[source, destination], outputs=[])
    return name


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--heads', type=int, required=True)
    parser.add_argument('--rows', type=int, required=True)
    parser.add_argument('--total-rows', type=int, required=True)
    parser.add_argument('--width', type=int, required=True)
    parser.add_argument('--start', type=int, required=True)
    arguments = parser.parse_args()
    kernel = build(arguments.heads, arguments.rows, arguments.total_rows, arguments.width, arguments.start)
    print(json.dumps({'kernel': kernel, 'compiled': True, 'target': 'Ascend910',
                      'finite_inputs_only': True, 'model_values_pass_through_fp16': False}), flush=True)
