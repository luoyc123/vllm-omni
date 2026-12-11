import argparse
import hashlib
import json
from pathlib import Path


def configuration(mode, rows, width, source_stride, destination_stride):
    if (mode not in {'round', 'copy'} or rows <= 0 or width <= 0 or width % 16
            or source_stride < width or destination_stride < width
            or source_stride % 16 or destination_stride % 16):
        raise ValueError('Supported mode and positive aligned row layout required')
    if mode == 'round' and (source_stride != width or destination_stride != width or rows * width % 256):
        raise ValueError('Round requires contiguous layout and count divisible by 256')
    revision = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:10]
    key = f'{mode}_r{rows}_w{width}_s{source_stride}_d{destination_stride}'
    return {'mode': mode, 'rows': rows, 'width': width, 'source_stride': source_stride,
            'destination_stride': destination_stride, 'name': f'prob_bf16_io_{key}_{revision}'}


def build(mode, rows, width, source_stride, destination_stride):
    from tbe import tik
    from tbe.common.platform import set_current_compile_soc_info

    set_current_compile_soc_info('Ascend910')
    config = configuration(mode, rows, width, source_stride, destination_stride)
    instance = tik.Tik()
    source = instance.Tensor('float32' if mode == 'round' else 'uint16',
                             ((rows - 1) * source_stride + width,), name='source', scope=tik.scope_gm)
    output = instance.Tensor('uint16', ((rows - 1) * destination_stride + width,), name='output', scope=tik.scope_gm)
    if mode == 'copy':
        chunk_rows = min(32, max(1, 32768 // width))
        tasks = (rows + chunk_rows - 1) // chunk_rows
        cores = min(32, tasks)
        with instance.for_range(0, cores, block_num=cores) as core:
            buffer = instance.Tensor('uint16', (chunk_rows * width,), name='buffer', scope=tik.scope_ubuf)
            with instance.for_range(0, (tasks + cores - 1) // cores) as iteration:
                task = iteration * cores + core
                with instance.if_scope(task < tasks):
                    count = instance.Scalar('int32', name='count', init_value=chunk_rows)
                    with instance.if_scope(task == tasks - 1):
                        count.set_as(rows - task * chunk_rows)
                    instance.data_move(buffer, source[task * chunk_rows * source_stride], 0, count, width // 16,
                                       (source_stride - width) // 16, 0)
                    instance.data_move(output[task * chunk_rows * destination_stride], buffer, 0, count,
                                       width // 16, 0, (destination_stride - width) // 16)
    else:
        count = rows * width
        tasks = count // 256
        cores = min(32, tasks)

        def pack(words, destination, temporary):
            halves = words.reinterpret_cast_to('uint16')
            instance.vnchwconv(False, False, [temporary[32 * index] for index in range(16)],
                              [halves[32 * index] for index in range(16)], 2, 1, 1)
            instance.vnchwconv(False, False, [destination[16 * index] for index in range(16)],
                              [temporary[32 * (2 * (index % 8) + 1) + 16 * (index // 8)]
                               for index in range(16)], 1, 0, 0)

        with instance.for_range(0, cores, block_num=cores) as core:
            values = instance.Tensor('float32', (256,), name='values', scope=tik.scope_ubuf)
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
            instance.vector_dup(128, ones, 1, 2, 1, 8)
            instance.vector_dup(64, bias, 32767, 4, 1, 8)
            instance.vector_dup(64, bound, 3.4028234663852886e38, 4, 1, 8)
            instance.vector_dup(64, infinity, float('inf'), 4, 1, 8)
            instance.vector_dup(64, nan, 2143289344, 4, 1, 8)
            with instance.for_range(0, (tasks + cores - 1) // cores) as iteration:
                task = iteration * cores + core
                with instance.if_scope(task < tasks):
                    instance.data_move(values, source[task * 256], 0, 1, 32, 0, 0)
                    pack(values, high, temporary)
                    instance.vector_dup(128, ones, 1, 2, 1, 8)
                    instance.vand(128, high, high, ones, 2, 1, 1, 1, 8, 8, 8)
                    instance.vnchwconv(False, False, [temporary[32 * index] for index in range(16)],
                                      [high[16 * index] for index in range(16)], 1, 0, 0)
                    halves = parity.reinterpret_cast_to('uint16')
                    instance.vnchwconv(False, False, [halves[32 * index] for index in range(16)],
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
                    instance.data_move(output[task * 256], high, 0, 1, 16, 0, 0)
    instance.BuildCCE(kernel_name=config['name'], inputs=[source], outputs=[output])
    return config


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', required=True)
    for name in ['rows', 'width', 'source-stride', 'destination-stride']:
        parser.add_argument('--' + name, type=int, required=True)
    arguments = parser.parse_args()
    print(json.dumps(build(arguments.mode, arguments.rows, arguments.width,
                           arguments.source_stride, arguments.destination_stride)), flush=True)
