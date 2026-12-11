import argparse
import hashlib
import json
from pathlib import Path


def configuration(rows, width, conditions, stride, eps):
    if rows <= 0 or rows % 4 or width % 256 or conditions <= 0 or stride < width:
        raise ValueError('Aligned positive rows/width and valid condition table required')
    revision = hashlib.sha256(Path(__file__).read_bytes() + Path(__file__).with_name('bit_math.py').read_bytes()).hexdigest()[:10]
    return {'rows': rows, 'width': width, 'conditions': conditions, 'stride': stride, 'eps': eps,
            'cores': min(32, rows), 'name': f'prob_affine_r{rows}_w{width}_g{conditions}_s{stride}_{revision}'}


def build(rows, width, conditions, stride, eps):
    from tbe import tik
    from tbe.common.platform import set_current_compile_soc_info
    from bit_math import BitMath

    set_current_compile_soc_info('Ascend910')
    config = configuration(rows, width, conditions, stride, eps)
    instance = tik.Tik()
    source = instance.Tensor('float32', (rows, width), name='source', scope=tik.scope_gm)
    inverse = instance.Tensor('float32', (rows,), name='inverse', scope=tik.scope_gm)
    weight = instance.Tensor('uint16', (width,), name='weight', scope=tik.scope_gm)
    shift = instance.Tensor('uint16', ((conditions - 1) * stride + width,), name='shift', scope=tik.scope_gm)
    scale = instance.Tensor('uint16', ((conditions - 1) * stride + width,), name='scale', scope=tik.scope_gm)
    indices = instance.Tensor('int64', (rows,), name='indices', scope=tik.scope_gm)
    output = instance.Tensor('uint16', (rows, width), name='output', scope=tik.scope_gm)
    flags = instance.Tensor('int32', (config['cores'], 8), name='flags', scope=tik.scope_gm)
    with instance.for_range(0, config['cores'], block_num=config['cores']) as core:
        bits = BitMath(instance, tik)
        values = instance.Tensor('float32', (256,), name='values', scope=tik.scope_ubuf)
        weight_wide = instance.Tensor('float32', (256,), name='weight_wide', scope=tik.scope_ubuf)
        shift_wide = instance.Tensor('float32', (256,), name='shift_wide', scope=tik.scope_ubuf)
        scale_wide = instance.Tensor('float32', (256,), name='scale_wide', scope=tik.scope_ubuf)
        raw = instance.Tensor('uint16', (256,), name='raw', scope=tik.scope_ubuf)
        packed = instance.Tensor('uint16', (256,), name='packed', scope=tik.scope_ubuf)
        inverse_buffer = instance.Tensor('float32', (8,), name='inverse_buffer', scope=tik.scope_ubuf)
        multiplier_buffer = instance.Tensor('float32', (256,), name='multiplier_buffer', scope=tik.scope_ubuf)
        ones = instance.Tensor('float32', (256,), name='ones', scope=tik.scope_ubuf)
        index_buffer = instance.Tensor('int64', (4,), name='index_buffer', scope=tik.scope_ubuf)
        accepted = instance.Tensor('int32', (8,), name='accepted', scope=tik.scope_ubuf)
        index = instance.Scalar('int64', name='index')
        multiplier = instance.Scalar('float32', name='multiplier')
        instance.vector_dup(8, accepted, 1, 1, 1, 8)
        instance.vector_dup(64, ones, 1., 4, 1, 8)
        with instance.for_range(0, (rows + config['cores'] - 1) // config['cores']) as iteration:
            row = iteration * config['cores'] + core
            with instance.if_scope(row < rows):
                instance.data_move(index_buffer, indices[row // 4 * 4], 0, 1, 1, 0, 0)
                index.set_as(index_buffer[row % 4])
                instance.data_move(inverse_buffer, inverse[row // 8 * 8], 0, 1, 1, 0, 0)
                multiplier.set_as(inverse_buffer[row % 8])
                instance.vector_dup(64, multiplier_buffer, multiplier, 4, 1, 8)
                with instance.if_scope((index >= 0) & (index < conditions)):
                    with instance.for_range(0, width // 256) as tile:
                        offset = tile * 256
                        instance.data_move(values, source[row * width + offset], 0, 1, 32, 0, 0)
                        for tensor, destination, base in [(weight, weight_wide, 0), (shift, shift_wide, index * stride),
                                                         (scale, scale_wide, index * stride)]:
                            instance.data_move(raw, tensor[base + offset], 0, 1, 16, 0, 0)
                            bits.expand(raw, destination)
                        instance.vmul(64, values, values, multiplier_buffer, 4, 1, 1, 1, 8, 8, 8)
                        instance.vmul(64, values, values, weight_wide, 4, 1, 1, 1, 8, 8, 8)
                        instance.vadd(64, scale_wide, scale_wide, ones, 4, 1, 1, 1, 8, 8, 8)
                        instance.vmul(64, values, values, scale_wide, 4, 1, 1, 1, 8, 8, 8)
                        instance.vadd(64, values, values, shift_wide, 4, 1, 1, 1, 8, 8, 8)
                        bits.round(values, packed)
                        instance.data_move(output[row * width + offset], packed, 0, 1, 16, 0, 0)
                with instance.else_scope():
                    instance.vector_dup(8, accepted, 0, 1, 1, 8)
        instance.data_move(flags[core * 8], accepted, 0, 1, 1, 0, 0)
    instance.BuildCCE(kernel_name=config['name'], inputs=[source, inverse, weight, shift, scale, indices], outputs=[output, flags])
    return config


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--rows', type=int, required=True)
    parser.add_argument('--width', type=int, required=True)
    parser.add_argument('--conditions', type=int, required=True)
    parser.add_argument('--stride', type=int, required=True)
    parser.add_argument('--eps', type=float, required=True)
    arguments = parser.parse_args()
    print(json.dumps(build(arguments.rows, arguments.width, arguments.conditions, arguments.stride, arguments.eps)), flush=True)
