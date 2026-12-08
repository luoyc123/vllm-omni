import argparse
import hashlib
import json
from pathlib import Path


def configuration(rows, width, conditions, condition_stride):
    if rows <= 0 or width <= 0 or width % 256 or conditions <= 0 or condition_stride < width:
        raise ValueError('Positive rows and conditions, width divisible by 256 required')
    revision = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:10]
    return {'rows': rows, 'width': width, 'conditions': conditions, 'condition_stride': condition_stride,
            'cores': min(32, rows),
            'name': f'prob_gate_r{rows}_w{width}_g{conditions}_s{condition_stride}_{revision}'}


def build(rows, width, conditions, condition_stride):
    from tbe import tik
    from tbe.common.platform import set_current_compile_soc_info

    set_current_compile_soc_info('Ascend910')
    config = configuration(rows, width, conditions, condition_stride)
    instance = tik.Tik()
    residual = instance.Tensor('uint16', (rows, width), name='residual', scope=tik.scope_gm)
    branch = instance.Tensor('uint16', (rows, width), name='branch', scope=tik.scope_gm)
    gate = instance.Tensor('uint16', ((conditions - 1) * condition_stride + width,), name='gate', scope=tik.scope_gm)
    indices = instance.Tensor('int64', ((rows + 3) // 4 * 4,), name='indices', scope=tik.scope_gm)
    output = instance.Tensor('uint16', (rows, width), name='output', scope=tik.scope_gm)
    flags = instance.Tensor('int32', (config['cores'], 8), name='flags', scope=tik.scope_gm)

    def expand(source, destination, temporary, zeros):
        instance.vnchwconv(False, False, [temporary[32 * index] for index in range(16)],
                          [source[16 * index] for index in range(16)], 1, 0, 0)
        halves = destination.reinterpret_cast_to('uint16')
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

    with instance.for_range(0, config['cores'], block_num=config['cores']) as core:
        residual_bits = instance.Tensor('uint16', (256,), name='residual_bits', scope=tik.scope_ubuf)
        branch_bits = instance.Tensor('uint16', (256,), name='branch_bits', scope=tik.scope_ubuf)
        gate_bits = instance.Tensor('uint16', (256,), name='gate_bits', scope=tik.scope_ubuf)
        output_bits = instance.Tensor('uint16', (256,), name='output_bits', scope=tik.scope_ubuf)
        residual_wide = instance.Tensor('float32', (256,), name='residual_wide', scope=tik.scope_ubuf)
        branch_wide = instance.Tensor('float32', (256,), name='branch_wide', scope=tik.scope_ubuf)
        gate_wide = instance.Tensor('float32', (256,), name='gate_wide', scope=tik.scope_ubuf)
        temporary = instance.Tensor('uint16', (512,), name='temporary', scope=tik.scope_ubuf)
        zeros = instance.Tensor('uint16', (512,), name='zeros', scope=tik.scope_ubuf)
        ones = instance.Tensor('uint16', (256,), name='ones', scope=tik.scope_ubuf)
        parity = instance.Tensor('int32', (256,), name='parity', scope=tik.scope_ubuf)
        rounded = instance.Tensor('int32', (256,), name='rounded', scope=tik.scope_ubuf)
        bias = instance.Tensor('int32', (256,), name='bias', scope=tik.scope_ubuf)
        magnitude = instance.Tensor('float32', (256,), name='magnitude', scope=tik.scope_ubuf)
        finite_bound = instance.Tensor('float32', (256,), name='finite_bound', scope=tik.scope_ubuf)
        indices_ub = instance.Tensor('int64', (4,), name='indices_ub', scope=tik.scope_ubuf)
        accepted = instance.Tensor('int32', (8,), name='accepted', scope=tik.scope_ubuf)
        index = instance.Scalar('int64', name='index')
        instance.vector_dup(128, zeros, 0, 4, 1, 8)
        instance.vector_dup(128, ones, 1, 2, 1, 8)
        instance.vector_dup(64, bias, 32767, 4, 1, 8)
        instance.vector_dup(64, finite_bound, 3.4028234663852886e38, 4, 1, 8)
        instance.vector_dup(8, accepted, 1, 1, 1, 8)
        with instance.for_range(0, (rows + config['cores'] - 1) // config['cores']) as iteration:
            row = iteration * config['cores'] + core
            with instance.if_scope(row < rows):
                instance.data_move(indices_ub, indices[row // 4 * 4], 0, 1, 1, 0, 0)
                index.set_as(indices_ub[row % 4])
                with instance.if_scope((index >= 0) & (index < conditions)):
                    with instance.for_range(0, width // 256) as tile:
                        offset = tile * 256
                        instance.data_move(residual_bits, residual[row * width + offset], 0, 1, 16, 0, 0)
                        instance.data_move(branch_bits, branch[row * width + offset], 0, 1, 16, 0, 0)
                        instance.data_move(gate_bits, gate[index * condition_stride + offset], 0, 1, 16, 0, 0)
                        expand(residual_bits, residual_wide, temporary, zeros)
                        expand(branch_bits, branch_wide, temporary, zeros)
                        expand(gate_bits, gate_wide, temporary, zeros)
                        instance.vmul(64, branch_wide, gate_wide, branch_wide, 4, 1, 1, 1, 8, 8, 8)
                        instance.vadd(64, residual_wide, residual_wide, branch_wide, 4, 1, 1, 1, 8, 8, 8)
                        pack(residual_wide, output_bits, temporary)
                        instance.vand(128, output_bits, output_bits, ones, 2, 1, 1, 1, 8, 8, 8)
                        instance.vnchwconv(False, False, [temporary[32 * index] for index in range(16)],
                                          [output_bits[16 * index] for index in range(16)], 1, 0, 0)
                        halves = parity.reinterpret_cast_to('uint16')
                        instance.vnchwconv(False, False, [halves[32 * index] for index in range(16)],
                                          [temporary[32 * (index // 2)] if index % 2 == 0 else zeros[0]
                                           for index in range(16)], 2, 1, 16)
                        instance.vadd(64, parity, parity, bias, 4, 1, 1, 1, 8, 8, 8)
                        instance.vadd(64, rounded, residual_wide.reinterpret_cast_to('int32'), parity,
                                      4, 1, 1, 1, 8, 8, 8)
                        instance.vabs(64, magnitude, residual_wide, 4, 1, 1, 8, 8)
                        for section in range(4):
                            comparison = instance.vcmp_le(64, magnitude[section * 64], finite_bound, 1, 1)
                            instance.vsel(64, 0, rounded.reinterpret_cast_to('float32')[section * 64],
                                          comparison, rounded.reinterpret_cast_to('float32')[section * 64],
                                          residual_wide[section * 64], 1, 1, 1, 1, 8, 8, 8)
                        pack(rounded, output_bits, temporary)
                        instance.data_move(output[row * width + offset], output_bits, 0, 1, 16, 0, 0)
                with instance.else_scope():
                    instance.vector_dup(8, accepted, 0, 1, 1, 8)
        instance.data_move(flags[core * 8], accepted, 0, 1, 1, 0, 0)
    instance.BuildCCE(kernel_name=config['name'], inputs=[residual, gate, branch, indices], outputs=[output, flags])
    return config


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--rows', type=int, required=True)
    parser.add_argument('--width', type=int, required=True)
    parser.add_argument('--conditions', type=int, required=True)
    parser.add_argument('--condition-stride', type=int, required=True)
    arguments = parser.parse_args()
    print(json.dumps(build(arguments.rows, arguments.width, arguments.conditions, arguments.condition_stride)), flush=True)
