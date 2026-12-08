import argparse
import hashlib
import json
from pathlib import Path


def configuration(elements):
    tile = 4096
    revision = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:10]
    return {'name': f'prob_bf16_finite_n{elements}_{revision}', 'elements': elements,
            'tile': tile, 'cores': min(32, (elements + tile - 1) // tile)}


def build(elements):
    from tbe import tik
    from tbe.common.platform import set_current_compile_soc_info

    if elements <= 0 or elements % 16:
        raise ValueError('Positive element count divisible by 16 required')
    set_current_compile_soc_info('Ascend910')
    config = configuration(elements)
    tile = config['tile']
    words = tile // 16
    tasks = (elements + tile - 1) // tile
    instance = tik.Tik()
    source = instance.Tensor('uint16', (elements,), name='source', scope=tik.scope_gm)
    flags = instance.Tensor('uint16', (config['cores'], 16), name='flags', scope=tik.scope_gm)
    with instance.for_range(0, config['cores'], block_num=config['cores']) as core:
        values = instance.Tensor('uint16', (tile,), name='values', scope=tik.scope_ubuf)
        exponent = instance.Tensor('uint16', (tile,), name='exponent', scope=tik.scope_ubuf)
        mask = instance.Tensor('uint16', (tile,), name='mask', scope=tik.scope_ubuf)
        bound = instance.Tensor('float16', (tile,), name='bound', scope=tik.scope_ubuf)
        high_mask = instance.Tensor('uint16', (tile,), name='high_mask', scope=tik.scope_ubuf)
        high_bound = instance.Tensor('float16', (tile,), name='high_bound', scope=tik.scope_ubuf)
        compared = instance.Tensor('uint16', (words,), name='compared', scope=tik.scope_ubuf)
        high_compared = instance.Tensor('uint16', (words,), name='high_compared', scope=tik.scope_ubuf)
        accepted = instance.Tensor('uint16', (words,), name='accepted', scope=tik.scope_ubuf)
        instance.vector_dup(128, mask, 0x3f80, tile // 128, 1, 8)
        instance.vector_dup(128, bound, 1.875, tile // 128, 1, 8)
        instance.vector_dup(128, high_mask, 0x4000, tile // 128, 1, 8)
        instance.vector_dup(128, high_bound, 2., tile // 128, 1, 8)
        instance.vector_dup(128, accepted, 65535, words // 128, 1, 8)
        with instance.for_range(0, (tasks + config['cores'] - 1) // config['cores']) as iteration:
            task = iteration * config['cores'] + core
            with instance.if_scope(task < tasks):
                count = instance.Scalar('int32', name='count', init_value=tile)
                with instance.if_scope(task == tasks - 1):
                    count.set_as(elements - (tasks - 1) * tile)
                instance.vector_dup(128, values, 0, tile // 128, 1, 8)
                instance.data_move(values, source[task * tile], 0, 1, count // 16, 0, 0)
                instance.vand(128, exponent, values, mask, tile // 128, 1, 1, 1, 8, 8, 8)
                instance.vcmpv_lt(compared, exponent.reinterpret_cast_to('float16'), bound,
                                 tile // 128, 1, 1, 8, 8)
                instance.vand(128, exponent, values, high_mask, tile // 128, 1, 1, 1, 8, 8, 8)
                instance.vcmpv_lt(high_compared, exponent.reinterpret_cast_to('float16'), high_bound,
                                 tile // 128, 1, 1, 8, 8)
                instance.vor(128, compared, compared, high_compared, words // 128, 1, 1, 1, 8, 8, 8)
                instance.vand(128, accepted, accepted, compared, words // 128, 1, 1, 1, 8, 8, 8)
        for offset in [128, 64, 32, 16]:
            instance.vand(offset, accepted, accepted, accepted[offset], 1, 1, 1, 1, 8, 8, 8)
        instance.data_move(flags[core * 16], accepted, 0, 1, 1, 0, 0)
    instance.BuildCCE(kernel_name=config['name'], inputs=[source], outputs=[flags])
    return config


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--elements', type=int, required=True)
    arguments = parser.parse_args()
    print(json.dumps(build(arguments.elements)), flush=True)
