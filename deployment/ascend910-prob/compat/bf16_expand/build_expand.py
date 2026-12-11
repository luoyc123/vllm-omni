import argparse
import hashlib
import json
from pathlib import Path


def configuration(count):
    if count <= 0 or count % 256:
        raise ValueError('Positive element count divisible by 256 required')
    tile = 4096 if count % 4096 == 0 else 256
    revision = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:10]
    return {'count': count, 'tile': tile, 'cores': min(32, count // tile),
            'name': f'prob_bf16_expand_n{count}_{revision}'}


def build(count):
    from tbe import tik
    from tbe.common.platform import set_current_compile_soc_info

    set_current_compile_soc_info('Ascend910')
    config = configuration(count)
    instance = tik.Tik()
    source = instance.Tensor('uint16', (count,), name='source', scope=tik.scope_gm)
    output = instance.Tensor('float32', (count,), name='output', scope=tik.scope_gm)
    tile, cores = config['tile'], config['cores']
    tiles = count // tile
    with instance.for_range(0, cores, block_num=cores) as core:
        raw = instance.Tensor('uint16', (tile,), name='raw', scope=tik.scope_ubuf)
        wide = instance.Tensor('float32', (tile,), name='wide', scope=tik.scope_ubuf)
        temporary = instance.Tensor('uint16', (512,), name='temporary', scope=tik.scope_ubuf)
        zeros = instance.Tensor('uint16', (512,), name='zeros', scope=tik.scope_ubuf)
        instance.vector_dup(128, zeros, 0, 4, 1, 8)
        halves = wide.reinterpret_cast_to('uint16')
        with instance.for_range(0, (tiles + cores - 1) // cores) as iteration:
            tile_index = iteration * cores + core
            with instance.if_scope(tile_index < tiles):
                instance.data_move(raw, source[tile_index * tile], 0, 1, tile // 16, 0, 0)
                for chunk in range(tile // 256):
                    instance.vnchwconv(False, False, [temporary[32 * index] for index in range(16)],
                                      [raw[chunk * 256 + 16 * index] for index in range(16)], 1, 0, 0)
                    instance.vnchwconv(False, False, [halves[chunk * 512 + 32 * index] for index in range(16)],
                                      [zeros[0] if index % 2 == 0 else temporary[32 * (index // 2)]
                                       for index in range(16)], 2, 1, 16)
                instance.data_move(output[tile_index * tile], wide, 0, 1, tile // 8, 0, 0)
    instance.BuildCCE(kernel_name=config['name'], inputs=[source], outputs=[output])
    return config


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--count', type=int, required=True)
    arguments = parser.parse_args()
    print(json.dumps(build(arguments.count)), flush=True)
