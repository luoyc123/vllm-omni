"""Independent C100 tiled attention: FP32 online statistics and prefix validity."""
import argparse
import hashlib
import json
from pathlib import Path

QUERY_TILE = 64
KEY_TILE = 128
WIDTH = 128


def configuration(heads, queries, keys, valid_keys):
    if not (1 <= heads <= 8 and 1 <= queries <= 37760 and 1 <= keys <= 37760 and 0 <= valid_keys <= keys):
        raise ValueError('Unsupported specialization')
    query_padded = (queries + QUERY_TILE - 1) // QUERY_TILE * QUERY_TILE
    key_padded = (keys + KEY_TILE - 1) // KEY_TILE * KEY_TILE
    revision = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:10]
    tasks = heads * (query_padded // QUERY_TILE)
    return {'heads': heads, 'queries': queries, 'keys': keys, 'valid_keys': valid_keys,
            'query_padded': query_padded, 'key_padded': key_padded, 'cores': min(32, tasks),
            'query_tile': QUERY_TILE, 'key_tile': KEY_TILE,
            'name': f'prob_native_h{heads}_q{queries}_k{keys}_v{valid_keys}_{revision}'}


def build(heads, queries, keys, valid_keys):
    from tbe import tik
    from tbe.common.platform import set_current_compile_soc_info
    set_current_compile_soc_info('Ascend910')
    config = configuration(heads, queries, keys, valid_keys)
    query_blocks = config['query_padded'] // 16
    key_blocks = config['key_padded'] // 16
    query_groups = QUERY_TILE // 16
    key_groups = KEY_TILE // 16
    score_elements = QUERY_TILE * KEY_TILE
    output_elements = QUERY_TILE * WIDTH
    mask_words = score_elements // 16
    instance = tik.Tik()
    query_gm = instance.Tensor('float16', (heads, 8, query_blocks, 16, 16), name='query_gm', scope=tik.scope_gm)
    key_gm = instance.Tensor('float16', (heads, 8, key_blocks, 16, 16), name='key_gm', scope=tik.scope_gm)
    value_gm = instance.Tensor('float16', (heads, 8, key_blocks, 16, 16), name='value_gm', scope=tik.scope_gm)
    parameters = instance.Tensor('float32', (8,), name='parameters', scope=tik.scope_gm)
    output_gm = instance.Tensor('float32', (heads, 8, query_blocks, 16, 16), name='output_gm', scope=tik.scope_gm)
    flags_gm = instance.Tensor('uint16', (config['cores'], 16), name='flags_gm', scope=tik.scope_gm)

    def unary(method, destination, source, count):
        method(64, destination, source, count // 64, 1, 1, 8, 8)

    def binary(method, destination, left, right, count):
        method(min(64, count), destination, left, right, max(1, count // 64), 1, 1, 1, 8, 8, 8)

    def transpose_square(destination, source, source_offset):
        halves = source.reinterpret_cast_to('uint16')
        destination_halves = destination.reinterpret_cast_to('uint16')
        stage_a = instance.Tensor('uint16', (512,), name='stage_a', scope=tik.scope_ubuf)
        stage_b = instance.Tensor('uint16', (512,), name='stage_b', scope=tik.scope_ubuf)
        instance.vnchwconv(False, False,
                          [stage_a[(i % 2) * 256 + (i // 2) * 16] for i in range(16)],
                          [halves[source_offset * 2 + i * 32] for i in range(16)], 2, 8, 1)
        instance.vnchwconv(False, False,
                          [stage_b[i * 16] for i in range(16)],
                          [stage_a[i * 16] for i in range(16)], 2, 16, 16)
        instance.vnchwconv(False, False,
                          [destination_halves[i * 32] for i in range(16)],
                          [stage_b[(i % 2) * 256 + (i // 2) * 16] for i in range(16)], 2, 1, 8)

    tasks_per_head = config['query_padded'] // QUERY_TILE
    tasks = heads * tasks_per_head
    with instance.for_range(0, config['cores'], block_num=config['cores']) as core:
        q_l1 = instance.Tensor('float16', (8, query_groups, 16, 16), name='q_l1', scope=tik.scope_cbuf)
        k_l1 = instance.Tensor('float16', (8, key_groups, 16, 16), name='k_l1', scope=tik.scope_cbuf)
        v_l1 = instance.Tensor('float16', (key_groups, 8, 16, 16), name='v_l1', scope=tik.scope_cbuf)
        p_l1 = instance.Tensor('float16', (key_groups, query_groups, 16, 16), name='p_l1', scope=tik.scope_cbuf)
        q_l0 = instance.Tensor('float16', (8, query_groups, 16, 16), name='q_l0', scope=tik.scope_ca)
        k_l0 = instance.Tensor('float16', (8, key_groups, 16, 16), name='k_l0', scope=tik.scope_cb)
        p_l0 = instance.Tensor('float16', (key_groups, query_groups, 16, 16), name='p_l0', scope=tik.scope_ca)
        v_l0 = instance.Tensor('float16', (key_groups, 8, 16, 16), name='v_l0', scope=tik.scope_cb)
        qk_l0 = instance.Tensor('float32', (key_groups, query_groups, 16, 16), name='qk_l0', scope=tik.scope_cc)
        qk_next_l0 = instance.Tensor('float32', (key_groups, query_groups, 16, 16), name='qk_next_l0', scope=tik.scope_cc)
        pv_l0 = instance.Tensor('float32', (8, query_groups, 16, 16), name='pv_l0', scope=tik.scope_cc)
        scores = instance.Tensor('float32', (score_elements,), name='scores', scope=tik.scope_ubuf)
        probabilities = instance.Tensor('float16', (score_elements,), name='probabilities', scope=tik.scope_ubuf)
        accumulator = instance.Tensor('float32', (output_elements,), name='accumulator', scope=tik.scope_ubuf)
        partial_output = instance.Tensor('float32', (output_elements,), name='partial_output', scope=tik.scope_ubuf)
        magnitudes = instance.Tensor('float32', (score_elements,), name='magnitudes', scope=tik.scope_ubuf)
        half_bounds = instance.Tensor('float32', (64,), name='half_bounds', scope=tik.scope_ubuf)
        finite_bounds = instance.Tensor('float32', (64,), name='finite_bounds', scope=tik.scope_ubuf)
        compared = instance.Tensor('uint16', (mask_words,), name='compared', scope=tik.scope_ubuf)
        accepted = instance.Tensor('uint16', (mask_words,), name='accepted', scope=tik.scope_ubuf)
        row_candidates = instance.Tensor('float32', (QUERY_TILE * 16,), name='row_candidates', scope=tik.scope_ubuf)
        transposed = instance.Tensor('float32', (256,), name='transposed', scope=tik.scope_ubuf)
        broadcast = instance.Tensor('float32', (QUERY_TILE * 16,), name='broadcast', scope=tik.scope_ubuf)
        maximum = instance.Tensor('float32', (QUERY_TILE,), name='maximum', scope=tik.scope_ubuf)
        next_maximum = instance.Tensor('float32', (QUERY_TILE,), name='next_maximum', scope=tik.scope_ubuf)
        row_sum = instance.Tensor('float32', (64,), name='row_sum', scope=tik.scope_ubuf)
        next_sum = instance.Tensor('float32', (64,), name='next_sum', scope=tik.scope_ubuf)
        correction = instance.Tensor('float32', (QUERY_TILE,), name='correction', scope=tik.scope_ubuf)
        scalar_buffer = instance.Tensor('float32', (8,), name='scalar_buffer', scope=tik.scope_ubuf)
        score_scale = instance.Scalar('float32', name='score_scale')
        value_scale = instance.Scalar('float32', name='value_scale')
        row_value = instance.Scalar('float32', name='row_value')
        instance.data_move(scalar_buffer, parameters, 0, 1, 1, 0, 0)
        score_scale.set_as(scalar_buffer[0])
        value_scale.set_as(scalar_buffer[1])
        instance.vector_dup(128, accepted, 65535, mask_words // 128, 1, 8)
        instance.vector_dup(64, half_bounds, 65504., 1, 1, 8)
        instance.vector_dup(64, finite_bounds, 3.4028234663852886e38, 1, 1, 8)

        score_magnitudes = instance.Tensor('float32', (score_elements,), name='score_magnitudes', scope=tik.scope_ubuf)
        pv_magnitudes = instance.Tensor('float32', (score_elements,), name='pv_magnitudes', scope=tik.scope_ubuf)
        score_compared = instance.Tensor('uint16', (mask_words,), name='score_compared', scope=tik.scope_ubuf)
        pv_compared = instance.Tensor('uint16', (mask_words,), name='pv_compared', scope=tik.scope_ubuf)
        score_accepted = instance.Tensor('uint16', (mask_words,), name='score_accepted', scope=tik.scope_ubuf)
        pv_accepted = instance.Tensor('uint16', (mask_words,), name='pv_accepted', scope=tik.scope_ubuf)
        instance.vector_dup(128, score_accepted, 65535, mask_words // 128, 1, 8)
        instance.vector_dup(128, pv_accepted, 65535, mask_words // 128, 1, 8)

        def check_tensor(source, count, bound_value, strict=False):
            assert count == score_elements == output_elements
            if source is scores and not strict:
                scratch, comparison, destination = score_magnitudes, score_compared, score_accepted
            elif source is partial_output:
                scratch, comparison, destination = pv_magnitudes, pv_compared, pv_accepted
            else:
                scratch, comparison, destination = magnitudes, compared, accepted
            unary(instance.vabs, scratch, source, count)
            bounds_source = half_bounds if strict else finite_bounds
            method = instance.vcmpv_lt if strict else instance.vcmpv_le
            method(comparison, scratch, bounds_source, count // 64, 1, 1, 8, 0)
            instance.vand(128, destination, destination, comparison, mask_words // 128, 1, 1, 1, 8, 8, 8)

        def broadcast_rows(vector):
            halves = vector.reinterpret_cast_to('uint16')
            output_halves = broadcast.reinterpret_cast_to('uint16')
            with instance.new_stmt_scope():
                repeated_halves = instance.Tensor('uint16', (QUERY_TILE * 32,),
                                                   name='repeated_halves', scope=tik.scope_ubuf)
                instance.vnchwconv(False, False,
                                  [repeated_halves[index * 16] for index in range(16)],
                                  [halves[0] for index in range(16)], QUERY_TILE // 8, 16, 1)
                instance.vor([0x5555555555555555, 0x5555555555555555],
                             output_halves, repeated_halves, repeated_halves,
                             QUERY_TILE // 8, 2, 2, 2, 16, 16, 16)
                instance.vor([0xaaaaaaaaaaaaaaaa, 0xaaaaaaaaaaaaaaaa],
                             output_halves, repeated_halves[16], repeated_halves[16],
                             QUERY_TILE // 8, 2, 2, 2, 16, 16, 16)
                instance.vor(128, output_halves[16], output_halves, output_halves,
                             QUERY_TILE // 8, 2, 2, 2, 16, 16, 16)

        with instance.for_range(0, (tasks + config['cores'] - 1) // config['cores']) as iteration:
            task = core + iteration * config['cores']
            with instance.if_scope(task < tasks):
                head = task // tasks_per_head
                query_tile = task % tasks_per_head
                query_offset = head * WIDTH * config['query_padded'] + query_tile * QUERY_TILE * 16
                instance.vector_dup(64, accumulator, 0., output_elements // 64, 1, 8)
                instance.vector_dup(64, row_sum, 0., 1, 1, 8)
                for group in range(query_groups):
                    instance.data_move(q_l1[group * WIDTH * 16], query_gm[query_offset + group * 256],
                                       0, 8, 16, (query_blocks - 1) * 16, 0)
                instance.load2dv1(q_l0, q_l1, 0, 8 * query_groups, 1, 0, False)
                active_tiles = (valid_keys + KEY_TILE - 1) // KEY_TILE
                if active_tiles:
                    key_offset = head * WIDTH * config['key_padded'] + (0) * KEY_TILE * 16
                    instance.data_move(k_l1, key_gm[key_offset], 0, 8, key_groups * 16,
                                       (key_blocks - key_groups) * 16, 0)
                    instance.load2dv1(k_l0, k_l1, 0, 8 * key_groups, 1, 0, False)
                    instance.mmad(qk_l0, q_l0, k_l0, QUERY_TILE, WIDTH, KEY_TILE, 0)
                with instance.for_range(0, active_tiles // 2) as pair:
                    key_tile = pair * 2
                    instance.data_move(scores, qk_l0, 0, 1, key_groups * query_groups, 0, 0)
                    with instance.if_scope((pair * 2 + 1) < active_tiles):
                        key_offset = head * WIDTH * config['key_padded'] + (pair * 2 + 1) * KEY_TILE * 16
                        instance.data_move(k_l1, key_gm[key_offset], 0, 8, key_groups * 16,
                                           (key_blocks - key_groups) * 16, 0)
                        instance.load2dv1(k_l0, k_l1, 0, 8 * key_groups, 1, 0, False)
                        instance.mmad(qk_next_l0, q_l0, k_l0, QUERY_TILE, WIDTH, KEY_TILE, 0)
                    key_offset = head * WIDTH * config['key_padded'] + key_tile * KEY_TILE * 16
                    for group in range(key_groups):
                        instance.data_move(v_l1[group * WIDTH * 16], value_gm[key_offset + group * 256],
                                           0, 8, 16, (key_blocks - 1) * 16, 0)
                    instance.load2dv1(v_l0, v_l1, 0, key_groups * 8, 1, 0, True)
                    check_tensor(scores, score_elements, 65504., True)
                    instance.vconv(64, '', probabilities, scores, score_elements // 64, 1, 1, 4, 8)
                    instance.vconv(64, '', scores, probabilities, score_elements // 64, 1, 1, 8, 4)
                    instance.vmuls(64, scores, scores, score_scale, score_elements // 64, 1, 1, 8, 8)
                    check_tensor(scores, score_elements, 3.4028234663852886e38)
                    if valid_keys % KEY_TILE:
                        with instance.if_scope(key_tile == active_tiles - 1):
                            for column in range(valid_keys % KEY_TILE, KEY_TILE):
                                column_group, lane = divmod(column, 16)
                                mask = 1 << lane
                                instance.vector_dup([0, mask], scores[column_group * QUERY_TILE * 16],
                                                    -3.4028234663852886e38, QUERY_TILE, 1, 2)
                    instance.data_move(row_candidates, scores, 0, 1, QUERY_TILE * 2, 0, 0)
                    for group in range(1, key_groups):
                        binary(instance.vmax, row_candidates, row_candidates,
                               scores[group * QUERY_TILE * 16], QUERY_TILE * 16)
                    for group in range(query_groups):
                        with instance.new_stmt_scope():
                            transpose_square(transposed, row_candidates, group * 256)
                        for span in [8, 4, 2, 1]:
                            binary(instance.vmax, transposed, transposed, transposed[span * 16], span * 16)
                        instance.data_move(next_maximum[group * 16], transposed, 0, 1, 2, 0, 0)
                    with instance.if_scope(key_tile == 0):
                        instance.data_move(maximum, next_maximum, 0, 1, QUERY_TILE // 8, 0, 0)
                        instance.vector_dup(QUERY_TILE, correction, 0., 1, 1, 8)
                    with instance.else_scope():
                        binary(instance.vmax, next_maximum, maximum, next_maximum, QUERY_TILE)
                        binary(instance.vsub, correction, maximum, next_maximum, QUERY_TILE)
                        instance.vexp(QUERY_TILE, correction, correction, 1, 1, 1, 8, 8)
                        instance.data_move(maximum, next_maximum, 0, 1, QUERY_TILE // 8, 0, 0)
                    broadcast_rows(maximum)
                    for group in range(key_groups):
                        binary(instance.vsub, scores[group * QUERY_TILE * 16],
                               scores[group * QUERY_TILE * 16], broadcast, QUERY_TILE * 16)
                    unary(instance.vexp, scores, scores, score_elements)
                    if valid_keys % KEY_TILE:
                        with instance.if_scope(key_tile == active_tiles - 1):
                            for column in range(valid_keys % KEY_TILE, KEY_TILE):
                                column_group, lane = divmod(column, 16)
                                instance.vector_dup([0, 1 << lane], scores[column_group * QUERY_TILE * 16],
                                                    0., QUERY_TILE, 1, 2)
                    instance.vconv(64, '', probabilities, scores, score_elements // 64, 1, 1, 4, 8)
                    for group in range(query_groups):
                        instance.data_move(p_l1[group * KEY_TILE * 16], probabilities[group * 256],
                                           0, key_groups, 16, (query_groups - 1) * 16, 0)
                    instance.load2dv1(p_l0, p_l1, 0, key_groups * query_groups, 1, 0, False)
                    instance.mmad(pv_l0, p_l0, v_l0, QUERY_TILE, KEY_TILE, WIDTH, 0)
                    instance.data_move(row_candidates, scores, 0, 1, QUERY_TILE * 2, 0, 0)
                    for group in range(1, key_groups):
                        binary(instance.vadd, row_candidates, row_candidates,
                               scores[group * QUERY_TILE * 16], QUERY_TILE * 16)
                    instance.vcadd(16, next_sum, row_candidates, QUERY_TILE, 1, 1, 2)
                    binary(instance.vmul, row_sum, row_sum, correction, QUERY_TILE)
                    binary(instance.vadd, row_sum, row_sum, next_sum, QUERY_TILE)
                    broadcast_rows(correction)
                    for group in range(8):
                        binary(instance.vmul, accumulator[group * QUERY_TILE * 16],
                               accumulator[group * QUERY_TILE * 16], broadcast, QUERY_TILE * 16)
                    instance.data_move(partial_output, pv_l0, 0, 1, 8 * query_groups, 0, 0)
                    check_tensor(partial_output, output_elements, 3.4028234663852886e38)
                    binary(instance.vadd, accumulator, accumulator, partial_output, output_elements)
                    key_tile = pair * 2 + 1
                    instance.data_move(scores, qk_next_l0, 0, 1, key_groups * query_groups, 0, 0)
                    with instance.if_scope((pair * 2 + 2) < active_tiles):
                        key_offset = head * WIDTH * config['key_padded'] + (pair * 2 + 2) * KEY_TILE * 16
                        instance.data_move(k_l1, key_gm[key_offset], 0, 8, key_groups * 16,
                                           (key_blocks - key_groups) * 16, 0)
                        instance.load2dv1(k_l0, k_l1, 0, 8 * key_groups, 1, 0, False)
                        instance.mmad(qk_l0, q_l0, k_l0, QUERY_TILE, WIDTH, KEY_TILE, 0)
                    key_offset = head * WIDTH * config['key_padded'] + key_tile * KEY_TILE * 16
                    for group in range(key_groups):
                        instance.data_move(v_l1[group * WIDTH * 16], value_gm[key_offset + group * 256],
                                           0, 8, 16, (key_blocks - 1) * 16, 0)
                    instance.load2dv1(v_l0, v_l1, 0, key_groups * 8, 1, 0, True)
                    check_tensor(scores, score_elements, 65504., True)
                    instance.vconv(64, '', probabilities, scores, score_elements // 64, 1, 1, 4, 8)
                    instance.vconv(64, '', scores, probabilities, score_elements // 64, 1, 1, 8, 4)
                    instance.vmuls(64, scores, scores, score_scale, score_elements // 64, 1, 1, 8, 8)
                    check_tensor(scores, score_elements, 3.4028234663852886e38)
                    if valid_keys % KEY_TILE:
                        with instance.if_scope(key_tile == active_tiles - 1):
                            for column in range(valid_keys % KEY_TILE, KEY_TILE):
                                column_group, lane = divmod(column, 16)
                                mask = 1 << lane
                                instance.vector_dup([0, mask], scores[column_group * QUERY_TILE * 16],
                                                    -3.4028234663852886e38, QUERY_TILE, 1, 2)
                    instance.data_move(row_candidates, scores, 0, 1, QUERY_TILE * 2, 0, 0)
                    for group in range(1, key_groups):
                        binary(instance.vmax, row_candidates, row_candidates,
                               scores[group * QUERY_TILE * 16], QUERY_TILE * 16)
                    for group in range(query_groups):
                        with instance.new_stmt_scope():
                            transpose_square(transposed, row_candidates, group * 256)
                        for span in [8, 4, 2, 1]:
                            binary(instance.vmax, transposed, transposed, transposed[span * 16], span * 16)
                        instance.data_move(next_maximum[group * 16], transposed, 0, 1, 2, 0, 0)
                    with instance.if_scope(key_tile == 0):
                        instance.data_move(maximum, next_maximum, 0, 1, QUERY_TILE // 8, 0, 0)
                        instance.vector_dup(QUERY_TILE, correction, 0., 1, 1, 8)
                    with instance.else_scope():
                        binary(instance.vmax, next_maximum, maximum, next_maximum, QUERY_TILE)
                        binary(instance.vsub, correction, maximum, next_maximum, QUERY_TILE)
                        instance.vexp(QUERY_TILE, correction, correction, 1, 1, 1, 8, 8)
                        instance.data_move(maximum, next_maximum, 0, 1, QUERY_TILE // 8, 0, 0)
                    broadcast_rows(maximum)
                    for group in range(key_groups):
                        binary(instance.vsub, scores[group * QUERY_TILE * 16],
                               scores[group * QUERY_TILE * 16], broadcast, QUERY_TILE * 16)
                    unary(instance.vexp, scores, scores, score_elements)
                    if valid_keys % KEY_TILE:
                        with instance.if_scope(key_tile == active_tiles - 1):
                            for column in range(valid_keys % KEY_TILE, KEY_TILE):
                                column_group, lane = divmod(column, 16)
                                instance.vector_dup([0, 1 << lane], scores[column_group * QUERY_TILE * 16],
                                                    0., QUERY_TILE, 1, 2)
                    instance.vconv(64, '', probabilities, scores, score_elements // 64, 1, 1, 4, 8)
                    for group in range(query_groups):
                        instance.data_move(p_l1[group * KEY_TILE * 16], probabilities[group * 256],
                                           0, key_groups, 16, (query_groups - 1) * 16, 0)
                    instance.load2dv1(p_l0, p_l1, 0, key_groups * query_groups, 1, 0, False)
                    instance.mmad(pv_l0, p_l0, v_l0, QUERY_TILE, KEY_TILE, WIDTH, 0)
                    instance.data_move(row_candidates, scores, 0, 1, QUERY_TILE * 2, 0, 0)
                    for group in range(1, key_groups):
                        binary(instance.vadd, row_candidates, row_candidates,
                               scores[group * QUERY_TILE * 16], QUERY_TILE * 16)
                    instance.vcadd(16, next_sum, row_candidates, QUERY_TILE, 1, 1, 2)
                    binary(instance.vmul, row_sum, row_sum, correction, QUERY_TILE)
                    binary(instance.vadd, row_sum, row_sum, next_sum, QUERY_TILE)
                    broadcast_rows(correction)
                    for group in range(8):
                        binary(instance.vmul, accumulator[group * QUERY_TILE * 16],
                               accumulator[group * QUERY_TILE * 16], broadcast, QUERY_TILE * 16)
                    instance.data_move(partial_output, pv_l0, 0, 1, 8 * query_groups, 0, 0)
                    check_tensor(partial_output, output_elements, 3.4028234663852886e38)
                    binary(instance.vadd, accumulator, accumulator, partial_output, output_elements)
                if active_tiles % 2:
                    key_tile = active_tiles - 1
                    instance.data_move(scores, qk_l0, 0, 1, key_groups * query_groups, 0, 0)
                    key_offset = head * WIDTH * config['key_padded'] + key_tile * KEY_TILE * 16
                    for group in range(key_groups):
                        instance.data_move(v_l1[group * WIDTH * 16], value_gm[key_offset + group * 256],
                                           0, 8, 16, (key_blocks - 1) * 16, 0)
                    instance.load2dv1(v_l0, v_l1, 0, key_groups * 8, 1, 0, True)
                    check_tensor(scores, score_elements, 65504., True)
                    instance.vconv(64, '', probabilities, scores, score_elements // 64, 1, 1, 4, 8)
                    instance.vconv(64, '', scores, probabilities, score_elements // 64, 1, 1, 8, 4)
                    instance.vmuls(64, scores, scores, score_scale, score_elements // 64, 1, 1, 8, 8)
                    check_tensor(scores, score_elements, 3.4028234663852886e38)
                    if valid_keys % KEY_TILE:
                        with instance.if_scope(key_tile == active_tiles - 1):
                            for column in range(valid_keys % KEY_TILE, KEY_TILE):
                                column_group, lane = divmod(column, 16)
                                mask = 1 << lane
                                instance.vector_dup([0, mask], scores[column_group * QUERY_TILE * 16],
                                                    -3.4028234663852886e38, QUERY_TILE, 1, 2)
                    instance.data_move(row_candidates, scores, 0, 1, QUERY_TILE * 2, 0, 0)
                    for group in range(1, key_groups):
                        binary(instance.vmax, row_candidates, row_candidates,
                               scores[group * QUERY_TILE * 16], QUERY_TILE * 16)
                    for group in range(query_groups):
                        with instance.new_stmt_scope():
                            transpose_square(transposed, row_candidates, group * 256)
                        for span in [8, 4, 2, 1]:
                            binary(instance.vmax, transposed, transposed, transposed[span * 16], span * 16)
                        instance.data_move(next_maximum[group * 16], transposed, 0, 1, 2, 0, 0)
                    with instance.if_scope(key_tile == 0):
                        instance.data_move(maximum, next_maximum, 0, 1, QUERY_TILE // 8, 0, 0)
                        instance.vector_dup(QUERY_TILE, correction, 0., 1, 1, 8)
                    with instance.else_scope():
                        binary(instance.vmax, next_maximum, maximum, next_maximum, QUERY_TILE)
                        binary(instance.vsub, correction, maximum, next_maximum, QUERY_TILE)
                        instance.vexp(QUERY_TILE, correction, correction, 1, 1, 1, 8, 8)
                        instance.data_move(maximum, next_maximum, 0, 1, QUERY_TILE // 8, 0, 0)
                    broadcast_rows(maximum)
                    for group in range(key_groups):
                        binary(instance.vsub, scores[group * QUERY_TILE * 16],
                               scores[group * QUERY_TILE * 16], broadcast, QUERY_TILE * 16)
                    unary(instance.vexp, scores, scores, score_elements)
                    if valid_keys % KEY_TILE:
                        with instance.if_scope(key_tile == active_tiles - 1):
                            for column in range(valid_keys % KEY_TILE, KEY_TILE):
                                column_group, lane = divmod(column, 16)
                                instance.vector_dup([0, 1 << lane], scores[column_group * QUERY_TILE * 16],
                                                    0., QUERY_TILE, 1, 2)
                    instance.vconv(64, '', probabilities, scores, score_elements // 64, 1, 1, 4, 8)
                    for group in range(query_groups):
                        instance.data_move(p_l1[group * KEY_TILE * 16], probabilities[group * 256],
                                           0, key_groups, 16, (query_groups - 1) * 16, 0)
                    instance.load2dv1(p_l0, p_l1, 0, key_groups * query_groups, 1, 0, False)
                    instance.mmad(pv_l0, p_l0, v_l0, QUERY_TILE, KEY_TILE, WIDTH, 0)
                    instance.data_move(row_candidates, scores, 0, 1, QUERY_TILE * 2, 0, 0)
                    for group in range(1, key_groups):
                        binary(instance.vadd, row_candidates, row_candidates,
                               scores[group * QUERY_TILE * 16], QUERY_TILE * 16)
                    instance.vcadd(16, next_sum, row_candidates, QUERY_TILE, 1, 1, 2)
                    binary(instance.vmul, row_sum, row_sum, correction, QUERY_TILE)
                    binary(instance.vadd, row_sum, row_sum, next_sum, QUERY_TILE)
                    broadcast_rows(correction)
                    for group in range(8):
                        binary(instance.vmul, accumulator[group * QUERY_TILE * 16],
                               accumulator[group * QUERY_TILE * 16], broadcast, QUERY_TILE * 16)
                    instance.data_move(partial_output, pv_l0, 0, 1, 8 * query_groups, 0, 0)
                    check_tensor(partial_output, output_elements, 3.4028234663852886e38)
                    binary(instance.vadd, accumulator, accumulator, partial_output, output_elements)
                if valid_keys:
                    instance.vector_dup(64, next_sum, 0., 1, 1, 8)
                    instance.vcmpv_gt(compared, row_sum, next_sum, 1, 1, 1, 8, 8)
                    instance.vand(QUERY_TILE // 16, accepted, accepted, compared, 1, 1, 1, 1, 8, 8, 8)
                    broadcast_rows(row_sum)
                    for group in range(8):
                        binary(instance.vdiv, accumulator[group * QUERY_TILE * 16],
                               accumulator[group * QUERY_TILE * 16], broadcast, QUERY_TILE * 16)
                    instance.vmuls(64, accumulator, accumulator, value_scale, output_elements // 64, 1, 1, 8, 8)
                    check_tensor(accumulator, output_elements, 3.4028234663852886e38)
                if (query_blocks - query_groups) * 32 <= 65535:
                    instance.data_move(output_gm[query_offset], accumulator, 0, 8, query_groups * 32,
                                       0, (query_blocks - query_groups) * 32)
                else:
                    for group in range(8):
                        instance.data_move(output_gm[query_offset + group * config['query_padded'] * 16],
                                           accumulator[group * QUERY_TILE * 16], 0, 1, query_groups * 32, 0, 0)
        instance.vand(128, accepted, accepted, score_accepted, mask_words // 128, 1, 1, 1, 8, 8, 8)
        instance.vand(128, accepted, accepted, pv_accepted, mask_words // 128, 1, 1, 1, 8, 8, 8)
        for offset in [256, 128, 64, 32, 16]:
            instance.vand(min(offset, 128), accepted, accepted, accepted[offset], max(1, offset // 128), 1, 1, 1, 8, 8, 8)
        instance.data_move(flags_gm[core * 16], accepted, 0, 1, 1, 0, 0)
    instance.BuildCCE(kernel_name=config['name'], inputs=[query_gm, key_gm, value_gm, parameters],
                      outputs=[output_gm, flags_gm])
    return config


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    for argument in ['heads', 'queries', 'keys', 'valid-keys']:
        parser.add_argument('--' + argument, type=int, required=True)
    arguments = parser.parse_args()
    print(json.dumps(build(arguments.heads, arguments.queries, arguments.keys, arguments.valid_keys)), flush=True)
