"""Validate eight-rank queued BF16 writes, Attention routing and HCCL."""

import argparse
import json
import os
from pathlib import Path

import torch
import torch.distributed as distributed
import torch_npu

import prob_attention as attention
import prob_direct_output as direct


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, required=True)
    arguments = parser.parse_args()
    rank = int(os.environ['LOCAL_RANK'])
    torch.npu.set_device(rank)
    torch.set_num_threads(1)
    torch.manual_seed(1202 + rank)
    distributed.init_process_group('hccl')
    root = Path(__file__).resolve().parents[1]
    assert Path(attention.__file__).resolve() == root / 'compat/prob_attention.py'
    attention._FP16_COMPUTE = attention._CHECK_FP16 = True
    arguments.output_dir.mkdir(parents=True, exist_ok=True)
    with torch.inference_mode():
        query = torch.randn(1, 7, 129, 64).bfloat16().npu()
        key = torch.randn(1, 7, 144, 64).bfloat16().npu()
        value = torch.randn(1, 7, 144, 64).bfloat16().npu()
        direct._ENABLED = False
        expected = attention.scaled_dot_product_attention(query, key, value).cpu()
        direct._ENABLED = True
        actual = attention.scaled_dot_product_attention(query, key, value).cpu()
        assert torch.equal(expected, actual)
        assert direct._KERNELS
        result = torch.tensor([float(rank + 1)], device=f'npu:{rank}', dtype=torch.float32)
        distributed.all_reduce(result)
        assert result.item() == 36.0
        direct.close()
        distributed.barrier()
    record = {'rank': rank, 'bitwise_equal_to_retained': True,
        'tail_rows': 1, 'heads': 7, 'hccl_sum': 36, 'passed': True}
    (arguments.output_dir / f'rank-{rank}.json').write_text(json.dumps(record, indent=2) + '\n')
    print(json.dumps(record), flush=True)
    distributed.destroy_process_group()


if __name__ == '__main__':
    main()
