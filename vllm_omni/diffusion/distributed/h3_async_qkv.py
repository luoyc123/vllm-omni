# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Overlap MiniMax-H3's three strict Ulysses All-to-All submissions."""

from typing import Any

import torch
import torch.distributed as dist

# An ambiguous collective failure must retain buffers until worker exit.
_failed_exchanges: list[Any] = []


def raise_if_failed() -> None:
    if _failed_exchanges:
        raise RuntimeError("A prior asynchronous QKV collective failed; restart this worker")


def eligible(inputs: tuple[torch.Tensor, torch.Tensor, torch.Tensor], group: Any) -> bool:
    """Check every constraint before submitting the first collective."""
    query, key, value = inputs
    return (
        not _failed_exchanges
        and not torch.is_grad_enabled()
        and not torch.compiler.is_compiling()
        and dist.get_world_size(group) == 4
        and query.ndim == key.ndim == value.ndim == 4
        and query.shape == key.shape == value.shape
        and query.shape[0] == 1
        and query.shape[1] > 0
        and query.shape[2:] == (56, 128)
        and query.dtype == key.dtype == value.dtype == torch.bfloat16
        and query.device == key.device == value.device
        and query.device.type == "npu"
        and all(t.layout == torch.strided and not t.requires_grad for t in inputs)
    )


def exchange(
    group: Any, inputs: tuple[torch.Tensor, torch.Tensor, torch.Tensor]
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Keep the legacy wire layout and order, waiting once after all launches."""
    raise_if_failed()
    if not eligible(inputs, group):
        raise ValueError("MiniMax-H3 asynchronous QKV requires strict four-rank BF16 NPU inputs")
    query = inputs[0]
    batch, local_seq, heads, width = query.shape
    world_size = 4
    # Hold original inputs, packed sends, receives and Work objects through
    # every wait. Never retry with the synchronous path after a partial launch.
    owner: list[Any] = [inputs]
    launched = False
    try:
        for tensor in inputs:
            send = tensor.reshape(batch, local_seq, world_size, heads // world_size, width)
            send = send.transpose(0, 2).contiguous()
            receive = torch.empty_like(send)
            owner.append((send, receive))
            launched = True
            work = dist.all_to_all_single(receive, send, group=group, async_op=True)
            if work is None:
                raise RuntimeError("Asynchronous QKV All-to-All returned no Work handle")
            owner.append(work)
        for item in owner:
            if hasattr(item, "wait") and item.wait() is False:
                raise RuntimeError("Asynchronous QKV All-to-All did not complete")
        outputs = []
        for item in owner:
            if isinstance(item, tuple) and len(item) == 2:
                receive = item[1]
                output = receive.reshape(world_size * local_seq, batch, heads // world_size, width)
                outputs.append(
                    output.transpose(0, 1)
                    .contiguous()
                    .reshape(batch, world_size * local_seq, heads // world_size, width)
                )
        return outputs[0], outputs[1], outputs[2]
    except BaseException:
        if launched:
            _failed_exchanges.append(owner)
        raise
