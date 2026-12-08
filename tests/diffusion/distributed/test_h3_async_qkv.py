# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Check the H3 async exchange against the ordinary Ulysses wire layout."""

import pytest
import torch

from vllm_omni.diffusion.distributed import comm, h3_async_qkv

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


class _Completed:
    def wait(self) -> bool:
        return True


def test_async_qkv_preserves_strict_all_to_all_layout(monkeypatch) -> None:
    monkeypatch.setattr(h3_async_qkv, "eligible", lambda inputs, group: True)
    monkeypatch.setattr(h3_async_qkv.dist, "get_world_size", lambda group: 4)

    def copy_all_to_all(output, source, *, group, async_op=False):
        output.copy_(source)
        return _Completed() if async_op else None

    monkeypatch.setattr(h3_async_qkv.dist, "all_to_all_single", copy_all_to_all)
    group = object()
    inputs = tuple(
        torch.arange(2 * 56 * 128, dtype=torch.float32).reshape(1, 2, 56, 128).bfloat16() + i for i in range(3)
    )
    expected = tuple(comm.all_to_all_4D(t, 2, 1, group=group) for t in inputs)
    actual = h3_async_qkv.exchange(group, inputs)
    for result, reference in zip(actual, expected, strict=True):
        torch.testing.assert_close(result, reference)


def test_async_qkv_does_not_retry_after_partial_launch(monkeypatch) -> None:
    monkeypatch.setattr(h3_async_qkv, "_failed_exchanges", [])
    monkeypatch.setattr(h3_async_qkv, "eligible", lambda inputs, group: True)
    calls = 0

    def fail_second(output, source, *, group, async_op):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError("partial launch")
        return _Completed()

    monkeypatch.setattr(h3_async_qkv.dist, "all_to_all_single", fail_second)
    inputs = (torch.zeros(1, 2, 56, 128),) * 3
    with pytest.raises(RuntimeError, match="partial launch"):
        h3_async_qkv.exchange(object(), inputs)
    assert calls == 2
    with pytest.raises(RuntimeError, match="restart this worker"):
        h3_async_qkv.raise_if_failed()
