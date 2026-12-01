# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Configuration and helpers of the MiniMax H3 communication/compute overlap."""

import pytest
import torch

pytestmark = [pytest.mark.core_model, pytest.mark.cpu, pytest.mark.diffusion]


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (None, None),
        ("", None),
        ("0", None),
        ("off", None),
        (0, None),
        (False, None),
        ("1,1", None),
        ("4,4", (4, 4)),
        (" 4, 2 ", (4, 2)),
        ("4", (4, 1)),
        (4, (4, 1)),
        ([4, 4], (4, 4)),
        ((8, 1), (8, 1)),
        ("1,4", (1, 4)),
    ],
)
def test_parse_comm_overlap(value, expected):
    from vllm_omni.diffusion.models.minimax_h3.minimax_h3_transformer import _parse_comm_overlap

    assert _parse_comm_overlap(value) == expected


@pytest.mark.parametrize("value", ["0,4", "4,0", "a,b", "4,4,4", [], 2.5, True, {"chunks": 4}])
def test_parse_comm_overlap_rejects_invalid(value):
    from vllm_omni.diffusion.models.minimax_h3.minimax_h3_transformer import _parse_comm_overlap

    with pytest.raises(ValueError, match="minimax_h3_comm_overlap"):
        _parse_comm_overlap(value)


def test_comm_overlap_config_key_takes_precedence_over_env(monkeypatch):
    from vllm_omni.diffusion.data import DiffusionCacheConfig
    from vllm_omni.diffusion.models.minimax_h3.minimax_h3_transformer import _resolve_comm_overlap

    monkeypatch.setenv("H3_OVERLAP", "8,2")
    assert _resolve_comm_overlap({}) == (8, 2)
    assert _resolve_comm_overlap({"minimax_h3_comm_overlap": "4,4"}) == (4, 4)
    # An explicit "off" in the config wins over the environment.
    assert _resolve_comm_overlap({"minimax_h3_comm_overlap": "off"}) is None
    assert _resolve_comm_overlap(DiffusionCacheConfig.from_dict({"minimax_h3_comm_overlap": "4,1"})) == (4, 1)
    assert _resolve_comm_overlap(DiffusionCacheConfig.from_dict({})) == (8, 2)
    monkeypatch.delenv("H3_OVERLAP")
    assert _resolve_comm_overlap({}) is None


@pytest.mark.parametrize(
    ("rows", "chunks", "expected"),
    [
        (1000, 4, [(0, 256), (256, 512), (512, 768), (768, 1000)]),
        (1024, 4, [(0, 256), (256, 512), (512, 768), (768, 1024)]),
        (300, 4, [(0, 128), (128, 256), (256, 300)]),
        (100, 4, [(0, 100)]),
        (0, 4, []),
    ],
)
def test_token_chunk_bounds(rows, chunks, expected):
    from vllm_omni.diffusion.models.minimax_h3.minimax_h3_transformer import _token_chunk_bounds

    assert _token_chunk_bounds(rows, chunks) == expected


def test_indexed_gate_writes_into_row_slices():
    from vllm_omni.diffusion.layers.indexed_modulation import indexed_gate

    torch.manual_seed(0)
    x = torch.randn(6, 8, dtype=torch.bfloat16)
    other = torch.randn(6, 8, dtype=torch.bfloat16)
    gate = torch.randn(3, 8, dtype=torch.bfloat16)
    indices = torch.tensor([0, 2, 1, 1, 0, 2])
    expected = indexed_gate(x, gate, other, indices)

    out = torch.empty_like(x)
    for start, end in ((0, 4), (4, 6)):
        result = indexed_gate(x[start:end], gate, other[start:end], indices[start:end], out=out[start:end])
        assert result.data_ptr() == out[start:end].data_ptr()
    assert torch.equal(out, expected)

    with pytest.raises(ValueError, match="out must match x"):
        indexed_gate(x, gate, other, indices, out=torch.empty(6, 8, dtype=torch.float32))
