# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Check exact AdaLN preparation, same-plan reuse and cleanup."""

from types import SimpleNamespace

import pytest
import torch
from torch import nn

from vllm_omni.diffusion.models.minimax_h3.exact_adaln_precompute import ExactAdalnPrecompute

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


class _Linear(nn.Linear):
    def forward(self, value):
        return super().forward(value), None


class _Projection(nn.Module):
    def __init__(self):
        super().__init__()
        self.expand_ratio = 6
        self.modality_num = 1
        self.hidden_size = 2
        self.linear = _Linear(4, 12, dtype=torch.bfloat16)


class _Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.adaln_proj = _Projection()


class _Component(nn.Module):
    def __init__(self):
        super().__init__()
        self.blocks = nn.ModuleList([_Block(), _Block()])
        self.time_embedder = nn.Linear(4, 4)
        self.od_config = SimpleNamespace(cache_backend="cache_dit")


def test_same_time_plan_reuses_exact_outputs_and_uninstalls(monkeypatch) -> None:
    monkeypatch.setenv("H3_EXACT_ADALN_REUSE", "1")
    component = _Component()
    originals = [block.adaln_proj for block in component.blocks]
    controller = ExactAdalnPrecompute(component, digest=lambda t: tuple(t.flatten().tolist()))
    plans = [torch.rand(3, 4), torch.rand(3, 4)]

    controller.prepare(plans, device=torch.device("cpu"))
    first = controller.outputs
    assert controller.prepared_bytes > 0 and not controller.reused
    controller.release()
    controller.prepare(plans, device=torch.device("cpu"))
    assert controller.reused and controller.outputs is first

    controller.uninstall()
    assert [block.adaln_proj for block in component.blocks] == originals
