# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Side stream shared by compute/communication overlap paths."""

from __future__ import annotations

import torch

_STREAMS: dict[int, torch.cuda.Stream] = {}


def get_comm_overlap_stream() -> torch.cuda.Stream:
    """Return the current device's high-priority stream for overlapped collectives.

    Overlap paths enqueue collectives here so they run while the current
    stream keeps computing. Every call site on a device shares one stream, so
    tensor-parallel all-reduces and Ulysses all-to-alls keep a single issue
    order instead of competing across several side streams.
    """
    device = torch.accelerator.current_device_index()
    stream = _STREAMS.get(device)
    if stream is None:
        # CUDA clamps the requested priority to the device range, so -100
        # selects the highest priority the device supports.
        stream = _STREAMS[device] = torch.cuda.Stream(priority=-100)
    return stream
