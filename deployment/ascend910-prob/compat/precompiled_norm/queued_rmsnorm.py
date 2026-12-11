"""Opt-in queued FP32 precompiled RMSNorm for the small text specifications."""

import fcntl
import os
from pathlib import Path

import torch
import torch_npu
from torch.utils.cpp_extension import load

ROOT = Path(__file__).resolve().parents[2]
_EXTENSION = None


def extension():
    global _EXTENSION
    if _EXTENSION is None:
        directory = ROOT / 'runtime/rmsnorm-layout-experiment/extension'
        directory.mkdir(parents=True, exist_ok=True)
        package = Path(torch_npu.__file__).resolve().parent
        cann = Path('/usr/local/Ascend/cann-9.1.0')
        with (directory / 'compile.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            _EXTENSION = load(name='prob_precompiled_rmsnorm_layout_20261207',
                sources=[str(Path(__file__).with_suffix('.cpp'))],
                extra_include_paths=[str(package / 'include'), str(cann / 'include')],
                extra_cflags=['-O2', '-g0'], extra_ldflags=['-L' + str(package / 'lib'), '-ltorch_npu',
                '-L' + str(cann / 'lib64'), '-lopapi'], build_directory=str(directory), verbose=True)
    return _EXTENSION


def supported(source, gamma):
    return (not torch.is_grad_enabled() and source.device.type == 'npu'
            and torch.npu.get_soc_version() == 103 and source.device.index == torch.npu.current_device()
            and source.dtype == gamma.dtype == torch.bfloat16 and gamma.device == source.device
            and source.ndim in {2, 3, 4} and gamma.ndim == 1 and source.shape[-1] == gamma.numel()
            and source.shape[-1] in {128, 5120, 5376} and 0 < source.numel() <= 1048576
            and source.stride(-1) == 1)


def layout_supported(source):
    return (source.ndim == 3 and tuple(source.shape[1:]) == (7, 128)
            and tuple(source.stride()) == (2688, 128, 1) and source.storage_offset() in {0, 896, 1792}
            and source.untyped_storage().nbytes() <= 3 * 1048576 * source.element_size())


def forward(source, gamma, epsilon, *, layout=None):
    if not supported(source, gamma):
        raise ValueError('Supported inference text RMSNorm specification required')
    if layout is None:
        layout = os.environ.get('H3_PROB_PRECOMPILED_NORM_LAYOUT', '0') == '1'
    if layout and not source.is_contiguous() and layout_supported(source):
        count = source.untyped_storage().nbytes() // source.element_size()
        backing = source.as_strided((count,), (1,), 0).float()
        wide = backing.as_strided(source.shape, source.stride(), source.storage_offset())
    else:
        wide = source.float().contiguous()
    weight = gamma.float().contiguous()
    output, rstd = extension().forward(wide, weight, epsilon)
    return output.to(source.dtype), rstd
