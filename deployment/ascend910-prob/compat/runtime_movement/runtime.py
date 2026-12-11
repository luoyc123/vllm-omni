"""Queued byte movement; index_select_valid requires validated nonnegative row IDs."""

import fcntl
import json
import os
from pathlib import Path

import torch
import torch_npu
from torch.utils.cpp_extension import load

_EXTENSION = None
COUNTS = {}
_SHAPES = set()


def extension():
    global _EXTENSION
    if _EXTENSION is None:
        directory = Path(__file__).resolve().parents[2] / 'runtime/runtime-movement/extension'
        directory.mkdir(parents=True, exist_ok=True)
        package = Path(torch_npu.__file__).resolve().parent
        cann = Path('/usr/local/Ascend/cann-9.1.0')
        with (directory / 'compile.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            _EXTENSION = load(name='prob_runtime_movement_20261207',
                sources=[str(Path(__file__).with_name('queued.cpp'))],
                extra_include_paths=[str(package / 'include'), str(cann / 'include')],
                extra_cflags=['-O2', '-g0'], extra_ldflags=['-L' + str(package / 'lib'), '-ltorch_npu',
                '-L' + str(cann / 'lib64'), '-lopapi'], build_directory=str(directory), verbose=True)
    return _EXTENSION


def enabled():
    return os.environ.get('H3_PROB_RUNTIME_MOVEMENT', '0') == '1'


def supported(source, *, fp32=False):
    return (source.device.type == 'npu' and source.dtype == (torch.float32 if fp32 else torch.bfloat16)
            and source.layout == torch.strided and 1 <= source.ndim <= 7 and source.numel() > 0
            and not torch.is_grad_enabled() and not source.requires_grad and not source.is_conj()
            and not source.is_neg() and all(stride >= 0 for stride in source.stride())
            and torch.npu.current_device() == source.device.index and torch.npu.get_soc_version() == 103
            and torch_npu.get_npu_format(source) in (0, 2))


def _nonoverlapping(output):
    extent = 1
    for stride, size in sorted((stride, size) for stride, size in zip(output.stride(), output.shape) if size > 1):
        if stride < extent:
            return False
        extent = stride * size
    return True


def _count(name, source):
    COUNTS[name] = COUNTS.get(name, 0) + 1
    directory = os.environ.get('H3_PROB_RUNTIME_MOVEMENT_DIR')
    key = (name, tuple(source.shape), tuple(source.stride()), source.storage_offset())
    if directory and key not in _SHAPES:
        _SHAPES.add(key)
        destination = Path(directory)
        destination.mkdir(parents=True, exist_ok=True)
        with (destination / f'pid-{os.getpid()}.jsonl').open('a') as stream:
            stream.write(json.dumps({'operation': name, 'shape': key[1], 'stride': key[2], 'offset': key[3],
                                    'device': source.device.index, 'calls': COUNTS[name]}) + '\n')


def copy_view(source, output=None):
    if (not supported(source) or (output is not None and
            (not supported(output) or output.shape != source.shape or output.device != source.device
             or not _nonoverlapping(output)
             or output.untyped_storage().data_ptr() == source.untyped_storage().data_ptr()))):
        return source.contiguous() if output is None else output.copy_(source)
    if output is None:
        output = torch.empty(source.shape, dtype=source.dtype, device=source.device)
    result = extension().permute_copy(source, list(range(source.ndim)), output)
    _count('copy', source)
    return result


def copy_view_fp32(source):
    if not supported(source, fp32=True):
        return source.contiguous()
    output = torch.empty(source.shape, dtype=source.dtype, device=source.device)
    result = extension().permute_copy(source, list(range(source.ndim)), output)
    _count('copy_fp32', source)
    return result


def permute_copy(source, permutation):
    if sorted(permutation) != list(range(source.ndim)):
        raise ValueError('A complete nonnegative permutation is required')
    if not supported(source):
        return source.permute(permutation).clone(memory_format=torch.contiguous_format)
    output = torch.empty([source.shape[axis] for axis in permutation], dtype=source.dtype, device=source.device)
    result = extension().permute_copy(source, list(permutation), output)
    _count('permute', source)
    return result


def index_select_valid(source, dimension, indices):
    """Select known-valid rows; callers retain responsibility for index range validation."""
    if (not supported(source) or dimension != 0 or indices.device != source.device or indices.ndim != 1
            or indices.numel() == 0 or not indices.is_contiguous() or indices.dtype not in (torch.int32, torch.int64)
            or torch_npu.get_npu_format(indices) != 2):
        return torch.index_select(source, dimension, indices)
    result = extension().index_select(source, dimension, indices)
    _count('index_select', source)
    return result
