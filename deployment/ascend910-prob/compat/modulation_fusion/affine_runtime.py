import ctypes
import fcntl
import os
from pathlib import Path

import torch
import torch_npu
from torch.utils.cpp_extension import load
from bf16_expand.runtime import expand_or_float

if __package__:
    from .build_affine import configuration
    from .norm_runtime import Norm, CACHE
else:
    from build_affine import configuration
    from norm_runtime import Norm, CACHE

_EXTENSION = None


def extension():
    global _EXTENSION
    if _EXTENSION is None:
        directory = CACHE / 'affine-extension'
        directory.mkdir(parents=True, exist_ok=True)
        package = Path(torch_npu.__file__).resolve().parent
        cann = Path('/usr/local/Ascend/cann-9.1.0')
        with (directory / 'compile.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            _EXTENSION = load(name='prob_fused_affine_20261204', sources=[str(Path(__file__).with_name('queued_affine.cpp'))],
                extra_include_paths=[str(package / 'include'), str(cann / 'include')],
                extra_cflags=['-O2', '-g0'], extra_ldflags=['-L' + str(package / 'lib'), '-ltorch_npu',
                '-L' + str(cann / 'lib64'), '-lruntime'], build_directory=str(directory), verbose=True)
    return _EXTENSION


class Affine(Norm):
    configuration = staticmethod(configuration)
    extension = staticmethod(extension)
    builder = 'build_affine.py'

    def __call__(self, source, inverse, weight, shift, scale, indices, validate=True):
        config = self.config
        tensors = [source, inverse, weight, shift, scale, indices]
        if self.closed or torch.npu.current_device() != self.device or torch.is_grad_enabled():
            raise ValueError('Open operator on owning device in inference mode required')
        if any(tensor.device.type != 'npu' or tensor.device.index != self.device for tensor in tensors):
            raise ValueError('Owning device inference tensors required')
        if source.dtype != torch.float32 or inverse.dtype != torch.float32 or indices.dtype != torch.int64:
            raise ValueError('Invalid activation or index dtype')
        if any(tensor.dtype != torch.bfloat16 for tensor in [weight, shift, scale]):
            raise ValueError('BF16 parameters required')
        if tuple(source.shape) != (config['rows'], config['width']) or tuple(inverse.shape) != (config['rows'], 1):
            raise ValueError('Invalid activation shape')
        if config['rows'] % 8 or tuple(weight.shape) != (config['width'],) or tuple(indices.shape) != (config['rows'],):
            raise ValueError('Invalid parameter shape')
        for tensor in [shift, scale]:
            if tuple(tensor.shape) != (config['conditions'], config['width']) or tensor.stride() != (config['stride'], 1):
                raise ValueError('Invalid condition layout')
        if not all(tensor.is_contiguous() for tensor in [source, inverse, weight, indices]):
            raise ValueError('Contiguous activation metadata required')
        if any(tensor.data_ptr() % 32 for tensor in tensors):
            raise ValueError('Aligned data required')
        output = torch.empty(source.shape, dtype=torch.bfloat16, device=source.device)
        flags = torch.empty((self.blocks, 8), dtype=torch.int32, device=source.device)
        extension().enqueue(source, inverse, weight, shift, scale, indices, output, flags,
                            ctypes.cast(self.stub, ctypes.c_void_p).value, self.blocks)
        if validate and not bool((flags == 1).all().item()):
            raise IndexError('Fused affine index outside condition table')
        return output if validate else (output, flags)


def norm_affine(source, weight, shift, scale, indices, eps, operators, norm_input_core=None):
    output = torch.empty_like(source)
    checks = []
    for start in range(0, source.shape[0], 512):
        values = expand_or_float(source[start:start + 512], norm_input_core)
        inverse = torch.rsqrt(values.square().mean(-1, keepdim=True) + eps)
        shape_key = (values.shape[0], values.shape[1], shift.shape[0], shift.stride(0), eps)
        key = (os.getpid(), torch.npu.current_device(), *shape_key)
        if key not in operators:
            operators[key] = Affine(*shape_key)
        part, flags = operators[key](values, inverse, weight, shift, scale, indices[start:start + 512], validate=False)
        output[start:start + 512].copy_(part)
        checks.append(flags)
    if checks and not bool((torch.cat(checks) == 1).all().item()):
        raise IndexError('Fused affine index outside condition table')
    return output
