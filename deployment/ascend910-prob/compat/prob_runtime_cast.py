"""Scoped conversion of canonical contiguous BF16/FP32 activation tensors."""

import os

import torch
from runtime_cast import runtime
from torch.overrides import TorchFunctionMode


def enabled():
    return os.environ.get('H3_PROB_RUNTIME_CAST', '0') == '1'


def _canonical(source):
    stride = 1
    for size, actual in zip(reversed(source.shape), reversed(source.stride())):
        if actual != stride:
            return False
        stride *= max(size, 1)
    return True


class CastMode(TorchFunctionMode):
    def __torch_function__(self, function, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        if function not in (torch.Tensor.float, torch.Tensor.bfloat16, torch.Tensor.to):
            return function(*args, **kwargs)
        source = args[0]
        if kwargs.get('memory_format', torch.preserve_format) is None:
            return function(*args, **kwargs)
        dtype = None
        device = source.device
        valid = True
        if function in (torch.Tensor.float, torch.Tensor.bfloat16):
            valid = len(args) == 1 and not (set(kwargs) - {'memory_format'})
            dtype = torch.float32 if function == torch.Tensor.float else torch.bfloat16
        else:
            valid = len(args) <= 2 and not (set(kwargs) - {'dtype', 'device', 'non_blocking', 'copy', 'memory_format'})
            valid = valid and all(isinstance(kwargs.get(name, False), bool) for name in ('copy', 'non_blocking'))
            dtype = kwargs.get('dtype')
            device = kwargs.get('device', source.device)
            if len(args) == 2:
                argument = args[1]
                if isinstance(argument, torch.dtype):
                    valid = valid and 'dtype' not in kwargs
                    dtype = argument
                elif isinstance(argument, torch.Tensor):
                    valid = valid and 'dtype' not in kwargs and 'device' not in kwargs
                    dtype, device = argument.dtype, argument.device
                elif isinstance(argument, (str, torch.device)):
                    valid = valid and 'device' not in kwargs
                    device = argument
                else:
                    valid = False
        if device is None:
            device = source.device
        if valid and isinstance(device, (str, torch.device)):
            device = torch.device(device)
            valid = device.type == source.device.type and device.index in (None, source.device.index)
        else:
            valid = False
        if (valid and kwargs.get('memory_format', torch.preserve_format) in
                (torch.preserve_format, torch.contiguous_format) and runtime.supported(source) and _canonical(source)
                and isinstance(dtype, torch.dtype)
                and (source.dtype, dtype) in {(torch.bfloat16, torch.float32), (torch.float32, torch.bfloat16)}):
            return runtime.convert(source, dtype)
        return function(*args, **kwargs)
