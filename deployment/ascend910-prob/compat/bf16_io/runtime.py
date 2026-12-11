import ctypes
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys

import torch
import torch_npu
from torch.utils.cpp_extension import load

from bf16_direct_store.direct_store import Binary
from .build_io import configuration

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / 'runtime/bf16-io'
_EXTENSION = None
_OPERATORS = {}


def extension():
    global _EXTENSION
    if _EXTENSION is None:
        directory = CACHE / 'extension'
        directory.mkdir(parents=True, exist_ok=True)
        package = Path(torch_npu.__file__).resolve().parent
        cann = Path('/usr/local/Ascend/cann-9.1.0')
        with (directory / 'compile.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            _EXTENSION = load(name='prob_bf16_io_20261204', sources=[str(Path(__file__).with_name('queued_io.cpp'))],
                extra_include_paths=[str(package / 'include'), str(cann / 'include')],
                extra_cflags=['-O2', '-g0'], extra_ldflags=['-L' + str(package / 'lib'), '-ltorch_npu',
                '-L' + str(cann / 'lib64'), '-lruntime'], build_directory=str(directory), verbose=True)
    return _EXTENSION


def row_layout(tensor):
    if tensor.ndim < 1 or tensor.numel() == 0 or tensor.stride(-1) != 1:
        return None
    if tensor.ndim == 1:
        return (1, tensor.shape[0], tensor.shape[0])
    width = tensor.shape[-1]
    split = tensor.ndim - 1
    while split > 1 and tensor.stride(split - 1) == width:
        width *= tensor.shape[split - 1]
        split -= 1
    stride = tensor.stride(split - 1)
    for dimension in range(split - 1):
        if tensor.stride(dimension) != tensor.shape[dimension + 1] * tensor.stride(dimension + 1):
            return None
    return (tensor.numel() // width, width, stride)


def supported(tensor):
    return (tensor.device.type == 'npu' and not torch.is_grad_enabled() and tensor.data_ptr() % 32 == 0
            and torch.npu.current_device() == tensor.device.index and torch.npu.get_soc_version() == 103)


class IO:
    def __init__(self, mode, rows, width, source_stride, destination_stride):
        self.config = configuration(mode, rows, width, source_stride, destination_stride)
        self.device = torch.npu.current_device()
        self.closed = True
        extension()
        directory = CACHE / 'build'
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / 'kernel_meta' / (self.config['name'] + '.json')
        with (directory / (self.config['name'] + '.lock')).open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if not path.exists():
                command = [sys.executable, str(Path(__file__).with_name('build_io.py')), '--mode', mode]
                for name, value in [('rows', rows), ('width', width), ('source-stride', source_stride),
                                    ('destination-stride', destination_stride)]:
                    command += ['--' + name, str(value)]
                with (directory / (self.config['name'] + '.log')).open('w') as log:
                    subprocess.run(command, cwd=directory, stdout=log, stderr=subprocess.STDOUT, timeout=240, check=True)
        metadata = json.loads(path.read_text())
        self.blocks = metadata['blockDim']
        blob = path.with_suffix('.o').read_bytes()
        self.binary = ctypes.create_string_buffer(blob)
        self.stub = ctypes.create_string_buffer(metadata['kernelName'].encode())
        self.lib = ctypes.CDLL('/usr/local/Ascend/cann-9.1.0/lib64/libruntime.so')
        self.lib.rtDevBinaryRegister.argtypes = [ctypes.POINTER(Binary), ctypes.POINTER(ctypes.c_void_p)]
        self.lib.rtFunctionRegister.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_char_p,
                                               ctypes.c_void_p, ctypes.c_uint32]
        self.lib.rtDevBinaryUnRegister.argtypes = [ctypes.c_void_p]
        self.handle = ctypes.c_void_p()
        descriptor = Binary(0x43554245, 0, ctypes.cast(self.binary, ctypes.c_void_p), len(blob))
        self.check(self.lib.rtDevBinaryRegister, ctypes.byref(descriptor), ctypes.byref(self.handle))
        self.check(self.lib.rtFunctionRegister, self.handle, ctypes.cast(self.stub, ctypes.c_void_p),
                   metadata['kernelName'].encode(), ctypes.cast(self.stub, ctypes.c_void_p), 0)
        self.closed = False

    @staticmethod
    def check(function, *arguments):
        result = function(*arguments)
        if result:
            raise RuntimeError(f'{function.__name__}: {result}')

    def __call__(self, source, output):
        config = self.config
        if self.closed or not supported(source) or source.device.index != self.device:
            raise ValueError('Open operator on owning device and supported inference source required')
        expected_dtype = torch.float32 if config['mode'] == 'round' else torch.bfloat16
        if (source.dtype != expected_dtype or output.dtype != torch.bfloat16 or output.device != source.device
                or not supported(output) or output.requires_grad or source.shape != output.shape):
            raise ValueError('Matching shape, dtype, device and aligned inference output required')
        for tensor, stride in [(source, config['source_stride']), (output, config['destination_stride'])]:
            if row_layout(tensor) != (config['rows'], config['width'], stride):
                raise ValueError('Unexpected row layout')
        if source.untyped_storage().data_ptr() == output.untyped_storage().data_ptr():
            raise ValueError('Aliased input/output is unsupported')
        extension().enqueue(source, output, ctypes.cast(self.stub, ctypes.c_void_p).value, self.blocks)
        return output

    def close(self):
        if not self.closed:
            if torch.npu.current_device() != self.device:
                raise ValueError('Close on owning device')
            torch.npu.synchronize()
            self.check(self.lib.rtDevBinaryUnRegister, self.handle)
            self.closed = True


def convert(source, dtype, *, enabled):
    if enabled and dtype == torch.bfloat16 and os.environ.get('H3_PROB_RUNTIME_CAST', '0') == '1':
        from runtime_cast.runtime import convert as runtime_convert, supported as runtime_supported

        if source.dtype == torch.float32 and runtime_supported(source):
            return runtime_convert(source, dtype)
    if (not enabled or dtype != torch.bfloat16 or source.dtype != torch.float32 or not supported(source)
            or not source.is_contiguous() or source.numel() == 0 or source.numel() % 256):
        return source.to(dtype)
    layout = row_layout(source)
    if layout is None or layout[1] % 16:
        return source.to(dtype)
    rows, width, stride = layout
    output = torch.empty(source.shape, dtype=dtype, device=source.device)
    key = (os.getpid(), source.device.index, 'round', rows, width, stride, width)
    if key not in _OPERATORS:
        _OPERATORS[key] = IO(*key[2:])
    return _OPERATORS[key](source, output)


def copy_view(source, output=None):
    if os.environ.get('H3_PROB_RUNTIME_MOVEMENT', '0') == '1':
        from runtime_movement.runtime import copy_view as runtime_copy

        return runtime_copy(source, output)
    layout = row_layout(source)
    if (source.dtype != torch.bfloat16 or not supported(source) or layout is None
            or layout[1] % 16 or layout[2] % 16 or layout[2] < layout[1] or layout[1] > 32768
            or (layout[2] - layout[1]) // 16 > 65535):
        return source.contiguous() if output is None else output.copy_(source)
    if output is None:
        output = torch.empty(source.shape, dtype=source.dtype, device=source.device)
    if output.is_contiguous():
        source_view = source.as_strided((layout[0], layout[1]), (layout[2], 1))
        output_view = output.view(layout[0], layout[1])
    else:
        source_view, output_view = source, output
    destination = row_layout(output_view)
    if (destination is None or destination[:2] != layout[:2] or destination[2] < destination[1]
            or destination[2] % 16 or (destination[2] - destination[1]) // 16 > 65535
            or output.dtype != source.dtype or output.device != source.device
            or not supported(output) or output.requires_grad
            or source.untyped_storage().data_ptr() == output.untyped_storage().data_ptr()):
        return output.copy_(source)
    rows, width, stride = layout
    key = (os.getpid(), source.device.index, 'copy', rows, width, stride, destination[2])
    if key not in _OPERATORS:
        _OPERATORS[key] = IO(*key[2:])
    _OPERATORS[key](source_view, output_view)
    return output


def close_all():
    for operator in _OPERATORS.values():
        operator.close()
    _OPERATORS.clear()
