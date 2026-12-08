import ctypes
import fcntl
import json
from pathlib import Path
import subprocess
import sys

import torch
import torch_npu
from torch.utils.cpp_extension import load

from bf16_direct_store.direct_store import Binary
if __package__:
    from .build_norm import configuration
else:
    from build_norm import configuration

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / 'runtime/fused-norm'
_EXTENSION = None


def extension():
    global _EXTENSION
    if _EXTENSION is None:
        directory = CACHE / 'extension'
        directory.mkdir(parents=True, exist_ok=True)
        package = Path(torch_npu.__file__).resolve().parent
        cann = Path('/usr/local/Ascend/cann-9.1.0')
        with (directory / 'compile.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            _EXTENSION = load(name='prob_fused_norm_20261204', sources=[str(Path(__file__).with_name('queued_norm.cpp'))],
                extra_include_paths=[str(package / 'include'), str(cann / 'include')],
                extra_cflags=['-O2', '-g0'], extra_ldflags=['-L' + str(package / 'lib'), '-ltorch_npu',
                '-L' + str(cann / 'lib64'), '-lruntime'], build_directory=str(directory), verbose=True)
    return _EXTENSION


class Norm:
    configuration = staticmethod(configuration)
    extension = staticmethod(extension)
    builder = 'build_norm.py'

    def __init__(self, rows, width, conditions, stride, eps):
        self.config = self.configuration(rows, width, conditions, stride, eps)
        self.device = torch.npu.current_device()
        self.closed = True
        self.extension()
        directory = CACHE / 'build'
        directory.mkdir(parents=True, exist_ok=True)
        name = self.config['name']
        path = directory / 'kernel_meta' / (name + '.json')
        with (directory / (name + '.lock')).open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if not path.exists():
                with (directory / (name + '.log')).open('w') as log:
                    subprocess.run([sys.executable, str(Path(__file__).with_name(self.builder)),
                        '--rows', str(rows), '--width', str(width), '--conditions', str(conditions),
                        '--stride', str(stride), '--eps', str(eps)], cwd=directory, stdout=log,
                        stderr=subprocess.STDOUT, timeout=240, check=True)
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

    def __call__(self, source, weight, shift, scale, indices, eps):
        config = self.config
        tensors = [source, weight, shift, scale, indices]
        if self.closed or torch.npu.current_device() != self.device or torch.is_grad_enabled():
            raise ValueError('Open operator on owning device in inference mode required')
        if any(tensor.device.type != 'npu' or tensor.device.index != self.device or tensor.requires_grad for tensor in tensors):
            raise ValueError('Owning device inference tensors required')
        if any(tensor.dtype != torch.bfloat16 for tensor in tensors[:4]) or indices.dtype != torch.int64:
            raise ValueError('BF16 activations and INT64 indices required')
        if tuple(source.shape) != (config['rows'], config['width']) or tuple(weight.shape) != (config['width'],):
            raise ValueError('Invalid activation shape')
        for tensor in [shift, scale]:
            if tuple(tensor.shape) != (config['conditions'], config['width']) or tensor.stride() != (config['stride'], 1):
                raise ValueError('Invalid condition shape or stride')
        if tuple(indices.shape) != (config['rows'],) or not all(tensor.is_contiguous() for tensor in [source, weight, indices]):
            raise ValueError('Invalid index or source layout')
        if any(tensor.data_ptr() % 32 for tensor in tensors) or eps != config['eps']:
            raise ValueError('Alignment or epsilon mismatch')
        output = torch.empty_like(source)
        flags = torch.empty((self.blocks, 8), dtype=torch.int32, device=source.device)
        self.extension().enqueue(source, weight, shift, scale, indices, output, flags,
                            ctypes.cast(self.stub, ctypes.c_void_p).value, self.blocks)
        if not bool((flags == 1).all().item()):
            raise IndexError('Fused norm index outside condition table')
        return output

    def close(self):
        if not self.closed:
            if torch.npu.current_device() != self.device:
                raise ValueError('Close on owning device')
            torch.npu.synchronize()
            self.check(self.lib.rtDevBinaryUnRegister, self.handle)
            self.closed = True
