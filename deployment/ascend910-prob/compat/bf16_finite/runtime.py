import ctypes
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import threading

import torch
import torch_npu
from torch.utils.cpp_extension import load

from .build_check import configuration
from bf16_direct_store.direct_store import Binary

ROOT = Path(__file__).resolve().parents[2]
CACHE = Path(os.environ.get('H3_PROB_BF16_FINITE_CACHE', str(ROOT / 'runtime/bf16-finite')))
_EXTENSION = None
_OPERATORS = {}
_LOCK = threading.RLock()


def extension():
    global _EXTENSION
    if _EXTENSION is None:
        directory = CACHE / 'extension'
        directory.mkdir(parents=True, exist_ok=True)
        package = Path(torch_npu.__file__).resolve().parent
        cann = Path('/usr/local/Ascend/cann-9.1.0')
        with (directory / 'compile.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            _EXTENSION = load(name='prob_bf16_finite_20261203',
                sources=[str(Path(__file__).with_name('queued_check.cpp'))],
                extra_include_paths=[str(package / 'include'), str(cann / 'include')],
                extra_cflags=['-O2', '-g0'],
                extra_ldflags=['-L' + str(package / 'lib'), '-ltorch_npu',
                              '-L' + str(cann / 'lib64'), '-lruntime'],
                build_directory=str(directory), verbose=True)
    return _EXTENSION


class FiniteCheck:
    def __init__(self, elements):
        self.config = configuration(elements)
        self.device = torch.npu.current_device()
        self.closed = True
        extension()
        directory = CACHE / 'build'
        directory.mkdir(parents=True, exist_ok=True)
        name = self.config['name']
        path = directory / 'kernel_meta' / (name + '.json')
        with (directory / (name + '.lock')).open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if not path.exists():
                with (directory / (name + '.log')).open('w') as log:
                    subprocess.run([sys.executable, str(Path(__file__).with_name('build_check.py')),
                                    '--elements', str(elements)], cwd=directory, stdout=log,
                                   stderr=subprocess.STDOUT, timeout=180, check=True)
        self.metadata = json.loads(path.read_text())
        blob = path.with_suffix('.o').read_bytes()
        self.binary = ctypes.create_string_buffer(blob)
        self.stub = ctypes.create_string_buffer(self.metadata['kernelName'].encode())
        self.lib = ctypes.CDLL('/usr/local/Ascend/cann-9.1.0/lib64/libruntime.so')
        self.lib.rtDevBinaryRegister.argtypes = [ctypes.POINTER(Binary), ctypes.POINTER(ctypes.c_void_p)]
        self.lib.rtFunctionRegister.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_char_p,
                                                ctypes.c_void_p, ctypes.c_uint32]
        self.lib.rtDevBinaryUnRegister.argtypes = [ctypes.c_void_p]
        self.handle = ctypes.c_void_p()
        descriptor = Binary(0x43554245, 0, ctypes.cast(self.binary, ctypes.c_void_p), len(blob))
        self.check(self.lib.rtDevBinaryRegister, ctypes.byref(descriptor), ctypes.byref(self.handle))
        try:
            self.check(self.lib.rtFunctionRegister, self.handle, ctypes.cast(self.stub, ctypes.c_void_p),
                       self.metadata['kernelName'].encode(), ctypes.cast(self.stub, ctypes.c_void_p), 0)
        except Exception:
            self.check(self.lib.rtDevBinaryUnRegister, self.handle)
            raise
        self.closed = False

    @staticmethod
    def check(function, *arguments):
        result = function(*arguments)
        if result:
            raise RuntimeError(f'{function.__name__}: {result}')

    def __call__(self, source, *, raw=False):
        if self.closed or torch.npu.current_device() != self.device or source.device.index != self.device:
            raise ValueError('Open check on owning device required')
        if source.numel() != self.config['elements'] or not supported(source):
            raise ValueError('Unsupported input')
        flags = torch.empty((self.config['cores'], 16), dtype=torch.int16, device=source.device)
        extension().enqueue(source, flags, ctypes.cast(self.stub, ctypes.c_void_p).value,
                            self.metadata['blockDim'])
        return flags if raw else (flags == -1).all()

    def close(self):
        if not self.closed:
            if torch.npu.current_device() != self.device:
                raise ValueError('Close on owning device')
            torch.npu.synchronize()
            self.check(self.lib.rtDevBinaryUnRegister, self.handle)
            self.closed = True


def supported(source):
    return (source.device.type == 'npu' and source.dtype == torch.bfloat16
            and source.is_contiguous() and source.numel() > 0 and source.numel() % 16 == 0
            and source.data_ptr() % 32 == 0 and not torch.is_grad_enabled()
            and not source.requires_grad and torch.npu.get_soc_version() == 103
            and source.device.index == torch.npu.current_device())


def finite_flag(source, *, raw=False):
    if not supported(source):
        return None
    key = (os.getpid(), source.device.index, source.numel())
    with _LOCK:
        if key not in _OPERATORS:
            _OPERATORS[key] = FiniteCheck(source.numel())
        operator = _OPERATORS[key]
    return operator(source, raw=raw)


def close():
    with _LOCK:
        device = torch.npu.current_device()
        for key, operator in list(_OPERATORS.items()):
            if key[:2] == (os.getpid(), device):
                operator.close()
                del _OPERATORS[key]
