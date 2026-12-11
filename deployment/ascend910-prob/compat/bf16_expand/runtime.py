import ctypes
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import torch
import torch_npu
from torch.utils.cpp_extension import load

from bf16_direct_store.direct_store import Binary
from .build_expand import configuration

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / 'runtime/bf16-expand'
_EXTENSION = None
_OPERATORS = {}
_COUNTS = {}


def extension():
    global _EXTENSION
    if _EXTENSION is None:
        directory = CACHE / 'extension'
        directory.mkdir(parents=True, exist_ok=True)
        package = Path(torch_npu.__file__).resolve().parent
        cann = Path('/usr/local/Ascend/cann-9.1.0')
        with (directory / 'compile.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            _EXTENSION = load(name='prob_bf16_expand_20261204',
                sources=[str(Path(__file__).with_name('queued_expand.cpp'))],
                extra_include_paths=[str(package / 'include'), str(cann / 'include')],
                extra_cflags=['-O2', '-g0'], extra_ldflags=['-L' + str(package / 'lib'), '-ltorch_npu',
                '-L' + str(cann / 'lib64'), '-lruntime'], build_directory=str(directory), verbose=True)
    return _EXTENSION


def supported(source):
    return (source.device.type == 'npu' and source.dtype == torch.bfloat16 and source.is_contiguous()
            and source.numel() > 0 and source.numel() % 256 == 0 and source.data_ptr() % 32 == 0
            and not torch.is_grad_enabled() and torch.npu.current_device() == source.device.index
            and torch.npu.get_soc_version() == 103)


class Expand:
    def __init__(self, count):
        self.config = configuration(count)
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
                    subprocess.run([sys.executable, str(Path(__file__).with_name('build_expand.py')),
                                    '--count', str(count)], cwd=directory, stdout=log,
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

    def __call__(self, source, output=None):
        if self.closed or not supported(source) or source.device.index != self.device:
            raise ValueError('Open operator on its owning device with supported inference input required')
        if source.numel() != self.config['count']:
            raise ValueError('Invalid element count')
        if output is None:
            output = torch.empty(source.shape, device=source.device, dtype=torch.float32)
        if (output.device != source.device or output.dtype != torch.float32 or output.shape != source.shape
                or not output.is_contiguous() or output.data_ptr() % 32 or output.requires_grad):
            raise ValueError('Aligned contiguous FP32 output on the same device required')
        if output.untyped_storage().data_ptr() == source.untyped_storage().data_ptr():
            raise ValueError('Input and output storage must not alias')
        extension().enqueue(source, output, ctypes.cast(self.stub, ctypes.c_void_p).value, self.blocks)
        return output

    def close(self):
        if not self.closed:
            if torch.npu.current_device() != self.device:
                raise ValueError('Close on owning device')
            torch.npu.synchronize()
            self.check(self.lib.rtDevBinaryUnRegister, self.handle)
            self.closed = True


def expand_or_float(source, enabled=None, *, diagnostics=True):
    if enabled is None:
        enabled = os.environ.get('H3_PROB_NORM_INPUT_CORE', '0') == '1'
    if enabled and os.environ.get('H3_PROB_RUNTIME_CAST', '0') == '1':
        from runtime_cast.runtime import convert, supported as runtime_supported

        if source.dtype == torch.bfloat16 and runtime_supported(source):
            return convert(source, torch.float32)
    if not enabled or not supported(source):
        return source.float()
    key = (os.getpid(), source.device.index, source.numel())
    if key not in _OPERATORS:
        _OPERATORS[key] = Expand(source.numel())
    result = _OPERATORS[key](source)
    directory = os.environ.get('H3_PROB_NORM_INPUT_DIAGNOSTICS_DIR') if diagnostics else None
    if directory:
        owner = (os.getpid(), source.device.index)
        counts = _COUNTS.setdefault(owner, {})
        counts[source.numel()] = counts.get(source.numel(), 0) + 1
        total = sum(counts.values())
        if total % 148 == 0:
            destination = Path(directory)
            destination.mkdir(parents=True, exist_ok=True)
            with (destination / f'rank-{source.device.index}-pid-{os.getpid()}.jsonl').open('a') as stream:
                stream.write(json.dumps({'calls': total, 'counts_by_numel': counts, 'time': time.time()}) + '\n')
    return result


def close_all():
    for operator in _OPERATORS.values():
        operator.close()
    _OPERATORS.clear()
