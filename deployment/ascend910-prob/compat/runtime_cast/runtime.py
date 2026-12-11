"""Length-independent BF16 bit conversions with bounded byte-copy tails."""

import ctypes
import fcntl
import json
import os
import subprocess
import sys
from pathlib import Path

import torch
import torch_npu
from bf16_direct_store.direct_store import Binary
from torch.utils.cpp_extension import load

from .build import MAX_ELEMENTS, configuration

ROOT = Path(__file__).resolve().parents[2]
_EXTENSION = None
_OPERATORS = {}
COUNTS = {}
_SHAPES = set()


def cache():
    return Path(os.environ.get('H3_PROB_RUNTIME_CAST_CACHE', str(ROOT / 'runtime/runtime-cast')))


def extension():
    global _EXTENSION
    if _EXTENSION is None:
        directory = ROOT / 'runtime/runtime-cast/extension'
        directory.mkdir(parents=True, exist_ok=True)
        package = Path(torch_npu.__file__).resolve().parent
        cann = Path('/usr/local/Ascend/cann-9.1.0')
        with (directory / 'compile.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            _EXTENSION = load(name='prob_runtime_cast_20261207',
                sources=[str(Path(__file__).with_name('queued.cpp'))],
                extra_include_paths=[str(package / 'include'), str(cann / 'include')],
                extra_cflags=['-O2', '-g0'], extra_ldflags=['-L' + str(package / 'lib'), '-ltorch_npu',
                '-L' + str(cann / 'lib64'), '-lruntime'], build_directory=str(directory), verbose=True)
    return _EXTENSION


def supported(source):
    return (source.device.type == 'npu' and source.dtype in (torch.bfloat16, torch.float32)
            and source.layout == torch.strided and source.is_contiguous() and 0 < source.numel() <= MAX_ELEMENTS
            and source.data_ptr() % 32 == 0 and not source.requires_grad and not torch.is_grad_enabled()
            and not source.is_conj() and not source.is_neg() and torch_npu.get_npu_format(source) in (0, 2)
            and torch.npu.current_device() == source.device.index and torch.npu.get_soc_version() == 103)


class Kernel:
    def __init__(self, mode, tile):
        self.config = configuration(mode, tile)
        self.device = torch.npu.current_device()
        self.closed = True
        extension()
        directory = cache() / 'build'
        directory.mkdir(parents=True, exist_ok=True)
        name = self.config['name']
        path = directory / 'kernel_meta' / (name + '.json')
        with (directory / (name + '.lock')).open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if not path.exists():
                with (directory / (name + '.log')).open('w') as log:
                    subprocess.run([sys.executable, str(Path(__file__).with_name('build.py')),
                                    '--mode', mode, '--tile', str(tile)], cwd=directory,
                                   stdout=log, stderr=subprocess.STDOUT, timeout=240, check=True)
        metadata = json.loads(path.read_text())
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
        status = function(*arguments)
        if status:
            raise RuntimeError(f'{function.__name__}: {status}')

    def __call__(self, source, output, count):
        if self.closed or self.device != source.device.index or not supported(source) or not supported(output):
            raise ValueError('Supported tensors and an open kernel on the owning device required')
        expected = (torch.bfloat16, torch.float32) if self.config['mode'] == 'expand' else (torch.float32, torch.bfloat16)
        if (source.dtype, output.dtype) != expected:
            raise ValueError('Wrong conversion kernel')
        extension().enqueue(source, output, ctypes.cast(self.stub, ctypes.c_void_p).value, self.config['tile'], count)

    def close(self):
        if not self.closed:
            if torch.npu.current_device() != self.device:
                raise ValueError('Close on owning device')
            torch.npu.synchronize()
            self.check(self.lib.rtDevBinaryUnRegister, self.handle)
            self.closed = True


def _run(source, output, count):
    mode = 'expand' if source.dtype == torch.bfloat16 else 'round'
    tile = 4096 if mode == 'expand' and count >= 4096 else 256
    key = (os.getpid(), source.device.index, mode, tile)
    if key not in _OPERATORS:
        _OPERATORS[key] = Kernel(mode, tile)
    _OPERATORS[key](source, output, count)


def convert(source, dtype):
    if not supported(source) or (source.dtype, dtype) not in {
            (torch.bfloat16, torch.float32), (torch.float32, torch.bfloat16)}:
        return source.to(dtype)
    output = torch.empty(source.shape, device=source.device, dtype=dtype)
    flat_source, flat_output = source.view(-1), output.view(-1)
    count = source.numel()
    prefix = count // 16 * 16
    if prefix:
        _run(source, output, prefix)
    if prefix != count:
        from runtime_movement.runtime import copy_view

        scratch_source = torch.empty(16, dtype=source.dtype, device=source.device)
        scratch_output = torch.empty(16, dtype=dtype, device=source.device)
        valid = count - prefix
        source_tail = flat_source[prefix:]
        destination_tail = flat_output[prefix:]
        if source.dtype == torch.float32:
            copy_view(source_tail.view(torch.bfloat16), scratch_source.view(torch.bfloat16)[:valid * 2])
        else:
            copy_view(source_tail, scratch_source[:valid])
        _run(scratch_source, scratch_output, 16)
        if dtype == torch.float32:
            copy_view(scratch_output.view(torch.bfloat16)[:valid * 2], destination_tail.view(torch.bfloat16))
        else:
            copy_view(scratch_output[:valid], destination_tail)
    name = 'expand' if source.dtype == torch.bfloat16 else 'round'
    COUNTS[name] = COUNTS.get(name, 0) + 1
    directory = os.environ.get('H3_PROB_RUNTIME_CAST_DIR')
    key = (name, tuple(source.shape), count % 16 != 0)
    if directory and key not in _SHAPES:
        _SHAPES.add(key)
        destination = Path(directory)
        destination.mkdir(parents=True, exist_ok=True)
        with (destination / f'pid-{os.getpid()}.jsonl').open('a') as stream:
            stream.write(json.dumps({'mode': name, 'shape': key[1], 'tail_used': key[2],
                                    'device': source.device.index, 'calls': COUNTS[name]}) + '\n')
    return output


def close_all():
    for operator in _OPERATORS.values():
        operator.close()
    _OPERATORS.clear()


def prepare():
    for mode, tile in [('expand', 256), ('expand', 4096), ('round', 256)]:
        key = (os.getpid(), torch.npu.current_device(), mode, tile)
        if key not in _OPERATORS:
            _OPERATORS[key] = Kernel(mode, tile)
