"""Fixed H3 BF16 RoPE: full text rotation and partial DiT rotation."""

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
    return Path(os.environ.get('H3_PROB_RUNTIME_ROPE_CACHE', str(ROOT / 'runtime/runtime-rope')))


def extension():
    global _EXTENSION
    if _EXTENSION is None:
        directory = ROOT / 'runtime/runtime-rope/extension'
        directory.mkdir(parents=True, exist_ok=True)
        package = Path(torch_npu.__file__).resolve().parent
        cann = Path('/usr/local/Ascend/cann-9.1.0')
        with (directory / 'compile.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            _EXTENSION = load(name='prob_runtime_rope_20261207', sources=[str(Path(__file__).with_name('queued.cpp'))],
                extra_include_paths=[str(package / 'include'), str(cann / 'include')], extra_cflags=['-O2', '-g0'],
                extra_ldflags=['-L' + str(package / 'lib'), '-ltorch_npu', '-L' + str(cann / 'lib64'), '-lruntime'],
                build_directory=str(directory), verbose=True)
    return _EXTENSION


def _tensor_supported(source):
    return (source.device.type == 'npu' and source.dtype == torch.bfloat16 and source.layout == torch.strided
            and 0 < source.numel() <= MAX_ELEMENTS and source.data_ptr() % 32 == 0
            and not source.requires_grad and not torch.is_grad_enabled() and not source.is_conj() and not source.is_neg()
            and torch.npu.current_device() == source.device.index and torch.npu.get_soc_version() == 103
            and torch_npu.get_npu_format(source) in (0, 2)
            and all(0 <= stride <= MAX_ELEMENTS for stride in source.stride())
            and 1 + sum((size - 1) * stride for size, stride in zip(source.shape, source.stride())) <= MAX_ELEMENTS
            and all(size <= 1 or stride % 16 == 0 for size, stride in zip(source.shape[:-1], source.stride()[:-1])))


def supported(source, cosine, sine, rotary_dim, head_first):
    if (rotary_dim not in (96, 128) or (rotary_dim == 96 and head_first)
            or source.ndim != 4 or source.shape[-1] != 128 or source.stride(-1) != 1
            or not all(_tensor_supported(tensor) for tensor in (source, cosine, sine))
            or cosine.device != source.device or sine.device != source.device):
        return False
    length = source.shape[2 if head_first else 1]
    expected = (source.shape[0], length, 48 if rotary_dim == 96 else 128)
    return (tuple(cosine.shape) == tuple(sine.shape) == expected and cosine.stride() == sine.stride()
            and cosine.stride(-1) == 1)


class Kernel:
    def __init__(self, rotary_dim):
        self.config = configuration(rotary_dim)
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
                                    '--rotary-dim', str(rotary_dim)], cwd=directory, stdout=log,
                                   stderr=subprocess.STDOUT, timeout=300, check=True)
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

    def __call__(self, source, cosine, sine, head_first, output=None):
        if (self.closed or source.device.index != self.device
                or not supported(source, cosine, sine, self.config['rotary_dim'], head_first)):
            raise ValueError('Supported H3 tensors on the owning device required')
        if output is None:
            output = torch.empty(source.shape, dtype=source.dtype, device=source.device)
        extension().enqueue(source, cosine, sine, output, ctypes.cast(self.stub, ctypes.c_void_p).value,
                            self.config['rotary_dim'], head_first)
        return output

    def close(self):
        if not self.closed:
            if torch.npu.current_device() != self.device:
                raise ValueError('Close on owning device')
            torch.npu.synchronize()
            self.check(self.lib.rtDevBinaryUnRegister, self.handle)
            self.closed = True


def forward(source, cosine, sine, rotary_dim, *, head_first):
    key = (os.getpid(), source.device.index, rotary_dim)
    if key not in _OPERATORS:
        _OPERATORS[key] = Kernel(rotary_dim)
    output = _OPERATORS[key](source, cosine, sine, head_first)
    COUNTS[rotary_dim] = COUNTS.get(rotary_dim, 0) + 1
    directory = os.environ.get('H3_PROB_RUNTIME_ROPE_DIR')
    shape_key = (rotary_dim, tuple(source.shape), tuple(source.stride()), head_first)
    if directory and shape_key not in _SHAPES:
        _SHAPES.add(shape_key)
        destination = Path(directory)
        destination.mkdir(parents=True, exist_ok=True)
        with (destination / f'pid-{os.getpid()}.jsonl').open('a') as stream:
            stream.write(json.dumps({'rotary_dim': rotary_dim, 'shape': shape_key[1], 'stride': shape_key[2],
                                    'head_first': head_first, 'calls': COUNTS[rotary_dim]}) + '\n')
    return output


def prepare():
    for dimension in (96, 128):
        key = (os.getpid(), torch.npu.current_device(), dimension)
        if key not in _OPERATORS:
            _OPERATORS[key] = Kernel(dimension)


def close_all():
    for operator in _OPERATORS.values():
        operator.close()
    _OPERATORS.clear()
