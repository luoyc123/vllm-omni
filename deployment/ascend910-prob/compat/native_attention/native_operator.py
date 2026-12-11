"""Independent experimental native attention with process-safe compilation."""
import ctypes
import fcntl
import importlib.util
import json
import math
import os
from pathlib import Path
import subprocess
import sys

import torch
import torch.nn.functional as functional
import torch_npu
from torch.utils.cpp_extension import load

_BUILD_SPEC = importlib.util.spec_from_file_location('prob_native_build', Path(__file__).with_name('build_native.py'))
_BUILD_MODULE = importlib.util.module_from_spec(_BUILD_SPEC)
_BUILD_SPEC.loader.exec_module(_BUILD_MODULE)
configuration = _BUILD_MODULE.configuration

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'runtime/native-attention'
CACHE = Path(os.environ.get('H3_PROB_NATIVE_CACHE', str(OUT)))
_EXTENSION = None


class Binary(ctypes.Structure):
    _fields_ = [('magic', ctypes.c_uint32), ('version', ctypes.c_uint32),
                ('data', ctypes.c_void_p), ('length', ctypes.c_uint64)]


def extension():
    global _EXTENSION
    if _EXTENSION is None:
        directory = CACHE / 'extension'
        directory.mkdir(parents=True, exist_ok=True)
        package = Path(torch_npu.__file__).resolve().parent
        cann = Path('/usr/local/Ascend/cann-9.1.0')
        with (directory / 'compile.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            _EXTENSION = load(name='prob_native_attention_20261203',
                sources=[str(Path(__file__).with_name('queued_native.cpp'))],
                extra_include_paths=[str(package / 'include'), str(cann / 'include')],
                extra_cflags=['-O2', '-g0'],
                extra_ldflags=['-L' + str(package / 'lib'), '-ltorch_npu', '-L' + str(cann / 'lib64'), '-lruntime'],
                build_directory=str(directory), verbose=True)
    return _EXTENSION


def prepare_operand(tensor, padded_length):
    wide = tensor.float()
    largest = float(wide.abs().max().item())
    if not math.isfinite(largest):
        raise FloatingPointError('Native attention: non-finite input')
    divisor = 2. ** max(0, math.ceil(math.log2(largest / 8.))) if largest > 8. else 1.
    half = (wide / divisor).half()
    if not bool((half.abs() < 65504.).all().item()):
        raise FloatingPointError('Native attention: FP16 input range')
    half = functional.pad(half, (0, 0, 0, padded_length - half.shape[-2]))
    packed = half.reshape(tensor.shape[1], padded_length // 16, 16, 8, 16).permute(0, 3, 1, 2, 4).contiguous()
    return packed, divisor


class NativeAttention:
    def __init__(self, heads, queries, keys, valid_keys=None):
        self.config = configuration(heads, queries, keys, keys if valid_keys is None else valid_keys)
        if torch.npu.get_soc_version() != 103:
            raise ValueError('Requires original910 SoC103')
        self.device = torch.npu.current_device()
        self.closed = True
        self.direct_store = None
        extension()
        build = CACHE / 'build'
        build.mkdir(parents=True, exist_ok=True)
        path = build / 'kernel_meta' / (self.config['name'] + '.json')
        with (build / (self.config['name'] + '.lock')).open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if not path.exists():
                with (build / (self.config['name'] + '.log')).open('w') as log:
                    subprocess.run([sys.executable, str(Path(__file__).with_name('build_native.py')),
                        '--heads', str(heads), '--queries', str(queries), '--keys', str(keys),
                        '--valid-keys', str(self.config['valid_keys'])], cwd=build,
                        stdout=log, stderr=subprocess.STDOUT, timeout=240, check=True)
        self.metadata = json.loads(path.read_text())
        blob = path.with_suffix('.o').read_bytes()
        self.binary = ctypes.create_string_buffer(blob)
        self.stub = ctypes.create_string_buffer(self.metadata['kernelName'].encode())
        self.runtime = ctypes.CDLL('/usr/local/Ascend/cann-9.1.0/lib64/libruntime.so')
        self.runtime.rtDevBinaryRegister.argtypes = [ctypes.POINTER(Binary), ctypes.POINTER(ctypes.c_void_p)]
        self.runtime.rtFunctionRegister.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_char_p, ctypes.c_void_p, ctypes.c_uint32]
        self.runtime.rtDevBinaryUnRegister.argtypes = [ctypes.c_void_p]
        self.handle = ctypes.c_void_p()
        descriptor = Binary(0x43554245, 0, ctypes.cast(self.binary, ctypes.c_void_p), len(blob))
        self.check(self.runtime.rtDevBinaryRegister, ctypes.byref(descriptor), ctypes.byref(self.handle))
        try:
            self.check(self.runtime.rtFunctionRegister, self.handle, ctypes.cast(self.stub, ctypes.c_void_p),
                       self.metadata['kernelName'].encode(), ctypes.cast(self.stub, ctypes.c_void_p), 0)
        except Exception:
            self.check(self.runtime.rtDevBinaryUnRegister, self.handle)
            raise
        self.closed = False

    @staticmethod
    def check(function, *arguments):
        status = function(*arguments)
        if status:
            raise RuntimeError(f'{function.__name__}: {status}')

    def prepare(self, query, key, value, scale=None):
        if self.closed or torch.npu.current_device() != self.device or torch.is_grad_enabled():
            raise ValueError('Open operator on its owning device in inference mode required')
        for tensor, length in zip([query, key, value], [self.config['queries'], self.config['keys'], self.config['keys']]):
            if (tensor.device.type != 'npu' or tensor.device.index != self.device or tensor.dtype != torch.bfloat16
                    or tensor.requires_grad or tuple(tensor.shape) != (1, self.config['heads'], length, 128)):
                raise ValueError('Expected specialized B1/H/D128 BF16 inference operands')
        packed_query, query_divisor = prepare_operand(query, self.config['query_padded'])
        packed_key, key_divisor = prepare_operand(key, self.config['key_padded'])
        packed_value, value_divisor = prepare_operand(value, self.config['key_padded'])
        score_scale = (128 ** -.5 if scale is None else float(scale)) * query_divisor * key_divisor
        if not math.isfinite(score_scale) or abs(score_scale) > 1.e20:
            raise ValueError('Score scale outside the bounded experimental range')
        parameters = torch.tensor([score_scale, value_divisor, 0., 0., 0., 0., 0., 0.], dtype=torch.float32, device=query.device)
        return packed_query, packed_key, packed_value, parameters

    def launch(self, prepared):
        if self.closed or torch.npu.current_device() != self.device or torch.is_grad_enabled():
            raise ValueError('Open inference operator on owning device required')
        query, key, value, parameters = prepared
        query_shape = (self.config['heads'], 8, self.config['query_padded'] // 16, 16, 16)
        key_shape = (self.config['heads'], 8, self.config['key_padded'] // 16, 16, 16)
        for tensor, shape, dtype in zip(prepared, [query_shape, key_shape, key_shape, (8,)],
                                       [torch.float16, torch.float16, torch.float16, torch.float32]):
            if (tensor.device.type != 'npu' or tensor.device.index != self.device or tensor.dtype != dtype
                    or tuple(tensor.shape) != shape or not tensor.is_contiguous() or tensor.data_ptr() % 32
                    or tensor.requires_grad):
                raise ValueError('Invalid prepared operand')
        output = torch.empty_like(query, dtype=torch.float32)
        flags = torch.empty(self.config['cores'], 16, dtype=torch.int16, device=query.device)
        extension().enqueue(query, key, value, parameters, output, flags,
                            ctypes.cast(self.stub, ctypes.c_void_p).value, self.metadata['blockDim'])
        return output, flags

    def finish(self, output, flags, direct_store=False):
        if not bool((flags == -1).all().item()):
            raise FloatingPointError('Native attention: internal range, finite value or positive denominator check failed')
        wide = output.permute(0, 2, 3, 1, 4).reshape(1, self.config['heads'], self.config['query_padded'], 128)
        wide = wide[..., :self.config['queries'], :]
        if not direct_store:
            return wide.bfloat16()
        from bf16_direct_store.queued_store import QueuedStore
        if self.direct_store is None:
            self.direct_store = QueuedStore(self.config['heads'], self.config['queries'], self.config['queries'], 128, 0)
        source = wide.contiguous().reshape(self.config['heads'], self.config['queries'], 128)
        destination = torch.empty(source.shape, dtype=torch.bfloat16, device=source.device)
        self.direct_store.enqueue(source, destination)
        return destination.reshape(1, self.config['heads'], self.config['queries'], 128)

    def __call__(self, query, key, value, scale=None, direct_store=False):
        return self.finish(*self.launch(self.prepare(query, key, value, scale)), direct_store=direct_store)

    def close(self):
        if not self.closed:
            if torch.npu.current_device() != self.device:
                raise ValueError('Close on owning device')
            torch.npu.synchronize()
            if self.direct_store is not None:
                self.direct_store.close()
            self.check(self.runtime.rtDevBinaryUnRegister, self.handle)
            self.closed = True
