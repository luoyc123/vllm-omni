"""C100 binary registration shared by queued BF16 output stores."""

import ctypes
import fcntl
import json
from pathlib import Path
import subprocess
import sys

import torch

ROOT = Path(__file__).resolve().parents[2]
BUILD = ROOT / 'runtime/bf16-direct-store/build'


class Binary(ctypes.Structure):
    _fields_ = [('magic', ctypes.c_uint32), ('version', ctypes.c_uint32),
                ('data', ctypes.c_void_p), ('length', ctypes.c_uint64)]


class DirectStore:
    def __init__(self, heads, rows, total_rows, width, start):
        self.device = torch.npu.current_device()
        if not (heads > 0 and rows > 0 and total_rows >= start + rows and start >= 0
                and width > 0 and width % 16 == 0):
            raise ValueError('Prototype requires positive dimensions and width divisible by 16')
        self.shape = (heads, rows, width)
        self.output_shape = (heads, total_rows, width)
        self.start = start
        self.lib = ctypes.CDLL('/usr/local/Ascend/cann-9.1.0/lib64/libruntime.so')
        self.lib.rtDevBinaryRegister.argtypes = [ctypes.POINTER(Binary), ctypes.POINTER(ctypes.c_void_p)]
        self.lib.rtFunctionRegister.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_char_p,
                                               ctypes.c_void_p, ctypes.c_uint32]
        self.lib.rtKernelLaunch.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_void_p,
                                           ctypes.c_uint32, ctypes.c_void_p, ctypes.c_void_p]
        self.lib.rtDevBinaryUnRegister.argtypes = [ctypes.c_void_p]
        name = f'prob_bf16_store_h{heads}_r{rows}_t{total_rows}_w{width}_s{start}'
        metadata_path = BUILD / 'kernel_meta' / (name + '.json')
        BUILD.mkdir(parents=True, exist_ok=True)
        with (BUILD / (name + '.lock')).open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if not metadata_path.exists():
                with (BUILD / (name + '.log')).open('w') as log:
                    subprocess.run([sys.executable, str(Path(__file__).with_name('build_store.py')),
                        '--heads', str(heads), '--rows', str(rows), '--total-rows', str(total_rows),
                        '--width', str(width), '--start', str(start)], cwd=BUILD, stdout=log,
                        stderr=subprocess.STDOUT, check=True, timeout=180)
        self.metadata = json.loads(metadata_path.read_text())
        blob = metadata_path.with_suffix('.o').read_bytes()
        self.buffer = ctypes.create_string_buffer(blob)
        descriptor = Binary(0x43554245, 0, ctypes.cast(self.buffer, ctypes.c_void_p), len(blob))
        self.handle = ctypes.c_void_p()
        self.stub = ctypes.create_string_buffer(self.metadata['kernelName'].encode())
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
        code = function(*arguments)
        if code:
            raise RuntimeError(f'{function.__name__}: {code}')

    def enqueue(self, source, destination):
        if self.closed:
            raise RuntimeError('Kernel already closed')
        if source.device.type != 'npu' or source.device != destination.device:
            raise ValueError('Input and output must share an NPU')
        if torch.npu.get_soc_version() != 103 or torch.npu.current_device() != source.device.index:
            raise ValueError('Requires current SoC103 device matching the tensors')
        if source.dtype != torch.float32 or destination.dtype != torch.bfloat16:
            raise ValueError('Expected FP32 input and BF16 destination')
        if tuple(source.shape) != self.shape or tuple(destination.shape) != self.output_shape:
            raise ValueError('Shape does not match specialized kernel')
        if not source.is_contiguous() or not destination.is_contiguous():
            raise ValueError('Prototype requires contiguous tensors')
        if source.data_ptr() % 32 or destination.data_ptr() % 32:
            raise ValueError('Prototype requires aligned storage')
        if torch.is_grad_enabled() or source.requires_grad or destination.requires_grad:
            raise ValueError('Inference-only experiment')
        arguments = (ctypes.c_void_p * 2)(source.data_ptr(), destination.data_ptr())
        self.check(self.lib.rtKernelLaunch, ctypes.cast(self.stub, ctypes.c_void_p),
                   self.metadata['blockDim'], arguments, ctypes.sizeof(arguments), None,
                   ctypes.c_void_p(torch.npu.current_stream(source.device).npu_stream))

    def close(self):
        if not self.closed:
            torch.npu.current_stream().synchronize()
            self.check(self.lib.rtDevBinaryUnRegister, self.handle)
            self.closed = True
