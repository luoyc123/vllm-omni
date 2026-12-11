"""Queue the existing C100 kernel through torch_npu's operator task queue."""

import ctypes
from pathlib import Path

import torch
import torch_npu
from torch.utils.cpp_extension import load

from .direct_store import DirectStore, ROOT

OUT = ROOT / 'runtime/bf16-direct-store'
OUT.mkdir(parents=True, exist_ok=True)
BUILD = OUT / 'extension-build'
BUILD.mkdir(exist_ok=True)
NPU = Path(torch_npu.__file__).resolve().parent
_EXTENSION = None


def extension():
    global _EXTENSION
    if _EXTENSION is None:
        _EXTENSION = load(name='prob_compat_bf16_store_gil_20261202',
            sources=[str(Path(__file__).with_suffix('.cpp'))],
            extra_include_paths=[str(NPU / 'include'), '/usr/local/Ascend/cann-9.1.0/include'],
            extra_cflags=['-O2', '-g0'],
            extra_ldflags=['-L' + str(NPU / 'lib'), '-ltorch_npu',
                '-L/usr/local/Ascend/cann-9.1.0/lib64', '-lruntime'],
            build_directory=str(BUILD), verbose=True)
    return _EXTENSION


class QueuedStore(DirectStore):
    def __init__(self, heads, rows, total_rows, width, start):
        if start < 0 or start + rows > total_rows:
            raise ValueError('Target region out of bounds')
        super().__init__(heads, rows, total_rows, width, 0)
        self.start = start

    def enqueue(self, source, destination):
        if self.closed:
            raise RuntimeError('Kernel already closed')
        if source.device.type != 'npu' or source.device != destination.device:
            raise ValueError('Expected one NPU device')
        if torch.npu.get_soc_version() != 103 or torch.npu.current_device() != source.device.index:
            raise ValueError('Requires current SoC103 device matching tensors')
        if source.device.index != self.device:
            raise ValueError('Kernel belongs to another device')
        if self.start < 0 or self.start + self.shape[-2] > self.output_shape[-2]:
            raise ValueError('Target region out of bounds')
        if source.dtype != torch.float32 or destination.dtype != torch.bfloat16:
            raise ValueError('Expected FP32 input and BF16 destination')
        if tuple(source.shape) != self.shape or tuple(destination.shape) != self.output_shape:
            raise ValueError('Shape does not match specialized kernel')
        if not source.is_contiguous() or not destination.is_contiguous():
            raise ValueError('Expected contiguous storage')
        if source.data_ptr() % 32 or destination.data_ptr() % 32:
            raise ValueError('Expected aligned storage')
        if torch.is_grad_enabled() or source.requires_grad or destination.requires_grad:
            raise ValueError('Inference-only experiment')
        extension().enqueue(source, destination, ctypes.cast(self.stub, ctypes.c_void_p).value,
                            self.metadata['blockDim'], self.start * self.shape[-1] * 2)

    def close(self):
        if not self.closed:
            if torch.npu.current_device() != self.device:
                raise ValueError('Close on the owning device')
            torch.npu.synchronize()
            self.check(self.lib.rtDevBinaryUnRegister, self.handle)
            self.closed = True
