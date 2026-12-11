import os

import torch

if __package__:
    from .affine_runtime import norm_affine
    from .runtime import Gate
else:
    from affine_runtime import norm_affine
    from runtime import Gate


class Fusion:
    def __init__(self, norm_input_core=None):
        self.gates = {}
        self.affines = {}
        self.norm_input_core = norm_input_core

    def gate(self, residual, condition, branch, indices):
        shape_key = (residual.shape[0], residual.shape[1], condition.shape[0], condition.stride(0))
        key = (os.getpid(), torch.npu.current_device(), *shape_key)
        if key not in self.gates:
            self.gates[key] = Gate(*shape_key)
        return self.gates[key](residual, condition, branch, indices)

    def norm(self, source, weight, shift, scale, indices, eps):
        return norm_affine(source, weight, shift, scale, indices, eps, self.affines, self.norm_input_core)

    def combined(self, residual, condition, branch, weight, shift, scale, indices, eps):
        updated = self.gate(residual, condition, branch, indices)
        modulated = self.norm(updated, weight, shift, scale, indices, eps)
        return updated, modulated

    def close(self):
        for operator in [*self.gates.values(), *self.affines.values()]:
            operator.close()


def supported(source, indices):
    return (source.device.type == 'npu' and source.dtype == torch.bfloat16 and source.ndim == 2
            and source.is_contiguous() and source.shape[0] > 0 and source.shape[0] % 8 == 0
            and source.shape[1] % 256 == 0 and source.data_ptr() % 32 == 0
            and indices.dtype == torch.int64 and indices.device == source.device
            and indices.shape == source.shape[:1] and indices.is_contiguous() and indices.data_ptr() % 32 == 0
            and not torch.is_grad_enabled() and not source.requires_grad
            and torch.npu.get_soc_version() == 103)
