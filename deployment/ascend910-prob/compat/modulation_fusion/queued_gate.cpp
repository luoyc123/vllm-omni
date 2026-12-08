#include <torch/extension.h>
#include "torch_npu/csrc/framework/OpCommand.h"
#include "torch_npu/csrc/core/npu/NPUCachingAllocator.h"
#include "torch_npu/csrc/core/npu/NPUStream.h"

extern "C" int rtKernelLaunch(const void*, uint32_t, void*, uint32_t, void*, void*);

void enqueue(at::Tensor residual, at::Tensor gate, at::Tensor branch, at::Tensor indices,
             at::Tensor output, at::Tensor flags, int64_t stub, int64_t blocks) {
    TORCH_CHECK(residual.device().type() == c10::DeviceType::PrivateUse1, "NPU tensors required");
    for (const auto& tensor : {residual, gate, branch, indices, output, flags})
        TORCH_CHECK(tensor.device() == residual.device(), "Device mismatch");
    TORCH_CHECK(residual.scalar_type() == at::kBFloat16 && branch.scalar_type() == at::kBFloat16
                && gate.scalar_type() == at::kBFloat16 && output.scalar_type() == at::kBFloat16,
                "BF16 activations required");
    TORCH_CHECK(indices.scalar_type() == at::kLong && flags.scalar_type() == at::kInt, "Invalid metadata type");
    TORCH_CHECK(residual.is_contiguous() && branch.is_contiguous() && indices.is_contiguous()
                && output.is_contiguous() && flags.is_contiguous(), "Contiguous activations required");
    auto stream = c10_npu::getCurrentNPUStream(residual.device().index());
    auto raw_stream = stream.stream(false);
    for (const auto& tensor : {residual, gate, branch, indices, output, flags})
        c10_npu::NPUCachingAllocator::recordStream(tensor.storage().data_ptr(), stream);
    auto launch = [residual, gate, branch, indices, output, flags, stub, blocks, raw_stream]() -> int {
        void* arguments[6] = {residual.data_ptr(), gate.data_ptr(), branch.data_ptr(), indices.data_ptr(),
                              output.data_ptr(), flags.data_ptr()};
        return rtKernelLaunch(reinterpret_cast<const void*>(stub), static_cast<uint32_t>(blocks),
                              arguments, sizeof(arguments), nullptr, raw_stream);
    };
    at_npu::native::OpCommand::RunOpApi("ProBFusedGateResidual", launch);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
    module.def("enqueue", &enqueue, pybind11::call_guard<pybind11::gil_scoped_release>());
}
