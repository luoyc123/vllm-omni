#include <torch/extension.h>
#include "torch_npu/csrc/framework/OpCommand.h"
#include "torch_npu/csrc/core/npu/NPUCachingAllocator.h"
#include "torch_npu/csrc/core/npu/NPUStream.h"

extern "C" int rtKernelLaunch(const void*, uint32_t, void*, uint32_t, void*, void*);

void enqueue(at::Tensor source, at::Tensor inverse, at::Tensor weight, at::Tensor shift, at::Tensor scale,
             at::Tensor indices, at::Tensor output, at::Tensor flags, int64_t stub, int64_t blocks) {
    TORCH_CHECK(source.device().type() == c10::DeviceType::PrivateUse1, "NPU tensors required");
    for (const auto& tensor : {source, inverse, weight, shift, scale, indices, output, flags})
        TORCH_CHECK(tensor.device() == source.device(), "Device mismatch");
    TORCH_CHECK(source.scalar_type() == at::kFloat && inverse.scalar_type() == at::kFloat, "FP32 normalization data required");
    TORCH_CHECK(weight.scalar_type() == at::kBFloat16 && shift.scalar_type() == at::kBFloat16
                && scale.scalar_type() == at::kBFloat16 && output.scalar_type() == at::kBFloat16, "BF16 parameters required");
    TORCH_CHECK(indices.scalar_type() == at::kLong && flags.scalar_type() == at::kInt, "Invalid metadata type");
    auto stream = c10_npu::getCurrentNPUStream(source.device().index());
    auto raw_stream = stream.stream(false);
    for (const auto& tensor : {source, inverse, weight, shift, scale, indices, output, flags})
        c10_npu::NPUCachingAllocator::recordStream(tensor.storage().data_ptr(), stream);
    auto launch = [source, inverse, weight, shift, scale, indices, output, flags, stub, blocks, raw_stream]() -> int {
        void* arguments[8] = {source.data_ptr(), inverse.data_ptr(), weight.data_ptr(), shift.data_ptr(), scale.data_ptr(),
                              indices.data_ptr(), output.data_ptr(), flags.data_ptr()};
        return rtKernelLaunch(reinterpret_cast<const void*>(stub), static_cast<uint32_t>(blocks),
                              arguments, sizeof(arguments), nullptr, raw_stream);
    };
    at_npu::native::OpCommand::RunOpApi("ProBFusedNormAffine", launch);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
    module.def("enqueue", &enqueue, pybind11::call_guard<pybind11::gil_scoped_release>());
}
