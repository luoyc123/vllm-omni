#include <torch/extension.h>
#include "torch_npu/csrc/framework/OpCommand.h"
#include "torch_npu/csrc/core/npu/NPUCachingAllocator.h"
#include "torch_npu/csrc/core/npu/NPUStream.h"

extern "C" int rtKernelLaunch(const void*, uint32_t, void*, uint32_t, void*, void*);

void enqueue(at::Tensor query, at::Tensor key, at::Tensor value, at::Tensor parameters,
             at::Tensor output, at::Tensor flags, int64_t stub, int64_t blocks) {
    TORCH_CHECK(query.device().type() == c10::DeviceType::PrivateUse1, "NPU tensors required");
    for (const auto& tensor : {query, key, value, parameters, output, flags}) {
        TORCH_CHECK(tensor.device() == query.device() && tensor.is_contiguous(), "Device or layout mismatch");
    }
    TORCH_CHECK(query.scalar_type() == at::kHalf && key.scalar_type() == at::kHalf && value.scalar_type() == at::kHalf,
                "Expected FP16 matrix operands");
    TORCH_CHECK(parameters.scalar_type() == at::kFloat && output.scalar_type() == at::kFloat && flags.scalar_type() == at::kShort,
                "Expected FP32 parameters/output and packed flags");
    auto stream = c10_npu::getCurrentNPUStream(query.device().index());
    auto raw_stream = stream.stream(false);
    for (const auto& tensor : {query, key, value, parameters, output, flags})
        c10_npu::NPUCachingAllocator::recordStream(tensor.storage().data_ptr(), stream);
    auto launch = [query, key, value, parameters, output, flags, stub, blocks, raw_stream]() -> int {
        void* arguments[6] = {query.data_ptr(), key.data_ptr(), value.data_ptr(), parameters.data_ptr(), output.data_ptr(), flags.data_ptr()};
        return rtKernelLaunch(reinterpret_cast<const void*>(stub), static_cast<uint32_t>(blocks),
                              arguments, sizeof(arguments), nullptr, raw_stream);
    };
    at_npu::native::OpCommand::RunOpApi("ProBNativeOnlineAttention", launch);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
    module.def("enqueue", &enqueue, pybind11::call_guard<pybind11::gil_scoped_release>());
}
