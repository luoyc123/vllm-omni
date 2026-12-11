#include <torch/extension.h>
#include "torch_npu/csrc/framework/OpCommand.h"
#include "torch_npu/csrc/core/npu/NPUCachingAllocator.h"
#include "torch_npu/csrc/core/npu/NPUStream.h"

extern "C" int rtKernelLaunch(const void*, uint32_t, void*, uint32_t, void*, void*);

void enqueue(at::Tensor source, at::Tensor output, int64_t stub, int64_t blocks) {
    TORCH_CHECK(source.device().type() == c10::DeviceType::PrivateUse1 && output.device() == source.device(),
                "Same device NPU tensors required");
    TORCH_CHECK((source.scalar_type() == at::kFloat || source.scalar_type() == at::kBFloat16)
                && output.scalar_type() == at::kBFloat16, "FP32/BF16 source and BF16 output required");
    auto stream = c10_npu::getCurrentNPUStream(source.device().index());
    auto raw_stream = stream.stream(false);
    for (const auto& tensor : {source, output})
        c10_npu::NPUCachingAllocator::recordStream(tensor.storage().data_ptr(), stream);
    auto launch = [source, output, stub, blocks, raw_stream]() -> int {
        void* arguments[2] = {source.data_ptr(), output.data_ptr()};
        return rtKernelLaunch(reinterpret_cast<const void*>(stub), static_cast<uint32_t>(blocks),
                              arguments, sizeof(arguments), nullptr, raw_stream);
    };
    at_npu::native::OpCommand::RunOpApi("ProBBF16IO", launch);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
    module.def("enqueue", &enqueue, pybind11::call_guard<pybind11::gil_scoped_release>());
}
