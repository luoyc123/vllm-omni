#include <torch/extension.h>
#include "torch_npu/csrc/framework/OpCommand.h"
#include "torch_npu/csrc/core/npu/NPUCachingAllocator.h"
#include "torch_npu/csrc/core/npu/NPUStream.h"

extern "C" int rtKernelLaunch(const void*, uint32_t, void*, uint32_t, void*, void*);

void enqueue_store(at::Tensor source, at::Tensor destination, int64_t stub, int64_t blocks, int64_t byte_offset) {
    TORCH_CHECK(source.device() == destination.device(), "Device mismatch");
    TORCH_CHECK(source.scalar_type() == at::kFloat, "Expected FP32 source");
    TORCH_CHECK(destination.scalar_type() == at::kBFloat16, "Expected BF16 destination");
    TORCH_CHECK(source.is_contiguous() && destination.is_contiguous(), "Expected contiguous storage");
    auto stream = c10_npu::getCurrentNPUStream(source.device().index());
    auto raw_stream = stream.stream(false);
    c10_npu::NPUCachingAllocator::recordStream(source.storage().data_ptr(), stream);
    c10_npu::NPUCachingAllocator::recordStream(destination.storage().data_ptr(), stream);
    auto launch = [source, destination, stub, blocks, raw_stream, byte_offset]() -> int {
        void* arguments[2] = {source.data_ptr(), static_cast<char*>(destination.data_ptr()) + byte_offset};
        return rtKernelLaunch(reinterpret_cast<const void*>(stub), static_cast<uint32_t>(blocks),
                              arguments, sizeof(arguments), nullptr, raw_stream);
    };
    at_npu::native::OpCommand::RunOpApi("ProBQueuedBF16DirectStore", launch);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
    module.def("enqueue", &enqueue_store, pybind11::call_guard<pybind11::gil_scoped_release>());
}
