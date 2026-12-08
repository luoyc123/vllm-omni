#include <torch/extension.h>
#include "torch_npu/csrc/framework/OpCommand.h"
#include "torch_npu/csrc/core/npu/NPUCachingAllocator.h"
#include "torch_npu/csrc/core/npu/NPUStream.h"

extern "C" int rtKernelLaunch(const void*, uint32_t, void*, uint32_t, void*, void*);

void enqueue(at::Tensor source, at::Tensor flags, int64_t stub, int64_t blocks) {
    TORCH_CHECK(source.device().type() == c10::DeviceType::PrivateUse1, "NPU source required");
    TORCH_CHECK(source.device() == flags.device(), "Device mismatch");
    TORCH_CHECK(source.scalar_type() == at::kBFloat16 && flags.scalar_type() == at::kShort,
                "Expected BF16 input and INT16 flags");
    TORCH_CHECK(source.is_contiguous() && flags.is_contiguous(), "Contiguous storage required");
    TORCH_CHECK(source.numel() > 0 && source.numel() % 16 == 0, "Aligned element count required");
    TORCH_CHECK(flags.numel() == blocks * 16, "Invalid flag shape");
    TORCH_CHECK(reinterpret_cast<uintptr_t>(source.data_ptr()) % 32 == 0, "Aligned input required");
    auto stream = c10_npu::getCurrentNPUStream(source.device().index());
    auto raw_stream = stream.stream(false);
    c10_npu::NPUCachingAllocator::recordStream(source.storage().data_ptr(), stream);
    c10_npu::NPUCachingAllocator::recordStream(flags.storage().data_ptr(), stream);
    auto launch = [source, flags, stub, blocks, raw_stream]() -> int {
        void* arguments[2] = {source.data_ptr(), flags.data_ptr()};
        return rtKernelLaunch(reinterpret_cast<const void*>(stub), static_cast<uint32_t>(blocks),
                              arguments, sizeof(arguments), nullptr, raw_stream);
    };
    at_npu::native::OpCommand::RunOpApi("ProBBF16FiniteBits", launch);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
    module.def("enqueue", &enqueue, pybind11::call_guard<pybind11::gil_scoped_release>());
}
