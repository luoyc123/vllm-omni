#include <torch/extension.h>
#include "torch_npu/csrc/framework/OpCommand.h"
#include "torch_npu/csrc/core/npu/NPUCachingAllocator.h"
#include "torch_npu/csrc/core/npu/NPUFunctions.h"
#include "torch_npu/csrc/core/npu/NPUStream.h"

extern "C" int rtKernelLaunch(const void*, uint32_t, void*, uint32_t, void*, void*);

void enqueue(at::Tensor source, at::Tensor output, int64_t stub, int64_t tile, int64_t count) {
    TORCH_CHECK(source.device().type() == c10::DeviceType::PrivateUse1 && output.device() == source.device() &&
                c10_npu::current_device() == source.device().index(), "Matching current NPU required");
    TORCH_CHECK((source.scalar_type() == at::kBFloat16 && output.scalar_type() == at::kFloat) ||
                (source.scalar_type() == at::kFloat && output.scalar_type() == at::kBFloat16),
                "BF16/FP32 conversion pair required");
    TORCH_CHECK(!at::GradMode::is_enabled() && !source.requires_grad() && !output.requires_grad() &&
                source.is_contiguous() && output.is_contiguous(), "Contiguous inference tensors required");
    TORCH_CHECK(count > 0 && count <= (1LL << 30) && count % 16 == 0 &&
                source.numel() >= count && output.numel() >= count, "Invalid conversion count");
    TORCH_CHECK(tile == 256 || (tile == 4096 && source.scalar_type() == at::kBFloat16), "Invalid tile");
    TORCH_CHECK(reinterpret_cast<uintptr_t>(source.data_ptr()) % 32 == 0 &&
                reinterpret_cast<uintptr_t>(output.data_ptr()) % 32 == 0, "Aligned tensor pointers required");
    TORCH_CHECK(source.storage().data_ptr().get() != output.storage().data_ptr().get(), "Aliased storage unsupported");
    TORCH_CHECK(stub != 0, "Registered kernel required");
    auto blocks = static_cast<uint32_t>(std::min<int64_t>(32, (count + tile - 1) / tile));
    auto stream = c10_npu::getCurrentNPUStream(source.device().index());
    auto raw_stream = stream.stream(false);
    for (const auto& tensor : {source, output})
        c10_npu::NPUCachingAllocator::recordStream(tensor.storage().data_ptr(), stream);
    auto launch = [source, output, stub, count, blocks, raw_stream]() -> int {
        struct Arguments { void* source; void* output; int64_t count; } arguments =
            {source.data_ptr(), output.data_ptr(), count};
        return rtKernelLaunch(reinterpret_cast<const void*>(stub), blocks,
                              &arguments, sizeof(arguments), nullptr, raw_stream);
    };
    at_npu::native::OpCommand::RunOpApi("ProBRuntimeBF16Cast", launch);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
    module.def("enqueue", &enqueue, pybind11::call_guard<pybind11::gil_scoped_release>());
}
