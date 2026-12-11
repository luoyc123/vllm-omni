#include <torch/extension.h>
#include "torch_npu/csrc/framework/OpCommand.h"
#include "torch_npu/csrc/core/npu/NPUCachingAllocator.h"
#include "torch_npu/csrc/core/npu/NPUFunctions.h"
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include <array>

extern "C" int rtKernelLaunch(const void*, uint32_t, void*, uint32_t, void*, void*);

void enqueue(at::Tensor source, at::Tensor cosine, at::Tensor sine, at::Tensor output,
             int64_t stub, int64_t rotary_dim, bool head_first) {
    TORCH_CHECK(source.device().type() == c10::DeviceType::PrivateUse1 &&
                c10_npu::current_device() == source.device().index(), "Owning NPU must be current");
    TORCH_CHECK(!at::GradMode::is_enabled() && source.dim() == 4 && source.size(3) == 128 &&
                source.stride(3) == 1 && source.numel() > 0 && source.numel() <= (1LL << 30),
                "Nonempty inference [B,H,S,128] or [B,S,H,128] source required");
    TORCH_CHECK(rotary_dim == 96 || rotary_dim == 128, "Unsupported rotary dimension");
    TORCH_CHECK(rotary_dim != 96 || !head_first, "Partial rotation uses sequence-first layout");
    int64_t length = source.size(head_first ? 2 : 1);
    int64_t heads = source.size(head_first ? 1 : 2);
    for (const auto& tensor : {source, cosine, sine, output}) {
        TORCH_CHECK(tensor.device() == source.device() && tensor.scalar_type() == at::kBFloat16 &&
                    tensor.layout() == at::kStrided && !tensor.requires_grad() &&
                    reinterpret_cast<uintptr_t>(tensor.data_ptr()) % 32 == 0, "Matching aligned BF16 tensors required");
        for (int64_t dimension = 0; dimension < tensor.dim(); ++dimension)
            TORCH_CHECK(tensor.stride(dimension) >= 0 && tensor.stride(dimension) <= (1LL << 30),
                        "Bounded nonnegative strides required");
        int64_t extent = 1;
        for (int64_t dimension = 0; dimension < tensor.dim(); ++dimension) {
            TORCH_CHECK(tensor.size(dimension) > 0 && tensor.size(dimension) <= (1LL << 30), "Bounded shape required");
            TORCH_CHECK(tensor.stride(dimension) == 0 || tensor.size(dimension) - 1 <=
                        ((1LL << 30) - extent) / tensor.stride(dimension), "Tensor span exceeds kernel capacity");
            extent += (tensor.size(dimension) - 1) * tensor.stride(dimension);
        }
    }
    for (const auto& tensor : {source, cosine, sine})
        TORCH_CHECK(output.storage().data_ptr().get() != tensor.storage().data_ptr().get(),
                    "Output must not alias inputs");
    for (const auto& tensor : {source, cosine, sine})
        for (int64_t dimension = 0; dimension < tensor.dim() - 1; ++dimension)
            TORCH_CHECK(tensor.size(dimension) <= 1 || tensor.stride(dimension) % 16 == 0,
                        "Aligned row strides required");
    TORCH_CHECK(cosine.dim() == 3 && cosine.size(0) == source.size(0) && cosine.size(1) == length &&
                cosine.size(2) == (rotary_dim == 96 ? 48 : 128) && cosine.stride(2) == 1 &&
                cosine.sizes() == sine.sizes() && cosine.strides() == sine.strides(), "Coefficient layout mismatch");
    TORCH_CHECK(output.is_contiguous() && output.sizes() == source.sizes(), "Contiguous matching output required");
    TORCH_CHECK(stub, "Registered kernel required");
    int64_t rows = source.numel() / 128;
    std::array<int64_t, 9> parameters = {rows, length, heads, source.stride(0),
        source.stride(head_first ? 2 : 1), source.stride(head_first ? 1 : 2),
        cosine.stride(0), cosine.stride(1), head_first ? 1 : 0};
    auto stream = c10_npu::getCurrentNPUStream(source.device().index());
    auto raw_stream = stream.stream(false);
    for (const auto& tensor : {source, cosine, sine, output})
        c10_npu::NPUCachingAllocator::recordStream(tensor.storage().data_ptr(), stream);
    auto blocks = static_cast<uint32_t>(std::min<int64_t>(32, (rows + 1) / 2));
    auto launch = [source, cosine, sine, output, stub, parameters, blocks, raw_stream]() -> int {
        struct Arguments { void* source; void* cosine; void* sine; void* output; std::array<int64_t, 9> parameters; };
        Arguments arguments = {source.data_ptr(), cosine.data_ptr(), sine.data_ptr(), output.data_ptr(), parameters};
        return rtKernelLaunch(reinterpret_cast<const void*>(stub), blocks,
                              &arguments, sizeof(arguments), nullptr, raw_stream);
    };
    at_npu::native::OpCommand::RunOpApi("ProBRuntimeH3RoPE", launch);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
    module.def("enqueue", &enqueue, pybind11::call_guard<pybind11::gil_scoped_release>());
}
