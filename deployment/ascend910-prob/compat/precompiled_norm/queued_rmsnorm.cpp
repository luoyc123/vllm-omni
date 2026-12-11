#include <torch/extension.h>
#include "torch_npu/csrc/framework/OpCommand.h"
#include "torch_npu/csrc/core/npu/NPUCachingAllocator.h"
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include "aclnnop/aclnn_rms_norm.h"
#include <memory>
#include <vector>

struct TensorHandles {
    std::vector<aclTensor*> values;
    ~TensorHandles() {
        for (auto* value : values) aclDestroyTensor(value);
    }
    aclTensor* add(const at::Tensor& tensor) {
        int64_t storage_elements = tensor.storage().nbytes() / tensor.element_size();
        auto* value = aclCreateTensor(tensor.sizes().data(), tensor.dim(), ACL_FLOAT,
            tensor.strides().data(), tensor.storage_offset(), ACL_FORMAT_ND, &storage_elements, 1,
            tensor.storage().data_ptr().get());
        TORCH_CHECK(value != nullptr, "aclCreateTensor failed");
        values.push_back(value);
        return value;
    }
};

std::tuple<at::Tensor, at::Tensor> forward(at::Tensor source, at::Tensor gamma, double epsilon) {
    TORCH_CHECK(source.device().type() == c10::DeviceType::PrivateUse1 && gamma.device() == source.device(),
                "Matching NPU tensors required");
    TORCH_CHECK(source.scalar_type() == at::kFloat && gamma.scalar_type() == at::kFloat,
                "FP32 tensors required");
    TORCH_CHECK(gamma.is_contiguous() && gamma.storage_offset() == 0 && source.stride(-1) == 1,
                "Unit last stride and contiguous zero-offset gamma required");
    TORCH_CHECK(source.dim() > 0 && gamma.dim() == 1 && source.size(-1) == gamma.numel(),
                "Matching last dimension required");
    auto output = at::empty(source.sizes(), source.options());
    auto rstd_shape = source.sizes().vec();
    rstd_shape.back() = 1;
    auto rstd = at::empty(rstd_shape, source.options());
    auto handles = std::make_shared<TensorHandles>();
    auto* source_handle = handles->add(source);
    auto* gamma_handle = handles->add(gamma);
    auto* output_handle = handles->add(output);
    auto* rstd_handle = handles->add(rstd);
    uint64_t workspace_size = 0;
    aclOpExecutor* executor = nullptr;
    auto status = aclnnRmsNormGetWorkspaceSize(source_handle, gamma_handle,
        static_cast<float>(epsilon), output_handle, rstd_handle, &workspace_size, &executor);
    TORCH_CHECK(status == 0, "aclnnRmsNormGetWorkspaceSize: ", status);
    auto workspace = at::empty({static_cast<int64_t>(workspace_size)}, source.options().dtype(at::kByte));
    auto stream = c10_npu::getCurrentNPUStream(source.device().index());
    auto raw_stream = stream.stream(false);
    for (const auto& tensor : {source, gamma, output, rstd, workspace})
        c10_npu::NPUCachingAllocator::recordStream(tensor.storage().data_ptr(), stream);
    auto launch = [source, gamma, output, rstd, workspace, handles, executor, workspace_size, raw_stream]() -> int {
        return aclnnRmsNorm(workspace.data_ptr(), workspace_size, executor, raw_stream);
    };
    at_npu::native::OpCommand::RunOpApi("ProBPrecompiledRmsNorm", launch);
    return {output, rstd};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
    module.def("forward", &forward, pybind11::call_guard<pybind11::gil_scoped_release>());
}
