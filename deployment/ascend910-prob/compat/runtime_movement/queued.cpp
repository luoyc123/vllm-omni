#include <torch/extension.h>
#include "torch_npu/csrc/framework/OpCommand.h"
#include "torch_npu/csrc/core/npu/NPUCachingAllocator.h"
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include "torch_npu/csrc/core/npu/NPUFunctions.h"
#include "aclnnop/aclnn_permute.h"
#include "aclnnop/aclnn_index_select.h"
#include <limits>
#include <memory>
#include <numeric>
#include <vector>

struct Handles {
    std::vector<aclTensor*> tensors;
    aclIntArray* permutation = nullptr;
    ~Handles() {
        for (auto* tensor : tensors) aclDestroyTensor(tensor);
        if (permutation) aclDestroyIntArray(permutation);
    }
    aclTensor* add(const at::Tensor& tensor, bool bytes) {
        auto shape = tensor.sizes().vec();
        auto stride = tensor.strides().vec();
        int64_t scale = bytes ? tensor.element_size() : 1;
        int64_t offset = tensor.storage_offset();
        TORCH_CHECK(offset >= 0, "Nonnegative offset required");
        uint64_t maximum = offset;
        for (int64_t dimension = 0; dimension < tensor.dim(); ++dimension) {
            TORCH_CHECK(stride[dimension] >= 0, "Nonnegative strides required");
            uint64_t extent = tensor.size(dimension) - 1;
            TORCH_CHECK(extent == 0 || static_cast<uint64_t>(stride[dimension]) <=
                        (std::numeric_limits<int64_t>::max() - maximum) / extent,
                        "Descriptor extent overflow");
            maximum += extent * stride[dimension];
        }
        TORCH_CHECK(maximum < tensor.storage().nbytes() / tensor.element_size(),
                    "Descriptor exceeds storage");
        TORCH_CHECK(tensor.storage().nbytes() <= std::numeric_limits<int64_t>::max(),
                    "Storage size overflow");
        int64_t capacity = tensor.storage().nbytes() / (bytes ? 1 : tensor.element_size());
        if (bytes) {
            shape.push_back(scale);
            for (auto& value : stride) {
                TORCH_CHECK(value <= std::numeric_limits<int64_t>::max() / scale,
                            "Byte stride overflow");
                value *= scale;
            }
            stride.push_back(1);
            offset *= scale;
        }
        auto dtype = bytes ? ACL_INT8 : tensor.scalar_type() == at::kLong ? ACL_INT64 : ACL_INT32;
        auto* handle = aclCreateTensor(shape.data(), shape.size(), dtype, stride.data(), offset,
            ACL_FORMAT_ND, &capacity, 1, tensor.storage().data_ptr().get());
        TORCH_CHECK(handle, "aclCreateTensor failed");
        tensors.push_back(handle);
        return handle;
    }
};

void check_source(const at::Tensor& source) {
    TORCH_CHECK(source.device().type() == c10::DeviceType::PrivateUse1 &&
                (source.scalar_type() == at::kBFloat16 || source.scalar_type() == at::kFloat) &&
                source.layout() == at::kStrided &&
                source.dim() >= 1 && source.dim() <= 7 && source.numel() > 0 &&
                !at::GradMode::is_enabled() && !source.requires_grad(),
                "Nonempty BF16/FP32 NPU inference tensor of rank 1..7 required");
    TORCH_CHECK(c10_npu::current_device() == source.device().index(), "Owning device must be current");
}

void check_output(const at::Tensor& source, const at::Tensor& output) {
    TORCH_CHECK(output.device() == source.device() && output.scalar_type() == source.scalar_type() &&
                output.layout() == at::kStrided && !output.requires_grad(), "Matching inference output required");
    TORCH_CHECK(source.storage().data_ptr().get() != output.storage().data_ptr().get(),
                "Aliased output is unsupported");
    std::vector<std::pair<int64_t, int64_t>> dimensions;
    for (int64_t dimension = 0; dimension < output.dim(); ++dimension)
        if (output.size(dimension) > 1)
            dimensions.emplace_back(output.stride(dimension), output.size(dimension));
    std::sort(dimensions.begin(), dimensions.end());
    int64_t extent = 1;
    for (const auto& dimension : dimensions) {
        TORCH_CHECK(dimension.first >= extent, "Nonoverlapping output required");
        TORCH_CHECK(dimension.second <= std::numeric_limits<int64_t>::max() / dimension.first,
                    "Output extent overflow");
        extent = dimension.first * dimension.second;
    }
}

at::Tensor permute_copy(at::Tensor source, std::vector<int64_t> permutation, at::Tensor output) {
    check_source(source);
    check_output(source, output);
    TORCH_CHECK(permutation.size() == source.dim() && output.dim() == source.dim(), "Matching ranks required");
    std::vector<bool> seen(source.dim(), false);
    for (int64_t dimension = 0; dimension < source.dim(); ++dimension) {
        auto axis = permutation[dimension];
        TORCH_CHECK(axis >= 0 && axis < source.dim() && !seen[axis], "Permutation required");
        seen[axis] = true;
        TORCH_CHECK(output.size(dimension) == source.size(axis), "Unexpected output shape");
    }
    permutation.push_back(source.dim());
    auto handles = std::make_shared<Handles>();
    auto* input = handles->add(source, true);
    auto* result = handles->add(output, true);
    handles->permutation = aclCreateIntArray(permutation.data(), permutation.size());
    TORCH_CHECK(handles->permutation, "aclCreateIntArray failed");
    uint64_t workspace_size = 0;
    aclOpExecutor* executor = nullptr;
    auto status = aclnnPermuteGetWorkspaceSize(input, handles->permutation, result, &workspace_size, &executor);
    TORCH_CHECK(status == 0, "aclnnPermuteGetWorkspaceSize: ", status);
    TORCH_CHECK(workspace_size <= std::numeric_limits<int64_t>::max(), "Workspace size overflow");
    auto workspace = at::empty({static_cast<int64_t>(workspace_size)}, source.options().dtype(at::kByte));
    auto stream = c10_npu::getCurrentNPUStream(source.device().index());
    auto raw_stream = stream.stream(false);
    for (const auto& tensor : {source, output, workspace})
        c10_npu::NPUCachingAllocator::recordStream(tensor.storage().data_ptr(), stream);
    auto launch = [source, output, workspace, handles, executor, workspace_size, raw_stream]() -> int {
        return aclnnPermute(workspace.data_ptr(), workspace_size, executor, raw_stream);
    };
    at_npu::native::OpCommand::RunOpApi("ProBRuntimeBytePermute", launch);
    return output;
}

at::Tensor index_select(at::Tensor source, int64_t dimension, at::Tensor indices) {
    check_source(source);
    TORCH_CHECK(dimension == 0 && indices.device() == source.device() && indices.dim() == 1 &&
                indices.numel() > 0 && indices.is_contiguous() &&
                (indices.scalar_type() == at::kLong || indices.scalar_type() == at::kInt),
                "Nonempty contiguous INT32/INT64 row indices on owning device required");
    auto shape = source.sizes().vec();
    shape[dimension] = indices.numel();
    auto output = at::empty(shape, source.options());
    auto handles = std::make_shared<Handles>();
    auto* input = handles->add(source, true);
    auto* selected = handles->add(indices, false);
    auto* result = handles->add(output, true);
    uint64_t workspace_size = 0;
    aclOpExecutor* executor = nullptr;
    auto status = aclnnIndexSelectGetWorkspaceSize(input, dimension, selected, result, &workspace_size, &executor);
    TORCH_CHECK(status == 0, "aclnnIndexSelectGetWorkspaceSize: ", status);
    TORCH_CHECK(workspace_size <= std::numeric_limits<int64_t>::max(), "Workspace size overflow");
    auto workspace = at::empty({static_cast<int64_t>(workspace_size)}, source.options().dtype(at::kByte));
    auto stream = c10_npu::getCurrentNPUStream(source.device().index());
    auto raw_stream = stream.stream(false);
    for (const auto& tensor : {source, indices, output, workspace})
        c10_npu::NPUCachingAllocator::recordStream(tensor.storage().data_ptr(), stream);
    auto launch = [source, indices, output, workspace, handles, executor, workspace_size, raw_stream]() -> int {
        return aclnnIndexSelect(workspace.data_ptr(), workspace_size, executor, raw_stream);
    };
    at_npu::native::OpCommand::RunOpApi("ProBRuntimeByteIndexSelect", launch);
    return output;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
    module.def("permute_copy", &permute_copy, pybind11::call_guard<pybind11::gil_scoped_release>());
    module.def("index_select", &index_select, pybind11::call_guard<pybind11::gil_scoped_release>());
}
