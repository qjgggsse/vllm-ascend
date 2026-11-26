# SPDX-License-Identifier: Apache-2.0
add_op_to_compiled_list()
if (BUILD_OPEN_PROJECT)
    target_sources(op_host_aclnn PRIVATE
        hisparse_resolve_residency_def.cpp
        op_api/hisparse_resolve_residency_aicpu.cpp
        op_api/aclnn_hisparse_resolve_residency_aicpu.cpp
    )
endif()
add_modules_sources(
    OPTYPE hisparse_resolve_residency
    ACLNNTYPE aclnn
)
add_ops_compile_options(
    OP_NAME HisparseResolveResidency
    OPTIONS -Wno-deprecated-declarations --cce-auto-sync=off
)
# AICPU resolver path: builds the CpuKernel into the aicpu kernels so and
# registers the aclnn entry. The AICPU unit runs on a physically parallel
# compute unit to the AIV, enabling Resolver/Galther overlap (P1 masking).
if (BUILD_WITH_INSTALLED_DEPENDENCY_CANN_PKG)
    add_subdirectory(../op_kernel_aicpu ${CMAKE_CURRENT_BINARY_DIR}/op_kernel_aicpu)
endif()
