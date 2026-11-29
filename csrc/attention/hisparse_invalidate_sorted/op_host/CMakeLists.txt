# SPDX-License-Identifier: Apache-2.0
add_op_to_compiled_list()
if (BUILD_OPEN_PROJECT)
    target_sources(op_host_aclnn PRIVATE hisparse_invalidate_sorted_def.cpp)
endif()
add_modules_sources(OPTYPE hisparse_invalidate_sorted ACLNNTYPE aclnn)
add_ops_compile_options(OP_NAME HisparseInvalidateSorted OPTIONS -Wno-deprecated-declarations --cce-auto-sync=off)
