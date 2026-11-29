# SPDX-License-Identifier: Apache-2.0
add_op_to_compiled_list()
if (BUILD_OPEN_PROJECT)
    target_sources(op_host_aclnn PRIVATE hisparse_stage_prefill_def.cpp)
endif()
add_modules_sources(OPTYPE hisparse_stage_prefill ACLNNTYPE aclnn)
add_ops_compile_options(OP_NAME HisparseStagePrefill OPTIONS -Wno-deprecated-declarations --cce-auto-sync=off)
