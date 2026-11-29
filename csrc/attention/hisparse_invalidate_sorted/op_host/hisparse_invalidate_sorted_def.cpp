// SPDX-License-Identifier: Apache-2.0
#include "register/op_def_registry.h"

namespace ops {
class HisparseInvalidateSorted : public OpDef {
 public:
  explicit HisparseInvalidateSorted(const char* name) : OpDef(name) {
    Input("tables")
        .ParamType(REQUIRED)
        .DataType({ge::DT_INT64})
        .Format({ge::FORMAT_ND})
        .UnknownShapeFormat({ge::FORMAT_ND})
        .IgnoreContiguous();
    Input("keys")
        .ParamType(REQUIRED)
        .DataType({ge::DT_INT64})
        .Format({ge::FORMAT_ND})
        .UnknownShapeFormat({ge::FORMAT_ND})
        .IgnoreContiguous();
    Output("tables_out")
        .ParamType(REQUIRED)
        .DataType({ge::DT_INT64})
        .Format({ge::FORMAT_ND})
        .UnknownShapeFormat({ge::FORMAT_ND});
    Attr("stateRows").AttrType(REQUIRED).Int();
    Attr("regionStride").AttrType(REQUIRED).Int();
    OpAICoreConfig config;
    config.DynamicCompileStaticFlag(true)
        .DynamicShapeSupportFlag(true)
        .DynamicRankSupportFlag(true)
        .NeedCheckSupportFlag(false)
        .ExtendCfgInfo("aclnnSupport.value", "support_aclnn")
        .ExtendCfgInfo("prebuildPattern.value", "Opaque");
    AICore().AddConfig("ascend910b", config).AddConfig("ascend910_93", config);
  }
};
OP_ADD(HisparseInvalidateSorted);
}  // namespace ops
