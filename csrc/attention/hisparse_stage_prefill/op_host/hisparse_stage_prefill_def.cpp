// SPDX-License-Identifier: Apache-2.0
#include "register/op_def_registry.h"

namespace ops {
class HisparseStagePrefill : public OpDef {
 public:
  explicit HisparseStagePrefill(const char* name) : OpDef(name) {
    Input("resident")
        .ParamType(REQUIRED)
        .DataType({ge::DT_INT8})
        .Format({ge::FORMAT_ND})
        .UnknownShapeFormat({ge::FORMAT_ND})
        .IgnoreContiguous();
    Input("host_ids")
        .ParamType(REQUIRED)
        .DataType({ge::DT_INT32})
        .Format({ge::FORMAT_ND})
        .UnknownShapeFormat({ge::FORMAT_ND})
        .IgnoreContiguous();
    Input("resident_ids")
        .ParamType(REQUIRED)
        .DataType({ge::DT_INT32})
        .Format({ge::FORMAT_ND})
        .UnknownShapeFormat({ge::FORMAT_ND})
        .IgnoreContiguous();
    Output("destination")
        .ParamType(REQUIRED)
        .DataType({ge::DT_INT8})
        .Format({ge::FORMAT_ND})
        .UnknownShapeFormat({ge::FORMAT_ND});
    Attr("hostAddress").AttrType(REQUIRED).Int();
    Attr("hostRows").AttrType(REQUIRED).Int();
    Attr("residentRows").AttrType(REQUIRED).Int();
    Attr("residentStride").AttrType(REQUIRED).Int();
    Attr("blockSize").AttrType(REQUIRED).Int();
    Attr("rowBytes").AttrType(REQUIRED).Int();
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
OP_ADD(HisparseStagePrefill);
}  // namespace ops
