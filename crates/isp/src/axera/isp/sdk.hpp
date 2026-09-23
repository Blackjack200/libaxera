#pragma once

// SDK interop for the ISP crate: the vendor struct behind every parameter
// block, field access to blocks, and the driver tables. Includes vendor
// headers.
//
//     axera::isp::BlcParam blc = *axera::isp::read<axera::isp::Module::blc>(isp);
//     axera::isp::sdk::fields(blc).nAutoMode = 0;
//     axera::isp::write(isp, blc);

#include <axera/isp/param.hpp>
#include <axera/isp/sensor.hpp>

#include <expected>
#include <memory>
#include <string>

#include <ax_isp_3a_api.h>
#include <ax_isp_api.h>
// ax_isp_3a_plus.h (V3.6.2) lacks the `extern "C"` guard its siblings have,
// so `AX_ISP_IQ_GetLscStatus` would otherwise be declared with C++ linkage
// and fail to link. It must be included here before anywhere else.
extern "C" {
#include <ax_isp_3a_plus.h>
}
#include <ax_isp_iq_api.h>
#include <ax_lens_af_struct.h>
#include <ax_lens_iris_struct.h>
#include <ax_sensor_struct.h>

namespace axera::isp::sdk {

/// The vendor struct of each module.
template <Module M>
struct SdkType;

#define AXERA_ISP_SDK_TYPE(module, vendor)                                                                           \
    template <>                                                                                                      \
    struct SdkType<Module::module> {                                                                                 \
        using type = vendor;                                                                                         \
    }

AXERA_ISP_SDK_TYPE(dpc, AX_ISP_IQ_DPC_PARAM_T);
AXERA_ISP_SDK_TYPE(blc, AX_ISP_IQ_BLC_PARAM_T);
AXERA_ISP_SDK_TYPE(gbl, AX_ISP_IQ_GBL_PARAM_T);
AXERA_ISP_SDK_TYPE(fpn, AX_ISP_IQ_FPN_PARAM_T);
AXERA_ISP_SDK_TYPE(dark_shading, AX_ISP_IQ_DS_PARAM_T);
AXERA_ISP_SDK_TYPE(hdr, AX_ISP_IQ_HDR_PARAM_T);
AXERA_ISP_SDK_TYPE(ainr, AX_ISP_IQ_AINR_PARAM_T);
AXERA_ISP_SDK_TYPE(aice, AX_ISP_IQ_AICE_PARAM_T);
AXERA_ISP_SDK_TYPE(raw3dnr, AX_ISP_IQ_RAW3DNR_PARAM_T);
AXERA_ISP_SDK_TYPE(depwl, AX_ISP_IQ_DEPWL_PARAM_T);
AXERA_ISP_SDK_TYPE(lsc, AX_ISP_IQ_LSC_PARAM_T);
AXERA_ISP_SDK_TYPE(wb_gain, AX_ISP_IQ_WB_GAIN_PARAM_T);
AXERA_ISP_SDK_TYPE(rltm, AX_ISP_IQ_RLTM_PARAM_T);
AXERA_ISP_SDK_TYPE(depurple, AX_ISP_IQ_DEPURPLE_PARAM_T);
AXERA_ISP_SDK_TYPE(demosaic, AX_ISP_IQ_DEMOSAIC_PARAM_T);
AXERA_ISP_SDK_TYPE(gic, AX_ISP_IQ_GIC_PARAM_T);
AXERA_ISP_SDK_TYPE(cc, AX_ISP_IQ_CC_PARAM_T);
AXERA_ISP_SDK_TYPE(lut3d, AX_ISP_IQ_3DLUT_PARAM_T);
AXERA_ISP_SDK_TYPE(gamma, AX_ISP_IQ_GAMMA_PARAM_T);
AXERA_ISP_SDK_TYPE(dehaze, AX_ISP_IQ_DEHAZE_PARAM_T);
AXERA_ISP_SDK_TYPE(csc, AX_ISP_IQ_CSC_PARAM_T);
AXERA_ISP_SDK_TYPE(ca, AX_ISP_IQ_CA_PARAM_T);
AXERA_ISP_SDK_TYPE(sharpen, AX_ISP_IQ_SHARPEN_PARAM_T);
AXERA_ISP_SDK_TYPE(ynr, AX_ISP_IQ_YNR_PARAM_T);
AXERA_ISP_SDK_TYPE(aynr, AX_ISP_IQ_AYNR_PARAM_T);
AXERA_ISP_SDK_TYPE(ycrt, AX_ISP_IQ_YCRT_PARAM_T);
AXERA_ISP_SDK_TYPE(cnr, AX_ISP_IQ_CNR_PARAM_T);
AXERA_ISP_SDK_TYPE(acnr, AX_ISP_IQ_ACNR_PARAM_T);
AXERA_ISP_SDK_TYPE(ccmp, AX_ISP_IQ_CCMP_PARAM_T);
AXERA_ISP_SDK_TYPE(scm, AX_ISP_IQ_SCM_PARAM_T);
AXERA_ISP_SDK_TYPE(ycproc, AX_ISP_IQ_YCPROC_PARAM_T);
AXERA_ISP_SDK_TYPE(mde, AX_ISP_IQ_MDE_PARAM_T);
AXERA_ISP_SDK_TYPE(ldc, AX_ISP_IQ_LDC_PARAM_T);
AXERA_ISP_SDK_TYPE(dis, AX_ISP_IQ_DIS_PARAM_T);
AXERA_ISP_SDK_TYPE(me, AX_ISP_IQ_ME_PARAM_T);
AXERA_ISP_SDK_TYPE(scene, AX_ISP_IQ_SCENE_PARAM_T);
AXERA_ISP_SDK_TYPE(ae_stat_config, AX_ISP_IQ_AE_STAT_PARAM_T);
AXERA_ISP_SDK_TYPE(awb0_stat_config, AX_ISP_IQ_AWB_STAT_PARAM_T);
AXERA_ISP_SDK_TYPE(awb1_stat_config, AX_ISP_IQ_AWB_STAT_PARAM_T);
AXERA_ISP_SDK_TYPE(af0_stat_config, AX_ISP_IQ_AF_STAT_PARAM_T);
AXERA_ISP_SDK_TYPE(af1_stat_config, AX_ISP_IQ_AF_STAT_PARAM_T);
AXERA_ISP_SDK_TYPE(af_iir_refs, AX_ISP_IQ_AF_IIR_REF_LIST_T);
AXERA_ISP_SDK_TYPE(ae, AX_ISP_IQ_AE_PARAM_T);
AXERA_ISP_SDK_TYPE(awb, AX_ISP_IQ_AWB_PARAM_T);
AXERA_ISP_SDK_TYPE(caf, AX_ISP_IQ_CAF_PARAM_T);
AXERA_ISP_SDK_TYPE(ainr_capability, AX_ISP_IQ_AINR_CAP_TABLE_T);
AXERA_ISP_SDK_TYPE(aice_capability, AX_ISP_IQ_AICE_CAP_TABLE_T);
AXERA_ISP_SDK_TYPE(ae_status, AX_ISP_IQ_AE_STATUS_T);
AXERA_ISP_SDK_TYPE(awb_status, AX_ISP_IQ_AWB_STATUS_T);
AXERA_ISP_SDK_TYPE(ae_hw_limit, AX_ISP_IQ_EXP_HW_LIMIT_T);
AXERA_ISP_SDK_TYPE(lsc_table, AX_ISP_LSC_TABLE_T);
AXERA_ISP_SDK_TYPE(ae_statistics, AX_ISP_AE_STAT_INFO_T);
AXERA_ISP_SDK_TYPE(awb0_statistics, AX_ISP_AWB_STAT_INFO_T);
AXERA_ISP_SDK_TYPE(awb1_statistics, AX_ISP_AWB_STAT_INFO_T);
AXERA_ISP_SDK_TYPE(af0_statistics, AX_ISP_AF_STAT_INFO_T);
AXERA_ISP_SDK_TYPE(af1_statistics, AX_ISP_AF_STAT_INFO_T);
AXERA_ISP_SDK_TYPE(dehaze_statistics, AX_ISP_DEHAZE_STAT_INFO_T);
AXERA_ISP_SDK_TYPE(af_scan_info, AX_ISP_CAF_SCAN_FV_INFO);
AXERA_ISP_SDK_TYPE(fpn_calibration, AX_ISP_IQ_FPN_CALIBRATE_ATTR_T);
AXERA_ISP_SDK_TYPE(lux_k_calibration, AX_ISP_IQ_LUX_K_CALIB_INPUT_T);
AXERA_ISP_SDK_TYPE(noise_level_calibration, AX_ISP_IQ_NOISE_LEVEL_CALIB_INPUT_T);
AXERA_ISP_SDK_TYPE(flicker_params, AX_AE_AFD_PARAMS_T);

#undef AXERA_ISP_SDK_TYPE

template <Module M>
using sdk_type_t = typename SdkType<M>::type;

/// The vendor struct inside a block. The block's storage is exactly
/// `sizeof(sdk_type_t<M>)` bytes, allocated with `operator new` (suitably
/// aligned for any vendor struct).
template <Module M>
[[nodiscard]] sdk_type_t<M>& fields(Param<M>& p) noexcept {
    return *static_cast<sdk_type_t<M>*>(static_cast<void*>(ParamAccess::bytes(p).data()));
}

template <Module M>
[[nodiscard]] const sdk_type_t<M>& fields(const Param<M>& p) noexcept {
    return *static_cast<const sdk_type_t<M>*>(static_cast<const void*>(ParamAccess::bytes(p).data()));
}

template <Module M>
[[nodiscard]] const sdk_type_t<M>& fields(const View<M>& v) noexcept {
    return *static_cast<const sdk_type_t<M>*>(static_cast<const void*>(ParamAccess::bytes(v).data()));
}

/// A view on a vendor struct the SDK owns for the duration of a callback.
template <Module M>
[[nodiscard]] View<M> view(const sdk_type_t<M>& s) noexcept {
    return ParamAccess::view<M>(std::as_bytes(std::span{&s, 1}));
}

[[nodiscard]] AX_SNS_ATTR_T to_sdk(const SensorMode& mode) noexcept;
[[nodiscard]] std::expected<SensorMode, std::string> from_sdk(const AX_SNS_ATTR_T& attr);

/// Driver tables (inside the loaded libraries).
[[nodiscard]] AX_SENSOR_REGISTER_FUNC_T* table(const SensorDriver& driver) noexcept;
[[nodiscard]] AX_LENS_AF_FUNCS_T* table(const AfLensDriver& driver) noexcept;
[[nodiscard]] AX_LENS_ACTUATOR_IRIS_FUNC_T* table(const IrisDriver& driver) noexcept;

[[nodiscard]] std::shared_ptr<const void> keepalive(const SensorDriver& driver) noexcept;
[[nodiscard]] std::shared_ptr<const void> keepalive(const AfLensDriver& driver) noexcept;
[[nodiscard]] std::shared_ptr<const void> keepalive(const IrisDriver& driver) noexcept;
[[nodiscard]] std::shared_ptr<const void> keepalive(const Sensor& sensor) noexcept;

} // namespace axera::isp::sdk
