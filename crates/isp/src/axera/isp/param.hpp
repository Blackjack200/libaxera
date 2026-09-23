#pragma once

// Parameter blocks of the ISP: IQ modules, statistics configurations,
// 3A library parameters, statistics and status records.
//
// The vendor structs behind them run to thousands of fields (2.5k header
// lines for IQ alone), versioned with the firmware. Rather than mirror them
// by hand, each block is one type, `Param<Module::x>`, holding the SDK
// struct by value (value-initialized, deep-copied, compared bytewise). The
// few fields every module shares are typed accessors, enabled only for
// modules that have them; the rest is reached through
// `axera/isp/sdk.hpp`, which maps each module to its vendor struct.
//
// Which blocks the ISP reads, writes, or only accepts as input is part of
// the module's static description, so `read`/`write` (iq.hpp) reject the
// wrong direction at compile time.

#include <cstddef>
#include <cstdint>
#include <span>
#include <string_view>
#include <vector>

namespace axera::isp {

enum class Module : std::uint8_t {
    // IQ modules (AX_ISP_IQ_Get/Set<X>Param)
    dpc,
    blc,
    gbl,
    fpn,
    dark_shading,
    hdr,
    ainr,
    aice,
    raw3dnr,
    depwl,
    lsc,
    wb_gain,
    rltm,
    depurple,
    demosaic,
    gic,
    cc,
    lut3d,
    gamma,
    dehaze,
    csc,
    ca,
    sharpen,
    ynr,
    aynr,
    ycrt,
    cnr,
    acnr,
    ccmp,
    scm,
    ycproc,
    mde,
    ldc,
    dis,
    me,
    scene,
    // statistics configuration
    ae_stat_config,
    awb0_stat_config,
    awb1_stat_config,
    af0_stat_config,
    af1_stat_config,
    af_iir_refs,
    // 3A library parameters
    ae,
    awb,
    caf,
    // read-only records
    ainr_capability,
    aice_capability,
    ae_status,
    awb_status,
    ae_hw_limit,
    lsc_table,
    ae_statistics,
    awb0_statistics,
    awb1_statistics,
    af0_statistics,
    af1_statistics,
    dehaze_statistics,
    af_scan_info,
    // inputs handed to one-shot calls
    fpn_calibration,
    lux_k_calibration,
    noise_level_calibration,
    flicker_params,
};

inline constexpr std::size_t module_count = static_cast<std::size_t>(Module::flicker_params) + 1;

/// What the SDK does with a block, and which shared fields it has.
struct ModuleTraits {
    std::string_view name;   // the vendor struct
    bool readable;           // has a Get
    bool writable;           // has a Set
    bool has_enable;         // leading module enable flag
    bool has_tuning_mode;    // nAutoMode
    bool has_sequence;       // statistics: nSeqNum
};

[[nodiscard]] constexpr ModuleTraits traits(Module m) noexcept {
    constexpr bool R = true;
    constexpr bool W = true;
    constexpr bool _ = false;
    switch (m) {
    case Module::dpc: return {"AX_ISP_IQ_DPC_PARAM_T", R, W, true, true, _};
    case Module::blc: return {"AX_ISP_IQ_BLC_PARAM_T", R, W, true, true, _};
    case Module::gbl: return {"AX_ISP_IQ_GBL_PARAM_T", R, W, true, _, _};
    case Module::fpn: return {"AX_ISP_IQ_FPN_PARAM_T", R, W, true, true, _};
    case Module::dark_shading: return {"AX_ISP_IQ_DS_PARAM_T", R, W, _, true, _};
    case Module::hdr: return {"AX_ISP_IQ_HDR_PARAM_T", R, W, true, true, _};
    case Module::ainr: return {"AX_ISP_IQ_AINR_PARAM_T", R, W, true, true, _};
    case Module::aice: return {"AX_ISP_IQ_AICE_PARAM_T", R, W, true, true, _};
    case Module::raw3dnr: return {"AX_ISP_IQ_RAW3DNR_PARAM_T", R, W, true, true, _};
    case Module::depwl: return {"AX_ISP_IQ_DEPWL_PARAM_T", R, W, true, _, _};
    case Module::lsc: return {"AX_ISP_IQ_LSC_PARAM_T", R, W, true, true, _};
    case Module::wb_gain: return {"AX_ISP_IQ_WB_GAIN_PARAM_T", R, W, true, _, _};
    case Module::rltm: return {"AX_ISP_IQ_RLTM_PARAM_T", R, W, true, true, _};
    case Module::depurple: return {"AX_ISP_IQ_DEPURPLE_PARAM_T", R, W, true, true, _};
    case Module::demosaic: return {"AX_ISP_IQ_DEMOSAIC_PARAM_T", R, W, true, true, _};
    case Module::gic: return {"AX_ISP_IQ_GIC_PARAM_T", R, W, true, true, _};
    case Module::cc: return {"AX_ISP_IQ_CC_PARAM_T", R, W, true, true, _};
    case Module::lut3d: return {"AX_ISP_IQ_3DLUT_PARAM_T", R, W, true, true, _};
    case Module::gamma: return {"AX_ISP_IQ_GAMMA_PARAM_T", R, W, true, true, _};
    case Module::dehaze: return {"AX_ISP_IQ_DEHAZE_PARAM_T", R, W, true, true, _};
    case Module::csc: return {"AX_ISP_IQ_CSC_PARAM_T", R, W, _, _, _};
    case Module::ca: return {"AX_ISP_IQ_CA_PARAM_T", R, W, true, true, _};
    case Module::sharpen: return {"AX_ISP_IQ_SHARPEN_PARAM_T", R, W, true, true, _};
    case Module::ynr: return {"AX_ISP_IQ_YNR_PARAM_T", R, W, true, true, _};
    case Module::aynr: return {"AX_ISP_IQ_AYNR_PARAM_T", R, W, _, true, _};
    case Module::ycrt: return {"AX_ISP_IQ_YCRT_PARAM_T", R, W, true, _, _};
    case Module::cnr: return {"AX_ISP_IQ_CNR_PARAM_T", R, W, true, true, _};
    case Module::acnr: return {"AX_ISP_IQ_ACNR_PARAM_T", R, W, _, true, _};
    case Module::ccmp: return {"AX_ISP_IQ_CCMP_PARAM_T", R, W, true, true, _};
    case Module::scm: return {"AX_ISP_IQ_SCM_PARAM_T", R, W, true, true, _};
    case Module::ycproc: return {"AX_ISP_IQ_YCPROC_PARAM_T", R, W, true, _, _};
    case Module::mde: return {"AX_ISP_IQ_MDE_PARAM_T", R, W, _, true, _};
    case Module::ldc: return {"AX_ISP_IQ_LDC_PARAM_T", R, W, true, _, _};
    case Module::dis: return {"AX_ISP_IQ_DIS_PARAM_T", R, W, true, _, _};
    case Module::me: return {"AX_ISP_IQ_ME_PARAM_T", R, W, _, true, _};
    case Module::scene: return {"AX_ISP_IQ_SCENE_PARAM_T", R, W, _, true, _};
    case Module::ae_stat_config: return {"AX_ISP_IQ_AE_STAT_PARAM_T", R, W, _, _, _};
    case Module::awb0_stat_config: return {"AX_ISP_IQ_AWB_STAT_PARAM_T", R, W, true, _, _};
    case Module::awb1_stat_config: return {"AX_ISP_IQ_AWB_STAT_PARAM_T", R, W, true, _, _};
    case Module::af0_stat_config: return {"AX_ISP_IQ_AF_STAT_PARAM_T", R, W, true, _, _};
    case Module::af1_stat_config: return {"AX_ISP_IQ_AF_STAT_PARAM_T", R, W, true, _, _};
    case Module::af_iir_refs: return {"AX_ISP_IQ_AF_IIR_REF_LIST_T", R, W, _, _, _};
    case Module::ae: return {"AX_ISP_IQ_AE_PARAM_T", R, W, true, _, _};
    case Module::awb: return {"AX_ISP_IQ_AWB_PARAM_T", R, W, true, _, _};
    case Module::caf: return {"AX_ISP_IQ_CAF_PARAM_T", R, W, _, _, _};
    case Module::ainr_capability: return {"AX_ISP_IQ_AINR_CAP_TABLE_T", R, _, _, _, _};
    case Module::aice_capability: return {"AX_ISP_IQ_AICE_CAP_TABLE_T", R, _, _, _, _};
    case Module::ae_status: return {"AX_ISP_IQ_AE_STATUS_T", R, _, _, _, _};
    case Module::awb_status: return {"AX_ISP_IQ_AWB_STATUS_T", R, _, _, _, _};
    case Module::ae_hw_limit: return {"AX_ISP_IQ_EXP_HW_LIMIT_T", R, _, _, _, _};
    case Module::lsc_table: return {"AX_ISP_LSC_TABLE_T", R, _, _, _, _};
    case Module::ae_statistics: return {"AX_ISP_AE_STAT_INFO_T", R, _, _, _, true};
    case Module::awb0_statistics: return {"AX_ISP_AWB_STAT_INFO_T", R, _, _, _, true};
    case Module::awb1_statistics: return {"AX_ISP_AWB_STAT_INFO_T", R, _, _, _, true};
    case Module::af0_statistics: return {"AX_ISP_AF_STAT_INFO_T", R, _, _, _, true};
    case Module::af1_statistics: return {"AX_ISP_AF_STAT_INFO_T", R, _, _, _, true};
    case Module::dehaze_statistics: return {"AX_ISP_DEHAZE_STAT_INFO_T", R, _, _, _, true};
    case Module::af_scan_info: return {"AX_ISP_CAF_SCAN_FV_INFO", R, _, _, _, _};
    case Module::fpn_calibration: return {"AX_ISP_IQ_FPN_CALIBRATE_ATTR_T", _, _, _, _, _};
    case Module::lux_k_calibration: return {"AX_ISP_IQ_LUX_K_CALIB_INPUT_T", _, _, _, _, _};
    case Module::noise_level_calibration: return {"AX_ISP_IQ_NOISE_LEVEL_CALIB_INPUT_T", _, _, _, _, _};
    case Module::flicker_params: return {"AX_AE_AFD_PARAMS_T", _, _, _, _, _};
    }
    return {"?", _, _, _, _, _};
}

/// `nAutoMode`: parameters from the manual set or interpolated from the
/// auto tables.
enum class TuningMode : std::uint8_t { manual = 0, automatic = 1 };

namespace detail {

// Implemented against the vendor structs (param.cpp).
[[nodiscard]] std::size_t size_of(Module m) noexcept;
[[nodiscard]] bool enabled(Module m, std::span<const std::byte> bytes) noexcept;
void set_enabled(Module m, std::span<std::byte> bytes, bool on) noexcept;
[[nodiscard]] TuningMode tuning_mode(Module m, std::span<const std::byte> bytes) noexcept;
void set_tuning_mode(Module m, std::span<std::byte> bytes, TuningMode mode) noexcept;
[[nodiscard]] std::uint64_t sequence(Module m, std::span<const std::byte> bytes) noexcept;

} // namespace detail

class ParamAccess;

/// One parameter block (`traits(M).name`), by value.
template <Module M>
class Param {
public:
    /// All fields zero (the SDK's `= {0}`).
    Param() : bytes_(detail::size_of(M)) {}

    Param(const Param&)            = default;
    Param& operator=(const Param&) = default;
    Param(Param&&) noexcept        = default;
    Param& operator=(Param&&)      = default;
    ~Param()                       = default;

    [[nodiscard]] bool enabled() const noexcept
        requires(traits(M).has_enable)
    {
        return detail::enabled(M, bytes_);
    }
    void set_enabled(bool on) noexcept
        requires(traits(M).has_enable)
    {
        detail::set_enabled(M, bytes_, on);
    }

    [[nodiscard]] TuningMode tuning_mode() const noexcept
        requires(traits(M).has_tuning_mode)
    {
        return detail::tuning_mode(M, bytes_);
    }
    void set_tuning_mode(TuningMode mode) noexcept
        requires(traits(M).has_tuning_mode)
    {
        detail::set_tuning_mode(M, bytes_, mode);
    }

    /// Frame sequence number of a statistics record.
    [[nodiscard]] std::uint64_t sequence() const noexcept
        requires(traits(M).has_sequence)
    {
        return detail::sequence(M, bytes_);
    }

    /// Bytewise: two blocks are equal when the SDK would see the same struct.
    friend bool operator==(const Param&, const Param&) = default;

private:
    friend class ParamAccess;

    std::vector<std::byte> bytes_;
};

/// A block owned by the SDK for the duration of a callback. Copy it into a
/// `Param` to keep it.
template <Module M>
class View {
public:
    [[nodiscard]] Param<M> copy() const;

    [[nodiscard]] std::uint64_t sequence() const noexcept
        requires(traits(M).has_sequence)
    {
        return detail::sequence(M, bytes_);
    }

private:
    friend class ParamAccess;

    explicit View(std::span<const std::byte> bytes) noexcept : bytes_{bytes} {}

    std::span<const std::byte> bytes_;
};

/// Raw storage access for the interop layer (`axera/isp/sdk.hpp`).
class ParamAccess {
public:
    template <Module M>
    [[nodiscard]] static std::span<std::byte> bytes(Param<M>& p) noexcept {
        return p.bytes_;
    }
    template <Module M>
    [[nodiscard]] static std::span<const std::byte> bytes(const Param<M>& p) noexcept {
        return p.bytes_;
    }
    template <Module M>
    [[nodiscard]] static std::span<const std::byte> bytes(const View<M>& v) noexcept {
        return v.bytes_;
    }
    template <Module M>
    [[nodiscard]] static View<M> view(std::span<const std::byte> bytes) noexcept {
        return View<M>{bytes};
    }
};

template <Module M>
Param<M> View<M>::copy() const {
    Param<M> p;
    std::span<std::byte> out = ParamAccess::bytes(p);
    for (std::size_t i = 0; i < out.size() && i < bytes_.size(); ++i) {
        out[i] = bytes_[i];
    }
    return p;
}

// Named blocks, for readability at use sites.
using DpcParam         = Param<Module::dpc>;
using BlcParam         = Param<Module::blc>;
using GblParam         = Param<Module::gbl>;
using FpnParam         = Param<Module::fpn>;
using DarkShadingParam = Param<Module::dark_shading>;
using HdrParam         = Param<Module::hdr>;
using AinrParam        = Param<Module::ainr>;
using AiceParam        = Param<Module::aice>;
using Raw3dnrParam     = Param<Module::raw3dnr>;
using DepwlParam       = Param<Module::depwl>;
using LscParam         = Param<Module::lsc>;
using WbGainParam      = Param<Module::wb_gain>;
using RltmParam        = Param<Module::rltm>;
using DepurpleParam    = Param<Module::depurple>;
using DemosaicParam    = Param<Module::demosaic>;
using GicParam         = Param<Module::gic>;
using CcParam          = Param<Module::cc>;
using Lut3dParam       = Param<Module::lut3d>;
using GammaParam       = Param<Module::gamma>;
using DehazeParam      = Param<Module::dehaze>;
using CscParam         = Param<Module::csc>;
using CaParam          = Param<Module::ca>;
using SharpenParam     = Param<Module::sharpen>;
using YnrParam         = Param<Module::ynr>;
using AynrParam        = Param<Module::aynr>;
using YcrtParam        = Param<Module::ycrt>;
using CnrParam         = Param<Module::cnr>;
using AcnrParam        = Param<Module::acnr>;
using CcmpParam        = Param<Module::ccmp>;
using ScmParam         = Param<Module::scm>;
using YcprocParam      = Param<Module::ycproc>;
using MdeParam         = Param<Module::mde>;
using LdcParam         = Param<Module::ldc>;
using DisParam         = Param<Module::dis>;
using MeParam          = Param<Module::me>;
using SceneParam       = Param<Module::scene>;
using AeParam          = Param<Module::ae>;
using AwbParam         = Param<Module::awb>;
using CafParam         = Param<Module::caf>;
using AeStatistics     = Param<Module::ae_statistics>;
using AeStatisticsView = View<Module::ae_statistics>;
using AwbStatisticsView = View<Module::awb0_statistics>;

} // namespace axera::isp
