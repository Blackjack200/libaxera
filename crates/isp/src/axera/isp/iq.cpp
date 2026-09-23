#include <axera/isp/iq.hpp>
#include <axera/isp/isp.hpp>
#include <axera/isp/param.hpp>
#include <axera/isp/sdk.hpp>
#include <axera/sys/status.hpp>
#include <axera/vin/sdk.hpp>
#include <axera/vin/types.hpp>
#include <axera/vin/vin.hpp>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <format>
#include <memory>
#include <mutex>
#include <span>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

#include <ax_isp_3a_api.h>
#include <ax_isp_api.h>
#include <ax_isp_iq_api.h>

namespace axera::isp {

namespace {

/// The SDK accessors of each module.
template <Module M>
struct Io {};

#define AXERA_ISP_RW(module, Name)                                                                                  \
    template <>                                                                                                     \
    struct Io<Module::module> {                                                                                     \
        static constexpr auto get                 = &AX_ISP_IQ_Get##Name;                                           \
        static constexpr std::string_view get_name = "AX_ISP_IQ_Get" #Name;                                        \
        static constexpr auto set                 = &AX_ISP_IQ_Set##Name;                                           \
        static constexpr std::string_view set_name = "AX_ISP_IQ_Set" #Name;                                         \
    }
#define AXERA_ISP_RO(module, function)                                                                              \
    template <>                                                                                                     \
    struct Io<Module::module> {                                                                                     \
        static constexpr auto get                 = &function;                                                      \
        static constexpr std::string_view get_name = #function;                                                     \
    }

AXERA_ISP_RW(dpc, DpcParam);
AXERA_ISP_RW(blc, BlcParam);
AXERA_ISP_RW(gbl, GblParam);
AXERA_ISP_RW(fpn, FpnParam);
AXERA_ISP_RW(dark_shading, DarkShadingParam);
AXERA_ISP_RW(hdr, HdrParam);
AXERA_ISP_RW(ainr, AinrParam);
AXERA_ISP_RW(aice, AiceParam);
AXERA_ISP_RW(raw3dnr, Raw3dnrParam);
AXERA_ISP_RW(depwl, DePwlParam);
AXERA_ISP_RW(lsc, LscParam);
AXERA_ISP_RW(wb_gain, WbGainParam);
AXERA_ISP_RW(rltm, RltmParam);
AXERA_ISP_RW(depurple, DepurpleParam);
AXERA_ISP_RW(demosaic, DemosaicParam);
AXERA_ISP_RW(gic, GicParam);
AXERA_ISP_RW(cc, CcParam);
AXERA_ISP_RW(lut3d, 3DlutParam);
AXERA_ISP_RW(gamma, GammaParam);
AXERA_ISP_RW(dehaze, DehazeParam);
AXERA_ISP_RW(csc, CscParam);
AXERA_ISP_RW(ca, CaParam);
AXERA_ISP_RW(sharpen, ShpParam);
AXERA_ISP_RW(ynr, YnrParam);
AXERA_ISP_RW(aynr, AYnrParam);
AXERA_ISP_RW(ycrt, YcrtParam);
AXERA_ISP_RW(cnr, CnrParam);
AXERA_ISP_RW(acnr, ACnrParam);
AXERA_ISP_RW(ccmp, CcmpParam);
AXERA_ISP_RW(scm, ScmParam);
AXERA_ISP_RW(ycproc, YcprocParam);
AXERA_ISP_RW(mde, MdeParam);
AXERA_ISP_RW(ldc, LdcParam);
AXERA_ISP_RW(dis, DisParam);
AXERA_ISP_RW(me, MeParam);
AXERA_ISP_RW(scene, SceneParam);
AXERA_ISP_RW(ae_stat_config, AeStatParam);
AXERA_ISP_RW(awb0_stat_config, Awb0StatParam);
AXERA_ISP_RW(awb1_stat_config, Awb1StatParam);
AXERA_ISP_RW(af0_stat_config, Af0StatParam);
AXERA_ISP_RW(af1_stat_config, Af1StatParam);
AXERA_ISP_RW(af_iir_refs, AfIirRefList);
AXERA_ISP_RW(ae, AeParam);
AXERA_ISP_RW(awb, AwbParam);
AXERA_ISP_RW(caf, CafParam);
AXERA_ISP_RO(ainr_capability, AX_ISP_IQ_GetAinrCapability);
AXERA_ISP_RO(aice_capability, AX_ISP_IQ_GetAiceCapability);
AXERA_ISP_RO(ae_status, AX_ISP_IQ_GetAeStatus);
AXERA_ISP_RO(awb_status, AX_ISP_IQ_GetAwbStatus);
AXERA_ISP_RO(ae_hw_limit, AX_ISP_IQ_GetAeHwLimit);
AXERA_ISP_RO(lsc_table, AX_ISP_IQ_GetLscStatus);
AXERA_ISP_RO(ae_statistics, AX_ISP_IQ_GetAeStatistics);
AXERA_ISP_RO(awb0_statistics, AX_ISP_IQ_GetAwb0Statistics);
AXERA_ISP_RO(awb1_statistics, AX_ISP_IQ_GetAwb1Statistics);
AXERA_ISP_RO(af0_statistics, AX_ISP_IQ_GetAf0Statistics);
AXERA_ISP_RO(af1_statistics, AX_ISP_IQ_GetAf1Statistics);
AXERA_ISP_RO(dehaze_statistics, AX_ISP_IQ_GetDehazeStatistics);
AXERA_ISP_RO(af_scan_info, AX_ISP_ALG_AfGetScanInfo);

#undef AXERA_ISP_RW
#undef AXERA_ISP_RO

template <Module M>
concept Gettable = requires { Io<M>::get; };
template <Module M>
concept Settable = requires { Io<M>::set; };

template <std::size_t... I>
consteval bool io_matches(std::index_sequence<I...>) {
    return ((traits(static_cast<Module>(I)).readable == Gettable<static_cast<Module>(I)> &&
             traits(static_cast<Module>(I)).writable == Settable<static_cast<Module>(I)>) &&
            ...);
}
static_assert(io_matches(std::make_index_sequence<module_count>{}));

template <class F, std::size_t... I>
std::expected<void, std::string> dispatch_impl(Module m, F&& f, std::index_sequence<I...>) {
    std::expected<void, std::string> result = std::unexpected(std::string{"unknown ISP module"});
    (void)((static_cast<std::size_t>(m) == I
                ? (result = f(std::integral_constant<Module, static_cast<Module>(I)>{}), true)
                : false) ||
           ...);
    return result;
}

template <class F>
std::expected<void, std::string> dispatch(Module m, F&& f) {
    return dispatch_impl(m, std::forward<F>(f), std::make_index_sequence<module_count>{});
}

[[nodiscard]] std::uint8_t pipe_of(const IspPipe& isp) noexcept { return isp.id().value(); }

template <class T>
[[nodiscard]] std::expected<T, std::string> fail(std::string message) {
    return std::unexpected(std::move(message));
}

} // namespace

namespace detail {

std::expected<void, std::string> read(const IspPipe& isp, Module m, std::span<std::byte> out) {
    return dispatch(m, [&]<Module M>(std::integral_constant<Module, M>) -> std::expected<void, std::string> {
        if constexpr (Gettable<M>) {
            if (out.size() != sizeof(sdk::sdk_type_t<M>)) {
                return std::unexpected(std::format("{}: block of {} bytes", Io<M>::get_name, out.size()));
            }
            auto* s = static_cast<sdk::sdk_type_t<M>*>(static_cast<void*>(out.data()));
            return check_status(Io<M>::get_name, Io<M>::get(pipe_of(isp), s));
        } else {
            return std::unexpected(std::format("{} cannot be read", traits(M).name));
        }
    });
}

std::expected<void, std::string> write(const IspPipe& isp, Module m, std::span<const std::byte> in) {
    return dispatch(m, [&]<Module M>(std::integral_constant<Module, M>) -> std::expected<void, std::string> {
        if constexpr (Settable<M>) {
            if (in.size() != sizeof(sdk::sdk_type_t<M>)) {
                return std::unexpected(std::format("{}: block of {} bytes", Io<M>::set_name, in.size()));
            }
            // The setters take non-const pointers they do not write through;
            // hand them a copy.
            auto copy = std::make_unique<sdk::sdk_type_t<M>>(
                *static_cast<const sdk::sdk_type_t<M>*>(static_cast<const void*>(in.data())));
            return check_status(Io<M>::set_name, Io<M>::set(pipe_of(isp), copy.get()));
        } else {
            return std::unexpected(std::format("{} cannot be written", traits(M).name));
        }
    });
}

} // namespace detail

// --- IQ extras ----------------------------------------------------------------------------

std::expected<void, std::string> set_drc(const IspPipe& isp, bool enabled) {
    return check_status("AX_ISP_IQ_SetDrcEnable", AX_ISP_IQ_SetDrcEnable(pipe_of(isp), enabled ? AX_TRUE : AX_FALSE));
}

std::expected<bool, std::string> drc(const IspPipe& isp) {
    AX_BOOL on = AX_FALSE;
    if (auto ok = check_status("AX_ISP_IQ_GetDrcEnable", AX_ISP_IQ_GetDrcEnable(pipe_of(isp), &on)); !ok) {
        return std::unexpected(std::move(ok).error());
    }
    return on == AX_TRUE;
}

namespace {

template <class Level>
[[nodiscard]] Level encode_level(const AiLevel& level) noexcept {
    Level l{};
    l.nMode = std::to_underlying(level.mode);
    if constexpr (requires { l.nSpatialNrLevel; }) {
        l.nSpatialNrLevel = level.spatial;
    } else {
        l.nSpatialCeLevel = level.spatial;
    }
    l.nTemporalNrLevel = level.temporal;
    return l;
}

template <class Level>
[[nodiscard]] std::expected<AiLevel, std::string> decode_level(std::string_view call, const Level& l) {
    if (l.nMode > 1) {
        return fail<AiLevel>(std::format("{}: level mode {}", call, l.nMode));
    }
    AiLevel level{.mode = static_cast<LevelMode>(l.nMode), .spatial = 0, .temporal = l.nTemporalNrLevel};
    if constexpr (requires { l.nSpatialNrLevel; }) {
        level.spatial = l.nSpatialNrLevel;
    } else {
        level.spatial = l.nSpatialCeLevel;
    }
    return level;
}

} // namespace

std::expected<void, std::string> set_ainr_level(const IspPipe& isp, const AiLevel& level) {
    auto l = encode_level<AX_ISP_IQ_AINR_LEVEL_T>(level);
    return check_status("AX_ISP_IQ_SetAinrLevel", AX_ISP_IQ_SetAinrLevel(pipe_of(isp), &l));
}

std::expected<AiLevel, std::string> ainr_level(const IspPipe& isp) {
    AX_ISP_IQ_AINR_LEVEL_T l{};
    if (auto ok = check_status("AX_ISP_IQ_GetAinrLevel", AX_ISP_IQ_GetAinrLevel(pipe_of(isp), &l)); !ok) {
        return std::unexpected(std::move(ok).error());
    }
    return decode_level("AX_ISP_IQ_GetAinrLevel", l);
}

std::expected<void, std::string> set_aice_level(const IspPipe& isp, const AiLevel& level) {
    auto l = encode_level<AX_ISP_IQ_AICE_LEVEL_T>(level);
    return check_status("AX_ISP_IQ_SetAiceLevel", AX_ISP_IQ_SetAiceLevel(pipe_of(isp), &l));
}

std::expected<AiLevel, std::string> aice_level(const IspPipe& isp) {
    AX_ISP_IQ_AICE_LEVEL_T l{};
    if (auto ok = check_status("AX_ISP_IQ_GetAiceLevel", AX_ISP_IQ_GetAiceLevel(pipe_of(isp), &l)); !ok) {
        return std::unexpected(std::move(ok).error());
    }
    return decode_level("AX_ISP_IQ_GetAiceLevel", l);
}

std::expected<void, std::string>
    calibrate_fpn(const IspPipe& isp, const Param<Module::fpn_calibration>& calibration) {
    auto copy = calibration;
    return check_status("AX_ISP_IQ_SetFpnCalibrate", AX_ISP_IQ_SetFpnCalibrate(pipe_of(isp), &sdk::fields(copy)));
}

std::expected<std::vector<std::uint8_t>, std::string>
    dis_frame_weights(const IspPipe& isp, std::uint8_t delay_frames, std::uint8_t history_frames) {
    AX_ISP_IQ_DIS_GET_WEIGHTS_PARAM_T p{delay_frames, history_frames};
    std::array<AX_U8, AX_ISP_DIS_FRAME_POS_WEIGHTS_MAX_NUM> weights{};
    if (auto ok = check_status("AX_ISP_IQ_GetFrameWeights", AX_ISP_IQ_GetFrameWeights(pipe_of(isp), &p, weights.data()));
        !ok) {
        return std::unexpected(std::move(ok).error());
    }
    return std::vector<std::uint8_t>{weights.begin(), weights.end()};
}

template <Module M>
    requires(M == Module::af0_statistics || M == Module::af1_statistics)
std::expected<FocusGrid, std::string>
    focus_values(const IspPipe& isp, const Param<M>& statistics, const FocusConversion& how) {
    auto copy = std::make_unique<AX_ISP_AF_STAT_INFO_T>(sdk::fields(statistics));
    AX_ISP_AF_STAT_INFO_IN_T in{};
    in.nType       = how.luma_suppressed ? 1U : 0U;
    in.fCoeff      = how.coefficient;
    in.nMaxValueV  = how.max_v;
    in.nMaxValueH1 = how.max_h1;
    in.nMaxValueH2 = how.max_h2;
    in.pStat       = copy.get();
    auto out       = std::make_unique<AX_ISP_AF_STAT_INFO_OUT_T>();
    if (auto ok = check_status("AX_ISP_IQ_FocusValueConvert", AX_ISP_IQ_FocusValueConvert(pipe_of(isp), &in, out.get()));
        !ok) {
        return std::unexpected(std::move(ok).error());
    }
    const std::size_t zones = std::size_t{out->nZoneRowSize} * out->nZoneColSize;
    if (zones > AX_AF_ROI_NUM_MAX) {
        return fail<FocusGrid>(std::format("AX_ISP_IQ_FocusValueConvert: {}x{} zones", out->nZoneRowSize,
                                           out->nZoneColSize));
    }
    FocusGrid grid{.rows = out->nZoneRowSize, .cols = out->nZoneColSize, .zones = {}};
    for (const AX_ISP_AF_GRID_STAT_T& z : std::span{out->tAfStatInfo}.first(zones)) {
        grid.zones.push_back(FocusValue{z.nFocusValueV, z.nFocusValueH1, z.nFocusValueH2});
    }
    return grid;
}

template std::expected<FocusGrid, std::string>
    focus_values(const IspPipe&, const Param<Module::af0_statistics>&, const FocusConversion&);
template std::expected<FocusGrid, std::string>
    focus_values(const IspPipe&, const Param<Module::af1_statistics>&, const FocusConversion&);

// --- AE ------------------------------------------------------------------------------------

namespace ae {

namespace {

[[nodiscard]] std::expected<std::uint32_t, std::string> checked_value(std::string_view call, AX_U32 value) {
    if (value == 0xFFFFFFFFU) {
        return fail<std::uint32_t>(std::format("{}: returned 0xFFFFFFFF (failure)", call));
    }
    return value;
}

[[nodiscard]] SleepSetting decode(const AX_ISP_AE_SLEEP_SETTING_T& s) noexcept {
    return SleepSetting{.again      = {s.nAGain},
                        .dgain      = {s.nDGain},
                        .isp_gain   = {s.nIspGain},
                        .hcg_lcg    = s.nHcgLcg <= 2 ? static_cast<vin::HcgLcg>(s.nHcgLcg) : vin::HcgLcg::unsupported,
                        .shutter_us = s.nShutter};
}

} // namespace

std::expected<std::uint32_t, std::string> lux_k(const IspPipe& isp) {
    return checked_value("AX_ISP_IQ_GetAeLuxK", AX_ISP_IQ_GetAeLuxK(pipe_of(isp)));
}

std::expected<void, std::string> calibrate_lux_k(const IspPipe& isp, const Param<Module::lux_k_calibration>& samples) {
    auto copy = samples;
    return check_status("AX_ISP_IQ_CalibrateAeLuxK", AX_ISP_IQ_CalibrateAeLuxK(pipe_of(isp), &sdk::fields(copy)));
}

std::expected<std::uint32_t, std::string> noise_level(const IspPipe& isp) {
    return checked_value("AX_ISP_IQ_GetAeNoiseLevel", AX_ISP_IQ_GetAeNoiseLevel(pipe_of(isp)));
}

std::expected<void, std::string>
    calibrate_noise_level(const IspPipe& isp, const Param<Module::noise_level_calibration>& samples) {
    auto copy = samples;
    return check_status("AX_ISP_IQ_CalibrateAeNoiseLevel",
                        AX_ISP_IQ_CalibrateAeNoiseLevel(pipe_of(isp), &sdk::fields(copy)));
}

std::expected<SleepSetting, std::string> calibrate_sleep_setting(const IspPipe& isp) {
    AX_ISP_AE_SLEEP_SETTING_T s{};
    if (auto ok = check_status("AX_ISP_IQ_CalibrateAeSleepSeting", AX_ISP_IQ_CalibrateAeSleepSeting(pipe_of(isp), &s));
        !ok) {
        return std::unexpected(std::move(ok).error());
    }
    return decode(s);
}

std::expected<SleepSetting, std::string> sleep_setting(const IspPipe& isp) {
    AX_ISP_AE_SLEEP_SETTING_T s{};
    if (auto ok = check_status("AX_ISP_IQ_GetAeSleepSetting", AX_ISP_IQ_GetAeSleepSetting(pipe_of(isp), &s)); !ok) {
        return std::unexpected(std::move(ok).error());
    }
    return decode(s);
}

std::expected<void, std::string> set_long_frame_mode(const IspPipe& isp, LongFrameMode mode) {
    return check_status("AX_ISP_IQ_SetAeLongFrameMode",
                        AX_ISP_IQ_SetAeLongFrameMode(pipe_of(isp), static_cast<AX_ISP_LFHDR_MODE_E>(mode)));
}

std::expected<vin::Active, std::string> lock(const IspPipe& isp) {
    const std::uint8_t p = pipe_of(isp);
    return vin::sdk::switch_on(vin::sdk::keepalive(isp.pipe()), "AX_ISP_ALG_AeLock", AX_ISP_ALG_AeLock(p),
                               [p] { return AX_ISP_ALG_AeRelease(p); }, "AX_ISP_ALG_AeRelease");
}

std::expected<vin::Active, std::string> start_sync(const IspPipe& isp) {
    const std::uint8_t p = pipe_of(isp);
    return vin::sdk::switch_on(vin::sdk::keepalive(isp.pipe()), "AX_ISP_IQ_AeSyncInit", AX_ISP_IQ_AeSyncInit(p),
                               [p] { return AX_ISP_IQ_AeSyncDeInit(p); }, "AX_ISP_IQ_AeSyncDeInit");
}

std::expected<SyncRatio, std::string> calibrate_sync(const IspPipe& isp) {
    AX_ISP_IQ_AE_SYNC_RATIO_T r{};
    if (auto ok = check_status("AX_ISP_IQ_AeSyncCalibration", AX_ISP_IQ_AeSyncCalibration(pipe_of(isp), &r)); !ok) {
        return std::unexpected(std::move(ok).error());
    }
    return SyncRatio{{r.nAeSyncRatio}};
}

std::expected<void, std::string> set_sync_ratio(const IspPipe& isp, SyncRatio ratio) {
    AX_ISP_IQ_AE_SYNC_RATIO_T r{ratio.ratio.raw};
    return check_status("AX_ISP_IQ_SetAeSyncParam", AX_ISP_IQ_SetAeSyncParam(pipe_of(isp), &r));
}

std::expected<SyncRatio, std::string> sync_ratio(const IspPipe& isp) {
    AX_ISP_IQ_AE_SYNC_RATIO_T r{};
    if (auto ok = check_status("AX_ISP_IQ_GetAeSyncParam", AX_ISP_IQ_GetAeSyncParam(pipe_of(isp), &r)); !ok) {
        return std::unexpected(std::move(ok).error());
    }
    return SyncRatio{{r.nAeSyncRatio}};
}

std::expected<void, std::string> start_scan(const IspPipe& isp, Scan scan) {
    const std::uint8_t p = pipe_of(isp);
    switch (scan) {
    case Scan::again: return check_status("AX_ISP_ALG_AeAgainScanStart", AX_ISP_ALG_AeAgainScanStart(p));
    case Scan::dgain: return check_status("AX_ISP_ALG_AeDgainScanStart", AX_ISP_ALG_AeDgainScanStart(p));
    case Scan::shutter: return check_status("AX_ISP_ALG_AeShutterScanStart", AX_ISP_ALG_AeShutterScanStart(p));
    }
    return fail<void>("AE scan: unknown kind");
}

std::expected<ScanState, std::string> scan_state(const IspPipe& isp) {
    AX_ISP_AE_SCAN_STATUS s{};
    if (auto ok = check_status("AX_ISP_ALG_AeGetScanStatus", AX_ISP_ALG_AeGetScanStatus(pipe_of(isp), &s)); !ok) {
        return std::unexpected(std::move(ok).error());
    }
    if (s.scanStatus > 1) {
        return fail<ScanState>(std::format("AX_ISP_ALG_AeGetScanStatus: {}", s.scanStatus));
    }
    return static_cast<ScanState>(s.scanStatus);
}

struct FlickerDetector::State {
    State(IspPipe isp, const Log& log, std::uint16_t initial) noexcept : isp{std::move(isp)}, initial{initial} {
        this->log.nValidPipeCnt = log.valid_pipes;
        this->log.nAeLogLevel   = log.level;
        this->log.nAeLogTarget  = log.target;
    }
    State(const State&)            = delete;
    State& operator=(const State&) = delete;
    ~State() {
        if (const AX_S32 s = AX_ISP_ALG_Ae_AFDDeInit(isp.id().value()); s != 0) {
            report_teardown_failure("AX_ISP_ALG_Ae_AFDDeInit", s);
        }
    }

    IspPipe isp;
    std::uint16_t initial;
    std::mutex mutex; // the algorithm keeps state in `log`
    AX_AE_AFD_LOG_T log{};
};

std::expected<FlickerDetector, std::string>
    FlickerDetector::create(const IspPipe& isp, std::uint32_t zone_rows, const Log& log) {
    AX_AE_AFD_LOG_T l{};
    l.nValidPipeCnt = log.valid_pipes;
    l.nAeLogLevel   = log.level;
    l.nAeLogTarget  = log.target;
    AX_AE_AFD_OUT_T out{};
    if (auto ok = check_status("AX_ISP_ALG_Ae_AFDInit", AX_ISP_ALG_Ae_AFDInit(pipe_of(isp), &l, zone_rows, &out)); !ok) {
        return std::unexpected(std::move(ok).error());
    }
    auto state = std::make_shared<State>(isp, log, out.nFlickerFreq);
    state->log = l;
    return FlickerDetector{std::move(state)};
}

std::uint16_t FlickerDetector::initial_frequency() const noexcept { return state_->initial; }

std::expected<std::uint16_t, std::string>
    FlickerDetector::run(const AeStatistics& statistics, float reference, float line_time,
                         const Param<Module::flicker_params>& params) const {
    auto input       = std::make_unique<AX_ISP_AE_INPUT_INFO_T>();
    input->tAeStat   = sdk::fields(statistics);
    auto p           = params;
    AX_AE_AFD_OUT_T out{};
    const std::scoped_lock lock{state_->mutex};
    if (auto ok = check_status("AX_ISP_ALG_Ae_AFDRun",
                               AX_ISP_ALG_Ae_AFDRun(state_->isp.id().value(), &state_->log, input.get(), reference,
                                                    line_time, &sdk::fields(p), &out));
        !ok) {
        return std::unexpected(std::move(ok).error());
    }
    return out.nFlickerFreq;
}

} // namespace ae

// --- AWB -----------------------------------------------------------------------------------

namespace awb {

std::expected<vin::Active, std::string> start_sync(const IspPipe& isp) {
    const std::uint8_t p = pipe_of(isp);
    return vin::sdk::switch_on(vin::sdk::keepalive(isp.pipe()), "AX_ISP_IQ_AwbSyncInit", AX_ISP_IQ_AwbSyncInit(p),
                               [p] { return AX_ISP_IQ_AwbSyncDeInit(p); }, "AX_ISP_IQ_AwbSyncDeInit");
}

std::expected<SyncRatio, std::string> calibrate_sync(const IspPipe& isp) {
    AX_ISP_IQ_AWB_SYNC_RATIO_T r{};
    if (auto ok = check_status("AX_ISP_IQ_AwbSyncCalibration", AX_ISP_IQ_AwbSyncCalibration(pipe_of(isp), &r)); !ok) {
        return std::unexpected(std::move(ok).error());
    }
    return SyncRatio{{r.nRGainRatio}, {r.nBGainRatio}};
}

std::expected<void, std::string> set_sync_ratio(const IspPipe& isp, SyncRatio ratio) {
    AX_ISP_IQ_AWB_SYNC_RATIO_T r{ratio.r.raw, ratio.b.raw};
    return check_status("AX_ISP_IQ_SetAwbSyncParam", AX_ISP_IQ_SetAwbSyncParam(pipe_of(isp), &r));
}

std::expected<SyncRatio, std::string> sync_ratio(const IspPipe& isp) {
    AX_ISP_IQ_AWB_SYNC_RATIO_T r{};
    if (auto ok = check_status("AX_ISP_IQ_GetAwbSyncParam", AX_ISP_IQ_GetAwbSyncParam(pipe_of(isp), &r)); !ok) {
        return std::unexpected(std::move(ok).error());
    }
    return SyncRatio{{r.nRGainRatio}, {r.nBGainRatio}};
}

} // namespace awb

// --- AF ------------------------------------------------------------------------------------

namespace af {

std::expected<ContinuousAf, std::string> ContinuousAf::start(const IspPipe& isp) {
    const std::uint8_t p = pipe_of(isp);
    auto active = vin::sdk::switch_on(vin::sdk::keepalive(isp.pipe()), "AX_ISP_ALG_CAfInit", AX_ISP_ALG_CAfInit(p),
                                      [p] { return AX_ISP_ALG_CAfDeInit(p); }, "AX_ISP_ALG_CAfDeInit");
    if (!active) {
        return std::unexpected(std::move(active).error());
    }
    return ContinuousAf{isp, std::move(*active)};
}

std::expected<void, std::string> ContinuousAf::run() const {
    return check_status("AX_ISP_ALG_CAfRun", AX_ISP_ALG_CAfRun(pipe_of(isp_)));
}

std::expected<void, std::string> set_zoom(const IspPipe& isp, Position position) {
    AX_ISP_CAF_ZOOM_POS z{position.raw};
    return check_status("AX_ISP_ALG_AfSetZoomPos", AX_ISP_ALG_AfSetZoomPos(pipe_of(isp), &z));
}

std::expected<Position, std::string> zoom(const IspPipe& isp) {
    AX_ISP_CAF_ZOOM_POS z{};
    if (auto ok = check_status("AX_ISP_ALG_AfGetCurrentZoomPos", AX_ISP_ALG_AfGetCurrentZoomPos(pipe_of(isp), &z)); !ok) {
        return std::unexpected(std::move(ok).error());
    }
    return Position{z.zoomPos};
}

std::expected<void, std::string> set_focus(const IspPipe& isp, Position position) {
    AX_ISP_CAF_FOCUS_POS f{position.raw};
    return check_status("AX_ISP_ALG_AfSetFocusPos", AX_ISP_ALG_AfSetFocusPos(pipe_of(isp), &f));
}

std::expected<Position, std::string> focus(const IspPipe& isp) {
    AX_ISP_CAF_FOCUS_POS f{};
    if (auto ok = check_status("AX_ISP_ALG_AfGetCurrentFocusPos", AX_ISP_ALG_AfGetCurrentFocusPos(pipe_of(isp), &f));
        !ok) {
        return std::unexpected(std::move(ok).error());
    }
    return Position{f.focusPos};
}

std::expected<void, std::string> set_zoom_ratio(const IspPipe& isp, vin::UFixed<10> ratio) {
    AX_ISP_CAF_ZOOM_RATIO r{ratio.raw};
    return check_status("AX_ISP_ALG_AfSetLensRatio", AX_ISP_ALG_AfSetLensRatio(pipe_of(isp), &r));
}

std::expected<void, std::string> start_scan(const IspPipe& isp) {
    return check_status("AX_ISP_ALG_AfFvScanStart", AX_ISP_ALG_AfFvScanStart(pipe_of(isp)));
}

std::expected<ScanState, std::string> scan_state(const IspPipe& isp) {
    AX_ISP_CAF_SCAN_STATUS s{};
    if (auto ok = check_status("AX_ISP_ALG_AfGetScanStatus", AX_ISP_ALG_AfGetScanStatus(pipe_of(isp), &s)); !ok) {
        return std::unexpected(std::move(ok).error());
    }
    if (s.scanStatus > 2) {
        return fail<ScanState>(std::format("AX_ISP_ALG_AfGetScanStatus: {}", s.scanStatus));
    }
    return static_cast<ScanState>(s.scanStatus);
}

std::expected<Param<Module::af_scan_info>, std::string> scan_info(const IspPipe& isp) {
    return read<Module::af_scan_info>(isp);
}

std::expected<void, std::string> move_zoom(const IspPipe& isp, ZoomMove move) {
    const std::uint8_t p = pipe_of(isp);
    switch (move) {
    case ZoomMove::wide: return check_status("AX_ISP_ALG_AfZoomWideMove", AX_ISP_ALG_AfZoomWideMove(p));
    case ZoomMove::tele: return check_status("AX_ISP_ALG_AfZoomTeleMove", AX_ISP_ALG_AfZoomTeleMove(p));
    case ZoomMove::stop: return check_status("AX_ISP_ALG_AfStopMove", AX_ISP_ALG_AfStopMove(p));
    }
    return fail<void>("AF zoom: unknown move");
}

std::expected<void, std::string> move_focus(const IspPipe& isp, FocusMove move, std::uint8_t speed) {
    const std::uint8_t p = pipe_of(isp);
    switch (move) {
    case FocusMove::far: return check_status("AX_ISP_ALG_AfFarMove", AX_ISP_ALG_AfFarMove(p, speed));
    case FocusMove::near: return check_status("AX_ISP_ALG_AfNearMove", AX_ISP_ALG_AfNearMove(p, speed));
    }
    return fail<void>("AF focus: unknown move");
}

} // namespace af

} // namespace axera::isp
