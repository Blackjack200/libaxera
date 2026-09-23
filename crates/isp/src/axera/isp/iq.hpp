#pragma once

// Image-quality tuning, statistics and the 3A libraries' controls
// (`ax_isp_iq_api.h`, `ax_isp_3a_api.h`, `ax_isp_3a_plus.h`), on an opened
// `IspPipe`.

#include <axera/isp/isp.hpp>
#include <axera/isp/param.hpp>
#include <axera/vin/types.hpp>
#include <axera/vin/vin.hpp>

#include <array>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <span>
#include <string>
#include <vector>

namespace axera::isp {

namespace detail {

[[nodiscard]] std::expected<void, std::string> read(const IspPipe& isp, Module m, std::span<std::byte> out);
[[nodiscard]] std::expected<void, std::string> write(const IspPipe& isp, Module m, std::span<const std::byte> in);

} // namespace detail

/// Read module `M` (`AX_ISP_IQ_Get<M>...`).
template <Module M>
    requires(traits(M).readable)
[[nodiscard]] std::expected<Param<M>, std::string> read(const IspPipe& isp) {
    Param<M> p;
    if (auto ok = detail::read(isp, M, ParamAccess::bytes(p)); !ok) {
        return std::unexpected(std::move(ok).error());
    }
    return p;
}

/// Write module `M` (`AX_ISP_IQ_Set<M>...`).
template <Module M>
    requires(traits(M).writable)
[[nodiscard]] std::expected<void, std::string> write(const IspPipe& isp, const Param<M>& value) {
    return detail::write(isp, M, ParamAccess::bytes(value));
}

// --- IQ extras ---------------------------------------------------------------------------

/// Dynamic range compression switch (`AX_ISP_IQ_SetDrcEnable`).
[[nodiscard]] std::expected<void, std::string> set_drc(const IspPipe& isp, bool enabled);
[[nodiscard]] std::expected<bool, std::string> drc(const IspPipe& isp);

enum class LevelMode : std::uint8_t { relative = 0, absolute = 1 };

/// AI-ISP strength offsets (`AX_ISP_IQ_AINR_LEVEL_T` / `AICE_LEVEL_T`),
/// each in [-127, 127].
struct AiLevel {
    LevelMode mode       = LevelMode::relative;
    std::int8_t spatial  = 0;
    std::int8_t temporal = 0;

    friend constexpr bool operator==(const AiLevel&, const AiLevel&) = default;
};

[[nodiscard]] std::expected<void, std::string> set_ainr_level(const IspPipe& isp, const AiLevel& level);
[[nodiscard]] std::expected<AiLevel, std::string> ainr_level(const IspPipe& isp);
[[nodiscard]] std::expected<void, std::string> set_aice_level(const IspPipe& isp, const AiLevel& level);
[[nodiscard]] std::expected<AiLevel, std::string> aice_level(const IspPipe& isp);

/// Start fixed-pattern-noise calibration (`AX_ISP_IQ_SetFpnCalibrate`).
[[nodiscard]] std::expected<void, std::string>
    calibrate_fpn(const IspPipe& isp, const Param<Module::fpn_calibration>& calibration);

/// DIS per-frame position weights (`AX_ISP_IQ_GetFrameWeights`).
[[nodiscard]] std::expected<std::vector<std::uint8_t>, std::string>
    dis_frame_weights(const IspPipe& isp, std::uint8_t delay_frames, std::uint8_t history_frames);

/// How `focus_values` scales raw focus values (`AX_ISP_AF_STAT_INFO_IN_T`).
struct FocusConversion {
    bool luma_suppressed = false; // use nFocusValueLumaSuppress
    float coefficient    = 1.0F;  // >= 1
    std::uint64_t max_v  = 0;
    std::uint64_t max_h1 = 0;
    std::uint64_t max_h2 = 0;
};

/// One AF zone after conversion (`AX_ISP_AF_GRID_STAT_T`).
struct FocusValue {
    std::uint16_t v;
    std::uint16_t h1;
    std::uint16_t h2;

    friend constexpr bool operator==(FocusValue, FocusValue) = default;
};

/// Converted focus values, row-major.
struct FocusGrid {
    std::uint8_t rows;
    std::uint8_t cols;
    std::vector<FocusValue> zones;
};

/// `AX_ISP_IQ_FocusValueConvert` of AF statistics.
template <Module M>
    requires(M == Module::af0_statistics || M == Module::af1_statistics)
[[nodiscard]] std::expected<FocusGrid, std::string>
    focus_values(const IspPipe& isp, const Param<M>& statistics, const FocusConversion& how);

extern template std::expected<FocusGrid, std::string>
    focus_values(const IspPipe&, const Param<Module::af0_statistics>&, const FocusConversion&);
extern template std::expected<FocusGrid, std::string>
    focus_values(const IspPipe&, const Param<Module::af1_statistics>&, const FocusConversion&);

// --- AE library --------------------------------------------------------------------------

namespace ae {

/// Calibrated lux factor (`AX_ISP_IQ_GetAeLuxK`); the SDK returns
/// 0xFFFFFFFF on failure, reported as an error.
[[nodiscard]] std::expected<std::uint32_t, std::string> lux_k(const IspPipe& isp);
[[nodiscard]] std::expected<void, std::string>
    calibrate_lux_k(const IspPipe& isp, const Param<Module::lux_k_calibration>& samples);

[[nodiscard]] std::expected<std::uint32_t, std::string> noise_level(const IspPipe& isp);
[[nodiscard]] std::expected<void, std::string>
    calibrate_noise_level(const IspPipe& isp, const Param<Module::noise_level_calibration>& samples);

/// Exposure applied while the sensor sleeps (`AX_ISP_AE_SLEEP_SETTING_T`).
struct SleepSetting {
    vin::UFixed<10> again{};
    vin::UFixed<10> dgain{};
    vin::UFixed<10> isp_gain{};
    vin::HcgLcg hcg_lcg          = vin::HcgLcg::unsupported;
    std::uint32_t shutter_us     = 0;

    friend constexpr bool operator==(const SleepSetting&, const SleepSetting&) = default;
};

/// Record the current exposure as the sleep setting
/// (`AX_ISP_IQ_CalibrateAeSleepSeting`) and return it.
[[nodiscard]] std::expected<SleepSetting, std::string> calibrate_sleep_setting(const IspPipe& isp);
[[nodiscard]] std::expected<SleepSetting, std::string> sleep_setting(const IspPipe& isp);

[[nodiscard]] std::expected<void, std::string> set_long_frame_mode(const IspPipe& isp, LongFrameMode mode);

/// Freeze AE (`AX_ISP_ALG_AeLock`); released (`AeRelease`) with the last copy.
[[nodiscard]] std::expected<vin::Active, std::string> lock(const IspPipe& isp);

/// Multi-camera AE synchronization: the ratio of this pipe's exposure to
/// the reference (`AX_ISP_IQ_AE_SYNC_RATIO_T`, U4.20).
struct SyncRatio {
    vin::UFixed<20> ratio{1U << 20U};

    friend constexpr bool operator==(const SyncRatio&, const SyncRatio&) = default;
};

/// `AX_ISP_IQ_AeSyncInit`; `AeSyncDeInit` with the last copy.
[[nodiscard]] std::expected<vin::Active, std::string> start_sync(const IspPipe& isp);
[[nodiscard]] std::expected<SyncRatio, std::string> calibrate_sync(const IspPipe& isp);
[[nodiscard]] std::expected<void, std::string> set_sync_ratio(const IspPipe& isp, SyncRatio ratio);
[[nodiscard]] std::expected<SyncRatio, std::string> sync_ratio(const IspPipe& isp);

enum class Scan : std::uint8_t { again, dgain, shutter };
enum class ScanState : std::uint8_t { running = 0, finished = 1 };

/// Start a sensor-characterization sweep (`AX_ISP_ALG_Ae<X>ScanStart`).
[[nodiscard]] std::expected<void, std::string> start_scan(const IspPipe& isp, Scan scan);
[[nodiscard]] std::expected<ScanState, std::string> scan_state(const IspPipe& isp);

/// Anti-flicker detection (`AX_ISP_ALG_Ae_AFD*`), a stateful algorithm the
/// application drives with AE statistics.
class FlickerDetector {
public:
    struct Log {
        std::uint8_t valid_pipes = 1;
        std::uint8_t level       = 0;
        std::uint8_t target      = 0;
    };

    /// `AX_ISP_ALG_Ae_AFDInit`; returns the detector and the initial
    /// flicker frequency. `AFDDeInit` with the last copy.
    [[nodiscard]] static std::expected<FlickerDetector, std::string>
        create(const IspPipe& isp, std::uint32_t zone_rows, const Log& log);

    FlickerDetector(const FlickerDetector&)            = default;
    FlickerDetector& operator=(const FlickerDetector&) = default;
    ~FlickerDetector()                                 = default;

    [[nodiscard]] std::uint16_t initial_frequency() const noexcept;

    /// One detection step; the detected flicker frequency (Hz).
    [[nodiscard]] std::expected<std::uint16_t, std::string>
        run(const AeStatistics& statistics, float reference, float line_time,
            const Param<Module::flicker_params>& params) const;

private:
    struct State;

    explicit FlickerDetector(std::shared_ptr<State> state) noexcept : state_{std::move(state)} {}

    std::shared_ptr<State> state_;
};

} // namespace ae

// --- AWB library -------------------------------------------------------------------------

namespace awb {

/// Multi-camera AWB synchronization gains (U4.20).
struct SyncRatio {
    vin::UFixed<20> r{1U << 20U};
    vin::UFixed<20> b{1U << 20U};

    friend constexpr bool operator==(const SyncRatio&, const SyncRatio&) = default;
};

[[nodiscard]] std::expected<vin::Active, std::string> start_sync(const IspPipe& isp);
[[nodiscard]] std::expected<SyncRatio, std::string> calibrate_sync(const IspPipe& isp);
[[nodiscard]] std::expected<void, std::string> set_sync_ratio(const IspPipe& isp, SyncRatio ratio);
[[nodiscard]] std::expected<SyncRatio, std::string> sync_ratio(const IspPipe& isp);

} // namespace awb

// --- Continuous AF / lens motors -----------------------------------------------------------

namespace af {

/// Axera's continuous AF (`AX_ISP_ALG_CAfInit` / `CAfDeInit`), which the
/// application drives: `run` once per frame (`AX_ISP_ALG_CAfRun`).
class ContinuousAf {
public:
    [[nodiscard]] static std::expected<ContinuousAf, std::string> start(const IspPipe& isp);

    ContinuousAf(const ContinuousAf&)            = default;
    ContinuousAf& operator=(const ContinuousAf&) = default;
    ~ContinuousAf()                              = default;

    [[nodiscard]] std::expected<void, std::string> run() const;

private:
    ContinuousAf(IspPipe isp, vin::Active active) noexcept : isp_{std::move(isp)}, active_{std::move(active)} {}

    IspPipe isp_;
    vin::Active active_;
};

/// Motor positions (S21.10) and zoom ratio (U5.10), as the AF library
/// reports them.
struct Position {
    std::int32_t raw = 0;

    [[nodiscard]] constexpr double value() const noexcept { return static_cast<double>(raw) / 1024.0; }

    friend constexpr auto operator<=>(Position, Position) = default;
};

[[nodiscard]] std::expected<void, std::string> set_zoom(const IspPipe& isp, Position position);
[[nodiscard]] std::expected<Position, std::string> zoom(const IspPipe& isp);
[[nodiscard]] std::expected<void, std::string> set_focus(const IspPipe& isp, Position position);
[[nodiscard]] std::expected<Position, std::string> focus(const IspPipe& isp);
[[nodiscard]] std::expected<void, std::string> set_zoom_ratio(const IspPipe& isp, vin::UFixed<10> ratio);

enum class ScanState : std::uint8_t { idle = 0, running = 1, finished = 2 };

/// Focus-value sweep (`AX_ISP_ALG_AfFvScanStart`, `AfGetScanStatus`,
/// `AfGetScanInfo`).
[[nodiscard]] std::expected<void, std::string> start_scan(const IspPipe& isp);
[[nodiscard]] std::expected<ScanState, std::string> scan_state(const IspPipe& isp);
[[nodiscard]] std::expected<Param<Module::af_scan_info>, std::string> scan_info(const IspPipe& isp);

enum class ZoomMove : std::uint8_t { wide, tele, stop };
enum class FocusMove : std::uint8_t { far, near };

[[nodiscard]] std::expected<void, std::string> move_zoom(const IspPipe& isp, ZoomMove move);
[[nodiscard]] std::expected<void, std::string> move_focus(const IspPipe& isp, FocusMove move, std::uint8_t speed);

} // namespace af

} // namespace axera::isp
