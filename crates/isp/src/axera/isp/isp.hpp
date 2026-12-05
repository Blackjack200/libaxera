#pragma once

// The ISP of one pipe (`ax_isp_api.h`) with its 3A algorithms
// (`ax_isp_3a_api.h`, libax_3a).
//
// `IspPipe::create` is the SDK's staged bring-up — Create, register AE/AWB,
// load tuning, Open — as one constructor; the handle undoes it in reverse
// (Close, unregister, Destroy) with its last copy, and a failure part way
// undoes what was done.
//
// Measured on AX650C (no camera front end): `AX_ISP_Create` fails with
// AX_ERR_NOT_SUPPORT (0x80110114) once VIN is initialized (and with
// AX_ERR_NULL_PTR before), so no `IspPipe` can exist there; sensor and lens
// registration and `version()` work.

#include <axera/isp/param.hpp>
#include <axera/isp/sensor.hpp>
#include <axera/sys/timeout.hpp>
#include <axera/vin/types.hpp>
#include <axera/vin/vin.hpp>

#include <array>
#include <cstdint>
#include <expected>
#include <functional>
#include <memory>
#include <optional>
#include <string>

namespace axera::isp {

/// `AX_ISP_VERSION_T`.
struct IspVersion {
    std::uint32_t major;
    std::uint32_t minor;
    std::uint32_t patch;
    std::string build_time;
    std::string name;
};

/// Version of the ISP library (`AX_ISP_GetVersion`); needs no module.
[[nodiscard]] std::expected<IspVersion, std::string> version();

// --- 3A algorithm plug-ins -------------------------------------------------------------

/// `AX_ISP_AE_INITATTR_T` / `AX_ISP_AWB_INITATTR_T` (the stitch attributes
/// are not exposed).
struct AlgorithmInit {
    std::uint32_t sensor_id;
    std::optional<vin::HdrMode> hdr_mode;
    std::optional<vin::Bayer> bayer;
    std::uint32_t frame_rate;

    friend constexpr bool operator==(const AlgorithmInit&, const AlgorithmInit&) = default;
};

enum class LongFrameMode : std::uint8_t { normal = 0, long_frame = 1, automatic = 2 };

/// `AX_ISP_AE_RESULT_T`: what an AE algorithm asks of sensor and ISP.
struct AeResult {
    std::array<std::uint32_t, 4> integration_us{};
    std::array<vin::UFixed<10>, 4> again{};
    std::array<vin::UFixed<10>, 4> dgain{};
    vin::UFixed<10> isp_gain{};
    std::array<vin::UFixed<10>, 4> total_gain{};
    vin::HcgLcg hcg_lcg = vin::HcgLcg::unsupported;
    vin::UFixed<10> hcg_lcg_ratio{};
    std::array<vin::UFixed<10>, 3> hdr_ratio{};
    vin::UFixed<10> lux{};
    vin::UFixed<10> mean_luma{};
    bool stable                = false;
    LongFrameMode long_frame   = LongFrameMode::normal;
    /// 16x16 histogram weights to use instead of the stat configuration's.
    std::optional<std::array<std::uint8_t, 256>> histogram_weights = std::nullopt;
    vin::UFixed<10> dynamic_range{};
    vin::HdrMode output_mode   = vin::HdrMode::linear; // linear or hdr2x
    std::uint32_t line_period_us = 0;

    friend constexpr bool operator==(const AeResult&, const AeResult&) = default;
};

/// `AX_ISP_AWB_RESULT_T`.
struct AwbResult {
    vin::UFixed<8, std::uint16_t> gr{256};
    vin::UFixed<8, std::uint16_t> gb{256};
    vin::UFixed<8, std::uint16_t> r{256};
    vin::UFixed<8, std::uint16_t> b{256};
    std::uint16_t color_temperature = 0;
    std::uint8_t saturation_percent = 100; // nSatDiscnt

    friend constexpr bool operator==(const AwbResult&, const AwbResult&) = default;
};

/// `AX_ISP_CTRL_CMD_E`, as handed to an AE plug-in's control hook.
enum class IspControl : std::uint8_t {
    sleep          = 0,
    wake_up        = 1,
    image_mode_set = 2,
    fps_base_set   = 3,
    exposure_sync  = 4,
    proc_write     = 5,
    stitch_set     = 6,
};

/// A user AE algorithm. The ISP thread calls these for the pipe it was
/// registered on; an error result is reported back to the ISP as failure.
struct AeCallbacks {
    std::move_only_function<std::expected<AeResult, std::string>(PipeId, const AlgorithmInit&)> init;
    /// Statistics of the frame, and the result currently applied.
    std::move_only_function<std::expected<AeResult, std::string>(PipeId, const AeStatisticsView&, const AeResult&)> run;
    std::move_only_function<void(PipeId)> exit;
    /// May adjust `result` (the command's argument is not exposed).
    std::move_only_function<std::expected<void, std::string>(PipeId, IspControl, AeResult& result)> control = nullptr;
};

/// Inputs of one AWB run (`AX_ISP_AWB_INPUT_INFO_T`, without stitching).
struct AwbInput {
    vin::UFixed<10> lux;
    vin::UFixed<10> mean_luma;
    AwbStatisticsView statistics;
};

struct AwbCallbacks {
    std::move_only_function<std::expected<AwbResult, std::string>(PipeId, const AlgorithmInit&)> init;
    std::move_only_function<std::expected<AwbResult, std::string>(PipeId, const AwbInput&)> run;
    std::move_only_function<void(PipeId)> exit;
};

struct LscGridCell {
    std::array<std::uint32_t, 4> sum{};
    std::array<std::uint16_t, 4> count{};
};

struct LscStatistics {
    bool valid = false;
    std::uint32_t rows = 0;
    std::uint32_t columns = 0;
    std::uint8_t channels = 0;
    std::array<LscGridCell, 64U * 48U> grids{};
};

struct LscInput {
    std::array<std::uint32_t, 4> total_gain{};
    std::uint32_t lux = 0;
    std::uint32_t color_temperature = 0;
    std::uint32_t saturation = 0;
    std::uint32_t sequence = 0;
    std::uint64_t timestamp = 0;
    LscStatistics statistics;
};

struct LscTable {
    static constexpr std::size_t rows = 52;
    static constexpr std::size_t columns = 98;
    std::uint8_t mesh_rows = 0;
    std::uint8_t mesh_columns = 0;
    std::array<std::uint32_t, rows * columns> rr{};
    std::array<std::uint32_t, rows * columns> gr{};
    std::array<std::uint32_t, rows * columns> gb{};
    std::array<std::uint32_t, rows * columns> bb{};
};

struct LscCallbacks {
    std::move_only_function<std::expected<void, std::string>(PipeId, LscTable&)> init;
    std::move_only_function<std::expected<void, std::string>(
        PipeId, const LscInput&, bool& update, LscTable&)> run;
    std::move_only_function<void(PipeId)> exit;
};

/// Which AE runs on a pipe.
class AeAlgorithm {
public:
    /// Axera's AE (`AX_ISP_ALG_Ae*`), driving `sensor`.
    [[nodiscard]] static AeAlgorithm builtin(const Sensor& sensor) { return AeAlgorithm{sensor, nullptr}; }
    [[nodiscard]] static AeAlgorithm user(AeCallbacks callbacks) {
        return AeAlgorithm{std::nullopt, std::make_shared<AeCallbacks>(std::move(callbacks))};
    }
    [[nodiscard]] static AeAlgorithm none() { return AeAlgorithm{std::nullopt, nullptr}; }

private:
    friend class IspPipe;

    AeAlgorithm(std::optional<Sensor> sensor, std::shared_ptr<AeCallbacks> user) noexcept
        : sensor_{std::move(sensor)}, user_{std::move(user)} {}

    std::optional<Sensor> sensor_;
    std::shared_ptr<AeCallbacks> user_;
};

/// Which AWB runs on a pipe.
class AwbAlgorithm {
public:
    /// Axera's AWB (`AX_ISP_ALG_Awb*`).
    [[nodiscard]] static AwbAlgorithm builtin() { return AwbAlgorithm{true, nullptr}; }
    [[nodiscard]] static AwbAlgorithm user(AwbCallbacks callbacks) {
        return AwbAlgorithm{false, std::make_shared<AwbCallbacks>(std::move(callbacks))};
    }
    [[nodiscard]] static AwbAlgorithm none() { return AwbAlgorithm{false, nullptr}; }

private:
    friend class IspPipe;

    AwbAlgorithm(bool builtin, std::shared_ptr<AwbCallbacks> user) noexcept : builtin_{builtin}, user_{std::move(user)} {}

    bool builtin_;
    std::shared_ptr<AwbCallbacks> user_;
};

class LscAlgorithm {
public:
    [[nodiscard]] static LscAlgorithm none() { return LscAlgorithm{nullptr}; }
    [[nodiscard]] static LscAlgorithm user(LscCallbacks callbacks) {
        return LscAlgorithm{std::make_shared<LscCallbacks>(std::move(callbacks))};
    }

private:
    friend class IspPipe;
    explicit LscAlgorithm(std::shared_ptr<LscCallbacks> user) noexcept : user_{std::move(user)} {}
    std::shared_ptr<LscCallbacks> user_;
};

/// Everything `IspPipe::create` does between Create and Open.
struct IspSetup {
    AeAlgorithm ae   = AeAlgorithm::none();
    AwbAlgorithm awb = AwbAlgorithm::none();
    LscAlgorithm lsc = LscAlgorithm::none();
    /// Tuning file for `AX_ISP_LoadBinParams`; absent: the sensor driver's
    /// defaults.
    std::optional<std::string> tuning_file = std::nullopt;
};

enum class IspIrq : std::uint8_t { frame_done = 0, ife_af_done = 1, itp_af_done = 2 };

/// `AX_ISP_DEPEND_ATTR_T`: share 3A information from another pipe.
struct Dependency {
    PipeId source;

    friend constexpr bool operator==(const Dependency&, const Dependency&) = default;
};

enum class SchedulingPolicy : std::uint8_t { other = 0, fifo = 1, round_robin = 2 };

/// `AX_ISP_THREAD_SCHED_T` (priority 0 for `other`, 1..99 otherwise).
struct ThreadSchedule {
    SchedulingPolicy policy = SchedulingPolicy::other;
    std::uint32_t priority  = 0;

    friend constexpr bool operator==(const ThreadSchedule&, const ThreadSchedule&) = default;
};

/// The ISP of a VIN pipe, opened. A shared handle.
class IspPipe {
public:
    [[nodiscard]] static std::expected<IspPipe, std::string> create(const vin::Pipe& pipe, IspSetup setup);

    IspPipe(const IspPipe&)            = default;
    IspPipe& operator=(const IspPipe&) = default;
    ~IspPipe()                         = default;

    [[nodiscard]] PipeId id() const noexcept;
    [[nodiscard]] const vin::Pipe& pipe() const noexcept;

    /// Run the ISP thread (`AX_ISP_Start`); `AX_ISP_Stop` with the last copy.
    [[nodiscard]] std::expected<vin::Active, std::string> start() const;

    /// Process one frame synchronously (`AX_ISP_RunOnce`).
    [[nodiscard]] std::expected<void, std::string> run_once() const;

    [[nodiscard]] std::expected<vin::Wait, std::string> wait_irq(IspIrq irq, Timeout timeout) const;

    /// Sensor default black level (`AX_ISP_PUB_ATTR_T`).
    [[nodiscard]] std::expected<void, std::string> set_black_level(std::uint16_t level) const;
    [[nodiscard]] std::expected<std::uint16_t, std::string> black_level() const;

    [[nodiscard]] std::expected<void, std::string> set_dependency(const std::optional<Dependency>& dependency) const;
    [[nodiscard]] std::expected<std::optional<Dependency>, std::string> dependency() const;

    [[nodiscard]] std::expected<void, std::string> set_thread_schedule(const ThreadSchedule& schedule) const;
    [[nodiscard]] std::expected<ThreadSchedule, std::string> thread_schedule() const;

private:
    friend class IspAccess;
    struct State;

    explicit IspPipe(std::shared_ptr<const State> state) noexcept : state_{std::move(state)} {}

    std::shared_ptr<const State> state_;
};

// --- Lens actuators ----------------------------------------------------------------------

/// Hand an iris driver to the AE library of `pipe`
/// (`AX_ISP_ALG_AeRegisterLensIris`); unregistered with the last copy.
/// Measured: registration calls none of the driver's functions.
[[nodiscard]] std::expected<vin::Active, std::string>
    attach_iris(const vin::Vin& vin, PipeId pipe, const IrisDriver& driver);

/// Hand a focus/zoom lens driver to the AF library of `pipe`
/// (`AX_ISP_ALG_CAfRegisterLensAf`); unregistered with the last copy.
[[nodiscard]] std::expected<vin::Active, std::string>
    attach_af_lens(const vin::Vin& vin, PipeId pipe, const AfLensDriver& driver);

} // namespace axera::isp
