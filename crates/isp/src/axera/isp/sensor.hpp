#pragma once

// Sensor and lens drivers (`ax_sensor_struct.h`, `ax_lens_af_struct.h`,
// `ax_lens_iris_struct.h`) and their registration with an ISP pipe.
//
// Drivers are shared objects (`/soc/lib/libsns_*.so`, `liblens_*.so`)
// exporting one function table by name; a driver handle keeps the library
// loaded, and every registration keeps its driver.
//
// The driver tables are not called directly: their functions dereference a
// per-pipe context the ISP creates (measured: `pfn_sensor_get_gain_table`
// of libsns_dummy crashes before `AX_ISP_Open`), and several of them talk
// to the sensor over I2C/SPI.

#include <axera/sys/sys.hpp>
#include <axera/vin/types.hpp>
#include <axera/vin/vin.hpp>

#include <bitset>
#include <cstdint>
#include <expected>
#include <memory>
#include <optional>
#include <string>
#include <string_view>

namespace axera::isp {

using vin::PipeId;

/// Entries of `AX_SENSOR_REGISTER_FUNC_T`, in table order.
enum class SensorFunction : std::uint8_t {
    chip_id,
    reset,
    init,
    exit,
    streaming,
    slave_address,
    set_mode,
    get_mode,
    test_pattern,
    mirror_flip,
    sleep_wakeup,
    set_fps,
    get_fps,
    bus_info,
    write_register,
    read_register,
    default_params,
    black_level,
    hw_exposure,
    gain_table,
    set_again,
    set_dgain,
    hcg_lcg,
    set_integration,
    integration_range,
    slow_fps,
    slow_shutter,
    register_info,
    long_frame_hdr,
    temperature,
    set_white_balance,
};

inline constexpr std::size_t sensor_function_count = 31;

/// A sensor driver: a loaded library and its `AX_SENSOR_REGISTER_FUNC_T`.
/// A shared handle; the library stays loaded while any copy (or any
/// registration of it) lives.
class SensorDriver {
public:
    /// `dlopen(library)` and look up the table `symbol` (e.g.
    /// `"/soc/lib/libsns_dummy.so"`, `"gSnsdummyObj"`).
    [[nodiscard]] static std::expected<SensorDriver, std::string> load(std::string_view library, std::string_view symbol);

    SensorDriver(const SensorDriver&)            = default;
    SensorDriver& operator=(const SensorDriver&) = default;
    ~SensorDriver()                              = default;

    [[nodiscard]] const std::string& library() const noexcept;
    [[nodiscard]] const std::string& symbol() const noexcept;

    /// Which table entries the driver fills in.
    [[nodiscard]] std::bitset<sensor_function_count> functions() const noexcept;
    [[nodiscard]] bool provides(SensorFunction f) const noexcept;

    friend bool operator==(const SensorDriver& a, const SensorDriver& b) noexcept { return a.state_ == b.state_; }

private:
    friend class SensorDriverAccess;
    struct State;

    explicit SensorDriver(std::shared_ptr<const State> state) noexcept : state_{std::move(state)} {}

    std::shared_ptr<const State> state_;
};

/// A focus/zoom lens actuator driver (`AX_LENS_AF_FUNCS_T`).
class AfLensDriver {
public:
    [[nodiscard]] static std::expected<AfLensDriver, std::string> load(std::string_view library, std::string_view symbol);

    AfLensDriver(const AfLensDriver&)            = default;
    AfLensDriver& operator=(const AfLensDriver&) = default;
    ~AfLensDriver()                              = default;

    [[nodiscard]] const std::string& library() const noexcept;
    [[nodiscard]] const std::string& symbol() const noexcept;

private:
    friend class LensAccess;
    struct State;

    explicit AfLensDriver(std::shared_ptr<const State> state) noexcept : state_{std::move(state)} {}

    std::shared_ptr<const State> state_;
};

/// An iris actuator driver (`AX_LENS_ACTUATOR_IRIS_FUNC_T`).
class IrisDriver {
public:
    [[nodiscard]] static std::expected<IrisDriver, std::string> load(std::string_view library, std::string_view symbol);

    IrisDriver(const IrisDriver&)            = default;
    IrisDriver& operator=(const IrisDriver&) = default;
    ~IrisDriver()                            = default;

    [[nodiscard]] const std::string& library() const noexcept;
    [[nodiscard]] const std::string& symbol() const noexcept;

private:
    friend class LensAccess;
    struct State;

    explicit IrisDriver(std::shared_ptr<const State> state) noexcept : state_{std::move(state)} {}

    std::shared_ptr<const State> state_;
};

enum class MasterSlave : std::uint8_t { master = 0, slave = 1, sync_master = 2, sync_slave = 3 };

/// The sensor mode (`AX_SNS_ATTR_T`).
struct SensorMode {
    std::uint32_t width;
    std::uint32_t height;
    float frame_rate;
    vin::HdrMode hdr_mode;
    vin::RawType raw_type;
    vin::Bayer bayer;
    bool test_pattern              = false;
    MasterSlave role               = MasterSlave::master;
    /// A driver-specific register table, instead of deriving it from the
    /// fields above (`nSettingIndex` > 0; the SDK discourages it).
    std::optional<std::uint32_t> setting_index = std::nullopt;
    vin::SensorOutputMode output_mode          = vin::SensorOutputMode::normal;

    friend constexpr bool operator==(const SensorMode&, const SensorMode&) = default;
};

/// Bits of `AX_SNS_FUNC_MASK_T`: a set bit masks (disables) the ISP's use
/// of that driver function.
enum class MaskableFunction : std::uint8_t {
    chip_id        = 0,
    reset          = 1,
    init           = 2,
    exit           = 3,
    streaming      = 4,
    set_mode       = 5,
    get_mode       = 6,
    test_pattern   = 7,
    sleep_wakeup   = 8,
    set_fps        = 9,
    get_fps        = 10,
    write_register = 11,
    read_register  = 12,
    default_params = 13,
    black_level    = 14,
    register_info  = 15,
};

using FunctionMask = std::bitset<16>;

[[nodiscard]] constexpr std::size_t bit(MaskableFunction f) noexcept { return static_cast<std::size_t>(f); }

/// A sensor driver registered on a pipe (`AX_ISP_RegisterSensor` /
/// `UnRegisterSensor`). Needs only VIN initialized, not the pipe.
/// A shared handle.
class Sensor {
public:
    [[nodiscard]] static std::expected<Sensor, std::string>
        attach(const vin::Vin& vin, PipeId pipe, const SensorDriver& driver);

    Sensor(const Sensor&)            = default;
    Sensor& operator=(const Sensor&) = default;
    ~Sensor()                        = default;

    [[nodiscard]] PipeId pipe() const noexcept;
    [[nodiscard]] const SensorDriver& driver() const noexcept;
    [[nodiscard]] const vin::Vin& vin() const noexcept;

    /// `AX_ISP_SetSnsAttr` (hands the mode to the driver's `set_mode`).
    [[nodiscard]] std::expected<void, std::string> set_mode(const SensorMode& mode) const;
    [[nodiscard]] std::expected<SensorMode, std::string> mode() const;

    [[nodiscard]] std::expected<void, std::string> set_function_mask(FunctionMask mask) const;
    [[nodiscard]] std::expected<FunctionMask, std::string> function_mask() const;

    [[nodiscard]] std::expected<void, std::string> reset(std::uint32_t reset_gpio) const;

    /// Flush register writes queued for the sensor (`AX_ISP_FflushSensor`).
    [[nodiscard]] std::expected<void, std::string> flush() const;

    /// `AX_ISP_StreamOn`; `AX_ISP_StreamOff` with the last copy.
    [[nodiscard]] std::expected<vin::Active, std::string> stream() const;

private:
    friend class SensorAccess;
    struct State;

    explicit Sensor(std::shared_ptr<const State> state) noexcept : state_{std::move(state)} {}

    std::shared_ptr<const State> state_;
};

/// Sensor master clock rates (`AX_SNS_CLK_RATE_E`).
enum class ClockRate : std::uint32_t {
    mhz24     = 24000000,
    mhz27     = 27000000,
    mhz37_125 = 37125000,
    mhz74_25  = 74250000,
};

/// Drive sensor clock output `index` (0..5) at `rate` (`AX_ISP_OpenSnsClk`);
/// stopped (`AX_ISP_CloseSnsClk`) with the last copy of the token.
[[nodiscard]] std::expected<vin::Active, std::string>
    open_sensor_clock(const vin::Vin& vin, std::uint8_t index, ClockRate rate);

} // namespace axera::isp
