#include <axera/isp/sdk.hpp>
#include <axera/isp/sensor.hpp>
#include <axera/sys/status.hpp>
#include <axera/vin/sdk.hpp>
#include <axera/vin/types.hpp>
#include <axera/vin/vin.hpp>

#include <array>
#include <bitset>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <format>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>

#include <dlfcn.h>

#include <ax_isp_3a_api.h>
#include <ax_isp_api.h>
#include <ax_sensor_struct.h>

extern "C" AX_S32 AX_ISP_ResetSensor(AX_U8 nPipeId, AX_U32 nResetGpio);

namespace axera::isp {

static_assert(static_cast<int>(MasterSlave::sync_slave) == AX_SNS_SYNC_SLAVE);
static_assert(std::to_underlying(ClockRate::mhz74_25) == AX_SNS_CLK_74_25M);

namespace {

struct DlClose {
    void operator()(void* handle) const noexcept {
        if (handle != nullptr) {
            dlclose(handle);
        }
    }
};

using Library = std::unique_ptr<void, DlClose>;

/// `dlopen` + `dlsym`, with the loader's diagnostics.
[[nodiscard]] std::expected<std::pair<Library, void*>, std::string> open_symbol(std::string_view library,
                                                                               std::string_view symbol) {
    if (library.empty() || symbol.empty() || library.find('\0') != std::string_view::npos
        || symbol.find('\0') != std::string_view::npos) {
        return std::unexpected(std::string{"library path and symbol must be non-empty and contain no NUL"});
    }
    const std::string path{library};
    const std::string name{symbol};
    Library lib{dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL)};
    if (!lib) {
        const char* why = dlerror();
        return std::unexpected(std::format("dlopen({}): {}", path, why != nullptr ? why : "failed"));
    }
    dlerror();
    void* object    = dlsym(lib.get(), name.c_str());
    const char* why = dlerror();
    if (why != nullptr || object == nullptr) {
        return std::unexpected(std::format("dlsym({}, {}): {}", path, name, why != nullptr ? why : "null symbol"));
    }
    return std::pair{std::move(lib), object};
}

} // namespace

// --- Drivers ---------------------------------------------------------------------------

template <class Table>
struct DriverState {
    DriverState(Library lib, Table* table, std::string library, std::string symbol) noexcept
        : lib{std::move(lib)}, table{table}, library{std::move(library)}, symbol{std::move(symbol)} {}

    Library lib;
    Table* table; // inside `lib`
    std::string library;
    std::string symbol;
};

struct SensorDriver::State : DriverState<AX_SENSOR_REGISTER_FUNC_T> {
    using DriverState::DriverState;
};
struct AfLensDriver::State : DriverState<AX_LENS_AF_FUNCS_T> {
    using DriverState::DriverState;
};
struct IrisDriver::State : DriverState<AX_LENS_ACTUATOR_IRIS_FUNC_T> {
    using DriverState::DriverState;
};

class SensorDriverAccess {
public:
    static AX_SENSOR_REGISTER_FUNC_T* table(const SensorDriver& d) noexcept { return d.state_->table; }
    static std::shared_ptr<const void> keep(const SensorDriver& d) noexcept { return d.state_; }

    static std::expected<SensorDriver, std::string> load(std::string_view library, std::string_view symbol) {
        auto found = open_symbol(library, symbol);
        if (!found) {
            return std::unexpected(std::move(found).error());
        }
        auto* table = static_cast<AX_SENSOR_REGISTER_FUNC_T*>(found->second);
        return SensorDriver{std::make_shared<const SensorDriver::State>(std::move(found->first), table,
                                                                         std::string{library}, std::string{symbol})};
    }
};

class LensAccess {
public:
    static AX_LENS_AF_FUNCS_T* table(const AfLensDriver& d) noexcept { return d.state_->table; }
    static AX_LENS_ACTUATOR_IRIS_FUNC_T* table(const IrisDriver& d) noexcept { return d.state_->table; }
    static std::shared_ptr<const void> keep(const AfLensDriver& d) noexcept { return d.state_; }
    static std::shared_ptr<const void> keep(const IrisDriver& d) noexcept { return d.state_; }

    template <class Driver>
    static std::expected<Driver, std::string> load(std::string_view library, std::string_view symbol) {
        auto found = open_symbol(library, symbol);
        if (!found) {
            return std::unexpected(std::move(found).error());
        }
        using State = typename Driver::State;
        auto* table = static_cast<decltype(State::table)>(found->second);
        return Driver{std::make_shared<const State>(std::move(found->first), table, std::string{library},
                                                    std::string{symbol})};
    }
};

std::expected<SensorDriver, std::string> SensorDriver::load(std::string_view library, std::string_view symbol) {
    return SensorDriverAccess::load(library, symbol);
}

const std::string& SensorDriver::library() const noexcept { return state_->library; }
const std::string& SensorDriver::symbol() const noexcept { return state_->symbol; }

std::bitset<sensor_function_count> SensorDriver::functions() const noexcept {
    const AX_SENSOR_REGISTER_FUNC_T& t = *state_->table;
    const std::array<bool, sensor_function_count> present{
        t.pfn_sensor_chipid != nullptr,
        t.pfn_sensor_reset != nullptr,
        t.pfn_sensor_init != nullptr,
        t.pfn_sensor_exit != nullptr,
        t.pfn_sensor_streaming_ctrl != nullptr,
        t.pfn_sensor_set_slaveaddr != nullptr,
        t.pfn_sensor_set_mode != nullptr,
        t.pfn_sensor_get_mode != nullptr,
        t.pfn_sensor_testpattern != nullptr,
        t.pfn_sensor_mirror_flip != nullptr,
        t.pfn_sensor_sleep_wakeup != nullptr,
        t.pfn_sensor_set_fps != nullptr,
        t.pfn_sensor_get_fps != nullptr,
        t.pfn_sensor_set_bus_info != nullptr,
        t.pfn_sensor_write_register != nullptr,
        t.pfn_sensor_read_register != nullptr,
        t.pfn_sensor_get_default_params != nullptr,
        t.pfn_sensor_get_black_level != nullptr,
        t.pfn_sensor_get_hw_exposure_params != nullptr,
        t.pfn_sensor_get_gain_table != nullptr,
        t.pfn_sensor_set_again != nullptr,
        t.pfn_sensor_set_dgain != nullptr,
        t.pfn_sensor_hcglcg_ctrl != nullptr,
        t.pfn_sensor_set_integration_time != nullptr,
        t.pfn_sensor_get_integration_time_range != nullptr,
        t.pfn_sensor_set_slow_fps != nullptr,
        t.pfn_sensor_get_slow_shutter_param != nullptr,
        t.pfn_sensor_get_sns_reg_info != nullptr,
        t.pfn_sensor_set_lfhdr_mode != nullptr,
        t.pfn_sensor_get_temperature_info != nullptr,
        t.pfn_sensor_set_wbgain != nullptr,
    };
    std::bitset<sensor_function_count> bits;
    for (std::size_t i = 0; i < present.size(); ++i) {
        bits.set(i, present.at(i));
    }
    return bits;
}

bool SensorDriver::provides(SensorFunction f) const noexcept { return functions().test(static_cast<std::size_t>(f)); }

std::expected<AfLensDriver, std::string> AfLensDriver::load(std::string_view library, std::string_view symbol) {
    return LensAccess::load<AfLensDriver>(library, symbol);
}
const std::string& AfLensDriver::library() const noexcept { return state_->library; }
const std::string& AfLensDriver::symbol() const noexcept { return state_->symbol; }

std::expected<IrisDriver, std::string> IrisDriver::load(std::string_view library, std::string_view symbol) {
    return LensAccess::load<IrisDriver>(library, symbol);
}
const std::string& IrisDriver::library() const noexcept { return state_->library; }
const std::string& IrisDriver::symbol() const noexcept { return state_->symbol; }

// --- Sensor registration ---------------------------------------------------------------

struct Sensor::State {
    State(vin::Vin vin, PipeId pipe, SensorDriver driver) noexcept
        : vin{std::move(vin)}, pipe{pipe}, driver{std::move(driver)} {}
    State(const State&)            = delete;
    State& operator=(const State&) = delete;
    ~State() {
        if (const AX_S32 s = AX_ISP_UnRegisterSensor(pipe.value()); s != 0) {
            report_teardown_failure("AX_ISP_UnRegisterSensor", s);
        }
    }

    vin::Vin vin;
    PipeId pipe;
    SensorDriver driver;
};

class SensorAccess {
public:
    static std::shared_ptr<const void> keep(const Sensor& s) noexcept { return s.state_; }
};

std::expected<Sensor, std::string> Sensor::attach(const vin::Vin& vin, PipeId pipe, const SensorDriver& driver) {
    if (auto ok = check_status("AX_ISP_RegisterSensor",
                               AX_ISP_RegisterSensor(pipe.value(), SensorDriverAccess::table(driver)));
        !ok) {
        return std::unexpected(std::move(ok).error());
    }
    return Sensor{std::make_shared<const State>(vin, pipe, driver)};
}

PipeId Sensor::pipe() const noexcept { return state_->pipe; }
const SensorDriver& Sensor::driver() const noexcept { return state_->driver; }
const vin::Vin& Sensor::vin() const noexcept { return state_->vin; }

namespace sdk {

AX_SNS_ATTR_T to_sdk(const SensorMode& mode) noexcept {
    AX_SNS_ATTR_T a{};
    a.nWidth             = mode.width;
    a.nHeight            = mode.height;
    a.fFrameRate         = mode.frame_rate;
    a.eSnsMode           = static_cast<AX_SNS_HDR_MODE_E>(mode.hdr_mode);
    a.eRawType           = static_cast<AX_RAW_TYPE_E>(mode.raw_type);
    a.eBayerPattern      = static_cast<AX_BAYER_PATTERN_E>(mode.bayer);
    a.bTestPatternEnable = mode.test_pattern ? AX_TRUE : AX_FALSE;
    a.eMasterSlaveSel    = static_cast<AX_SNS_MASTER_SLAVE_E>(mode.role);
    a.nSettingIndex      = mode.setting_index.value_or(0);
    a.eSnsOutputMode     = static_cast<AX_SNS_OUTPUT_MODE_E>(mode.output_mode);
    return a;
}

std::expected<SensorMode, std::string> from_sdk(const AX_SNS_ATTR_T& a) {
    const auto hdr    = vin::sdk::hdr_mode_from_sdk(a.eSnsMode);
    const auto raw    = vin::sdk::raw_type_from_sdk(a.eRawType);
    const auto bayer  = vin::sdk::bayer_from_sdk(a.eBayerPattern);
    const auto output = vin::sdk::output_mode_from_sdk(a.eSnsOutputMode);
    if (!hdr || !raw || !bayer || !output || a.eMasterSlaveSel < AX_SNS_MASTER || a.eMasterSlaveSel > AX_SNS_SYNC_SLAVE) {
        return std::unexpected(std::format("AX_SNS_ATTR_T: HDR mode {}, raw type {}, bayer {}, output {}, role {}",
                                           static_cast<int>(a.eSnsMode), static_cast<int>(a.eRawType),
                                           static_cast<int>(a.eBayerPattern), static_cast<int>(a.eSnsOutputMode),
                                           static_cast<int>(a.eMasterSlaveSel)));
    }
    return SensorMode{
        .width         = a.nWidth,
        .height        = a.nHeight,
        .frame_rate    = a.fFrameRate,
        .hdr_mode      = *hdr,
        .raw_type      = *raw,
        .bayer         = *bayer,
        .test_pattern  = a.bTestPatternEnable == AX_TRUE,
        .role          = static_cast<MasterSlave>(a.eMasterSlaveSel),
        .setting_index = a.nSettingIndex > 0 ? std::optional{a.nSettingIndex} : std::nullopt,
        .output_mode   = *output,
    };
}

AX_SENSOR_REGISTER_FUNC_T* table(const SensorDriver& driver) noexcept { return SensorDriverAccess::table(driver); }
AX_LENS_AF_FUNCS_T* table(const AfLensDriver& driver) noexcept { return LensAccess::table(driver); }
AX_LENS_ACTUATOR_IRIS_FUNC_T* table(const IrisDriver& driver) noexcept { return LensAccess::table(driver); }
std::shared_ptr<const void> keepalive(const SensorDriver& driver) noexcept { return SensorDriverAccess::keep(driver); }
std::shared_ptr<const void> keepalive(const AfLensDriver& driver) noexcept { return LensAccess::keep(driver); }
std::shared_ptr<const void> keepalive(const IrisDriver& driver) noexcept { return LensAccess::keep(driver); }
std::shared_ptr<const void> keepalive(const Sensor& sensor) noexcept { return SensorAccess::keep(sensor); }

} // namespace sdk

std::expected<void, std::string> Sensor::set_mode(const SensorMode& mode) const {
    AX_SNS_ATTR_T a = sdk::to_sdk(mode);
    return check_status("AX_ISP_SetSnsAttr", AX_ISP_SetSnsAttr(pipe().value(), &a));
}

std::expected<SensorMode, std::string> Sensor::mode() const {
    AX_SNS_ATTR_T a{};
    if (auto ok = check_status("AX_ISP_GetSnsAttr", AX_ISP_GetSnsAttr(pipe().value(), &a)); !ok) {
        return std::unexpected(std::move(ok).error());
    }
    return sdk::from_sdk(a);
}

std::expected<void, std::string> Sensor::set_function_mask(FunctionMask mask) const {
    AX_SNS_FUNC_MASK_T m{};
    m.u32Key = static_cast<AX_U32>(mask.to_ulong());
    return check_status("AX_ISP_SetSnsFuncMask", AX_ISP_SetSnsFuncMask(pipe().value(), &m));
}

std::expected<FunctionMask, std::string> Sensor::function_mask() const {
    AX_SNS_FUNC_MASK_T m{};
    if (auto ok = check_status("AX_ISP_GetSnsFuncMask", AX_ISP_GetSnsFuncMask(pipe().value(), &m)); !ok) {
        return std::unexpected(std::move(ok).error());
    }
    return FunctionMask{m.u32Key & 0xFFFFU};
}

std::expected<void, std::string> Sensor::reset(std::uint32_t reset_gpio) const {
    return check_status("AX_ISP_ResetSensor", AX_ISP_ResetSensor(pipe().value(), reset_gpio));
}

std::expected<void, std::string> Sensor::flush() const {
    return check_status("AX_ISP_FflushSensor", AX_ISP_FflushSensor(pipe().value()));
}

std::expected<vin::Active, std::string> Sensor::stream() const {
    const std::uint8_t p = pipe().value();
    return vin::sdk::switch_on(state_, "AX_ISP_StreamOn", AX_ISP_StreamOn(p), [p] { return AX_ISP_StreamOff(p); },
                               "AX_ISP_StreamOff");
}

std::expected<vin::Active, std::string> open_sensor_clock(const vin::Vin& vin, std::uint8_t index, ClockRate rate) {
    return vin::sdk::switch_on(vin::sdk::keepalive(vin), "AX_ISP_OpenSnsClk",
                               AX_ISP_OpenSnsClk(index, static_cast<AX_SNS_CLK_RATE_E>(std::to_underlying(rate))),
                               [index] { return AX_ISP_CloseSnsClk(index); }, "AX_ISP_CloseSnsClk");
}

} // namespace axera::isp
