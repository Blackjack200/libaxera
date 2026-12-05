#include <axera/isp/isp.hpp>
#include <axera/isp/param.hpp>
#include <axera/isp/sdk.hpp>
#include <axera/isp/sensor.hpp>
#include <axera/sys/interop.hpp>
#include <axera/sys/status.hpp>
#include <axera/sys/timeout.hpp>
#include <axera/vin/sdk.hpp>
#include <axera/vin/types.hpp>
#include <axera/vin/vin.hpp>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <format>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <ranges>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <ax_isp_3a_api.h>
#include <ax_isp_api.h>

namespace axera::isp {

static_assert(static_cast<int>(IspControl::stitch_set) == AX_ISP_CTRL_STITCH_ATTR_SET);
static_assert(static_cast<int>(LongFrameMode::automatic) == AX_ISP_LFHDR_AUTO_LONG_FRAME_MODE);
static_assert(static_cast<int>(IspIrq::itp_af_done) == AX_IRQ_TYPE_ITP_AF_DONE);

namespace {

template <class T, std::size_t N>
[[nodiscard]] constexpr std::span<T, N> view(T (&array)[N]) noexcept {
    return std::span<T, N>{array};
}

template <class T, std::size_t N>
[[nodiscard]] constexpr std::span<const T, N> view(const T (&array)[N]) noexcept {
    return std::span<const T, N>{array};
}

[[nodiscard]] std::string from_chars(std::span<const AX_CHAR> field) {
    const auto end = std::ranges::find(field, '\0');
    return std::string{field.begin(), end};
}

// --- Plug-in encodings --------------------------------------------------------------------

[[nodiscard]] AlgorithmInit decode(AX_U32 sensor, AX_SNS_HDR_MODE_E hdr, AX_BAYER_PATTERN_E bayer, AX_U32 fps) noexcept {
    return AlgorithmInit{.sensor_id  = sensor,
                         .hdr_mode   = vin::sdk::hdr_mode_from_sdk(hdr),
                         .bayer      = vin::sdk::bayer_from_sdk(bayer),
                         .frame_rate = fps};
}

template <std::size_t N>
void write_fixed(const std::array<vin::UFixed<10>, N>& in, AX_U32 (&out)[N]) noexcept {
    std::ranges::transform(in, view(out).begin(), &vin::UFixed<10>::raw);
}

template <std::size_t N>
[[nodiscard]] std::array<vin::UFixed<10>, N> read_fixed(const AX_U32 (&in)[N]) noexcept {
    std::array<vin::UFixed<10>, N> out{};
    std::ranges::transform(view(in), out.begin(), [](AX_U32 v) { return vin::UFixed<10>{v}; });
    return out;
}

void encode(const AeResult& r, AX_ISP_AE_RESULT_T& out) noexcept {
    std::ranges::copy(r.integration_us, view(out.nIntTime).begin());
    write_fixed(r.again, out.nAgain);
    write_fixed(r.dgain, out.nDgain);
    out.nIspGain = r.isp_gain.raw;
    write_fixed(r.total_gain, out.nTotalGain);
    out.nHcgLcgMode  = static_cast<AX_U8>(std::to_underlying(r.hcg_lcg));
    out.nHcgLcgRatio = r.hcg_lcg_ratio.raw;
    write_fixed(r.hdr_ratio, out.nHdrRatio);
    out.nLux       = r.lux.raw;
    out.nMeanLuma  = r.mean_luma.raw;
    out.nAeStable  = r.stable ? 1U : 0U;
    out.eLFHdrMode = static_cast<AX_ISP_LFHDR_MODE_E>(r.long_frame);
    out.tAeStatAttr.bHistWeightUpdate = r.histogram_weights ? 1U : 0U;
    if (r.histogram_weights) {
        std::ranges::copy(*r.histogram_weights, view(out.tAeStatAttr.nHistWeight).begin());
    }
    out.nDynamicRange    = r.dynamic_range.raw;
    out.nAeOutPutHdrMode = r.output_mode == vin::HdrMode::linear ? 0U : 1U;
    out.nLinePeriod      = r.line_period_us;
}

[[nodiscard]] AeResult decode(const AX_ISP_AE_RESULT_T& in) noexcept {
    AeResult r{};
    std::ranges::copy(view(in.nIntTime), r.integration_us.begin());
    r.again         = read_fixed(in.nAgain);
    r.dgain         = read_fixed(in.nDgain);
    r.isp_gain      = {in.nIspGain};
    r.total_gain    = read_fixed(in.nTotalGain);
    r.hcg_lcg       = in.nHcgLcgMode <= 2 ? static_cast<vin::HcgLcg>(in.nHcgLcgMode) : vin::HcgLcg::unsupported;
    r.hcg_lcg_ratio = {in.nHcgLcgRatio};
    r.hdr_ratio     = read_fixed(in.nHdrRatio);
    r.lux           = {in.nLux};
    r.mean_luma     = {in.nMeanLuma};
    r.stable        = in.nAeStable != 0;
    r.long_frame    = in.eLFHdrMode >= AX_ISP_LFHDR_NORMAL_MODE && in.eLFHdrMode < AX_ISP_LFHDR_MODE_MAX
                          ? static_cast<LongFrameMode>(in.eLFHdrMode)
                          : LongFrameMode::normal;
    if (in.tAeStatAttr.bHistWeightUpdate != 0) {
        std::array<std::uint8_t, 256> w{};
        std::ranges::copy(view(in.tAeStatAttr.nHistWeight), w.begin());
        r.histogram_weights = w;
    }
    r.dynamic_range  = {in.nDynamicRange};
    r.output_mode    = in.nAeOutPutHdrMode == 0 ? vin::HdrMode::linear : vin::HdrMode::hdr2x;
    r.line_period_us = in.nLinePeriod;
    return r;
}

void encode(const AwbResult& r, AX_ISP_AWB_RESULT_T& out) noexcept {
    out.nGrGain    = r.gr.raw;
    out.nGbGain    = r.gb.raw;
    out.nRgain     = r.r.raw;
    out.nBgain     = r.b.raw;
    out.nColorTemp = r.color_temperature;
    out.nSatDiscnt = r.saturation_percent;
}

// --- User plug-in dispatch ------------------------------------------------------------------

/// The C callbacks carry only a pipe id, so user plug-ins are found here.
struct Plugins {
    std::mutex mutex;
    std::array<std::shared_ptr<AeCallbacks>, PipeId::limit> ae{};
    std::array<std::shared_ptr<AwbCallbacks>, PipeId::limit> awb{};
    std::array<std::shared_ptr<LscCallbacks>, PipeId::limit> lsc{};
};

Plugins& plugins() {
    static Plugins p;
    return p;
}

template <class Callbacks>
[[nodiscard]] std::shared_ptr<Callbacks> slot(std::array<std::shared_ptr<Callbacks>, PipeId::limit>& table, AX_U8 pipe) {
    const std::scoped_lock lock{plugins().mutex};
    return pipe < table.size() ? table.at(pipe) : nullptr;
}

constexpr AX_S32 plugin_failed = static_cast<AX_S32>(0x80010180U); // AX_ERR_ISP_FAILED

AX_S32 ae_init(AX_U8 pipe, AX_ISP_AE_INITATTR_T* init, AX_ISP_AE_RESULT_T* result) {
    auto cb = slot(plugins().ae, pipe);
    if (!cb || !cb->init || init == nullptr || result == nullptr) {
        return plugin_failed;
    }
    auto r = cb->init(*PipeId::of(pipe), decode(init->nSnsId, init->eSnsMode, init->eBayerPattern, init->nFrameRate));
    if (!r) {
        return plugin_failed;
    }
    encode(*r, *result);
    return 0;
}

AX_S32 ae_run(AX_U8 pipe, AX_ISP_AE_INPUT_INFO_T* input, AX_ISP_AE_RESULT_T* result) {
    auto cb = slot(plugins().ae, pipe);
    if (!cb || !cb->run || input == nullptr || result == nullptr) {
        return plugin_failed;
    }
    auto r = cb->run(*PipeId::of(pipe), sdk::view<Module::ae_statistics>(input->tAeStat), decode(*result));
    if (!r) {
        return plugin_failed;
    }
    encode(*r, *result);
    return 0;
}

AX_S32 ae_exit(AX_U8 pipe) {
    if (auto cb = slot(plugins().ae, pipe); cb && cb->exit) {
        cb->exit(*PipeId::of(pipe));
    }
    return 0;
}

AX_S32 ae_ctrl(AX_U8 pipe, AX_ISP_CTRL_CMD_E cmd, AX_ISP_AE_RESULT_T* result, AX_VOID* /*value*/) {
    auto cb = slot(plugins().ae, pipe);
    if (!cb || result == nullptr || cmd < AX_ISP_CTRL_SLEEP || cmd >= AX_ISP_CTRL_MAX) {
        return plugin_failed;
    }
    if (!cb->control) {
        return 0;
    }
    AeResult r = decode(*result);
    if (!cb->control(*PipeId::of(pipe), static_cast<IspControl>(cmd), r)) {
        return plugin_failed;
    }
    encode(r, *result);
    return 0;
}

AX_S32 awb_init(AX_U8 pipe, AX_ISP_AWB_INITATTR_T* init, AX_ISP_AWB_RESULT_T* result) {
    auto cb = slot(plugins().awb, pipe);
    if (!cb || !cb->init || init == nullptr || result == nullptr) {
        return plugin_failed;
    }
    auto r = cb->init(*PipeId::of(pipe), decode(init->nSnsId, init->eSnsMode, init->eBayerPattern, init->nFrameRate));
    if (!r) {
        return plugin_failed;
    }
    encode(*r, *result);
    return 0;
}

AX_S32 awb_run(AX_U8 pipe, AX_ISP_AWB_INPUT_INFO_T* input, AX_ISP_AWB_RESULT_T* result) {
    auto cb = slot(plugins().awb, pipe);
    if (!cb || !cb->run || input == nullptr || result == nullptr) {
        return plugin_failed;
    }
    const AwbInput in{.lux        = {input->nLux},
                      .mean_luma  = {input->nMeanLuma},
                      .statistics = sdk::view<Module::awb0_statistics>(input->tAwbStat)};
    auto r = cb->run(*PipeId::of(pipe), in);
    if (!r) {
        return plugin_failed;
    }
    encode(*r, *result);
    return 0;
}

AX_S32 awb_exit(AX_U8 pipe) {
    if (auto cb = slot(plugins().awb, pipe); cb && cb->exit) {
        cb->exit(*PipeId::of(pipe));
    }
    return 0;
}

[[nodiscard]] LscInput decode(const AX_ISP_LSC_INPUT_INFO_T& input) noexcept {
    LscInput out{};
    std::ranges::copy(input.uTotalGain, out.total_gain.begin());
    out.lux = input.uLux;
    out.color_temperature = input.uColorTemp;
    out.saturation = input.uSaturation;
    out.sequence = input.sLscStat.uSeqNum;
    out.timestamp = input.sLscStat.uTimestamp;
    const AX_LSC_GRID_STAT_T& stats = input.sLscStat.sLscGridStat;
    out.statistics.valid = stats.uValid != 0;
    out.statistics.rows = stats.uZoneRowSize;
    out.statistics.columns = stats.uZoneColumnSize;
    out.statistics.channels = stats.uChnNum;
    std::size_t index = 0;
    for (const auto& grid : stats.sGridStats) {
        std::ranges::copy(grid.uGridSum, out.statistics.grids.at(index).sum.begin());
        std::ranges::copy(grid.uGridNum, out.statistics.grids.at(index).count.begin());
        ++index;
    }
    return out;
}

[[nodiscard]] LscTable decode(const AX_ISP_LSC_TABLE_T& input) noexcept {
    LscTable out{};
    out.mesh_rows = input.nMeshRows;
    out.mesh_columns = input.nMeshCols;
    std::size_t row_index = 0;
    for (const auto& row : std::span{input.nRRMeshLut}) {
        std::ranges::copy(row, std::span{out.rr}.subspan(row_index * LscTable::columns, LscTable::columns).begin());
        ++row_index;
    }
    row_index = 0;
    for (const auto& row : std::span{input.nGRMeshLut}) {
        std::ranges::copy(row, std::span{out.gr}.subspan(row_index * LscTable::columns, LscTable::columns).begin());
        ++row_index;
    }
    row_index = 0;
    for (const auto& row : std::span{input.nGBMeshLut}) {
        std::ranges::copy(row, std::span{out.gb}.subspan(row_index * LscTable::columns, LscTable::columns).begin());
        ++row_index;
    }
    row_index = 0;
    for (const auto& row : std::span{input.nBBMeshLut}) {
        std::ranges::copy(row, std::span{out.bb}.subspan(row_index * LscTable::columns, LscTable::columns).begin());
        ++row_index;
    }
    return out;
}

void encode(const LscTable& input, AX_ISP_LSC_TABLE_T& out) noexcept {
    out.nMeshRows = input.mesh_rows;
    out.nMeshCols = input.mesh_columns;
    std::size_t row_index = 0;
    for (auto& row : std::span{out.nRRMeshLut}) {
        std::ranges::copy(std::span{input.rr}.subspan(row_index * LscTable::columns, LscTable::columns), row);
        ++row_index;
    }
    row_index = 0;
    for (auto& row : std::span{out.nGRMeshLut}) {
        std::ranges::copy(std::span{input.gr}.subspan(row_index * LscTable::columns, LscTable::columns), row);
        ++row_index;
    }
    row_index = 0;
    for (auto& row : std::span{out.nGBMeshLut}) {
        std::ranges::copy(std::span{input.gb}.subspan(row_index * LscTable::columns, LscTable::columns), row);
        ++row_index;
    }
    row_index = 0;
    for (auto& row : std::span{out.nBBMeshLut}) {
        std::ranges::copy(std::span{input.bb}.subspan(row_index * LscTable::columns, LscTable::columns), row);
        ++row_index;
    }
}

AX_S32 lsc_init(AX_U8 pipe, AX_ISP_LSC_TABLE_T* result) {
    auto cb = slot(plugins().lsc, pipe);
    if (!cb || !cb->init || result == nullptr || pipe >= PipeId::limit) {
        return plugin_failed;
    }
    try {
        LscTable table = decode(*result);
        auto ok = cb->init(*PipeId::of(pipe), table);
        if (!ok) {
            return plugin_failed;
        }
        encode(table, *result);
        return 0;
    } catch (...) {
        return plugin_failed;
    }
}

AX_S32 lsc_run(AX_U8 pipe, AX_ISP_LSC_INPUT_INFO_T input, AX_BOOL* update, AX_ISP_LSC_TABLE_T* result) {
    auto cb = slot(plugins().lsc, pipe);
    if (!cb || !cb->run || update == nullptr || result == nullptr || pipe >= PipeId::limit) {
        return plugin_failed;
    }
    try {
        bool should_update = *update != AX_FALSE;
        LscTable table = decode(*result);
        auto ok = cb->run(*PipeId::of(pipe), decode(input), should_update, table);
        if (!ok) {
            return plugin_failed;
        }
        *update = should_update ? AX_TRUE : AX_FALSE;
        encode(table, *result);
        return 0;
    } catch (...) {
        return plugin_failed;
    }
}

AX_S32 lsc_exit(AX_U8 pipe) {
    auto cb = slot(plugins().lsc, pipe);
    if (!cb || pipe >= PipeId::limit) {
        return plugin_failed;
    }
    try {
        if (cb->exit) {
            cb->exit(*PipeId::of(pipe));
        }
        return 0;
    } catch (...) {
        return plugin_failed;
    }
}

/// Undo steps of a staged bring-up, run in reverse.
class Rollback {
public:
    Rollback()                           = default;
    Rollback(const Rollback&)            = delete;
    Rollback& operator=(const Rollback&) = delete;
    Rollback(Rollback&&)                 = default;
    Rollback& operator=(Rollback&&)      = delete;
    ~Rollback() {
        for (auto& step : std::views::reverse(steps_)) {
            step();
        }
    }

    void add(std::move_only_function<void()> step) { steps_.push_back(std::move(step)); }

private:
    std::vector<std::move_only_function<void()>> steps_;
};

/// An undo step that reports its failure.
template <class Fn>
[[nodiscard]] std::move_only_function<void()> undo(std::string_view name, Fn fn) {
    return [name, fn]() mutable {
        if (const AX_S32 s = fn(); s != 0) {
            report_teardown_failure(name, s);
        }
    };
}

} // namespace

std::expected<IspVersion, std::string> version() {
    AX_ISP_VERSION_T v{};
    if (auto ok = check_status("AX_ISP_GetVersion", AX_ISP_GetVersion(&v)); !ok) {
        return std::unexpected(std::move(ok).error());
    }
    return IspVersion{.major      = v.nIspMajor,
                      .minor      = v.nIspMinor1,
                      .patch      = v.nIspMinor2,
                      .build_time = from_chars(view(v.szBuildTime)),
                      .name       = from_chars(view(v.szIspVersion))};
}

// --- IspPipe -------------------------------------------------------------------------------

struct IspPipe::State {
    State(vin::Pipe pipe, IspSetup setup, Rollback teardown) noexcept
        : pipe{std::move(pipe)}, setup{std::move(setup)}, teardown{std::move(teardown)} {}

    vin::Pipe pipe;
    IspSetup setup; // keeps sensors and plug-ins alive
    Rollback teardown;
};

class IspAccess {
public:
    static std::shared_ptr<const void> keep(const IspPipe& isp) noexcept { return isp.state_; }
};

std::expected<IspPipe, std::string> IspPipe::create(const vin::Pipe& pipe, IspSetup setup) {
    const std::uint8_t p = pipe.id().value();
    Rollback done;
    auto step = [&](std::string_view name, AX_S32 status) { return check_status(name, status); };

    if (auto ok = step("AX_ISP_Create", AX_ISP_Create(p)); !ok) {
        return std::unexpected(std::move(ok).error());
    }
    done.add(undo("AX_ISP_Destroy", [p] { return AX_ISP_Destroy(p); }));

    // AE
    if (setup.ae.sensor_) {
        if (setup.ae.sensor_->pipe() != pipe.id()) {
            return std::unexpected(std::format("AX_ISP_ALG_AeRegisterSensor: sensor on pipe {} for ISP pipe {}",
                                               setup.ae.sensor_->pipe().value(), p));
        }
        if (auto ok = step("AX_ISP_ALG_AeRegisterSensor",
                           AX_ISP_ALG_AeRegisterSensor(p, sdk::table(setup.ae.sensor_->driver())));
            !ok) {
            return std::unexpected(std::move(ok).error());
        }
        done.add(undo("AX_ISP_ALG_AeUnRegisterSensor", [p] { return AX_ISP_ALG_AeUnRegisterSensor(p); }));
        AX_ISP_AE_REGFUNCS_T funcs{AX_ISP_ALG_AeInit, AX_ISP_ALG_AeRun, AX_ISP_ALG_AeDeInit, AX_ISP_ALG_AeCtrl};
        if (auto ok = step("AX_ISP_RegisterAeLibCallback", AX_ISP_RegisterAeLibCallback(p, &funcs)); !ok) {
            return std::unexpected(std::move(ok).error());
        }
        done.add(undo("AX_ISP_UnRegisterAeLibCallback", [p] { return AX_ISP_UnRegisterAeLibCallback(p); }));
    } else if (setup.ae.user_) {
        {
            const std::scoped_lock lock{plugins().mutex};
            if (plugins().ae.at(p)) {
                return std::unexpected(std::format("AX_ISP_RegisterAeLibCallback: pipe {} already has a user AE", p));
            }
            plugins().ae.at(p) = setup.ae.user_;
        }
        done.add([p] {
            const std::scoped_lock lock{plugins().mutex};
            plugins().ae.at(p).reset();
        });
        AX_ISP_AE_REGFUNCS_T funcs{ae_init, ae_run, ae_exit, ae_ctrl};
        if (auto ok = step("AX_ISP_RegisterAeLibCallback", AX_ISP_RegisterAeLibCallback(p, &funcs)); !ok) {
            return std::unexpected(std::move(ok).error());
        }
        done.add(undo("AX_ISP_UnRegisterAeLibCallback", [p] { return AX_ISP_UnRegisterAeLibCallback(p); }));
    }

    // AWB
    if (setup.awb.builtin_ || setup.awb.user_) {
        AX_ISP_AWB_REGFUNCS_T funcs{AX_ISP_ALG_AwbInit, AX_ISP_ALG_AwbRun, AX_ISP_ALG_AwbDeInit};
        if (setup.awb.user_) {
            {
                const std::scoped_lock lock{plugins().mutex};
                if (plugins().awb.at(p)) {
                    return std::unexpected(
                        std::format("AX_ISP_RegisterAwbLibCallback: pipe {} already has a user AWB", p));
                }
                plugins().awb.at(p) = setup.awb.user_;
            }
            done.add([p] {
                const std::scoped_lock lock{plugins().mutex};
                plugins().awb.at(p).reset();
            });
            funcs = AX_ISP_AWB_REGFUNCS_T{awb_init, awb_run, awb_exit};
        }
        if (auto ok = step("AX_ISP_RegisterAwbLibCallback", AX_ISP_RegisterAwbLibCallback(p, &funcs)); !ok) {
            return std::unexpected(std::move(ok).error());
        }
        done.add(undo("AX_ISP_UnRegisterAwbLibCallback", [p] { return AX_ISP_UnRegisterAwbLibCallback(p); }));
    }

    if (setup.lsc.user_) {
        {
            const std::scoped_lock lock{plugins().mutex};
            if (plugins().lsc.at(p)) {
                return std::unexpected(std::format("AX_ISP_RegisterLscLibCallback: pipe {} already has user LSC", p));
            }
            plugins().lsc.at(p) = setup.lsc.user_;
        }
        done.add([p] {
            const std::scoped_lock lock{plugins().mutex};
            plugins().lsc.at(p).reset();
        });
        AX_ISP_LSC_REGFUNCS_T funcs{lsc_init, lsc_run, lsc_exit};
        if (auto ok = step("AX_ISP_RegisterLscLibCallback", AX_ISP_RegisterLscLibCallback(p, &funcs)); !ok) {
            return std::unexpected(std::move(ok).error());
        }
        done.add(undo("AX_ISP_UnRegisterLscLibCallback", [p] { return AX_ISP_UnRegisterLscLibCallback(p); }));
    }

    if (setup.tuning_file) {
        if (auto ok = step("AX_ISP_LoadBinParams", AX_ISP_LoadBinParams(p, setup.tuning_file->c_str())); !ok) {
            return std::unexpected(std::format("{} ({})", ok.error(), *setup.tuning_file));
        }
    }

    if (auto ok = step("AX_ISP_Open", AX_ISP_Open(p)); !ok) {
        return std::unexpected(std::move(ok).error());
    }
    done.add(undo("AX_ISP_Close", [p] { return AX_ISP_Close(p); }));

    return IspPipe{std::make_shared<const State>(pipe, std::move(setup), std::move(done))};
}

PipeId IspPipe::id() const noexcept { return state_->pipe.id(); }
const vin::Pipe& IspPipe::pipe() const noexcept { return state_->pipe; }

std::expected<vin::Active, std::string> IspPipe::start() const {
    const std::uint8_t p = id().value();
    return vin::sdk::switch_on(state_, "AX_ISP_Start", AX_ISP_Start(p), [p] { return AX_ISP_Stop(p); }, "AX_ISP_Stop");
}

std::expected<void, std::string> IspPipe::run_once() const {
    return check_status("AX_ISP_RunOnce", AX_ISP_RunOnce(id().value()));
}

std::expected<vin::Wait, std::string> IspPipe::wait_irq(IspIrq irq, Timeout timeout) const {
    const AX_S32 s = AX_ISP_GetIrqTimeOut(id().value(), static_cast<AX_IRQ_TYPE_E>(irq), timeout.sdk_milliseconds());
    if (s == 0) {
        return vin::Wait::fired;
    }
    if ((static_cast<std::uint32_t>(s) & 0xFFU) == AX_ERR_TIMED_OUT) {
        return vin::Wait::timed_out;
    }
    return std::unexpected(call_failed("AX_ISP_GetIrqTimeOut", s));
}

std::expected<void, std::string> IspPipe::set_black_level(std::uint16_t level) const {
    const AX_ISP_PUB_ATTR_T a{level};
    return check_status("AX_ISP_SetPubAttr", AX_ISP_SetPubAttr(id().value(), &a));
}

std::expected<std::uint16_t, std::string> IspPipe::black_level() const {
    AX_ISP_PUB_ATTR_T a{};
    if (auto ok = check_status("AX_ISP_GetPubAttr", AX_ISP_GetPubAttr(id().value(), &a)); !ok) {
        return std::unexpected(std::move(ok).error());
    }
    return a.nSnsDefaultBlackLevel;
}

std::expected<void, std::string> IspPipe::set_dependency(const std::optional<Dependency>& dependency) const {
    AX_ISP_DEPEND_ATTR_T a{};
    a.nDependPipeId = dependency ? dependency->source.value() : 0U;
    a.eDependMode   = dependency ? AX_ISP_DEPEND_PIPE_MODE0 : AX_ISP_DEPEND_PIPE_NONE;
    return check_status("AX_ISP_SetDependAttr", AX_ISP_SetDependAttr(id().value(), &a));
}

std::expected<std::optional<Dependency>, std::string> IspPipe::dependency() const {
    AX_ISP_DEPEND_ATTR_T a{};
    if (auto ok = check_status("AX_ISP_GetDependAttr", AX_ISP_GetDependAttr(id().value(), &a)); !ok) {
        return std::unexpected(std::move(ok).error());
    }
    switch (a.eDependMode) {
    case AX_ISP_DEPEND_PIPE_NONE: return std::nullopt;
    case AX_ISP_DEPEND_PIPE_MODE0:
        if (const auto source = PipeId::of(a.nDependPipeId)) {
            return Dependency{*source};
        }
        break;
    }
    return std::unexpected(std::format("AX_ISP_GetDependAttr: mode {} pipe {}", static_cast<int>(a.eDependMode),
                                       a.nDependPipeId));
}

std::expected<void, std::string> IspPipe::set_thread_schedule(const ThreadSchedule& schedule) const {
    const AX_ISP_THREAD_SCHED_T s{std::to_underlying(schedule.policy), schedule.priority};
    return check_status("AX_ISP_SetThreadSched", AX_ISP_SetThreadSched(id().value(), &s));
}

std::expected<ThreadSchedule, std::string> IspPipe::thread_schedule() const {
    AX_ISP_THREAD_SCHED_T s{};
    if (auto ok = check_status("AX_ISP_GetThreadSched", AX_ISP_GetThreadSched(id().value(), &s)); !ok) {
        return std::unexpected(std::move(ok).error());
    }
    if (s.nPolicy > 2) {
        return std::unexpected(std::format("AX_ISP_GetThreadSched: policy {}", s.nPolicy));
    }
    return ThreadSchedule{.policy = static_cast<SchedulingPolicy>(s.nPolicy), .priority = s.nPriority};
}

// --- Lens actuators --------------------------------------------------------------------------

namespace {

struct LensHold {
    std::shared_ptr<const void> vin;
    std::shared_ptr<const void> driver;
};

} // namespace

std::expected<vin::Active, std::string> attach_iris(const vin::Vin& vin, PipeId pipe, const IrisDriver& driver) {
    const std::uint8_t p = pipe.value();
    auto keep = std::make_shared<const LensHold>(vin::sdk::keepalive(vin), sdk::keepalive(driver));
    return vin::sdk::switch_on(std::move(keep), "AX_ISP_ALG_AeRegisterLensIris",
                               AX_ISP_ALG_AeRegisterLensIris(p, sdk::table(driver)),
                               [p] { return AX_ISP_ALG_AeUnRegisterLensIris(p); }, "AX_ISP_ALG_AeUnRegisterLensIris");
}

std::expected<vin::Active, std::string> attach_af_lens(const vin::Vin& vin, PipeId pipe, const AfLensDriver& driver) {
    const std::uint8_t p = pipe.value();
    auto keep = std::make_shared<const LensHold>(vin::sdk::keepalive(vin), sdk::keepalive(driver));
    return vin::sdk::switch_on(std::move(keep), "AX_ISP_ALG_CAfRegisterLensAf",
                               AX_ISP_ALG_CAfRegisterLensAf(p, sdk::table(driver)),
                               [p] { return AX_ISP_ALG_CAfUnRegisterLensAf(p); }, "AX_ISP_ALG_CAfUnRegisterLensAf");
}

} // namespace axera::isp
