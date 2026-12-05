#include <axera/dsp/core.hpp>
#include <axera/dsp/status.hpp>
#include <axera/sys/status.hpp>
#include <axera/sys/sys.hpp>

#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <format>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <ax_dsp_api.h>

namespace axera::dsp {

namespace {

static_assert(static_cast<int>(CoreId::dsp1) == AX_DSP_ID_1);
static_assert(static_cast<int>(Region::dtcm2) == AX_DSP_MEM_TYPE_DTCM_2);
static_assert(static_cast<int>(Priority::p3) == AX_DSP_PRI_3);
static_assert(std::to_underlying(Command::test_add) == AX_DSP_CMD_TEST_ADD);
static_assert(std::to_underlying(Command::operator_resize) == AX_DSP_CMD_OPERATOR_RESIZE);
static_assert(std::to_underlying(Command::user) == AX_DSP_CMD_USER);

[[nodiscard]] constexpr AX_DSP_ID_E to_sdk(CoreId id) noexcept { return static_cast<AX_DSP_ID_E>(std::to_underlying(id)); }

/// `AX_DSP_MESSAGE_T` with its body as a `std::array`, for `bit_cast`.
struct WireMessage {
    std::uint32_t command;
    std::uint32_t id;
    std::array<std::uint32_t, 6> body;
};
static_assert(sizeof(WireMessage) == sizeof(AX_DSP_MESSAGE_T));
static_assert(offsetof(AX_DSP_MESSAGE_T, u32Body) == offsetof(WireMessage, body));

[[nodiscard]] AX_DSP_MESSAGE_T to_sdk(const Message& m) noexcept {
    return std::bit_cast<AX_DSP_MESSAGE_T>(WireMessage{std::to_underlying(m.command), 0, m.body});
}

[[nodiscard]] Message from_sdk(const AX_DSP_MESSAGE_T& m) noexcept {
    const auto wire = std::bit_cast<WireMessage>(m);
    return {.command = Command{wire.command}, .body = wire.body};
}

[[nodiscard]] AX_DSP_FBCDC_PARAM to_sdk(const FbcdcParams& p) noexcept {
    return {p.zero_bits_count,
            p.compression_level,
            p.pixel_format,
            p.tile_width,
            p.layer,
            p.layer_start_high,
            p.layer_start_low,
            p.layer_end_high,
            p.layer_end_low,
            p.subimage_subtiles_per_row,
            p.subtiles_per_row,
            p.subimage_subtile_start_x,
            p.tile_rows};
}

/// Cores this process has booted. Guarded by one mutex; a slot is freed by
/// the core's teardown, after the core is off.
struct BootRegistry {
    std::mutex mutex;
    std::array<bool, 2> booted{};
};

BootRegistry& boot_registry() noexcept {
    static BootRegistry instance;
    return instance;
}

void shut_down(AX_DSP_ID_E id, bool enabled) noexcept {
    if (enabled) {
        if (const AX_S32 s = AX_DSP_DisableCore(id); s != 0) {
            report_teardown_failure("AX_DSP_DisableCore", s);
        }
    }
    if (const AX_S32 s = AX_DSP_PowerOff(id); s != 0) {
        report_teardown_failure("AX_DSP_PowerOff", s);
    }
}

} // namespace

// --- Firmware ------------------------------------------------------------------------

std::optional<Firmware> Firmware::of(std::vector<FirmwareSegment> segments) {
    if (segments.empty()) {
        return std::nullopt;
    }
    std::array<bool, 5> seen{};
    for (const FirmwareSegment& s : segments) {
        const auto index = std::to_underlying(s.region);
        if (index >= seen.size() || s.file.empty()) {
            return std::nullopt;
        }
        auto& slot = seen[index];
        if (slot) {
            return std::nullopt;
        }
        slot = true;
    }
    return Firmware{std::move(segments)};
}

// --- Core ----------------------------------------------------------------------------

struct Core::State {
    State(const Sys& sys, CoreId id) noexcept : sys{sys}, id{id} {}
    State(const State&)            = delete;
    State& operator=(const State&) = delete;

    ~State() {
        shut_down(to_sdk(id), true);
        const std::scoped_lock lock{boot_registry().mutex};
        boot_registry().booted.at(std::to_underlying(id)) = false;
    }

    Sys sys;
    CoreId id;
};

std::expected<Core, std::string> Core::boot(const Sys& sys, CoreId id, const Firmware& firmware) {
    BootRegistry& registry = boot_registry();
    {
        const std::scoped_lock lock{registry.mutex};
        bool& slot = registry.booted.at(std::to_underlying(id));
        if (slot) {
            return std::unexpected(std::format("DSP{} is already running in this process", std::to_underlying(id)));
        }
        slot = true;
    }
    const auto release_slot = [&registry, id] {
        const std::scoped_lock lock{registry.mutex};
        registry.booted.at(std::to_underlying(id)) = false;
    };

    const AX_DSP_ID_E sdk_id = to_sdk(id);
    if (auto ok = check_dsp("AX_DSP_PowerOn", AX_DSP_PowerOn(sdk_id)); !ok) {
        release_slot();
        return std::unexpected(std::move(ok).error());
    }
    for (const FirmwareSegment& segment : firmware.segments()) {
        const AX_S32 status = AX_DSP_LoadBin(
            sdk_id, segment.file.c_str(), static_cast<AX_DSP_MEM_TYPE_E>(std::to_underlying(segment.region)));
        if (auto ok = check_dsp("AX_DSP_LoadBin", status); !ok) {
            shut_down(sdk_id, false);
            release_slot();
            return std::unexpected(std::format("{} ({})", ok.error(), segment.file.string()));
        }
    }
    if (auto ok = check_dsp("AX_DSP_EnableCore", AX_DSP_EnableCore(sdk_id)); !ok) {
        shut_down(sdk_id, false);
        release_slot();
        return std::unexpected(std::move(ok).error());
    }
    return Core{std::make_shared<const State>(sys, id)};
}

CoreId Core::id() const noexcept { return state_->id; }
const Sys& Core::sys() const noexcept { return state_->sys; }

std::expected<void, std::string> Core::configure_compression(
    const std::optional<FbcdcParams>& encoder, const std::optional<FbcdcParams>& decoder) const {
    const AX_DSP_ID_E id = to_sdk(state_->id);
    if (encoder) {
        AX_DSP_FBCDC_PARAM p = to_sdk(*encoder);
        if (auto ok = check_dsp("AX_DSP_SetFBC", AX_DSP_SetFBC(id, &p)); !ok) {
            return ok;
        }
    }
    if (decoder) {
        AX_DSP_FBCDC_PARAM p = to_sdk(*decoder);
        if (auto ok = check_dsp("AX_DSP_SetFBDC", AX_DSP_SetFBDC(id, &p)); !ok) {
            return ok;
        }
    }
    return check_dsp(
        "AX_DSP_EnableFBCDC",
        AX_DSP_EnableFBCDC(id, encoder ? AX_TRUE : AX_FALSE, decoder ? AX_TRUE : AX_FALSE));
}

// --- Job -----------------------------------------------------------------------------

struct Job::State {
    State(Core core, AX_DSP_HANDLE handle) noexcept : core{std::move(core)}, handle{handle} {}
    State(const State&)            = delete;
    State& operator=(const State&) = delete;

    ~State() {
        if (!reply) {
            AX_DSP_MESSAGE_T m{};
            if (const AX_S32 s = AX_DSP_Query(to_sdk(core.id()), handle, &m, AX_TRUE); s != 0) {
                report_teardown_failure("AX_DSP_Query", s);
            }
        }
    }

    /// One query; `nullopt` when non-blocking and not finished yet.
    std::expected<std::optional<Message>, std::string> query(AX_BOOL block) {
        const std::scoped_lock lock{mutex};
        if (reply) {
            return reply;
        }
        AX_DSP_MESSAGE_T m{};
        const AX_S32 status = AX_DSP_Query(to_sdk(core.id()), handle, &m, block);
        if (block == AX_FALSE && status == static_cast<AX_S32>(AX_DSP_QUERY_TIMEOUT_FAIL)) {
            return std::nullopt;
        }
        if (auto ok = check_dsp("AX_DSP_Query", status); !ok) {
            return std::unexpected(std::move(ok).error());
        }
        reply = from_sdk(m);
        return reply;
    }

    Core core;
    AX_DSP_HANDLE handle;
    std::mutex mutex;
    std::optional<Message> reply; // set once, by the query that collects it
};

std::expected<std::optional<Job>, std::string> Core::submit(const Message& message, Priority priority) const {
    const AX_DSP_MESSAGE_T m = to_sdk(message);
    AX_DSP_HANDLE handle     = -1;
    const AX_S32 status =
        AX_DSP_PRC(&handle, &m, to_sdk(state_->id), static_cast<AX_DSP_PRI_E>(std::to_underlying(priority)));
    if (status == static_cast<AX_S32>(AX_DSP_BUSY)) {
        return std::nullopt;
    }
    if (auto ok = check_dsp("AX_DSP_PRC", status); !ok) {
        return std::unexpected(std::move(ok).error());
    }
    return Job{std::make_shared<Job::State>(*this, handle)};
}

std::expected<Message, std::string> Job::wait() const {
    return state_->query(AX_TRUE).transform([](const std::optional<Message>& m) { return *m; });
}

std::expected<std::optional<Message>, std::string> Job::poll() const { return state_->query(AX_FALSE); }

const Core& Job::core() const noexcept { return state_->core; }

} // namespace axera::dsp
