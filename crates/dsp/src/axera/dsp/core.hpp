#pragma once

// The two Vision DSP cores (`ax_dsp_api.h`): power, firmware, and the
// command/reply mailbox that firmware operators are driven through.

#include <axera/sys/sys.hpp>

#include <array>
#include <cstdint>
#include <expected>
#include <filesystem>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace axera::dsp {

enum class CoreId : std::uint8_t { dsp0, dsp1 };

/// Memory a firmware segment is loaded into (`AX_DSP_MEM_TYPE_E`).
enum class Region : std::uint8_t { iram, sram, itcm, dtcm, dtcm2 };

struct FirmwareSegment {
    Region region;
    std::filesystem::path file;

    friend bool operator==(const FirmwareSegment&, const FirmwareSegment&) = default;
};

/// What a core runs: segments loaded in order, each region at most once.
class Firmware {
public:
    /// The layout every Axera image uses: an SRAM image and an ITCM image
    /// (`/opt/data/dsp/sram.bin`, `/opt/data/dsp/itcm.bin` on the board).
    [[nodiscard]] static Firmware standard(std::filesystem::path sram, std::filesystem::path itcm) {
        return Firmware{{{Region::sram, std::move(sram)}, {Region::itcm, std::move(itcm)}}};
    }

    /// `nullopt` when `segments` is empty or names a region twice.
    [[nodiscard]] static std::optional<Firmware> of(std::vector<FirmwareSegment> segments);

    [[nodiscard]] const std::vector<FirmwareSegment>& segments() const noexcept { return segments_; }

private:
    explicit Firmware(std::vector<FirmwareSegment> segments) noexcept : segments_{std::move(segments)} {}

    std::vector<FirmwareSegment> segments_;
};

/// Scheduling class of a submitted command (`AX_DSP_PRI_E`). Each class has
/// its own queue of 32 commands on each core, but it does not reorder work:
/// with the board's firmware, commands complete in submission order across
/// classes (measured: 8 at p0 submitted after 8 at p3 finish after them, and
/// the other way round).
enum class Priority : std::uint8_t { p0, p1, p2, p3 };

/// A command word of the firmware protocol (`AX_DSP_CMD_E`). Open: firmware
/// defines its own commands from `user` up, see `user_command`.
enum class Command : std::uint32_t {
    init               = 0x0,
    exit               = 0x1,
    sleep              = 0x2,
    power_off          = 0x3,
    log_level          = 0x4,
    fbcdc_change       = 0x5,
    test_copy          = 0x6,
    test_gaussian_blur = 0x7,
    test_add           = 0x8,
    operator_base      = 0x20,
    operator_resize    = 0x21,
    user               = 0x1000,
};

[[nodiscard]] constexpr Command user_command(std::uint16_t n) noexcept {
    return Command{std::to_underlying(Command::user) + n};
}

/// One mailbox message (`AX_DSP_MESSAGE_T`), in either direction. The
/// firmware defines what the six body words mean; addresses travel as
/// low/high word pairs, see `address_words`. The SDK's message id is not
/// here: `AX_DSP_PRC` overwrites whatever the caller puts there (measured).
struct Message {
    Command command;
    std::array<std::uint32_t, 6> body{};

    friend bool operator==(const Message&, const Message&) = default;
};

/// `{low, high}` 32-bit words of a physical address, as message bodies carry them.
[[nodiscard]] constexpr std::array<std::uint32_t, 2> address_words(PhysAddr addr) noexcept {
    const auto a = std::to_underlying(addr);
    return {static_cast<std::uint32_t>(a & 0xFFFF'FFFFU), static_cast<std::uint32_t>(a >> 32U)};
}

/// Frame buffer compression layer parameters (`AX_DSP_FBCDC_PARAM`).
struct FbcdcParams {
    std::uint32_t zero_bits_count;
    std::uint32_t compression_level;
    std::uint32_t pixel_format;
    std::uint32_t tile_width;
    std::uint32_t layer;
    std::uint32_t layer_start_high;
    std::uint32_t layer_start_low;
    std::uint32_t layer_end_high;
    std::uint32_t layer_end_low;
    std::uint32_t subimage_subtiles_per_row;
    std::uint32_t subtiles_per_row;
    std::uint32_t subimage_subtile_start_x;
    std::uint32_t tile_rows;

    friend bool operator==(const FbcdcParams&, const FbcdcParams&) = default;
};

class Job;

/// A powered, running DSP core with firmware loaded (`AX_DSP_PowerOn`,
/// `AX_DSP_LoadBin`, `AX_DSP_EnableCore`; `AX_DSP_DisableCore` and
/// `AX_DSP_PowerOff` when the last handle goes).
///
/// A shared handle: copies share the core, which stays up while any copy,
/// `Job` or `Cv` does. At most one boot per core per process: powering a
/// core that is already on fails and leaves it unable to take commands
/// (measured), so `boot` refuses a core this process already runs.
class Core {
public:
    /// Power the core, load `firmware`, start it. Commands are accepted as
    /// soon as this returns (measured: no settling delay needed).
    [[nodiscard]] static std::expected<Core, std::string> boot(const Sys& sys, CoreId id, const Firmware& firmware);

    Core(const Core&)            = default;
    Core& operator=(const Core&) = default;
    ~Core()                      = default;

    [[nodiscard]] CoreId id() const noexcept;
    [[nodiscard]] const Sys& sys() const noexcept;

    /// Queue `message` (`AX_DSP_PRC`). `nullopt` when the priority's queue
    /// already holds 32 commands not yet collected by `Job::wait`/`poll`.
    [[nodiscard]] std::expected<std::optional<Job>, std::string> submit(const Message& message, Priority priority) const;

    /// Configure the core's frame buffer compressor and decompressor
    /// (`AX_DSP_SetFBC`, `AX_DSP_SetFBDC`, `AX_DSP_EnableFBCDC`): each is
    /// enabled with the given parameters, or disabled when absent.
    [[nodiscard]] std::expected<void, std::string>
        configure_compression(const std::optional<FbcdcParams>& encoder, const std::optional<FbcdcParams>& decoder) const;

    friend bool operator==(const Core&, const Core&) = default;

private:
    friend class Job;
    struct State;

    explicit Core(std::shared_ptr<const State> state) noexcept : state_{std::move(state)} {}

    std::shared_ptr<const State> state_;
};

/// A submitted command. Its reply is collected once and then kept, so
/// `wait`/`poll` may be called any number of times from any copy; a job
/// dropped uncollected is collected (blocking) by its destructor, which
/// frees its queue slot.
class Job {
public:
    Job(const Job&)            = default;
    Job& operator=(const Job&) = default;
    ~Job()                     = default;

    /// Block until the firmware replies (`AX_DSP_Query`, blocking).
    [[nodiscard]] std::expected<Message, std::string> wait() const;

    /// The reply if the firmware has sent it (`AX_DSP_Query`, non-blocking).
    [[nodiscard]] std::expected<std::optional<Message>, std::string> poll() const;

    [[nodiscard]] const Core& core() const noexcept;

private:
    friend class Core;
    struct State;

    explicit Job(std::shared_ptr<State> state) noexcept : state_{std::move(state)} {}

    std::shared_ptr<State> state_;
};

} // namespace axera::dsp
