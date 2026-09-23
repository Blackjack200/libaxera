#pragma once

#include <chrono>
#include <cstdint>
#include <expected>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace axera {

/// Bus address inside CMM. A newtype, not a validated type: it only keeps
/// physical addresses from being mixed up with sizes or offsets.
enum class PhysAddr : std::uint64_t {};

/// The SDK presentation timestamp: microseconds since the PTS base.
///
/// A clock *tag* only. It has no `now()`, because reading it needs a live SYS;
/// see `Sys::pts()`.
struct PtsClock {
    using rep        = std::int64_t;
    using period     = std::micro;
    using duration   = std::chrono::duration<rep, period>;
    using time_point = std::chrono::time_point<PtsClock, duration>;
};

/// A correction small enough for `AX_SYS_SyncPTS`, which rejects any target
/// 1 ms or more away from the current PTS (measured on AX650: +/-990 us
/// accepted, +/-1010 us rejected). Larger offsets are a rebase, not a sync;
/// use `Sys::init_pts_base` for those.
class PtsNudge {
public:
    static constexpr PtsClock::duration limit{1000};

    /// `nullopt` when `|offset| >= limit`.
    [[nodiscard]] static constexpr std::optional<PtsNudge> of(PtsClock::duration offset) noexcept {
        if (offset <= -limit || offset >= limit) {
            return std::nullopt;
        }
        return PtsNudge{offset};
    }

    [[nodiscard]] constexpr PtsClock::duration offset() const noexcept { return offset_; }

private:
    explicit constexpr PtsNudge(PtsClock::duration offset) noexcept : offset_{offset} {}

    PtsClock::duration offset_;
};

enum class LogLevel : std::uint8_t {
    emergency,
    alert,
    critical,
    error,
    warn,
    notice,
    info,
    debug,
};

enum class LogTarget : std::uint8_t {
    standard_error,
    syslog,
    discard,
};

/// Whether a CPU mapping goes through the data cache. Only cached mappings
/// need (and have) explicit flush/invalidate.
enum class Caching : std::uint8_t {
    uncached,
    cached,
};

/// The SoC variant (`AX_SYS_GetChipType`); values are the SDK codes.
enum class Chip : std::uint8_t {
    ax650a = 1,
    ax650n = 2,
    ax650c = 3,
    ax750  = 4,
};

class Sys;

/// One CMM partition as carved by the boot-time memory layout.
///
/// Only `Sys::partitions()` makes these, so every `Partition` names a
/// partition that exists; APIs that take one cannot be given a bad name.
class Partition {
public:
    [[nodiscard]] const std::string& name() const noexcept { return name_; }
    [[nodiscard]] PhysAddr base() const noexcept { return base_; }
    [[nodiscard]] std::uint64_t size_bytes() const noexcept { return size_bytes_; }

    friend bool operator==(const Partition&, const Partition&) = default;

private:
    friend class Sys;

    Partition(std::string name, PhysAddr base, std::uint64_t size_bytes)
        : name_{std::move(name)}, base_{base}, size_bytes_{size_bytes} {}

    std::string name_;
    PhysAddr base_;
    std::uint64_t size_bytes_;
};

/// CMM occupancy (`AX_SYS_MemQueryStatus`, reported by the SDK in KiB).
struct CmmStatus {
    std::uint64_t total_bytes;
    std::uint64_t remaining_bytes;
    std::uint32_t block_count;
};

/// What CMM knows about a physical address inside one of its allocations
/// (`AX_SYS_MemGetBlockInfoByPhy`).
struct CmmLocation {
    Caching caching;           // of the allocation's primary mapping
    std::uint32_t bytes_to_end; // from the address to the end of its allocation
};

/// Proof that `AX_SYS_Init` has succeeded and SYS stays initialized.
///
/// Every other SDK facility takes a `Sys`, so "module used before SYS init"
/// cannot be written. SYS is deinitialized when the last `Sys` from the last
/// `acquire()` is gone; acquisition and release are serialized, so a release
/// racing a fresh `acquire()` cannot deinit a SYS that was just handed out.
///
/// `Sys` is a shared handle: copies share the same lifetime. It deliberately
/// has no move constructor (moves copy), so no `Sys` is ever empty.
class Sys {
public:
    [[nodiscard]] static std::expected<Sys, std::string> acquire();

    Sys(const Sys&)            = default;
    Sys& operator=(const Sys&) = default;
    ~Sys()                     = default;

    [[nodiscard]] std::expected<Chip, std::string> chip() const;

    /// Current PTS.
    [[nodiscard]] std::expected<PtsClock::time_point, std::string> pts() const;

    /// Set the current PTS to `now` (`AX_SYS_InitPTSBase`).
    [[nodiscard]] std::expected<void, std::string> init_pts_base(PtsClock::time_point now) const;

    /// Shift the PTS by `nudge` (`AX_SYS_SyncPTS` on current PTS + offset),
    /// for tracking an external time source. Can still fail if this thread is
    /// preempted between reading the PTS and the SDK's own range check.
    [[nodiscard]] std::expected<void, std::string> nudge_pts(PtsNudge nudge) const;

    [[nodiscard]] std::expected<void, std::string> set_log_level(LogLevel level) const;
    [[nodiscard]] std::expected<void, std::string> set_log_target(LogTarget target) const;

    [[nodiscard]] std::expected<std::vector<Partition>, std::string> partitions() const;

    /// The partition named `name`, if the layout has one. The bridge from
    /// SDK-reported names (e.g. `partition_of`) back to `Partition`.
    [[nodiscard]] std::expected<std::optional<Partition>, std::string>
        partition_named(std::string_view name) const;

    [[nodiscard]] std::expected<CmmStatus, std::string> cmm_status() const;

    /// `nullopt` when `addr` is not inside a CMM allocation (`AX_SYS_MemAlloc*`;
    /// pool blocks are not CMM allocations and are not found here).
    [[nodiscard]] std::expected<std::optional<CmmLocation>, std::string> locate(PhysAddr addr) const;

private:
    struct Lifetime;

    explicit Sys(std::shared_ptr<const Lifetime> lifetime) noexcept;

    std::shared_ptr<const Lifetime> lifetime_;
};

} // namespace axera
