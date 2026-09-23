#include <axera/sys/interop.hpp>
#include <axera/sys/status.hpp>
#include <axera/sys/sys.hpp>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <format>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <ax_sys_api.h>

namespace axera {

namespace {

/// Number of live `Sys::Lifetime`s. Init on 0 -> 1, Deinit on 1 -> 0, both
/// under the same lock, so a release can never deinit a SYS that a concurrent
/// `acquire()` just handed out.
struct Registry {
    std::mutex mutex;
    std::size_t users = 0;
};

Registry& registry() noexcept {
    static Registry instance;
    return instance;
}

[[nodiscard]] constexpr AX_LOG_LEVEL_E to_sdk(LogLevel level) noexcept {
    switch (level) {
    case LogLevel::emergency: return SYS_LOG_EMERGENCY;
    case LogLevel::alert: return SYS_LOG_ALERT;
    case LogLevel::critical: return SYS_LOG_CRITICAL;
    case LogLevel::error: return SYS_LOG_ERROR;
    case LogLevel::warn: return SYS_LOG_WARN;
    case LogLevel::notice: return SYS_LOG_NOTICE;
    case LogLevel::info: return SYS_LOG_INFO;
    case LogLevel::debug: return SYS_LOG_DEBUG;
    }
    std::unreachable();
}

[[nodiscard]] constexpr AX_LOG_TARGET_E to_sdk(LogTarget target) noexcept {
    switch (target) {
    case LogTarget::standard_error: return SYS_LOG_TARGET_STDERR;
    case LogTarget::syslog: return SYS_LOG_TARGET_SYSLOG;
    case LogTarget::discard: return SYS_LOG_TARGET_NULL;
    }
    std::unreachable();
}

/// PTS values are unsigned on the SDK side. The only representable `PtsClock`
/// value the SDK cannot take is one before the base.
[[nodiscard]] std::expected<AX_U64, std::string> to_sdk(PtsClock::time_point t) {
    const PtsClock::rep us = t.time_since_epoch().count();
    if (us < 0) {
        return std::unexpected(std::format("PTS before the base: {} us", us));
    }
    return static_cast<AX_U64>(us);
}

[[nodiscard]] constexpr std::uint64_t from_kib(AX_U32 kib) noexcept {
    return std::uint64_t{kib} * 1024U;
}

} // namespace

struct Sys::Lifetime {
    Lifetime()                           = default;
    Lifetime(const Lifetime&)            = delete;
    Lifetime& operator=(const Lifetime&) = delete;

    ~Lifetime() {
        Registry& reg = registry();
        const std::scoped_lock lock{reg.mutex};
        if (--reg.users == 0) {
            if (const AX_S32 status = AX_SYS_Deinit(); status != 0) {
                report_teardown_failure("AX_SYS_Deinit", status);
            }
        }
    }
};

Sys::Sys(std::shared_ptr<const Lifetime> lifetime) noexcept : lifetime_{std::move(lifetime)} {}

std::expected<Sys, std::string> Sys::acquire() {
    Registry& reg = registry();
    const std::scoped_lock lock{reg.mutex};
    if (reg.users == 0) {
        if (auto ok = check_status("AX_SYS_Init", AX_SYS_Init()); !ok) {
            return std::unexpected(std::move(ok).error());
        }
    }
    ++reg.users;
    return Sys{std::make_shared<const Lifetime>()};
}

std::expected<PtsClock::time_point, std::string> Sys::pts() const {
    AX_U64 us = 0;
    return check_status("AX_SYS_GetCurPTS", AX_SYS_GetCurPTS(&us)).transform([us] {
        return PtsClock::time_point{PtsClock::duration{static_cast<PtsClock::rep>(us)}};
    });
}

std::expected<void, std::string> Sys::init_pts_base(PtsClock::time_point now) const {
    return to_sdk(now).and_then(
        [](AX_U64 us) { return check_status("AX_SYS_InitPTSBase", AX_SYS_InitPTSBase(us)); });
}

std::expected<void, std::string> Sys::nudge_pts(PtsNudge nudge) const {
    return pts()
        .and_then([nudge](PtsClock::time_point now) { return to_sdk(now + nudge.offset()); })
        .and_then([](AX_U64 us) { return check_status("AX_SYS_SyncPTS", AX_SYS_SyncPTS(us)); });
}

std::expected<void, std::string> Sys::set_log_level(LogLevel level) const {
    return check_status("AX_SYS_SetLogLevel", AX_SYS_SetLogLevel(to_sdk(level)));
}

std::expected<void, std::string> Sys::set_log_target(LogTarget target) const {
    return check_status("AX_SYS_SetLogTarget", AX_SYS_SetLogTarget(to_sdk(target)));
}

std::expected<std::vector<Partition>, std::string> Sys::partitions() const {
    AX_CMM_PARTITION_INFO_T info{};
    if (auto ok = check_status("AX_SYS_MemGetPartitionInfo", AX_SYS_MemGetPartitionInfo(&info));
        !ok) {
        return std::unexpected(std::move(ok).error());
    }

    // Parse the array + count pair once; past here only the vector exists.
    const std::span<const AX_PARTITION_INFO_T> all{info.PartitionInfo};
    if (info.PartitionCnt > all.size()) {
        return std::unexpected(std::format(
            "AX_SYS_MemGetPartitionInfo: count {} exceeds capacity {}", info.PartitionCnt,
            all.size()));
    }

    std::vector<Partition> partitions;
    partitions.reserve(info.PartitionCnt);
    for (const AX_PARTITION_INFO_T& p : all.first(info.PartitionCnt)) {
        partitions.push_back(Partition{from_sdk_name(p.Name), PhysAddr{p.PhysAddr}, from_kib(p.SizeKB)});
    }
    return partitions;
}

std::expected<std::optional<Partition>, std::string>
    Sys::partition_named(std::string_view name) const {
    return partitions().transform([name](std::vector<Partition> all) -> std::optional<Partition> {
        const auto it = std::ranges::find(all, name, &Partition::name);
        if (it == all.end()) {
            return std::nullopt;
        }
        return std::move(*it);
    });
}

static_assert(std::to_underlying(Chip::ax650a) == AX650A_CHIP);
static_assert(std::to_underlying(Chip::ax650n) == AX650N_CHIP);
static_assert(std::to_underlying(Chip::ax650c) == AX650C_CHIP);
static_assert(std::to_underlying(Chip::ax750) == AX750_CHIP);

std::expected<Chip, std::string> Sys::chip() const {
    switch (const AX_CHIP_TYPE_E type = AX_SYS_GetChipType()) {
    case AX650A_CHIP: return Chip::ax650a;
    case AX650N_CHIP: return Chip::ax650n;
    case AX650C_CHIP: return Chip::ax650c;
    case AX750_CHIP:  return Chip::ax750;
    case NONE_CHIP_TYPE:
    case AX650_CHIP_MAX:
        return std::unexpected(std::format("AX_SYS_GetChipType returned {}", std::to_underlying(type)));
    }
    return std::unexpected("AX_SYS_GetChipType returned an unknown chip");
}

std::expected<CmmStatus, std::string> Sys::cmm_status() const {
    AX_CMM_STATUS_T status{};
    return check_status("AX_SYS_MemQueryStatus", AX_SYS_MemQueryStatus(&status)).transform([&status] {
        // Units measured on AX650: TotalSize/RemainSize match the KB figures of
        // /proc/ax_proc/mem_cmm_info, and an 8 MiB allocation lowers RemainSize by 8192.
        return CmmStatus{
            .total_bytes     = from_kib(status.TotalSize),
            .remaining_bytes = from_kib(status.RemainSize),
            .block_count     = status.BlockCnt,
        };
    });
}

std::expected<std::optional<CmmLocation>, std::string> Sys::locate(PhysAddr addr) const {
    AX_S32 mem_type    = 0;
    AX_VOID* vir       = nullptr;
    AX_U32 bytes_to_end = 0;
    const AX_S32 status =
        AX_SYS_MemGetBlockInfoByPhy(std::to_underlying(addr), &mem_type, &vir, &bytes_to_end);
    if (status == AX_ERR_CMM_ILLEGAL_PARAM) {
        return std::nullopt; // not a CMM allocation (measured: also for pool blocks)
    }
    if (auto ok = check_status("AX_SYS_MemGetBlockInfoByPhy", status); !ok) {
        return std::unexpected(std::move(ok).error());
    }

    // The memory type is one of the allocation flags, not an enum.
    switch (mem_type) {
    case AX_MEM_CACHED:
        return CmmLocation{.caching = Caching::cached, .bytes_to_end = bytes_to_end};
    case AX_MEM_NONCACHED:
        return CmmLocation{.caching = Caching::uncached, .bytes_to_end = bytes_to_end};
    default:
        return std::unexpected(
            std::format("AX_SYS_MemGetBlockInfoByPhy: unknown memory type {}", mem_type));
    }
}

} // namespace axera
