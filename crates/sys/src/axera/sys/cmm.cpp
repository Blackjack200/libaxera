#include <axera/sys/cmm.hpp>
#include <axera/sys/status.hpp>
#include <axera/sys/sys.hpp>

#include <cstddef>
#include <cstdint>
#include <expected>
#include <format>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>

#include <ax_sys_api.h>

namespace axera {

namespace {

/// The one place a virtual address from the SDK becomes a sized view. The
/// SDK's contract (a successful map/alloc of `size` bytes) is the bound.
[[nodiscard]] std::span<std::byte> adopt(AX_VOID* vir, AX_U32 size) noexcept {
#if defined(__clang__)
#pragma clang unsafe_buffer_usage begin
#endif
    return {static_cast<std::byte*>(vir), size};
#if defined(__clang__)
#pragma clang unsafe_buffer_usage end
#endif
}

[[nodiscard]] AX_U32 sdk_size(std::span<const std::byte> bytes) noexcept {
    // Every span here came from `adopt`, whose size is an AX_U32.
    return static_cast<AX_U32>(bytes.size());
}

/// Owns an `AX_SYS_MemAlloc*` result: the physical memory and its primary
/// mapping, which `AX_SYS_MemFree` releases together.
class Allocation {
public:
    Allocation(const Sys& sys, AX_U64 phys, std::span<std::byte> bytes) noexcept
        : sys_{sys}, phys_{phys}, bytes_{bytes} {}

    Allocation(const Allocation&)            = delete;
    Allocation& operator=(const Allocation&) = delete;

    ~Allocation() {
        if (const AX_S32 status = AX_SYS_MemFree(phys_, bytes_.data()); status != 0) {
            report_teardown_failure("AX_SYS_MemFree", status);
        }
    }

private:
    Sys sys_; // SYS outlives every allocation
    AX_U64 phys_;
    std::span<std::byte> bytes_;
};

/// Owns one `AX_SYS_Mmap*` result, and keeps the mapped memory alive.
class Mapping {
public:
    Mapping(std::shared_ptr<const void> memory, std::span<std::byte> bytes) noexcept
        : memory_{std::move(memory)}, bytes_{bytes} {}

    Mapping(const Mapping&)            = delete;
    Mapping& operator=(const Mapping&) = delete;

    ~Mapping() {
        if (const AX_S32 status = AX_SYS_Munmap(bytes_.data(), sdk_size(bytes_)); status != 0) {
            report_teardown_failure("AX_SYS_Munmap", status);
        }
    }

private:
    std::shared_ptr<const void> memory_;
    std::span<std::byte> bytes_;
};

} // namespace

template <Caching C>
std::expected<CmmBuffer<C>, std::string>
    CmmBuffer<C>::allocate(const Sys& sys, std::uint32_t size, std::string_view label) {
    return allocate_with(sys, size, std::nullopt, label);
}

template <Caching C>
std::expected<CmmBuffer<C>, std::string> CmmBuffer<C>::allocate(
    const Sys& sys, std::uint32_t size, CmmAlignment alignment, std::string_view label) {
    return allocate_with(sys, size, alignment, label);
}

template <Caching C>
std::expected<CmmBuffer<C>, std::string> CmmBuffer<C>::allocate_with(
    const Sys& sys, std::uint32_t size, std::optional<CmmAlignment> alignment, std::string_view label) {
    constexpr bool cached = C == Caching::cached;
    const std::string_view call =
        alignment ? (cached ? "AX_SYS_MemAllocCachedAlign" : "AX_SYS_MemAllocAlign")
                  : (cached ? "AX_SYS_MemAllocCached" : "AX_SYS_MemAlloc");

    const std::string token{label};
    const auto* sdk_token = reinterpret_cast<const AX_S8*>(token.c_str());

    AX_U64 phys  = 0;
    AX_VOID* vir = nullptr;
    const AX_S32 status = [&] {
        if (alignment) {
            const AX_U32 align = alignment->bytes();
            return cached ? AX_SYS_MemAllocCachedAlign(&phys, &vir, size, align, sdk_token)
                          : AX_SYS_MemAllocAlign(&phys, &vir, size, align, sdk_token);
        }
        return cached ? AX_SYS_MemAllocCached(&phys, &vir, size, cmm_alignment, sdk_token)
                      : AX_SYS_MemAlloc(&phys, &vir, size, cmm_alignment, sdk_token);
    }();
    if (status != 0) {
        return std::unexpected(
            std::format("{} ({} B, \"{}\")", call_failed(call, status), size, label));
    }

    const std::span<std::byte> bytes = adopt(vir, size);
    return CmmBuffer{
        PhysAddr{phys}, bytes, std::make_shared<const Allocation>(sys, phys, bytes)};
}

template <Caching C>
std::expected<void, std::string> CmmBuffer<C>::flush() const
    requires(C == Caching::cached)
{
    const AX_U64 phys = std::to_underlying(phys_);
    if (const AX_S32 status = AX_SYS_MflushCache(phys, bytes_.data(), sdk_size(bytes_));
        status != 0) {
        return std::unexpected(call_failed("AX_SYS_MflushCache", status));
    }
    return {};
}

template <Caching C>
std::expected<void, std::string> CmmBuffer<C>::invalidate() const
    requires(C == Caching::cached)
{
    const AX_U64 phys = std::to_underlying(phys_);
    if (const AX_S32 status = AX_SYS_MinvalidateCache(phys, bytes_.data(), sdk_size(bytes_));
        status != 0) {
        return std::unexpected(call_failed("AX_SYS_MinvalidateCache", status));
    }
    return {};
}

template <Caching C>
template <Caching V>
std::expected<CmmBuffer<V>, std::string> CmmBuffer<C>::map() const {
    constexpr std::string_view call = V == Caching::cached ? "AX_SYS_MmapCache" : "AX_SYS_Mmap";

    const AX_U64 phys = std::to_underlying(phys_);
    const AX_U32 size = sdk_size(bytes_);
    AX_VOID* vir = V == Caching::cached ? AX_SYS_MmapCache(phys, size) : AX_SYS_Mmap(phys, size);
    if (vir == nullptr) {
        return std::unexpected(std::format("{}(0x{:X}, {} B) failed", call, phys, size));
    }

    const std::span<std::byte> bytes = adopt(vir, size);
    return CmmBuffer<V>{phys_, bytes, std::make_shared<const Mapping>(owner_, bytes)};
}

template <Caching C>
std::expected<CmmBuffer<C>, std::string> CmmBuffer<C>::map_unchecked(
    const Sys& sys, PhysAddr phys, std::uint32_t size, std::shared_ptr<const void> owner) {
    constexpr std::string_view call = C == Caching::cached ? "AX_SYS_MmapCache" : "AX_SYS_Mmap";

    const AX_U64 addr = std::to_underlying(phys);
    AX_VOID* vir      = C == Caching::cached ? AX_SYS_MmapCache(addr, size) : AX_SYS_Mmap(addr, size);
    if (vir == nullptr) {
        return std::unexpected(std::format("{}(0x{:X}, {} B) failed", call, addr, size));
    }

    // The mapping must outlive neither the memory (owner) nor SYS.
    struct Keepalive {
        Sys sys;
        std::shared_ptr<const void> memory;
    };
    auto keep = std::make_shared<const Keepalive>(Keepalive{.sys = sys, .memory = std::move(owner)});

    const std::span<std::byte> bytes = adopt(vir, size);
    return CmmBuffer{phys, bytes, std::make_shared<const Mapping>(std::move(keep), bytes)};
}

template class CmmBuffer<Caching::uncached>;
template class CmmBuffer<Caching::cached>;

template std::expected<UncachedBuffer, std::string> UncachedBuffer::map<Caching::uncached>() const;
template std::expected<CachedBuffer, std::string> UncachedBuffer::map<Caching::cached>() const;
template std::expected<UncachedBuffer, std::string> CachedBuffer::map<Caching::uncached>() const;
template std::expected<CachedBuffer, std::string> CachedBuffer::map<Caching::cached>() const;

} // namespace axera
