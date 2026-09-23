#pragma once

#include <axera/sys/sys.hpp>

#include <cstddef>
#include <cstdint>
#include <expected>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>

namespace axera {

/// Alignment of every CMM allocation's physical address. `AX_SYS_MemAlloc*`
/// silently ignores larger requests (measured on AX650: 1 MiB requested,
/// 4 KiB delivered, no error); stronger alignment goes through `CmmAlignment`.
inline constexpr std::uint32_t cmm_alignment = 4096;

/// A physical alignment `AX_SYS_MemAlloc*Align` honours: a power of two from
/// `cmm_alignment` to 4 MiB (the range measured on AX650; smaller or odd
/// requests silently degrade to 4 KiB there, so they are not representable).
class CmmAlignment {
public:
    static constexpr std::uint32_t max = 4U << 20U;

    [[nodiscard]] static constexpr std::optional<CmmAlignment> of(std::uint32_t bytes) noexcept {
        if (bytes < cmm_alignment || bytes > max || (bytes & (bytes - 1)) != 0) {
            return std::nullopt;
        }
        return CmmAlignment{bytes};
    }

    [[nodiscard]] constexpr std::uint32_t bytes() const noexcept { return bytes_; }

    friend constexpr bool operator==(CmmAlignment, CmmAlignment) = default;

private:
    explicit constexpr CmmAlignment(std::uint32_t bytes) noexcept : bytes_{bytes} {}

    std::uint32_t bytes_;
};

/// A CPU mapping of physically contiguous memory: a CMM allocation, a view of
/// one, a slice of either, or (through sibling crates) a pool block.
///
/// A shared handle, like `Sys`: copies alias the same memory, and the memory
/// (plus SYS) stays alive while any handle to it, to a `map()`ped view or to a
/// `slice()` does. No move constructor, so no handle is ever empty.
///
/// `phys()` and `bytes()` always describe the same memory. The SDK's cache
/// calls take them as two unrelated arguments and accept mismatched pairs
/// without complaint (measured on AX650); here a mismatch cannot be formed.
///
/// The caching mode is part of the type: `flush()` / `invalidate()` exist only
/// on cached mappings.
template <Caching C>
class CmmBuffer {
public:
    /// `AX_SYS_MemAlloc` / `AX_SYS_MemAllocCached`; `phys()` is
    /// `cmm_alignment`-aligned. `label` shows up in the kernel's CMM
    /// accounting (`/proc/ax_proc/mem_cmm_info`).
    [[nodiscard]] static std::expected<CmmBuffer, std::string>
        allocate(const Sys& sys, std::uint32_t size, std::string_view label);

    /// `AX_SYS_MemAllocAlign` / `AX_SYS_MemAllocCachedAlign`: as above, with
    /// `phys()` aligned to `alignment`.
    [[nodiscard]] static std::expected<CmmBuffer, std::string>
        allocate(const Sys& sys, std::uint32_t size, CmmAlignment alignment, std::string_view label);

    /// For sibling crates that obtain mapped physical memory from the SDK
    /// some other way (pool blocks, module frames). Preconditions, which the
    /// caller vouches for: `bytes` is a live CPU mapping of `phys` with
    /// caching `C`, it stays valid while `owner` is alive, and its size fits
    /// in 32 bits.
    [[nodiscard]] static CmmBuffer from_mapping_unchecked(
        PhysAddr phys, std::span<std::byte> bytes, std::shared_ptr<const void> owner) noexcept {
        return CmmBuffer{phys, bytes, std::move(owner)};
    }

    /// For sibling crates holding physical memory with no CPU mapping (frames
    /// handed out by modules): map `[phys, phys + size)` (`AX_SYS_Mmap*`).
    /// Precondition the caller vouches for: that memory stays allocated while
    /// `owner` is alive. The mapping keeps `owner` and SYS alive.
    [[nodiscard]] static std::expected<CmmBuffer, std::string> map_unchecked(
        const Sys& sys, PhysAddr phys, std::uint32_t size, std::shared_ptr<const void> owner);

    CmmBuffer(const CmmBuffer&)            = default;
    CmmBuffer& operator=(const CmmBuffer&) = default;
    ~CmmBuffer()                           = default;

    [[nodiscard]] PhysAddr phys() const noexcept { return phys_; }
    [[nodiscard]] std::size_t size() const noexcept { return bytes_.size(); }
    [[nodiscard]] std::span<std::byte> bytes() noexcept { return bytes_; }
    [[nodiscard]] std::span<const std::byte> bytes() const noexcept { return bytes_; }

    /// The sub-range `[offset, offset + length)`, sharing this memory's
    /// lifetime. `nullopt` when empty or out of range. Cache maintenance on a
    /// slice covers exactly that range.
    [[nodiscard]] std::optional<CmmBuffer> slice(std::size_t offset, std::size_t length) const {
        if (length == 0 || offset > bytes_.size() || length > bytes_.size() - offset) {
            return std::nullopt;
        }
        return CmmBuffer{
            PhysAddr{std::to_underlying(phys_) + offset}, bytes_.subspan(offset, length), owner_};
    }

    /// Write CPU-side cache lines back to memory, before a device reads it.
    [[nodiscard]] std::expected<void, std::string> flush() const
        requires(C == Caching::cached);

    /// Drop CPU-side cache lines, after a device wrote the memory.
    [[nodiscard]] std::expected<void, std::string> invalidate() const
        requires(C == Caching::cached);

    /// Another CPU mapping of the same physical memory, possibly with
    /// different caching (`AX_SYS_Mmap` / `AX_SYS_MmapCache`). Keeps this
    /// memory alive. Works on slices too, at any byte offset.
    template <Caching V>
    [[nodiscard]] std::expected<CmmBuffer<V>, std::string> map() const;

private:
    template <Caching>
    friend class CmmBuffer;

    [[nodiscard]] static std::expected<CmmBuffer, std::string> allocate_with(
        const Sys& sys, std::uint32_t size, std::optional<CmmAlignment> alignment, std::string_view label);

    CmmBuffer(PhysAddr phys, std::span<std::byte> bytes, std::shared_ptr<const void> owner) noexcept
        : phys_{phys}, bytes_{bytes}, owner_{std::move(owner)} {}

    PhysAddr phys_;
    std::span<std::byte> bytes_;
    std::shared_ptr<const void> owner_; // keeps `bytes_` mapped and its memory allocated
};

using UncachedBuffer = CmmBuffer<Caching::uncached>;
using CachedBuffer   = CmmBuffer<Caching::cached>;

extern template class CmmBuffer<Caching::uncached>;
extern template class CmmBuffer<Caching::cached>;

extern template std::expected<UncachedBuffer, std::string> UncachedBuffer::map<Caching::uncached>() const;
extern template std::expected<CachedBuffer, std::string> UncachedBuffer::map<Caching::cached>() const;
extern template std::expected<UncachedBuffer, std::string> CachedBuffer::map<Caching::uncached>() const;
extern template std::expected<CachedBuffer, std::string> CachedBuffer::map<Caching::cached>() const;

} // namespace axera
