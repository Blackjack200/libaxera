#pragma once

// The AX650 memory-to-memory DMA engines: DMADIM (copies of 1-4 dimensional
// boxes, fills, checksums) and DMAXOR (XOR of up to 16 sources, fills).
//
// Two ways in:
//   - blocking one-shot calls (`copy`, `fill`, `checksum`) on the SDK's
//     synchronous helpers (`AX_DMA_*`);
//   - channels (`DimChannel`, `XorChannel`) that queue batches of transfers
//     and hand back a `Job` to wait on.
//
// Every transfer keeps the memory it touches alive until it has finished.
// Cache maintenance of cached memory is the caller's, as with the SDK: flush
// before a transfer, invalidate the destinations after.

#include <axera/sys/cmm.hpp>
#include <axera/sys/sys.hpp>
#include <axera/sys/timeout.hpp>

#include <array>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <variant>
#include <vector>

namespace axera::dma {

/// Physically contiguous memory a DMA engine reads or writes: a CMM buffer,
/// a slice of one, or a pool block's data, of either caching.
///
/// A shared handle on the memory, like `CmmBuffer`.
class Region {
public:
    template <Caching C>
    [[nodiscard]] static Region of(const CmmBuffer<C>& buffer) {
        return Region{Memory{std::in_place_type<CmmBuffer<C>>, buffer}};
    }

    [[nodiscard]] PhysAddr phys() const noexcept;
    [[nodiscard]] std::uint32_t size() const noexcept;

    /// `[offset, offset + length)`; `nullopt` when empty or out of range.
    [[nodiscard]] std::optional<Region> slice(std::size_t offset, std::size_t length) const;

private:
    using Memory = std::variant<UncachedBuffer, CachedBuffer>;

    explicit Region(Memory memory) noexcept : memory_{std::move(memory)} {}

    Memory memory_;
};

/// Byte order rewrite a DMADIM channel applies while copying
/// (`AX_DMADIM_ENDIAN_E`, measured on AX650): `bytes_in_u32` turns
/// `00 01 02 03` into `03 02 01 00`, `bytes_in_u16` turns `00 01` into
/// `01 00`. Every copied run must be a whole number of such words.
enum class Swap : std::uint8_t {
    none,
    bytes_in_u32,
    bytes_in_u16,
};

/// `source.size()` bytes from `source` to the start of `destination`.
/// Any alignment and any non-zero length (measured).
class Copy {
public:
    /// `nullopt` when `destination` is smaller than `source`.
    [[nodiscard]] static std::optional<Copy> of(const Region& source, const Region& destination);

    [[nodiscard]] const Region& source() const noexcept { return source_; }
    [[nodiscard]] const Region& destination() const noexcept { return destination_; }

private:
    Copy(Region source, Region destination) noexcept
        : source_{std::move(source)}, destination_{std::move(destination)} {}

    Region source_;
    Region destination_;
};

/// The size of a box: `width` bytes per row, `rows` rows per plane, `planes`
/// planes per block, `blocks` blocks.
class Extent {
public:
    /// Each count is at most this (the SDK's `AX_U16` tile counts).
    static constexpr std::uint32_t max_count = 0xFFFF;

    /// `nullopt` if anything is zero, a count exceeds `max_count`, or byte size overflows.
    [[nodiscard]] static constexpr std::optional<Extent> of(
        std::uint32_t width, std::uint32_t rows, std::uint32_t planes = 1, std::uint32_t blocks = 1) noexcept {
        if (width == 0 || rows == 0 || planes == 0 || blocks == 0 || rows > max_count || planes > max_count
            || blocks > max_count) {
            return std::nullopt;
        }
        std::uint64_t bytes = width;
        if (bytes > UINT64_MAX / rows) return std::nullopt;
        bytes *= rows;
        if (bytes > UINT64_MAX / planes) return std::nullopt;
        bytes *= planes;
        if (bytes > UINT64_MAX / blocks) return std::nullopt;
        return Extent{width, rows, planes, blocks};
    }

    [[nodiscard]] constexpr std::uint32_t width() const noexcept { return width_; }
    [[nodiscard]] constexpr std::uint32_t rows() const noexcept { return rows_; }
    [[nodiscard]] constexpr std::uint32_t planes() const noexcept { return planes_; }
    [[nodiscard]] constexpr std::uint32_t blocks() const noexcept { return blocks_; }
    [[nodiscard]] constexpr std::uint64_t bytes() const noexcept {
        return std::uint64_t{width_} * rows_ * planes_ * blocks_;
    }

    friend constexpr bool operator==(Extent, Extent) = default;

private:
    constexpr Extent(std::uint32_t width, std::uint32_t rows, std::uint32_t planes, std::uint32_t blocks) noexcept
        : width_{width}, rows_{rows}, planes_{planes}, blocks_{blocks} {}

    std::uint32_t width_;
    std::uint32_t rows_;
    std::uint32_t planes_;
    std::uint32_t blocks_;
};

/// Distances in bytes between consecutive rows, planes and blocks of a box in
/// memory. A distance is only looked at when its dimension has more than one
/// element.
struct Pitch {
    std::uint32_t row;
    std::uint32_t plane = 0;
    std::uint32_t block = 0;

    friend constexpr bool operator==(Pitch, Pitch) = default;
};

/// A box of `extent` copied from `source` (laid out with `source_pitch`) to
/// `destination` (laid out with `destination_pitch`), both starting at their
/// region's first byte.
///
/// Dimensions of size one are dropped before the transfer reaches the engine,
/// so a 1-row "2-D" copy is issued as a 1-D copy and so on. The engine
/// must never be handed a dimension of size one: a 2-D transfer with one row
/// is accepted by the SDK and then never completes, wedging DMADIM until
/// reboot (measured on AX650).
class BoxCopy {
public:
    /// `nullopt` unless each side's rows, planes and blocks are laid out
    /// without overlapping each other and the box fits inside its region.
    [[nodiscard]] static std::optional<BoxCopy> of(const Extent& extent, const Region& source, const Pitch& source_pitch,
                                                   const Region& destination, const Pitch& destination_pitch);

    [[nodiscard]] const Extent& extent() const noexcept { return extent_; }
    [[nodiscard]] const Region& source() const noexcept { return source_; }
    [[nodiscard]] const Region& destination() const noexcept { return destination_; }

    /// Dimensions with more than one element, innermost first, as the engine
    /// sees them (0 = a plain 1-D copy of `width` bytes).
    [[nodiscard]] std::size_t dimensions() const noexcept { return dimension_count_; }

private:
    friend struct BoxAccess;

    struct Dimension {
        std::uint32_t count;
        std::uint32_t source_stride;
        std::uint32_t destination_stride;
    };

    BoxCopy(Extent extent, Region source, Region destination, std::array<Dimension, 3> dimensions,
            std::size_t dimension_count) noexcept
        : extent_{extent}, source_{std::move(source)}, destination_{std::move(destination)},
          dimensions_{dimensions}, dimension_count_{dimension_count} {}

    Extent extent_;
    Region source_;
    Region destination_;
    std::array<Dimension, 3> dimensions_;
    std::size_t dimension_count_;
};

/// Fill `destination` with `pattern`, little-endian, repeated from its first
/// byte (DMADIM `MEMORY_INIT`; measured: 0x1122334455667788 writes
/// `88 77 66 55 44 33 22 11 88 ...`).
struct Fill64 {
    Region destination;
    std::uint64_t pattern;
};

/// Fill `destination` with `pattern`, little-endian, repeated from its first
/// byte (DMAXOR `MEMORY_INIT`; any alignment and length, measured).
struct Fill32 {
    Region destination;
    std::uint32_t pattern;
};

/// `destination[i] = sources[0][i] ^ sources[1][i] ^ ...` for
/// `destination.size()` bytes (DMAXOR `XOR_WB`).
class Xor {
public:
    static constexpr std::size_t min_sources = 2;
    static constexpr std::size_t max_sources = 16;
    /// The engine only takes whole 8-byte words (measured: 12 and 13 bytes
    /// are rejected).
    static constexpr std::uint32_t granule = 8;

    /// `nullopt` unless there are `min_sources..max_sources` sources, each at
    /// least as large as `destination`, whose size is a non-zero multiple of
    /// `granule`.
    [[nodiscard]] static std::optional<Xor> of(const Region& destination, std::span<const Region> sources);

    [[nodiscard]] const Region& destination() const noexcept { return destination_; }
    [[nodiscard]] std::span<const Region> sources() const noexcept { return sources_; }

private:
    Xor(Region destination, std::vector<Region> sources) noexcept
        : destination_{std::move(destination)}, sources_{std::move(sources)} {}

    Region destination_;
    std::vector<Region> sources_;
};

// --- Blocking one-shot transfers (AX_DMA_*) --------------------------------------------

/// `AX_DMA_MemCopy`.
[[nodiscard]] std::expected<void, std::string> copy(const Copy& copy);

/// `AX_DMA_MemCopyXD` (or `AX_DMA_MemCopy` for a box with no dimension
/// larger than one).
[[nodiscard]] std::expected<void, std::string> copy(const BoxCopy& box);

/// Every byte of `destination` to `value` (`AX_DMA_MemSet`). The engine
/// takes only sizes that are a multiple of 8 (measured).
[[nodiscard]] std::expected<void, std::string> fill(const Region& destination, std::uint8_t value);

/// The sum, modulo 2^32, of `region` read as little-endian 32-bit words
/// (`AX_DMA_CheckSum`; algorithm measured). The engine takes only sizes that
/// are a multiple of 8 and addresses that are a multiple of 4 (measured).
[[nodiscard]] std::expected<std::uint32_t, std::string> checksum(const Region& region);

// --- Channels ---------------------------------------------------------------------------

enum class Progress : std::uint8_t {
    finished,
    running,
};

namespace detail {
struct ChannelCore;
struct JobState;
} // namespace detail

/// A batch queued on a channel; only `submit` makes one, and it is bound to
/// the channel it was submitted on. Its memory stays alive (and its channel
/// open) until the batch has finished, whether or not the `Job` is kept.
///
/// Completion is delivered by the engine's callback and waited for in user
/// space, so waiting any number of times, from any thread, with any timeout,
/// is safe. The driver's own wait (`AX_*_Waitdone`) is never called: it
/// identifies transfers by an id smuggled in through its in/out status struct,
/// and a wait on a finished, foreign or asynchronous id is a way to leave a
/// thread in uninterruptible sleep (measured on AX650).
class Job {
public:
    /// Block until the batch has finished or `timeout` has passed. Waiting
    /// happens here, not in the driver.
    [[nodiscard]] std::expected<Progress, std::string> wait(Timeout timeout) const;

    [[nodiscard]] std::expected<Progress, std::string> poll() const { return wait(Timeout::poll()); }

private:
    friend class DimChannel;
    friend class XorChannel;

    Job(std::shared_ptr<detail::ChannelCore> channel, std::shared_ptr<detail::JobState> state) noexcept
        : channel_{std::move(channel)}, state_{std::move(state)} {}

    std::shared_ptr<detail::ChannelCore> channel_;
    std::shared_ptr<detail::JobState> state_;
};

/// A DMADIM channel (`AX_DMADIM_Open` / `Close`).
///
/// A shared handle; the channel closes after the last handle and the last
/// job on it are gone, and never with a batch in flight (the last owner
/// blocks until the hardware has finished).
///
/// The channel is opened in the SDK's callback mode; see `Job`.
class DimChannel {
public:
    [[nodiscard]] static std::expected<DimChannel, std::string> open();

    /// 1-D copies.
    [[nodiscard]] std::expected<Job, std::string> submit(std::span<const Copy> copies, Swap swap = Swap::none) const;

    /// Box copies. Boxes of different dimensionality go to the engine as
    /// separate batches, finishing together as one job.
    [[nodiscard]] std::expected<Job, std::string> submit(std::span<const BoxCopy> boxes, Swap swap = Swap::none) const;

    [[nodiscard]] std::expected<Job, std::string> submit(std::span<const Fill64> fills) const;

private:
    explicit DimChannel(std::shared_ptr<detail::ChannelCore> core) noexcept : core_{std::move(core)} {}

    std::shared_ptr<detail::ChannelCore> core_;
};

/// A DMAXOR channel (`AX_DMAXOR_Open` / `Close`), with `DimChannel`'s
/// lifetime and completion rules.
class XorChannel {
public:
    [[nodiscard]] static std::expected<XorChannel, std::string> open();

    [[nodiscard]] std::expected<Job, std::string> submit(std::span<const Fill32> fills) const;
    [[nodiscard]] std::expected<Job, std::string> submit(std::span<const Xor> xors) const;

private:
    explicit XorChannel(std::shared_ptr<detail::ChannelCore> core) noexcept : core_{std::move(core)} {}

    std::shared_ptr<detail::ChannelCore> core_;
};

} // namespace axera::dma
