#pragma once

#include <axera/frame/format.hpp>
#include <axera/pool/pool.hpp>
#include <axera/sys/cmm.hpp>
#include <axera/sys/sys.hpp>

#include <array>
#include <cstdint>
#include <expected>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace axera {

/// A rectangle in pixel coordinates (`AX_IVPS_RECT_T`, the frame crop).
struct Rect {
    std::int16_t x;
    std::int16_t y;
    std::uint16_t width;
    std::uint16_t height;

    friend constexpr bool operator==(Rect, Rect) = default;
};

struct Point {
    std::int16_t x;
    std::int16_t y;

    friend constexpr bool operator==(Point, Point) = default;
};

/// 0xRRGGBB, as every SDK color field.
enum class Rgb : std::uint32_t {};

[[nodiscard]] constexpr Rgb rgb(std::uint8_t r, std::uint8_t g, std::uint8_t b) noexcept {
    return Rgb{(std::uint32_t{r} << 16U) | (std::uint32_t{g} << 8U) | b};
}

enum class DynamicRange : std::uint8_t { sdr8, sdr10, hdr10, hlg, slf, xdr };
enum class ColorGamut : std::uint8_t { bt601, bt709, bt2020, user };

/// Frame buffer compression (`AX_FRAME_COMPRESS_INFO_T`).
class Compression {
public:
    enum class Mode : std::uint8_t { none, lossless, lossy };

    static constexpr std::uint32_t max_lossy_level = 10;

    [[nodiscard]] static constexpr Compression none() noexcept { return {Mode::none, 0}; }
    [[nodiscard]] static constexpr Compression lossless() noexcept { return {Mode::lossless, 0}; }
    /// `nullopt` beyond `max_lossy_level`.
    [[nodiscard]] static constexpr std::optional<Compression> lossy(std::uint32_t level) noexcept {
        if (level > max_lossy_level) {
            return std::nullopt;
        }
        return Compression{Mode::lossy, level};
    }

    [[nodiscard]] constexpr Mode mode() const noexcept { return mode_; }
    [[nodiscard]] constexpr std::uint32_t level() const noexcept { return level_; }

    friend constexpr bool operator==(Compression, Compression) = default;

private:
    constexpr Compression(Mode mode, std::uint32_t level) noexcept : mode_{mode}, level_{level} {}

    Mode mode_;
    std::uint32_t level_;
};

/// Per-frame annotations that travel with the pixels through the pipeline.
struct FrameMeta {
    PtsClock::time_point pts{};
    std::uint64_t sequence  = 0;
    std::uint64_t user_data = 0;
    std::optional<Rect> crop   = std::nullopt;
    DynamicRange dynamic_range = DynamicRange::sdr8;
    ColorGamut color_gamut     = ColorGamut::bt601;
    Compression compression    = Compression::none();

    friend bool operator==(const FrameMeta&, const FrameMeta&) = default;
};

/// One plane as it sits in physical memory.
struct FramePlane {
    PhysAddr phys;
    std::uint32_t stride; // pixels
    std::uint32_t rows;
    std::uint32_t bytes;

    friend constexpr bool operator==(const FramePlane&, const FramePlane&) = default;
};

class FrameSdkAccess;

/// An image in physical memory, as SDK modules consume and produce them
/// (`AX_VIDEO_FRAME_T`).
///
/// A shared handle: copies alias the same pixels, which stay allocated (and,
/// for frames lent by a module, un-returned) while any copy, or any buffer
/// mapped from it, is alive.
class Frame {
public:
    /// A frame laid out at the start of `block`, which must hold
    /// `layout.total_bytes()`. SDK consumers see the block's id.
    template <Caching C>
    [[nodiscard]] static std::expected<Frame, std::string>
        in_block(const Sys& sys, const Block<C>& block, const ImageLayout& layout, const FrameMeta& meta = {});

    /// A frame laid out at the start of `buffer` (no pool block; for the
    /// engines that address memory physically).
    template <Caching C>
    [[nodiscard]] static std::expected<Frame, std::string>
        in_buffer(const Sys& sys, const CmmBuffer<C>& buffer, const ImageLayout& layout, const FrameMeta& meta = {});

    /// A block from `pool` holding a fresh frame; `nullopt` when the pool is
    /// exhausted.
    template <Caching C>
    [[nodiscard]] static std::expected<std::optional<Frame>, std::string>
        allocate(const Sys& sys, const UserPool<C>& pool, const ImageLayout& layout, const FrameMeta& meta = {});

    template <Caching C>
    [[nodiscard]] static std::expected<std::optional<Frame>, std::string> allocate(
        const Sys& sys, const CommonPools<C>& pools, const ImageLayout& layout, const FrameMeta& meta = {});

    Frame(const Frame&)            = default;
    Frame& operator=(const Frame&) = default;
    ~Frame()                       = default;

    [[nodiscard]] PixelFormat format() const noexcept { return format_; }
    [[nodiscard]] std::uint32_t width() const noexcept { return width_; }
    [[nodiscard]] std::uint32_t height() const noexcept { return height_; }
    [[nodiscard]] std::span<const FramePlane> planes() const noexcept {
        return std::span{planes_}.first(plane_count_);
    }
    [[nodiscard]] const FrameMeta& meta() const noexcept { return meta_; }

    /// The same pixels with different annotations.
    [[nodiscard]] Frame with_meta(const FrameMeta& meta) const {
        Frame copy = *this;
        copy.meta_ = meta;
        return copy;
    }

    /// CPU views of the planes, one per plane. Reuses the frame's own mapping
    /// when it has one of caching `V`, maps otherwise.
    template <Caching V>
    [[nodiscard]] std::expected<std::vector<CmmBuffer<V>>, std::string> map_planes() const;

private:
    friend class FrameSdkAccess;

    /// Fields the SDK round-trips but user code has no business with.
    struct SdkExtras {
        std::array<std::uint32_t, 3> block_ids{};
        std::array<std::uint32_t, 3> ext_stride{};
        std::array<std::uint64_t, 3> ext_phys{};
        std::array<std::uint32_t, 3> header_size{};
        std::uint32_t time_ref     = 0;
        std::uint64_t private_data = 0;
        std::uint32_t frame_flag   = 0;
        std::uint32_t frame_size   = 0;
        std::int32_t module        = 0; // AX_MOD_ID_E of the producer, for FRAME_INFO
        bool end_of_stream         = false;
    };

    Frame(const Sys& sys, std::shared_ptr<const void> owner) : sys_{sys}, owner_{std::move(owner)} {}

    template <Caching C>
    [[nodiscard]] static std::expected<Frame, std::string> laid_out(
        const Sys& sys, const CmmBuffer<C>& memory, std::uint32_t block_id, const ImageLayout& layout,
        const FrameMeta& meta);

    Sys sys_;
    PixelFormat format_ = PixelFormat::yuv420_semiplanar;
    std::uint32_t width_  = 0;
    std::uint32_t height_ = 0;
    std::array<FramePlane, 3> planes_{};
    std::uint8_t plane_count_ = 0;
    FrameMeta meta_;
    SdkExtras sdk_;
    std::shared_ptr<const void> owner_; // keeps the pixels allocated / lent
    // At most one is set: the CPU mapping the frame was created over.
    std::optional<UncachedBuffer> uncached_;
    std::optional<CachedBuffer> cached_;
};

extern template std::expected<Frame, std::string>
    Frame::in_block(const Sys&, const Block<Caching::uncached>&, const ImageLayout&, const FrameMeta&);
extern template std::expected<Frame, std::string>
    Frame::in_block(const Sys&, const Block<Caching::cached>&, const ImageLayout&, const FrameMeta&);
extern template std::expected<Frame, std::string>
    Frame::in_buffer(const Sys&, const CmmBuffer<Caching::uncached>&, const ImageLayout&, const FrameMeta&);
extern template std::expected<Frame, std::string>
    Frame::in_buffer(const Sys&, const CmmBuffer<Caching::cached>&, const ImageLayout&, const FrameMeta&);
extern template std::expected<std::optional<Frame>, std::string>
    Frame::allocate(const Sys&, const UserPool<Caching::uncached>&, const ImageLayout&, const FrameMeta&);
extern template std::expected<std::optional<Frame>, std::string>
    Frame::allocate(const Sys&, const UserPool<Caching::cached>&, const ImageLayout&, const FrameMeta&);
extern template std::expected<std::optional<Frame>, std::string>
    Frame::allocate(const Sys&, const CommonPools<Caching::uncached>&, const ImageLayout&, const FrameMeta&);
extern template std::expected<std::optional<Frame>, std::string>
    Frame::allocate(const Sys&, const CommonPools<Caching::cached>&, const ImageLayout&, const FrameMeta&);
extern template std::expected<std::vector<UncachedBuffer>, std::string> Frame::map_planes<Caching::uncached>() const;
extern template std::expected<std::vector<CachedBuffer>, std::string> Frame::map_planes<Caching::cached>() const;

} // namespace axera
