#include <axera/frame/format.hpp>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string_view>

namespace axera {

namespace {

// Plane tables, from the storage the SDK documents in ax_global_type.h.
constexpr PlaneFormat k8{8, 0, 0};
constexpr std::array kGray8{k8};
constexpr std::array kI420{k8, PlaneFormat{8, 1, 1}, PlaneFormat{8, 1, 1}};
constexpr std::array kNv12{k8, PlaneFormat{8, 0, 1}};
constexpr std::array kI422{k8, PlaneFormat{8, 1, 0}, PlaneFormat{8, 1, 0}};
constexpr std::array kNv16{k8, PlaneFormat{8, 0, 0}};
constexpr std::array kPacked16{PlaneFormat{16, 0, 0}};
constexpr std::array kI444{k8, k8, k8};
constexpr std::array kNv24{k8, PlaneFormat{16, 0, 0}};
constexpr std::array kPacked24{PlaneFormat{24, 0, 0}};
constexpr std::array kPacked32{PlaneFormat{32, 0, 0}};
constexpr std::array kPacked48{PlaneFormat{48, 0, 0}};
constexpr std::array kPacked30{PlaneFormat{30, 0, 0}};
constexpr std::array kI010{PlaneFormat{16, 0, 0}, PlaneFormat{16, 1, 1}, PlaneFormat{16, 1, 1}};
constexpr std::array kP010{PlaneFormat{16, 0, 0}, PlaneFormat{16, 0, 1}};
constexpr std::array kP101010{PlaneFormat{10, 0, 0}, PlaneFormat{10, 0, 1}};
constexpr std::array kP101010_422{PlaneFormat{10, 0, 0}, PlaneFormat{10, 0, 0}};
constexpr std::array kP010_422{PlaneFormat{16, 0, 0}, PlaneFormat{16, 0, 0}};
constexpr std::array kRaw8{PlaneFormat{8, 0, 0}};
constexpr std::array kRaw10Packed{PlaneFormat{10, 0, 0}};
constexpr std::array kRaw12Packed{PlaneFormat{12, 0, 0}};
constexpr std::array kRaw14Packed{PlaneFormat{14, 0, 0}};

[[nodiscard]] constexpr std::uint32_t round_up(std::uint32_t v, std::uint32_t multiple) noexcept {
    return (v + multiple - 1U) / multiple * multiple;
}

[[nodiscard]] constexpr std::uint8_t max_horizontal_shift(std::span<const PlaneFormat> planes) noexcept {
    std::uint8_t shift = 0;
    for (const PlaneFormat& p : planes) {
        shift = std::max(shift, p.horizontal_shift);
    }
    return shift;
}

} // namespace

std::optional<std::span<const PlaneFormat>> planes_of(PixelFormat format) noexcept {
    switch (format) {
    case PixelFormat::yuv400: return kGray8;
    case PixelFormat::yuv420_planar:
    case PixelFormat::yuv420_planar_vu: return kI420;
    case PixelFormat::yuv420_semiplanar:
    case PixelFormat::yuv420_semiplanar_vu: return kNv12;
    case PixelFormat::yuv422_planar:
    case PixelFormat::yuv422_planar_vu: return kI422;
    case PixelFormat::yuv422_semiplanar:
    case PixelFormat::yuv422_semiplanar_vu: return kNv16;
    case PixelFormat::yuv422_interleaved_yuvy:
    case PixelFormat::yuv422_interleaved_yuyv:
    case PixelFormat::yuv422_interleaved_uyvy:
    case PixelFormat::yuv422_interleaved_vyuy:
    case PixelFormat::yuv422_interleaved_yvyu: return kPacked16;
    case PixelFormat::yuv444_planar:
    case PixelFormat::yuv444_planar_vu: return kI444;
    case PixelFormat::yuv444_semiplanar:
    case PixelFormat::yuv444_semiplanar_vu: return kNv24;
    case PixelFormat::yuv444_packed: return kPacked24;
    case PixelFormat::yuv420_planar_10bit_i010: return kI010;
    case PixelFormat::yuv420_semiplanar_10bit_p101010: return kP101010;
    case PixelFormat::yuv420_semiplanar_10bit_p010:
    case PixelFormat::yuv420_semiplanar_10bit_p016:
    case PixelFormat::yuv420_semiplanar_10bit_i016: return kP010;
    case PixelFormat::yuv444_packed_10bit_p010: return kPacked48;
    case PixelFormat::yuv444_packed_10bit_p101010: return kPacked30;
    case PixelFormat::yuv422_semiplanar_10bit_p101010: return kP101010_422;
    case PixelFormat::yuv422_semiplanar_10bit_p010: return kP010_422;
    case PixelFormat::bayer_raw_8bpp: return kRaw8;
    case PixelFormat::bayer_raw_16bpp: return kPacked16;
    case PixelFormat::bayer_raw_10bpp_packed: return kRaw10Packed;
    case PixelFormat::bayer_raw_12bpp_packed: return kRaw12Packed;
    case PixelFormat::bayer_raw_14bpp_packed: return kRaw14Packed;
    case PixelFormat::rgb565:
    case PixelFormat::bgr565:
    case PixelFormat::argb4444:
    case PixelFormat::argb1555:
    case PixelFormat::rgba5551:
    case PixelFormat::rgba4444:
    case PixelFormat::abgr4444:
    case PixelFormat::abgr1555:
    case PixelFormat::bgra5551:
    case PixelFormat::bgra4444: return kPacked16;
    case PixelFormat::rgb888:
    case PixelFormat::bgr888:
    case PixelFormat::argb8565:
    case PixelFormat::rgba5658:
    case PixelFormat::abgr8565:
    case PixelFormat::bgra5658: return kPacked24;
    case PixelFormat::argb8888:
    case PixelFormat::rgba8888:
    case PixelFormat::abgr8888:
    case PixelFormat::bgra8888: return kPacked32;
    case PixelFormat::yuv400_10bit:
    case PixelFormat::yuv420_planar_10bit_uv_packed_4y5b:
    case PixelFormat::yuv420_semiplanar_10bit_12p16b:
    case PixelFormat::bayer_raw_10bpp:
    case PixelFormat::bayer_raw_12bpp:
    case PixelFormat::bayer_raw_14bpp:
    case PixelFormat::krgb444:
    case PixelFormat::krgb555:
    case PixelFormat::krgb888:
    case PixelFormat::bitmap: return std::nullopt;
    }
    return std::nullopt;
}

std::string_view to_string(PixelFormat format) noexcept {
    switch (format) {
    case PixelFormat::yuv400: return "YUV400";
    case PixelFormat::yuv420_planar: return "I420";
    case PixelFormat::yuv420_planar_vu: return "YV12";
    case PixelFormat::yuv420_semiplanar: return "NV12";
    case PixelFormat::yuv420_semiplanar_vu: return "NV21";
    case PixelFormat::yuv422_planar: return "I422";
    case PixelFormat::yuv422_planar_vu: return "YV16";
    case PixelFormat::yuv422_semiplanar: return "NV16";
    case PixelFormat::yuv422_semiplanar_vu: return "NV61";
    case PixelFormat::yuv422_interleaved_yuvy: return "YUVY";
    case PixelFormat::yuv422_interleaved_yuyv: return "YUYV";
    case PixelFormat::yuv422_interleaved_uyvy: return "UYVY";
    case PixelFormat::yuv422_interleaved_vyuy: return "VYUY";
    case PixelFormat::yuv422_interleaved_yvyu: return "YVYU";
    case PixelFormat::yuv444_planar: return "I444";
    case PixelFormat::yuv444_planar_vu: return "YV24";
    case PixelFormat::yuv444_semiplanar: return "NV24";
    case PixelFormat::yuv444_semiplanar_vu: return "NV42";
    case PixelFormat::yuv444_packed: return "YUV444_PACKED";
    case PixelFormat::yuv400_10bit: return "YUV400_10BIT";
    case PixelFormat::yuv420_planar_10bit_uv_packed_4y5b: return "YUV420P_10BIT_4Y5B";
    case PixelFormat::yuv420_planar_10bit_i010: return "I010";
    case PixelFormat::yuv420_semiplanar_10bit_p101010: return "YUV420SP_P101010";
    case PixelFormat::yuv420_semiplanar_10bit_p010: return "P010";
    case PixelFormat::yuv420_semiplanar_10bit_p016: return "P016";
    case PixelFormat::yuv420_semiplanar_10bit_i016: return "I016";
    case PixelFormat::yuv420_semiplanar_10bit_12p16b: return "YUV420SP_12P16B";
    case PixelFormat::yuv444_packed_10bit_p010: return "YUV444_PACKED_P010";
    case PixelFormat::yuv444_packed_10bit_p101010: return "YUV444_PACKED_P101010";
    case PixelFormat::yuv422_semiplanar_10bit_p101010: return "YUV422SP_P101010";
    case PixelFormat::yuv422_semiplanar_10bit_p010: return "YUV422SP_P010";
    case PixelFormat::bayer_raw_8bpp: return "RAW8";
    case PixelFormat::bayer_raw_10bpp: return "RAW10";
    case PixelFormat::bayer_raw_12bpp: return "RAW12";
    case PixelFormat::bayer_raw_14bpp: return "RAW14";
    case PixelFormat::bayer_raw_16bpp: return "RAW16";
    case PixelFormat::bayer_raw_10bpp_packed: return "RAW10_PACKED";
    case PixelFormat::bayer_raw_12bpp_packed: return "RAW12_PACKED";
    case PixelFormat::bayer_raw_14bpp_packed: return "RAW14_PACKED";
    case PixelFormat::rgb565: return "RGB565";
    case PixelFormat::rgb888: return "RGB888";
    case PixelFormat::krgb444: return "KRGB444";
    case PixelFormat::krgb555: return "KRGB555";
    case PixelFormat::krgb888: return "KRGB888";
    case PixelFormat::bgr888: return "BGR888";
    case PixelFormat::bgr565: return "BGR565";
    case PixelFormat::argb4444: return "ARGB4444";
    case PixelFormat::argb1555: return "ARGB1555";
    case PixelFormat::argb8888: return "ARGB8888";
    case PixelFormat::argb8565: return "ARGB8565";
    case PixelFormat::rgba8888: return "RGBA8888";
    case PixelFormat::rgba5551: return "RGBA5551";
    case PixelFormat::rgba4444: return "RGBA4444";
    case PixelFormat::rgba5658: return "RGBA5658";
    case PixelFormat::abgr4444: return "ABGR4444";
    case PixelFormat::abgr1555: return "ABGR1555";
    case PixelFormat::abgr8888: return "ABGR8888";
    case PixelFormat::abgr8565: return "ABGR8565";
    case PixelFormat::bgra8888: return "BGRA8888";
    case PixelFormat::bgra5551: return "BGRA5551";
    case PixelFormat::bgra4444: return "BGRA4444";
    case PixelFormat::bgra5658: return "BGRA5658";
    case PixelFormat::bitmap: return "BITMAP";
    }
    return "?";
}

std::optional<ImageLayout> ImageLayout::with_stride(
    PixelFormat format, std::uint32_t width, std::uint32_t height, std::uint32_t stride) noexcept {
    const auto planes = planes_of(format);
    if (!planes || width == 0 || height == 0 || stride < width) {
        return std::nullopt;
    }
    // Every plane's stride must be a whole number of that plane's pixels.
    const std::uint32_t granule = 1U << max_horizontal_shift(*planes);
    if (stride % granule != 0) {
        return std::nullopt;
    }

    ImageLayout layout;
    layout.format_      = format;
    layout.width_       = width;
    layout.height_      = height;
    layout.stride_      = stride;
    layout.plane_count_ = static_cast<std::uint8_t>(planes->size());

    std::uint64_t offset = 0;
    for (std::size_t i = 0; i < planes->size(); ++i) {
        const PlaneFormat& p      = (*planes)[i];
        const std::uint32_t pstride = stride >> p.horizontal_shift;
        const std::uint32_t row_granule = 1U << p.vertical_shift;
        const std::uint32_t rows = height / row_granule + (height % row_granule != 0);
        const std::uint64_t row_bits = std::uint64_t{pstride} * rows;
        if (row_bits > UINT64_MAX / p.bits_per_pixel) {
            return std::nullopt;
        }
        const std::uint64_t bits = row_bits * p.bits_per_pixel;
        const std::uint64_t bytes = bits / 8U + (bits % 8U != 0);
        if (bytes > UINT32_MAX - offset) {
            return std::nullopt;
        }
        std::span{layout.planes_}[i] = PlaneLayout{
            .stride = pstride,
            .rows   = rows,
            .bytes  = static_cast<std::uint32_t>(bytes),
            .offset = static_cast<std::uint32_t>(offset),
        };
        offset += bytes;
    }
    layout.total_bytes_ = static_cast<std::uint32_t>(offset);
    return layout;
}

std::optional<ImageLayout> ImageLayout::create(
    PixelFormat format, std::uint32_t width, std::uint32_t height, StrideAlignment alignment) noexcept {
    const auto planes = planes_of(format);
    if (!planes || width == 0 || width > UINT32_MAX / 2) {
        return std::nullopt;
    }
    const std::uint32_t granule =
        std::max(static_cast<std::uint32_t>(alignment), 1U << max_horizontal_shift(*planes));
    return with_stride(format, width, height, round_up(width, granule));
}

} // namespace axera
