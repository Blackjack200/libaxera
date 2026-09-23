#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string_view>

namespace axera {

/// Image formats (`AX_IMG_FORMAT_E`). Enumerator values are the SDK's codes;
/// names are the SDK's, so `rgb888` stores B, G, R as the SDK documents.
enum class PixelFormat : std::uint8_t {
    yuv400                            = 0x00,
    yuv420_planar                     = 0x01, // I420
    yuv420_planar_vu                  = 0x02, // YV12
    yuv420_semiplanar                 = 0x03, // NV12
    yuv420_semiplanar_vu              = 0x04, // NV21
    yuv422_planar                     = 0x08, // I422
    yuv422_planar_vu                  = 0x09, // YV16
    yuv422_semiplanar                 = 0x0A, // NV16
    yuv422_semiplanar_vu              = 0x0B, // NV61
    yuv422_interleaved_yuvy           = 0x0C,
    yuv422_interleaved_yuyv           = 0x0D,
    yuv422_interleaved_uyvy           = 0x0E,
    yuv422_interleaved_vyuy           = 0x0F,
    yuv422_interleaved_yvyu           = 0x10,
    yuv444_planar                     = 0x14,
    yuv444_planar_vu                  = 0x15,
    yuv444_semiplanar                 = 0x16,
    yuv444_semiplanar_vu              = 0x17,
    yuv444_packed                     = 0x18,
    yuv400_10bit                      = 0x20,
    yuv420_planar_10bit_uv_packed_4y5b = 0x24,
    yuv420_planar_10bit_i010          = 0x25,
    yuv420_semiplanar_10bit_p101010   = 0x28,
    yuv420_semiplanar_10bit_p010      = 0x2A,
    yuv420_semiplanar_10bit_p016      = 0x2C,
    yuv420_semiplanar_10bit_i016      = 0x2E,
    yuv420_semiplanar_10bit_12p16b    = 0x2F,
    yuv444_packed_10bit_p010          = 0x30,
    yuv444_packed_10bit_p101010       = 0x32,
    yuv422_semiplanar_10bit_p101010   = 0x33,
    yuv422_semiplanar_10bit_p010      = 0x34,
    bayer_raw_8bpp                    = 0x80,
    bayer_raw_10bpp                   = 0x81,
    bayer_raw_12bpp                   = 0x82,
    bayer_raw_14bpp                   = 0x83,
    bayer_raw_16bpp                   = 0x84,
    bayer_raw_10bpp_packed            = 0x85,
    bayer_raw_12bpp_packed            = 0x86,
    bayer_raw_14bpp_packed            = 0x87,
    rgb565                            = 0xA0,
    rgb888                            = 0xA1,
    krgb444                           = 0xA2,
    krgb555                           = 0xA3,
    krgb888                           = 0xA4,
    bgr888                            = 0xA5,
    bgr565                            = 0xA6,
    argb4444                          = 0xC5,
    argb1555                          = 0xC6,
    argb8888                          = 0xC7,
    argb8565                          = 0xC8,
    rgba8888                          = 0xC9,
    rgba5551                          = 0xCA,
    rgba4444                          = 0xCB,
    rgba5658                          = 0xCC,
    abgr4444                          = 0xCD,
    abgr1555                          = 0xCE,
    abgr8888                          = 0xCF,
    abgr8565                          = 0xD0,
    bgra8888                          = 0xD1,
    bgra5551                          = 0xD2,
    bgra4444                          = 0xD3,
    bgra5658                          = 0xD4,
    bitmap                            = 0xE0,
};

[[nodiscard]] std::string_view to_string(PixelFormat format) noexcept;

/// How one plane samples the image. libaxera strides are in pixels; the SDK's
/// `u32PicStride` is in bytes, and `frame/sdk.hpp` converts at that boundary
/// (the two only differ for planes wider than 8 bits). A plane's stride
/// is the image stride shifted right by `horizontal_shift`, its row count the
/// height shifted right by `vertical_shift` (rounded up), and each of its
/// pixels takes `bits_per_pixel` bits.
struct PlaneFormat {
    std::uint8_t bits_per_pixel;
    std::uint8_t horizontal_shift;
    std::uint8_t vertical_shift;

    friend constexpr bool operator==(PlaneFormat, PlaneFormat) = default;
};

/// The planes of a format whose storage the SDK documents. `nullopt` for
/// formats it leaves unspecified (e.g. unpacked Bayer 10/12/14, 12P16B,
/// KRGB, bitmap); frames of those can be adopted from the SDK but not laid out.
[[nodiscard]] std::optional<std::span<const PlaneFormat>> planes_of(PixelFormat format) noexcept;

/// A power-of-two stride alignment in pixels, as engines demand (IVE 16,
/// compressed TDP 64, GDC 128).
enum class StrideAlignment : std::uint16_t {
    x1   = 1,
    x2   = 2,
    x16  = 16,
    x32  = 32,
    x64  = 64,
    x128 = 128,
    x256 = 256,
};

/// Placement of one plane inside a contiguous image buffer.
struct PlaneLayout {
    std::uint32_t stride;  // pixels
    std::uint32_t rows;
    std::uint32_t bytes;
    std::uint32_t offset;  // from the start of the image buffer

    friend constexpr bool operator==(const PlaneLayout&, const PlaneLayout&) = default;
};

/// A fully determined image geometry: format, size, stride, and the planes
/// laid out back to back. Only constructible for formats with a documented
/// storage, positive sizes, strides that cover the width and subsample
/// evenly, and a total that fits in 32 bits.
class ImageLayout {
public:
    /// Stride = width rounded up to `alignment` (and to the chroma
    /// subsampling).
    [[nodiscard]] static std::optional<ImageLayout>
        create(PixelFormat format, std::uint32_t width, std::uint32_t height,
               StrideAlignment alignment = StrideAlignment::x16) noexcept;

    /// An explicit stride, in pixels.
    [[nodiscard]] static std::optional<ImageLayout>
        with_stride(PixelFormat format, std::uint32_t width, std::uint32_t height, std::uint32_t stride) noexcept;

    [[nodiscard]] PixelFormat format() const noexcept { return format_; }
    [[nodiscard]] std::uint32_t width() const noexcept { return width_; }
    [[nodiscard]] std::uint32_t height() const noexcept { return height_; }
    [[nodiscard]] std::uint32_t stride() const noexcept { return stride_; }
    [[nodiscard]] std::span<const PlaneLayout> planes() const noexcept {
        return std::span{planes_}.first(plane_count_);
    }
    [[nodiscard]] std::uint32_t total_bytes() const noexcept { return total_bytes_; }

    friend bool operator==(const ImageLayout&, const ImageLayout&) = default;

private:
    ImageLayout() = default;

    PixelFormat format_{};
    std::uint32_t width_  = 0;
    std::uint32_t height_ = 0;
    std::uint32_t stride_ = 0;
    std::array<PlaneLayout, 3> planes_{};
    std::uint8_t plane_count_  = 0;
    std::uint32_t total_bytes_ = 0;
};

} // namespace axera
