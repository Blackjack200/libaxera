#pragma once

#include <axera/frame/format.hpp>
#include <axera/frame/frame.hpp>
#include <axera/sys/cmm.hpp>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <vector>

namespace axera::ivps {

enum class Rotation : std::uint8_t { none, deg90, deg180, deg270 };

/// `AX_IVPS_CHN_FLIP_MODE_E`: flip is vertical, mirror horizontal.
enum class Flip : std::uint8_t { none, flip, mirror, flip_and_mirror };

enum class HorizontalAlign : std::uint8_t { center, left, right };
enum class VerticalAlign : std::uint8_t { center, top, bottom };

/// How an image is fitted into a differently shaped output
/// (`AX_IVPS_ASPECT_RATIO_T`).
///
/// The part of the output the image does not cover is left as it was: no
/// engine paints the SDK's background colour (`nBgColor`), one-shot or in a
/// pipeline, NV12 or RGB888 (measured on AX650), so it is not offered.
class AspectRatio {
public:
    enum class Mode : std::uint8_t { stretch, fit, manual };

    /// Scale each axis independently to fill the output.
    [[nodiscard]] static constexpr AspectRatio stretch() noexcept { return AspectRatio{}; }

    /// Keep the aspect ratio, place the image by `h`/`v`.
    [[nodiscard]] static constexpr AspectRatio fit(HorizontalAlign h, VerticalAlign v) noexcept {
        AspectRatio a;
        a.mode_       = Mode::fit;
        a.horizontal_ = h;
        a.vertical_   = v;
        return a;
    }

    /// Place the image in `area` of the output. TDP stretches it to the
    /// area; VPP and VGP keep its aspect ratio there, top-left aligned
    /// (measured on AX650).
    [[nodiscard]] static constexpr AspectRatio manual(Rect area) noexcept {
        AspectRatio a;
        a.mode_ = Mode::manual;
        a.area_ = area;
        return a;
    }

    [[nodiscard]] constexpr Mode mode() const noexcept { return mode_; }
    [[nodiscard]] constexpr HorizontalAlign horizontal() const noexcept { return horizontal_; }
    [[nodiscard]] constexpr VerticalAlign vertical() const noexcept { return vertical_; }
    [[nodiscard]] constexpr Rect area() const noexcept { return area_; }

    friend constexpr bool operator==(const AspectRatio&, const AspectRatio&) = default;

private:
    constexpr AspectRatio() noexcept = default;

    Mode mode_                  = Mode::stretch;
    HorizontalAlign horizontal_ = HorizontalAlign::center;
    VerticalAlign vertical_     = VerticalAlign::center;
    Rect area_{};
};

enum class MosaicBlock : std::uint8_t { px2, px4, px8, px16, px32, px64 };

struct Mosaic {
    Rect area;
    MosaicBlock block;
};

/// Colors of a 1-bit bitmap (`AX_BITCOLOR_T`): `color` for set bits, and
/// optionally an inverse color where the background is within `threshold`.
struct BitmapColors {
    Rgb color;
    struct Inversion {
        Rgb color;
        Rgb threshold;
    };
    std::optional<Inversion> inversion = std::nullopt;
};

/// Pixels whose color lies within (or outside) [low, high] are transparent
/// (`AX_COLORKEY_T`).
struct ColorKey {
    enum class Range : std::uint8_t { inside, outside };
    Range transparent;
    Rgb low;
    Rgb high;
};

/// An image to composite (`AX_OVERLAY_T`), borrowed from a frame for one call.
struct Overlay {
    Frame image;
    Point at;
    std::uint8_t alpha = 255;
    std::optional<ColorKey> color_key = std::nullopt;
    std::optional<BitmapColors> bitmap = std::nullopt;
};

/// A bitmap drawn onto a frame (`AX_OSD_BMP_ATTR_T`): ARGB/RGBA pixels, or a
/// 1-bit mask colored by `colors`. Borrowed for one call.
class OsdBitmap {
public:
    /// `pixels` holds `width x height` pixels of `format` (an RGB format
    /// with alpha or without).
    template <Caching C>
    [[nodiscard]] static std::optional<OsdBitmap> image(
        const CmmBuffer<C>& pixels, PixelFormat format, std::uint32_t width, std::uint32_t height,
        Point at, std::uint16_t alpha) noexcept {
        const auto planes = planes_of(format);
        if (width == 0 || height == 0 || !planes || planes->size() != 1) {
            return std::nullopt;
        }
        const auto bits_per_pixel = (*planes)[0].bits_per_pixel;
        constexpr std::array rgb_formats{
            PixelFormat::rgb565,   PixelFormat::rgb888,    PixelFormat::bgr888,    PixelFormat::bgr565,
            PixelFormat::argb4444, PixelFormat::argb1555,  PixelFormat::argb8888,  PixelFormat::argb8565,
            PixelFormat::rgba8888, PixelFormat::rgba5551,  PixelFormat::rgba4444,  PixelFormat::rgba5658,
            PixelFormat::abgr4444, PixelFormat::abgr1555,  PixelFormat::abgr8888,  PixelFormat::abgr8565,
            PixelFormat::bgra8888, PixelFormat::bgra5551,  PixelFormat::bgra4444,  PixelFormat::bgra5658,
        };
        if (std::find(rgb_formats.begin(), rgb_formats.end(), format) == rgb_formats.end()) {
            return std::nullopt;
        }
        if (bits_per_pixel % 8U != 0) {
            return std::nullopt;
        }
        const std::uint64_t pixels_needed = std::uint64_t{width} * height;
        if (pixels_needed > pixels.size() / (bits_per_pixel / 8U)) {
            return std::nullopt;
        }
        return OsdBitmap{pixels.phys(), pixels.bytes(), format, width, height, at, alpha, std::nullopt};
    }

    /// `bits` holds a `width x height` 1-bit mask.
    template <Caching C>
    [[nodiscard]] static std::optional<OsdBitmap> mask(
        const CmmBuffer<C>& bits, std::uint32_t width, std::uint32_t height, Point at, std::uint16_t alpha,
        const BitmapColors& colors) noexcept {
        if (width == 0 || height == 0) {
            return std::nullopt;
        }
        const std::uint64_t pixel_count = std::uint64_t{width} * height;
        const std::uint64_t bytes_needed = pixel_count / 8U + (pixel_count % 8U != 0);
        if (bytes_needed > bits.size()) {
            return std::nullopt;
        }
        return OsdBitmap{bits.phys(), bits.bytes(), PixelFormat::bitmap, width, height, at, alpha, colors};
    }

    [[nodiscard]] PhysAddr phys() const noexcept { return phys_; }
    [[nodiscard]] std::span<const std::byte> pixels() const noexcept { return pixels_; }
    [[nodiscard]] PixelFormat format() const noexcept { return format_; }
    [[nodiscard]] std::uint32_t width() const noexcept { return width_; }
    [[nodiscard]] std::uint32_t height() const noexcept { return height_; }
    [[nodiscard]] Point at() const noexcept { return at_; }
    [[nodiscard]] std::uint16_t alpha() const noexcept { return alpha_; }
    [[nodiscard]] const std::optional<BitmapColors>& colors() const noexcept { return colors_; }

private:
    OsdBitmap(PhysAddr phys, std::span<const std::byte> pixels, PixelFormat format, std::uint32_t width,
              std::uint32_t height, Point at, std::uint16_t alpha, std::optional<BitmapColors> colors) noexcept
        : phys_{phys}, pixels_{pixels}, format_{format}, width_{width}, height_{height}, at_{at}, alpha_{alpha},
          colors_{colors} {}

    PhysAddr phys_;
    std::span<const std::byte> pixels_; // borrowed from the caller's buffer for one call
    PixelFormat format_;
    std::uint32_t width_;
    std::uint32_t height_;
    Point at_;
    std::uint16_t alpha_;
    std::optional<BitmapColors> colors_;
};

/// Horizontal scale ratio band a coefficient level applies to
/// (`AX_IVPS_SCALE_RANGE_TYPE_E`): below 8/64, at least n/64, above 1.
enum class ScaleRange : std::uint8_t {
    below_8_64, from_8_64, from_16_64, from_24_64, from_32_64, from_40_64, from_48_64, from_56_64, above_1,
};

enum class CoefLevel : std::uint8_t { level0, level1, level2, level3, level4, level5, level6 };

struct ScaleCoefLevels {
    CoefLevel horizontal_luma;
    CoefLevel horizontal_chroma;
    CoefLevel vertical_luma;
    CoefLevel vertical_chroma;
};

/// Explicit scale steps, input / output in 1/1024 units (`AX_IVPS_SCALE_STEP_T`).
struct ScaleStep {
    std::uint16_t width;
    std::uint16_t height;
};

/// Per-pixel alpha for VGP blending (`AX_IVPS_ALPHA_LUT_T`).
struct AlphaLut {
    enum class Polarity : std::uint8_t { direct, reversed };
    PhysAddr table;
    Polarity polarity = Polarity::direct;
};

/// A 3x3 projective transform, row-major, applied destination -> source.
/// Real-valued here; the SDK's 1e-6 fixed point is applied at the call.
/// `[2][2]` must not be 0; the last row [0, 0, 1] makes it affine.
using PerspectiveMatrix = std::array<double, 9>;

/// Lens distortion correction (`AX_IVPS_LDC_ATTR_T`).
struct LdcAttr {
    /// Field-of-view ratios in [0, 100]: one for both axes, or one per axis.
    struct KeepAspect {
        std::int16_t ratio;
    };
    struct PerAxis {
        std::int16_t x_ratio;
        std::int16_t y_ratio;
    };
    std::optional<KeepAspect> keep_aspect = std::nullopt; // set: keep aspect; else per_axis is used
    PerAxis per_axis{};
    std::int16_t center_x_offset   = 0; // [-511, 511]
    std::int16_t center_y_offset   = 0; // [-511, 511]
    std::int16_t distortion_ratio  = 0; // [-10000, 10000]; < 0 pincushion, > 0 barrel
    std::int8_t spread_coefficient = 0; // [-18, 18]
};

/// Lens distortion correction from camera intrinsics (`AX_IVPS_LDC_V2_ATTR_T`).
/// Real-valued; the SDK's fixed point (1e-2 for the matrix, 1e-6 for the
/// coefficients) is applied at the call.
struct LdcV2Attr {
    double focus_x;
    double focus_y;
    double center_x;
    double center_y;
    std::array<double, 8> distortion; // k1, k2, p1, p2, k3, k4, k5, k6
};

// No user mesh (`AX_IVPS_MAP_USER_ATTR_T`): `AX_IVPS_GdcWorkRun` with one
// oopsed the AX650 kernel (NULL write in ax_gdc's axgdc_meshtile_update,
// board reboot) for a 33x33 mesh on 640x480 NV12, so no wrapper path can
// hand the SDK a mesh.

} // namespace axera::ivps
