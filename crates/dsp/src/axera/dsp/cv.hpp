#pragma once

// Image operators that run on a DSP core (`ax_dsp_cv_api.h`). They need a
// core running operator firmware, e.g. `Firmware::standard` with the
// board's `/opt/data/dsp/{sram,itcm}.bin`.
//
// Operands name physical memory; every operator blocks until the DSP is
// done. Operands keep their memory alive; the CPU side must be flushed
// before and invalidated after (or use uncached buffers).

#include <axera/dsp/core.hpp>
#include <axera/frame/frame.hpp>
#include <axera/sys/cmm.hpp>
#include <axera/sys/sys.hpp>

#include <complex>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>

namespace axera::dsp {

/// A 2-D byte matrix in physical memory: `rows()` rows of `row_bytes()`
/// bytes, `stride()` bytes apart.
class Plane {
public:
    /// `nullopt` when a dimension is zero, `stride < row_bytes`, or the
    /// matrix does not fit in `buffer`.
    template <Caching C>
    [[nodiscard]] static std::optional<Plane>
        of(const CmmBuffer<C>& buffer, std::uint32_t row_bytes, std::uint32_t rows, std::uint32_t stride);

    /// Rows back to back (`stride == row_bytes`).
    template <Caching C>
    [[nodiscard]] static std::optional<Plane>
        packed(const CmmBuffer<C>& buffer, std::uint32_t row_bytes, std::uint32_t rows) {
        return of(buffer, row_bytes, rows, row_bytes);
    }

    /// The luma plane of an 8-bit gray (`yuv400`) frame; `nullopt` for any
    /// other format.
    [[nodiscard]] static std::optional<Plane> of(const Frame& gray);

    [[nodiscard]] PhysAddr phys() const noexcept { return phys_; }
    [[nodiscard]] std::uint32_t row_bytes() const noexcept { return row_bytes_; }
    [[nodiscard]] std::uint32_t rows() const noexcept { return rows_; }
    [[nodiscard]] std::uint32_t stride() const noexcept { return stride_; }
    [[nodiscard]] bool same_shape(const Plane& other) const noexcept {
        return row_bytes_ == other.row_bytes_ && rows_ == other.rows_;
    }

private:
    friend class Nv12;

    Plane(PhysAddr phys, std::uint32_t row_bytes, std::uint32_t rows, std::uint32_t stride,
          std::shared_ptr<const void> owner) noexcept
        : phys_{phys}, row_bytes_{row_bytes}, rows_{rows}, stride_{stride}, owner_{std::move(owner)} {}

    PhysAddr phys_;
    std::uint32_t row_bytes_;
    std::uint32_t rows_;
    std::uint32_t stride_;
    std::shared_ptr<const void> owner_; // keeps the memory allocated
};

/// An 8-bit NV12 image: a luma plane of `width x height` and an interleaved
/// UV plane of `width x height/2` bytes, both rows `stride` bytes apart.
/// Width and height are even.
class Nv12 {
public:
    /// Luma at the start of `buffer`, chroma right after `stride * height`
    /// bytes. `nullopt` for odd or zero dimensions, `stride < width`, or a
    /// buffer too small.
    template <Caching C>
    [[nodiscard]] static std::optional<Nv12>
        in(const CmmBuffer<C>& buffer, std::uint32_t width, std::uint32_t height, std::uint32_t stride);

    /// An NV12 (`yuv420_semiplanar`) frame whose planes share a stride.
    [[nodiscard]] static std::optional<Nv12> of(const Frame& frame);

    [[nodiscard]] std::uint32_t width() const noexcept { return luma_.row_bytes(); }
    [[nodiscard]] std::uint32_t height() const noexcept { return luma_.rows(); }
    [[nodiscard]] std::uint32_t stride() const noexcept { return luma_.stride(); }
    [[nodiscard]] const Plane& luma() const noexcept { return luma_; }
    [[nodiscard]] const Plane& chroma() const noexcept { return chroma_; }

private:
    Nv12(Plane luma, Plane chroma) noexcept : luma_{std::move(luma)}, chroma_{std::move(chroma)} {}

    Plane luma_;
    Plane chroma_;
};

/// Three planes of one shape and stride: YUV 4:4:4 or planar RGB.
class Planar3 {
public:
    /// `nullopt` unless the three planes agree in shape and stride.
    [[nodiscard]] static std::optional<Planar3> of(Plane first, Plane second, Plane third);

    [[nodiscard]] const Plane& first() const noexcept { return first_; }
    [[nodiscard]] const Plane& second() const noexcept { return second_; }
    [[nodiscard]] const Plane& third() const noexcept { return third_; }

private:
    Planar3(Plane a, Plane b, Plane c) noexcept : first_{std::move(a)}, second_{std::move(b)}, third_{std::move(c)} {}

    Plane first_;
    Plane second_;
    Plane third_;
};

/// A 256-entry byte table in physical memory.
class Lut {
public:
    /// The first 256 bytes of `buffer`; `nullopt` when it is shorter.
    template <Caching C>
    [[nodiscard]] static std::optional<Lut> of(const CmmBuffer<C>& buffer);

    [[nodiscard]] PhysAddr phys() const noexcept { return phys_; }

private:
    Lut(PhysAddr phys, std::shared_ptr<const void> owner) noexcept : phys_{phys}, owner_{std::move(owner)} {}

    PhysAddr phys_;
    std::shared_ptr<const void> owner_;
};

enum class Interpolation : std::uint8_t { bilinear, nearest };

/// Which planes of an NV12 image a resize touches.
enum class Nv12Planes : std::uint8_t { both, luma, chroma };

enum class Rotation : std::uint8_t { clockwise_90, counterclockwise_90 };

/// Side of the square SAD matching window.
enum class SadWindow : std::uint8_t { w3 = 3, w5 = 5, w7 = 7, w9 = 9 };

/// Side of the square blocks `block_sad` sums over.
enum class SadBlock : std::uint8_t { b16 = 16, b8 = 8, b4 = 4 };

/// Two-level output of `block_sad`: `at_or_below` where a block's sum is
/// `<= threshold`, `above` elsewhere.
struct SadThreshold {
    std::uint16_t threshold;
    std::uint8_t at_or_below;
    std::uint8_t above;
};

/// A window of an NV12 image; x, y, width and height even.
class Window {
public:
    /// `nullopt` unless all four are even and the size is non-zero.
    [[nodiscard]] static constexpr std::optional<Window>
        of(std::uint32_t x, std::uint32_t y, std::uint32_t width, std::uint32_t height) noexcept {
        if (width == 0 || height == 0 || ((x | y | width | height) & 1U) != 0) {
            return std::nullopt;
        }
        return Window{x, y, width, height};
    }

    [[nodiscard]] constexpr std::uint32_t x() const noexcept { return x_; }
    [[nodiscard]] constexpr std::uint32_t y() const noexcept { return y_; }
    [[nodiscard]] constexpr std::uint32_t width() const noexcept { return width_; }
    [[nodiscard]] constexpr std::uint32_t height() const noexcept { return height_; }

private:
    constexpr Window(std::uint32_t x, std::uint32_t y, std::uint32_t w, std::uint32_t h) noexcept
        : x_{x}, y_{y}, width_{w}, height_{h} {}

    std::uint32_t x_;
    std::uint32_t y_;
    std::uint32_t width_;
    std::uint32_t height_;
};

/// The operator library on one core (`AX_DSP_CV_Init` / `AX_DSP_CV_Exit`
/// with the last handle). A shared handle; keeps the core running.
///
/// Every operator validates its operands' shapes first: the library does
/// little checking of its own, and an operator the DSP fails on leaves the
/// library unable to run any further operator on that core, with teardown
/// hanging (measured).
class Cv {
public:
    [[nodiscard]] static std::expected<Cv, std::string> attach(const Core& core);

    Cv(const Cv&)            = default;
    Cv& operator=(const Cv&) = default;
    ~Cv()                    = default;

    [[nodiscard]] const Core& core() const noexcept { return core_; }

    /// Scale `src` to `dst`'s size (`AX_DSP_CV_ResizeAll`). Bilinear samples
    /// at pixel centres, `(x + 0.5) * src / dst - 0.5`, within 1 of the exact
    /// value; it filters vertically, then horizontally, rounding half up
    /// after each pass (bit-exact for halving). Nearest takes, per axis with
    /// `k = floor(2^16 * src / dst)`, source pixel `(x * k) >> 16` when
    /// shrinking and the pixel centre `((2x + 1) * k / 2) >> 16` when growing
    /// (bit-exact both ways, measured).
    /// With `luma` / `chroma` the other plane of `dst` is not written.
    [[nodiscard]] std::expected<void, std::string>
        resize(const Nv12& src, const Nv12& dst, Interpolation interpolation, Nv12Planes planes = Nv12Planes::both) const;

    /// Scale an 8-bit gray plane.
    [[nodiscard]] std::expected<void, std::string>
        resize(const Plane& src, const Plane& dst, Interpolation interpolation) const;

    /// NV12 to packed YUYV 4:2:2 (`dst`: `2 * width` bytes by `height`
    /// rows); each chroma row serves two output rows.
    [[nodiscard]] std::expected<void, std::string> to_yuyv(const Nv12& src, const Plane& dst) const;

    /// Planar YUV 4:4:4 (full range, BT.709) to packed R, G, B, 255 bytes
    /// (`dst`: `4 * width` bytes per row).
    [[nodiscard]] std::expected<void, std::string> yuv444_to_rgbx(const Planar3& yuv, const Plane& dst) const;

    /// Packed 3-byte pixels into three planes, and back.
    [[nodiscard]] std::expected<void, std::string> deinterleave(const Plane& packed, const Planar3& planes) const;
    [[nodiscard]] std::expected<void, std::string> interleave(const Planar3& planes, const Plane& packed) const;

    /// Losslessly pack 8-bit Bayer raw into NV12 (`AX_DSP_CV_CVTCOLOR_AX_BAYER_RAW_8BPP_YUV`):
    /// every 3 raw bytes `r0 r1 r2` of a row become luma `r1 r0`, and the
    /// `r2` of an even and the following odd row interleave into chroma.
    /// `raw` is `3n` bytes wide, a multiple of 192 (the library refuses
    /// widths that are not multiples of 64); `dst` is `2n` wide and as tall.
    [[nodiscard]] std::expected<void, std::string> pack_raw8(const Plane& raw, const Nv12& dst) const;

    /// Put two packed 4:2:2 images (2 bytes per pixel) side by side
    /// (`AX_DSP_CV_JointLR`). Both halves must have the same shape and be
    /// tightly packed: the DSP reads the right half with the left half's
    /// stride and mishandles padded rows (measured).
    [[nodiscard]] std::expected<void, std::string>
        join(const Plane& left, const Plane& right, const Plane& dst) const;

    /// Per-pixel disparity by SAD block matching (`AX_DSP_CV_SAD`): for each
    /// pixel, the `d` in `[0, max_disparity]` minimising the window's sum of
    /// `|left(x) - right(x - d)|`, borders clamped. Matches the sample's CPU
    /// reference except within `max_disparity` columns of the left edge and
    /// `window / 2` of the right edge (measured). Rows must be a multiple of
    /// 64 bytes: other widths wedge the library (measured).
    [[nodiscard]] std::expected<void, std::string> disparity(
        const Plane& left, const Plane& right, const Plane& dst, SadWindow window, std::uint8_t max_disparity) const;

    /// Sum of absolute differences over `block x block` tiles
    /// (`AX_DSP_CV_SAD_EX`). `sad` receives the low byte of each sum (the
    /// SDK's "8-bit SAD" wraps, measured), `thresholded` the two-level map
    /// of the full sum. Output planes are `width / block` by `height / block`.
    [[nodiscard]] std::expected<void, std::string> block_sad(
        const Plane& a, const Plane& b, SadBlock block, SadThreshold threshold, const Plane& sad,
        const Plane& thresholded) const;

    /// `dst = table[src]` per byte (`AX_DSP_CV_MAP`). Rows must be a
    /// multiple of 64 bytes: other widths wedge the library (measured).
    [[nodiscard]] std::expected<void, std::string> lookup(const Plane& src, const Lut& table, const Plane& dst) const;

    /// Byte-exact 2-D copy (`AX_DSP_CV_COPY`); nothing outside `dst`'s rows is written.
    [[nodiscard]] std::expected<void, std::string> copy(const Plane& src, const Plane& dst) const;

    /// Copy `window` of `src` into `dst` at (`x`, `y`) (`AX_DSP_CV_NV12COPY`),
    /// both planes; nothing else of `dst` is written.
    [[nodiscard]] std::expected<void, std::string>
        copy_window(const Nv12& src, Window window, const Nv12& dst, std::uint32_t x, std::uint32_t y) const;

    /// `AX_DSP_CV_NV12Rotate`; `dst` is `src` transposed in size.
    [[nodiscard]] std::expected<void, std::string> rotate(const Nv12& src, const Nv12& dst, Rotation rotation) const;

private:
    Cv(Core core, std::shared_ptr<const void> use) noexcept : core_{std::move(core)}, use_{std::move(use)} {}

    Core core_;
    std::shared_ptr<const void> use_; // AX_DSP_CV_Init reference on this core
};

/// Transform side lengths the DSP computes correctly. Measured: powers of
/// two from 64 up, per side (64x128 is right); 32, 96 and other sides give
/// wrong results or wedge the operator library; 4096 is refused.
enum class DftSide : std::uint8_t { n64, n128, n256, n512, n1024, n2048 };

[[nodiscard]] constexpr std::uint32_t length(DftSide side) noexcept { return 64U << std::to_underlying(side); }

struct DftShape {
    DftSide width;
    DftSide height;

    friend constexpr bool operator==(DftShape, DftShape) = default;
};

class DftPlan;

/// Where a `DftPlan` writes: `H` rows of `W` complex values as interleaved
/// float32 (re, im), packed (`8W` bytes per row).
///
/// Only `DftPlan::output` makes one, because the DSP writes far more than the
/// result: `AX_DSP_CV_DFT_Run` uses about 180 KiB from the destination address
/// whatever the shape (measured on AX650: 64x64 writes 151040 bytes past its
/// 32 KiB result, 256x64 51200 past 128 KiB, 256x256 nothing past 512 KiB).
/// A caller-sized destination silently corrupts its neighbours (seen as
/// "DFT_Run fails when the context was allocated after the operands": the
/// overrun hit the plan's own context). This buffer covers that footprint.
class DftOutput {
public:
    [[nodiscard]] DftShape shape() const noexcept { return shape_; }

    /// The result, row-major, `8W` bytes per row.
    [[nodiscard]] std::span<const std::byte> bytes() const noexcept;

    /// `F(u, v)`, `u < W`, `v < H`; `nullopt` outside.
    [[nodiscard]] std::optional<std::complex<float>> at(std::uint32_t u, std::uint32_t v) const noexcept;

private:
    friend class DftPlan;

    DftOutput(DftShape shape, UncachedBuffer buffer) noexcept : shape_{shape}, buffer_{std::move(buffer)} {}

    DftShape shape_;
    UncachedBuffer buffer_;
};

/// A 2-D discrete Fourier transform of one shape (`AX_DSP_CV_DFT_Init`),
/// holding its CMM context.
class DftPlan {
public:
    /// `label` names the context allocation in CMM accounting.
    [[nodiscard]] static std::expected<DftPlan, std::string>
        create(const Cv& cv, DftShape shape, std::string_view label);

    [[nodiscard]] DftShape shape() const noexcept { return shape_; }

    /// A destination for this plan's shape, covering everything `run` writes.
    [[nodiscard]] std::expected<DftOutput, std::string> output(std::string_view label) const;

    /// `F(u, v) = sum src(x, y) e^{-2 pi i (ux/W + vy/H)}` (`AX_DSP_CV_DFT_Run`):
    /// `src` is `W x H` bytes with a stride under 64 KiB; `dst` must have
    /// this plan's shape.
    [[nodiscard]] std::expected<void, std::string> run(const Plane& src, DftOutput& dst) const;

private:
    DftPlan(Cv cv, DftShape shape, UncachedBuffer context) noexcept
        : cv_{std::move(cv)}, shape_{shape}, context_{std::move(context)} {}

    Cv cv_;
    DftShape shape_;
    UncachedBuffer context_;
};

extern template std::optional<Plane>
    Plane::of(const CmmBuffer<Caching::uncached>&, std::uint32_t, std::uint32_t, std::uint32_t);
extern template std::optional<Plane>
    Plane::of(const CmmBuffer<Caching::cached>&, std::uint32_t, std::uint32_t, std::uint32_t);
extern template std::optional<Nv12>
    Nv12::in(const CmmBuffer<Caching::uncached>&, std::uint32_t, std::uint32_t, std::uint32_t);
extern template std::optional<Nv12>
    Nv12::in(const CmmBuffer<Caching::cached>&, std::uint32_t, std::uint32_t, std::uint32_t);
extern template std::optional<Lut> Lut::of(const CmmBuffer<Caching::uncached>&);
extern template std::optional<Lut> Lut::of(const CmmBuffer<Caching::cached>&);

} // namespace axera::dsp
