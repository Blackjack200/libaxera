#include <axera/dsp/core.hpp>
#include <axera/dsp/cv.hpp>
#include <axera/frame/format.hpp>
#include <axera/frame/frame.hpp>
#include <axera/sys/cmm.hpp>
#include <axera/sys/sys.hpp>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <numbers>
#include <optional>
#include <random>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

namespace {

using axera::Sys;
using axera::UncachedBuffer;
namespace dsp = axera::dsp;

const std::filesystem::path kSram = "/opt/data/dsp/sram.bin";
const std::filesystem::path kItcm = "/opt/data/dsp/itcm.bin";

using Bytes = std::vector<std::uint8_t>;

/// CPU-side contents of a plane, row by row (padding excluded).
Bytes rows_of(const UncachedBuffer& b, std::size_t offset, std::uint32_t row_bytes, std::uint32_t rows, std::uint32_t stride) {
    Bytes out;
    out.reserve(std::size_t{row_bytes} * rows);
    for (std::uint32_t r = 0; r < rows; ++r) {
        for (std::uint32_t c = 0; c < row_bytes; ++c) {
            out.push_back(std::to_integer<std::uint8_t>(b.bytes()[offset + std::size_t{r} * stride + c]));
        }
    }
    return out;
}

void write_rows(UncachedBuffer& b, std::size_t offset, const Bytes& data, std::uint32_t row_bytes, std::uint32_t stride) {
    for (std::size_t k = 0; k < data.size(); ++k) {
        b.bytes()[offset + (k / row_bytes) * stride + k % row_bytes] = std::byte{data[k]};
    }
}

Bytes random_bytes(std::size_t n, std::uint32_t seed) {
    std::mt19937 rng{seed};
    Bytes out(n);
    std::ranges::generate(out, [&] { return static_cast<std::uint8_t>(rng() & 0xFFU); });
    return out;
}

std::uint8_t clamp_u8(double v) { return static_cast<std::uint8_t>(std::clamp(v, 0.0, 255.0)); }

/// Bilinear sample at pixel centres, as the DSP does (see `Cv::resize`).
/// `channels` interleaved channels per pixel; `ch` selects one.
Bytes bilinear(const Bytes& src, std::uint32_t sw, std::uint32_t sh, std::uint32_t dw, std::uint32_t dh,
               std::uint32_t channels) {
    Bytes out(std::size_t{dw} * dh * channels);
    for (std::uint32_t y = 0; y < dh; ++y) {
        for (std::uint32_t x = 0; x < dw; ++x) {
            const double fx = std::max(0.0, (x + 0.5) * sw / dw - 0.5);
            const double fy = std::max(0.0, (y + 0.5) * sh / dh - 0.5);
            const auto x0   = static_cast<std::uint32_t>(fx);
            const auto y0   = static_cast<std::uint32_t>(fy);
            const std::uint32_t x1 = std::min(x0 + 1, sw - 1);
            const std::uint32_t y1 = std::min(y0 + 1, sh - 1);
            const double ax = fx - x0;
            const double ay = fy - y0;
            for (std::uint32_t c = 0; c < channels; ++c) {
                const auto p = [&](std::uint32_t yy, std::uint32_t xx) {
                    return static_cast<double>(src[(std::size_t{yy} * sw + xx) * channels + c]);
                };
                const double v = (1 - ay) * ((1 - ax) * p(y0, x0) + ax * p(y0, x1)) + ay * ((1 - ax) * p(y1, x0) + ax * p(y1, x1));
                out[(std::size_t{y} * dw + x) * channels + c] = static_cast<std::uint8_t>(std::lround(v));
            }
        }
    }
    return out;
}

int max_abs_diff(const Bytes& a, const Bytes& b) {
    int worst = a.size() == b.size() ? 0 : 256;
    for (std::size_t k = 0; k < std::min(a.size(), b.size()); ++k) {
        worst = std::max(worst, std::abs(int{a[k]} - int{b[k]}));
    }
    return worst;
}

class Cv : public ::testing::Test {
protected:
    static void SetUpTestSuite() {
        if (!std::filesystem::exists(kSram) || !std::filesystem::exists(kItcm)) {
            return;
        }
        auto sys = Sys::acquire();
        ASSERT_TRUE(sys) << sys.error();
        auto core = dsp::Core::boot(*sys, dsp::CoreId::dsp0, dsp::Firmware::standard(kSram, kItcm));
        ASSERT_TRUE(core) << core.error();
        auto cv = dsp::Cv::attach(*core);
        ASSERT_TRUE(cv) << cv.error();
        sys_.emplace(*sys);
        cv_.emplace(*cv);
    }

    static void TearDownTestSuite() {
        cv_.reset();
        sys_.reset();
    }

    void SetUp() override {
        if (!cv_) {
            GTEST_SKIP() << "no DSP firmware at " << kSram << " / " << kItcm;
        }
    }

    static UncachedBuffer buffer(std::size_t size, std::uint8_t fill = 0) {
        auto b = UncachedBuffer::allocate(*sys_, static_cast<std::uint32_t>(size), "dm_dsp_cv_test");
        EXPECT_TRUE(b) << b.error();
        std::ranges::fill(b->bytes(), std::byte{fill});
        return *b;
    }

    /// A plane in a fresh buffer holding `data`.
    struct Owned {
        UncachedBuffer buffer;
        dsp::Plane plane;

        [[nodiscard]] Bytes read() const {
            return rows_of(buffer, 0, plane.row_bytes(), plane.rows(), plane.stride());
        }
    };

    static Owned plane(std::uint32_t row_bytes, std::uint32_t rows, std::optional<std::uint32_t> stride = std::nullopt,
                       std::uint8_t fill = 0) {
        const std::uint32_t s = stride.value_or(row_bytes);
        UncachedBuffer b      = buffer(std::size_t{s} * rows, fill);
        auto p                = dsp::Plane::of(b, row_bytes, rows, s);
        EXPECT_TRUE(p);
        return {b, *p};
    }

    static Owned plane_with(const Bytes& data, std::uint32_t row_bytes, std::uint32_t rows,
                            std::optional<std::uint32_t> stride = std::nullopt) {
        Owned o = plane(row_bytes, rows, stride, 0xEE);
        write_rows(o.buffer, 0, data, row_bytes, o.plane.stride());
        return o;
    }

    struct OwnedNv12 {
        UncachedBuffer buffer;
        dsp::Nv12 image;

        [[nodiscard]] Bytes luma() const {
            return rows_of(buffer, 0, image.width(), image.height(), image.stride());
        }
        [[nodiscard]] Bytes chroma() const {
            return rows_of(buffer, std::size_t{image.stride()} * image.height(), image.width(), image.height() / 2,
                           image.stride());
        }
    };

    static OwnedNv12 nv12(std::uint32_t w, std::uint32_t h, std::optional<std::uint32_t> stride = std::nullopt,
                          std::uint8_t fill = 0) {
        const std::uint32_t s = stride.value_or(w);
        UncachedBuffer b      = buffer(std::size_t{s} * h * 3 / 2, fill);
        auto img              = dsp::Nv12::in(b, w, h, s);
        EXPECT_TRUE(img);
        return {b, *img};
    }

    static OwnedNv12 nv12_with(const Bytes& y, const Bytes& uv, std::uint32_t w, std::uint32_t h,
                               std::optional<std::uint32_t> stride = std::nullopt) {
        OwnedNv12 o = nv12(w, h, stride, 0xEE);
        write_rows(o.buffer, 0, y, w, o.image.stride());
        write_rows(o.buffer, std::size_t{o.image.stride()} * h, uv, w, o.image.stride());
        return o;
    }

    static const dsp::Cv& cv() { return *cv_; }

    static inline std::optional<Sys> sys_;
    static inline std::optional<dsp::Cv> cv_;
};

// --- Operands (no hardware) --------------------------------------------------------------

TEST_F(Cv, OperandConstructorsRejectBadShapes) {
    const UncachedBuffer b = buffer(4096);
    EXPECT_FALSE(dsp::Plane::of(b, 0, 4, 64));
    EXPECT_FALSE(dsp::Plane::of(b, 64, 0, 64));
    EXPECT_FALSE(dsp::Plane::of(b, 64, 4, 32)) << "stride below row";
    EXPECT_FALSE(dsp::Plane::of(b, 64, 65, 64)) << "past the buffer";
    EXPECT_TRUE(dsp::Plane::of(b, 64, 64, 64)) << "exactly fills";
    EXPECT_TRUE(dsp::Plane::of(b, 32, 32, 128)) << "last row needs no padding";

    EXPECT_FALSE(dsp::Nv12::in(b, 31, 32, 32));
    EXPECT_FALSE(dsp::Nv12::in(b, 32, 31, 32));
    EXPECT_FALSE(dsp::Nv12::in(b, 64, 64, 64)) << "needs 6 KiB";
    EXPECT_FALSE(dsp::Nv12::in(b, 2, 0xAAAAAAACU, UINT32_MAX));
    const auto img = dsp::Nv12::in(b, 32, 32, 64);
    ASSERT_TRUE(img);
    EXPECT_EQ(std::to_underlying(img->chroma().phys()) - std::to_underlying(img->luma().phys()), 64U * 32U);
    EXPECT_EQ(img->chroma().rows(), 16U);

    const auto a = dsp::Plane::of(b, 16, 8, 16);
    const auto c = dsp::Plane::of(b, 16, 8, 32);
    const auto d = dsp::Plane::of(b, 8, 16, 16);
    EXPECT_TRUE(dsp::Planar3::of(*a, *a, *a));
    EXPECT_FALSE(dsp::Planar3::of(*a, *c, *a)) << "stride differs";
    EXPECT_FALSE(dsp::Planar3::of(*a, *a, *d)) << "shape differs";

    EXPECT_FALSE(dsp::Window::of(1, 0, 2, 2));
    EXPECT_FALSE(dsp::Window::of(0, 0, 3, 2));
    EXPECT_FALSE(dsp::Window::of(0, 0, 0, 2));
    EXPECT_TRUE(dsp::Window::of(2, 4, 6, 8));

    EXPECT_FALSE(dsp::Lut::of(*UncachedBuffer::allocate(*sys_, 255, "dm_dsp_cv_test")));
    EXPECT_TRUE(dsp::Lut::of(b));
}

TEST_F(Cv, FramesBecomeOperands) {
    const auto layout = axera::ImageLayout::create(axera::PixelFormat::yuv420_semiplanar, 64, 32,
                                                   axera::StrideAlignment{128});
    ASSERT_TRUE(layout);
    const UncachedBuffer mem = buffer(layout->total_bytes(), 0x40);
    const auto frame         = axera::Frame::in_buffer(*sys_, mem, *layout);
    ASSERT_TRUE(frame) << frame.error();
    const auto img = dsp::Nv12::of(*frame);
    ASSERT_TRUE(img);
    EXPECT_EQ(img->width(), 64U);
    EXPECT_EQ(img->stride(), 128U);
    EXPECT_FALSE(dsp::Plane::of(*frame)) << "not a gray frame";

    // Resize the frame into a fresh image: an NV12 frame of constant 0x40
    // stays constant.
    OwnedNv12 dst = nv12(32, 16);
    ASSERT_TRUE(cv().resize(*img, dst.image, dsp::Interpolation::bilinear));
    EXPECT_EQ(dst.luma(), Bytes(32 * 16, 0x40));
    EXPECT_EQ(dst.chroma(), Bytes(32 * 8, 0x40));

    const auto gray_layout = axera::ImageLayout::create(axera::PixelFormat::yuv400, 48, 16, axera::StrideAlignment{64});
    ASSERT_TRUE(gray_layout);
    const UncachedBuffer gmem = buffer(gray_layout->total_bytes(), 0x11);
    const auto gray           = axera::Frame::in_buffer(*sys_, gmem, *gray_layout);
    ASSERT_TRUE(gray) << gray.error();
    const auto gp = dsp::Plane::of(*gray);
    ASSERT_TRUE(gp);
    EXPECT_EQ(gp->row_bytes(), 48U);
    EXPECT_EQ(gp->stride(), 64U);
    EXPECT_FALSE(dsp::Nv12::of(*gray));
}

// --- Resize --------------------------------------------------------------------------------

/// 2x2 -> 1 as the DSP filters: vertical pair averages rounded half up,
/// then their average rounded half up.
std::uint8_t halve(int top_left, int top_right, int bottom_left, int bottom_right) {
    const int left  = (top_left + bottom_left + 1) >> 1;
    const int right = (top_right + bottom_right + 1) >> 1;
    return static_cast<std::uint8_t>((left + right + 1) >> 1);
}

TEST_F(Cv, BilinearHalvingRoundsVerticalThenHorizontal) {
    constexpr std::uint32_t W = 64, H = 32;
    const Bytes y  = random_bytes(W * H, 1);
    const Bytes uv = random_bytes(W * H / 2, 2);
    const OwnedNv12 src = nv12_with(y, uv, W, H);
    OwnedNv12 dst       = nv12(W / 2, H / 2);
    ASSERT_TRUE(cv().resize(src.image, dst.image, dsp::Interpolation::bilinear));

    Bytes ey;
    for (std::uint32_t r = 0; r < H / 2; ++r) {
        for (std::uint32_t c = 0; c < W / 2; ++c) {
            const std::size_t a = std::size_t{2 * r} * W + 2 * c;
            ey.push_back(halve(y[a], y[a + 1], y[a + W], y[a + W + 1]));
        }
    }
    Bytes euv;
    for (std::uint32_t r = 0; r < H / 4; ++r) {
        for (std::uint32_t pair = 0; pair < W / 4; ++pair) {
            for (std::uint32_t ch = 0; ch < 2; ++ch) {
                const std::size_t a = std::size_t{2 * r} * W + 4 * pair + ch;
                euv.push_back(halve(uv[a], uv[a + 2], uv[a + W], uv[a + W + 2]));
            }
        }
    }
    EXPECT_EQ(dst.luma(), ey);
    EXPECT_EQ(dst.chroma(), euv);
}

TEST_F(Cv, BilinearMatchesPixelCentreReferenceAtAnyRatio) {
    struct Case { std::uint32_t sw, sh, dw, dh; };
    for (const Case c : {Case{64, 32, 48, 24}, Case{64, 32, 96, 48}, Case{128, 64, 40, 20}, Case{160, 120, 480, 270}}) {
        const Bytes y  = random_bytes(std::size_t{c.sw} * c.sh, c.dw);
        const Bytes uv = random_bytes(std::size_t{c.sw} * c.sh / 2, c.dh);
        const OwnedNv12 src = nv12_with(y, uv, c.sw, c.sh);
        OwnedNv12 dst       = nv12(c.dw, c.dh);
        ASSERT_TRUE(cv().resize(src.image, dst.image, dsp::Interpolation::bilinear));
        EXPECT_LE(max_abs_diff(dst.luma(), bilinear(y, c.sw, c.sh, c.dw, c.dh, 1)), 1)
            << c.sw << "x" << c.sh << " -> " << c.dw << "x" << c.dh;
        EXPECT_LE(max_abs_diff(dst.chroma(), bilinear(uv, c.sw / 2, c.sh / 2, c.dw / 2, c.dh / 2, 2)), 1)
            << "chroma " << c.sw << "x" << c.sh << " -> " << c.dw << "x" << c.dh;
    }
}

TEST_F(Cv, NearestDownscaleUsesQ16SourceMapping) {
    struct Case { std::uint32_t sw, sh, dw, dh; };
    for (const Case c : {Case{64, 32, 48, 24}, Case{64, 32, 40, 20}, Case{64, 32, 32, 16}}) {
        const Bytes y = random_bytes(std::size_t{c.sw} * c.sh, 9);
        const Owned src = plane_with(y, c.sw, c.sh);
        Owned dst       = plane(c.dw, c.dh);
        ASSERT_TRUE(cv().resize(src.plane, dst.plane, dsp::Interpolation::nearest));
        const std::uint32_t kx = (c.sw << 16U) / c.dw;
        const std::uint32_t ky = (c.sh << 16U) / c.dh;
        Bytes expected;
        for (std::uint32_t r = 0; r < c.dh; ++r) {
            for (std::uint32_t x = 0; x < c.dw; ++x) {
                expected.push_back(y[std::size_t{(r * ky) >> 16U} * c.sw + ((x * kx) >> 16U)]);
            }
        }
        EXPECT_EQ(dst.read(), expected) << c.sw << "x" << c.sh << " -> " << c.dw << "x" << c.dh;
    }
}

/// Nearest source index of output index `i` on an axis of `s` -> `d` samples,
/// with k = floor(2^16 s / d): shrinking takes (i k) >> 16, growing the pixel
/// centre ((2i + 1) k / 2) >> 16 (measured; both agree at exactly 2x).
std::uint32_t nearest_source(std::uint32_t i, std::uint32_t s, std::uint32_t d) {
    const std::uint32_t k = (s << 16U) / d;
    return d > s ? ((2 * i + 1) * k / 2) >> 16U : (i * k) >> 16U;
}

TEST_F(Cv, NearestPicksPixelCentresWhenGrowingAndFloorsWhenShrinking) {
    struct Case { std::uint32_t sw, sh, dw, dh; };
    for (const Case c : {Case{64, 32, 96, 48}, Case{64, 32, 128, 64}, Case{40, 20, 100, 50}, Case{48, 16, 120, 40},
                         Case{64, 32, 48, 24}, Case{64, 32, 40, 20}, Case{64, 32, 96, 16}, Case{64, 32, 40, 48}}) {
        const Bytes y   = random_bytes(std::size_t{c.sw} * c.sh, 31);
        const Owned src = plane_with(y, c.sw, c.sh);
        Owned dst       = plane(c.dw, c.dh);
        ASSERT_TRUE(cv().resize(src.plane, dst.plane, dsp::Interpolation::nearest));
        Bytes expected;
        for (std::uint32_t r = 0; r < c.dh; ++r) {
            for (std::uint32_t x = 0; x < c.dw; ++x) {
                expected.push_back(y[std::size_t{nearest_source(r, c.sh, c.dh)} * c.sw + nearest_source(x, c.sw, c.dw)]);
            }
        }
        EXPECT_EQ(dst.read(), expected) << c.sw << "x" << c.sh << " -> " << c.dw << "x" << c.dh;
    }
}

TEST_F(Cv, PackRaw8AtWiderRows) {
    // Valid raw widths are multiples of both 3 and 64, i.e. of 192.
    for (const std::uint32_t W : {384U, 576U}) {
        constexpr std::uint32_t H = 16;
        const Bytes raw = random_bytes(std::size_t{W} * H, W);
        const Owned src = plane_with(raw, W, H);
        OwnedNv12 dst   = nv12(W / 3 * 2, H, std::nullopt, 0xEE);
        const auto ok   = cv().pack_raw8(src.plane, dst.image);
        ASSERT_TRUE(ok) << W << ": " << ok.error();
        Bytes ey, euv;
        for (std::uint32_t r = 0; r < H; ++r) {
            for (std::uint32_t g = 0; g < W / 3; ++g) {
                const std::size_t at = std::size_t{r} * W + 3 * g;
                ey.insert(ey.end(), {raw[at + 1], raw[at]});
            }
        }
        for (std::uint32_t r = 0; r < H; r += 2) {
            for (std::uint32_t g = 0; g < W / 3; ++g) {
                euv.insert(euv.end(), {raw[std::size_t{r} * W + 3 * g + 2], raw[std::size_t{r + 1} * W + 3 * g + 2]});
            }
        }
        EXPECT_EQ(dst.luma(), ey) << W;
        EXPECT_EQ(dst.chroma(), euv) << W;
    }
}

TEST_F(Cv, PlaneSelectionResizesOnlyThatPlane) {
    constexpr std::uint32_t W = 64, H = 32, w = 48, h = 24;
    const Bytes y  = random_bytes(W * H, 3);
    const Bytes uv = random_bytes(W * H / 2, 4);
    const OwnedNv12 src = nv12_with(y, uv, W, H);
    OwnedNv12 both      = nv12(w, h);
    ASSERT_TRUE(cv().resize(src.image, both.image, dsp::Interpolation::bilinear));

    OwnedNv12 luma = nv12(w, h, std::nullopt, 0xEE);
    ASSERT_TRUE(cv().resize(src.image, luma.image, dsp::Interpolation::bilinear, dsp::Nv12Planes::luma));
    EXPECT_EQ(luma.luma(), both.luma());
    EXPECT_EQ(luma.chroma(), Bytes(w * h / 2, 0xEE));

    OwnedNv12 chroma = nv12(w, h, std::nullopt, 0xEE);
    ASSERT_TRUE(cv().resize(src.image, chroma.image, dsp::Interpolation::bilinear, dsp::Nv12Planes::chroma));
    EXPECT_EQ(chroma.chroma(), both.chroma());
    EXPECT_EQ(chroma.luma(), Bytes(w * h, 0xEE));
}

TEST_F(Cv, ResizeHonoursStridesAndLeavesPaddingAlone) {
    constexpr std::uint32_t W = 64, H = 32;
    const Bytes y   = random_bytes(W * H, 5);
    const Owned src = plane_with(y, W, H, 96);
    Owned dst       = plane(32, 16, 48, 0xEE);
    ASSERT_TRUE(cv().resize(src.plane, dst.plane, dsp::Interpolation::bilinear));
    EXPECT_LE(max_abs_diff(dst.read(), bilinear(y, W, H, 32, 16, 1)), 1);
    for (std::uint32_t r = 0; r < 16; ++r) {
        for (std::uint32_t c = 32; c < 48; ++c) {
            ASSERT_EQ(std::to_integer<int>(dst.buffer.bytes()[r * 48 + c]), 0xEE) << "padding written at " << r << "," << c;
        }
    }
}

// --- Colour conversions -----------------------------------------------------------------------

TEST_F(Cv, Nv12ToYuyvRepeatsEachChromaRow) {
    constexpr std::uint32_t W = 64, H = 32;
    const Bytes y  = random_bytes(W * H, 6);
    const Bytes uv = random_bytes(W * H / 2, 7);
    const OwnedNv12 src = nv12_with(y, uv, W, H);
    Owned dst           = plane(2 * W, H);
    ASSERT_TRUE(cv().to_yuyv(src.image, dst.plane));
    Bytes expected;
    for (std::uint32_t r = 0; r < H; ++r) {
        for (std::uint32_t pair = 0; pair < W / 2; ++pair) {
            const std::size_t c = std::size_t{r / 2} * W + 2 * pair;
            expected.insert(expected.end(), {y[std::size_t{r} * W + 2 * pair], uv[c], y[std::size_t{r} * W + 2 * pair + 1], uv[c + 1]});
        }
    }
    EXPECT_EQ(dst.read(), expected);
    EXPECT_FALSE(cv().to_yuyv(src.image, plane(W, H).plane)) << "destination too narrow";
}

TEST_F(Cv, Yuv444ToRgbxIsFullRangeBt709) {
    constexpr std::uint32_t W = 64, H = 16;
    const Bytes y = random_bytes(W * H, 8), u = random_bytes(W * H, 9), v = random_bytes(W * H, 10);
    const Owned py = plane_with(y, W, H), pu = plane_with(u, W, H), pv = plane_with(v, W, H);
    const auto yuv = dsp::Planar3::of(py.plane, pu.plane, pv.plane);
    ASSERT_TRUE(yuv);
    Owned dst = plane(4 * W, H);
    ASSERT_TRUE(cv().yuv444_to_rgbx(*yuv, dst.plane));
    Bytes expected;
    for (std::size_t k = 0; k < y.size(); ++k) {
        const double Y = y[k], U = u[k] - 128.0, V = v[k] - 128.0;
        expected.insert(expected.end(), {clamp_u8(Y + 1.5748 * V + 0.5), clamp_u8(Y - 0.1873 * U - 0.4681 * V + 0.5),
                                         clamp_u8(Y + 1.8556 * U + 0.5), 255});
    }
    EXPECT_LE(max_abs_diff(dst.read(), expected), 1);
}

TEST_F(Cv, DeinterleaveAndInterleaveAreExactInverses) {
    constexpr std::uint32_t W = 64, H = 16;
    const Bytes rgb     = random_bytes(3 * W * H, 11);
    const Owned packed  = plane_with(rgb, 3 * W, H);
    const Owned a = plane(W, H), b = plane(W, H), c = plane(W, H);
    const auto planes = dsp::Planar3::of(a.plane, b.plane, c.plane);
    ASSERT_TRUE(planes);
    ASSERT_TRUE(cv().deinterleave(packed.plane, *planes));
    Bytes ea, eb, ec;
    for (std::size_t k = 0; k < rgb.size(); k += 3) {
        ea.push_back(rgb[k]);
        eb.push_back(rgb[k + 1]);
        ec.push_back(rgb[k + 2]);
    }
    EXPECT_EQ(a.read(), ea);
    EXPECT_EQ(b.read(), eb);
    EXPECT_EQ(c.read(), ec);

    Owned back = plane(3 * W, H);
    ASSERT_TRUE(cv().interleave(*planes, back.plane));
    EXPECT_EQ(back.read(), rgb);
}

TEST_F(Cv, PackRaw8IsTheDocumentedLosslessLayout) {
    constexpr std::uint32_t W = 192, H = 32; // 64 groups of 3 bytes per row
    const Bytes raw   = random_bytes(W * H, 12);
    const Owned src   = plane_with(raw, W, H);
    OwnedNv12 dst     = nv12(W / 3 * 2, H, std::nullopt, 0xEE);
    const auto result = cv().pack_raw8(src.plane, dst.image);
    ASSERT_TRUE(result) << result.error();
    Bytes ey, euv;
    for (std::uint32_t r = 0; r < H; ++r) {
        for (std::uint32_t g = 0; g < W / 3; ++g) {
            const std::size_t at = std::size_t{r} * W + 3 * g;
            ey.insert(ey.end(), {raw[at + 1], raw[at]});
        }
    }
    for (std::uint32_t r = 0; r < H; r += 2) {
        for (std::uint32_t g = 0; g < W / 3; ++g) {
            euv.insert(euv.end(), {raw[std::size_t{r} * W + 3 * g + 2], raw[std::size_t{r + 1} * W + 3 * g + 2]});
        }
    }
    EXPECT_EQ(dst.luma(), ey);
    EXPECT_EQ(dst.chroma(), euv);
    EXPECT_FALSE(cv().pack_raw8(plane(96, H).plane, nv12(64, H).image)) << "width not a multiple of 64";
    EXPECT_FALSE(cv().pack_raw8(plane(128, H).plane, nv12(84, H).image)) << "width not a multiple of 3";
}

// --- Geometry --------------------------------------------------------------------------------------

TEST_F(Cv, JoinPutsHalvesSideBySide) {
    constexpr std::uint32_t Wb = 64, H = 16; // 32 pixels of 4:2:2 per half
    const Bytes l = random_bytes(Wb * H, 13), r = random_bytes(Wb * H, 14);
    const Owned left = plane_with(l, Wb, H), right = plane_with(r, Wb, H);
    Owned dst = plane(2 * Wb, H, 3 * Wb, 0xEE);
    ASSERT_TRUE(cv().join(left.plane, right.plane, dst.plane));
    Bytes expected;
    for (std::uint32_t row = 0; row < H; ++row) {
        expected.insert(expected.end(), l.begin() + row * Wb, l.begin() + (row + 1) * Wb);
        expected.insert(expected.end(), r.begin() + row * Wb, r.begin() + (row + 1) * Wb);
    }
    EXPECT_EQ(dst.read(), expected);
    const Owned padded = plane_with(l, Wb, H, Wb + 32);
    EXPECT_FALSE(cv().join(padded.plane, right.plane, dst.plane)) << "padded halves are refused";
}

TEST_F(Cv, RotateTurnsBothPlanes) {
    constexpr std::uint32_t W = 64, H = 32;
    const Bytes y  = random_bytes(W * H, 15);
    const Bytes uv = random_bytes(W * H / 2, 16);
    const OwnedNv12 src = nv12_with(y, uv, W, H, 96);
    for (const dsp::Rotation rot : {dsp::Rotation::clockwise_90, dsp::Rotation::counterclockwise_90}) {
        OwnedNv12 dst = nv12(H, W, 48, 0xEE);
        ASSERT_TRUE(cv().rotate(src.image, dst.image, rot));
        const bool cw = rot == dsp::Rotation::clockwise_90;
        Bytes ey, euv;
        for (std::uint32_t r = 0; r < W; ++r) {
            for (std::uint32_t c = 0; c < H; ++c) {
                ey.push_back(cw ? y[std::size_t{H - 1 - c} * W + r] : y[std::size_t{c} * W + (W - 1 - r)]);
            }
        }
        for (std::uint32_t r = 0; r < W / 2; ++r) {
            for (std::uint32_t pair = 0; pair < H / 2; ++pair) {
                const std::uint32_t sr = cw ? H / 2 - 1 - pair : pair;
                const std::uint32_t sp = cw ? r : W / 2 - 1 - r;
                euv.insert(euv.end(), {uv[std::size_t{sr} * W + 2 * sp], uv[std::size_t{sr} * W + 2 * sp + 1]});
            }
        }
        EXPECT_EQ(dst.luma(), ey) << (cw ? "cw" : "ccw");
        EXPECT_EQ(dst.chroma(), euv) << (cw ? "cw" : "ccw");
    }
    EXPECT_FALSE(cv().rotate(src.image, nv12(W, H).image, dsp::Rotation::clockwise_90)) << "untransposed destination";
}

TEST_F(Cv, CopyWindowTouchesOnlyTheTarget) {
    constexpr std::uint32_t SW = 64, SH = 32, DW = 128, DH = 64;
    const Bytes y  = random_bytes(SW * SH, 17);
    const Bytes uv = random_bytes(SW * SH / 2, 18);
    const OwnedNv12 src = nv12_with(y, uv, SW, SH);
    OwnedNv12 dst       = nv12(DW, DH, std::nullopt, 0x5A);
    const auto win      = dsp::Window::of(8, 4, 32, 16);
    ASSERT_TRUE(win);
    ASSERT_TRUE(cv().copy_window(src.image, *win, dst.image, 40, 10));
    Bytes ey(DW * DH, 0x5A), euv(DW * DH / 2, 0x5A);
    for (std::uint32_t r = 0; r < 16; ++r) {
        for (std::uint32_t c = 0; c < 32; ++c) {
            ey[std::size_t{10 + r} * DW + 40 + c] = y[std::size_t{4 + r} * SW + 8 + c];
        }
    }
    for (std::uint32_t r = 0; r < 8; ++r) {
        for (std::uint32_t c = 0; c < 32; ++c) {
            euv[std::size_t{5 + r} * DW + 40 + c] = uv[std::size_t{2 + r} * SW + 8 + c];
        }
    }
    EXPECT_EQ(dst.luma(), ey);
    EXPECT_EQ(dst.chroma(), euv);
    EXPECT_FALSE(cv().copy_window(src.image, *win, dst.image, 100, 10)) << "overhangs the destination";
    EXPECT_FALSE(cv().copy_window(src.image, *dsp::Window::of(40, 0, 32, 16), dst.image, 0, 0)) << "overhangs the source";
    EXPECT_FALSE(cv().copy_window(src.image, *win, dst.image, 41, 10)) << "odd target x";
}

TEST_F(Cv, CopyIsByteExactAndBounded) {
    const Bytes data = random_bytes(100 * 20, 19);
    const Owned src  = plane_with(data, 100, 20, 128);
    Owned dst        = plane(100, 20, 160, 0);
    ASSERT_TRUE(cv().copy(src.plane, dst.plane));
    EXPECT_EQ(dst.read(), data);
    for (std::uint32_t r = 0; r < 20; ++r) {
        for (std::uint32_t c = 100; c < 160; ++c) {
            ASSERT_EQ(std::to_integer<int>(dst.buffer.bytes()[r * 160 + c]), 0) << "padding written";
        }
    }
    EXPECT_FALSE(cv().copy(src.plane, plane(99, 20).plane));
}

// --- Per-pixel and block operators --------------------------------------------------------------------

TEST_F(Cv, LookupMapsEveryByte) {
    Bytes table(256);
    for (std::size_t k = 0; k < 256; ++k) {
        table[k] = static_cast<std::uint8_t>((k * 37 + 11) & 0xFFU);
    }
    UncachedBuffer lut_mem = buffer(256);
    write_rows(lut_mem, 0, table, 256, 256);
    const auto lut = dsp::Lut::of(lut_mem);
    ASSERT_TRUE(lut);
    const Bytes data = random_bytes(128 * 24, 20);
    const Owned src  = plane_with(data, 128, 24, 192);
    Owned dst        = plane(128, 24, 160);
    ASSERT_TRUE(cv().lookup(src.plane, *lut, dst.plane));
    Bytes expected(data.size());
    std::ranges::transform(data, expected.begin(), [&](std::uint8_t b) { return table[b]; });
    EXPECT_EQ(dst.read(), expected);
}

TEST_F(Cv, LookupThroughCachedBuffers) {
    auto in  = axera::CachedBuffer::allocate(*sys_, 64 * 16, "dm_dsp_cv_test");
    auto out = axera::CachedBuffer::allocate(*sys_, 64 * 16, "dm_dsp_cv_test");
    ASSERT_TRUE(in && out);
    const Bytes data = random_bytes(64 * 16, 21);
    std::ranges::transform(data, in->bytes().begin(), [](std::uint8_t b) { return std::byte{b}; });
    std::ranges::fill(out->bytes(), std::byte{0});
    ASSERT_TRUE(in->flush());
    ASSERT_TRUE(out->flush());
    UncachedBuffer lut_mem = buffer(256);
    for (std::size_t k = 0; k < 256; ++k) {
        lut_mem.bytes()[k] = std::byte{static_cast<std::uint8_t>(255 - k)};
    }
    ASSERT_TRUE(cv().lookup(*dsp::Plane::packed(*in, 64, 16), *dsp::Lut::of(lut_mem), *dsp::Plane::packed(*out, 64, 16)));
    ASSERT_TRUE(out->invalidate());
    for (std::size_t k = 0; k < data.size(); ++k) {
        ASSERT_EQ(std::to_integer<int>(out->bytes()[k]), 255 - data[k]) << k;
    }
}

/// The sample's CPU reference (sample_dsp_cv.c `SAD`).
Bytes disparity_reference(const Bytes& l, const Bytes& r, int w, int h, int half, int range) {
    Bytes out(static_cast<std::size_t>(w * h));
    const auto clampi = [](int v, int lo, int hi) { return std::min(std::max(v, lo), hi); };
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            unsigned best = ~0U;
            int best_d    = 0;
            for (int d = 0; d <= range; ++d) {
                unsigned cost = 0;
                for (int i = -half; i <= half; ++i) {
                    for (int j = -half; j <= half; ++j) {
                        const int yy = clampi(y + i, 0, h - 1), xx = clampi(x + j, 0, w - 1);
                        const int xd = clampi(xx - d, 0, w - 1);
                        cost += static_cast<unsigned>(std::abs(l[static_cast<std::size_t>(yy * w + xx)] - r[static_cast<std::size_t>(yy * w + xd)]));
                    }
                }
                if (cost < best) {
                    best   = cost;
                    best_d = d;
                }
            }
            out[static_cast<std::size_t>(y * w + x)] = static_cast<std::uint8_t>(best_d);
        }
    }
    return out;
}

TEST_F(Cv, DisparityMatchesSampleReferenceAwayFromEdges) {
    constexpr std::uint32_t W = 128, H = 48;
    const Bytes l = random_bytes(W * H, 22), r = random_bytes(W * H, 23);
    const Owned left = plane_with(l, W, H, 160), right = plane_with(r, W, H);
    for (const auto [window, range] : {std::pair{dsp::SadWindow::w3, 4}, std::pair{dsp::SadWindow::w5, 10},
                                        std::pair{dsp::SadWindow::w7, 10}, std::pair{dsp::SadWindow::w9, 6}}) {
        Owned dst = plane(W, H, 144);
        ASSERT_TRUE(cv().disparity(left.plane, right.plane, dst.plane, window, static_cast<std::uint8_t>(range)));
        const int half      = std::to_underlying(window) / 2;
        const Bytes ref     = disparity_reference(l, r, W, H, half, range);
        const Bytes got     = dst.read();
        int mismatches      = 0;
        for (std::uint32_t y = 0; y < H; ++y) {
            for (std::uint32_t x = static_cast<std::uint32_t>(range); x < W - static_cast<std::uint32_t>(half); ++x) {
                mismatches += got[y * W + x] != ref[y * W + x] ? 1 : 0;
            }
        }
        EXPECT_EQ(mismatches, 0) << "window " << int{std::to_underlying(window)} << " range " << range;
    }
}

TEST_F(Cv, DisparityRecoversAUniformShift) {
    constexpr std::uint32_t W = 128, H = 32;
    const Bytes l = random_bytes(W * H, 24);
    for (const std::uint32_t shift : {0U, 3U, 9U}) {
        Bytes r(l.size());
        for (std::uint32_t y = 0; y < H; ++y) {
            for (std::uint32_t x = 0; x < W; ++x) {
                r[y * W + x] = l[y * W + std::min(W - 1, x + shift)];
            }
        }
        const Owned left = plane_with(l, W, H), right = plane_with(r, W, H);
        Owned dst = plane(W, H);
        ASSERT_TRUE(cv().disparity(left.plane, right.plane, dst.plane, dsp::SadWindow::w5, 12));
        const Bytes got = dst.read();
        for (std::uint32_t y = 0; y < H; ++y) {
            for (std::uint32_t x = 14; x < W - 14; ++x) {
                ASSERT_EQ(got[y * W + x], shift) << "(" << x << "," << y << ")";
            }
        }
    }
}

TEST_F(Cv, BlockSadGivesLowByteAndThreshold) {
    constexpr std::uint32_t W = 64, H = 32;
    const Bytes a = random_bytes(W * H, 25), b = random_bytes(W * H, 26);
    const Owned pa = plane_with(a, W, H), pb = plane_with(b, W, H);
    for (const dsp::SadBlock block : {dsp::SadBlock::b16, dsp::SadBlock::b8, dsp::SadBlock::b4}) {
        const std::uint32_t n = std::to_underlying(block);
        const std::uint16_t threshold = static_cast<std::uint16_t>(n * n * 85); // about half the blocks
        Owned sad = plane(W / n, H / n), thr = plane(W / n, H / n);
        ASSERT_TRUE(cv().block_sad(pa.plane, pb.plane, block, {threshold, 7, 201}, sad.plane, thr.plane));
        Bytes esad, ethr;
        int below = 0;
        for (std::uint32_t by = 0; by < H / n; ++by) {
            for (std::uint32_t bx = 0; bx < W / n; ++bx) {
                unsigned sum = 0;
                for (std::uint32_t i = 0; i < n; ++i) {
                    for (std::uint32_t j = 0; j < n; ++j) {
                        const std::size_t k = std::size_t{by * n + i} * W + bx * n + j;
                        sum += static_cast<unsigned>(std::abs(int{a[k]} - int{b[k]}));
                    }
                }
                esad.push_back(static_cast<std::uint8_t>(sum & 0xFFU));
                ethr.push_back(sum <= threshold ? 7 : 201);
                below += sum <= threshold ? 1 : 0;
            }
        }
        EXPECT_EQ(sad.read(), esad) << "block " << n;
        EXPECT_EQ(thr.read(), ethr) << "block " << n;
        EXPECT_GT(below, 0) << "threshold exercises both levels";
        EXPECT_LT(below, static_cast<int>((W / n) * (H / n)));
    }
    EXPECT_FALSE(cv().block_sad(pa.plane, pb.plane, dsp::SadBlock::b16, {0, 0, 0}, plane(8, 2).plane, plane(8, 2).plane))
        << "outputs sized for 8x8 blocks";
}

// --- DFT ---------------------------------------------------------------------------------------------

TEST_F(Cv, DftMatchesCpuTransform) {
    for (const dsp::DftShape shape : {dsp::DftShape{dsp::DftSide::n64, dsp::DftSide::n64},
                                      dsp::DftShape{dsp::DftSide::n128, dsp::DftSide::n64},
                                      dsp::DftShape{dsp::DftSide::n64, dsp::DftSide::n256}}) {
        const std::uint32_t W = dsp::length(shape.width), H = dsp::length(shape.height);
        auto plan = dsp::DftPlan::create(cv(), shape, "dm_dsp_cv_test");
        ASSERT_TRUE(plan) << plan.error();
        EXPECT_EQ(plan->shape(), shape);
        const Bytes data = random_bytes(std::size_t{W} * H, W + H);
        const Owned src  = plane_with(data, W, H, W + 64);
        auto dst         = plan->output("dm_dsp_cv_test");
        ASSERT_TRUE(dst) << dst.error();
        ASSERT_TRUE(plan->run(src.plane, *dst));

        // Separable reference in double precision.
        std::vector<double> re(std::size_t{W} * H), im(std::size_t{W} * H);
        for (std::uint32_t y = 0; y < H; ++y) {
            for (std::uint32_t u = 0; u < W; ++u) {
                double sr = 0, si = 0;
                for (std::uint32_t x = 0; x < W; ++x) {
                    const double a = -2 * std::numbers::pi * u * x / W;
                    sr += data[std::size_t{y} * W + x] * std::cos(a);
                    si += data[std::size_t{y} * W + x] * std::sin(a);
                }
                re[std::size_t{y} * W + u] = sr;
                im[std::size_t{y} * W + u] = si;
            }
        }
        double worst = 0, peak = 0;
        for (std::uint32_t u = 0; u < W; ++u) {
            for (std::uint32_t v = 0; v < H; ++v) {
                double sr = 0, si = 0;
                for (std::uint32_t y = 0; y < H; ++y) {
                    const double a = -2 * std::numbers::pi * v * y / H;
                    const double c = std::cos(a), s = std::sin(a);
                    sr += re[std::size_t{y} * W + u] * c - im[std::size_t{y} * W + u] * s;
                    si += re[std::size_t{y} * W + u] * s + im[std::size_t{y} * W + u] * c;
                }
                const std::complex<float> got = dst->at(u, v).value();
                worst = std::max({worst, std::abs(got.real() - sr), std::abs(got.imag() - si)});
                peak  = std::max(peak, std::hypot(sr, si));
            }
        }
        // float32 accumulation: relative error ~1e-7 of the DC term.
        EXPECT_LT(worst, peak * 1e-6 + 0.5) << W << "x" << H << ": worst " << worst << " of peak " << peak;
    }
}

// DFT_Run writes ~180 KiB from its destination whatever the shape (measured:
// 64x64 wrote 151040 bytes past its 32 KiB result). With a caller-sized
// destination, memory allocated right after it was trampled; the layout that
// exposed it was a later plan's context, which then failed with 0x8000000F.
TEST_F(Cv, DftTramplesNothingAfterItsOutput) {
    for (const dsp::DftShape shape : {dsp::DftShape{dsp::DftSide::n64, dsp::DftSide::n64},
                                      dsp::DftShape{dsp::DftSide::n128, dsp::DftSide::n64},
                                      dsp::DftShape{dsp::DftSide::n256, dsp::DftSide::n64}}) {
        const std::uint32_t W = dsp::length(shape.width), H = dsp::length(shape.height);
        auto first = dsp::DftPlan::create(cv(), shape, "dm_dsp_cv_test");
        ASSERT_TRUE(first) << first.error();
        const Owned src = plane_with(random_bytes(std::size_t{W} * H, W + H), W, H);
        auto out        = first->output("dm_dsp_cv_test");
        ASSERT_TRUE(out) << out.error();
        // Allocated right after the output: another plan's context, and a guard.
        auto second = dsp::DftPlan::create(cv(), shape, "dm_dsp_cv_test");
        ASSERT_TRUE(second) << second.error();
        const UncachedBuffer guard = buffer(512U << 10U, 0xEE);

        ASSERT_TRUE(first->run(src.plane, *out)) << W << "x" << H;
        EXPECT_TRUE(std::ranges::all_of(guard.bytes(), [](std::byte b) { return b == std::byte{0xEE}; }))
            << W << "x" << H;
        auto again = second->output("dm_dsp_cv_test");
        ASSERT_TRUE(again) << again.error();
        const auto ok = second->run(src.plane, *again);
        ASSERT_TRUE(ok) << W << "x" << H << ": " << ok.error();
        EXPECT_TRUE(std::ranges::equal(out->bytes(), again->bytes())) << W << "x" << H;
    }
}

TEST_F(Cv, DftRefusesMisshapenOperands) {
    auto plan = dsp::DftPlan::create(cv(), {dsp::DftSide::n64, dsp::DftSide::n64}, "dm_dsp_cv_test");
    ASSERT_TRUE(plan) << plan.error();
    auto out = plan->output("dm_dsp_cv_test");
    ASSERT_TRUE(out) << out.error();
    EXPECT_FALSE(plan->run(plane(64, 32).plane, *out)) << "source too short";
    EXPECT_FALSE(plan->run(plane(32, 64).plane, *out)) << "source too narrow";
    auto other = dsp::DftPlan::create(cv(), {dsp::DftSide::n128, dsp::DftSide::n64}, "dm_dsp_cv_test");
    ASSERT_TRUE(other) << other.error();
    auto wrong = other->output("dm_dsp_cv_test");
    ASSERT_TRUE(wrong) << wrong.error();
    EXPECT_FALSE(plan->run(plane(64, 64).plane, *wrong)) << "output of another shape";
    EXPECT_FALSE(out->at(64, 0));
    EXPECT_FALSE(out->at(0, 64));
    EXPECT_EQ(dsp::length(dsp::DftSide::n2048), 2048U);
}

// --- Library state ---------------------------------------------------------------------------------

TEST_F(Cv, RejectedOperandsDoNotDisturbTheLibrary) {
    EXPECT_FALSE(cv().copy(plane(16, 4).plane, plane(16, 5).plane));
    EXPECT_FALSE(cv().lookup(plane(64, 4).plane, *dsp::Lut::of(buffer(256)), plane(128, 4).plane));
    EXPECT_FALSE(cv().disparity(plane(64, 4).plane, plane(64, 4).plane, plane(64, 5).plane, dsp::SadWindow::w3, 2));
    // Widths the DSP would fail on and wedge the library with.
    EXPECT_FALSE(cv().lookup(plane(96, 4).plane, *dsp::Lut::of(buffer(256)), plane(96, 4).plane));
    EXPECT_FALSE(cv().disparity(plane(100, 4).plane, plane(100, 4).plane, plane(100, 4).plane, dsp::SadWindow::w3, 2));
    const Bytes data = random_bytes(64 * 8, 27);
    Owned dst        = plane(64, 8);
    ASSERT_TRUE(cv().copy(plane_with(data, 64, 8).plane, dst.plane));
    EXPECT_EQ(dst.read(), data);
}

TEST_F(Cv, SecondCoreRunsOperatorsToo) {
    auto core = dsp::Core::boot(*sys_, dsp::CoreId::dsp1, dsp::Firmware::standard(kSram, kItcm));
    ASSERT_TRUE(core) << core.error();
    auto cv1 = dsp::Cv::attach(*core);
    ASSERT_TRUE(cv1) << cv1.error();
    const auto again = dsp::Cv::attach(*core);
    ASSERT_TRUE(again) << "attach is shared";
    EXPECT_EQ(cv1->core(), *core);

    const Bytes data = random_bytes(128 * 16, 28);
    Owned dst        = plane(128, 16);
    ASSERT_TRUE(cv1->copy(plane_with(data, 128, 16).plane, dst.plane));
    EXPECT_EQ(dst.read(), data);
}

} // namespace
