#include <axera/frame/format.hpp>
#include <axera/frame/frame.hpp>
#include <axera/ivps/gdc.hpp>
#include <axera/ivps/group.hpp>
#include <axera/ivps/ivps.hpp>
#include <axera/ivps/types.hpp>
#include <axera/sys/cmm.hpp>
#include <axera/sys/module.hpp>
#include <axera/sys/sys.hpp>
#include <axera/sys/timeout.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <numeric>
#include <optional>
#include <random>
#include <span>
#include <string>
#include <utility>
#include <vector>


#include <gtest/gtest.h>

namespace {

using namespace std::chrono_literals;
using axera::Frame;
using axera::ImageLayout;
using axera::PixelFormat;
using axera::Sys;
using axera::Timeout;
using axera::UncachedBuffer;
namespace ivps = axera::ivps;

constexpr std::uint32_t kW = 640;
constexpr std::uint32_t kH = 480;

/// A frame with its own uncached buffer, for inspection from the CPU.
struct Image {
    UncachedBuffer buffer;
    Frame frame;

    [[nodiscard]] std::span<std::byte> plane(std::size_t i) const {
        const auto& p       = frame.planes()[i];
        UncachedBuffer view = buffer; // same memory, writable view
        return view.bytes().subspan(std::to_underlying(p.phys) - std::to_underlying(buffer.phys()), p.bytes);
    }

    /// Mean of plane 0 bytes (per channel for packed RGB: `channel` of `channels`).
    [[nodiscard]] double mean(std::size_t row0, std::size_t rows, std::size_t col0, std::size_t cols,
                              std::size_t channels = 1, std::size_t channel = 0) const {
        const auto& p     = frame.planes()[0];
        const auto bytes  = plane(0);
        const std::size_t row_bytes = std::size_t{p.stride} * channels;
        double sum        = 0;
        for (std::size_t r = row0; r < row0 + rows; ++r) {
            for (std::size_t c = col0; c < col0 + cols; ++c) {
                sum += static_cast<double>(std::to_integer<unsigned>(bytes[r * row_bytes + c * channels + channel]));
            }
        }
        return sum / static_cast<double>(rows * cols);
    }
};

class Ivps : public ::testing::Test {
protected:
    void SetUp() override {
        auto sys = Sys::acquire();
        ASSERT_TRUE(sys) << sys.error();
        auto ivps = ivps::Ivps::acquire(*sys);
        ASSERT_TRUE(ivps) << ivps.error();
        sys_.emplace(*sys);
        ivps_.emplace(*ivps);
    }

    Image image(PixelFormat format, std::uint32_t w, std::uint32_t h,
                axera::StrideAlignment align = axera::StrideAlignment::x128) {
        const auto layout = ImageLayout::create(format, w, h, align);
        EXPECT_TRUE(layout);
        auto buffer = UncachedBuffer::allocate(*sys_, layout->total_bytes(), "t_ivps");
        EXPECT_TRUE(buffer) << buffer.error();
        std::ranges::fill(buffer->bytes(), std::byte{0});
        auto frame = Frame::in_buffer(*sys_, *buffer, *layout);
        EXPECT_TRUE(frame) << frame.error();
        return Image{*buffer, *frame};
    }

    /// NV12, luma `left` on the left half and `right` on the right, neutral chroma.
    Image split_nv12(std::uint32_t w, std::uint32_t h, std::uint8_t left, std::uint8_t right) {
        Image img = image(PixelFormat::yuv420_semiplanar, w, h);
        const auto stride = img.frame.planes()[0].stride;
        auto y            = img.plane(0);
        for (std::size_t r = 0; r < h; ++r) {
            for (std::size_t c = 0; c < w; ++c) {
                y[r * stride + c] = std::byte{c < w / 2 ? left : right};
            }
        }
        std::ranges::fill(img.plane(1), std::byte{128});
        return img;
    }

    /// Packed RGB888, every pixel (r, g, b).
    Image solid_rgb(std::uint32_t w, std::uint32_t h, std::uint8_t r, std::uint8_t g, std::uint8_t b) {
        Image img = image(PixelFormat::rgb888, w, h, axera::StrideAlignment::x16);
        auto bytes = img.plane(0);
        for (std::size_t i = 0; i + 2 < bytes.size(); i += 3) {
            bytes[i]     = std::byte{r};
            bytes[i + 1] = std::byte{g};
            bytes[i + 2] = std::byte{b};
        }
        return img;
    }

    /// NV12 whose luma is a horizontal ramp (x / `step`), neutral chroma.
    Image ramp_nv12(std::uint32_t w, std::uint32_t h, std::uint32_t step = 3) {
        Image img = image(PixelFormat::yuv420_semiplanar, w, h);
        const auto stride = img.frame.planes()[0].stride;
        auto y            = img.plane(0);
        for (std::size_t r = 0; r < h; ++r) {
            for (std::size_t c = 0; c < w; ++c) {
                y[r * stride + c] = std::byte{static_cast<std::uint8_t>(c / step)};
            }
        }
        std::ranges::fill(img.plane(1), std::byte{128});
        return img;
    }

    UncachedBuffer buffer(std::uint32_t size, std::byte fill) {
        auto b = UncachedBuffer::allocate(*sys_, size, "t_ivps_buf");
        EXPECT_TRUE(b) << b.error();
        std::ranges::fill(b->bytes(), fill);
        return *b;
    }

    std::optional<Sys> sys_;
    std::optional<ivps::Ivps> ivps_;
};

constexpr double kTol = 12.0;

/// Luma of the pixel at (row, col) of an NV12 image.
int luma(const Image& img, std::size_t row, std::size_t col) {
    return std::to_integer<int>(img.plane(0)[row * img.frame.planes()[0].stride + col]);
}

// --- One-shot engines ---------------------------------------------------------------

TEST_F(Ivps, CscToRgbOnEveryEngine) {
    Image src = split_nv12(kW, kH, 128, 128);
    for (const auto& [name, run] : std::array<std::pair<const char*, int>, 3>{{{"tdp", 0}, {"vpp", 1}, {"vgp", 2}}}) {
        Image dst = image(PixelFormat::rgb888, kW, kH, axera::StrideAlignment::x16);
        const auto ok = run == 0 ? ivps_->tdp().csc(src.frame, dst.frame)
                      : run == 1 ? ivps_->vpp().csc(src.frame, dst.frame)
                                 : ivps_->vgp().csc(src.frame, dst.frame);
        ASSERT_TRUE(ok) << name << ": " << ok.error();
        for (std::size_t ch = 0; ch < 3; ++ch) {
            EXPECT_NEAR(dst.mean(100, 50, 100, 50, 3, ch), 128.0, kTol) << name << " channel " << ch;
        }
    }
}

/// Channel `ch` (0 = first byte) of packed 3-byte pixel (row, col).
int px3(const Image& img, std::size_t row, std::size_t col, std::size_t ch) {
    return std::to_integer<int>(img.plane(0)[row * img.frame.planes()[0].stride * 3 + col * 3 + ch]);
}

TEST_F(Ivps, CscToRgbWritesEveryRowOnEveryEngine) {
    // A frame whose rows are not a multiple of anything convenient, left dark and
    // right bright: every row down to the last must come out laid out at the
    // frame's pitch (a stride mix-up writes only the first third of the rows).
    constexpr std::uint32_t w = 640, h = 362;
    Image src = split_nv12(w, h, 40, 200);
    for (int engine = 0; engine < 3; ++engine) {
        for (const PixelFormat format : {PixelFormat::rgb888, PixelFormat::bgr888}) {
            if (engine == 0 && format == PixelFormat::bgr888) {
                continue; // TDP refuses BGR888 (see RgbCscStoresBlueFirst)
            }
            Image dst = image(format, w, h, axera::StrideAlignment::x16);
            std::ranges::fill(dst.plane(0), std::byte{0x55});
            const auto ok = engine == 0 ? ivps_->tdp().csc(src.frame, dst.frame)
                          : engine == 1 ? ivps_->vpp().csc(src.frame, dst.frame)
                                        : ivps_->vgp().csc(src.frame, dst.frame);
            ASSERT_TRUE(ok) << "engine " << engine << ": " << ok.error();
            for (const std::size_t row : {std::size_t{0}, std::size_t{h / 2}, std::size_t{h - 1}}) {
                // Grey 40 / 200 in either range convention; never the 0x55 fill.
                for (std::size_t ch = 0; ch < 3; ++ch) {
                    EXPECT_LT(px3(dst, row, 10, ch), 60) << "engine " << engine << " row " << row;
                    EXPECT_GT(px3(dst, row, w - 10, ch), 185) << "engine " << engine << " row " << row;
                }
            }
        }
    }
}

TEST_F(Ivps, RgbCscStoresBlueFirst) {
    // Saturated red (Y 81, U 90, V 240): AX_FORMAT_RGB888 keeps B, G, R in memory.
    Image src = image(PixelFormat::yuv420_semiplanar, 64, 64);
    std::ranges::fill(src.plane(0), std::byte{81});
    auto uv = src.plane(1);
    for (std::size_t i = 0; i + 1 < uv.size(); i += 2) {
        uv[i]     = std::byte{90};
        uv[i + 1] = std::byte{240};
    }
    for (int engine = 0; engine < 3; ++engine) {
        Image rgb     = image(PixelFormat::rgb888, 64, 64, axera::StrideAlignment::x16);
        const auto ok = engine == 0 ? ivps_->tdp().csc(src.frame, rgb.frame)
                      : engine == 1 ? ivps_->vpp().csc(src.frame, rgb.frame)
                                    : ivps_->vgp().csc(src.frame, rgb.frame);
        ASSERT_TRUE(ok) << ok.error();
        EXPECT_LT(px3(rgb, 32, 32, 0), 40) << "engine " << engine << ": RGB888 byte 0 is blue";
        EXPECT_GT(px3(rgb, 32, 32, 2), 215) << "engine " << engine << ": RGB888 byte 2 is red";
    }
    // VPP and VGP write BGR888 red first; TDP would write it blue first, so it is refused.
    for (int engine = 1; engine < 3; ++engine) {
        Image bgr     = image(PixelFormat::bgr888, 64, 64, axera::StrideAlignment::x16);
        const auto ok = engine == 1 ? ivps_->vpp().csc(src.frame, bgr.frame) : ivps_->vgp().csc(src.frame, bgr.frame);
        ASSERT_TRUE(ok) << ok.error();
        EXPECT_GT(px3(bgr, 32, 32, 0), 215) << "engine " << engine << ": BGR888 byte 0 is red";
        EXPECT_LT(px3(bgr, 32, 32, 2), 40) << "engine " << engine << ": BGR888 byte 2 is blue";
    }
    Image bgr = image(PixelFormat::bgr888, 64, 64, axera::StrideAlignment::x16);
    EXPECT_FALSE(ivps_->tdp().csc(src.frame, bgr.frame));
    EXPECT_FALSE(ivps_->tdp().crop_resize(src.frame, bgr.frame, ivps::AspectRatio::stretch()));
}

TEST_F(Ivps, CropResizeKeepsTheImageOnEveryEngine) {
    Image src = split_nv12(kW, kH, 40, 200);
    for (int engine = 0; engine < 3; ++engine) {
        Image dst = split_nv12(kW / 2, kH / 2, 0, 0);
        const auto aspect = ivps::AspectRatio::stretch();
        const auto ok = engine == 0 ? ivps_->tdp().crop_resize(src.frame, dst.frame, aspect)
                      : engine == 1 ? ivps_->vpp().crop_resize(src.frame, dst.frame, aspect)
                                    : ivps_->vgp().crop_resize(src.frame, dst.frame, aspect);
        ASSERT_TRUE(ok) << "engine " << engine << ": " << ok.error();
        EXPECT_NEAR(dst.mean(20, 100, 20, 100), 40.0, kTol) << "engine " << engine;
        EXPECT_NEAR(dst.mean(20, 100, 200, 100), 200.0, kTol) << "engine " << engine;
    }
}

TEST_F(Ivps, AspectRatioFitAndManualPlaceTheImage) {
    // A 4:3 image of luma 200 into an 8:3 output: fitted it is 320 wide. The
    // one-shot operators leave the rest of the output as it was.
    Image src = split_nv12(kW, kH, 200, 200);
    for (int engine = 0; engine < 3; ++engine) {
        const auto resize = [&](Frame& dst, const ivps::AspectRatio& aspect) {
            return engine == 0 ? ivps_->tdp().crop_resize(src.frame, dst, aspect)
                 : engine == 1 ? ivps_->vpp().crop_resize(src.frame, dst, aspect)
                               : ivps_->vgp().crop_resize(src.frame, dst, aspect);
        };
        struct Case {
            ivps::AspectRatio aspect;
            std::uint32_t image_left, image_right; // columns the image covers
        };
        // Manual: TDP stretches into the area; VPP and VGP keep the aspect
        // there (256x192, top-aligned), so only rows < 190 are compared.
        for (const Case& c : {Case{ivps::AspectRatio::fit(ivps::HorizontalAlign::center, ivps::VerticalAlign::center), 160, 480},
                              Case{ivps::AspectRatio::fit(ivps::HorizontalAlign::left, ivps::VerticalAlign::center), 0, 320},
                              Case{ivps::AspectRatio::fit(ivps::HorizontalAlign::right, ivps::VerticalAlign::center), 320, 640},
                              Case{ivps::AspectRatio::manual({96, 0, 256, 240}), 96, 352}}) {
            Image dst = split_nv12(640, 240, 99, 99);
            const auto ok = resize(dst.frame, c.aspect);
            ASSERT_TRUE(ok) << "engine " << engine << ": " << ok.error();
            const std::uint32_t mid = (c.image_left + c.image_right) / 2;
            EXPECT_NEAR(dst.mean(10, 180, mid - 8, 16), 200.0, kTol) << "engine " << engine << " image at " << mid;
            EXPECT_NEAR(dst.mean(10, 180, c.image_left + 4, 8), 200.0, kTol) << "engine " << engine << " left edge";
            EXPECT_NEAR(dst.mean(10, 180, c.image_right - 12, 8), 200.0, kTol) << "engine " << engine << " right edge";
            const std::uint32_t bar = c.image_left > 16 ? c.image_left / 2 : (c.image_right + 640) / 2;
            EXPECT_NEAR(dst.mean(10, 180, bar - 4, 8), 99.0, 1.0) << "engine " << engine << " untouched at " << bar;
        }
    }
}

std::optional<Frame> pass(const ivps::Group& group, const Frame& src);
double frame_mean(const Frame& f, std::size_t r0, std::size_t rows, std::size_t c0, std::size_t cols);

TEST_F(Ivps, PipelineFitPlacesTheImage) {
    for (const auto engine : {ivps::FilterEngine::tdp, ivps::FilterEngine::vpp, ivps::FilterEngine::vgp}) {
        const ivps::FilterOutput out{.width = 640, .height = 240, .stride = 640, .format = PixelFormat::yuv420_semiplanar};
        const auto fit = ivps::AspectRatio::fit(ivps::HorizontalAlign::right, ivps::VerticalAlign::center);
        const ivps::GroupConfig config{
            .input   = {},
            .outputs = {ivps::OutputChannel{
                .pipe = {.first = (engine == ivps::FilterEngine::tdp ? ivps::Filter::tdp(out) : ivps::Filter::on(engine, out))
                                      .with_aspect(fit)},
                .fifo_depth = 2,
                .pool       = ivps::PoolSource::private_frames(3),
            }},
            .pool = ivps::PoolSource::private_frames(3),
        };
        const auto group = ivps::Group::create(*ivps_, config);
        ASSERT_TRUE(group) << group.error();
        // Left half dark, right half bright: fitted to the right, the image
        // spans x 320..640, dark then bright.
        Image src = split_nv12(kW, kH, 40, 200);
        const auto frame = pass(*group, src.frame);
        ASSERT_TRUE(frame);
        EXPECT_NEAR(frame_mean(*frame, 20, 200, 340, 100), 40.0, kTol) << "engine " << static_cast<int>(engine);
        EXPECT_NEAR(frame_mean(*frame, 20, 200, 500, 120), 200.0, kTol) << "engine " << static_cast<int>(engine);
    }
}

TEST_F(Ivps, SourceCropSelectsTheRegion) {
    Image src = split_nv12(kW, kH, 40, 200);
    const Frame right_half = src.frame.with_meta({.crop = axera::Rect{kW / 2, 0, kW / 2, kH}});
    Image dst = split_nv12(kW / 2, kH / 2, 0, 0);
    const auto ok = ivps_->vpp().crop_resize(right_half, dst.frame, ivps::AspectRatio::stretch());
    ASSERT_TRUE(ok) << ok.error();
    EXPECT_NEAR(dst.mean(10, 200, 10, 280), 200.0, kTol);
}

TEST_F(Ivps, BoxesProduceOneOutputEach) {
    Image src = split_nv12(kW, kH, 40, 200);
    Image a   = split_nv12(128, 128, 0, 0);
    Image b   = split_nv12(128, 128, 0, 0);
    const std::array boxes{axera::Rect{0, 0, 256, 256}, axera::Rect{384, 0, 256, 256}};
    std::array outs{a.frame, b.frame};
    const auto ok = ivps_->tdp().crop_resize(src.frame, boxes, outs, ivps::AspectRatio::stretch());
    ASSERT_TRUE(ok) << ok.error();
    EXPECT_NEAR(a.mean(10, 100, 10, 100), 40.0, kTol);
    EXPECT_NEAR(b.mean(10, 100, 10, 100), 200.0, kTol);

    const std::array one{axera::Rect{0, 0, 256, 256}};
    EXPECT_FALSE(ivps_->tdp().crop_resize(src.frame, one, outs, ivps::AspectRatio::stretch()));
}

TEST_F(Ivps, MirrorSwapsTheHalves) {
    Image src = split_nv12(kW, kH, 40, 200);
    Image dst = split_nv12(kW, kH, 0, 0);
    const auto ok = ivps_->tdp().flip_rotate(src.frame, ivps::Flip::mirror, ivps::Rotation::none, dst.frame);
    ASSERT_TRUE(ok) << ok.error();
    EXPECT_NEAR(dst.mean(10, 100, 10, 100), 200.0, kTol);
    EXPECT_NEAR(dst.mean(10, 100, 500, 100), 40.0, kTol);
}

/// Source pixel an output pixel (u, v) shows, for a W x H source: the image
/// is rotated clockwise, then mirrored (horizontally) and flipped
/// (vertically) in the output (measured on AX650: flipping the source first
/// disagrees for 90 and 270 degrees).
std::pair<std::uint32_t, std::uint32_t> flip_rotate_source(std::uint32_t u, std::uint32_t v, std::uint32_t W,
                                                           std::uint32_t H, ivps::Flip flip, ivps::Rotation rot) {
    const bool turned     = rot == ivps::Rotation::deg90 || rot == ivps::Rotation::deg270;
    const std::uint32_t dw = turned ? H : W, dh = turned ? W : H;
    if (flip == ivps::Flip::mirror || flip == ivps::Flip::flip_and_mirror) {
        u = dw - 1 - u;
    }
    if (flip == ivps::Flip::flip || flip == ivps::Flip::flip_and_mirror) {
        v = dh - 1 - v;
    }
    switch (rot) {
    case ivps::Rotation::none: return {u, v};
    case ivps::Rotation::deg90: return {v, H - 1 - u};
    case ivps::Rotation::deg180: return {W - 1 - u, H - 1 - v};
    case ivps::Rotation::deg270: return {W - 1 - v, u};
    }
    return {u, v};
}

TEST_F(Ivps, TdpFlipsAndRotatesEveryWay) {
    constexpr std::uint32_t W = 256, H = 128;
    Image src         = image(PixelFormat::yuv420_semiplanar, W, H);
    const auto stride = src.frame.planes()[0].stride;
    for (std::uint32_t y = 0; y < H; ++y) {
        for (std::uint32_t x = 0; x < W; ++x) {
            src.plane(0)[std::size_t{y} * stride + x] = std::byte{static_cast<std::uint8_t>(x / 2 + y)};
        }
    }
    std::ranges::fill(src.plane(1), std::byte{128});
    for (const auto rot : {ivps::Rotation::none, ivps::Rotation::deg90, ivps::Rotation::deg180, ivps::Rotation::deg270}) {
        for (const auto flip : {ivps::Flip::none, ivps::Flip::flip, ivps::Flip::mirror, ivps::Flip::flip_and_mirror}) {
            const bool turned = rot == ivps::Rotation::deg90 || rot == ivps::Rotation::deg270;
            const std::uint32_t dw = turned ? H : W, dh = turned ? W : H;
            Image dst     = image(PixelFormat::yuv420_semiplanar, dw, dh);
            const auto ok = ivps_->tdp().flip_rotate(src.frame, flip, rot, dst.frame);
            ASSERT_TRUE(ok) << "rotation " << int{std::to_underlying(rot)} << " flip " << int{std::to_underlying(flip)}
                            << ": " << ok.error();
            int wrong = 0;
            for (std::uint32_t v = 1; v < dh; v += 7) {
                for (std::uint32_t u = 1; u < dw; u += 7) {
                    const auto [x, y] = flip_rotate_source(u, v, W, H, flip, rot);
                    wrong += std::abs(luma(dst, v, u) - static_cast<int>(x / 2 + y)) > 1 ? 1 : 0;
                }
            }
            EXPECT_EQ(wrong, 0) << "rotation " << int{std::to_underlying(rot)} << " flip " << int{std::to_underlying(flip)};
        }
    }
    // Flipping and rotating keep the format: a converting destination is refused.
    Image rgb = image(PixelFormat::rgb888, W, H, axera::StrideAlignment::x16);
    EXPECT_FALSE(ivps_->tdp().flip_rotate(src.frame, ivps::Flip::mirror, ivps::Rotation::none, rgb.frame));
    Image small = image(PixelFormat::yuv420_semiplanar, W / 2, H / 2);
    EXPECT_FALSE(ivps_->tdp().flip_rotate(src.frame, ivps::Flip::mirror, ivps::Rotation::none, small.frame))
        << "nor does it scale";
}

TEST_F(Ivps, OneShotEnginesRefuseCompressedInput) {
    // One-shot calls do not decompress (a lossy VDEC frame came out as
    // garbage with success returned), so every family refuses compressed
    // sources and overlays before calling the SDK.
    Image plain        = split_nv12(kW, kH, 40, 200);
    const Frame packed = plain.frame.with_meta({.compression = *axera::Compression::lossy(4)});
    Image dst          = split_nv12(kW, kH, 0, 0);
    Image half         = split_nv12(kW / 2, kH / 2, 0, 0);
    Image turned       = split_nv12(kH, kW, 0, 0);
    Image overlay      = solid_rgb(64, 64, 255, 255, 255);
    const Frame packed_overlay = overlay.frame.with_meta({.compression = *axera::Compression::lossy(4)});
    const auto stretch = ivps::AspectRatio::stretch();
    const std::array boxes{axera::Rect{0, 0, 256, 256}};
    std::array outs{half.frame};
    UncachedBuffer lut = buffer(64 * 64 * 3, std::byte{255});
    const std::array mosaic{ivps::Mosaic{axera::Rect{64, 64, 64, 64}, ivps::MosaicBlock::px16}};
    UncachedBuffer argb = buffer(32 * 32 * 4, std::byte{0xFF});
    const std::array osd{*ivps::OsdBitmap::image(argb, PixelFormat::argb8888, 32, 32, {8, 8}, 255)};
    Frame packed_canvas = packed;
    const ivps::Pen pen{.thickness = 2, .alpha = 255, .color = axera::rgb(255, 255, 255)};
    const std::array line{axera::Point{10, 10}, axera::Point{100, 10}};
    const auto gdc = ivps::GdcWork::create(*ivps_, ivps::GdcAttr::bypass(kW, kH, *ImageLayout::create(
                                                                            PixelFormat::yuv420_semiplanar, kW, kH,
                                                                            axera::StrideAlignment::x128)));
    ASSERT_TRUE(gdc) << gdc.error();

    const std::vector<std::pair<const char*, std::expected<void, std::string>>> calls{
        {"tdp csc", ivps_->tdp().csc(packed, dst.frame)},
        {"vpp csc", ivps_->vpp().csc(packed, dst.frame)},
        {"vgp csc", ivps_->vgp().csc(packed, dst.frame)},
        {"tdp crop_resize", ivps_->tdp().crop_resize(packed, half.frame, stretch)},
        {"vpp crop_resize", ivps_->vpp().crop_resize(packed, half.frame, stretch)},
        {"vgp crop_resize", ivps_->vgp().crop_resize(packed, half.frame, stretch)},
        {"tdp boxes", ivps_->tdp().crop_resize(packed, boxes, outs, stretch)},
        {"vpp boxes", ivps_->vpp().crop_resize(packed, boxes, outs, stretch)},
        {"vgp boxes", ivps_->vgp().crop_resize(packed, boxes, outs, stretch)},
        {"vpp resize_into", ivps_->vpp().resize_into(packed, outs, stretch)},
        {"vgp scale step", ivps_->vgp().crop_resize(packed, half.frame, stretch, {.width = 2048, .height = 2048})},
        {"tdp flip_rotate", ivps_->tdp().flip_rotate(packed, ivps::Flip::none, ivps::Rotation::deg90, turned.frame)},
        {"tdp blend src", ivps_->tdp().alpha_blend(packed, overlay.frame, {8, 8}, 255, dst.frame)},
        {"tdp blend overlay", ivps_->tdp().alpha_blend(plain.frame, packed_overlay, {8, 8}, 255, dst.frame)},
        {"vgp blend src", ivps_->vgp().alpha_blend(packed, overlay.frame, {8, 8}, 255, dst.frame)},
        {"vgp lut blend", ivps_->vgp().alpha_blend(packed, overlay.frame, {8, 8}, ivps::AlphaLut{.table = lut.phys()}, dst.frame)},
        {"tdp v3 src", ivps_->tdp().alpha_blend(packed, ivps::Overlay{.image = overlay.frame, .at = {8, 8}}, dst.frame)},
        {"vgp v3 overlay", ivps_->vgp().alpha_blend(plain.frame, ivps::Overlay{.image = packed_overlay, .at = {8, 8}}, dst.frame)},
        {"tdp osd", ivps_->tdp().draw_osd(packed_canvas, osd)},
        {"tdp mosaic", ivps_->tdp().draw_mosaic(packed_canvas, mosaic)},
        {"vpp mosaic", ivps_->vpp().draw_mosaic(packed_canvas, mosaic)},
        {"dewarp", ivps_->dewarp(packed, dst.frame, {})},
        {"gdc work", gdc->run(packed, dst.frame)},
        {"cpu line", ivps_->draw_line(packed_canvas, pen, line)},
        {"cpu rect", ivps_->draw_rect(packed_canvas, pen, axera::Rect{10, 10, 40, 40})},
    };
    for (const auto& [name, result] : calls) {
        ASSERT_FALSE(result) << name << " accepted a compressed frame";
        EXPECT_NE(result.error().find("compressed"), std::string::npos) << name << ": " << result.error();
    }
    // The uncompressed frame still goes through.
    EXPECT_TRUE(ivps_->vpp().crop_resize(plain.frame, half.frame, stretch));
}

TEST_F(Ivps, TdpCopyIsExact) {
    constexpr std::uint32_t kSize = 256U << 10U;
    auto src = UncachedBuffer::allocate(*sys_, kSize, "t_copy_src");
    auto dst = UncachedBuffer::allocate(*sys_, kSize, "t_copy_dst");
    ASSERT_TRUE(src && dst);
    std::mt19937 rng{7};
    std::ranges::generate(src->bytes(), [&] { return static_cast<std::byte>(rng()); });
    std::ranges::fill(dst->bytes(), std::byte{0});
    const auto ok = ivps_->tdp().copy(*src, *dst);
    ASSERT_TRUE(ok) << ok.error();
    EXPECT_TRUE(std::ranges::equal(std::as_const(*src).bytes(), std::as_const(*dst).bytes()));
}

TEST_F(Ivps, TdpCopyTakesWhole64KiBUnits) {
    auto small = UncachedBuffer::allocate(*sys_, 96U << 10U, "t_copy_odd");
    auto big   = UncachedBuffer::allocate(*sys_, 256U << 10U, "t_copy_big");
    ASSERT_TRUE(small && big);
    const auto odd = ivps_->tdp().copy(*small, *big);
    ASSERT_FALSE(odd);
    EXPECT_NE(odd.error().find("64 KiB"), std::string::npos) << odd.error();
    EXPECT_FALSE(ivps_->tdp().copy(*big, *small)) << "copy into a smaller buffer must be refused";
}

TEST_F(Ivps, CpuDrawsARect) {
    Image img = split_nv12(kW, kH, 40, 40);
    const ivps::Pen pen{.thickness = 4, .alpha = 255, .color = axera::rgb(255, 255, 255), .fill = ivps::Fill::solid};
    const auto ok = ivps_->draw_rect(img.frame, pen, axera::Rect{100, 100, 64, 64});
    ASSERT_TRUE(ok) << ok.error();
    EXPECT_GT(img.mean(110, 40, 110, 40), 150.0) << "inside the solid rect";
    EXPECT_NEAR(img.mean(300, 50, 300, 50), 40.0, 1.0) << "elsewhere untouched";
}

TEST_F(Ivps, DewarpBypassCopies) {
    Image src = split_nv12(kW, kH, 40, 200);
    Image dst = split_nv12(kW, kH, 0, 0);
    const auto ok = ivps_->dewarp(src.frame, dst.frame, {});
    ASSERT_TRUE(ok) << ok.error();
    EXPECT_NEAR(dst.mean(10, 100, 10, 100), 40.0, kTol);
    EXPECT_NEAR(dst.mean(10, 100, 500, 100), 200.0, kTol);
}

TEST_F(Ivps, GdcWorkBypassCopies) {
    Image src = split_nv12(kW, kH, 40, 200);
    Image dst = split_nv12(kW, kH, 0, 0);
    const auto work = ivps::GdcWork::create(*ivps_, ivps::GdcAttr::bypass(kW, kH, *ImageLayout::create(
                                                                             PixelFormat::yuv420_semiplanar, kW, kH,
                                                                             axera::StrideAlignment::x128)));
    ASSERT_TRUE(work) << work.error();
    const auto ok = work->run(src.frame, dst.frame);
    ASSERT_TRUE(ok) << ok.error();
    EXPECT_NEAR(dst.mean(10, 100, 10, 100), 40.0, kTol);
    EXPECT_NEAR(dst.mean(10, 100, 500, 100), 200.0, kTol);

    const auto rgb = ivps::GdcWork::create(
        *ivps_, ivps::GdcAttr::bypass(kW, kH, *ImageLayout::create(PixelFormat::rgb888, kW, kH)));
    EXPECT_FALSE(rgb) << "GDC outputs NV12/NV21 only";
}

// --- Blending, OSD, mosaic, scaling ------------------------------------------------------

TEST_F(Ivps, AlphaBlendPlacesTheOverlayOnEveryBlender) {
    for (int engine = 0; engine < 2; ++engine) {
        Image src     = split_nv12(kW, kH, 40, 40);
        Image overlay = solid_rgb(128, 128, 255, 255, 255);
        Image opaque  = split_nv12(kW, kH, 0, 0);
        Image half    = split_nv12(kW, kH, 0, 0);
        const axera::Point at{64, 64};
        const auto blend = [&](std::uint8_t alpha, Frame& dst) {
            return engine == 0 ? ivps_->tdp().alpha_blend(src.frame, overlay.frame, at, alpha, dst)
                               : ivps_->vgp().alpha_blend(src.frame, overlay.frame, at, alpha, dst);
        };
        const auto ok = blend(255, opaque.frame);
        ASSERT_TRUE(ok) << "engine " << engine << ": " << ok.error();
        ASSERT_TRUE(blend(128, half.frame));
        EXPECT_GT(opaque.mean(80, 96, 80, 96), 200.0) << "engine " << engine << " opaque overlay";
        EXPECT_NEAR(opaque.mean(300, 100, 300, 100), 40.0, kTol) << "engine " << engine << " outside";
        EXPECT_NEAR(opaque.mean(64, 128, 200, 100), 40.0, kTol) << "right of the overlay";
        const double mid = half.mean(80, 96, 80, 96);
        EXPECT_GT(mid, 90.0) << "engine " << engine;
        EXPECT_LT(mid, 190.0) << "engine " << engine;
    }
}

TEST_F(Ivps, OverlayColorKeyLeavesKeyedPixelsTransparent) {
    for (int engine = 0; engine < 2; ++engine) {
        Image src     = split_nv12(kW, kH, 40, 40);
        Image overlay = solid_rgb(128, 128, 255, 255, 255);
        // A black square in the overlay's top-left quarter, to be keyed out.
        const auto stride = overlay.frame.planes()[0].stride;
        auto px           = overlay.plane(0);
        for (std::size_t r = 0; r < 64; ++r) {
            for (std::size_t c = 0; c < 64 * 3; ++c) {
                px[r * stride * 3 + c] = std::byte{0};
            }
        }
        Image dst = split_nv12(kW, kH, 0, 0);
        const ivps::Overlay o{
            .image     = overlay.frame,
            .at        = {64, 64},
            .alpha     = 255,
            .color_key = ivps::ColorKey{.transparent = ivps::ColorKey::Range::inside,
                                        .low         = axera::rgb(0, 0, 0),
                                        .high        = axera::rgb(16, 16, 16)},
        };
        const auto ok = engine == 0 ? ivps_->tdp().alpha_blend(src.frame, o, dst.frame)
                                    : ivps_->vgp().alpha_blend(src.frame, o, dst.frame);
        ASSERT_TRUE(ok) << "engine " << engine << ": " << ok.error();
        EXPECT_NEAR(dst.mean(72, 48, 72, 48), 40.0, kTol) << "engine " << engine << " keyed square shows the source";
        EXPECT_GT(dst.mean(140, 40, 140, 40), 200.0) << "engine " << engine << " unkeyed overlay";
    }
}

TEST_F(Ivps, OverlayColorKeyOutsideKeepsOnlyTheRangeAndAlphaMixes) {
    Image src     = split_nv12(kW, kH, 40, 40);
    Image overlay = solid_rgb(128, 128, 255, 255, 255);
    const auto stride = overlay.frame.planes()[0].stride;
    auto px           = overlay.plane(0);
    for (std::size_t r = 0; r < 64; ++r) {
        for (std::size_t c = 0; c < 64 * 3; ++c) {
            px[r * stride * 3 + c] = std::byte{0};
        }
    }
    Image dst = split_nv12(kW, kH, 0, 0);
    const ivps::Overlay o{
        .image     = overlay.frame,
        .at        = {64, 64},
        .alpha     = 128,
        .color_key = ivps::ColorKey{.transparent = ivps::ColorKey::Range::outside,
                                    .low         = axera::rgb(0, 0, 0),
                                    .high        = axera::rgb(16, 16, 16)},
    };
    const auto ok = ivps_->tdp().alpha_blend(src.frame, o, dst.frame);
    ASSERT_TRUE(ok) << ok.error();
    // Black (in range) is kept and half-mixed with luma 40; white (outside) is keyed out.
    EXPECT_NEAR(dst.mean(72, 48, 72, 48), 20.0, kTol);
    EXPECT_NEAR(dst.mean(140, 40, 140, 40), 40.0, kTol);
}

TEST_F(Ivps, AlphaLutGivesPerPixelAlpha) {
    Image src     = split_nv12(kW, kH, 40, 40);
    Image overlay = solid_rgb(128, 128, 255, 255, 255);
    // One alpha byte per overlay pixel: opaque on the left half, clear on the
    // right. LUT rows follow the overlay's BYTE pitch (measured: at the pixel
    // pitch the opaque half blends to ~50%).
    const auto stride = overlay.frame.planes()[0].stride * 3U;
    UncachedBuffer lut = buffer(stride * 128, std::byte{0});
    auto a             = lut.bytes();
    for (std::size_t r = 0; r < 128; ++r) {
        for (std::size_t c = 0; c < 64; ++c) {
            a[r * stride + c] = std::byte{255};
        }
    }
    Image dst     = split_nv12(kW, kH, 0, 0);
    const auto ok = ivps_->vgp().alpha_blend(src.frame, overlay.frame, {64, 64}, ivps::AlphaLut{.table = lut.phys()},
                                             dst.frame);
    ASSERT_TRUE(ok) << ok.error();
    EXPECT_GT(dst.mean(80, 96, 72, 48), 200.0) << "opaque half";
    EXPECT_NEAR(dst.mean(80, 96, 136, 48), 40.0, kTol) << "clear half";
}

TEST_F(Ivps, TdpOsdDrawsImagesAndMasks) {
    Image img           = split_nv12(kW, kH, 40, 40);
    UncachedBuffer argb = buffer(64 * 64 * 4, std::byte{0xFF}); // opaque white
    UncachedBuffer bits = buffer(64 * 64 / 8, std::byte{0xFF}); // every bit set
    const auto picture  = ivps::OsdBitmap::image(argb, PixelFormat::argb8888, 64, 64, {64, 64}, 255);
    const auto mask =
        ivps::OsdBitmap::mask(bits, 64, 64, {256, 64}, 255, {.color = axera::rgb(255, 255, 255)});
    ASSERT_TRUE(picture && mask);
    EXPECT_FALSE(ivps::OsdBitmap::image(argb, PixelFormat::argb8888, 128, 64, {0, 0}, 255))
        << "a bitmap larger than its buffer is refused";
    EXPECT_FALSE(ivps::OsdBitmap::image(argb, PixelFormat::argb8888, 0, 64, {0, 0}, 255));
    EXPECT_FALSE(ivps::OsdBitmap::image(argb, PixelFormat::yuv420_semiplanar, 32, 32, {0, 0}, 255));
    EXPECT_FALSE(ivps::OsdBitmap::mask(bits, 0, 64, {0, 0}, 255, {.color = axera::rgb(255, 255, 255)}));
    const std::array bitmaps{*picture, *mask};
    const auto ok = ivps_->tdp().draw_osd(img.frame, bitmaps);
    ASSERT_TRUE(ok) << ok.error();
    EXPECT_GT(img.mean(72, 48, 72, 48), 200.0) << "image";
    EXPECT_GT(img.mean(72, 48, 264, 48), 200.0) << "mask";
    EXPECT_NEAR(img.mean(300, 100, 300, 100), 40.0, 1.0) << "elsewhere";
}

TEST_F(Ivps, MosaicAveragesEachBlockOnTdpAndVpp) {
    for (int engine = 0; engine < 2; ++engine) {
        Image img = ramp_nv12(kW, kH);
        const std::array area{ivps::Mosaic{axera::Rect{64, 64, 128, 128}, ivps::MosaicBlock::px32}};
        const auto ok = engine == 0 ? ivps_->tdp().draw_mosaic(img.frame, area)
                                    : ivps_->vpp().draw_mosaic(img.frame, area);
        ASSERT_TRUE(ok) << "engine " << engine << ": " << ok.error();
        // The ramp rises by 10 across a 32-pixel block; mosaic flattens it.
        EXPECT_LE(std::abs(luma(img, 80, 64) - luma(img, 80, 95)), 1) << "engine " << engine;
        EXPECT_GE(luma(img, 80, 160) - luma(img, 80, 64), 25) << "engine " << engine << " blocks differ";
        EXPECT_EQ(luma(img, 300, 300), 100) << "engine " << engine << " outside untouched";
    }
}

TEST_F(Ivps, VppResizesIntoEveryOutput) {
    Image src   = split_nv12(kW, kH, 40, 200);
    Image half  = split_nv12(kW / 2, kH / 2, 0, 0);
    Image small = split_nv12(kW / 4, kH / 4, 0, 0);
    std::array outs{half.frame, small.frame};
    const auto ok = ivps_->vpp().resize_into(src.frame, outs, ivps::AspectRatio::stretch());
    ASSERT_TRUE(ok) << ok.error();
    EXPECT_NEAR(half.mean(10, 100, 10, 100), 40.0, kTol);
    EXPECT_NEAR(half.mean(10, 100, 200, 100), 200.0, kTol);
    EXPECT_NEAR(small.mean(10, 50, 5, 50), 40.0, kTol);
    EXPECT_NEAR(small.mean(10, 50, 100, 50), 200.0, kTol);
    EXPECT_FALSE(ivps_->vpp().resize_into(src.frame, std::span<Frame>{}, ivps::AspectRatio::stretch()));
}

TEST_F(Ivps, VgpScaleStepResizes) {
    Image src     = split_nv12(kW, kH, 40, 200);
    Image dst     = split_nv12(kW / 2, kH / 2, 0, 0);
    const auto ok = ivps_->vgp().crop_resize(src.frame, dst.frame, ivps::AspectRatio::stretch(),
                                             ivps::ScaleStep{.width = 2048, .height = 2048});
    ASSERT_TRUE(ok) << ok.error();
    EXPECT_NEAR(dst.mean(20, 100, 20, 100), 40.0, kTol);
    EXPECT_NEAR(dst.mean(20, 100, 200, 100), 200.0, kTol);
}

TEST_F(Ivps, ScaleCoefficientsRoundTrip) {
    for (int engine = 0; engine < 2; ++engine) {
        const auto get = [&](ivps::ScaleRange r) {
            return engine == 0 ? ivps_->vpp().scale_coefficients(r) : ivps_->vgp().scale_coefficients(r);
        };
        const auto set = [&](ivps::ScaleRange r, const ivps::ScaleCoefLevels& l) {
            return engine == 0 ? ivps_->vpp().set_scale_coefficients(r, l) : ivps_->vgp().set_scale_coefficients(r, l);
        };
        const auto range    = ivps::ScaleRange::from_32_64;
        const auto original = get(range);
        ASSERT_TRUE(original) << "engine " << engine << ": " << original.error();
        const ivps::ScaleCoefLevels changed{
            .horizontal_luma   = ivps::CoefLevel::level3,
            .horizontal_chroma = ivps::CoefLevel::level2,
            .vertical_luma     = ivps::CoefLevel::level5,
            .vertical_chroma   = ivps::CoefLevel::level1,
        };
        const auto ok = set(range, changed);
        ASSERT_TRUE(ok) << "engine " << engine << ": " << ok.error();
        const auto back = get(range);
        ASSERT_TRUE(back) << back.error();
        // Only the horizontal luma level is live; the header marks the rest reserved.
        EXPECT_EQ(back->horizontal_luma, changed.horizontal_luma) << "engine " << engine;
        ASSERT_TRUE(set(range, *original)) << "restore";
    }
}

// --- GDC: fisheye, perspective, LDC (sample parameters only) ----------------------------

/// sample_ivps config/fisheye_top_2p.ini: two ceiling panoramas of a 2000x2000 fisheye.
ivps::FisheyeAttr two_panoramas() {
    const auto pano = [](std::uint16_t pan, axera::Rect out) {
        return ivps::FisheyeRegion{.view = ivps::FisheyeView::panorama, .inner_radius = 0, .outer_radius = 474,
                                   .pan = pan, .tilt = 180, .center_x = 0, .center_y = 0,
                                   .horizontal_zoom = 2047, .vertical_zoom = 4095, .output = out};
    };
    return {.mount   = ivps::FisheyeMount::ceiling,
            .regions = {pano(0, {0, 0, 1920, 540}), pano(180, {0, 540, 1920, 540})}};
}

TEST_F(Ivps, FisheyeWorkUnrollsBothPanoramas) {
    Image src = split_nv12(2000, 2000, 120, 120);
    Image dst = split_nv12(1920, 1080, 0, 0);
    const auto layout = ImageLayout::create(PixelFormat::yuv420_semiplanar, 1920, 1080, axera::StrideAlignment::x128);
    ASSERT_TRUE(layout);
    const auto work = ivps::GdcWork::create(*ivps_, ivps::GdcAttr::fisheye(2000, 2000, *layout, two_panoramas()));
    ASSERT_TRUE(work) << work.error();
    const auto ok = work->run(src.frame, dst.frame);
    ASSERT_TRUE(ok) << ok.error();
    EXPECT_NEAR(dst.mean(200, 100, 900, 100), 120.0, kTol) << "upper panorama";
    EXPECT_NEAR(dst.mean(760, 100, 900, 100), 120.0, kTol) << "lower panorama";

    ivps::FisheyeAttr bad = two_panoramas();
    bad.regions.clear();
    EXPECT_FALSE(ivps::GdcWork::create(*ivps_, ivps::GdcAttr::fisheye(2000, 2000, *layout, bad)))
        << "a fisheye without regions is refused before the SDK";

    ivps::FisheyeAttr big_offset = two_panoramas();
    big_offset.horizontal_offset = 512; // outside [-511, 511]
    EXPECT_FALSE(ivps::GdcWork::create(*ivps_, ivps::GdcAttr::fisheye(2000, 2000, *layout, big_offset)));

    ivps::FisheyeAttr big_trapezoid = two_panoramas();
    big_trapezoid.trapezoid = 33; // outside [0, 32]
    EXPECT_FALSE(ivps::GdcWork::create(*ivps_, ivps::GdcAttr::fisheye(2000, 2000, *layout, big_trapezoid)));
}

TEST_F(Ivps, FisheyePointQueriesInvertEachOther) {
    const ivps::FisheyeAttr attr = two_panoramas();
    for (const ivps::PointF out : {ivps::PointF{960, 270}, ivps::PointF{400, 200}, ivps::PointF{1500, 400}}) {
        const auto src = ivps::fisheye_source_of(out, 2000, 2000, 0, attr);
        ASSERT_TRUE(src) << src.error();
        // Inside the fisheye circle of radius 474 around the centre.
        EXPECT_LE(std::hypot(src->x - 1000.0F, src->y - 1000.0F), 480.0F) << out.x << "," << out.y;
        const auto back = ivps::fisheye_output_of(*src, 2000, 2000, 0, attr);
        ASSERT_TRUE(back) << back.error();
        EXPECT_NEAR(back->x, out.x, 2.0F);
        EXPECT_NEAR(back->y, out.y, 2.0F);
    }
}

TEST_F(Ivps, PerspectiveDewarpTranslates) {
    Image src = ramp_nv12(kW, kH);
    Image same = split_nv12(kW, kH, 0, 0);
    Image moved = split_nv12(kW, kH, 0, 0);
    // The sample's identity matrix, then a shift of 99 pixels (the sample's
    // commented matrix translates by 262): output x reads source x + 99.
    const auto identity = ivps_->dewarp(src.frame, same.frame, {.perspective = ivps::PerspectiveMatrix{1, 0, 0, 0, 1, 0, 0, 0, 1}});
    ASSERT_TRUE(identity) << identity.error();
    const auto shifted = ivps_->dewarp(src.frame, moved.frame, {.perspective = ivps::PerspectiveMatrix{1, 0, 99, 0, 1, 0, 0, 0, 1}});
    ASSERT_TRUE(shifted) << shifted.error();
    for (const std::size_t col : {30U, 150U, 300U, 450U}) {
        EXPECT_NEAR(luma(same, 240, col), static_cast<int>(col / 3), 2) << col;
        EXPECT_NEAR(luma(moved, 240, col), static_cast<int>((col + 99) / 3), 2) << col;
    }
}

TEST_F(Ivps, PerspectiveDewarpRejectsADegenerateMatrix) {
    // "m(2,2) is not 0" (SDK header note): without it the transform has no
    // well-defined inverse; nothing else refuses it.
    Image src = ramp_nv12(kW, kH);
    Image dst = split_nv12(kW, kH, 0, 0);
    const auto degenerate =
        ivps_->dewarp(src.frame, dst.frame, {.perspective = ivps::PerspectiveMatrix{1, 0, 0, 0, 1, 0, 0, 0, 0}});
    EXPECT_FALSE(degenerate);
}

ivps::FilterOutput nv12_out(std::uint32_t w, std::uint32_t h);

/// One channel through a GDC filter of 1920x1080 NV12 (the LDC samples' size).
ivps::GroupConfig gdc_channel(const ivps::GdcTransform& transform) {
    return {
        .input   = {},
        .outputs = {ivps::OutputChannel{
            .pipe       = {.first = ivps::Filter::gdc(nv12_out(1920, 1080), transform)},
            .fifo_depth = 2,
            .pool       = ivps::PoolSource::private_frames(3),
        }},
        .pool = ivps::PoolSource::private_frames(3),
    };
}

TEST_F(Ivps, LdcFilterKeepsTheCentreAndBendsTheEdges) {
    // sample_ivps config/pipeline_ldc.ini
    const ivps::LdcAttr ldc{.distortion_ratio = 10000, .spread_coefficient = 18};
    const auto group = ivps::Group::create(*ivps_, gdc_channel({.correction = ivps::Correction::ldc(ldc)}));
    ASSERT_TRUE(group) << group.error();
    Image src = ramp_nv12(1920, 1080, 8);
    ASSERT_TRUE(group->send(src.frame, *Timeout::after(1s)));
    const auto out = group->channel(0)->receive(*Timeout::after(2s));
    ASSERT_TRUE(out) << out.error();
    ASSERT_TRUE(out->has_value()) << "no frame within 2 s";
    const auto planes = (*out)->map_planes<axera::Caching::uncached>();
    ASSERT_TRUE(planes);
    const auto stride = (*out)->planes()[0].stride;
    const auto y      = (*planes)[0].bytes();
    const auto at     = [&](std::size_t r, std::size_t c) { return std::to_integer<int>(y[r * stride + c]); };
    EXPECT_NEAR(at(540, 960), 960 / 8, 2) << "the optical centre stays put";
    EXPECT_GT(std::abs(at(540, 100) - 100 / 8), 3) << "the edge is remapped";

    const auto readback = group->channel(0)->ldc(ivps::Slot::first);
    ASSERT_TRUE(readback) << readback.error();
    EXPECT_EQ(readback->distortion_ratio, 10000);
    EXPECT_EQ(readback->spread_coefficient, 18);
    // The other sample setting (gSampleGdcCfg): 5000 with 50 % field ratios.
    const ivps::LdcAttr other{.per_axis = {50, 50}, .distortion_ratio = 5000};
    ASSERT_TRUE(group->channel(0)->set_ldc(ivps::Slot::first, other));
    const auto changed = group->channel(0)->ldc(ivps::Slot::first);
    ASSERT_TRUE(changed) << changed.error();
    EXPECT_EQ(changed->distortion_ratio, 5000);
    EXPECT_EQ(changed->per_axis.x_ratio, 50);
    EXPECT_EQ(changed->per_axis.y_ratio, 50);
}

TEST_F(Ivps, LdcAttrRejectsOutOfRangeFields) {
    // Bounds are the SDK header's documented ranges; nothing else enforces
    // them, so an out-of-range field used to reach the driver unchanged.
    const auto ratio = ivps::Group::create(*ivps_, gdc_channel({.correction = ivps::Correction::ldc({.distortion_ratio = 10001})}));
    EXPECT_FALSE(ratio) << "distortion ratio 10001 is outside [-10000, 10000]";
    const auto spread = ivps::Group::create(*ivps_, gdc_channel({.correction = ivps::Correction::ldc({.spread_coefficient = 19})}));
    EXPECT_FALSE(spread) << "spread coefficient 19 is outside [-18, 18]";
    const auto fov =
        ivps::Group::create(*ivps_, gdc_channel({.correction = ivps::Correction::ldc({.per_axis = {101, 0}})}));
    EXPECT_FALSE(fov) << "field-of-view ratio 101 is outside [0, 100]";
    const auto center =
        ivps::Group::create(*ivps_, gdc_channel({.correction = ivps::Correction::ldc({.center_x_offset = 512})}));
    EXPECT_FALSE(center) << "center offset 512 is outside [-511, 511]";
}

TEST_F(Ivps, LdcV2FilterCorrectsFromIntrinsics) {
    // sample_ivps_pipeline.c gSampleGdcCfg (LDC v2, 1920x1080 camera)
    const ivps::LdcV2Attr v2{.focus_x = 1919.31, .focus_y = 1926.64, .center_x = 960.0, .center_y = 540.0,
                             .distortion = {-0.462135, 0.320390, -0.002206, -0.000170, -0.147752, 0, 0, 0}};
    const auto group = ivps::Group::create(*ivps_, gdc_channel({.correction = ivps::Correction::ldc_v2(v2)}));
    ASSERT_TRUE(group) << group.error();
    Image src = ramp_nv12(1920, 1080, 8);
    ASSERT_TRUE(group->send(src.frame, *Timeout::after(1s)));
    const auto out = group->channel(0)->receive(*Timeout::after(2s));
    ASSERT_TRUE(out) << out.error();
    ASSERT_TRUE(out->has_value()) << "no frame within 2 s";
    const auto planes = (*out)->map_planes<axera::Caching::uncached>();
    ASSERT_TRUE(planes);
    const auto stride = (*out)->planes()[0].stride;
    const auto y      = (*planes)[0].bytes();
    EXPECT_NEAR(std::to_integer<int>(y[540 * stride + 960]), 960 / 8, 2) << "the principal point stays put";
    EXPECT_GT(std::abs(std::to_integer<int>(y[540 * stride + 100]) - 100 / 8), 3) << "the edge is remapped";
}

TEST_F(Ivps, LdcV2RejectsANegativeFocus) {
    // nXFocus/nYFocus/nXCenter/nYCenter are AX_U32: a negative focus used to
    // wrap to a huge value silently instead of being refused.
    const ivps::LdcV2Attr negative{
        .focus_x = -1, .focus_y = 1000, .center_x = 960, .center_y = 540, .distortion = {0, 0, 0, 0, 0, 0, 0, 0}};
    const auto group = ivps::Group::create(*ivps_, gdc_channel({.correction = ivps::Correction::ldc_v2(negative)}));
    EXPECT_FALSE(group);
}

TEST_F(Ivps, LdchQueryKeepsTheCentreAndStretchesTheEdge) {
    const ivps::LdchAttr attr{.horizontal_offset = 0, .vertical_offset = 0, .radius = 400, .src_width = 640,
                              .src_height = 480, .offset_left = 0, .offset_right = 0, .dst_width = 640, .dst_height = 480};
    const auto centre = ivps::ldch_source_of({320, 240}, attr);
    ASSERT_TRUE(centre) << centre.error();
    EXPECT_NEAR(centre->x, 320.0F, 2.0F);
    EXPECT_NEAR(centre->y, 240.0F, 0.01F) << "LDCH is horizontal only";
    const auto edge = ivps::ldch_source_of({10, 240}, attr);
    ASSERT_TRUE(edge) << edge.error();
    EXPECT_LT(edge->x, 10.0F) << "an edge output point reads from further out";
}

TEST_F(Ivps, LdchAttrRejectsOutOfRangeFields) {
    const ivps::LdchAttr ok{.horizontal_offset = 0, .vertical_offset = 0, .radius = 400, .src_width = 640,
                            .src_height = 480, .offset_left = 0, .offset_right = 0, .dst_width = 640, .dst_height = 480};
    EXPECT_TRUE(ivps::ldch_source_of({320, 240}, ok));

    ivps::LdchAttr big_offset = ok;
    big_offset.horizontal_offset = 1024;
    EXPECT_FALSE(ivps::ldch_source_of({320, 240}, big_offset)) << "offset 1024 is outside [-1023, 1023]";

    ivps::LdchAttr big_radius = ok;
    big_radius.radius = 500; // > 0.75 * max(640, 480) = 480
    EXPECT_FALSE(ivps::ldch_source_of({320, 240}, big_radius)) << "radius exceeds 0.75 * max(src_width, src_height)";

    ivps::LdchAttr big_left = ok;
    big_left.offset_left = 700; // > src_width
    EXPECT_FALSE(ivps::ldch_source_of({320, 240}, big_left)) << "left offset exceeds src_width";
}

TEST_F(Ivps, DutyCycleIsReadable) {
    const auto duty = ivps_->duty_cycle();
    ASSERT_TRUE(duty) << duty.error();
    EXPECT_LE(duty->vpp, 100U);
}

// --- Pipeline groups --------------------------------------------------------------------

ivps::FilterOutput nv12_out(std::uint32_t w, std::uint32_t h) {
    return {.width = w, .height = h, .stride = (w + 127U) / 128U * 128U, .format = PixelFormat::yuv420_semiplanar};
}

/// Private output pools: no common pools are configured in these tests.
ivps::GroupConfig half_size(std::uint8_t fifo = 2) {
    return {
        .input   = {},
        .outputs = {ivps::OutputChannel{
            .pipe       = {.first = ivps::Filter::tdp(nv12_out(kW / 2, kH / 2))},
            .fifo_depth = fifo,
            .pool       = ivps::PoolSource::private_frames(3),
        }},
        .pool = ivps::PoolSource::private_frames(3),
    };
}

TEST_F(Ivps, GroupCanUseRequestedId) {
    constexpr std::int32_t id = 3;
    const auto config = half_size();
    {
        const auto group = ivps::Group::create_at(*ivps_, id, config);
        ASSERT_TRUE(group) << group.error();
        EXPECT_EQ(group->sdk_id(), id);
        EXPECT_FALSE(ivps::Group::create_at(*ivps_, id, config));
    }
    const auto recreated = ivps::Group::create_at(*ivps_, id, config);
    ASSERT_TRUE(recreated) << recreated.error();
}

TEST_F(Ivps, GroupResizesWhatItIsSent) {
    const auto group = ivps::Group::create(*ivps_, half_size());
    ASSERT_TRUE(group) << group.error();
    ASSERT_EQ(group->channel_count(), 1U);
    EXPECT_FALSE(group->channel(1)) << "no second channel";

    Image src = split_nv12(kW, kH, 40, 200);
    const Frame tagged = src.frame.with_meta({.pts = axera::PtsClock::time_point{1234us}, .sequence = 5, .user_data = 77});
    const auto sent = group->send(tagged, *Timeout::after(1s));
    ASSERT_TRUE(sent) << sent.error();
    EXPECT_EQ(*sent, axera::Delivery::accepted);

    const auto out = group->channel(0)->receive(*Timeout::after(1s));
    ASSERT_TRUE(out) << out.error();
    ASSERT_TRUE(out->has_value()) << "no frame within 1 s";
    const Frame& f = **out;
    EXPECT_EQ(f.width(), kW / 2);
    EXPECT_EQ(f.height(), kH / 2);
    EXPECT_EQ(f.meta().pts.time_since_epoch().count(), 1234);
    EXPECT_EQ(f.meta().sequence, 5U);
    EXPECT_EQ(f.meta().user_data, 77U);

    const auto planes = f.map_planes<axera::Caching::uncached>();
    ASSERT_TRUE(planes) << planes.error();
    const auto stride = f.planes()[0].stride;
    const auto y      = (*planes)[0].bytes();
    EXPECT_NEAR(std::to_integer<int>(y[100 * stride + 40]), 40, kTol);
    EXPECT_NEAR(std::to_integer<int>(y[100 * stride + 280]), 200, kTol);
}

TEST_F(Ivps, EmptyChannelTimesOutAsAbsence) {
    const auto group = ivps::Group::create(*ivps_, half_size());
    ASSERT_TRUE(group) << group.error();
    const auto nothing = group->channel(0)->receive(Timeout::poll());
    ASSERT_TRUE(nothing) << nothing.error();
    EXPECT_FALSE(nothing->has_value());
}

TEST_F(Ivps, LentFrameOutlivesTheGroupHandle) {
    std::optional<Frame> kept;
    {
        const auto group = ivps::Group::create(*ivps_, half_size());
        ASSERT_TRUE(group) << group.error();
        Image src = split_nv12(kW, kH, 40, 200);
        ASSERT_TRUE(group->send(src.frame, *Timeout::after(1s)));
        auto out = group->channel(0)->receive(*Timeout::after(1s));
        ASSERT_TRUE(out && out->has_value());
        kept = **out;
    }
    const auto planes = kept->map_planes<axera::Caching::uncached>();
    ASSERT_TRUE(planes) << planes.error();
    EXPECT_NEAR(std::to_integer<int>((*planes)[0].bytes()[10 * kept->planes()[0].stride + 10]), 40, kTol);
    kept.reset(); // returns the frame, then destroys the group
}

TEST_F(Ivps, LinkedGroupsFormAPipeline) {
    const auto first = ivps::Group::create(*ivps_, half_size(0));
    ivps::GroupConfig quarter{
        .input   = {},
        .outputs = {ivps::OutputChannel{.pipe       = {.first = ivps::Filter::tdp(nv12_out(kW / 4, kH / 4))},
                                        .fifo_depth = 2,
                                        .pool       = ivps::PoolSource::private_frames(3)}},
        .pool    = ivps::PoolSource::private_frames(3),
    };
    const auto second = ivps::Group::create(*ivps_, quarter);
    ASSERT_TRUE(first && second);
    const auto link = axera::Link::create(*sys_, first->channel(0)->endpoint(), second->endpoint());
    ASSERT_TRUE(link) << link.error();

    Image src = split_nv12(kW, kH, 40, 200);
    ASSERT_TRUE(first->send(src.frame, *Timeout::after(1s)));
    const auto out = second->channel(0)->receive(*Timeout::after(1s));
    ASSERT_TRUE(out) << out.error();
    ASSERT_TRUE(out->has_value()) << "nothing came through the link";
    EXPECT_EQ((*out)->width(), kW / 4);
}

TEST_F(Ivps, RegionDrawsOnTheChannel) {
    const auto group = ivps::Group::create(*ivps_, half_size());
    ASSERT_TRUE(group) << group.error();
    const auto region = ivps::Region::create(*ivps_);
    ASSERT_TRUE(region) << region.error();
    const auto attached = region->attach(group->channel(0)->filter(ivps::Slot::first));
    ASSERT_TRUE(attached) << attached.error();
    const std::array shapes{ivps::RegionShape::rect(axera::Rect{16, 16, 64, 64}, 2, axera::rgb(255, 255, 255), 255,
                                                    ivps::Fill::solid)};
    const auto updated = region->update({.z_index = 0}, shapes);
    ASSERT_TRUE(updated) << updated.error();

    // Double-buffered canvases may take effect from a later frame.
    Image src = split_nv12(kW, kH, 40, 40);
    std::optional<Frame> last;
    for (int i = 0; i < 4; ++i) {
        ASSERT_TRUE(group->send(src.frame, *Timeout::after(1s)));
        auto out = group->channel(0)->receive(*Timeout::after(1s));
        ASSERT_TRUE(out && out->has_value());
        last = **out;
    }
    const auto planes = last->map_planes<axera::Caching::uncached>();
    ASSERT_TRUE(planes);
    const auto stride = last->planes()[0].stride;
    const auto y      = (*planes)[0].bytes();
    // TDP strokes the rect's outline (x = 16 and x = 80) but does not fill it
    // (measured on AX650); look for both vertical edges on row 40.
    const auto bright_near = [&](std::size_t x0) {
        for (std::size_t x = x0 - 3; x <= x0 + 3; ++x) {
            if (std::to_integer<int>(y[40 * stride + x]) > 150) {
                return true;
            }
        }
        return false;
    };
    EXPECT_TRUE(bright_near(16)) << "left edge";
    EXPECT_TRUE(bright_near(80)) << "right edge";
    EXPECT_NEAR(std::to_integer<int>(y[200 * stride + 200]), 40, kTol) << "outside the rect";
}

TEST_F(Ivps, KeptInputsCanBeTakenBack) {
    ivps::GroupConfig config = half_size();
    config.backup_depth      = 4; // the samples' minimum behind TDP
    const auto group         = ivps::Group::create(*ivps_, config);
    ASSERT_TRUE(group) << group.error();
    const auto backup = group->backup();
    ASSERT_TRUE(backup);
    EXPECT_FALSE(ivps::Group::create(*ivps_, half_size())->backup()) << "no backup unless configured";
    Image src = split_nv12(kW, kH, 40, 200);
    ASSERT_TRUE(group->send(src.frame.with_meta({.sequence = 42}), *Timeout::after(1s)));
    // Frames fed by SendFrame never come back through GetGrpFrame (measured
    // on AX650; no SDK sample calls it). Only the call itself is checked.
    const auto kept = backup->receive(*Timeout::after(200ms));
    ASSERT_TRUE(kept) << kept.error();
    if (kept->has_value()) {
        EXPECT_EQ((*kept)->width(), kW);
    }
}

TEST_F(Ivps, PausedChannelRefusesReceive) {
    const auto group = ivps::Group::create(*ivps_, half_size());
    ASSERT_TRUE(group) << group.error();
    Image src = split_nv12(kW, kH, 40, 200);
    {
        const auto pause = group->channel(0)->pause();
        ASSERT_TRUE(pause) << pause.error();
        (void)group->send(src.frame, *Timeout::after(200ms));
        // The SDK answers NOT_PERM for a disabled channel (measured on AX650).
        const auto refused = group->channel(0)->receive(*Timeout::after(200ms));
        ASSERT_FALSE(refused);
        EXPECT_NE(refused.error().find("AX_ERR_NOT_PERM"), std::string::npos) << refused.error();
    }
    ASSERT_TRUE(group->send(src.frame, *Timeout::after(1s)));
    const auto some = group->channel(0)->receive(*Timeout::after(1s));
    ASSERT_TRUE(some && some->has_value()) << "resumed after the pause";
}

TEST_F(Ivps, ChannelCountIsChecked) {
    ivps::GroupConfig none = half_size();
    none.outputs.clear();
    EXPECT_FALSE(ivps::Group::create(*ivps_, none));
    ivps::GroupConfig six = half_size();
    six.outputs.assign(6, half_size().outputs[0]);
    EXPECT_FALSE(ivps::Group::create(*ivps_, six));
}

TEST_F(Ivps, ChannelOutputRoundTrips) {
    const auto group = ivps::Group::create(*ivps_, half_size());
    ASSERT_TRUE(group) << group.error();
    const auto out = group->channel(0)->output(ivps::Slot::first);
    ASSERT_TRUE(out) << out.error();
    EXPECT_EQ(out->width, kW / 2);
    EXPECT_EQ(out->format, PixelFormat::yuv420_semiplanar);
}

// --- Group controls ----------------------------------------------------------------------

/// Send `src` and take one frame from channel 0; `nullopt` if none came within 500 ms.
std::optional<Frame> pass(const ivps::Group& group, const Frame& src) {
    EXPECT_TRUE(group.send(src, *Timeout::after(1s)));
    auto out = group.channel(0)->receive(*Timeout::after(500ms));
    EXPECT_TRUE(out) << out.error();
    return out ? *out : std::nullopt;
}

/// Mean luma of an output frame's rows [r0, r0 + rows) and columns [c0, c0 + cols).
double frame_mean(const Frame& f, std::size_t r0, std::size_t rows, std::size_t c0, std::size_t cols) {
    const auto planes = f.map_planes<axera::Caching::uncached>();
    EXPECT_TRUE(planes);
    const auto stride = f.planes()[0].stride;
    const auto y      = (*planes)[0].bytes();
    double sum        = 0;
    for (std::size_t r = r0; r < r0 + rows; ++r) {
        for (std::size_t c = c0; c < c0 + cols; ++c) {
            sum += std::to_integer<int>(y[r * stride + c]);
        }
    }
    return sum / static_cast<double>(rows * cols);
}

TEST_F(Ivps, GroupCropSelectsTheInputRegion) {
    const auto group = ivps::Group::create(*ivps_, half_size());
    ASSERT_TRUE(group) << group.error();
    const auto none = group->crop();
    ASSERT_TRUE(none) << none.error();
    EXPECT_FALSE(none->has_value());

    const ivps::GroupCrop right{.rect = {kW / 2, 0, kW / 2, kH}};
    ASSERT_TRUE(group->set_crop(right));
    const auto back = group->crop();
    ASSERT_TRUE(back && back->has_value());
    EXPECT_EQ((*back)->rect.x, kW / 2);
    EXPECT_EQ((*back)->rect.width, kW / 2);
    EXPECT_EQ((*back)->coordinates, ivps::Coordinates::absolute);

    Image src = split_nv12(kW, kH, 40, 200);
    const auto cropped = pass(*group, src.frame);
    ASSERT_TRUE(cropped);
    EXPECT_NEAR(frame_mean(*cropped, 10, 200, 10, 280), 200.0, kTol) << "only the right half remains";

    ASSERT_TRUE(group->set_crop(std::nullopt));
    const auto whole = pass(*group, src.frame);
    ASSERT_TRUE(whole);
    EXPECT_NEAR(frame_mean(*whole, 10, 200, 10, 100), 40.0, kTol) << "uncropped again";
}

TEST_F(Ivps, GroupCropRejectsOutOfRangeRatioCoordinates) {
    // Ratio coordinates are thousandths: x/y in [0, 999], width/height in
    // [1, 1000] (GroupCrop's doc comment). Nothing else enforces this.
    const auto group = ivps::Group::create(*ivps_, half_size());
    ASSERT_TRUE(group) << group.error();
    const ivps::GroupCrop ok{.rect = {500, 0, 500, 1000}, .coordinates = ivps::Coordinates::ratio};
    EXPECT_TRUE(group->set_crop(ok));
    const ivps::GroupCrop bad_x{.rect = {1000, 0, 500, 1000}, .coordinates = ivps::Coordinates::ratio};
    EXPECT_FALSE(group->set_crop(bad_x)) << "x = 1000 is outside [0, 999]";
    const ivps::GroupCrop zero_width{.rect = {0, 0, 0, 1000}, .coordinates = ivps::Coordinates::ratio};
    EXPECT_FALSE(group->set_crop(zero_width)) << "width 0 is outside [1, 1000]";
    // Absolute coordinates are pixels, not thousandths, and are unaffected
    // by the ratio bounds above.
    const ivps::GroupCrop absolute{.rect = {kW / 2, 0, kW / 2, kH}, .coordinates = ivps::Coordinates::absolute};
    EXPECT_TRUE(group->set_crop(absolute));
}

TEST_F(Ivps, SetOutputResizesTheChannel) {
    const auto group = ivps::Group::create(*ivps_, half_size());
    ASSERT_TRUE(group) << group.error();
    const ivps::ChannelOutput smaller{.width = kW / 4, .height = kH / 4, .stride = 256,
                                      .format = PixelFormat::yuv420_semiplanar, .fifo_depth = 2};
    const auto ok = group->channel(0)->set_output(ivps::Slot::first, smaller);
    ASSERT_TRUE(ok) << ok.error();
    const auto back = group->channel(0)->output(ivps::Slot::first);
    ASSERT_TRUE(back) << back.error();
    EXPECT_EQ(back->width, kW / 4);
    Image src     = split_nv12(kW, kH, 40, 200);
    const auto out = pass(*group, src.frame);
    ASSERT_TRUE(out);
    EXPECT_EQ(out->width(), kW / 4);
}

TEST_F(Ivps, FramePatternDropsTheMarkedSlots) {
    for (int level = 0; level < 2; ++level) {
        const auto group = ivps::Group::create(*ivps_, half_size());
        ASSERT_TRUE(group) << group.error();
        const std::array pattern{ivps::FrameSlot::keep, ivps::FrameSlot::drop};
        const auto ok = level == 0 ? group->set_frame_pattern(std::span<const ivps::FrameSlot>{pattern})
                                   : group->channel(0)->set_frame_pattern(std::span<const ivps::FrameSlot>{pattern});
        ASSERT_TRUE(ok) << "level " << level << ": " << ok.error();
        Image src = split_nv12(kW, kH, 40, 200);
        int delivered = 0;
        for (int i = 0; i < 6; ++i) {
            ASSERT_TRUE(group->send(src.frame, *Timeout::after(1s)));
            const auto out = group->channel(0)->receive(*Timeout::after(300ms));
            ASSERT_TRUE(out) << out.error();
            delivered += out->has_value() ? 1 : 0;
        }
        EXPECT_EQ(delivered, 3) << (level == 0 ? "group" : "channel") << " pattern keep/drop";
        const std::vector<ivps::FrameSlot> too_long(ivps::max_frame_pattern + 1, ivps::FrameSlot::keep);
        EXPECT_FALSE(group->set_frame_pattern(std::span<const ivps::FrameSlot>{too_long}));
        ASSERT_TRUE(group->set_frame_pattern(std::nullopt)) << "pattern off";
    }
}

TEST_F(Ivps, DebugFifoAndResetKeepTheGroupUsable) {
    ivps::GroupConfig config = half_size();
    config.debug_fifo_depth  = 2;
    const auto group         = ivps::Group::create(*ivps_, config);
    ASSERT_TRUE(group) << group.error();
    Image src = split_nv12(kW, kH, 40, 200);
    ASSERT_TRUE(pass(*group, src.frame));
    const auto debug = group->debug_frame();
    ASSERT_TRUE(debug) << debug.error();
    if (debug->has_value()) {
        EXPECT_EQ((*debug)->width(), kW) << "the debug fifo holds input frames";
    }
    const auto reset = group->reset();
    ASSERT_TRUE(reset) << reset.error();
    const auto after = pass(*group, src.frame);
    ASSERT_TRUE(after) << "frames flow after a reset";
    EXPECT_NEAR(frame_mean(*after, 10, 100, 10, 100), 40.0, kTol);
}

/// Channel `ch` of packed 3-byte pixel (row, col) of an output frame.
int frame_px3(const Frame& f, std::size_t row, std::size_t col, std::size_t ch) {
    const auto planes = f.map_planes<axera::Caching::uncached>();
    EXPECT_TRUE(planes);
    return std::to_integer<int>((*planes)[0].bytes()[row * f.planes()[0].stride * 3 + col * 3 + ch]);
}

ivps::GroupConfig rgb_channel(std::uint32_t w, std::uint32_t h, std::uint32_t stride) {
    return {
        .input   = {},
        .outputs = {ivps::OutputChannel{
            .pipe       = {.first = ivps::Filter::on(ivps::FilterEngine::vpp,
                                                     {.width = w, .height = h, .stride = stride, .format = PixelFormat::rgb888})},
            .fifo_depth = 2,
            .pool       = ivps::PoolSource::private_frames(3),
        }},
        .pool = ivps::PoolSource::private_frames(3),
    };
}

TEST_F(Ivps, RgbChannelFillsTheWholeFrameAtItsPixelStride) {
    constexpr std::uint32_t w = 320, h = 180, stride = 336; // stride in pixels, padded
    const auto group = ivps::Group::create(*ivps_, rgb_channel(w, h, stride));
    ASSERT_TRUE(group) << group.error();
    Image src     = split_nv12(kW, kH, 40, 200);
    const auto out = pass(*group, src.frame);
    ASSERT_TRUE(out) << "no RGB frame";
    EXPECT_EQ(out->format(), PixelFormat::rgb888);
    EXPECT_EQ(out->planes()[0].stride, stride) << "the lent frame reports its stride in pixels";
    EXPECT_EQ(out->planes()[0].bytes, stride * 3U * h);
    for (const std::size_t row : {std::size_t{0}, std::size_t{h / 2}, std::size_t{h - 1}}) {
        for (std::size_t ch = 0; ch < 3; ++ch) {
            EXPECT_LT(frame_px3(*out, row, 10, ch), 60) << "row " << row;
            EXPECT_GT(frame_px3(*out, row, w - 10, ch), 185) << "row " << row;
        }
    }
}

TEST_F(Ivps, ChannelOutputStrideRoundTripsInPixels) {
    const auto group = ivps::Group::create(*ivps_, rgb_channel(320, 180, 320));
    ASSERT_TRUE(group) << group.error();
    const auto first = group->channel(0)->output(ivps::Slot::first);
    ASSERT_TRUE(first) << first.error();
    EXPECT_EQ(first->stride, 320U) << "read back in pixels";
    const ivps::ChannelOutput wider{.width = 256, .height = 144, .stride = 272, .format = PixelFormat::rgb888,
                                    .fifo_depth = 2};
    ASSERT_TRUE(group->channel(0)->set_output(ivps::Slot::first, wider));
    const auto back = group->channel(0)->output(ivps::Slot::first);
    ASSERT_TRUE(back) << back.error();
    EXPECT_EQ(back->stride, 272U);
    Image src     = split_nv12(kW, kH, 40, 200);
    const auto out = pass(*group, src.frame);
    ASSERT_TRUE(out);
    EXPECT_EQ(out->width(), 256U);
    EXPECT_EQ(out->planes()[0].stride, 272U);
    EXPECT_GT(frame_px3(*out, 143, 250, 1), 185) << "last row, right half";
    EXPECT_LT(frame_px3(*out, 143, 5, 1), 60) << "last row, left half";
}

TEST_F(Ivps, CpuDrawingLandsWhereAskedOnWideFormats) {
    // A solid rect near the bottom-right: a stride taken in the wrong unit
    // would put it rows away from where it belongs, or outside the frame.
    constexpr std::uint32_t w = 320, h = 240;
    const ivps::Pen pen{.thickness = 2, .alpha = 255, .color = axera::rgb(255, 255, 255), .fill = ivps::Fill::solid};
    {
        Image gray = image(PixelFormat::yuv400, w, h, axera::StrideAlignment::x16);
        EXPECT_FALSE(ivps_->draw_rect(gray.frame, pen, axera::Rect{200, 180, 40, 40})) << "the SDK draws no YUV400";
    }
    for (const PixelFormat format : {PixelFormat::yuv420_semiplanar, PixelFormat::rgb888, PixelFormat::argb8888}) {
        Image img = image(format, w, h, axera::StrideAlignment::x16);
        std::ranges::fill(img.plane(0), std::byte{0});
        const std::string name{axera::to_string(format)};
        const auto ok = ivps_->draw_rect(img.frame, pen, axera::Rect{200, 180, 40, 40});
        if (!ok) {
            ADD_FAILURE() << name << ": " << ok.error();
            continue;
        }
        const auto bpp    = (*axera::planes_of(format))[0].bits_per_pixel / 8U;
        const auto pitch  = std::size_t{img.frame.planes()[0].stride} * bpp;
        const auto bright = [&](std::size_t row, std::size_t col) {
            const auto px = img.plane(0).subspan(row * pitch + col * bpp, bpp);
            return std::ranges::any_of(px, [](std::byte b) { return std::to_integer<int>(b) > 150; });
        };
        std::size_t first_bright = pitch * h;
        for (std::size_t i = 0; i < img.plane(0).size(); ++i) {
            if (std::to_integer<int>(img.plane(0)[i]) > 150) {
                first_bright = i;
                break;
            }
        }
        EXPECT_TRUE(bright(200, 220)) << "inside the rect, " << name << "; first bright byte at row "
                                      << first_bright / pitch << " byte " << first_bright % pitch;
        EXPECT_FALSE(bright(100, 220)) << "above the rect, " << name;
        EXPECT_FALSE(bright(200, 100)) << "left of the rect, " << name;
    }
}

TEST_F(Ivps, DewarpWritesNv12Only) {
    Image src = split_nv12(kW, kH, 40, 200);
    Image rgb = image(PixelFormat::rgb888, kW, kH, axera::StrideAlignment::x16);
    const auto refused = ivps_->dewarp(src.frame, rgb.frame, {});
    EXPECT_FALSE(refused) << "GDC writes NV12/NV21 only";
}

TEST_F(Ivps, UserPoolFeedsTheChannel) {
    const auto layout = ImageLayout::create(PixelFormat::yuv420_semiplanar, kW / 2, kH / 2, axera::StrideAlignment::x128);
    ASSERT_TRUE(layout);
    const auto pool = axera::UserPool<axera::Caching::uncached>::create(
        *sys_, {.block_size = layout->total_bytes(), .block_count = 3}, "t_ivps_user");
    ASSERT_TRUE(pool) << pool.error();
    ivps::GroupConfig config   = half_size();
    config.outputs[0].pool     = ivps::PoolSource::user(*pool);
    const auto group           = ivps::Group::create(*ivps_, config);
    ASSERT_TRUE(group) << group.error();
    Image src     = split_nv12(kW, kH, 40, 200);
    const auto out = pass(*group, src.frame);
    ASSERT_TRUE(out) << "no frame from the user pool";
    EXPECT_NEAR(frame_mean(*out, 10, 100, 200, 100), 200.0, kTol);
    // While the frame is out, the user pool is one block short.
    std::vector<axera::Block<axera::Caching::uncached>> rest;
    while (true) {
        auto b = pool->acquire();
        ASSERT_TRUE(b) << b.error();
        if (!b->has_value()) {
            break;
        }
        rest.push_back(**b);
    }
    EXPECT_LE(rest.size(), 2U) << "the channel's frame came from the user pool";
}

// --- Regions ---------------------------------------------------------------------------

class IvpsRegion : public Ivps {
protected:
    /// Attach a region with `shapes` to channel 0 of a half-size group, send a
    /// few frames of luma 40, and return the last output.
    std::optional<Frame> draw(std::span<const ivps::RegionShape> shapes, Image& src) {
        auto group = ivps::Group::create(*ivps_, half_size());
        EXPECT_TRUE(group) << group.error();
        auto region = ivps::Region::create(*ivps_);
        EXPECT_TRUE(region) << region.error();
        auto attached = region->attach(group->channel(0)->filter(ivps::Slot::first));
        EXPECT_TRUE(attached) << attached.error();
        const auto updated = region->update({.z_index = 0}, shapes);
        EXPECT_TRUE(updated) << updated.error();
        std::optional<Frame> last;
        for (int i = 0; i < 4; ++i) {
            last = pass(*group, src.frame);
        }
        return last;
    }
};

TEST_F(IvpsRegion, LineIsDrawn) {
    Image src = split_nv12(kW, kH, 40, 40);
    const std::array shapes{ivps::RegionShape::line({20, 100}, {200, 100}, 4, axera::rgb(255, 255, 255), 255)};
    const auto out = draw(shapes, src);
    ASSERT_TRUE(out);
    EXPECT_GT(frame_mean(*out, 99, 2, 60, 100), 150.0) << "on the line";
    EXPECT_NEAR(frame_mean(*out, 150, 20, 60, 100), 40.0, kTol) << "off the line";
}

TEST_F(IvpsRegion, PolygonOutlineIsDrawn) {
    Image src = split_nv12(kW, kH, 40, 40);
    const std::array pts{axera::Point{40, 40}, axera::Point{160, 40}, axera::Point{160, 160}, axera::Point{40, 160}};
    EXPECT_FALSE(ivps::RegionShape::polygon(std::span{pts}.first(3), 2, axera::rgb(255, 255, 255), 255))
        << "fewer than 4 points";
    const auto poly = ivps::RegionShape::polygon(pts, 4, axera::rgb(255, 255, 255), 255);
    ASSERT_TRUE(poly);
    const std::array shapes{*poly};
    const auto out = draw(shapes, src);
    ASSERT_TRUE(out);
    EXPECT_GT(frame_mean(*out, 80, 40, 38, 6), 120.0) << "left edge";
    EXPECT_NEAR(frame_mean(*out, 200, 20, 200, 50), 40.0, kTol) << "outside";
}

TEST_F(IvpsRegion, MosaicFlattensItsBlocks) {
    Image src = ramp_nv12(kW, kH);
    const std::array shapes{ivps::RegionShape::mosaic({axera::Rect{32, 32, 128, 128}, ivps::MosaicBlock::px32})};
    const auto out = draw(shapes, src);
    ASSERT_TRUE(out);
    const auto planes = out->map_planes<axera::Caching::uncached>();
    ASSERT_TRUE(planes);
    const auto stride = out->planes()[0].stride;
    const auto y      = (*planes)[0].bytes();
    const auto at     = [&](std::size_t r, std::size_t c) { return std::to_integer<int>(y[r * stride + c]); };
    // Output is half size: the ramp rises by 2/3 per output pixel, 21 across a block.
    EXPECT_LE(std::abs(at(48, 32) - at(48, 63)), 1) << "one block, one value";
    EXPECT_GE(std::abs(at(48, 250) - at(48, 280)), 15) << "outside the mosaic the ramp remains";
}

TEST_F(IvpsRegion, OsdBitmapIsDrawn) {
    Image src           = split_nv12(kW, kH, 40, 40);
    UncachedBuffer argb = buffer(64 * 64 * 4, std::byte{0xFF});
    const auto bitmap   = ivps::OsdBitmap::image(argb, PixelFormat::argb8888, 64, 64, {64, 64}, 255);
    ASSERT_TRUE(bitmap);
    const std::array shapes{ivps::RegionShape::osd(*bitmap)};
    const auto out = draw(shapes, src);
    ASSERT_TRUE(out);
    EXPECT_GT(frame_mean(*out, 72, 48, 72, 48), 200.0) << "inside the bitmap";
    EXPECT_NEAR(frame_mean(*out, 200, 20, 200, 50), 40.0, kTol) << "outside";
}

TEST_F(IvpsRegion, DroppingTheAttachmentStopsTheDrawing) {
    auto group = ivps::Group::create(*ivps_, half_size());
    ASSERT_TRUE(group) << group.error();
    const auto region = ivps::Region::create(*ivps_);
    ASSERT_TRUE(region);
    Image src = split_nv12(kW, kH, 40, 40);
    const std::array shapes{ivps::RegionShape::line({20, 100}, {200, 100}, 4, axera::rgb(255, 255, 255), 255)};
    {
        const auto attached = region->attach(group->channel(0)->filter(ivps::Slot::first));
        ASSERT_TRUE(attached) << attached.error();
        ASSERT_TRUE(region->update({.z_index = 0}, shapes));
        std::optional<Frame> drawn;
        for (int i = 0; i < 4; ++i) {
            drawn = pass(*group, src.frame);
        }
        ASSERT_TRUE(drawn);
        EXPECT_GT(frame_mean(*drawn, 99, 2, 60, 100), 150.0) << "attached: drawn";
    }
    std::optional<Frame> clean;
    for (int i = 0; i < 4; ++i) {
        clean = pass(*group, src.frame);
    }
    ASSERT_TRUE(clean);
    EXPECT_NEAR(frame_mean(*clean, 99, 2, 60, 100), 40.0, kTol) << "detached: gone";
    // Hidden shapes are kept but not drawn.
    const auto again = region->attach(group->channel(0)->filter(ivps::Slot::first));
    ASSERT_TRUE(again);
    const std::array hidden{shapes[0].hidden()};
    ASSERT_TRUE(region->update({.z_index = 0}, hidden));
    std::optional<Frame> none;
    for (int i = 0; i < 4; ++i) {
        none = pass(*group, src.frame);
    }
    ASSERT_TRUE(none);
    EXPECT_NEAR(frame_mean(*none, 99, 2, 60, 100), 40.0, kTol) << "hidden: not drawn";
}

TEST_F(IvpsRegion, InPlaceFilterDrawsWithoutCopying) {
    const ivps::GroupConfig config{
        .input   = {},
        .outputs = {ivps::OutputChannel{
            .pipe = {.first = ivps::Filter::tdp(nv12_out(kW / 2, kH / 2)),
                     .second = ivps::Filter::in_place(ivps::InPlaceEngine::vpp, nv12_out(kW / 2, kH / 2))},
            .fifo_depth = 2,
            .pool       = ivps::PoolSource::private_frames(3),
        }},
        .pool = ivps::PoolSource::private_frames(3),
    };
    const auto group = ivps::Group::create(*ivps_, config);
    ASSERT_TRUE(group) << group.error();
    const auto region = ivps::Region::create(*ivps_);
    ASSERT_TRUE(region);
    const auto attached = region->attach(group->channel(0)->filter(ivps::Slot::second));
    ASSERT_TRUE(attached) << attached.error();
    const std::array shapes{ivps::RegionShape::line({20, 100}, {200, 100}, 4, axera::rgb(255, 255, 255), 255)};
    ASSERT_TRUE(region->update({.z_index = 0}, shapes));
    Image src = split_nv12(kW, kH, 40, 40);
    std::optional<Frame> last;
    for (int i = 0; i < 4; ++i) {
        last = pass(*group, src.frame);
    }
    ASSERT_TRUE(last);
    EXPECT_EQ(last->width(), kW / 2) << "the in-place stage keeps the first stage's size";
    EXPECT_GT(frame_mean(*last, 99, 2, 60, 100), 150.0) << "line drawn by the in-place stage";
}

} // namespace
