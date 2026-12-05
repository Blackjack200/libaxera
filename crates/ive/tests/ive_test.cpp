#include <axera/frame/format.hpp>
#include <axera/frame/frame.hpp>
#include <axera/ive/ive.hpp>
#include <axera/sys/cmm.hpp>
#include <axera/sys/sys.hpp>

#include <algorithm>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <array>
#include <axera/engine/engine.hpp>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <functional>
#include <numeric>
#include <random>
#include <utility>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include <gtest/gtest.h>

namespace {

using axera::Sys;
namespace ive = axera::ive;

constexpr std::uint32_t kW = 128;
constexpr std::uint32_t kH = 96;

class Ive : public ::testing::Test {
protected:
    void SetUp() override {
        auto sys = Sys::acquire();
        ASSERT_TRUE(sys) << sys.error();
        auto ive = ive::Ive::acquire(*sys);
        ASSERT_TRUE(ive) << ive.error();
        sys_.emplace(*sys);
        ive_.emplace(*ive);
    }

    ive::Image image(ive::ImageType type = ive::ImageType::u8c1, std::uint32_t w = kW, std::uint32_t h = kH) {
        auto img = ive::Image::allocate(*sys_, type, w, h);
        EXPECT_TRUE(img) << img.error();
        std::ranges::fill(img->bytes(), std::byte{0});
        return *img;
    }

    ive::Image filled(std::uint8_t value) {
        ive::Image img = image();
        std::ranges::fill(img.bytes(), std::byte{value});
        return img;
    }

    static std::uint8_t at(const ive::Image& img, std::uint32_t x, std::uint32_t y) {
        return std::to_integer<std::uint8_t>(img.bytes()[std::size_t{y} * img.stride() + x]);
    }

    static void finish(const std::expected<ive::Task, std::string>& task) {
        ASSERT_TRUE(task) << task.error();
        const auto done = task->wait(*axera::Timeout::after(std::chrono::seconds{5}));
        ASSERT_TRUE(done) << done.error();
        ASSERT_EQ(*done, ive::Progress::finished) << "operator did not finish within 5 s";
    }

    static std::uint32_t u32_at(std::span<const std::byte> bytes, std::size_t offset) {
        std::array<std::byte, 4> raw{};
        std::ranges::copy(bytes.subspan(offset, 4), raw.begin());
        return std::bit_cast<std::uint32_t>(raw);
    }

    std::optional<Sys> sys_;
    std::optional<ive::Ive> ive_;
};

TEST_F(Ive, ImagesAreSixteenAligned) {
    const ive::Image img = image(ive::ImageType::u8c1, 100, 10);
    EXPECT_EQ(img.stride(), 112U);
    const ive::Image nv12 = image(ive::ImageType::yuv420sp, 64, 64);
    EXPECT_EQ(nv12.bytes().size(), 64U * 64U * 3U / 2U);
}

TEST_F(Ive, DmaCopiesExactly) {
    auto src = axera::UncachedBuffer::allocate(*sys_, kW * kH, "t_ive_dma_src");
    auto dst = axera::UncachedBuffer::allocate(*sys_, kW * kH, "t_ive_dma_dst");
    ASSERT_TRUE(src && dst);
    for (std::size_t i = 0; i < src->size(); ++i) {
        src->bytes()[i] = static_cast<std::byte>(i * 31U);
    }
    std::ranges::fill(dst->bytes(), std::byte{0});
    const auto s = ive::Data::of(*src, kW, kH, kW);
    const auto d = ive::Data::of(*dst, kW, kH, kW);
    ASSERT_TRUE(s && d);
    finish(ive_->dma(*s, *d, ive::Dma::copy()));
    EXPECT_TRUE(std::ranges::equal(std::as_const(*src).bytes(), std::as_const(*dst).bytes()));
}

TEST_F(Ive, DataRejectsEmptyDimensions) {
    const auto buffer = axera::UncachedBuffer::allocate(*sys_, 64, "t_ive_data_bounds");
    ASSERT_TRUE(buffer) << buffer.error();
    EXPECT_FALSE(ive::Data::of(*buffer, 0, 1, 16));
    EXPECT_FALSE(ive::Data::of(*buffer, 1, 0, 16));
}

TEST_F(Ive, DmaFillsAPattern) {
    auto dst = axera::UncachedBuffer::allocate(*sys_, kW * kH, "t_ive_fill");
    ASSERT_TRUE(dst);
    const auto d = ive::Data::of(*dst, kW, kH, kW);
    const auto s = ive::Data::of(*dst, kW, kH, kW);
    finish(ive_->dma(*s, *d, ive::Dma::fill8(0x0807060504030201ULL)));
    for (std::size_t i = 0; i < 16; ++i) {
        EXPECT_EQ(std::to_integer<unsigned>(dst->bytes()[i]), (i % 8U) + 1U) << i;
    }
}

TEST_F(Ive, ArithmeticAndLogic) {
    const ive::Image a = filled(0xF0);
    const ive::Image b = filled(0x3C);
    const ive::Image out = image();

    finish(ive_->bit_and(a, b, out));
    EXPECT_EQ(at(out, 5, 5), 0x30);
    finish(ive_->bit_or(a, b, out));
    EXPECT_EQ(at(out, 5, 5), 0xFC);
    finish(ive_->bit_xor(a, b, out));
    EXPECT_EQ(at(out, 5, 5), 0xCC);
    finish(ive_->sub(a, b, out, ive::SubMode::absolute));
    EXPECT_EQ(at(out, 5, 5), 0xF0 - 0x3C);
    finish(ive_->add(a, b, out, 0.5, 0.5));
    EXPECT_NEAR(at(out, 5, 5), (0xF0 + 0x3C) / 2, 1);
}

TEST_F(Ive, FixedPointRangesAreChecked) {
    const ive::Image a = filled(1);
    const auto bad = ive_->add(a, a, a, 1.5, 0.5);
    ASSERT_FALSE(bad);
    EXPECT_NE(bad.error().find("add weight x"), std::string::npos) << bad.error();
}

TEST_F(Ive, ThresholdBinarizes) {
    ive::Image src = image();
    for (std::uint32_t y = 0; y < kH; ++y) {
        for (std::uint32_t x = 0; x < kW; ++x) {
            src.bytes()[std::size_t{y} * src.stride() + x] = std::byte{static_cast<std::uint8_t>(x * 2U)};
        }
    }
    const ive::Image out = image();
    finish(ive_->threshold(src, out, {.mode = ive::ThreshMode::binary, .low = 100, .min = 0, .max = 255}));
    EXPECT_EQ(at(out, 10, 3), 0);   // 20 <= 100
    EXPECT_EQ(at(out, 100, 3), 255); // 200 > 100
}

TEST_F(Ive, HistogramCountsEveryPixel) {
    ive::Image src = filled(7);
    std::ranges::fill(src.bytes().first(src.stride() * 10), std::byte{9}); // ten rows of 9
    auto hist = axera::UncachedBuffer::allocate(*sys_, 256 * 4, "t_ive_hist");
    ASSERT_TRUE(hist);
    finish(ive_->histogram(src, ive::Memory::of(*hist)));
    std::array<std::uint32_t, 256> bins{};
    for (std::size_t i = 0; i < bins.size(); ++i) {
        bins[i] = u32_at(std::as_const(*hist).bytes(), i * 4U);
    }
    EXPECT_EQ(bins[9], 10U * kW);
    EXPECT_EQ(bins[7], (kH - 10U) * kW);
    EXPECT_EQ(std::accumulate(bins.begin(), bins.end(), 0U), kW * kH);
}

/// Erode and dilate read `BinaryMask` the same way (set = in the element),
/// although the SDK encodes them oppositely. Square at 40..55, row 48.
TEST_F(Ive, MorphologyMasksMeanTheSameForBoth) {
    ive::Image src = image();
    for (std::uint32_t y = 40; y < 56; ++y) {
        for (std::uint32_t x = 40; x < 56; ++x) {
            src.bytes()[std::size_t{y} * src.stride() + x] = std::byte{255};
        }
    }
    const auto run = [&](const ive::BinaryMask& mask) {
        const ive::Image eroded  = image();
        const ive::Image dilated = image();
        finish(ive_->erode(src, eroded, mask));
        finish(ive_->dilate(src, dilated, mask));
        std::string e;
        std::string d;
        for (std::uint32_t x = 36; x < 60; ++x) {
            e += at(eroded, x, 48) == 255 ? '1' : '0';
            d += at(dilated, x, 48) == 255 ? '1' : '0';
        }
        return std::pair{e, d};
    };
    const ive::BinaryMask full5{0x1FFFFFF};
    const ive::BinaryMask full3{(0x7U << 6U) | (0x7U << 11U) | (0x7U << 16U)};
    const ive::BinaryMask center{1U << 12U};
    using Rows = std::pair<std::string, std::string>; // (eroded, dilated), x = 36..59
    EXPECT_EQ(run(full5), (Rows{"000000111111111111000000", "001111111111111111111100"})); // -/+ 2 px
    EXPECT_EQ(run(full3), (Rows{"000001111111111111100000", "000111111111111111111000"})); // -/+ 1 px
    EXPECT_EQ(run(center), (Rows{"000011111111111111110000", "000011111111111111110000"})); // identity
}

TEST_F(Ive, CclFindsTheBlobs) {
    ive::Image src = image(ive::ImageType::u8c1, 128, 128);
    const auto square = [&](std::uint32_t x0, std::uint32_t y0, std::uint32_t n) {
        for (std::uint32_t y = y0; y < y0 + n; ++y) {
            for (std::uint32_t x = x0; x < x0 + n; ++x) {
                src.bytes()[std::size_t{y} * src.stride() + x] = std::byte{255};
            }
        }
    };
    square(10, 10, 8);
    square(80, 80, 12);
    const ive::Image labels = image(ive::ImageType::u32c1, 128, 128); // as sample_ive_ccl
    auto blob = axera::UncachedBuffer::allocate(*sys_, 64U << 10U, "t_ive_ccl");
    ASSERT_TRUE(blob);
    std::ranges::fill(blob->bytes(), std::byte{0});
    const auto memory = ive::Memory::of(*blob);
    finish(ive_->ccl(src, labels, memory, ive::CclConnectivity::eight));
    EXPECT_EQ(u32_at(labels.bytes(), (12U * labels.stride() + 12U) * 4U), 1U);
    EXPECT_EQ(u32_at(labels.bytes(), (85U * labels.stride() + 85U) * 4U), 2U);
    EXPECT_EQ(u32_at(labels.bytes(), 0), 0U);
    const auto regions = ive::ccl_regions(labels, ive::CclConnectivity::eight);
    ASSERT_TRUE(regions) << regions.error();
    ASSERT_EQ(regions->size(), 2U);
    EXPECT_EQ((*regions)[0].left, 10U);
    EXPECT_EQ((*regions)[0].right, 17U);
    EXPECT_EQ((*regions)[1].top, 80U);
    EXPECT_EQ((*regions)[1].bottom, 91U);
    std::vector<std::uint32_t> areas;
    for (const auto& r : *regions) {
        areas.push_back(r.area);
    }
    std::ranges::sort(areas);
    EXPECT_EQ(areas, (std::vector<std::uint32_t>{64, 144}));
}

/// Components of a binary U8C1 image by CPU flood fill: (area, left, right, top, bottom)
/// in raster order of first pixel.
std::vector<ive::CclRegion> cpu_components(const ive::Image& img, bool eight) {
    const std::uint32_t w = img.width(), h = img.height();
    std::vector<std::uint8_t> seen(std::size_t{w} * h, 0);
    std::vector<ive::CclRegion> out;
    const auto on = [&](std::uint32_t x, std::uint32_t y) {
        return std::to_integer<int>(img.bytes()[std::size_t{y} * img.stride() + x]) != 0;
    };
    for (std::uint32_t y0 = 0; y0 < h; ++y0) {
        for (std::uint32_t x0 = 0; x0 < w; ++x0) {
            if (!on(x0, y0) || seen[std::size_t{y0} * w + x0] != 0) {
                continue;
            }
            ive::CclRegion r{.area = 0, .left = static_cast<std::uint16_t>(x0), .right = static_cast<std::uint16_t>(x0),
                             .top = static_cast<std::uint16_t>(y0), .bottom = static_cast<std::uint16_t>(y0)};
            std::vector<std::pair<std::uint32_t, std::uint32_t>> stack{{x0, y0}};
            seen[std::size_t{y0} * w + x0] = 1;
            while (!stack.empty()) {
                const auto [x, y] = stack.back();
                stack.pop_back();
                ++r.area;
                r.left   = std::min(r.left, static_cast<std::uint16_t>(x));
                r.right  = std::max(r.right, static_cast<std::uint16_t>(x));
                r.top    = std::min(r.top, static_cast<std::uint16_t>(y));
                r.bottom = std::max(r.bottom, static_cast<std::uint16_t>(y));
                for (int dy = -1; dy <= 1; ++dy) {
                    for (int dx = -1; dx <= 1; ++dx) {
                        if ((dx == 0 && dy == 0) || (!eight && dx != 0 && dy != 0)) {
                            continue;
                        }
                        const auto nx = static_cast<std::int64_t>(x) + dx, ny = static_cast<std::int64_t>(y) + dy;
                        if (nx < 0 || ny < 0 || nx >= w || ny >= h) {
                            continue;
                        }
                        const auto ux = static_cast<std::uint32_t>(nx), uy = static_cast<std::uint32_t>(ny);
                        if (on(ux, uy) && seen[std::size_t{uy} * w + ux] == 0) {
                            seen[std::size_t{uy} * w + ux] = 1;
                            stack.emplace_back(ux, uy);
                        }
                    }
                }
            }
            out.push_back(r);
        }
    }
    return out;
}

TEST_F(Ive, CclJoinsTheLabelsTheEngineLeavesSplit) {
    // A disc and a U: both have runs that begin left of the run above them,
    // which the engine labels separately (measured: 5 labels for the disc
    // with 8-connectivity, 18 with 4). A rectangle with an odd top row too.
    ive::Image src = image(ive::ImageType::u8c1, 160, 128);
    for (std::uint32_t y = 0; y < 128; ++y) {
        for (std::uint32_t x = 0; x < 160; ++x) {
            const bool disc = std::hypot(x - 40.0, y - 60.0) < 28.0;
            const bool left_arm  = x >= 90 && x < 100 && y >= 20 && y < 100;
            const bool right_arm = x >= 130 && x < 140 && y >= 20 && y < 100;
            const bool base      = x >= 90 && x < 140 && y >= 90 && y < 100;
            // Odd top row: the SDK's blob reports its bottom as the true value + 1024.
            const bool odd_top   = x >= 72 && x < 85 && y >= 101 && y < 122;
            if (disc || left_arm || right_arm || base || odd_top) {
                src.bytes()[std::size_t{y} * src.stride() + x] = std::byte{255};
            }
        }
    }
    for (const ive::CclConnectivity mode : {ive::CclConnectivity::eight, ive::CclConnectivity::four}) {
        const ive::Image labels = image(ive::ImageType::u32c1, 160, 128);
        auto blob = axera::UncachedBuffer::allocate(*sys_, 64U << 10U, "t_ive_ccl_split");
        ASSERT_TRUE(blob);
        std::ranges::fill(blob->bytes(), std::byte{0});
        finish(ive_->ccl(src, labels, ive::Memory::of(*blob), mode));
        std::uint32_t max_label = 0;
        for (std::uint32_t y = 0; y < 128; ++y) {
            for (std::uint32_t x = 0; x < 160; ++x) {
                max_label = std::max(max_label, u32_at(labels.bytes(), (std::size_t{y} * labels.stride() + x) * 4U));
            }
        }
        const bool eight = mode == ive::CclConnectivity::eight;
        EXPECT_GT(max_label, 2U) << "the engine still splits the shapes (else this test proves nothing)";
        const auto regions = ive::ccl_regions(labels, mode);
        ASSERT_TRUE(regions) << regions.error();
        const auto expected = cpu_components(src, eight);
        ASSERT_EQ(expected.size(), 3U);
        ASSERT_EQ(regions->size(), expected.size()) << (eight ? "8" : "4") << "-connectivity";
        for (std::size_t i = 0; i < expected.size(); ++i) {
            EXPECT_EQ((*regions)[i].area, expected[i].area) << i;
            EXPECT_EQ((*regions)[i].left, expected[i].left) << i;
            EXPECT_EQ((*regions)[i].right, expected[i].right) << i;
            EXPECT_EQ((*regions)[i].top, expected[i].top) << i;
            EXPECT_EQ((*regions)[i].bottom, expected[i].bottom) << i;
        }
    }
}

TEST_F(Ive, IntegralOfOnes) {
    const ive::Image ones = filled(1);
    const ive::Image sum  = image(ive::ImageType::u32c1);
    finish(ive_->integral(ones, sum, ive::IntegOutput::sum));
    const auto value = [&](std::uint32_t x, std::uint32_t y) {
        return u32_at(sum.bytes(), (std::size_t{y} * sum.stride() + x) * 4U);
    };
    EXPECT_EQ(value(9, 9), 100U);
}

TEST_F(Ive, CscOnFramesThroughAnEngine) {
    const auto nv12_layout = *axera::ImageLayout::create(axera::PixelFormat::yuv420_semiplanar, 128, 64);
    const auto rgb_layout  = *axera::ImageLayout::create(axera::PixelFormat::rgb888, 128, 64);
    auto src_buf           = axera::UncachedBuffer::allocate(*sys_, nv12_layout.total_bytes(), "t_ive_csc_src");
    auto dst_buf           = axera::UncachedBuffer::allocate(*sys_, rgb_layout.total_bytes(), "t_ive_csc_dst");
    ASSERT_TRUE(src_buf && dst_buf);
    std::ranges::fill(src_buf->bytes(), std::byte{128});
    std::ranges::fill(dst_buf->bytes(), std::byte{0});
    const auto src = axera::Frame::in_buffer(*sys_, *src_buf, nv12_layout);
    auto dst       = axera::Frame::in_buffer(*sys_, *dst_buf, rgb_layout);
    ASSERT_TRUE(src && dst);
    const auto ok = ive_->csc(*src, *dst, ive::Engine::vpp);
    ASSERT_TRUE(ok) << ok.error();
    EXPECT_NEAR(std::to_integer<int>(dst_buf->bytes()[3 * 200]), 128, 12);
}

// --- Element-typed access for the wider image types ---------------------------------------

template <typename T>
T elem(const ive::Image& img, std::uint32_t x, std::uint32_t y) {
    std::array<std::byte, sizeof(T)> raw{};
    std::ranges::copy(img.bytes().subspan((std::size_t{y} * img.stride() + x) * sizeof(T), sizeof(T)), raw.begin());
    return std::bit_cast<T>(raw);
}

template <typename T>
void fill_elems(const ive::Image& img, T value) {
    const auto raw = std::bit_cast<std::array<std::byte, sizeof(T)>>(value);
    for (std::size_t i = 0; i + sizeof(T) <= img.bytes().size(); i += sizeof(T)) {
        std::ranges::copy(raw, img.bytes().subspan(i, sizeof(T)).begin());
    }
}

void set_u8(const ive::Image& img, std::uint32_t x, std::uint32_t y, std::uint8_t v) {
    img.bytes()[std::size_t{y} * img.stride() + x] = std::byte{v};
}

/// A 255 square on 0, [x0, x0 + n) x [y0, y0 + n).
void square(const ive::Image& img, std::uint32_t x0, std::uint32_t y0, std::uint32_t n) {
    for (std::uint32_t y = y0; y < y0 + n; ++y) {
        for (std::uint32_t x = x0; x < x0 + n; ++x) {
            set_u8(img, x, y, 255);
        }
    }
}

TEST_F(Ive, MseSquaresTheDifference) {
    const ive::Image a   = filled(10);
    const ive::Image b   = filled(4);
    const ive::Image out = image(ive::ImageType::u16c1); // as sample_ive_dual_pics_calc
    finish(ive_->mse(a, b, out, 1.0));
    EXPECT_EQ(elem<std::uint16_t>(out, 7, 7), 36U);
    finish(ive_->mse(a, b, out, 0.5));
    EXPECT_EQ(elem<std::uint16_t>(out, 7, 7), 18U);
    finish(ive_->mse(a, b, out, 4096.0));
    EXPECT_EQ(elem<std::uint16_t>(out, 7, 7), 65535U) << "saturates";
    EXPECT_FALSE(ive_->mse(a, b, out, 8192.0)) << "gain outside [0, 8192)";
}

TEST_F(Ive, CannyFindsTheSquaresOutline) {
    ive::Image src = image();
    square(src, 40, 30, 32);
    ive::Kernel sx{};
    sx[11] = -1.0;
    sx[13] = 1.0;
    ive::Kernel sy{};
    sy[7]  = -1.0;
    sy[17] = 1.0;
    const ive::Image gx = image(ive::ImageType::u16c1);
    const ive::Image gy = image(ive::ImageType::u16c1);
    finish(ive_->sobel(src, gx, sx));
    finish(ive_->sobel(src, gy, sy));
    const ive::Image mag = image(ive::ImageType::u16c1);
    const ive::Image ang = image(ive::ImageType::u8c1);
    finish(ive_->magnitude_angle(gx, gy, mag, ang));
    const ive::Image hys = image();
    finish(ive_->canny_hysteresis(ang, mag, hys, 100, 200));
    const ive::Image edges = image();
    finish(ive_->canny_edge(hys, edges, 128));
    for (const std::uint32_t x : {39U, 40U, 71U, 72U}) {
        EXPECT_EQ(at(edges, x, 46), 128) << "vertical side at x = " << x;
    }
    for (const std::uint32_t y : {29U, 30U, 61U, 62U}) {
        EXPECT_EQ(at(edges, 56, y), 128) << "horizontal side at y = " << y;
    }
    EXPECT_EQ(at(edges, 56, 46), 0) << "flat interior";
    EXPECT_EQ(at(edges, 10, 80), 0) << "flat background";
    EXPECT_EQ(at(hys, 10, 80), 1) << "the hysteresis map marks flat pixels 1";
}

TEST_F(Ive, FilterAppliesTheKernel) {
    ive::Image src = image();
    for (std::uint32_t y = 0; y < kH; ++y) {
        for (std::uint32_t x = 0; x < kW; ++x) {
            set_u8(src, x, y, static_cast<std::uint8_t>(x));
        }
    }
    const auto run = [&](double centre, std::uint32_t x) {
        ive::Kernel k{};
        k[12] = centre;
        const ive::Image out = image();
        finish(ive_->filter(src, out, k));
        return at(out, x, 40);
    };
    EXPECT_EQ(run(1.0, 60), 60) << "identity";
    EXPECT_EQ(run(2.0, 60), 120) << "gain";
    EXPECT_EQ(run(48.0, 3), 144) << "coefficients up to 64 are representable";
    ive::Kernel box{};
    box.fill(1.0 / 25.0);
    const ive::Image avg = image();
    finish(ive_->filter(src, avg, box));
    EXPECT_NEAR(at(avg, 60, 40), 60, 1) << "a box blur keeps a linear ramp";
    ive::Kernel too_big{};
    too_big[0] = 64.0;
    EXPECT_FALSE(ive_->filter(src, avg, too_big));
}

TEST_F(Ive, SobelMeasuresTheGradient) {
    ive::Image src = image();
    for (std::uint32_t y = 0; y < kH; ++y) {
        for (std::uint32_t x = 0; x < kW; ++x) {
            set_u8(src, x, y, static_cast<std::uint8_t>(x));
        }
    }
    ive::Kernel central{};
    central[11] = -1.0; // row 2, columns 1 and 3
    central[13] = 1.0;
    const ive::Image out = image(ive::ImageType::u16c1); // as sample_ive_sobel
    finish(ive_->sobel(src, out, central));
    EXPECT_EQ(elem<std::int16_t>(out, 60, 40), 2) << "x + 1 - (x - 1)";
    central[11] = 1.0;
    central[13] = -1.0;
    finish(ive_->sobel(src, out, central));
    EXPECT_EQ(elem<std::int16_t>(out, 60, 40), -2) << "the gradient is signed";
}

TEST_F(Ive, MagnitudeAndAngleOfAGradient) {
    // As sample_ive_mag_ang: U16C1 gradients and magnitude, U8C1 angle.
    const ive::Image gx  = image(ive::ImageType::u16c1);
    const ive::Image gy  = image(ive::ImageType::u16c1);
    fill_elems<std::uint16_t>(gx, 30);
    fill_elems<std::uint16_t>(gy, 40);
    const ive::Image mag = image(ive::ImageType::u16c1);
    const ive::Image ang = image(ive::ImageType::u8c1);
    finish(ive_->magnitude_angle(gx, gy, mag, ang));
    EXPECT_EQ(elem<std::uint16_t>(mag, 20, 20), 70U) << "|30| + |40|";
    fill_elems<std::int16_t>(gx, -30);
    finish(ive_->magnitude_angle(gx, gy, mag, ang));
    EXPECT_EQ(elem<std::uint16_t>(mag, 20, 20), 70U) << "signed input";
    // A purely horizontal gradient points elsewhere.
    fill_elems<std::uint16_t>(gx, 30);
    fill_elems<std::uint16_t>(gy, 0);
    const ive::Image ang0 = image(ive::ImageType::u8c1);
    finish(ive_->magnitude_angle(gx, gy, mag, ang0));
    EXPECT_NE(at(ang, 20, 20), at(ang0, 20, 20));
}

TEST_F(Ive, GmmLearnsTheBackgroundAndFlagsNewObjects) {
    // sample_ive_gmm: U8C1 model of 48 B per pixel; its gmm.json parameters.
    auto model_buf = axera::UncachedBuffer::allocate(*sys_, kW * kH * 48U, "t_ive_gmm");
    ASSERT_TRUE(model_buf);
    std::ranges::fill(model_buf->bytes(), std::byte{0});
    const auto model = ive::Memory::of(*model_buf);
    const ive::GmmParams params{.initial_variance = 22723 / 16.0, .min_variance = 238382 / 16.0,
                                .initial_weight = 124 / 1024.0, .learn_rate = 113 / 128.0,
                                .background_ratio = 83 / 128.0, .variance_threshold = 221 / 16.0, .threshold = 166};
    const ive::Image scene = filled(60);
    const ive::Image fg    = image();
    const ive::Image bg    = image();
    for (int i = 0; i < 10; ++i) {
        finish(ive_->gmm(scene, fg, bg, model, params));
    }
    EXPECT_EQ(at(fg, 50, 50), 0) << "a static scene is background";
    EXPECT_NEAR(at(bg, 50, 50), 60, 2);
    ive::Image moved = filled(60);
    square(moved, 40, 30, 16);
    finish(ive_->gmm(moved, fg, bg, model, params));
    EXPECT_NE(at(fg, 47, 37), 0) << "the new square is foreground";
    EXPECT_EQ(at(fg, 100, 80), 0) << "the rest stays background";
    // The background image holds background pixels only: 0 under the new object.
    EXPECT_EQ(at(bg, 47, 37), 0);
    EXPECT_NEAR(at(bg, 100, 80), 60, 2);
}

TEST_F(Ive, Gmm2LearnsTheBackgroundAndFlagsNewObjects) {
    auto model_buf = axera::UncachedBuffer::allocate(*sys_, kW * kH * 48U, "t_ive_gmm2");
    ASSERT_TRUE(model_buf);
    std::ranges::fill(model_buf->bytes(), std::byte{0});
    const auto model = ive::Memory::of(*model_buf);
    // sample_ive gmm2.json
    const ive::Gmm2Params params{.initial_variance = 202820 / 16.0, .min_variance = 110515 / 16.0,
                                 .max_variance = 197086 / 16.0, .learn_rate = 114 / 128.0,
                                 .background_ratio = 124 / 128.0, .variance_threshold = 84 / 16.0,
                                 .variance_threshold_check = 243 / 16.0, .ct = 31 / 128.0, .threshold = 199};
    const ive::Image scene = filled(60);
    const ive::Image fg    = image();
    const ive::Image bg    = image();
    for (int i = 0; i < 10; ++i) {
        finish(ive_->gmm2(scene, fg, bg, model, params));
    }
    EXPECT_EQ(at(fg, 50, 50), 0) << "a static scene is background";
    ive::Image moved = filled(60);
    square(moved, 40, 30, 16);
    finish(ive_->gmm2(moved, fg, bg, model, params));
    EXPECT_NE(at(fg, 47, 37), 0) << "the new square is foreground";
    EXPECT_EQ(at(fg, 100, 80), 0);
}

TEST_F(Ive, NarrowingScalesAndBiases) {
    const ive::Image u16 = image(ive::ImageType::u16c1);
    fill_elems<std::uint16_t>(u16, 200);
    const ive::Image out = image();
    finish(ive_->narrow(u16, out, {.mode = ive::Narrowing::u16_to_u8, .gain = 0.5, .bias = 0}));
    EXPECT_EQ(at(out, 9, 9), 100);
    const ive::Image s16 = image(ive::ImageType::s16c1);
    fill_elems<std::int16_t>(s16, -60);
    finish(ive_->narrow(s16, out, {.mode = ive::Narrowing::s16_to_u8_abs, .gain = 0.5, .bias = 0}));
    EXPECT_EQ(at(out, 9, 9), 30);
    finish(ive_->narrow(s16, out, {.mode = ive::Narrowing::s16_to_u8_bias, .gain = 0.5, .bias = 50}));
    EXPECT_EQ(at(out, 9, 9), 20) << "-30 + 50";
    EXPECT_FALSE(ive_->narrow(s16, out, {.mode = ive::Narrowing::s16_to_s8, .gain = 1.0, .bias = 0}))
        << "gain 1.0 is outside S1Q14";
}

TEST_F(Ive, EqualizationStretchesTheRange) {
    ive::Image src = filled(10);
    std::ranges::fill(src.bytes().first(src.stride() * (kH / 2)), std::byte{20}); // top half 20
    auto table_buf = axera::UncachedBuffer::allocate(*sys_, 256 * 4, "t_ive_eq");
    ASSERT_TRUE(table_buf);
    std::ranges::fill(table_buf->bytes(), std::byte{0});
    // One u32 per grey level (as sample_ive_hist reads it back): cdf * coefficient.
    const auto map = [&](std::size_t level) { return u32_at(std::as_const(*table_buf).bytes(), level * 4U); };
    finish(ive_->equalize_histogram(src, ive::Memory::of(*table_buf), 255.0 / (kW * kH)));
    EXPECT_EQ(map(9), 0U) << "no pixels below 10";
    EXPECT_NEAR(map(10), 128, 1) << "half the pixels at or below 10";
    EXPECT_NEAR(map(20), 255, 1) << "all pixels at or below 20";
    EXPECT_NEAR(map(200), 255, 1);
    finish(ive_->equalize_histogram(src, ive::Memory::of(*table_buf), 128 / 1048576.0)); // sample hist.json
    EXPECT_EQ(map(20), 2U) << "12288 pixels * 128 / 2^20, rounded";
    EXPECT_FALSE(ive_->equalize_histogram(src, ive::Memory::of(*table_buf), 1.0)) << "coefficient outside [0, 1)";
}

// --- Geometric operators on frames ----------------------------------------------------------

struct FrameBuf {
    axera::UncachedBuffer buffer;
    axera::Frame frame;
};

class IveFrames : public Ive {
protected:
    FrameBuf nv12(std::uint32_t w, std::uint32_t h, std::uint8_t left, std::uint8_t right) {
        const auto layout = *axera::ImageLayout::create(axera::PixelFormat::yuv420_semiplanar, w, h);
        auto buf          = axera::UncachedBuffer::allocate(*sys_, layout.total_bytes(), "t_ive_frame");
        EXPECT_TRUE(buf) << buf.error();
        const auto stride = layout.stride();
        for (std::size_t y = 0; y < h; ++y) {
            for (std::size_t x = 0; x < w; ++x) {
                buf->bytes()[y * stride + x] = std::byte{x < w / 2 ? left : right};
            }
        }
        std::ranges::fill(buf->bytes().subspan(std::size_t{stride} * h), std::byte{128});
        auto frame = axera::Frame::in_buffer(*sys_, *buf, layout);
        EXPECT_TRUE(frame) << frame.error();
        return {*buf, *frame};
    }

    static int luma(const FrameBuf& f, std::size_t x, std::size_t y) {
        return std::to_integer<int>(f.buffer.bytes()[y * f.frame.planes()[0].stride + x]);
    }
};

TEST_F(IveFrames, CropCutsEveryBoxOnEveryCropEngine) {
    for (const ive::Engine engine : {ive::Engine::ive, ive::Engine::vgp, ive::Engine::vpp}) {
        const FrameBuf src = nv12(256, 128, 40, 200);
        FrameBuf a         = nv12(64, 64, 0, 0);
        FrameBuf b         = nv12(64, 64, 0, 0);
        const std::array boxes{ive::Box{0, 0, 64, 64}, ive::Box{160, 32, 64, 64}};
        std::array outs{a.frame, b.frame};
        const auto ok = ive_->crop(src.frame, boxes, outs, engine);
        ASSERT_TRUE(ok) << "engine " << static_cast<int>(engine) << ": " << ok.error();
        EXPECT_EQ(luma(a, 30, 30), 40) << static_cast<int>(engine);
        EXPECT_EQ(luma(b, 30, 30), 200) << static_cast<int>(engine);
    }
}

TEST_F(IveFrames, FrameOperatorsHonourAWiderStride) {
    // Unlike the engine operators on `Image`, the frame operators read the
    // frame's own stride: a 256x128 NV12 frame laid out at stride 384.
    const auto layout = *axera::ImageLayout::with_stride(axera::PixelFormat::yuv420_semiplanar, 256, 128, 384);
    auto buf          = axera::UncachedBuffer::allocate(*sys_, layout.total_bytes(), "t_ive_frame_pad");
    std::ranges::fill(buf->bytes(), std::byte{0xEE});
    for (std::size_t y = 0; y < 128; ++y) {
        for (std::size_t x = 0; x < 256; ++x) {
            buf->bytes()[y * 384 + x] = std::byte{x < 128 ? std::uint8_t{40} : std::uint8_t{200}};
        }
    }
    std::ranges::fill(buf->bytes().subspan(384U * 128U), std::byte{128});
    const auto src = axera::Frame::in_buffer(*sys_, *buf, layout);
    for (const ive::Engine engine : {ive::Engine::ive, ive::Engine::vgp, ive::Engine::vpp}) {
        FrameBuf a = nv12(64, 64, 0, 0);
        FrameBuf b = nv12(64, 64, 0, 0);
        const std::array boxes{ive::Box{0, 64, 64, 64}, ive::Box{160, 64, 64, 64}};
        std::array outs{a.frame, b.frame};
        const auto ok = ive_->crop(*src, boxes, outs, engine);
        ASSERT_TRUE(ok) << static_cast<int>(engine) << ": " << ok.error();
        for (const std::size_t y : {std::size_t{0}, std::size_t{30}, std::size_t{63}}) {
            EXPECT_EQ(luma(a, 30, y), 40) << "engine " << static_cast<int>(engine) << " row " << y;
            EXPECT_EQ(luma(b, 30, y), 200) << "engine " << static_cast<int>(engine) << " row " << y;
        }
    }
}

TEST_F(IveFrames, CropResizeScalesEveryBox) {
    for (const ive::Engine engine : {ive::Engine::vgp, ive::Engine::vpp}) {
        const FrameBuf src = nv12(256, 128, 40, 200);
        FrameBuf a         = nv12(32, 32, 0, 0);
        FrameBuf b         = nv12(32, 32, 0, 0);
        const std::array boxes{ive::Box{0, 0, 128, 128}, ive::Box{128, 0, 128, 128}};
        std::array outs{a.frame, b.frame};
        const auto ok = ive_->crop_resize(src.frame, boxes, outs, {}, engine);
        ASSERT_TRUE(ok) << "engine " << static_cast<int>(engine) << ": " << ok.error();
        EXPECT_NEAR(luma(a, 16, 16), 40, 3);
        EXPECT_NEAR(luma(b, 16, 16), 200, 3);
    }
}

TEST_F(IveFrames, CropResizeOnSplitPlanes) {
    const FrameBuf src = nv12(256, 128, 40, 200);
    FrameBuf a         = nv12(64, 64, 0, 0);
    std::ranges::fill(a.buffer.bytes().subspan(64U * 64U), std::byte{0});
    std::array outs{a.frame};
    const std::array boxes{ive::Box{128, 0, 128, 128}};
    const auto ok = ive_->crop_resize_split(src.frame, boxes, outs, {}, ive::Engine::vpp);
    ASSERT_TRUE(ok) << ok.error();
    EXPECT_NEAR(luma(a, 32, 32), 200, 3);
    EXPECT_NEAR(std::to_integer<int>(a.buffer.bytes()[64U * 64U + 10U]), 128, 3) << "chroma carried over";
    const FrameBuf rgb{a.buffer, *axera::Frame::in_buffer(*sys_, a.buffer,
                                                          *axera::ImageLayout::create(axera::PixelFormat::yuv400, 64, 64))};
    std::array wrong{rgb.frame};
    EXPECT_FALSE(ive_->crop_resize_split(src.frame, boxes, wrong, {}, ive::Engine::vpp)) << "NV12/NV21 only";
}

TEST_F(IveFrames, CropResizeOntoACanvas) {
    const FrameBuf src = nv12(256, 128, 40, 200);
    FrameBuf canvas    = nv12(256, 128, 90, 90);
    const std::array from{ive::Box{128, 0, 128, 128}};
    const std::array to{ive::Box{0, 0, 64, 64}};
    const auto ok = ive_->crop_resize_onto(src.frame, canvas.frame, from, to, ive::Engine::vpp);
    ASSERT_TRUE(ok) << ok.error();
    EXPECT_NEAR(luma(canvas, 32, 32), 200, 3) << "pasted";
    EXPECT_EQ(luma(canvas, 100, 100), 90) << "the rest of the canvas untouched";

    FrameBuf canvas2    = nv12(256, 128, 90, 90);
    const auto split_ok = ive_->crop_resize_onto_split(src.frame, canvas2.frame, from, to, ive::Engine::vpp);
    ASSERT_TRUE(split_ok) << split_ok.error();
    EXPECT_NEAR(luma(canvas2, 32, 32), 200, 3);
    EXPECT_EQ(luma(canvas2, 100, 100), 90);
}

// --- Matrix multiplication ------------------------------------------------------------------

template <typename T>
void put(std::span<std::byte> bytes, std::size_t index, T value) {
    std::ranges::copy(std::bit_cast<std::array<std::byte, sizeof(T)>>(value), bytes.subspan(index * sizeof(T), sizeof(T)).begin());
}

template <typename T>
T get(std::span<const std::byte> bytes, std::size_t index) {
    std::array<std::byte, sizeof(T)> raw{};
    std::ranges::copy(bytes.subspan(index * sizeof(T), sizeof(T)), raw.begin());
    return std::bit_cast<T>(raw);
}

TEST_F(Ive, MauMultipliesAndRanks) {
    // sample_ive_matmul defaults: Q 16x512 and B 1000x512 of s16, product
    // 1000x16 f32, top-32 per query as (u32 index, f32 score), ascending.
    constexpr int kQ = 16, kB = 1000, kK = 512, kTop = 32;
    auto qb = axera::UncachedBuffer::allocate(*sys_, kQ * kK * 2, "t_mau_q");
    auto bb = axera::UncachedBuffer::allocate(*sys_, kB * kK * 2, "t_mau_b");
    auto pb = axera::UncachedBuffer::allocate(*sys_, kB * kQ * 4, "t_mau_p");
    auto tb = axera::UncachedBuffer::allocate(*sys_, kQ * kTop * 8, "t_mau_t");
    ASSERT_TRUE(qb && bb && pb && tb);
    std::mt19937 rng{3};
    std::uniform_int_distribution<int> small{-8, 8};
    for (std::size_t i = 0; i < kQ * kK; ++i) {
        put<std::int16_t>(qb->bytes(), i, static_cast<std::int16_t>(small(rng)));
    }
    for (std::size_t i = 0; i < kB * kK; ++i) {
        put<std::int16_t>(bb->bytes(), i, static_cast<std::int16_t>(small(rng)));
    }
    const ive::Tensor q{ive::Memory::of(*qb), {kQ, kK}, ive::MatrixType::sint16};
    const ive::Tensor b{ive::Memory::of(*bb), {kB, kK}, ive::MatrixType::sint16};
    const ive::Tensor p{ive::Memory::of(*pb), {kB, kQ}, ive::MatrixType::float32};
    const ive::Tensor t{ive::Memory::of(*tb), {kQ, kTop}, ive::MatrixType::sint64};
    const auto npu = axera::Npu::acquire(*sys_, axera::VirtualNpu::disabled);
    ASSERT_TRUE(npu) << npu.error();
    const auto ok = ive_->mau_matmul(*npu, q, b, p, t, {.top_n = kTop, .order = ive::Order::ascending});
    ASSERT_TRUE(ok) << ok.error();

    const auto dot = [&](int bi, int qi) {
        std::int64_t s = 0;
        for (int k = 0; k < kK; ++k) {
            s += std::int64_t{get<std::int16_t>(std::as_const(*bb).bytes(), std::size_t(bi) * kK + std::size_t(k))} *
                 get<std::int16_t>(std::as_const(*qb).bytes(), std::size_t(qi) * kK + std::size_t(k));
        }
        return s;
    };
    int mismatches = 0;
    for (int bi = 0; bi < kB; bi += 37) {
        for (int qi = 0; qi < kQ; ++qi) {
            const float got = get<float>(std::as_const(*pb).bytes(), std::size_t(bi) * kQ + std::size_t(qi));
            mismatches += got == static_cast<float>(dot(bi, qi)) ? 0 : 1;
        }
    }
    EXPECT_EQ(mismatches, 0) << "product[b][q] = B[b] . Q[q]";
    // Top-N of query 0: ascending scores, each the product of its index.
    float previous = -1e30F;
    for (int n = 0; n < kTop; ++n) {
        const auto index = get<std::uint32_t>(std::as_const(*tb).bytes(), std::size_t(n) * 2);
        const float score = get<float>(std::as_const(*tb).bytes(), std::size_t(n) * 2 + 1);
        ASSERT_LT(index, static_cast<std::uint32_t>(kB));
        EXPECT_EQ(score, static_cast<float>(dot(static_cast<int>(index), 0))) << n;
        EXPECT_GE(score, previous) << n;
        previous = score;
    }
    EXPECT_FALSE(ive_->mau_matmul(*npu, q, b, std::nullopt, t, {.top_n = kTop})) << "product requested but not given";
}

TEST_F(Ive, NpuMultipliesWithTheShippedModels) {
    // sample_ive_matmul NPU defaults: Q 256x256 and B 10000x256 of s8, K 256,
    // models from /opt/data/ive/matmul/matmul_models/, product 256x10000 f32.
    const std::string dir = "/opt/data/ive/matmul/matmul_models/";
    if (!std::filesystem::is_directory(dir)) {
        GTEST_SKIP() << dir << " is not on this board";
    }
    auto npu = axera::Npu::acquire(*sys_, axera::VirtualNpu::disabled);
    ASSERT_TRUE(npu) << npu.error();
    constexpr int kQ = 256, kB = 10000, kK = 256;
    const auto mm = ive::NpuMatMul::create(*ive_, *npu, dir, ive::MatrixType::sint8, kK);
    ASSERT_TRUE(mm) << mm.error();
    auto qb = axera::UncachedBuffer::allocate(*sys_, kQ * kK, "t_npu_q");
    auto bb = axera::UncachedBuffer::allocate(*sys_, kB * kK, "t_npu_b");
    auto pb = axera::UncachedBuffer::allocate(*sys_, std::uint32_t{kQ} * kB * 4U, "t_npu_p");
    ASSERT_TRUE(qb && bb && pb);
    std::mt19937 rng{5};
    std::uniform_int_distribution<int> small{-20, 20};
    std::ranges::generate(qb->bytes(), [&] { return static_cast<std::byte>(small(rng)); });
    std::ranges::generate(bb->bytes(), [&] { return static_cast<std::byte>(small(rng)); });
    const ive::Tensor q{ive::Memory::of(*qb), {kQ, kK}, ive::MatrixType::sint8};
    const ive::Tensor b{ive::Memory::of(*bb), {kB, kK}, ive::MatrixType::sint8};
    const ive::Tensor p{ive::Memory::of(*pb), {kQ, kB}, ive::MatrixType::float32};
    const auto ok = mm->run(q, b, p);
    ASSERT_TRUE(ok) << ok.error();
    int mismatches = 0;
    for (int qi = 0; qi < kQ; qi += 17) {
        for (int bi = 0; bi < kB; bi += 331) {
            std::int64_t s = 0;
            for (int k = 0; k < kK; ++k) {
                s += std::int64_t{get<std::int8_t>(std::as_const(*qb).bytes(), std::size_t(qi) * kK + std::size_t(k))} *
                     get<std::int8_t>(std::as_const(*bb).bytes(), std::size_t(bi) * kK + std::size_t(k));
            }
            const float got = get<float>(std::as_const(*pb).bytes(), std::size_t(qi) * kB + std::size_t(bi));
            mismatches += got == static_cast<float>(s) ? 0 : 1;
        }
    }
    EXPECT_EQ(mismatches, 0) << "product[q][b] = Q[q] . B[b]";
}

// --- Strides ----------------------------------------------------------------------

/// Bytes per element of the single-plane types used here.
std::size_t element_bytes(ive::ImageType t) {
    if (t == ive::ImageType::u16c1 || t == ive::ImageType::s16c1) {
        return 2;
    }
    if (t == ive::ImageType::u32c1 || t == ive::ImageType::s32c1) {
        return 4;
    }
    return 1;
}

/// Images of width 110, whose rows (U8, U16 and U32 alike) are 112 elements apart.
class IveStride : public Ive {
protected:
    static constexpr std::uint32_t kN = 110;
    static constexpr std::uint32_t kP = 112; // a wider image, whose rows are packed

    /// A width-112 copy of a width-100 image, its extra columns repeating column 99.
    ive::Image widened(const ive::Image& narrow) {
        const std::size_t e = element_bytes(narrow.type());
        ive::Image wide     = image(narrow.type(), kP, narrow.height());
        for (std::uint32_t y = 0; y < narrow.height(); ++y) {
            const auto from = narrow.bytes().subspan(std::size_t{y} * narrow.stride() * e, kN * e);
            const auto to   = wide.bytes().subspan(std::size_t{y} * wide.stride() * e, kP * e);
            std::ranges::copy(from, to.begin());
            for (std::uint32_t x = kN; x < kP; ++x) {
                std::ranges::copy(from.last(e), to.subspan(x * e, e).begin());
            }
        }
        return wide;
    }

    /// Whether the first `cols` elements of every row agree.
    static bool same_columns(const ive::Image& a, const ive::Image& b, std::uint32_t cols) {
        const std::size_t e = element_bytes(a.type());
        for (std::uint32_t y = 0; y < a.height(); ++y) {
            if (!std::ranges::equal(a.bytes().subspan(std::size_t{y} * a.stride() * e, cols * e),
                                    b.bytes().subspan(std::size_t{y} * b.stride() * e, cols * e))) {
                return false;
            }
        }
        return true;
    }

    /// A textured width-100 U8C1 image; its row padding holds 0xEE.
    ive::Image texture(std::uint32_t seed) {
        ive::Image img = image(ive::ImageType::u8c1, kN, kH);
        std::ranges::fill(img.bytes(), std::byte{0xEE});
        std::mt19937 rng{seed};
        for (std::uint32_t y = 0; y < kH; ++y) {
            for (std::uint32_t x = 0; x < kN; ++x) {
                img.bytes()[std::size_t{y} * img.stride() + x] =
                    std::byte{static_cast<std::uint8_t>((x * 3 + y * 5 + (rng() & 0x1FU)) & 0xE0U)};
            }
        }
        return img;
    }
};

TEST_F(Ive, ViewsTakeTheEnginePitch) {
    auto buf = axera::UncachedBuffer::allocate(*sys_, 112 * 10 + 16, "t_ive_view");
    ASSERT_TRUE(buf);
    const auto view = ive::Image::view(*buf, ive::ImageType::u8c1, 100, 10);
    ASSERT_TRUE(view);
    EXPECT_EQ(view->stride(), 112U);
    EXPECT_EQ(view->bytes().size(), 1120U);
    EXPECT_FALSE(ive::Image::view(*buf, ive::ImageType::u8c1, 100, 11)) << "11 rows of 112 do not fit";
    EXPECT_FALSE(ive::Image::view(*buf, ive::ImageType::u16c1, 100, 10)) << "U16 rows are 224 bytes";
    EXPECT_FALSE(ive::Image::view(*buf, ive::ImageType::u8c1, 0, 10));
    EXPECT_FALSE(ive::Image::view(*buf, ive::ImageType::u64c1, 1U << 31U, 1U << 31U));
    // 16 elements, where the engine's 16-byte walk agrees.
    EXPECT_EQ(ive::Image::pitch_of(ive::ImageType::u8c1, 100), 112U);
    EXPECT_EQ(ive::Image::pitch_of(ive::ImageType::u16c1, 105), 112U);
    EXPECT_FALSE(ive::Image::pitch_of(ive::ImageType::u16c1, 100)) << "walked at 104, refused unless 112";
    EXPECT_EQ(ive::Image::pitch_of(ive::ImageType::u32c1, 109), 112U);
    EXPECT_FALSE(ive::Image::pitch_of(ive::ImageType::u32c1, 100));
    EXPECT_EQ(ive::Image::pitch_of(ive::ImageType::u8c3_package, 32), 32U);
    EXPECT_FALSE(ive::Image::pitch_of(ive::ImageType::u8c3_package, 100));
    EXPECT_FALSE(ive::Image::allocate(*sys_, ive::ImageType::u16c1, 100, 4));
    EXPECT_EQ(image(ive::ImageType::u16c1, 105, 4).stride(), 112U);
}

TEST_F(IveStride, OperatorsWorkAtWidthsThatAreNotMultiplesOf16) {
    // Each operator runs on width-100 images (rows padded to 112, padding
    // 0xEE) and on width-112 copies of them; the first columns must agree
    // (all 100 for per-pixel operators, 96 for neighbourhood ones).
    const ive::Image a    = texture(1);
    const ive::Image b    = texture(2);
    ive::Image blobs      = image(ive::ImageType::u8c1, kN, kH);
    square(blobs, 10, 11, 20); // odd top row
    square(blobs, 50, 40, 30);
    const ive::Image gx16 = image(ive::ImageType::u16c1, kN, kH), gy16 = image(ive::ImageType::u16c1, kN, kH);
    finish(ive_->sobel(a, gx16, ive::Kernel{0, 0, 0, 0, 0, 0, -1, 0, 1, 0, 0, -2, 0, 2, 0, 0, -1, 0, 1, 0, 0, 0, 0, 0, 0}));
    finish(ive_->sobel(a, gy16, ive::Kernel{0, 0, 0, 0, 0, 0, -1, -2, -1, 0, 0, 0, 0, 0, 0, 0, 1, 2, 1, 0, 0, 0, 0, 0, 0}));
    const ive::BinaryMask square3{(0x7U << 6U) | (0x7U << 11U) | (0x7U << 16U)};
    ive::Kernel box{};
    box.fill(1.0 / 25.0);

    struct Case {
        const char* name;
        std::uint32_t columns; // compared
        std::function<std::vector<ive::Image>(bool wide)> run;
    };
    const auto in  = [&](const ive::Image& img, bool wide) { return wide ? widened(img) : img; };
    const auto out = [&](ive::ImageType t, bool wide) {
        ive::Image o = image(t, wide ? kP : kN, kH);
        std::ranges::fill(o.bytes(), std::byte{0x55});
        return o;
    };
    constexpr std::uint32_t all = kN, inner = kN - 4;
    const std::vector<Case> cases{
        {"add", all, [&](bool p) { auto o = out(ive::ImageType::u8c1, p); finish(ive_->add(in(a, p), in(b, p), o, 0.5, 0.5)); return std::vector{o}; }},
        {"sub", all, [&](bool p) { auto o = out(ive::ImageType::u8c1, p); finish(ive_->sub(in(a, p), in(b, p), o, ive::SubMode::absolute)); return std::vector{o}; }},
        {"and", all, [&](bool p) { auto o = out(ive::ImageType::u8c1, p); finish(ive_->bit_and(in(a, p), in(b, p), o)); return std::vector{o}; }},
        {"or", all, [&](bool p) { auto o = out(ive::ImageType::u8c1, p); finish(ive_->bit_or(in(a, p), in(b, p), o)); return std::vector{o}; }},
        {"xor", all, [&](bool p) { auto o = out(ive::ImageType::u8c1, p); finish(ive_->bit_xor(in(a, p), in(b, p), o)); return std::vector{o}; }},
        {"mse", all, [&](bool p) { auto o = out(ive::ImageType::u16c1, p); finish(ive_->mse(in(a, p), in(b, p), o, 1.0)); return std::vector{o}; }},
        {"threshold", all, [&](bool p) { auto o = out(ive::ImageType::u8c1, p); finish(ive_->threshold(in(a, p), o, {.mode = ive::ThreshMode::binary, .low = 100})); return std::vector{o}; }},
        {"erode", inner, [&](bool p) { auto o = out(ive::ImageType::u8c1, p); finish(ive_->erode(in(blobs, p), o, square3)); return std::vector{o}; }},
        {"dilate", inner, [&](bool p) { auto o = out(ive::ImageType::u8c1, p); finish(ive_->dilate(in(blobs, p), o, square3)); return std::vector{o}; }},
        {"filter", inner, [&](bool p) { auto o = out(ive::ImageType::u8c1, p); finish(ive_->filter(in(a, p), o, box)); return std::vector{o}; }},
        {"sobel", inner, [&](bool p) { auto o = out(ive::ImageType::u16c1, p); finish(ive_->sobel(in(a, p), o, ive::Kernel{0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, -1, 0, 1, 0})); return std::vector{o}; }},
        {"magnitude_angle", all, [&](bool p) {
             auto m = out(ive::ImageType::u16c1, p), g = out(ive::ImageType::u8c1, p);
             finish(ive_->magnitude_angle(in(gx16, p), in(gy16, p), m, g)); return std::vector{m, g}; }},
        {"canny", inner, [&](bool p) {
             auto m = out(ive::ImageType::u16c1, p), g = out(ive::ImageType::u8c1, p);
             finish(ive_->magnitude_angle(in(gx16, p), in(gy16, p), m, g));
             auto h = out(ive::ImageType::u8c1, p), e = out(ive::ImageType::u8c1, p);
             finish(ive_->canny_hysteresis(g, m, h, 100, 300));
             finish(ive_->canny_edge(h, e, 128)); return std::vector{h, e}; }},
        {"integral", all, [&](bool p) { auto o = out(ive::ImageType::u32c1, p); finish(ive_->integral(in(a, p), o, ive::IntegOutput::sum)); return std::vector{o}; }},
        {"narrow", all, [&](bool p) { auto o = out(ive::ImageType::u8c1, p); finish(ive_->narrow(in(gx16, p), o, {.mode = ive::Narrowing::u16_to_u8, .gain = 0.25, .bias = 0})); return std::vector{o}; }},
        {"ccl", inner, [&](bool p) {
             auto l = out(ive::ImageType::u32c1, p);
             auto blob = axera::UncachedBuffer::allocate(*sys_, 64U << 10U, "t_ive_stride_ccl");
             finish(ive_->ccl(in(blobs, p), l, ive::Memory::of(*blob), ive::CclConnectivity::eight)); return std::vector{l}; }},
    };
    for (const Case& c : cases) {
        const auto narrow = c.run(false);
        const auto wide   = c.run(true);
        for (std::size_t i = 0; i < narrow.size(); ++i) {
            EXPECT_TRUE(same_columns(narrow[i], wide[i], c.columns)) << c.name << " output " << i;
        }
    }
    // The histogram counts the 100 columns, not the 0xEE row padding.
    std::array<std::uint32_t, 256> cpu{};
    for (std::uint32_t y = 0; y < kH; ++y) {
        for (std::uint32_t x = 0; x < kN; ++x) {
            ++cpu.at(std::to_integer<std::size_t>(a.bytes()[std::size_t{y} * a.stride() + x]));
        }
    }
    auto hist = axera::UncachedBuffer::allocate(*sys_, 1024, "t_ive_stride_hist");
    ASSERT_TRUE(hist);
    finish(ive_->histogram(a, ive::Memory::of(*hist)));
    for (std::size_t v = 0; v < cpu.size(); ++v) {
        ASSERT_EQ(u32_at(std::as_const(*hist).bytes(), v * 4U), cpu.at(v)) << "level " << v;
    }
}

TEST_F(Ive, TaskKeepsItsImagesAlive) {
    std::optional<ive::Task> task;
    {
        const ive::Image a   = filled(1);
        const ive::Image out = image();
        auto t               = ive_->bit_or(a, a, out);
        ASSERT_TRUE(t) << t.error();
        task.emplace(*t);
    }
    const auto done = task->wait(*axera::Timeout::after(std::chrono::seconds{5}));
    ASSERT_TRUE(done) << done.error();
    EXPECT_EQ(*done, ive::Progress::finished);
}

} // namespace
