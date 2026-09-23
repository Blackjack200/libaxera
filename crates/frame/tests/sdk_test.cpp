// The frame <-> AX_VIDEO_FRAME_T boundary sibling crates build on.

#include <axera/frame/format.hpp>
#include <axera/frame/frame.hpp>
#include <axera/frame/sdk.hpp>
#include <axera/sys/cmm.hpp>
#include <axera/sys/sys.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <set>
#include <span>
#include <string>
#include <string_view>
#include <utility>

#include <gtest/gtest.h>

#include <ax_global_type.h>

namespace {

using axera::Caching;
using axera::Frame;
using axera::ImageLayout;
using axera::PixelFormat;
using axera::Sys;
namespace sdk = axera::sdk;

constexpr std::array kEveryFormat{
    PixelFormat::yuv400,
    PixelFormat::yuv420_planar,
    PixelFormat::yuv420_planar_vu,
    PixelFormat::yuv420_semiplanar,
    PixelFormat::yuv420_semiplanar_vu,
    PixelFormat::yuv422_planar,
    PixelFormat::yuv422_planar_vu,
    PixelFormat::yuv422_semiplanar,
    PixelFormat::yuv422_semiplanar_vu,
    PixelFormat::yuv422_interleaved_yuvy,
    PixelFormat::yuv422_interleaved_yuyv,
    PixelFormat::yuv422_interleaved_uyvy,
    PixelFormat::yuv422_interleaved_vyuy,
    PixelFormat::yuv422_interleaved_yvyu,
    PixelFormat::yuv444_planar,
    PixelFormat::yuv444_planar_vu,
    PixelFormat::yuv444_semiplanar,
    PixelFormat::yuv444_semiplanar_vu,
    PixelFormat::yuv444_packed,
    PixelFormat::yuv400_10bit,
    PixelFormat::yuv420_planar_10bit_uv_packed_4y5b,
    PixelFormat::yuv420_planar_10bit_i010,
    PixelFormat::yuv420_semiplanar_10bit_p101010,
    PixelFormat::yuv420_semiplanar_10bit_p010,
    PixelFormat::yuv420_semiplanar_10bit_p016,
    PixelFormat::yuv420_semiplanar_10bit_i016,
    PixelFormat::yuv420_semiplanar_10bit_12p16b,
    PixelFormat::yuv444_packed_10bit_p010,
    PixelFormat::yuv444_packed_10bit_p101010,
    PixelFormat::yuv422_semiplanar_10bit_p101010,
    PixelFormat::yuv422_semiplanar_10bit_p010,
    PixelFormat::bayer_raw_8bpp,
    PixelFormat::bayer_raw_10bpp,
    PixelFormat::bayer_raw_12bpp,
    PixelFormat::bayer_raw_14bpp,
    PixelFormat::bayer_raw_16bpp,
    PixelFormat::bayer_raw_10bpp_packed,
    PixelFormat::bayer_raw_12bpp_packed,
    PixelFormat::bayer_raw_14bpp_packed,
    PixelFormat::rgb565,
    PixelFormat::rgb888,
    PixelFormat::krgb444,
    PixelFormat::krgb555,
    PixelFormat::krgb888,
    PixelFormat::bgr888,
    PixelFormat::bgr565,
    PixelFormat::argb4444,
    PixelFormat::argb1555,
    PixelFormat::argb8888,
    PixelFormat::argb8565,
    PixelFormat::rgba8888,
    PixelFormat::rgba5551,
    PixelFormat::rgba4444,
    PixelFormat::rgba5658,
    PixelFormat::abgr4444,
    PixelFormat::abgr1555,
    PixelFormat::abgr8888,
    PixelFormat::abgr8565,
    PixelFormat::bgra8888,
    PixelFormat::bgra5551,
    PixelFormat::bgra4444,
    PixelFormat::bgra5658,
    PixelFormat::bitmap,
};

// --- Formats (host-independent) ---------------------------------------------------------

TEST(Formats, EverySdkCodeRoundTrips) {
    for (const PixelFormat f : kEveryFormat) {
        const auto back = sdk::from_sdk(sdk::to_sdk(f));
        ASSERT_TRUE(back) << axera::to_string(f);
        EXPECT_EQ(*back, f) << axera::to_string(f);
    }
}

TEST(Formats, CodesTheEnumDoesNotNameAreAbsent) {
    std::set<int> known;
    for (const PixelFormat f : kEveryFormat) {
        known.insert(static_cast<int>(f));
    }
    for (int code = 0; code < 0x100; ++code) {
        const auto f = sdk::from_sdk(static_cast<AX_IMG_FORMAT_E>(code));
        EXPECT_EQ(f.has_value(), known.contains(code)) << "code 0x" << std::hex << code;
    }
}

TEST(Formats, NamesAreDistinct) {
    std::set<std::string_view> names;
    for (const PixelFormat f : kEveryFormat) {
        const std::string_view name = axera::to_string(f);
        EXPECT_FALSE(name.empty());
        EXPECT_TRUE(names.insert(name).second) << "duplicate name " << name;
    }
}

TEST(Formats, ExactlyTheFormatsWithAPlaneTableCanBeLaidOut) {
    for (const PixelFormat f : kEveryFormat) {
        const auto table  = axera::planes_of(f);
        const auto layout = ImageLayout::create(f, 64, 64);
        ASSERT_EQ(table.has_value(), layout.has_value()) << axera::to_string(f);
        if (table) {
            EXPECT_EQ(table->size(), layout->planes().size()) << axera::to_string(f);
            // Planes are packed back to back and add up to the total.
            std::uint32_t end = 0;
            for (const auto& p : layout->planes()) {
                EXPECT_EQ(p.offset, end) << axera::to_string(f);
                end += p.bytes;
            }
            EXPECT_EQ(end, layout->total_bytes()) << axera::to_string(f);
        }
    }
}

// --- Frames across the boundary -----------------------------------------------------------

class FrameSdk : public ::testing::Test {
protected:
    void SetUp() override {
        auto sys = Sys::acquire();
        ASSERT_TRUE(sys) << sys.error();
        sys_.emplace(*sys);
    }

    /// An NV12 frame over a fresh uncached buffer, with every annotation set.
    std::pair<Frame, axera::UncachedBuffer> frame(std::uint32_t width, std::uint32_t height) {
        const auto layout = ImageLayout::create(PixelFormat::yuv420_semiplanar, width, height);
        auto buffer       = axera::UncachedBuffer::allocate(*sys_, layout->total_bytes(), "t_frame_sdk");
        EXPECT_TRUE(buffer) << buffer.error();
        const axera::FrameMeta meta{
            .pts           = axera::PtsClock::time_point{std::chrono::microseconds{123456789}},
            .sequence      = 42,
            .user_data     = 0xFEEDFACECAFEBEEFULL,
            .crop          = axera::Rect{.x = 8, .y = 4, .width = 32, .height = 16},
            .dynamic_range = axera::DynamicRange::hdr10,
            .color_gamut   = axera::ColorGamut::bt2020,
            .compression   = *axera::Compression::lossy(4),
        };
        auto f = Frame::in_buffer(*sys_, *buffer, *layout, meta);
        EXPECT_TRUE(f) << f.error();
        return {*f, *buffer};
    }

    std::optional<Sys> sys_;
};

TEST_F(FrameSdk, SdkViewCarriesGeometryAddressesAndAnnotations) {
    const auto [f, buffer] = frame(64, 48);
    const AX_VIDEO_FRAME_T v = sdk::to_sdk(f);
    EXPECT_EQ(v.u32Width, 64U);
    EXPECT_EQ(v.u32Height, 48U);
    EXPECT_EQ(v.enImgFormat, AX_FORMAT_YUV420_SEMIPLANAR);
    const std::span strides{v.u32PicStride};
    const std::span phys{v.u64PhyAddr};
    const std::span vir{v.u64VirAddr};
    EXPECT_EQ(strides[0], 64U);
    EXPECT_EQ(strides[1], 64U);
    EXPECT_EQ(phys[0], std::to_underlying(buffer.phys()));
    EXPECT_EQ(phys[1], std::to_underlying(buffer.phys()) + (64U * 48U));
    EXPECT_EQ(phys[2], 0U);
    // Virtual addresses follow the physical layout inside the CPU mapping.
    EXPECT_EQ(vir[0], reinterpret_cast<std::uintptr_t>(buffer.bytes().data()));
    EXPECT_EQ(vir[1] - vir[0], phys[1] - phys[0]);
    EXPECT_EQ(v.u64PTS, 123456789U);
    EXPECT_EQ(v.u64SeqNum, 42U);
    EXPECT_EQ(v.u64UserData, 0xFEEDFACECAFEBEEFULL);
    EXPECT_EQ(v.s16CropX, 8);
    EXPECT_EQ(v.s16CropY, 4);
    EXPECT_EQ(v.s16CropWidth, 32);
    EXPECT_EQ(v.s16CropHeight, 16);
    EXPECT_EQ(v.stDynamicRange, AX_DYNAMIC_RANGE_HDR10);
    EXPECT_EQ(v.stColorGamut, AX_COLOR_GAMUT_BT2020);
    EXPECT_EQ(v.stCompressInfo.enCompressMode, AX_COMPRESS_MODE_LOSSY);
    EXPECT_EQ(v.stCompressInfo.u32CompressLevel, 4U);
}

TEST_F(FrameSdk, AdoptingTheSdkViewGivesTheSameFrame) {
    const auto [f, buffer] = frame(64, 48);
    const auto back        = sdk::adopt(*sys_, sdk::to_sdk(f), std::make_shared<int>(0));
    ASSERT_TRUE(back) << back.error();
    EXPECT_EQ(back->format(), f.format());
    EXPECT_EQ(back->width(), f.width());
    EXPECT_EQ(back->height(), f.height());
    ASSERT_EQ(back->planes().size(), f.planes().size());
    for (std::size_t i = 0; i < f.planes().size(); ++i) {
        EXPECT_EQ(back->planes()[i], f.planes()[i]) << "plane " << i;
    }
    EXPECT_EQ(back->meta(), f.meta());
}

TEST_F(FrameSdk, AdoptedFrameMapsThePixelsItDescribes) {
    auto [f, buffer] = frame(64, 48);
    std::ranges::fill(buffer.bytes().first(64U * 48U), std::byte{0x31});
    std::ranges::fill(buffer.bytes().subspan(64U * 48U), std::byte{0x72});
    const auto adopted = sdk::adopt(*sys_, sdk::to_sdk(f), std::make_shared<int>(0));
    ASSERT_TRUE(adopted) << adopted.error();
    // An adopted frame has no CPU mapping of its own; mapping it reaches the same memory.
    const auto planes = adopted->map_planes<Caching::uncached>();
    ASSERT_TRUE(planes) << planes.error();
    ASSERT_EQ(planes->size(), 2U);
    EXPECT_TRUE(std::ranges::all_of((*planes)[0].bytes(), [](std::byte b) { return b == std::byte{0x31}; }));
    EXPECT_TRUE(std::ranges::all_of((*planes)[1].bytes(), [](std::byte b) { return b == std::byte{0x72}; }));
}

TEST_F(FrameSdk, OwnerIsReleasedWithTheLastCopyAndMapping) {
    const auto [f, buffer] = frame(32, 32);
    auto owner             = std::make_shared<int>(7);
    const std::weak_ptr<int> watch{owner};
    std::optional<axera::UncachedBuffer> mapping;
    {
        auto adopted = sdk::adopt(*sys_, sdk::to_sdk(f), std::move(owner));
        ASSERT_TRUE(adopted) << adopted.error();
        const Frame copy = *adopted;
        auto planes      = copy.map_planes<Caching::uncached>();
        ASSERT_TRUE(planes) << planes.error();
        mapping.emplace(planes->front());
    }
    EXPECT_FALSE(watch.expired()) << "a live mapping must keep the lent frame un-returned";
    mapping.reset();
    EXPECT_TRUE(watch.expired());
}

TEST_F(FrameSdk, ModuleAndEndOfStreamRoundTripThroughFrameInfo) {
    const auto [f, buffer] = frame(32, 32);
    AX_VIDEO_FRAME_INFO_T info{};
    info.stVFrame     = sdk::to_sdk(f);
    info.enModId      = AX_ID_VDEC;
    info.bEndOfStream = AX_TRUE;
    const auto adopted = sdk::adopt(*sys_, info, std::make_shared<int>(0));
    ASSERT_TRUE(adopted) << adopted.error();
    const AX_VIDEO_FRAME_INFO_T again = sdk::to_sdk_info(*adopted);
    EXPECT_EQ(again.enModId, AX_ID_VDEC);
    EXPECT_EQ(again.bEndOfStream, AX_TRUE);
    EXPECT_EQ(again.stVFrame.u64SeqNum, 42U);
}

TEST_F(FrameSdk, AdoptRejectsWhatNoFrameCanHold) {
    const auto [f, buffer] = frame(32, 32);
    AX_VIDEO_FRAME_T v     = sdk::to_sdk(f);

    AX_VIDEO_FRAME_T bad_format = v;
    bad_format.enImgFormat      = static_cast<AX_IMG_FORMAT_E>(0x05);
    EXPECT_FALSE(sdk::adopt(*sys_, bad_format, nullptr));

    AX_VIDEO_FRAME_T bad_range = v;
    bad_range.stDynamicRange   = AX_DYNAMIC_RANGE_BUTT;
    EXPECT_FALSE(sdk::adopt(*sys_, bad_range, nullptr));

    AX_VIDEO_FRAME_T bad_level              = v;
    bad_level.stCompressInfo.u32CompressLevel = axera::Compression::max_lossy_level + 1;
    EXPECT_FALSE(sdk::adopt(*sys_, bad_level, nullptr));

    // No crop (width or height 0) is a legal absence, not an error.
    AX_VIDEO_FRAME_T uncropped = v;
    uncropped.s16CropWidth     = 0;
    const auto adopted         = sdk::adopt(*sys_, uncropped, nullptr);
    ASSERT_TRUE(adopted) << adopted.error();
    EXPECT_FALSE(adopted->meta().crop.has_value());
}

TEST_F(FrameSdk, PoolFramesNameTheirBlockToTheSdk) {
    const auto layout = ImageLayout::create(PixelFormat::yuv420_semiplanar, 64, 64);
    const auto pool   = axera::UserPool<Caching::uncached>::create(
        *sys_, {.block_size = layout->total_bytes(), .block_count = 1}, "t_frame_sdk");
    ASSERT_TRUE(pool) << pool.error();
    const auto block = pool->acquire();
    ASSERT_TRUE(block && block->has_value());
    const auto f = Frame::in_block(*sys_, **block, *layout);
    ASSERT_TRUE(f) << f.error();
    const AX_VIDEO_FRAME_T v = sdk::to_sdk(*f);
    EXPECT_EQ(std::span{v.u32BlkId}[0], (*block)->sdk_handle());
    // A frame over a plain CMM buffer has no block to name.
    const auto [plain, buffer]   = frame(32, 32);
    const AX_VIDEO_FRAME_T bare = sdk::to_sdk(plain);
    EXPECT_EQ(std::span{bare.u32BlkId}[0], 0U); // AX_INVALID_BLOCKID
}

TEST_F(FrameSdk, PlaneStridesTheSdkLeavesZeroFollowTheFirst) {
    // Modules often fill only the first stride; the rest follow the plane table.
    const auto layout = ImageLayout::create(PixelFormat::yuv420_planar, 64, 32);
    auto buffer       = axera::UncachedBuffer::allocate(*sys_, layout->total_bytes(), "t_frame_sdk");
    ASSERT_TRUE(buffer);
    const auto f = Frame::in_buffer(*sys_, *buffer, *layout);
    ASSERT_TRUE(f);
    AX_VIDEO_FRAME_T v = sdk::to_sdk(*f);
    std::span{v.u32PicStride}[1] = 0;
    std::span{v.u32PicStride}[2] = 0;
    const auto adopted           = sdk::adopt(*sys_, v, nullptr);
    ASSERT_TRUE(adopted) << adopted.error();
    ASSERT_EQ(adopted->planes().size(), 3U);
    EXPECT_EQ(adopted->planes()[1].stride, 32U);
    EXPECT_EQ(adopted->planes()[2].stride, 32U);
    EXPECT_EQ(adopted->planes()[1].rows, 16U);
    EXPECT_EQ(adopted->planes()[1].bytes, 32U * 16U);
}

} // namespace
