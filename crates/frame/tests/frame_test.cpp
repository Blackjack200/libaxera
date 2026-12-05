#include <axera/frame/format.hpp>
#include <axera/frame/frame.hpp>
#include <axera/pool/pool.hpp>
#include <axera/sys/cmm.hpp>
#include <axera/sys/sys.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <type_traits>
#include <utility>

#include <gtest/gtest.h>

namespace {

using axera::Caching;
using axera::Frame;
using axera::ImageLayout;
using axera::PixelFormat;
using axera::StrideAlignment;
using axera::Sys;

static_assert(!std::is_default_constructible_v<ImageLayout>);
static_assert(!std::is_default_constructible_v<Frame>);
static_assert(!axera::Compression::lossy(11).has_value());
static_assert(axera::Compression::lossy(10).has_value());

// --- Layout arithmetic (host-independent) -------------------------------------------

TEST(Layout, Nv12) {
    const auto l = ImageLayout::create(PixelFormat::yuv420_semiplanar, 1920, 1080, StrideAlignment::x16);
    ASSERT_TRUE(l);
    EXPECT_EQ(l->stride(), 1920U);
    ASSERT_EQ(l->planes().size(), 2U);
    EXPECT_EQ(l->planes()[0], (axera::PlaneLayout{1920, 1080, 1920U * 1080U, 0}));
    EXPECT_EQ(l->planes()[1], (axera::PlaneLayout{1920, 540, 1920U * 540U, 1920U * 1080U}));
    EXPECT_EQ(l->total_bytes(), 1920U * 1080U * 3U / 2U);
}

TEST(Layout, StrideAlignmentRoundsUp) {
    const auto l = ImageLayout::create(PixelFormat::yuv420_semiplanar, 1000, 100, StrideAlignment::x128);
    ASSERT_TRUE(l);
    EXPECT_EQ(l->stride(), 1024U);
}

TEST(Layout, I420ChromaIsQuarter) {
    const auto l = ImageLayout::create(PixelFormat::yuv420_planar, 640, 480);
    ASSERT_TRUE(l);
    ASSERT_EQ(l->planes().size(), 3U);
    EXPECT_EQ(l->planes()[1].stride, 320U);
    EXPECT_EQ(l->planes()[1].rows, 240U);
    EXPECT_EQ(l->planes()[2].offset, 640U * 480U + 320U * 240U);
    EXPECT_EQ(l->total_bytes(), 640U * 480U * 3U / 2U);
}

TEST(Layout, OddHeightRoundsChromaUp) {
    const auto l = ImageLayout::create(PixelFormat::yuv420_semiplanar, 64, 33);
    ASSERT_TRUE(l);
    EXPECT_EQ(l->planes()[1].rows, 17U);
}

TEST(Layout, PackedFormatsUseBitsPerPixel) {
    EXPECT_EQ(ImageLayout::create(PixelFormat::rgb888, 64, 10)->total_bytes(), 64U * 10U * 3U);
    EXPECT_EQ(ImageLayout::create(PixelFormat::argb8888, 64, 10)->total_bytes(), 64U * 10U * 4U);
    EXPECT_EQ(ImageLayout::create(PixelFormat::yuv422_interleaved_yuyv, 64, 10)->total_bytes(), 64U * 10U * 2U);
    EXPECT_EQ(ImageLayout::create(PixelFormat::yuv420_semiplanar_10bit_p010, 64, 10)->total_bytes(), 64U * 10U * 3U);
    EXPECT_EQ(ImageLayout::create(PixelFormat::bayer_raw_10bpp_packed, 64, 10)->total_bytes(), 64U * 10U * 10U / 8U);
}

TEST(Layout, RejectsWhatCannotBeLaidOut) {
    EXPECT_FALSE(ImageLayout::create(PixelFormat::bitmap, 64, 64));          // storage undocumented
    EXPECT_FALSE(ImageLayout::create(PixelFormat::bayer_raw_12bpp, 64, 64)); // idem
    EXPECT_FALSE(ImageLayout::create(PixelFormat::yuv420_semiplanar, 0, 64));
    EXPECT_FALSE(ImageLayout::with_stride(PixelFormat::yuv420_semiplanar, 64, 64, 32)); // stride < width
    EXPECT_FALSE(ImageLayout::with_stride(PixelFormat::yuv420_planar, 63, 64, 63));     // chroma stride fractional
    EXPECT_FALSE(ImageLayout::create(PixelFormat::argb8888, 65536, 65536));             // > 4 GiB
}

TEST(Layout, RejectsOverflowingDimensions) {
    EXPECT_FALSE(ImageLayout::create(PixelFormat::argb8888, 1U << 30U, 1U << 31U));
    EXPECT_FALSE(ImageLayout::with_stride(PixelFormat::yuv420_semiplanar, 1, UINT32_MAX, 1));
}

// --- Frames on the board ---------------------------------------------------------------

class Frames : public ::testing::Test {
protected:
    void SetUp() override {
        auto sys = Sys::acquire();
        ASSERT_TRUE(sys) << sys.error();
        sys_.emplace(*sys);
    }
    std::optional<Sys> sys_;
};

TEST_F(Frames, InBufferPlacesPlanesPhysically) {
    const auto layout = *ImageLayout::create(PixelFormat::yuv420_semiplanar, 320, 240);
    const auto buffer = axera::UncachedBuffer::allocate(*sys_, layout.total_bytes(), "t_frame");
    ASSERT_TRUE(buffer) << buffer.error();
    const auto frame = Frame::in_buffer(*sys_, *buffer, layout, {.pts = axera::PtsClock::time_point{std::chrono::microseconds{42}}});
    ASSERT_TRUE(frame) << frame.error();
    EXPECT_EQ(frame->width(), 320U);
    ASSERT_EQ(frame->planes().size(), 2U);
    EXPECT_EQ(frame->planes()[0].phys, buffer->phys());
    EXPECT_EQ(std::to_underlying(frame->planes()[1].phys), std::to_underlying(buffer->phys()) + 320U * 240U);
    EXPECT_EQ(frame->meta().pts.time_since_epoch().count(), 42);
}

TEST_F(Frames, TooSmallMemoryIsAnError) {
    const auto layout = *ImageLayout::create(PixelFormat::yuv420_semiplanar, 320, 240);
    const auto buffer = axera::UncachedBuffer::allocate(*sys_, 1024, "t_frame_small");
    ASSERT_TRUE(buffer) << buffer.error();
    EXPECT_FALSE(Frame::in_buffer(*sys_, *buffer, layout));
}

TEST_F(Frames, MappedPlanesAliasTheBuffer) {
    const auto layout = *ImageLayout::create(PixelFormat::yuv420_semiplanar, 64, 64);
    auto buffer       = axera::UncachedBuffer::allocate(*sys_, layout.total_bytes(), "t_frame_map");
    ASSERT_TRUE(buffer) << buffer.error();
    std::ranges::fill(buffer->bytes(), std::byte{0x10});
    const auto frame = Frame::in_buffer(*sys_, *buffer, layout);
    ASSERT_TRUE(frame);

    auto same = frame->map_planes<Caching::uncached>();
    ASSERT_TRUE(same) << same.error();
    ASSERT_EQ(same->size(), 2U);
    EXPECT_EQ((*same)[0].bytes().data(), buffer->bytes().data()); // no new mapping
    std::ranges::fill((*same)[1].bytes(), std::byte{0x80});
    EXPECT_EQ(buffer->bytes()[64U * 64U], std::byte{0x80});

    auto cached = frame->map_planes<Caching::cached>(); // a new mapping of the same memory
    ASSERT_TRUE(cached) << cached.error();
    ASSERT_TRUE((*cached)[1].invalidate());
    EXPECT_EQ((*cached)[1].bytes().front(), std::byte{0x80});
}

TEST_F(Frames, PoolFramesHoldTheirBlock) {
    const auto layout = *ImageLayout::create(PixelFormat::yuv420_semiplanar, 320, 240);
    const auto pool   = axera::UserPool<Caching::uncached>::create(
        *sys_, {.block_size = layout.total_bytes(), .block_count = 1}, "t_frame_pool");
    ASSERT_TRUE(pool) << pool.error();
    {
        const auto frame = Frame::allocate(*sys_, *pool, layout);
        ASSERT_TRUE(frame && frame->has_value());
        const auto second = Frame::allocate(*sys_, *pool, layout);
        ASSERT_TRUE(second) << second.error();
        EXPECT_FALSE(second->has_value()) << "the only block is held by the first frame";
    }
    const auto again = Frame::allocate(*sys_, *pool, layout);
    ASSERT_TRUE(again && again->has_value());

    const auto too_big = Frame::allocate(*sys_, *pool, *ImageLayout::create(PixelFormat::rgb888, 640, 480));
    EXPECT_FALSE(too_big) << "a frame larger than the pool's blocks is an error, not absence";
}

TEST_F(Frames, CommonPoolFramesComeFromTheBestFitAndHoldTheirBlock) {
    const auto small = *ImageLayout::create(PixelFormat::yuv420_semiplanar, 320, 240);
    const auto large = *ImageLayout::create(PixelFormat::yuv420_semiplanar, 1280, 720);
    const std::array floorplan{
        axera::PoolSpec{.block_size = small.total_bytes(), .block_count = 1},
        axera::PoolSpec{.block_size = large.total_bytes(), .block_count = 1},
    };
    const auto pools = axera::CommonPools<Caching::cached>::create(*sys_, floorplan);
    ASSERT_TRUE(pools) << pools.error();
    {
        const auto a = Frame::allocate(*sys_, *pools, small);
        ASSERT_TRUE(a && a->has_value());
        const auto b = Frame::allocate(*sys_, *pools, large);
        ASSERT_TRUE(b && b->has_value()) << "the large pool is still free";
        const auto c = Frame::allocate(*sys_, *pools, small);
        ASSERT_TRUE(c) << c.error();
        EXPECT_FALSE(c->has_value()) << "both blocks are held";
        // A cached frame's own mapping is reused, not remapped.
        const auto planes = (*a)->map_planes<Caching::cached>();
        ASSERT_TRUE(planes) << planes.error();
        const auto again = (*a)->map_planes<Caching::cached>();
        ASSERT_TRUE(again) << again.error();
        EXPECT_EQ((*planes)[0].bytes().data(), (*again)[0].bytes().data());
    }
    const auto after = Frame::allocate(*sys_, *pools, large);
    ASSERT_TRUE(after && after->has_value()) << "dropping the frames returned their blocks";
}

TEST_F(Frames, InBlockUsesTheBlockMemory) {
    const auto layout = *ImageLayout::create(PixelFormat::yuv400, 128, 64);
    const auto pool   = axera::UserPool<Caching::uncached>::create(
        *sys_, {.block_size = layout.total_bytes() + 4096, .block_count = 1}, "t_frame_blk");
    ASSERT_TRUE(pool) << pool.error();
    const auto block = pool->acquire();
    ASSERT_TRUE(block && block->has_value());
    const auto frame = Frame::in_block(*sys_, **block, layout);
    ASSERT_TRUE(frame) << frame.error();
    EXPECT_EQ(frame->planes()[0].phys, (*block)->data().phys());
    EXPECT_EQ(frame->planes()[0].bytes, 128U * 64U);
}

static_assert(axera::rgb(0x12, 0x34, 0x56) == axera::Rgb{0x123456});

TEST_F(Frames, WithMetaSharesPixels) {
    const auto layout = *ImageLayout::create(PixelFormat::yuv400, 64, 64);
    const auto buffer = axera::UncachedBuffer::allocate(*sys_, layout.total_bytes(), "t_frame_meta");
    ASSERT_TRUE(buffer);
    const auto frame = Frame::in_buffer(*sys_, *buffer, layout);
    ASSERT_TRUE(frame);
    const Frame tagged = frame->with_meta({.sequence = 7, .user_data = 9});
    EXPECT_EQ(tagged.meta().sequence, 7U);
    EXPECT_EQ(tagged.planes()[0].phys, frame->planes()[0].phys);
    EXPECT_EQ(frame->meta().sequence, 0U);
}

} // namespace
