#include <axera/frame/format.hpp>
#include <axera/frame/frame.hpp>
#include <axera/frame/sdk.hpp>
#include <axera/sys/cmm.hpp>
#include <axera/sys/sys.hpp>

#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <utility>

#include <gtest/gtest.h>

namespace {

using axera::Frame;
using axera::ImageLayout;
using axera::PixelFormat;
using axera::Sys;

class SdkStride : public ::testing::Test {
protected:
    void SetUp() override {
        auto sys = Sys::acquire();
        ASSERT_TRUE(sys) << sys.error();
        sys_.emplace(*sys);
    }

    /// A frame of `format` in fresh CMM, its SDK form, and that form adopted back.
    struct RoundTrip {
        Frame original;
        AX_VIDEO_FRAME_T sdk;
        Frame adopted;
    };

    std::optional<RoundTrip> round_trip(PixelFormat format, std::uint32_t width, std::uint32_t height) {
        const auto layout = ImageLayout::create(format, width, height);
        EXPECT_TRUE(layout);
        const auto buffer = axera::UncachedBuffer::allocate(*sys_, layout->total_bytes(), "t_frame_sdk");
        EXPECT_TRUE(buffer) << buffer.error();
        auto frame = Frame::in_buffer(*sys_, *buffer, *layout);
        EXPECT_TRUE(frame) << frame.error();
        if (!layout || !buffer || !frame) {
            return std::nullopt;
        }
        const AX_VIDEO_FRAME_T sdk = axera::sdk::to_sdk(*frame);
        auto adopted = axera::sdk::adopt(*sys_, sdk, std::make_shared<const int>(0));
        EXPECT_TRUE(adopted) << adopted.error();
        if (!adopted) {
            return std::nullopt;
        }
        return RoundTrip{.original = *frame, .sdk = sdk, .adopted = *adopted};
    }

    std::optional<Sys> sys_;
};

// The SDK's u32PicStride is a byte pitch (measured: engines write RGB888 rows
// at exactly that many bytes); libaxera's strides are pixels.
TEST_F(SdkStride, PackedRgbStrideIsHandedOverInBytes) {
    const auto rt = round_trip(PixelFormat::rgb888, 320, 180);
    ASSERT_TRUE(rt);
    EXPECT_EQ(rt->original.planes()[0].stride, 320U);
    EXPECT_EQ(std::span{rt->sdk.u32PicStride}[0], 960U);
}

TEST_F(SdkStride, AdoptingBytesGivesBackPixelsAndTheTrueSize) {
    const auto rt = round_trip(PixelFormat::rgb888, 320, 180);
    ASSERT_TRUE(rt);
    ASSERT_EQ(rt->adopted.planes().size(), 1U);
    EXPECT_EQ(rt->adopted.planes()[0].stride, 320U);
    EXPECT_EQ(rt->adopted.planes()[0].bytes, 320U * 180U * 3U);
}

TEST_F(SdkStride, SixteenBitPlanesDoubleTheirPitch) {
    const auto rt = round_trip(PixelFormat::yuv420_semiplanar_10bit_p010, 64, 32);
    ASSERT_TRUE(rt);
    const std::span strides{rt->sdk.u32PicStride};
    EXPECT_EQ(strides[0], 128U);
    EXPECT_EQ(strides[1], 128U);
    ASSERT_EQ(rt->adopted.planes().size(), 2U);
    EXPECT_EQ(rt->adopted.planes()[0].stride, rt->original.planes()[0].stride);
    EXPECT_EQ(rt->adopted.planes()[1].stride, rt->original.planes()[1].stride);
    EXPECT_EQ(rt->adopted.planes()[1].bytes, rt->original.planes()[1].bytes);
}

TEST_F(SdkStride, EightBitPlanesAreUnchanged) {
    const auto rt = round_trip(PixelFormat::yuv420_semiplanar, 640, 360);
    ASSERT_TRUE(rt);
    const std::span strides{rt->sdk.u32PicStride};
    EXPECT_EQ(strides[0], 640U);
    EXPECT_EQ(strides[1], 640U);
    for (std::size_t i = 0; i < 2; ++i) {
        EXPECT_EQ(rt->adopted.planes()[i].stride, rt->original.planes()[i].stride) << i;
        EXPECT_EQ(rt->adopted.planes()[i].bytes, rt->original.planes()[i].bytes) << i;
    }
}

} // namespace
