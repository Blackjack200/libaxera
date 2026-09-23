// Values that outlive the module that produced them, used by another module:
// a decoded picture after its decoder is gone, a scaled frame after its IVPS
// group is gone, an encoded packet after its encoder is gone.

#include <axera/integration/codec.hpp>
#include <axera/integration/pipeline.hpp>
#include <axera/integration/scene.hpp>
#include <axera/ivps/group.hpp>
#include <axera/ivps/ivps.hpp>
#include <axera/sys/cmm.hpp>
#include <axera/sys/sys.hpp>
#include <axera/sys/timeout.hpp>
#include <axera/vdec/vdec.hpp>
#include <axera/venc/venc.hpp>

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>

#include <gtest/gtest.h>

namespace {

using namespace std::chrono_literals;
namespace ai   = axera::integration;
namespace ivps = axera::ivps;
namespace vdec = axera::vdec;
namespace venc = axera::venc;
using axera::Timeout;

constexpr ai::Size kSize{640, 480};

class Lifetime : public ::testing::Test {
protected:
    void SetUp() override {
        auto sys = axera::Sys::acquire();
        ASSERT_TRUE(sys) << sys.error();
        sys_.emplace(*sys);
    }

    std::optional<axera::Sys> sys_;
};

TEST_F(Lifetime, DecodedPictureOutlivesItsDecoderAndFeedsIvpsAndVenc) {
    const ai::Scene scene = ai::Scene::waves(kSize);
    std::optional<axera::Frame> picture;
    {
        auto enc = venc::Venc::acquire(*sys_);
        auto dec = vdec::Vdec::acquire(*sys_);
        ASSERT_TRUE(enc && dec);
        const auto packets = ai::encode_scene(*sys_, *enc, scene, kSize, 1,
                                              ai::video_config(venc::VideoCodec::h264(), kSize, ai::fixed_qp(20)));
        ASSERT_TRUE(packets) << packets.error();
        const auto group = vdec::Group::create(*dec, ai::decoder_config(vdec::Payload::h264, kSize, 2, 4));
        ASSERT_TRUE(group) << group.error();
        const auto decoding = group->start();
        ASSERT_TRUE(decoding);
        ASSERT_TRUE(decoding->send((*packets)[0].bytes, ai::decoder_meta((*packets)[0]), *Timeout::after(1s)));
        const auto got = group->channel(0)->receive(*Timeout::after(1s));
        ASSERT_TRUE(got && got->has_value() && (*got)->frame());
        picture = *(*got)->frame();
    } // decoder group, VDEC and VENC handles all dropped; the picture's lease keeps its buffer

    const auto q = ai::luma_quality(*picture, scene, 0);
    ASSERT_TRUE(q) << q.error();
    EXPECT_GT(q->psnr, 38.0) << "the lent picture is intact after its decoder is gone";

    // IVPS scales it, then a fresh encoder takes it.
    auto ivp = ivps::Ivps::acquire(*sys_);
    ASSERT_TRUE(ivp) << ivp.error();
    auto small = ai::nv12_frame(*sys_, {320, 240}, "e2e_life_small", ai::frame_meta(0));
    ASSERT_TRUE(small) << small.error();
    ASSERT_TRUE(ivp->tdp().crop_resize(*picture, *small, ivps::AspectRatio::stretch()));
    const auto scaled_q = ai::luma_quality(*small, scene, 0, 2);
    ASSERT_TRUE(scaled_q);
    EXPECT_GT(scaled_q->psnr, 32.0);

    auto enc = venc::Venc::acquire(*sys_);
    ASSERT_TRUE(enc);
    auto out = axera::UncachedBuffer::allocate(*sys_, 512U << 10U, "e2e_life_jpeg");
    ASSERT_TRUE(out);
    const auto jpeg = enc->encode_jpeg(*picture, *out, {.qfactor = 90});
    ASSERT_TRUE(jpeg) << jpeg.error();
    EXPECT_GT(jpeg->size(), 1000U);
}

TEST_F(Lifetime, ScaledFrameOutlivesItsGroupThroughJpegAndBack) {
    const ai::Scene scene = ai::Scene::waves({1280, 720});
    std::optional<axera::Frame> scaled;
    {
        auto ivp = ivps::Ivps::acquire(*sys_);
        ASSERT_TRUE(ivp);
        const auto group = ivps::Group::create(*ivp, ai::scaler_config(kSize, 2, 3));
        ASSERT_TRUE(group) << group.error();
        const auto camera = ai::painted(*sys_, scene, 7, {1280, 720}, "e2e_life_camera");
        ASSERT_TRUE(camera) << camera.error();
        ASSERT_TRUE(group->send(*camera, *Timeout::after(1s)));
        const auto got = group->channel(0)->receive(*Timeout::after(1s));
        ASSERT_TRUE(got && got->has_value());
        scaled = **got;
    } // IVPS group and module handle gone

    auto enc = venc::Venc::acquire(*sys_);
    auto dec = vdec::Vdec::acquire(*sys_);
    ASSERT_TRUE(enc && dec);
    auto jpeg_memory = axera::UncachedBuffer::allocate(*sys_, 512U << 10U, "e2e_life_jpeg");
    ASSERT_TRUE(jpeg_memory);
    const auto jpeg = enc->encode_jpeg(*scaled, *jpeg_memory, {.qfactor = 95});
    ASSERT_TRUE(jpeg) << jpeg.error();
    const auto size = vdec::jpeg_size(jpeg->bytes());
    ASSERT_TRUE(size);
    EXPECT_EQ(size->width, kSize.width);
    auto decoded_memory = axera::UncachedBuffer::allocate(*sys_, vdec::jpeg_output_bytes(*size), "e2e_life_decoded");
    ASSERT_TRUE(decoded_memory);
    const auto decoded = dec->decode_jpeg(*jpeg, *decoded_memory);
    ASSERT_TRUE(decoded) << decoded.error();
    const auto q = ai::luma_quality(*decoded, scene, 7, 2);
    ASSERT_TRUE(q) << q.error();
    EXPECT_GT(q->psnr, 32.0) << "IVPS frame -> JPEG -> decoded still shows the scene";
}

TEST_F(Lifetime, EncodedPacketOutlivesItsEncoderAndDecodesInPlace) {
    const ai::Scene scene = ai::Scene::waves(kSize);
    std::optional<venc::Stream> packet;
    {
        auto enc = venc::Venc::acquire(*sys_);
        ASSERT_TRUE(enc);
        const auto channel = venc::VideoChannel::create(
            *enc, ai::video_config(venc::VideoCodec::h264(), kSize, ai::fixed_qp(20)));
        ASSERT_TRUE(channel) << channel.error();
        const auto encoding = channel->start();
        ASSERT_TRUE(encoding);
        const auto frame = ai::painted(*sys_, scene, 2, kSize, "e2e_life_frame");
        ASSERT_TRUE(frame);
        ASSERT_TRUE(encoding->send(*frame, *Timeout::after(1s)));
        const auto got = channel->receive(*Timeout::after(2s));
        ASSERT_TRUE(got && got->has_value());
        packet = **got;
    } // channel and VENC handle gone; the packet still borrows the encoder's stream buffer

    auto dec = vdec::Vdec::acquire(*sys_);
    ASSERT_TRUE(dec);
    const auto group = vdec::Group::create(*dec, ai::decoder_config(vdec::Payload::h264, kSize, 2, 4));
    ASSERT_TRUE(group) << group.error();
    const auto decoding = group->start();
    ASSERT_TRUE(decoding);
    // Straight from the borrowed stream buffer, no copy.
    ASSERT_TRUE(decoding->send(packet->bytes(), {.pts = packet->pts(), .user_data = packet->user_data()},
                               *Timeout::after(1s)));
    const auto got = group->channel(0)->receive(*Timeout::after(1s));
    ASSERT_TRUE(got && got->has_value() && (*got)->frame());
    const axera::Frame& f = *(*got)->frame();
    EXPECT_EQ(f.meta().user_data, ai::frame_meta(2).user_data);
    const auto q = ai::luma_quality(f, scene, 2);
    ASSERT_TRUE(q) << q.error();
    EXPECT_GT(q->psnr, 38.0);
}

} // namespace
