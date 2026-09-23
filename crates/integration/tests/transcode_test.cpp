// Codec round trips through linked IVPS scaling, checked against the
// continuous scene rather than against another decoded copy.

#include <axera/integration/codec.hpp>
#include <axera/integration/pipeline.hpp>
#include <axera/integration/scene.hpp>
#include <axera/ivps/group.hpp>
#include <axera/ivps/ivps.hpp>
#include <axera/sys/module.hpp>
#include <axera/sys/sys.hpp>
#include <axera/sys/timeout.hpp>
#include <axera/vdec/vdec.hpp>
#include <axera/venc/venc.hpp>

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <iostream>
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

constexpr ai::Size kStream{640, 480};
constexpr ai::Size kHalf{320, 240};
constexpr std::uint32_t kFrames = 12;

class Transcode : public ::testing::Test {
protected:
    void SetUp() override {
        auto sys = axera::Sys::acquire();
        ASSERT_TRUE(sys) << sys.error();
        sys_.emplace(*sys);
        auto enc = venc::Venc::acquire(*sys_);
        auto dec = vdec::Vdec::acquire(*sys_);
        auto ivp = ivps::Ivps::acquire(*sys_);
        ASSERT_TRUE(enc) << enc.error();
        ASSERT_TRUE(dec) << dec.error();
        ASSERT_TRUE(ivp) << ivp.error();
        venc_.emplace(*enc);
        vdec_.emplace(*dec);
        ivps_.emplace(*ivp);
    }

    std::vector<ai::Packet> encode(const ai::Scene& scene, ai::Size size, venc::VideoCodec codec, std::uint8_t qp) {
        auto packets = ai::encode_scene(*sys_, *venc_, scene, size, kFrames, ai::video_config(codec, size, ai::fixed_qp(qp, 6)));
        EXPECT_TRUE(packets) << packets.error();
        return packets ? *packets : std::vector<ai::Packet>{};
    }

    std::optional<axera::Sys> sys_;
    std::optional<venc::Venc> venc_;
    std::optional<vdec::Vdec> vdec_;
    std::optional<ivps::Ivps> ivps_;
};

TEST_F(Transcode, DecodedAndLinkScaledFramesMatchTheScene) {
    const ai::Scene scene = ai::Scene::waves(kStream);
    const auto packets    = encode(scene, kStream, venc::VideoCodec::h264(), 20);
    ASSERT_EQ(packets.size(), kFrames);

    const auto decoder = vdec::Group::create(*vdec_, ai::decoder_config(vdec::Payload::h264, kStream, 0));
    ASSERT_TRUE(decoder) << decoder.error();
    const auto scaler = ivps::Group::create(*ivps_, ai::scaler_config(kHalf, 4));
    ASSERT_TRUE(scaler) << scaler.error();
    const auto link = axera::Link::create(*sys_, decoder->channel(0)->endpoint(), scaler->endpoint());
    ASSERT_TRUE(link) << link.error();
    const auto decoding = decoder->start();
    ASSERT_TRUE(decoding) << decoding.error();

    double worst = 99.0;
    for (std::uint32_t k = 0; k < kFrames; ++k) {
        ASSERT_TRUE(decoding->send(packets[k].bytes, ai::decoder_meta(packets[k]), *Timeout::after(1s)));
        const auto got = scaler->channel(0)->receive(*Timeout::after(1s));
        ASSERT_TRUE(got) << got.error();
        ASSERT_TRUE(got->has_value()) << "no scaled frame for packet " << k;
        const axera::Frame& f = **got;
        EXPECT_EQ(f.width(), kHalf.width);
        EXPECT_EQ(f.height(), kHalf.height);
        EXPECT_EQ(f.meta().user_data, ai::frame_meta(k).user_data) << "user data crosses VENC, VDEC and the link";
        EXPECT_EQ(f.meta().pts, ai::frame_meta(k).pts) << "PTS crosses VENC, VDEC and the link";
        const auto q = ai::luma_quality(f, scene, k, 4);
        ASSERT_TRUE(q) << q.error();
        EXPECT_GT(q->psnr, 32.0) << "frame " << k;
        worst = std::min(worst, q->psnr);
    }
    std::cout << "H.264 QP 20 -> VDEC -> TDP half: worst luma PSNR vs scene " << worst << " dB\n";
}

TEST_F(Transcode, LinkedChainReencodesWhatADecoderReadsBack) {
    const ai::Scene scene = ai::Scene::waves(kStream);
    const auto source     = encode(scene, kStream, venc::VideoCodec::h264(), 20);
    ASSERT_EQ(source.size(), kFrames);

    // VDEC -> IVPS -> VENC, linked.
    const auto decoder = vdec::Group::create(*vdec_, ai::decoder_config(vdec::Payload::h264, kStream, 0));
    ASSERT_TRUE(decoder) << decoder.error();
    const auto scaler = ivps::Group::create(*ivps_, ai::scaler_config(kHalf, 0));
    ASSERT_TRUE(scaler) << scaler.error();
    auto config           = ai::video_config(venc::VideoCodec::h265(), kHalf, ai::fixed_qp(22, 6));
    config.settings.input = venc::Input::linked;
    const auto encoder    = venc::VideoChannel::create(*venc_, config);
    ASSERT_TRUE(encoder) << encoder.error();
    const auto a = axera::Link::create(*sys_, decoder->channel(0)->endpoint(), scaler->endpoint());
    const auto b = axera::Link::create(*sys_, scaler->channel(0)->endpoint(), encoder->endpoint());
    ASSERT_TRUE(a) << a.error();
    ASSERT_TRUE(b) << b.error();
    const auto encoding = encoder->start();
    ASSERT_TRUE(encoding) << encoding.error();
    const auto decoding = decoder->start();
    ASSERT_TRUE(decoding) << decoding.error();

    std::vector<ai::Packet> reencoded;
    for (std::uint32_t k = 0; k < kFrames; ++k) {
        ASSERT_TRUE(decoding->send(source[k].bytes, ai::decoder_meta(source[k]), *Timeout::after(1s)));
        const auto got = encoder->receive(*Timeout::after(1s));
        ASSERT_TRUE(got) << got.error();
        ASSERT_TRUE(got->has_value()) << "no H.265 packet for source packet " << k;
        reencoded.push_back(ai::copy_out(**got));
        EXPECT_EQ(reencoded.back().user_data, ai::frame_meta(k).user_data) << "packet " << k;
    }

    // A second decoder reads the H.265 back; it must still show the scene.
    const auto check = vdec::Group::create(*vdec_, ai::decoder_config(vdec::Payload::h265, kHalf, 4, 8));
    ASSERT_TRUE(check) << check.error();
    const auto reading = check->start();
    ASSERT_TRUE(reading) << reading.error();
    double worst = 99.0;
    for (std::uint32_t k = 0; k < kFrames; ++k) {
        ASSERT_TRUE(reading->send(reencoded[k].bytes, ai::decoder_meta(reencoded[k]), *Timeout::after(1s)));
        const auto got = check->channel(0)->receive(*Timeout::after(1s));
        ASSERT_TRUE(got) << got.error();
        ASSERT_TRUE(got->has_value() && (*got)->frame()) << "no picture for H.265 packet " << k;
        const axera::Frame& f = *(*got)->frame();
        EXPECT_EQ(f.meta().user_data, ai::frame_meta(k).user_data);
        const auto q = ai::luma_quality(f, scene, k, 4);
        ASSERT_TRUE(q) << q.error();
        EXPECT_GT(q->psnr, 30.0) << "frame " << k;
        worst = std::min(worst, q->psnr);
    }
    std::cout << "H.264 -> VDEC -> TDP -> H.265 -> VDEC: worst luma PSNR vs scene " << worst << " dB\n";
}

} // namespace
