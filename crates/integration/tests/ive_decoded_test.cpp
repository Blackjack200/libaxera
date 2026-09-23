// VDEC -> IVPS -> IVE: IVE operators on decoded, link-scaled frames, checked
// pixel for pixel against the CPU and against the scene's geometry.

#include <axera/integration/blobs.hpp>
#include <axera/integration/codec.hpp>
#include <axera/integration/pipeline.hpp>
#include <axera/integration/scene.hpp>
#include <axera/ive/ive.hpp>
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
#include <vector>

#include <gtest/gtest.h>

namespace {

using namespace std::chrono_literals;
namespace ai   = axera::integration;
namespace ive  = axera::ive;
namespace ivps = axera::ivps;
namespace vdec = axera::vdec;
namespace venc = axera::venc;
using axera::Timeout;

constexpr ai::Size kStream{640, 480};
constexpr ai::Size kAnalysis{320, 240};
constexpr std::uint32_t kFrames   = 8;
constexpr std::uint8_t kThreshold = 150;

void finish(const std::expected<ive::Task, std::string>& task) {
    ASSERT_TRUE(task) << task.error();
    const auto done = task->wait(*Timeout::after(2s));
    ASSERT_TRUE(done) << done.error();
    ASSERT_EQ(*done, ive::Progress::finished);
}

TEST(IveDecoded, ThresholdAndComponentsOfLinkScaledFramesMatchCpuAndScene) {
    const auto sys = axera::Sys::acquire();
    ASSERT_TRUE(sys) << sys.error();
    const auto enc = venc::Venc::acquire(*sys);
    const auto dec = vdec::Vdec::acquire(*sys);
    const auto ivp = ivps::Ivps::acquire(*sys);
    const auto eng = ive::Ive::acquire(*sys);
    ASSERT_TRUE(enc && dec && ivp && eng);

    const ai::Scene scene = ai::Scene::squares(kStream);
    const auto packets    = ai::encode_scene(*sys, *enc, scene, kStream, kFrames,
                                             ai::video_config(venc::VideoCodec::h264(), kStream, ai::fixed_qp(22)));
    ASSERT_TRUE(packets) << packets.error();
    const auto decoder = vdec::Group::create(*dec, ai::decoder_config(vdec::Payload::h264, kStream, 0));
    const auto scaler  = ivps::Group::create(*ivp, ai::scaler_config(kAnalysis, 2));
    ASSERT_TRUE(decoder && scaler);
    const auto link = axera::Link::create(*sys, decoder->channel(0)->endpoint(), scaler->endpoint());
    ASSERT_TRUE(link) << link.error();
    const auto decoding = decoder->start();
    ASSERT_TRUE(decoding);

    const auto binary = ive::Image::allocate(*sys, ive::ImageType::u8c1, kAnalysis.width, kAnalysis.height);
    const auto labels = ive::Image::allocate(*sys, ive::ImageType::u32c1, kAnalysis.width, kAnalysis.height);
    auto blob_memory  = axera::UncachedBuffer::allocate(*sys, 64U << 10U, "e2e_ivedec_blob");
    ASSERT_TRUE(binary && labels && blob_memory);
    const auto blob = ive::Memory::of(*blob_memory);

    std::size_t split_components = 0;
    for (std::uint32_t k = 0; k < kFrames; ++k) {
        ASSERT_TRUE(decoding->send((*packets)[k].bytes, ai::decoder_meta((*packets)[k]), *Timeout::after(1s)));
        const auto got = scaler->channel(0)->receive(*Timeout::after(1s));
        ASSERT_TRUE(got && got->has_value());
        const axera::Frame& frame = **got;
        const auto planes         = frame.map_planes<axera::Caching::uncached>();
        ASSERT_TRUE(planes);
        // IVE threshold/CCL address rows at the image width whatever the
        // stride says (measured on AX650), so the scaler packs its rows.
        ASSERT_EQ((*planes)[0].size(), std::size_t{kAnalysis.width} * kAnalysis.height);
        ASSERT_EQ(ive::Image::pitch_of(ive::ImageType::u8c1, frame.width()), frame.planes()[0].stride);
        const auto luma = ive::Image::view((*planes)[0], ive::ImageType::u8c1, frame.width(), frame.height());
        ASSERT_TRUE(luma);

        finish(eng->threshold(*luma, *binary, {.mode = ive::ThreshMode::binary, .low = kThreshold}));
        std::size_t wrong = 0;
        for (std::uint32_t y = 0; y < kAnalysis.height; ++y) {
            for (std::uint32_t x = 0; x < kAnalysis.width; ++x) {
                const bool above = std::to_integer<int>(luma->bytes()[std::size_t{y} * luma->stride() + x]) > kThreshold;
                const bool set   = binary->bytes()[std::size_t{y} * binary->stride() + x] != std::byte{0};
                wrong += above != set ? 1 : 0;
            }
        }
        EXPECT_EQ(wrong, 0U) << "IVE threshold differs from the CPU on frame " << k;

        std::ranges::fill(blob.bytes(), std::byte{0});
        finish(eng->ccl(*binary, *labels, blob, ive::CclConnectivity::eight));
        const auto found = ai::components(*binary, *labels);
        ASSERT_GE(found.size(), 2U);
        // The two largest components are the squares, where the scene puts them.
        const auto truth = scene.squares_at(k);
        for (std::size_t i = 0; i < 2; ++i) {
            const ai::Component& c = found[i];
            const bool placed = std::ranges::any_of(truth, [&](const ai::Box& b) {
                return ai::matches(c, b.x, b.y, b.width, b.height, 0.5);
            });
            EXPECT_TRUE(placed) << "frame " << k << " component " << i << " at x " << c.left << ".." << c.right
                                << " y " << c.top << ".." << c.bottom;
            EXPECT_EQ(c.ive_labels.count(0U), 0U) << "IVE left set pixels unlabelled";
            // Measured SDK behaviour, not asserted: CCL sometimes gives one
            // 8-connected component several labels.
            split_components += c.ive_labels.size() > 1 ? 1 : 0;
        }
    }
    std::cout << split_components << " of " << 2 * kFrames
              << " square components carried more than one IVE label\n";
}

} // namespace
