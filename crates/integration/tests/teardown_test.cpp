// A linked VDEC -> IVPS -> VENC graph torn down in every order, with frames
// in flight: no order may leave a binding, crash, or leak memory.

#include <axera/integration/codec.hpp>
#include <axera/integration/pipeline.hpp>
#include <axera/integration/scene.hpp>
#include <axera/integration/support.hpp>
#include <axera/ivps/group.hpp>
#include <axera/ivps/ivps.hpp>
#include <axera/sys/module.hpp>
#include <axera/sys/sys.hpp>
#include <axera/sys/timeout.hpp>
#include <axera/vdec/vdec.hpp>
#include <axera/venc/venc.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <optional>
#include <string>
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

/// The five handles of the graph, each droppable on its own.
struct Graph {
    std::optional<vdec::Group> decoder;
    std::optional<ivps::Group> scaler;
    std::optional<venc::VideoChannel> encoder;
    std::optional<axera::Link> decoded_to_scaler;
    std::optional<axera::Link> scaled_to_encoder;
    // Kept apart from the handles: dropping a handle must not need them.
    std::optional<vdec::Decoding> decoding;
    std::optional<venc::Encoding> encoding;

    void drop(std::size_t which) {
        switch (which) {
        case 0: decoding.reset(); decoder.reset(); break;
        case 1: scaler.reset(); break;
        case 2: encoding.reset(); encoder.reset(); break;
        case 3: decoded_to_scaler.reset(); break;
        default: scaled_to_encoder.reset(); break;
        }
    }
};

constexpr std::array<const char*, 5> kNames{"decoder", "scaler", "encoder", "link A", "link B"};

class Teardown : public ::testing::Test {
protected:
    void SetUp() override {
        auto sys = axera::Sys::acquire();
        ASSERT_TRUE(sys) << sys.error();
        sys_.emplace(*sys);
        auto enc = venc::Venc::acquire(*sys_);
        auto dec = vdec::Vdec::acquire(*sys_);
        auto ivp = ivps::Ivps::acquire(*sys_);
        ASSERT_TRUE(enc && dec && ivp);
        venc_.emplace(*enc);
        vdec_.emplace(*dec);
        ivps_.emplace(*ivp);
        auto packets = ai::encode_scene(*sys_, *venc_, ai::Scene::waves(kStream), kStream, 2,
                                        ai::video_config(venc::VideoCodec::h264(), kStream, ai::fixed_qp(26)));
        ASSERT_TRUE(packets) << packets.error();
        packets_ = *packets;
    }

    /// The graph, started, with both packets sent and nothing received.
    std::optional<Graph> build() {
        Graph g;
        auto decoder = vdec::Group::create(*vdec_, ai::decoder_config(vdec::Payload::h264, kStream, 0));
        auto scaler  = ivps::Group::create(*ivps_, ai::scaler_config(kHalf, 0));
        auto config  = ai::video_config(venc::VideoCodec::h264(), kHalf, ai::fixed_qp(30));
        config.settings.input = venc::Input::linked;
        auto encoder = venc::VideoChannel::create(*venc_, config);
        EXPECT_TRUE(decoder) << decoder.error();
        EXPECT_TRUE(scaler) << scaler.error();
        EXPECT_TRUE(encoder) << encoder.error();
        if (!decoder || !scaler || !encoder) {
            return std::nullopt;
        }
        auto a = axera::Link::create(*sys_, decoder->channel(0)->endpoint(), scaler->endpoint());
        auto b = axera::Link::create(*sys_, scaler->channel(0)->endpoint(), encoder->endpoint());
        EXPECT_TRUE(a) << a.error();
        EXPECT_TRUE(b) << b.error();
        auto encoding = encoder->start();
        auto decoding = decoder->start();
        EXPECT_TRUE(encoding && decoding);
        if (!a || !b || !encoding || !decoding) {
            return std::nullopt;
        }
        for (const ai::Packet& p : packets_) {
            EXPECT_TRUE(decoding->send(p.bytes, ai::decoder_meta(p), *Timeout::after(1s)));
        }
        g.decoder.emplace(*decoder);
        g.scaler.emplace(*scaler);
        g.encoder.emplace(*encoder);
        g.decoded_to_scaler.emplace(*a);
        g.scaled_to_encoder.emplace(*b);
        g.decoding.emplace(*decoding);
        g.encoding.emplace(*encoding);
        return g;
    }

    std::optional<axera::Sys> sys_;
    std::optional<venc::Venc> venc_;
    std::optional<vdec::Vdec> vdec_;
    std::optional<ivps::Ivps> ivps_;
    std::vector<ai::Packet> packets_;
};

TEST_F(Teardown, EveryDestructionOrderUnbindsAndFrees) {
    const auto before = sys_->cmm_status();
    ASSERT_TRUE(before) << before.error();

    std::array<std::size_t, 5> order{0, 1, 2, 3, 4};
    std::size_t orders = 0;
    do {
        auto g = build();
        ASSERT_TRUE(g) << "graph setup failed";
        const axera::ModuleChannel decoded = g->decoder->channel(0)->endpoint();
        const axera::ModuleChannel scaler  = g->scaler->endpoint();
        const axera::ModuleChannel scaled  = g->scaler->channel(0)->endpoint();
        const axera::ModuleChannel encoder = g->encoder->endpoint();
        std::string trace;
        for (const std::size_t which : order) {
            trace += std::string{trace.empty() ? "" : " -> "} + kNames[which];
            g->drop(which);
        }
        // Bindings are global SDK state keyed by these (freshly allocated)
        // group ids; none may survive.
        const auto sinks_of_decoded = axera::link_sinks(*sys_, decoded);
        const auto source_of_scaler = axera::link_source(*sys_, scaler);
        const auto sinks_of_scaled  = axera::link_sinks(*sys_, scaled);
        const auto source_of_enc    = axera::link_source(*sys_, encoder);
        ASSERT_TRUE(sinks_of_decoded && source_of_scaler && sinks_of_scaled && source_of_enc) << trace;
        EXPECT_TRUE(sinks_of_decoded->empty()) << trace;
        EXPECT_FALSE(source_of_scaler->has_value()) << trace;
        EXPECT_TRUE(sinks_of_scaled->empty()) << trace;
        EXPECT_FALSE(source_of_enc->has_value()) << trace;
        ++orders;
    } while (std::ranges::next_permutation(order).found);
    EXPECT_EQ(orders, 120U);
    EXPECT_EQ(ai::cmm_blocks_labelled("e2e_"), 0U);

    // Every order built and dropped several MiB of module memory; a leak of
    // even a part of it per order would dwarf other processes' churn.
    const auto after = sys_->cmm_status();
    ASSERT_TRUE(after) << after.error();
    const auto lost = static_cast<std::int64_t>(before->remaining_bytes) - static_cast<std::int64_t>(after->remaining_bytes);
    std::cout << "CMM free before " << (before->remaining_bytes >> 20U) << " MiB, after " << (after->remaining_bytes >> 20U)
              << " MiB over " << orders << " build/teardown orders\n";
    EXPECT_LT(lost, std::int64_t{64} << 20U) << "CMM shrank by " << (lost >> 20) << " MiB";
}

} // namespace
