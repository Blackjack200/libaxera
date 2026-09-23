// Independent pipelines on threads: each encodes, decodes and scales its own
// stream while the others do the same, with an NPU loop alongside.

#include <axera/engine/engine.hpp>
#include <axera/integration/codec.hpp>
#include <axera/integration/npu.hpp>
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
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <format>
#include <iostream>
#include <optional>
#include <string>
#include <thread>
#include <vector>

#include <gtest/gtest.h>

namespace {

using namespace std::chrono_literals;
namespace ai   = axera::integration;
namespace ivps = axera::ivps;
namespace vdec = axera::vdec;
namespace venc = axera::venc;
using axera::Timeout;

constexpr std::uint32_t kFrames = 20;

/// What one pipeline thread saw; `failure` empty on success.
struct Outcome {
    std::string failure;
    std::uint32_t frames = 0;
    double worst_psnr    = 99.0;
};

/// Encode `kFrames` of a scene at `size`, decode them linked into an IVPS
/// scaler, and check every scaled frame against the scene.
Outcome pipeline(const axera::Sys& sys, ai::Size size, venc::VideoCodec codec, vdec::Payload payload) {
    Outcome out;
    const auto fail = [&](const std::string& why) {
        out.failure = std::format("{}x{}: {}", size.width, size.height, why);
        return out;
    };
    const auto enc = venc::Venc::acquire(sys);
    const auto dec = vdec::Vdec::acquire(sys);
    const auto ivp = ivps::Ivps::acquire(sys);
    if (!enc || !dec || !ivp) {
        return fail("module acquire");
    }
    const ai::Scene scene = ai::Scene::waves(size);
    const auto packets    = ai::encode_scene(sys, *enc, scene, size, kFrames, ai::video_config(codec, size, ai::fixed_qp(22)));
    if (!packets) {
        return fail(packets.error());
    }
    const ai::Size half{size.width / 2, size.height / 2};
    const auto decoder = vdec::Group::create(*dec, ai::decoder_config(payload, size, 0));
    const auto scaler  = ivps::Group::create(*ivp, ai::scaler_config(half, 2));
    if (!decoder || !scaler) {
        return fail(!decoder ? decoder.error() : scaler.error());
    }
    const auto link = axera::Link::create(sys, decoder->channel(0)->endpoint(), scaler->endpoint());
    if (!link) {
        return fail(link.error());
    }
    const auto decoding = decoder->start();
    if (!decoding) {
        return fail(decoding.error());
    }
    for (std::uint32_t k = 0; k < kFrames; ++k) {
        const auto sent = decoding->send((*packets)[k].bytes, ai::decoder_meta((*packets)[k]), *Timeout::after(1s));
        if (!sent || *sent != axera::Delivery::accepted) {
            return fail(std::format("send {}: {}", k, sent ? "queue full" : sent.error()));
        }
        const auto got = scaler->channel(0)->receive(*Timeout::after(2s));
        if (!got || !*got) {
            return fail(std::format("receive {}: {}", k, got ? "timeout" : got.error()));
        }
        if ((**got).meta().user_data != ai::frame_meta(k).user_data) {
            return fail(std::format("frame {} carries another frame's metadata", k));
        }
        const auto q = ai::luma_quality(**got, scene, k, 4);
        if (!q) {
            return fail(q.error());
        }
        out.worst_psnr = std::min(out.worst_psnr, q->psnr);
        ++out.frames;
    }
    return out;
}

TEST(Concurrency, IndependentPipelinesOnThreadsWithTheNpuAlongside) {
    const auto sys = axera::Sys::acquire();
    ASSERT_TRUE(sys) << sys.error();

    std::array<Outcome, 3> outcomes;
    std::atomic<bool> pipelines_done{false};
    std::atomic<std::uint32_t> inferences{0};
    std::string npu_failure;

    std::thread npu_loop([&] {
        const char* env        = std::getenv("AXERA_TEST_MODEL");
        const std::string path = env != nullptr ? env : "/root/talos/models/compiled.axmodel";
        if (!std::filesystem::exists(path)) {
            return;
        }
        const auto npu   = axera::Npu::acquire(*sys, axera::VirtualNpu::disabled);
        const auto bytes = ai::read_file(path);
        if (!npu || !bytes) {
            npu_failure = "NPU setup";
            return;
        }
        const auto model = axera::Model::load(*npu, *bytes, {.name = "e2e_concurrency"});
        if (!model) {
            npu_failure = model.error();
            return;
        }
        const auto ctx = model->create_context();
        if (!ctx) {
            npu_failure = ctx.error();
            return;
        }
        std::vector<axera::CachedBuffer> buffers;
        std::vector<axera::TensorView> in;
        std::vector<axera::TensorView> out;
        for (const auto* tensors : {&model->io().inputs, &model->io().outputs}) {
            for (const auto& t : *tensors) {
                auto b = axera::CachedBuffer::allocate(*sys, t.size_bytes, "e2e_conc_npu");
                if (!b) {
                    npu_failure = b.error();
                    return;
                }
                buffers.push_back(*b);
            }
        }
        for (std::size_t i = 0; i < buffers.size(); ++i) {
            (i < model->io().inputs.size() ? in : out).push_back(axera::TensorView::of(buffers[i]));
        }
        while (!pipelines_done.load()) {
            if (auto ran = ctx->run(in, out); !ran) {
                npu_failure = ran.error();
                return;
            }
            inferences.fetch_add(1);
        }
    });

    {
        std::array<std::thread, 3> threads{
            std::thread{[&] { outcomes[0] = pipeline(*sys, {640, 480}, venc::VideoCodec::h264(), vdec::Payload::h264); }},
            std::thread{[&] { outcomes[1] = pipeline(*sys, {640, 360}, venc::VideoCodec::h265(), vdec::Payload::h265); }},
            std::thread{[&] { outcomes[2] = pipeline(*sys, {960, 544}, venc::VideoCodec::h264(), vdec::Payload::h264); }},
        };
        for (std::thread& t : threads) {
            t.join();
        }
    }
    pipelines_done.store(true);
    npu_loop.join();

    for (const Outcome& o : outcomes) {
        EXPECT_TRUE(o.failure.empty()) << o.failure;
        EXPECT_EQ(o.frames, kFrames);
        EXPECT_GT(o.worst_psnr, 30.0);
    }
    EXPECT_TRUE(npu_failure.empty()) << npu_failure;
    std::cout << "3 pipelines x " << kFrames << " frames; worst PSNR " << outcomes[0].worst_psnr << " / "
              << outcomes[1].worst_psnr << " / " << outcomes[2].worst_psnr << " dB; " << inferences.load()
              << " NPU inferences alongside\n";
}

} // namespace
