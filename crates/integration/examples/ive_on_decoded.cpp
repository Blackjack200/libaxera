// VDEC -> IVPS -> IVE: a decoded stream is scaled down by a linked IVPS
// group, and IVE analyses the luma in place: thresholding plus connected
// components find the bright objects, Sobel/Canny finds their outlines.
//
// usage: ive_on_decoded [frames]

#include <axera/integration/blobs.hpp>
#include <axera/integration/codec.hpp>
#include <axera/integration/scene.hpp>
#include <axera/integration/support.hpp>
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
#include <cstdlib>
#include <expected>
#include <format>
#include <iostream>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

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

std::expected<void, std::string> finish(const std::expected<ive::Task, std::string>& task) {
    if (!task) {
        return std::unexpected(task.error());
    }
    const auto done = task->wait(*Timeout::after(2s));
    if (!done) {
        return std::unexpected(done.error());
    }
    if (*done != ive::Progress::finished) {
        return std::unexpected("IVE task did not finish within 2 s");
    }
    return {};
}

/// IVE images and scratch for one analysis size.
struct Analysis {
    ive::Image binary;
    ive::Image labels;
    ive::Memory blob;
    ive::Image gx;
    ive::Image gy;
    ive::Image magnitude;
    ive::Image angle;
    ive::Image hysteresis;
    ive::Image edges;
};

std::expected<Analysis, std::string> make_analysis(const axera::Sys& sys) {
    const auto img = [&](ive::ImageType type) { return ive::Image::allocate(sys, type, kAnalysis.width, kAnalysis.height); };
    auto blob = axera::UncachedBuffer::allocate(sys, 64U << 10U, "e2e_ive_blob");
    if (!blob) {
        return std::unexpected(blob.error());
    }
    auto binary = img(ive::ImageType::u8c1);
    auto labels = img(ive::ImageType::u32c1);
    auto gx     = img(ive::ImageType::u16c1);
    auto gy     = img(ive::ImageType::u16c1);
    auto mag    = img(ive::ImageType::u16c1);
    auto ang    = img(ive::ImageType::u8c1);
    auto hys    = img(ive::ImageType::u8c1);
    auto edges  = img(ive::ImageType::u8c1);
    for (const auto* r : {&binary, &labels, &gx, &gy, &mag, &ang, &hys, &edges}) {
        if (!*r) {
            return std::unexpected(r->error());
        }
    }
    return Analysis{*binary, *labels, ive::Memory::of(*blob), *gx, *gy, *mag, *ang, *hys, *edges};
}

struct Findings {
    // Components of the binary image with the CCL labels on them. The CCL
    // blob records themselves are not used: on AX650 they misreport the
    // bottom border (see axera/integration/blobs.hpp).
    std::vector<ai::Component> blobs;
    std::size_t edge_pixels;
    double ive_ms; // time on the IVE engine, CPU post-processing excluded
};

std::expected<Findings, std::string> analyse(const ive::Ive& engine, const ive::Image& luma, const Analysis& a) {
    std::ranges::fill(a.blob.bytes(), std::byte{0});
    const ai::Stopwatch clock;
    if (auto ok = finish(engine.threshold(luma, a.binary, {.mode = ive::ThreshMode::binary, .low = 150})); !ok) {
        return std::unexpected(std::format("threshold: {}", ok.error()));
    }
    if (auto ok = finish(engine.ccl(a.binary, a.labels, a.blob, ive::CclConnectivity::eight)); !ok) {
        return std::unexpected(std::format("ccl: {}", ok.error()));
    }
    ive::Kernel sx{};
    sx[11] = -1.0;
    sx[13] = 1.0;
    ive::Kernel sy{};
    sy[7]  = -1.0;
    sy[17] = 1.0;
    for (const auto& step : {engine.sobel(luma, a.gx, sx), engine.sobel(luma, a.gy, sy)}) {
        if (auto ok = finish(step); !ok) {
            return std::unexpected(std::format("sobel: {}", ok.error()));
        }
    }
    if (auto ok = finish(engine.magnitude_angle(a.gx, a.gy, a.magnitude, a.angle)); !ok) {
        return std::unexpected(std::format("magnitude/angle: {}", ok.error()));
    }
    if (auto ok = finish(engine.canny_hysteresis(a.angle, a.magnitude, a.hysteresis, 100, 200)); !ok) {
        return std::unexpected(std::format("hysteresis: {}", ok.error()));
    }
    if (auto ok = finish(engine.canny_edge(a.hysteresis, a.edges, 128)); !ok) {
        return std::unexpected(std::format("canny: {}", ok.error()));
    }
    const double ive_ms           = clock.elapsed_ms();
    const std::size_t edge_pixels = static_cast<std::size_t>(
        std::ranges::count_if(a.edges.bytes(), [](std::byte b) { return b != std::byte{0}; }));
    return Findings{ai::components(a.binary, a.labels), edge_pixels, ive_ms};
}

std::expected<std::string, std::string> run(std::span<const std::string_view> args) {
    const auto frames = args.empty() ? std::optional<std::uint32_t>{20} : ai::parse_count(args[0]);
    if (!frames || *frames == 0 || *frames > 40) {
        return std::unexpected("frames must be 1..40 (the squares leave the picture after that)");
    }
    const auto sys = axera::Sys::acquire();
    if (!sys) {
        return std::unexpected(sys.error());
    }
    const auto enc = venc::Venc::acquire(*sys);
    const auto dec = vdec::Vdec::acquire(*sys);
    const auto ivp = ivps::Ivps::acquire(*sys);
    const auto eng = ive::Ive::acquire(*sys);
    if (!enc || !dec || !ivp || !eng) {
        return std::unexpected(!enc ? enc.error() : !dec ? dec.error() : !ivp ? ivp.error() : eng.error());
    }

    const ai::Scene scene = ai::Scene::squares(kStream);
    const auto packets    = ai::encode_scene(*sys, *enc, scene, kStream, *frames,
                                             ai::video_config(venc::VideoCodec::h264(), kStream, ai::fixed_qp(24)));
    if (!packets) {
        return std::unexpected(packets.error());
    }

    const auto decoder = vdec::Group::create(*dec, {
        .payload             = vdec::Payload::h264,
        .max_picture         = {kStream.width, kStream.height},
        .stream_buffer_bytes = 1U << 20U,
        .outputs             = {vdec::OutputChannel{
            .output  = {.geometry = vdec::OutputGeometry::original({kStream.width, kStream.height}), .fifo_depth = 0},
            .buffers = vdec::FrameBuffers::private_pool(6),
        }},
    });
    if (!decoder) {
        return std::unexpected(decoder.error());
    }
    // IVE wants 16-pixel strides; 320 is one.
    const auto scaler = ivps::Group::create(*ivp, {
        .input   = {},
        .outputs = {ivps::OutputChannel{
            .pipe       = {.first = ivps::Filter::tdp({.width  = kAnalysis.width,
                                                       .height = kAnalysis.height,
                                                       .stride = kAnalysis.width,
                                                       .format = axera::PixelFormat::yuv420_semiplanar})},
            .fifo_depth = 2,
            .pool       = ivps::PoolSource::private_frames(4),
        }},
        .pool = ivps::PoolSource::private_frames(3),
    });
    if (!scaler) {
        return std::unexpected(scaler.error());
    }
    const auto link = axera::Link::create(*sys, decoder->channel(0)->endpoint(), scaler->endpoint());
    if (!link) {
        return std::unexpected(link.error());
    }
    const auto analysis = make_analysis(*sys);
    if (!analysis) {
        return std::unexpected(analysis.error());
    }
    const auto decoding = decoder->start();
    if (!decoding) {
        return std::unexpected(decoding.error());
    }

    std::string report;
    ai::Latency ive_ms;
    std::size_t exact = 0;
    for (std::uint32_t k = 0; k < packets->size(); ++k) {
        const ai::Packet& p = (*packets)[k];
        if (auto sent = decoding->send(p.bytes, ai::decoder_meta(p), *Timeout::after(1s)); !sent) {
            return std::unexpected(sent.error());
        }
        const auto got = scaler->channel(0)->receive(*Timeout::after(1s));
        if (!got) {
            return std::unexpected(got.error());
        }
        if (!*got) {
            return std::unexpected(std::format("no scaled frame for packet {}", k));
        }
        const axera::Frame& frame = **got;
        const auto planes         = frame.map_planes<axera::Caching::uncached>();
        if (!planes) {
            return std::unexpected(planes.error());
        }
        // IVE walks rows at its own pitch whatever the frame's stride, so the
        // scaler must have produced exactly that pitch.
        if (ive::Image::pitch_of(ive::ImageType::u8c1, frame.width()) != frame.planes()[0].stride) {
            return std::unexpected("the scaled luma plane is not at the IVE pitch");
        }
        const auto luma = ive::Image::view((*planes)[0], ive::ImageType::u8c1, frame.width(), frame.height());
        if (!luma) {
            return std::unexpected("the scaled luma plane is not an IVE image");
        }
        const auto found = analyse(*eng, *luma, *analysis);
        if (!found) {
            return std::unexpected(found.error());
        }
        ive_ms.add(found->ive_ms);

        // Where the squares should be, at analysis scale.
        const auto truth = scene.squares_at(static_cast<std::uint32_t>(frame.meta().user_data & 0xFFFFU));
        std::size_t matched = 0;
        std::size_t labels  = 0;
        for (const ai::Component& c : found->blobs) {
            labels += c.ive_labels.size();
            matched += std::ranges::any_of(truth, [&](const ai::Box& b) {
                return ai::matches(c, b.x, b.y, b.width, b.height, 0.5);
            }) ? 1 : 0;
        }
        exact += matched == truth.size() && found->blobs.size() == truth.size() ? 1 : 0;
        if (k < 3 || k + 1 == packets->size()) {
            report += std::format("frame {:2}: {} objects ({} where the scene put them, {} CCL labels), {} edge pixels\n",
                                  k, found->blobs.size(), matched, labels, found->edge_pixels);
            for (const ai::Component& c : found->blobs) {
                report += std::format("    x {}..{} y {}..{} area {}\n", c.left, c.right, c.top, c.bottom, c.area);
            }
        }
    }
    report += std::format("{}/{} frames with exactly the expected objects; IVE analysis mean {:.2f} ms, max {:.2f} ms\n",
                          exact, packets->size(), ive_ms.mean(), ive_ms.max());
    return report;
}

} // namespace

int main(int argc, char** argv) {
    const auto args   = axera::integration::arguments(argc, argv);
    const auto result = run(args);
    if (!result) {
        std::cerr << result.error() << '\n';
        return EXIT_FAILURE;
    }
    std::cout << *result;
    return EXIT_SUCCESS;
}
