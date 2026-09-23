// IVPS -> DSP -> JPEG: an IVPS group scales camera frames, DSP core 0 turns
// them a quarter clockwise (a portrait crop for a phone), and the JPEG
// encoder stores each as a still.
//
// usage: dsp_offload [output_dir]

#include <axera/dsp/core.hpp>
#include <axera/dsp/cv.hpp>
#include <axera/frame/format.hpp>
#include <axera/frame/frame.hpp>
#include <axera/integration/scene.hpp>
#include <axera/integration/support.hpp>
#include <axera/ivps/group.hpp>
#include <axera/ivps/ivps.hpp>
#include <axera/sys/cmm.hpp>
#include <axera/sys/sys.hpp>
#include <axera/sys/timeout.hpp>
#include <axera/venc/venc.hpp>

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <expected>
#include <filesystem>
#include <format>
#include <iostream>
#include <span>
#include <string>
#include <string_view>

namespace {

using namespace std::chrono_literals;
namespace ai   = axera::integration;
namespace dsp  = axera::dsp;
namespace ivps = axera::ivps;
namespace venc = axera::venc;
using axera::Timeout;

constexpr ai::Size kCamera{1280, 720};
constexpr ai::Size kScaled{640, 480};
constexpr std::uint32_t kFrames = 4;

std::expected<std::string, std::string> run(std::span<const std::string_view> args) {
    const std::filesystem::path dir = args.empty() ? std::filesystem::path{"."} : std::filesystem::path{args[0]};
    const auto sys = axera::Sys::acquire();
    if (!sys) {
        return std::unexpected(sys.error());
    }
    const auto ivp = ivps::Ivps::acquire(*sys);
    const auto enc = venc::Venc::acquire(*sys);
    if (!ivp || !enc) {
        return std::unexpected(!ivp ? ivp.error() : enc.error());
    }
    const auto core = dsp::Core::boot(*sys, dsp::CoreId::dsp0,
                                      dsp::Firmware::standard("/opt/data/dsp/sram.bin", "/opt/data/dsp/itcm.bin"));
    if (!core) {
        return std::unexpected(std::format("DSP boot: {}", core.error()));
    }
    const auto cv = dsp::Cv::attach(*core);
    if (!cv) {
        return std::unexpected(cv.error());
    }

    const auto scaler = ivps::Group::create(*ivp, {
        .input   = {},
        .outputs = {ivps::OutputChannel{
            .pipe       = {.first = ivps::Filter::tdp({.width  = kScaled.width,
                                                       .height = kScaled.height,
                                                       .stride = kScaled.width,
                                                       .format = axera::PixelFormat::yuv420_semiplanar})},
            .fifo_depth = 2,
            .pool       = ivps::PoolSource::private_frames(3),
        }},
        .pool = ivps::PoolSource::private_frames(3),
    });
    if (!scaler) {
        return std::unexpected(scaler.error());
    }

    // The portrait frame the DSP writes, which the JPEG encoder then reads.
    auto portrait = ai::nv12_frame(*sys, {kScaled.height, kScaled.width}, "e2e_dsp_portrait");
    if (!portrait) {
        return std::unexpected(portrait.error());
    }
    const auto portrait_operand = dsp::Nv12::of(*portrait);
    if (!portrait_operand) {
        return std::unexpected("the portrait frame is not a DSP NV12 operand");
    }
    auto jpeg_memory = axera::UncachedBuffer::allocate(*sys, 1U << 20U, "e2e_dsp_jpeg");
    if (!jpeg_memory) {
        return std::unexpected(jpeg_memory.error());
    }

    std::string report;
    ai::Latency ivps_ms;
    ai::Latency dsp_ms;
    ai::Latency jpeg_ms;
    for (std::uint32_t k = 0; k < kFrames; ++k) {
        const auto camera = ai::painted(*sys, ai::Scene::waves(kCamera), k * 8, kCamera, "e2e_dsp_camera");
        if (!camera) {
            return std::unexpected(camera.error());
        }
        const ai::Stopwatch ivps_clock;
        if (auto sent = scaler->send(*camera, *Timeout::after(1s)); !sent || *sent != axera::Delivery::accepted) {
            return std::unexpected(sent ? std::string{"IVPS queue full"} : sent.error());
        }
        const auto scaled = scaler->channel(0)->receive(*Timeout::after(1s));
        if (!scaled || !*scaled) {
            return std::unexpected(scaled ? std::string{"no scaled frame"} : scaled.error());
        }
        ivps_ms.add(ivps_clock.elapsed_ms());

        const auto landscape = dsp::Nv12::of(**scaled);
        if (!landscape) {
            return std::unexpected("the scaled frame is not a DSP NV12 operand");
        }
        const ai::Stopwatch dsp_clock;
        if (auto turned = cv->rotate(*landscape, *portrait_operand, dsp::Rotation::clockwise_90); !turned) {
            return std::unexpected(std::format("DSP rotate: {}", turned.error()));
        }
        dsp_ms.add(dsp_clock.elapsed_ms());

        const ai::Stopwatch jpeg_clock;
        const auto jpeg = enc->encode_jpeg(*portrait, *jpeg_memory, {.qfactor = 85});
        if (!jpeg) {
            return std::unexpected(std::format("JPEG: {}", jpeg.error()));
        }
        jpeg_ms.add(jpeg_clock.elapsed_ms());
        const std::filesystem::path file = dir / std::format("portrait_{}.jpg", k);
        auto sink = ai::Sink::create(file);
        if (!sink) {
            return std::unexpected(sink.error());
        }
        sink->write(jpeg->bytes());
        report += std::format("{} ({} B)\n", file.string(), jpeg->size());
    }
    report += std::format("{}x{} -> IVPS {}x{} -> DSP rotate {}x{} -> JPEG, per frame:\n", kCamera.width, kCamera.height,
                          kScaled.width, kScaled.height, kScaled.height, kScaled.width);
    report += std::format("  IVPS {:.2f} ms, DSP rotate {:.2f} ms, JPEG {:.2f} ms (means)\n", ivps_ms.mean(),
                          dsp_ms.mean(), jpeg_ms.mean());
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
