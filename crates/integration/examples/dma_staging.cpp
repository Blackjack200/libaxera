// DMA staging: the CPU renders into a packed, cached staging buffer; DMADIM
// moves both NV12 planes into a stride-aligned frame buffer with 2-D box
// copies (the stride change costs the CPU nothing); TDP scales that frame and
// VENC encodes it.
//
// usage: dma_staging [output.h264]

#include <axera/dma/dma.hpp>
#include <axera/frame/format.hpp>
#include <axera/frame/frame.hpp>
#include <axera/integration/codec.hpp>
#include <axera/integration/scene.hpp>
#include <axera/integration/support.hpp>
#include <axera/ivps/ivps.hpp>
#include <axera/sys/cmm.hpp>
#include <axera/sys/sys.hpp>
#include <axera/sys/timeout.hpp>
#include <axera/venc/venc.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <expected>
#include <format>
#include <iostream>
#include <span>
#include <string>
#include <string_view>

namespace {

using namespace std::chrono_literals;
namespace ai   = axera::integration;
namespace dma  = axera::dma;
namespace ivps = axera::ivps;
namespace venc = axera::venc;
using axera::Timeout;

// A width no engine-friendly stride equals, so the copy has to restride.
constexpr ai::Size kPicture{1000, 720};
constexpr std::uint32_t kAlignedStride = 1024;
constexpr ai::Size kEncoded{640, 368};
constexpr std::uint32_t kFrames = 30;

/// Box copies of both NV12 planes from packed `staging` into `target` rows of `kAlignedStride`.
std::expected<std::array<dma::BoxCopy, 2>, std::string> restride(const dma::Region& staging, const dma::Region& target) {
    const std::uint32_t w       = kPicture.width;
    const std::uint32_t h       = kPicture.height;
    const std::uint32_t s       = kAlignedStride;
    const auto packed_luma      = staging.slice(0, std::size_t{w} * h);
    const auto packed_chroma    = staging.slice(std::size_t{w} * h, std::size_t{w} * h / 2);
    const auto aligned_luma     = target.slice(0, std::size_t{s} * h);
    const auto aligned_chroma   = target.slice(std::size_t{s} * h, std::size_t{s} * h / 2);
    if (!packed_luma || !packed_chroma || !aligned_luma || !aligned_chroma) {
        return std::unexpected("plane regions out of range");
    }
    const auto luma   = dma::BoxCopy::of(*dma::Extent::of(w, h), *packed_luma, {.row = w}, *aligned_luma, {.row = s});
    const auto chroma = dma::BoxCopy::of(*dma::Extent::of(w, h / 2), *packed_chroma, {.row = w}, *aligned_chroma,
                                         {.row = s});
    if (!luma || !chroma) {
        return std::unexpected("box copy rejected");
    }
    return std::array{*luma, *chroma};
}

std::expected<std::string, std::string> run(std::span<const std::string_view> args) {
    const auto sys = axera::Sys::acquire();
    if (!sys) {
        return std::unexpected(sys.error());
    }
    const auto ivp = ivps::Ivps::acquire(*sys);
    const auto enc = venc::Venc::acquire(*sys);
    if (!ivp || !enc) {
        return std::unexpected(!ivp ? ivp.error() : enc.error());
    }
    const auto channel = dma::DimChannel::open();
    if (!channel) {
        return std::unexpected(channel.error());
    }

    const auto packed  = axera::ImageLayout::with_stride(axera::PixelFormat::yuv420_semiplanar, kPicture.width,
                                                         kPicture.height, kPicture.width);
    const auto aligned = axera::ImageLayout::with_stride(axera::PixelFormat::yuv420_semiplanar, kPicture.width,
                                                         kPicture.height, kAlignedStride);
    if (!packed || !aligned) {
        return std::unexpected("no layout");
    }
    const auto staging = axera::CachedBuffer::allocate(*sys, packed->total_bytes(), "e2e_dma_staging");
    const auto target  = axera::UncachedBuffer::allocate(*sys, aligned->total_bytes(), "e2e_dma_target");
    if (!staging || !target) {
        return std::unexpected(!staging ? staging.error() : target.error());
    }
    const auto staged_frame = axera::Frame::in_buffer(*sys, *staging, *packed);
    const auto target_frame = axera::Frame::in_buffer(*sys, *target, *aligned);
    auto encoded_frame      = ai::nv12_frame(*sys, kEncoded, "e2e_dma_encoded");
    if (!staged_frame || !target_frame || !encoded_frame) {
        return std::unexpected("frame setup failed");
    }
    const auto copies = restride(dma::Region::of(*staging), dma::Region::of(*target));
    if (!copies) {
        return std::unexpected(copies.error());
    }

    const auto encoder = venc::VideoChannel::create(
        *enc, ai::video_config(venc::VideoCodec::h264(), kEncoded, venc::VideoRateControl::cbr({.gop = 30, .kbps = 2000})));
    if (!encoder) {
        return std::unexpected(encoder.error());
    }
    const auto encoding = encoder->start();
    if (!encoding) {
        return std::unexpected(encoding.error());
    }
    auto out = ai::Sink::create(args.empty() ? std::string{"dma_staging.h264"} : std::string{args[0]});
    if (!out) {
        return std::unexpected(out.error());
    }

    const ai::Scene scene = ai::Scene::waves(kPicture);
    ai::Latency paint_ms;
    ai::Latency dma_ms;
    ai::Latency scale_ms;
    bool verified = false;
    for (std::uint32_t k = 0; k < kFrames; ++k) {
        const ai::Stopwatch paint_clock;
        if (auto ok = ai::paint<axera::Caching::cached>(scene, k, *staged_frame); !ok) {
            return std::unexpected(ok.error());
        }
        paint_ms.add(paint_clock.elapsed_ms());

        // Write the painted lines back before the engine reads them.
        const ai::Stopwatch dma_clock;
        if (auto ok = staging->flush(); !ok) {
            return std::unexpected(ok.error());
        }
        const auto job = channel->submit(std::span<const dma::BoxCopy>{*copies});
        if (!job) {
            return std::unexpected(job.error());
        }
        const auto done = job->wait(*Timeout::after(1s));
        if (!done || *done != dma::Progress::finished) {
            return std::unexpected(done ? std::string{"DMA did not finish within 1 s"} : done.error());
        }
        dma_ms.add(dma_clock.elapsed_ms());

        if (!verified) { // one CPU check that the restride is exact
            const auto src = std::as_const(*staging).bytes();
            const auto dst = std::as_const(*target).bytes();
            for (std::uint32_t r = 0; r < kPicture.height; ++r) {
                if (!std::ranges::equal(src.subspan(std::size_t{r} * kPicture.width, kPicture.width),
                                        dst.subspan(std::size_t{r} * kAlignedStride, kPicture.width))) {
                    return std::unexpected(std::format("luma row {} differs after the DMA", r));
                }
            }
            verified = true;
        }

        const ai::Stopwatch scale_clock;
        const axera::Frame source = target_frame->with_meta(ai::frame_meta(k));
        if (auto ok = ivp->tdp().crop_resize(source, *encoded_frame, ivps::AspectRatio::stretch()); !ok) {
            return std::unexpected(ok.error());
        }
        scale_ms.add(scale_clock.elapsed_ms());
        if (auto sent = encoding->send(encoded_frame->with_meta(ai::frame_meta(k)), *Timeout::after(1s)); !sent) {
            return std::unexpected(sent.error());
        }
        const auto packet = encoder->receive(*Timeout::after(1s));
        if (!packet || !*packet) {
            return std::unexpected(packet ? std::string{"no packet"} : packet.error());
        }
        out->write((*packet)->bytes());
    }
    const double frame_mb = kPicture.width * kPicture.height * 1.5 / 1e6;
    return std::format(
        "{} frames {}x{} (packed) -> DMA restride to stride {} -> TDP {}x{} -> H.264, {} B to {}\n"
        "  paint {:.2f} ms, DMA {:.2f} ms ({:.0f} MB/s), TDP {:.2f} ms (means); restride verified by CPU\n",
        kFrames, kPicture.width, kPicture.height, kAlignedStride, kEncoded.width, kEncoded.height, out->written(),
        out->path().string(), paint_ms.mean(), dma_ms.mean(), frame_mb / (dma_ms.mean() / 1000.0), scale_ms.mean());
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
