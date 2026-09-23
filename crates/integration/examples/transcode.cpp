// VDEC -> IVPS -> VENC, linked end to end: an H.264 stream is decoded, scaled
// to half size by TDP and re-encoded as H.265 without any frame passing
// through the CPU.
//
// usage: transcode [input.h264 [output.h265]]
//
// Without an input file the synthetic scene is encoded on the spot.

#include <axera/integration/codec.hpp>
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
#include <vector>

namespace {

using namespace std::chrono_literals;
namespace ai = axera::integration;
namespace vdec = axera::vdec;
namespace venc = axera::venc;
namespace ivps = axera::ivps;
using axera::Timeout;

constexpr std::size_t kChunk = std::size_t{64} << 10U;

/// The input stream: a file, or `frames` scene frames encoded as H.264.
std::expected<std::vector<std::byte>, std::string>
    input_stream(const axera::Sys& sys, const venc::Venc& enc, std::span<const std::string_view> args) {
    if (!args.empty()) {
        return ai::read_file(std::string{args[0]});
    }
    constexpr ai::Size size{1280, 720};
    const auto packets = ai::encode_scene(
        sys, enc, ai::Scene::waves(size), size, 60,
        ai::video_config(venc::VideoCodec::h264(), size, venc::VideoRateControl::cbr({.gop = 30, .kbps = 4000})));
    if (!packets) {
        return std::unexpected(packets.error());
    }
    std::vector<std::byte> stream;
    for (const ai::Packet& p : *packets) {
        stream.insert(stream.end(), p.bytes.begin(), p.bytes.end());
    }
    return stream;
}

std::expected<std::string, std::string> run(std::span<const std::string_view> args) {
    const auto sys = axera::Sys::acquire();
    if (!sys) {
        return std::unexpected(sys.error());
    }
    const auto enc = venc::Venc::acquire(*sys);
    if (!enc) {
        return std::unexpected(enc.error());
    }
    const auto dec = vdec::Vdec::acquire(*sys);
    if (!dec) {
        return std::unexpected(dec.error());
    }
    const auto ivp = ivps::Ivps::acquire(*sys);
    if (!ivp) {
        return std::unexpected(ivp.error());
    }

    const auto stream = input_stream(*sys, *enc, args);
    if (!stream) {
        return std::unexpected(stream.error());
    }
    const auto info = dec->stream_info(vdec::VideoCodec::h264, *stream);
    if (!info) {
        return std::unexpected(std::format("not an H.264 stream: {}", info.error()));
    }
    const vdec::Size picture = info->picture;
    const ai::Size half{(picture.width / 2) & ~15U, (picture.height / 2) & ~1U};

    const auto decoder = vdec::Group::create(*dec, {
        .payload             = vdec::Payload::h264,
        .max_picture         = picture,
        .stream_buffer_bytes = 4U << 20U,
        .outputs             = {vdec::OutputChannel{
            .output  = {.geometry = vdec::OutputGeometry::original(picture), .fifo_depth = 0},
            .buffers = vdec::FrameBuffers::private_pool(8),
        }},
        .input = vdec::InputMode::stream,
    });
    if (!decoder) {
        return std::unexpected(decoder.error());
    }
    const auto scaler = ivps::Group::create(*ivp, {
        .input   = {},
        .outputs = {ivps::OutputChannel{
            .pipe       = {.first = ivps::Filter::tdp({.width  = half.width,
                                                       .height = half.height,
                                                       .stride = half.width,
                                                       .format = axera::PixelFormat::yuv420_semiplanar})},
            .fifo_depth = 0,
            .pool       = ivps::PoolSource::private_frames(4),
        }},
        .pool = ivps::PoolSource::private_frames(3),
    });
    if (!scaler) {
        return std::unexpected(scaler.error());
    }
    auto config                  = ai::video_config(venc::VideoCodec::h265(), half,
                                                    venc::VideoRateControl::cbr({.gop = 30, .kbps = 1500}));
    config.settings.input        = venc::Input::linked;
    const auto encoder           = venc::VideoChannel::create(*enc, config);
    if (!encoder) {
        return std::unexpected(encoder.error());
    }
    const auto decoded_to_scaler = axera::Link::create(*sys, decoder->channel(0)->endpoint(), scaler->endpoint());
    if (!decoded_to_scaler) {
        return std::unexpected(decoded_to_scaler.error());
    }
    const auto scaled_to_encoder = axera::Link::create(*sys, scaler->channel(0)->endpoint(), encoder->endpoint());
    if (!scaled_to_encoder) {
        return std::unexpected(scaled_to_encoder.error());
    }

    const auto encoding = encoder->start();
    if (!encoding) {
        return std::unexpected(encoding.error());
    }
    const auto decoding = decoder->start();
    if (!decoding) {
        return std::unexpected(decoding.error());
    }
    auto out = ai::Sink::create(args.size() > 1 ? std::string{args[1]} : std::string{"transcode.h265"});
    if (!out) {
        return std::unexpected(out.error());
    }

    std::uint32_t frames = 0;
    // Everything the encoder has ready, waiting at most `first` for the first packet.
    const auto drain = [&](Timeout first) -> std::expected<bool, std::string> {
        bool any = false;
        for (Timeout wait = first;; wait = Timeout::poll()) {
            const auto got = encoder->receive(wait);
            if (!got) {
                return std::unexpected(got.error());
            }
            if (!*got) {
                return any;
            }
            out->write((*got)->bytes());
            ++frames;
            any = true;
        }
    };

    const ai::Stopwatch clock;
    for (std::size_t pos = 0; pos < stream->size();) {
        const auto chunk = std::span{*stream}.subspan(pos, std::min(kChunk, stream->size() - pos));
        const auto sent  = decoding->send(chunk, {}, *Timeout::after(100ms));
        if (!sent) {
            return std::unexpected(sent.error());
        }
        if (*sent == axera::Delivery::accepted) {
            pos += chunk.size();
        }
        if (auto drained = drain(Timeout::poll()); !drained) {
            return std::unexpected(drained.error());
        }
    }
    if (auto finished = decoding->finish(*Timeout::after(1s)); !finished) {
        return std::unexpected(finished.error());
    }
    // The pipeline is done once the encoder has been quiet for a second.
    for (;;) {
        const auto drained = drain(*Timeout::after(1s));
        if (!drained) {
            return std::unexpected(drained.error());
        }
        if (!*drained) {
            break;
        }
    }
    const double ms = clock.elapsed_ms() - 1000.0; // minus the final quiet second

    return std::format("{}x{} H.264 ({} B) -> {}x{} H.265: {} frames in {:.0f} ms, {:.1f} fps, {} B written to {}\n",
                       picture.width, picture.height, stream->size(), half.width, half.height, frames, ms,
                       frames * 1000.0 / ms, out->written(), out->path().string());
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
