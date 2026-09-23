// Decode an H.264 or H.265 elementary stream file (Annex-B, as written by
// the venc examples), feeding it in fixed-size chunks the way data arrives
// from a network or a file reader, and optionally dump the pictures as raw
// NV12.
//
//   axera_vdec_decode_stream <in.h264|in.h265> [out.nv12]
//
// ffplay -f rawvideo -pixel_format nv12 -video_size WxH out.nv12 plays the dump.

#include <axera/frame/format.hpp>
#include <axera/frame/frame.hpp>
#include <axera/sys/cmm.hpp>
#include <axera/sys/sys.hpp>
#include <axera/sys/timeout.hpp>
#include <axera/vdec/types.hpp>
#include <axera/vdec/vdec.hpp>

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <expected>
#include <format>
#include <fstream>
#include <iostream>
#include <iterator>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace {

using namespace std::chrono_literals;
namespace vdec = axera::vdec;

constexpr std::size_t kChunk = 4096;

std::expected<std::vector<std::byte>, std::string> read_file(std::string_view path) {
    std::ifstream in{std::string{path}, std::ios::binary};
    if (!in) {
        return std::unexpected(std::format("cannot read {}", path));
    }
    std::vector<char> chars{std::istreambuf_iterator<char>{in}, std::istreambuf_iterator<char>{}};
    std::vector<std::byte> bytes(chars.size());
    std::ranges::transform(chars, bytes.begin(), [](char c) { return static_cast<std::byte>(c); });
    return bytes;
}

/// What the decoder has produced so far.
struct Tally {
    std::uint32_t pictures = 0;
    double first_luma_mean = 0;
    double last_luma_mean  = 0;
};

/// Luma mean of `f`, and its rows (without stride padding) appended to `dump`.
std::expected<double, std::string> consume(const axera::Frame& f, std::ofstream* dump) {
    const auto planes = f.map_planes<axera::Caching::cached>();
    if (!planes) {
        return std::unexpected(planes.error());
    }
    double sum = 0;
    for (std::size_t i = 0; i < 2; ++i) {
        // The decoder wrote the pixels; drop stale cache lines before reading.
        if (auto ok = (*planes)[i].invalidate(); !ok) {
            return std::unexpected(ok.error());
        }
        const auto bytes        = std::as_const((*planes)[i]).bytes();
        const std::size_t pitch = f.planes()[i].stride;
        const std::size_t rows  = i == 0 ? f.height() : f.height() / 2;
        for (std::size_t r = 0; r < rows; ++r) {
            const auto row = bytes.subspan(r * pitch, f.width());
            if (dump != nullptr) {
                dump->write(reinterpret_cast<const char*>(row.data()), static_cast<std::streamsize>(row.size()));
            }
            if (i == 0) {
                for (const std::byte b : row) {
                    sum += std::to_integer<int>(b);
                }
            }
        }
    }
    return sum / (static_cast<double>(f.width()) * f.height());
}

std::expected<std::string, std::string> run(std::string_view in_path, std::optional<std::string_view> out_path) {
    const bool hevc = in_path.ends_with(".h265") || in_path.ends_with(".hevc");
    const auto stream = read_file(in_path);
    if (!stream) {
        return std::unexpected(stream.error());
    }
    const auto sys = axera::Sys::acquire();
    if (!sys) {
        return std::unexpected(sys.error());
    }
    const auto decoder = vdec::Vdec::acquire(*sys);
    if (!decoder) {
        return std::unexpected(decoder.error());
    }
    // Size the group from what the stream's parameter sets declare.
    const auto info = decoder->stream_info(hevc ? vdec::VideoCodec::h265 : vdec::VideoCodec::h264, *stream);
    if (!info) {
        return std::unexpected(std::format("{} does not start with {} headers: {}", in_path, hevc ? "H.265" : "H.264",
                                           info.error()));
    }
    const auto group = vdec::Group::create(
        *decoder, {.payload             = hevc ? vdec::Payload::h265 : vdec::Payload::h264,
                   .max_picture         = info->picture,
                   .stream_buffer_bytes = 2U << 20U,
                   .outputs             = {vdec::OutputChannel{
                                   .output  = {.geometry = vdec::OutputGeometry::original(info->picture)},
                                   .buffers = vdec::FrameBuffers::private_pool(8),
                   }},
                   .input               = vdec::InputMode::stream,
                   // A file must not lose pictures: in preview mode the decoder drops
                   // them whenever the output queue is full (measured).
                   .display             = vdec::DisplayMode::playback});
    if (!group) {
        return std::unexpected(group.error());
    }
    std::optional<std::ofstream> dump;
    if (out_path) {
        dump.emplace(std::string{*out_path}, std::ios::binary);
        if (!*dump) {
            return std::unexpected(std::format("cannot write {}", *out_path));
        }
    }

    Tally tally;
    bool ended = false;
    // Take whatever pictures are ready; `wait` bounds how long to wait for one.
    const auto collect = [&](axera::Timeout wait) -> std::expected<bool, std::string> {
        const auto got = group->channel(0)->receive(wait);
        if (!got) {
            return std::unexpected(got.error());
        }
        if (!*got) {
            return false;
        }
        if (!(*got)->frame()) {
            ended = true;
            return false;
        }
        const auto mean = consume(*(*got)->frame(), dump ? &*dump : nullptr);
        if (!mean) {
            return std::unexpected(mean.error());
        }
        tally.first_luma_mean = tally.pictures == 0 ? *mean : tally.first_luma_mean;
        tally.last_luma_mean  = *mean;
        ++tally.pictures;
        return true;
    };

    const auto started  = std::chrono::steady_clock::now();
    const auto decoding = group->start();
    if (!decoding) {
        return std::unexpected(decoding.error());
    }
    for (std::size_t at = 0; at < stream->size();) {
        const auto chunk = std::span{*stream}.subspan(at, std::min(kChunk, stream->size() - at));
        const auto sent  = decoding->send(chunk, {}, *axera::Timeout::after(100ms));
        if (!sent) {
            return std::unexpected(sent.error());
        }
        if (*sent == axera::Delivery::accepted) {
            at += chunk.size();
        }
        // Keep the output moving so the decoder always has frame buffers.
        for (;;) {
            const auto more = collect(axera::Timeout::poll());
            if (!more) {
                return std::unexpected(more.error());
            }
            if (!*more) {
                break;
            }
        }
    }
    if (const auto finished = decoding->finish(*axera::Timeout::after(1s)); !finished) {
        return std::unexpected(finished.error());
    }
    while (!ended) {
        const auto more = collect(*axera::Timeout::after(500ms));
        if (!more) {
            return std::unexpected(more.error());
        }
        if (!*more && !ended) {
            return std::unexpected(std::string{"the decoder stopped without signalling the end of the stream"});
        }
    }
    const auto elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();

    std::string report = std::format("{}: {} {}x{} ({} reference frames, {}-bit)\n", in_path, hevc ? "H.265" : "H.264",
                                     info->picture.width, info->picture.height, info->reference_frames,
                                     info->luma_bit_depth);
    report += std::format("decoded {} pictures from {} B in {} B chunks, {:.1f} pictures/s\n", tally.pictures,
                          stream->size(), kChunk, tally.pictures / elapsed);
    report += std::format("mean luma: first picture {:.1f}, last {:.1f}\n", tally.first_luma_mean, tally.last_luma_mean);
    if (out_path) {
        report += std::format("raw NV12 written to {}\n", *out_path);
    }
    return report;
}

/// The one place `argv` becomes a sized view.
std::span<char* const> arguments(int argc, char** argv) noexcept {
#pragma clang unsafe_buffer_usage begin
    return {argv, static_cast<std::size_t>(argc)};
#pragma clang unsafe_buffer_usage end
}

} // namespace

int main(int argc, char** argv) {
    const auto args = arguments(argc, argv);
    if (args.size() < 2) {
        std::cerr << "usage: axera_vdec_decode_stream <in.h264|in.h265> [out.nv12]\n";
        return EXIT_FAILURE;
    }
    const auto result = run(args[1], args.size() > 2 ? std::optional<std::string_view>{args[2]} : std::nullopt);
    if (!result) {
        std::cerr << result.error() << '\n';
        return EXIT_FAILURE;
    }
    std::cout << *result;
    return EXIT_SUCCESS;
}
