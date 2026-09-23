// Encode a synthetic moving test pattern to an H.264 Annex-B file at a
// constant bit rate, then report what the stream contains.
//
//   axera_venc_encode_h264 [out.h264] [frames]
//
// The file plays with any H.264 player (ffplay -f h264 out.h264).

#include <axera/frame/format.hpp>
#include <axera/frame/frame.hpp>
#include <axera/sys/cmm.hpp>
#include <axera/sys/sys.hpp>
#include <axera/sys/timeout.hpp>
#include <axera/venc/types.hpp>
#include <axera/venc/venc.hpp>

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <expected>
#include <format>
#include <fstream>
#include <iostream>
#include <map>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>

namespace {

using namespace std::chrono_literals;
namespace venc = axera::venc;

constexpr std::uint32_t kWidth  = 1280;
constexpr std::uint32_t kHeight = 720;
constexpr float kFps            = 30.0F;

/// Frame `k` of the pattern: a diagonal luma ramp scrolling right, a bright
/// box bouncing across it, and chroma bars. Written through a cached mapping
/// and flushed, the fastest way for the CPU to fill a frame.
std::expected<axera::Frame, std::string> pattern(const axera::Sys& sys, const axera::ImageLayout& layout,
                                                 std::uint32_t k) {
    auto buffer = axera::CachedBuffer::allocate(sys, layout.total_bytes(), "example_encode_h264");
    if (!buffer) {
        return std::unexpected(buffer.error());
    }
    const auto bytes        = buffer->bytes();
    const auto y            = layout.planes()[0];
    const auto uv           = layout.planes()[1];
    const std::uint32_t box = (k * 8) % (kWidth - 128);
    for (std::uint32_t r = 0; r < kHeight; ++r) {
        for (std::uint32_t c = 0; c < kWidth; ++c) {
            const bool in_box = c >= box && c < box + 128 && r >= 296 && r < 424;
            bytes[y.offset + std::size_t{r} * y.stride + c] =
                std::byte{static_cast<std::uint8_t>(in_box ? 235 : (c + r + 4 * k) / 8 % 200 + 16)};
        }
    }
    for (std::uint32_t r = 0; r < kHeight / 2; ++r) {
        for (std::uint32_t c = 0; c < kWidth; c += 2) {
            const auto bar = static_cast<std::uint8_t>(c / 160 * 28);
            bytes[uv.offset + std::size_t{r} * uv.stride + c]     = std::byte{static_cast<std::uint8_t>(16 + bar)};
            bytes[uv.offset + std::size_t{r} * uv.stride + c + 1] = std::byte{static_cast<std::uint8_t>(240 - bar)};
        }
    }
    if (auto flushed = buffer->flush(); !flushed) {
        return std::unexpected(flushed.error());
    }
    const auto pts = axera::PtsClock::time_point{std::chrono::microseconds{std::int64_t{k} * 33'333}};
    return axera::Frame::in_buffer(sys, *buffer, layout, {.pts = pts, .sequence = k});
}

std::expected<std::string, std::string> run(std::string_view path, std::uint32_t frames) {
    const auto sys = axera::Sys::acquire();
    if (!sys) {
        return std::unexpected(sys.error());
    }
    const auto encoder = venc::Venc::acquire(*sys);
    if (!encoder) {
        return std::unexpected(encoder.error());
    }
    const auto layout = axera::ImageLayout::create(axera::PixelFormat::yuv420_semiplanar, kWidth, kHeight);
    if (!layout) {
        return std::unexpected(std::string{"no layout for 1280x720 NV12"});
    }

    // The pattern is simple: at 2 Mbps the encoder hits its minimum QP and
    // undershoots (measured ~770 kbps), so ask for a rate it can hold.
    constexpr std::uint32_t kbps = 500;
    const auto channel           = venc::VideoChannel::create(
        *encoder, {.codec      = venc::VideoCodec::h264(venc::H264Profile::high, venc::H264Level::l4_1),
                             .settings   = {.picture = {kWidth, kHeight}},
                             .rate       = venc::VideoRateControl::cbr({.gop = 30, .kbps = kbps}),
                             .frame_rate = {kFps, kFps}});
    if (!channel) {
        return std::unexpected(channel.error());
    }
    std::ofstream out{std::string{path}, std::ios::binary};
    if (!out) {
        return std::unexpected(std::format("cannot write {}", path));
    }

    const auto encoding = channel->start();
    if (!encoding) {
        return std::unexpected(encoding.error());
    }
    std::size_t total = 0;
    std::uint32_t idr = 0;
    std::map<std::uint32_t, std::uint32_t> nal_types;
    const auto started = std::chrono::steady_clock::now();
    for (std::uint32_t k = 0; k < frames; ++k) {
        const auto frame = pattern(*sys, *layout, k);
        if (!frame) {
            return std::unexpected(frame.error());
        }
        // One frame in flight at a time: send, then take its packet.
        const auto sent = encoding->send(*frame, *axera::Timeout::after(1s));
        if (!sent) {
            return std::unexpected(sent.error());
        }
        const auto packet = channel->receive(*axera::Timeout::after(2s));
        if (!packet) {
            return std::unexpected(packet.error());
        }
        if (!*packet) {
            return std::unexpected(std::format("no packet for frame {}", k));
        }
        const auto bytes = (*packet)->bytes();
        out.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
        total += bytes.size();
        idr += (*packet)->picture_type() == venc::PictureType::intra ? 1U : 0U;
        for (const venc::Nalu& n : (*packet)->nalus()) {
            ++nal_types[n.type];
        }
    }
    const auto elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();

    std::string report = std::format("wrote {} frames of {}x{} H.264 to {}: {} B, {} IDR\n", frames, kWidth, kHeight,
                                     path, total, idr);
    report += std::format("bit rate {:.0f} kbps (target {}), {:.1f} frames/s including pattern generation\n",
                          static_cast<double>(total) * 8.0 / 1000.0 / (frames / static_cast<double>(kFps)), kbps,
                          frames / elapsed);
    report += "NAL units:";
    for (const auto& [type, count] : nal_types) {
        const std::string_view name = type == 7 ? "SPS" : type == 8 ? "PPS" : type == 5 ? "IDR" : type == 1 ? "P" : "?";
        report += std::format(" {}={}", name, count);
    }
    report += '\n';
    return report;
}

/// The one place `argv` becomes a sized view.
std::span<char* const> arguments(int argc, char** argv) noexcept {
#pragma clang unsafe_buffer_usage begin
    return {argv, static_cast<std::size_t>(argc)};
#pragma clang unsafe_buffer_usage end
}

/// A positive decimal count, `nullopt` for anything else.
std::optional<std::uint32_t> count_of(std::string_view text) noexcept {
    if (text.empty() || text.size() > 9) {
        return std::nullopt;
    }
    std::uint32_t value = 0;
    for (const char ch : text) {
        if (ch < '0' || ch > '9') {
            return std::nullopt;
        }
        value = value * 10 + static_cast<std::uint32_t>(ch - '0');
    }
    return value == 0 ? std::nullopt : std::optional{value};
}

} // namespace

int main(int argc, char** argv) {
    const auto args             = arguments(argc, argv);
    const std::string_view path = args.size() > 1 ? std::string_view{args[1]} : std::string_view{"out.h264"};
    const auto frames           = args.size() > 2 ? count_of(args[2]) : std::optional<std::uint32_t>{150};
    if (!frames) {
        std::cerr << "usage: axera_venc_encode_h264 [out.h264] [frames > 0]\n";
        return EXIT_FAILURE;
    }
    const auto result = run(path, *frames);
    if (!result) {
        std::cerr << result.error() << '\n';
        return EXIT_FAILURE;
    }
    std::cout << *result;
    return EXIT_SUCCESS;
}
