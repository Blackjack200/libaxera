// Encode a scene that alternates between still and busy stretches as H.265
// with a variable bit rate, and show how the rate follows the content: the
// still seconds cost almost nothing, the busy ones rise toward the cap. A
// select group waits on the channel, as a multi-channel application would.
//
// Measured: the cap bounds the rate loosely. A cut from still to pure noise
// overshot it ~8x for the first second, and texture with per-frame grain
// ran at ~1.6x; the clean moving texture used here stays close to it.
//
//   axera_venc_encode_h265_vbr [out.h265]

#include <axera/frame/format.hpp>
#include <axera/frame/frame.hpp>
#include <axera/sys/cmm.hpp>
#include <axera/sys/sys.hpp>
#include <axera/sys/timeout.hpp>
#include <axera/venc/types.hpp>
#include <axera/venc/venc.hpp>

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <expected>
#include <format>
#include <fstream>
#include <iostream>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace {

using namespace std::chrono_literals;
namespace venc = axera::venc;

constexpr std::uint32_t kWidth   = 1280;
constexpr std::uint32_t kHeight  = 720;
constexpr float kFps             = 30.0F;
constexpr std::uint32_t kSeconds = 6;
constexpr std::uint32_t kCapKbps = 3000;

/// One second of still picture, then one second of noise, alternating.
[[nodiscard]] bool busy(std::uint32_t k) { return (k / static_cast<std::uint32_t>(kFps)) % 2 == 1; }

std::expected<axera::Frame, std::string> scene(const axera::Sys& sys, const axera::ImageLayout& layout,
                                               std::uint32_t k) {
    auto buffer = axera::CachedBuffer::allocate(sys, layout.total_bytes(), "example_encode_h265");
    if (!buffer) {
        return std::unexpected(buffer.error());
    }
    const auto bytes = buffer->bytes();
    const auto y     = layout.planes()[0];
    const auto uv    = layout.planes()[1];
    for (std::uint32_t r = 0; r < kHeight; ++r) {
        for (std::uint32_t c = 0; c < kWidth; ++c) {
            const std::uint32_t base = (c / 64 + r / 64) % 2 == 0 ? 60 : 180; // checkerboard
            // Busy: fine diagonal stripes scrolling 3 px per frame.
            const std::uint32_t stripes = ((c + 3 * k) / 3 + r / 5) % 2 == 0 ? 40 : 0;
            const std::uint32_t v       = busy(k) ? base + stripes : base;
            bytes[y.offset + std::size_t{r} * y.stride + c] = std::byte{static_cast<std::uint8_t>(std::min(v, 235U))};
        }
    }
    for (std::uint32_t r = 0; r < kHeight / 2; ++r) {
        for (std::uint32_t c = 0; c < kWidth; ++c) {
            bytes[uv.offset + std::size_t{r} * uv.stride + c] = std::byte{128};
        }
    }
    if (auto flushed = buffer->flush(); !flushed) {
        return std::unexpected(flushed.error());
    }
    return axera::Frame::in_buffer(sys, *buffer, layout, {.sequence = k});
}

std::expected<std::string, std::string> run(std::string_view path) {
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
    const auto channel = venc::VideoChannel::create(
        *encoder, {.codec      = venc::VideoCodec::h265(),
                   .settings   = {.picture = {kWidth, kHeight}},
                   .rate       = venc::VideoRateControl::vbr({.gop = 60, .max_kbps = kCapKbps}),
                   .frame_rate = {kFps, kFps}});
    if (!channel) {
        return std::unexpected(channel.error());
    }
    // Select groups are numbered by the application; 7 is arbitrary.
    const auto group = venc::SelectGroup::create(*encoder, 7);
    if (!group) {
        return std::unexpected(group.error());
    }
    const auto membership = group->add(*channel);
    if (!membership) {
        return std::unexpected(membership.error());
    }
    std::ofstream out{std::string{path}, std::ios::binary};
    if (!out) {
        return std::unexpected(std::format("cannot write {}", path));
    }

    const auto encoding = channel->start();
    if (!encoding) {
        return std::unexpected(encoding.error());
    }
    std::vector<std::size_t> bytes_per_second(kSeconds, 0);
    for (std::uint32_t k = 0; k < kSeconds * static_cast<std::uint32_t>(kFps); ++k) {
        const auto frame = scene(*sys, *layout, k);
        if (!frame) {
            return std::unexpected(frame.error());
        }
        if (const auto sent = encoding->send(*frame, *axera::Timeout::after(1s)); !sent) {
            return std::unexpected(sent.error());
        }
        const auto ready = group->wait(*axera::Timeout::after(2s));
        if (!ready) {
            return std::unexpected(ready.error());
        }
        if (!*ready) {
            return std::unexpected(std::format("no packet ready for frame {}", k));
        }
        const auto packet = channel->receive(axera::Timeout::poll());
        if (!packet || !*packet) {
            return std::unexpected(packet ? std::string{"select reported a packet that was not there"} : packet.error());
        }
        const auto bytes = (*packet)->bytes();
        out.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
        bytes_per_second.at(k / static_cast<std::uint32_t>(kFps)) += bytes.size();
    }

    std::string report = std::format("wrote {} s of {}x{} H.265 VBR (cap {} kbps) to {}\n", kSeconds, kWidth, kHeight,
                                     kCapKbps, path);
    for (std::uint32_t s = 0; s < kSeconds; ++s) {
        const std::size_t kbps = bytes_per_second[s] * 8 / 1000;
        report += std::format("  second {}: {:>5} kbps ({:.2f} x cap)  {}\n", s, kbps,
                              static_cast<double>(kbps) / kCapKbps,
                              busy(s * static_cast<std::uint32_t>(kFps)) ? "moving texture" : "still");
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
    const auto args   = arguments(argc, argv);
    const auto result = run(args.size() > 1 ? std::string_view{args[1]} : std::string_view{"out.h265"});
    if (!result) {
        std::cerr << result.error() << '\n';
        return EXIT_FAILURE;
    }
    std::cout << *result;
    return EXIT_SUCCESS;
}
