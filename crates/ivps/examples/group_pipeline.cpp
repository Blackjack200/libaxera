// An IVPS group with two output channels: a 1280x720 NV12 stream scaled on
// TDP and a 320x180 RGB888 preview scaled and converted on VPP. Frames are
// sent with a PTS and sequence number and received from both channels; the
// annotations travel with the pixels.
//
//   axera_ivps_group_pipeline [frame count, default 30]

#include <axera/frame/format.hpp>
#include <axera/frame/frame.hpp>
#include <axera/ivps/group.hpp>
#include <axera/ivps/ivps.hpp>
#include <axera/sys/cmm.hpp>
#include <axera/sys/sys.hpp>
#include <axera/sys/timeout.hpp>

#include <algorithm>
#include <array>
#include <charconv>
#include <memory>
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
#include <utility>
#include <vector>

namespace {

namespace ivps = axera::ivps;
using namespace std::chrono_literals;
using axera::Frame;
using axera::PixelFormat;
using axera::Timeout;

constexpr std::uint32_t kW = 1920;
constexpr std::uint32_t kH = 1080;

ivps::FilterOutput output(std::uint32_t w, std::uint32_t h, PixelFormat format, std::uint32_t align) {
    return {.width = w, .height = h, .stride = (w + align - 1) / align * align, .format = format};
}

ivps::GroupConfig two_channels() {
    return {
        .input   = {},
        .outputs = {
            ivps::OutputChannel{
                .pipe       = {.first = ivps::Filter::tdp(output(1280, 720, PixelFormat::yuv420_semiplanar, 128))},
                .fifo_depth = 2,
                .pool       = ivps::PoolSource::private_frames(4),
            },
            ivps::OutputChannel{
                .pipe       = {.first = ivps::Filter::on(ivps::FilterEngine::vpp,
                                                         output(320, 180, PixelFormat::rgb888, 16))},
                .fifo_depth = 2,
                .pool       = ivps::PoolSource::private_frames(4),
            },
        },
        .pool = ivps::PoolSource::private_frames(4),
    };
}

/// A 1920x1080 NV12 frame whose luma is a moving vertical band at `phase`.
std::expected<Frame, std::string> band_frame(const axera::Sys& sys, std::uint32_t phase) {
    const auto layout = axera::ImageLayout::create(PixelFormat::yuv420_semiplanar, kW, kH, axera::StrideAlignment::x128);
    if (!layout) {
        return std::unexpected("no NV12 layout");
    }
    auto buffer = axera::UncachedBuffer::allocate(sys, layout->total_bytes(), "ex_ivps_group");
    if (!buffer) {
        return std::unexpected(buffer.error());
    }
    auto bytes              = buffer->bytes();
    const std::uint32_t lo  = (phase * 64) % kW;
    const std::size_t luma  = std::size_t{layout->stride()} * kH;
    for (std::uint32_t y = 0; y < kH; ++y) {
        for (std::uint32_t x = 0; x < kW; ++x) {
            const bool in_band = x >= lo && x < lo + 256;
            bytes[std::size_t{y} * layout->stride() + x] = std::byte{in_band ? std::uint8_t{220} : std::uint8_t{40}};
        }
    }
    std::ranges::fill(bytes.subspan(luma), std::byte{128});
    return Frame::in_buffer(sys, *buffer, *layout);
}

std::expected<std::string, std::string> run(std::uint32_t count) {
    const auto sys = axera::Sys::acquire();
    if (!sys) {
        return std::unexpected(sys.error());
    }
    const auto module = ivps::Ivps::acquire(*sys);
    if (!module) {
        return std::unexpected(module.error());
    }
    const auto group = ivps::Group::create(*module, two_channels());
    if (!group) {
        return std::unexpected(group.error());
    }

    // Two source frames alternate; the band moves between them.
    std::vector<Frame> sources;
    for (std::uint32_t k = 0; k < 2; ++k) {
        auto f = band_frame(*sys, k * 7);
        if (!f) {
            return std::unexpected(f.error());
        }
        sources.push_back(*f);
    }

    std::string report;
    std::array<std::uint32_t, 2> received{};
    std::array<std::uint64_t, 2> last_sequence{};
    const auto t0 = std::chrono::steady_clock::now();
    for (std::uint32_t n = 0; n < count; ++n) {
        const auto pts = axera::PtsClock::time_point{std::chrono::microseconds{n * 33'333}};
        const Frame f  = sources.at(n % 2).with_meta({.pts = pts, .sequence = n});
        const auto delivery = group->send(f, *Timeout::after(1s));
        if (!delivery) {
            return std::unexpected(delivery.error());
        }
        if (*delivery != axera::Delivery::accepted) {
            return std::unexpected(std::format("frame {} refused: input queue full", n));
        }
        for (std::size_t c = 0; c < 2; ++c) {
            const auto out = group->channel(c)->receive(*Timeout::after(1s));
            if (!out) {
                return std::unexpected(out.error());
            }
            if (!out->has_value()) {
                return std::unexpected(std::format("channel {} produced nothing for frame {}", c, n));
            }
            const Frame& got = **out;
            if (got.meta().sequence != n || got.meta().pts != pts) {
                return std::unexpected(std::format("channel {}: frame {} came back as sequence {}", c, n,
                                                   got.meta().sequence));
            }
            if (n == 0) {
                report += std::format("channel {}: {}x{} format 0x{:02X}, {} plane(s), stride {}\n", c, got.width(),
                                      got.height(), std::to_underlying(got.format()), got.planes().size(),
                                      got.planes()[0].stride);
            }
            received.at(c) += 1;
            last_sequence.at(c) = got.meta().sequence;
        }
    }
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    report += std::format("{} frames in {:.1f} ms ({:.1f} fps through both channels)\n", count, ms,
                          count * 1000.0 / ms);
    report += std::format("received {} / {} frames, last sequence {} / {}\n", received[0], received[1],
                          last_sequence[0], last_sequence[1]);
    if (const auto duty = module->duty_cycle()) {
        report += std::format("duty cycle: tdp0 {}% tdp1 {}% vpp {}%\n", duty->tdp0, duty->tdp1, duty->vpp);
    }
    return report;
}

std::optional<std::uint32_t> parse_count(std::string_view text) {
    std::uint32_t value = 0;
    const char* last     = std::to_address(text.end());
    const auto [end, ec] = std::from_chars(std::to_address(text.begin()), last, value);
    if (ec != std::errc{} || end != last || value == 0) {
        return std::nullopt;
    }
    return value;
}

} // namespace

int main(int argc, char** argv) {
    // The one place argv's bound comes from the C runtime's contract.
#pragma clang unsafe_buffer_usage begin
    const std::span<char*> args{argv, static_cast<std::size_t>(argc)};
#pragma clang unsafe_buffer_usage end
    std::uint32_t count = 30;
    if (args.size() > 1) {
        const auto parsed = parse_count(args[1]);
        if (!parsed) {
            std::cerr << "usage: " << args[0] << " [frame count > 0]\n";
            return EXIT_FAILURE;
        }
        count = *parsed;
    }
    const auto result = run(count);
    if (!result) {
        std::cerr << result.error() << '\n';
        return EXIT_FAILURE;
    }
    std::cout << *result;
    return EXIT_SUCCESS;
}
