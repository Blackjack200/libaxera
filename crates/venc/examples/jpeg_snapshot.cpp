// Take JPEG snapshots of a frame two ways:
//   1. one-shot (`Venc::encode_jpeg`) with an embedded thumbnail, which is
//      then extracted again;
//   2. through a JPEG channel, with EXIF metadata attached to the frame.
//
//   axera_venc_jpeg_snapshot [output directory]
//
// Writes snapshot.jpg, thumbnail.jpg and exif.jpg.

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
#include <span>
#include <string>
#include <string_view>

namespace {

using namespace std::chrono_literals;
namespace venc = axera::venc;

constexpr std::uint32_t kWidth  = 1920;
constexpr std::uint32_t kHeight = 1080;

/// A colourful still: luma rings around the centre, chroma quadrants.
std::expected<axera::Frame, std::string> still(const axera::Sys& sys, const axera::ImageLayout& layout) {
    auto buffer = axera::CachedBuffer::allocate(sys, layout.total_bytes(), "example_jpeg");
    if (!buffer) {
        return std::unexpected(buffer.error());
    }
    const auto bytes = buffer->bytes();
    const auto y     = layout.planes()[0];
    const auto uv    = layout.planes()[1];
    for (std::uint32_t r = 0; r < kHeight; ++r) {
        for (std::uint32_t c = 0; c < kWidth; ++c) {
            const std::int64_t dx = std::int64_t{c} - kWidth / 2;
            const std::int64_t dy = std::int64_t{r} - kHeight / 2;
            const auto ring       = static_cast<std::uint64_t>(dx * dx + dy * dy) / 2000 % 2;
            bytes[y.offset + std::size_t{r} * y.stride + c] = std::byte{static_cast<std::uint8_t>(ring == 0 ? 60 : 200)};
        }
    }
    for (std::uint32_t r = 0; r < kHeight / 2; ++r) {
        for (std::uint32_t c = 0; c < kWidth; c += 2) {
            const bool right = c >= kWidth / 2;
            const bool lower = r >= kHeight / 4;
            bytes[uv.offset + std::size_t{r} * uv.stride + c]     = std::byte{static_cast<std::uint8_t>(right ? 200 : 60)};
            bytes[uv.offset + std::size_t{r} * uv.stride + c + 1] = std::byte{static_cast<std::uint8_t>(lower ? 200 : 60)};
        }
    }
    if (auto flushed = buffer->flush(); !flushed) {
        return std::unexpected(flushed.error());
    }
    return axera::Frame::in_buffer(sys, *buffer, layout);
}

std::expected<void, std::string> write_file(const std::string& path, std::span<const std::byte> bytes) {
    std::ofstream out{path, std::ios::binary};
    out.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    if (!out) {
        return std::unexpected(std::format("cannot write {}", path));
    }
    return {};
}

std::expected<std::string, std::string> run(std::string_view dir) {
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
        return std::unexpected(std::string{"no layout for 1920x1080 NV12"});
    }
    const auto frame = still(*sys, *layout);
    if (!frame) {
        return std::unexpected(frame.error());
    }
    std::string report;

    // 1. One shot, into a CMM buffer the caller owns.
    const auto out = axera::CachedBuffer::allocate(*sys, 2U << 20U, "example_jpeg_out");
    if (!out) {
        return std::unexpected(out.error());
    }
    const auto jpeg = encoder->encode_jpeg(*frame, *out, {.qfactor = 85}, venc::Size{320, 180});
    if (!jpeg) {
        return std::unexpected(jpeg.error());
    }
    if (auto ok = jpeg->invalidate(); !ok) { // before the CPU reads the encoder's output
        return std::unexpected(ok.error());
    }
    if (auto ok = write_file(std::format("{}/snapshot.jpg", dir), jpeg->bytes()); !ok) {
        return std::unexpected(ok.error());
    }
    const auto thumbnail = encoder->jpeg_thumbnail(jpeg->bytes());
    if (!thumbnail) {
        return std::unexpected(thumbnail.error());
    }
    if (!*thumbnail) {
        return std::unexpected(std::string{"the snapshot carries no thumbnail"});
    }
    if (auto ok = write_file(std::format("{}/thumbnail.jpg", dir), **thumbnail); !ok) {
        return std::unexpected(ok.error());
    }
    report += std::format("one-shot: {}x{} snapshot {} B with a 320x180 thumbnail of {} B\n", kWidth, kHeight,
                          jpeg->size(), (*thumbnail)->size());

    // 2. A JPEG channel; EXIF travels with the frame it describes.
    const auto channel = venc::JpegChannel::create(
        *encoder, {.mode = venc::JpegMode::still(), .settings = {.picture = {kWidth, kHeight}}});
    if (!channel) {
        return std::unexpected(channel.error());
    }
    if (auto ok = channel->set_jpeg_params({.qfactor = 90}); !ok) {
        return std::unexpected(ok.error());
    }
    venc::Exif exif;
    exif.image.make      = "libaxera";
    exif.image.model     = "AX650 example";
    exif.image.software  = "jpeg_snapshot";
    exif.image.date_time = "2026:09:22 12:00:00";
    const auto encoding  = channel->start();
    if (!encoding) {
        return std::unexpected(encoding.error());
    }
    if (const auto sent = encoding->send(*frame, {.exif = exif}, *axera::Timeout::after(1s)); !sent) {
        return std::unexpected(sent.error());
    }
    const auto packet = channel->receive(*axera::Timeout::after(2s));
    if (!packet || !*packet) {
        return std::unexpected(packet ? std::string{"no JPEG from the channel"} : packet.error());
    }
    if (auto ok = write_file(std::format("{}/exif.jpg", dir), (*packet)->bytes()); !ok) {
        return std::unexpected(ok.error());
    }
    report += std::format("channel: {} B with EXIF (make \"{}\", model \"{}\")\n", (*packet)->bytes().size(),
                          exif.image.make, exif.image.model);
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
    const auto result = run(args.size() > 1 ? std::string_view{args[1]} : std::string_view{"."});
    if (!result) {
        std::cerr << result.error() << '\n';
        return EXIT_FAILURE;
    }
    std::cout << *result;
    return EXIT_SUCCESS;
}
