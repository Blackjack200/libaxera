// One-shot IVPS engines: crop the middle of a synthetic 1920x1080 NV12
// colour-bar image, scale it to 640x360 on VPP, convert it to packed RGB on
// TDP, and optionally write the result as a PPM.
//
//   axera_ivps_resize_csc [out.ppm]

#include <axera/frame/format.hpp>
#include <axera/frame/frame.hpp>
#include <axera/ivps/ivps.hpp>
#include <axera/ivps/types.hpp>
#include <axera/sys/cmm.hpp>
#include <axera/sys/sys.hpp>

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cstddef>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <expected>
#include <format>
#include <fstream>
#include <iostream>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>

namespace {

namespace ivps = axera::ivps;
using axera::Frame;
using axera::ImageLayout;
using axera::PixelFormat;
using axera::UncachedBuffer;

struct Yuv {
    std::uint8_t y, u, v;
};

/// BT.601 limited-range colour bars: white, yellow, cyan, green, magenta, red, blue, black.
constexpr std::array<Yuv, 8> kBars{{
    {235, 128, 128}, {210, 16, 146}, {170, 166, 16}, {145, 54, 34},
    {106, 202, 222}, {81, 90, 240},  {41, 240, 110}, {16, 128, 128},
}};

struct Image {
    UncachedBuffer buffer;
    Frame frame;
};

std::expected<Image, std::string> allocate(const axera::Sys& sys, PixelFormat format, std::uint32_t w, std::uint32_t h,
                                           axera::StrideAlignment align) {
    const auto layout = ImageLayout::create(format, w, h, align);
    if (!layout) {
        return std::unexpected(std::format("no layout for {}x{}", w, h));
    }
    auto buffer = UncachedBuffer::allocate(sys, layout->total_bytes(), "ex_ivps_resize_csc");
    if (!buffer) {
        return std::unexpected(buffer.error());
    }
    auto frame = Frame::in_buffer(sys, *buffer, *layout);
    if (!frame) {
        return std::unexpected(frame.error());
    }
    return Image{*buffer, *frame};
}

/// Eight vertical bars across the frame.
void paint_bars(Image& img) {
    const auto& luma   = img.frame.planes()[0];
    const auto& chroma = img.frame.planes()[1];
    const std::size_t base_uv =
        static_cast<std::size_t>(std::to_underlying(chroma.phys) - std::to_underlying(luma.phys));
    const std::uint32_t w = img.frame.width();
    const std::uint32_t h = img.frame.height();
    auto bytes            = img.buffer.bytes();
    for (std::uint32_t y = 0; y < h; ++y) {
        for (std::uint32_t x = 0; x < w; ++x) {
            const Yuv c = kBars.at(std::size_t{x} * kBars.size() / w);
            bytes[std::size_t{y} * luma.stride + x] = std::byte{c.y};
            if (y % 2 == 0 && x % 2 == 0) {
                const std::size_t at = base_uv + std::size_t{y / 2} * chroma.stride + x;
                bytes[at]            = std::byte{c.u};
                bytes[at + 1]        = std::byte{c.v};
            }
        }
    }
}

std::expected<void, std::string> write_ppm(const Image& rgb, std::string_view path) {
    std::ofstream out{std::string{path}, std::ios::binary};
    if (!out) {
        return std::unexpected(std::format("cannot open {}", path));
    }
    const std::uint32_t w = rgb.frame.width();
    const std::uint32_t h = rgb.frame.height();
    const std::size_t row = std::size_t{rgb.frame.planes()[0].stride} * 3;
    out << "P6\n" << w << ' ' << h << "\n255\n";
    const auto bytes = std::as_const(rgb.buffer).bytes();
    std::string line(std::size_t{w} * 3, '\0');
    for (std::uint32_t y = 0; y < h; ++y) {
        const auto px = bytes.subspan(y * row, std::size_t{w} * 3);
        for (std::size_t i = 0; i < px.size(); i += 3) { // B, G, R in memory; R, G, B in PPM
            line[i]     = std::bit_cast<char>(px[i + 2]);
            line[i + 1] = std::bit_cast<char>(px[i + 1]);
            line[i + 2] = std::bit_cast<char>(px[i]);
        }
        out.write(line.data(), static_cast<std::streamsize>(line.size()));
    }
    return out ? std::expected<void, std::string>{} : std::unexpected(std::format("writing {} failed", path));
}

template <typename F>
std::expected<double, std::string> timed(F&& f) {
    const auto t0 = std::chrono::steady_clock::now();
    if (auto ok = f(); !ok) {
        return std::unexpected(ok.error());
    }
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

std::expected<std::string, std::string> run(std::optional<std::string_view> ppm) {
    const auto sys = axera::Sys::acquire();
    if (!sys) {
        return std::unexpected(sys.error());
    }
    const auto ivps = ivps::Ivps::acquire(*sys);
    if (!ivps) {
        return std::unexpected(ivps.error());
    }

    auto src = allocate(*sys, PixelFormat::yuv420_semiplanar, 1920, 1080, axera::StrideAlignment::x128);
    auto mid = allocate(*sys, PixelFormat::yuv420_semiplanar, 640, 360, axera::StrideAlignment::x128);
    auto rgb = allocate(*sys, PixelFormat::rgb888, 640, 360, axera::StrideAlignment::x16);
    if (!src || !mid || !rgb) {
        return std::unexpected(!src ? src.error() : !mid ? mid.error() : rgb.error());
    }
    paint_bars(*src);

    // The middle half of the width: bars 2..5 (cyan, green, magenta, red).
    const Frame cropped = src->frame.with_meta({.crop = axera::Rect{480, 270, 960, 540}});
    const auto resize   = timed([&] { return ivps->vpp().crop_resize(cropped, mid->frame, ivps::AspectRatio::stretch()); });
    if (!resize) {
        return std::unexpected(resize.error());
    }
    const auto csc = timed([&] { return ivps->tdp().csc(mid->frame, rgb->frame); });
    if (!csc) {
        return std::unexpected(csc.error());
    }

    std::string report = std::format("VPP crop+resize 960x540 -> 640x360: {:.2f} ms\n", *resize);
    report += std::format("TDP csc NV12 -> RGB888: {:.2f} ms\n", *csc);
    const std::size_t row = std::size_t{rgb->frame.planes()[0].stride} * 3;
    const auto bytes      = std::as_const(rgb->buffer).bytes();
    struct Bar {
        std::string_view name;
        std::array<int, 3> rgb;
    };
    constexpr std::array<Bar, 4> bars{{
        {"cyan", {0, 255, 255}}, {"green", {0, 255, 0}}, {"magenta", {255, 0, 255}}, {"red", {255, 0, 0}},
    }};
    for (std::size_t bar = 0; bar < bars.size(); ++bar) {
        const std::size_t x  = bar * 160 + 80; // centre of each of the four output bars
        const std::size_t at = 180 * row + x * 3;
        // AX_FORMAT_RGB888 is stored B, G, R (measured on AX650).
        const std::array<int, 3> got{std::to_integer<int>(bytes[at + 2]), std::to_integer<int>(bytes[at + 1]),
                                     std::to_integer<int>(bytes[at])};
        report += std::format("  {:<8} RGB = ({:3}, {:3}, {:3})\n", bars.at(bar).name, got[0], got[1], got[2]);
        for (std::size_t ch = 0; ch < 3; ++ch) {
            if (std::abs(got.at(ch) - bars.at(bar).rgb.at(ch)) > 48) {
                return std::unexpected(report + std::format("{} bar has the wrong colour", bars.at(bar).name));
            }
        }
    }
    if (ppm) {
        if (auto written = write_ppm(*rgb, *ppm); !written) {
            return std::unexpected(written.error());
        }
        report += std::format("wrote {}\n", *ppm);
    }
    return report;
}

} // namespace

int main(int argc, char** argv) {
    // The one place argv's bound comes from the C runtime's contract.
#pragma clang unsafe_buffer_usage begin
    const std::span<char*> args{argv, static_cast<std::size_t>(argc)};
#pragma clang unsafe_buffer_usage end
    const std::optional<std::string_view> ppm =
        args.size() > 1 ? std::optional<std::string_view>{args[1]} : std::nullopt;
    const auto result = run(ppm);
    if (!result) {
        std::cerr << result.error() << '\n';
        return EXIT_FAILURE;
    }
    std::cout << *result;
    return EXIT_SUCCESS;
}
