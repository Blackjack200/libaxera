// Overlays drawn by an IVPS group: a region attached to the channel filter
// draws a rectangle outline, a line, a polygon, a mosaic (privacy mask) and
// an ARGB bitmap (a "logo") on every frame. The last output frame can be
// written as raw NV12 for inspection (e.g. `ffplay -f rawvideo -pix_fmt nv12
// -s 960x540 out.nv12`).
//
//   axera_ivps_osd_overlay [out.nv12]

#include <axera/frame/format.hpp>
#include <axera/frame/frame.hpp>
#include <axera/ivps/group.hpp>
#include <axera/ivps/ivps.hpp>
#include <axera/ivps/types.hpp>
#include <axera/sys/cmm.hpp>
#include <axera/sys/sys.hpp>
#include <axera/sys/timeout.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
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
using namespace std::chrono_literals;
using axera::Frame;
using axera::PixelFormat;
using axera::Timeout;
using axera::UncachedBuffer;

constexpr std::uint32_t kW = 1920, kH = 1080; // input
constexpr std::uint32_t kOw = 960, kOh = 540; // output

/// Input: a luma ramp (so the mosaic has something to flatten), neutral chroma.
std::expected<Frame, std::string> ramp(const axera::Sys& sys) {
    const auto layout = axera::ImageLayout::create(PixelFormat::yuv420_semiplanar, kW, kH, axera::StrideAlignment::x128);
    if (!layout) {
        return std::unexpected("no NV12 layout");
    }
    auto buffer = UncachedBuffer::allocate(sys, layout->total_bytes(), "ex_ivps_osd_src");
    if (!buffer) {
        return std::unexpected(buffer.error());
    }
    auto bytes = buffer->bytes();
    for (std::uint32_t y = 0; y < kH; ++y) {
        for (std::uint32_t x = 0; x < kW; ++x) {
            bytes[std::size_t{y} * layout->stride() + x] = std::byte{static_cast<std::uint8_t>(16 + x / 9)};
        }
    }
    std::ranges::fill(bytes.subspan(std::size_t{layout->stride()} * kH), std::byte{128});
    return Frame::in_buffer(sys, *buffer, *layout);
}

/// A 96x48 ARGB8888 logo: opaque orange with a translucent border.
std::expected<UncachedBuffer, std::string> logo(const axera::Sys& sys) {
    auto buffer = UncachedBuffer::allocate(sys, 96 * 48 * 4, "ex_ivps_osd_logo");
    if (!buffer) {
        return std::unexpected(buffer.error());
    }
    auto px = buffer->bytes();
    for (std::uint32_t y = 0; y < 48; ++y) {
        for (std::uint32_t x = 0; x < 96; ++x) {
            const bool border   = x < 4 || x >= 92 || y < 4 || y >= 44;
            const std::size_t i = (std::size_t{y} * 96 + x) * 4;
            // ARGB8888 is stored little-endian: B, G, R, A.
            px[i]     = std::byte{0x20};
            px[i + 1] = std::byte{0x90};
            px[i + 2] = std::byte{0xFF};
            px[i + 3] = std::byte{border ? std::uint8_t{0x80} : std::uint8_t{0xFF}};
        }
    }
    return *buffer;
}

struct Luma {
    const Frame& frame;
    std::span<const std::byte> y;

    [[nodiscard]] int at(std::uint32_t x, std::uint32_t row) const {
        return std::to_integer<int>(y[std::size_t{row} * frame.planes()[0].stride + x]);
    }
};

std::expected<void, std::string> write_nv12(const Frame& f, std::span<const axera::UncachedBuffer> planes,
                                            std::string_view path) {
    std::ofstream out{std::string{path}, std::ios::binary};
    if (!out) {
        return std::unexpected(std::format("cannot open {}", path));
    }
    for (std::size_t p = 0; p < 2; ++p) {
        const auto& plane = f.planes()[p];
        const auto bytes  = planes[p].bytes();
        for (std::uint32_t r = 0; r < plane.rows; ++r) {
            const auto line = bytes.subspan(std::size_t{r} * plane.stride, f.width());
            out.write(reinterpret_cast<const char*>(line.data()), static_cast<std::streamsize>(line.size()));
        }
    }
    return out ? std::expected<void, std::string>{} : std::unexpected(std::format("writing {} failed", path));
}

std::expected<std::string, std::string> run(std::optional<std::string_view> dump) {
    const auto sys = axera::Sys::acquire();
    if (!sys) {
        return std::unexpected(sys.error());
    }
    const auto module = ivps::Ivps::acquire(*sys);
    if (!module) {
        return std::unexpected(module.error());
    }
    const ivps::GroupConfig config{
        .input   = {},
        .outputs = {ivps::OutputChannel{
            .pipe       = {.first = ivps::Filter::tdp({.width = kOw, .height = kOh, .stride = 1024,
                                                       .format = PixelFormat::yuv420_semiplanar})},
            .fifo_depth = 2,
            .pool       = ivps::PoolSource::private_frames(3),
        }},
        .pool = ivps::PoolSource::private_frames(3),
    };
    const auto group = ivps::Group::create(*module, config);
    if (!group) {
        return std::unexpected(group.error());
    }
    const auto region = ivps::Region::create(*module);
    if (!region) {
        return std::unexpected(region.error());
    }
    // Attached while this handle lives; detached when it goes out of scope.
    const auto attachment = region->attach(group->channel(0)->filter(ivps::Slot::first));
    if (!attachment) {
        return std::unexpected(attachment.error());
    }

    const auto logo_pixels = logo(*sys);
    if (!logo_pixels) {
        return std::unexpected(logo_pixels.error());
    }
    const auto bitmap = ivps::OsdBitmap::image(*logo_pixels, PixelFormat::argb8888, 96, 48, {840, 20}, 255);
    const std::array<axera::Point, 5> pentagon{{{600, 300}, {680, 260}, {760, 300}, {730, 400}, {630, 400}}};
    // Outlined polygons take exactly 4 points; filled ones up to 10.
    const auto polygon = ivps::RegionShape::polygon(pentagon, 3, axera::rgb(0, 255, 0), 255, ivps::Fill::solid);
    if (!bitmap || !polygon) {
        return std::unexpected("logo or polygon rejected");
    }
    const std::array shapes{
        ivps::RegionShape::rect({40, 40, 300, 200}, 4, axera::rgb(255, 255, 255), 255),
        ivps::RegionShape::line({40, 300}, {500, 300}, 6, axera::rgb(255, 255, 255), 255),
        *polygon,
        ivps::RegionShape::mosaic({axera::Rect{400, 40, 256, 128}, ivps::MosaicBlock::px32}),
        ivps::RegionShape::osd(*bitmap),
    };
    if (auto updated = region->update({.z_index = 0}, shapes); !updated) {
        return std::unexpected(updated.error());
    }

    const auto src = ramp(*sys);
    if (!src) {
        return std::unexpected(src.error());
    }
    // Double-buffered canvases take effect from a later frame.
    std::optional<Frame> last;
    for (int n = 0; n < 5; ++n) {
        if (auto sent = group->send(*src, *Timeout::after(1s)); !sent) {
            return std::unexpected(sent.error());
        }
        auto out = group->channel(0)->receive(*Timeout::after(1s));
        if (!out) {
            return std::unexpected(out.error());
        }
        if (!out->has_value()) {
            return std::unexpected(std::format("no output for frame {}", n));
        }
        last = **out;
    }

    const auto planes = last->map_planes<axera::Caching::uncached>();
    if (!planes) {
        return std::unexpected(planes.error());
    }
    const Luma luma{*last, std::as_const((*planes)[0]).bytes()};
    std::string report = std::format("output {}x{}\n", last->width(), last->height());
    const auto check = [&](std::string_view what, bool ok) -> std::expected<void, std::string> {
        report += std::format("  {:<34} {}\n", what, ok ? "ok" : "MISSING");
        if (!ok) {
            return std::unexpected(report);
        }
        return {};
    };
    const bool rect_edge = std::ranges::any_of(std::array{38U, 39U, 40U, 41U, 42U}, [&](std::uint32_t x) {
        return luma.at(x, 140) > 200;
    });
    const bool line      = luma.at(250, 300) > 200;
    // Mosaic blocks lie on the frame's 32-pixel grid, not the area's origin
    // (measured): [416, 448) is one whole block of the area at x = 400.
    const bool mosaic = std::abs(luma.at(416, 60) - luma.at(447, 60)) <= 1 && luma.at(448, 60) != luma.at(416, 60);
    const bool logo_seen = std::abs(luma.at(888, 44) - 0x98) < 40; // orange: Y ~ 0.299*255+0.587*144+0.114*32
    const bool ramp_kept = luma.at(100, 500) != luma.at(800, 500);
    // Pure green: Y = 16 + 129 * 255 / 256 = 144 (BT.601 limited range).
    const bool pentagon_edge = std::ranges::any_of(std::array{628U, 629U, 630U, 631U, 632U}, [&](std::uint32_t x) {
        return std::abs(luma.at(x, 398) - 144) < 24;
    });
    for (const auto& [what, ok] : std::array<std::pair<std::string_view, bool>, 6>{{
             {"rectangle outline at x = 40", rect_edge},
             {"line on row 300", line},
             {"pentagon edge near (630, 398)", pentagon_edge},
             {"mosaic flattens 32-pixel blocks", mosaic},
             {"logo drawn at (840, 20)", logo_seen},
             {"ramp elsewhere untouched", ramp_kept},
         }}) {
        if (auto ok2 = check(what, ok); !ok2) {
            return std::unexpected(ok2.error());
        }
    }
    if (dump) {
        if (auto written = write_nv12(*last, *planes, *dump); !written) {
            return std::unexpected(written.error());
        }
        report += std::format("wrote {}\n", *dump);
    }
    return report;
}

} // namespace

int main(int argc, char** argv) {
    // The one place argv's bound comes from the C runtime's contract.
#pragma clang unsafe_buffer_usage begin
    const std::span<char*> args{argv, static_cast<std::size_t>(argc)};
#pragma clang unsafe_buffer_usage end
    const auto result = run(args.size() > 1 ? std::optional<std::string_view>{args[1]} : std::nullopt);
    if (!result) {
        std::cerr << result.error() << '\n';
        return EXIT_FAILURE;
    }
    std::cout << *result;
    return EXIT_SUCCESS;
}
