// Fisheye correction on GDC with the SDK sample's ceiling-mount "two
// panoramas" setup (sample_ivps config/fisheye_top_2p.ini): a synthetic
// 2000x2000 fisheye image of alternating angular sectors is unrolled into two
// 1920x540 panoramas stacked in a 1920x1080 frame. The point queries map
// output pixels back into the fisheye image, and the example checks that the
// corrected pixels carry the source pixels found there.
//
//   axera_ivps_fisheye_dewarp [out.nv12]

#include <axera/frame/format.hpp>
#include <axera/frame/frame.hpp>
#include <axera/ivps/gdc.hpp>
#include <axera/ivps/ivps.hpp>
#include <axera/sys/cmm.hpp>
#include <axera/sys/sys.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <expected>
#include <format>
#include <fstream>
#include <iostream>
#include <numbers>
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

constexpr std::uint16_t kSide  = 2000;
constexpr std::uint32_t kOutW  = 1920;
constexpr std::uint32_t kOutH  = 1080;
constexpr int kSectors         = 12;

struct Image {
    UncachedBuffer buffer;
    Frame frame;

    [[nodiscard]] int luma(std::uint32_t x, std::uint32_t y) const {
        return std::to_integer<int>(std::as_const(buffer).bytes()[std::size_t{y} * frame.planes()[0].stride + x]);
    }
};

std::expected<Image, std::string> nv12(const axera::Sys& sys, std::uint32_t w, std::uint32_t h) {
    const auto layout = ImageLayout::create(PixelFormat::yuv420_semiplanar, w, h, axera::StrideAlignment::x128);
    if (!layout) {
        return std::unexpected(std::format("no layout for {}x{}", w, h));
    }
    auto buffer = UncachedBuffer::allocate(sys, layout->total_bytes(), "ex_ivps_fisheye");
    if (!buffer) {
        return std::unexpected(buffer.error());
    }
    std::ranges::fill(buffer->bytes(), std::byte{128});
    auto frame = Frame::in_buffer(sys, *buffer, *layout);
    if (!frame) {
        return std::unexpected(frame.error());
    }
    return Image{*buffer, *frame};
}

/// Sectors of the circle alternate dark and bright; outside the circle is black.
void paint_sectors(Image& img) {
    const std::uint32_t stride = img.frame.planes()[0].stride;
    auto bytes                 = img.buffer.bytes();
    for (std::uint32_t y = 0; y < kSide; ++y) {
        for (std::uint32_t x = 0; x < kSide; ++x) {
            const double dx = x - 1000.0, dy = y - 1000.0;
            std::uint8_t v  = 16;
            if (std::hypot(dx, dy) < 480.0) {
                const double turn = (std::atan2(dy, dx) + std::numbers::pi) / (2 * std::numbers::pi);
                v = (static_cast<int>(turn * kSectors) % 2 == 0) ? std::uint8_t{60} : std::uint8_t{200};
            }
            bytes[std::size_t{y} * stride + x] = std::byte{v};
        }
    }
}

ivps::FisheyeAttr two_panoramas() {
    const auto pano = [](std::uint16_t pan, axera::Rect out) {
        return ivps::FisheyeRegion{.view = ivps::FisheyeView::panorama, .inner_radius = 0, .outer_radius = 474,
                                   .pan = pan, .tilt = 180, .center_x = 0, .center_y = 0,
                                   .horizontal_zoom = 2047, .vertical_zoom = 4095, .output = out};
    };
    return {.mount   = ivps::FisheyeMount::ceiling,
            .regions = {pano(0, {0, 0, kOutW, 540}), pano(180, {0, 540, kOutW, 540})}};
}

std::expected<void, std::string> write_nv12(const Image& img, std::string_view path) {
    std::ofstream out{std::string{path}, std::ios::binary};
    if (!out) {
        return std::unexpected(std::format("cannot open {}", path));
    }
    const auto bytes = std::as_const(img.buffer).bytes();
    const auto base  = std::to_underlying(img.frame.planes()[0].phys);
    for (const auto& plane : img.frame.planes()) {
        const std::size_t offset = std::to_underlying(plane.phys) - base;
        for (std::uint32_t r = 0; r < plane.rows; ++r) {
            const auto line = bytes.subspan(offset + std::size_t{r} * plane.stride, img.frame.width());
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
    auto src = nv12(*sys, kSide, kSide);
    auto dst = nv12(*sys, kOutW, kOutH);
    if (!src || !dst) {
        return std::unexpected(!src ? src.error() : dst.error());
    }
    paint_sectors(*src);

    const ivps::FisheyeAttr attr = two_panoramas();
    const auto out_layout =
        ImageLayout::create(PixelFormat::yuv420_semiplanar, kOutW, kOutH, axera::StrideAlignment::x128);
    if (!out_layout) {
        return std::unexpected("no output layout");
    }
    const auto work = ivps::GdcWork::create(*module, ivps::GdcAttr::fisheye(kSide, kSide, *out_layout, attr));
    if (!work) {
        return std::unexpected(work.error());
    }
    const auto t0 = std::chrono::steady_clock::now();
    if (auto ran = work->run(src->frame, dst->frame); !ran) {
        return std::unexpected(ran.error());
    }
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    std::string report = std::format("GDC fisheye 2000x2000 -> two 1920x540 panoramas: {:.2f} ms\n", ms);

    // Each panorama row crosses the sectors: count bright/dark transitions.
    for (const std::uint32_t row : {270U, 810U}) {
        int transitions = 0;
        bool bright     = dst->luma(0, row) > 128;
        for (std::uint32_t x = 1; x < kOutW; ++x) {
            const bool b = dst->luma(x, row) > 128;
            transitions += b != bright ? 1 : 0;
            bright = b;
        }
        report += std::format("  row {:4}: {} sector edges\n", row, transitions);
        if (transitions < kSectors / 2) {
            return std::unexpected(report + "the panorama does not sweep the sectors");
        }
    }

    // Output pixels carry the fisheye pixels the point query names.
    int agree = 0, checked = 0;
    for (const std::uint8_t region : {std::uint8_t{0}, std::uint8_t{1}}) {
        for (const float x : {200.0F, 700.0F, 1100.0F, 1700.0F}) {
            const float y  = 270.0F;
            const auto src_pt = ivps::fisheye_source_of({x, y}, kSide, kSide, region, attr);
            if (!src_pt) {
                return std::unexpected(src_pt.error());
            }
            const int from  = src->luma(static_cast<std::uint32_t>(src_pt->x), static_cast<std::uint32_t>(src_pt->y));
            const int to    = dst->luma(static_cast<std::uint32_t>(x), static_cast<std::uint32_t>(y) + region * 540U);
            const bool same = std::abs(from - to) < 40;
            agree += same ? 1 : 0;
            ++checked;
            report += std::format("  region {} output ({:4.0f},{:3.0f}) <- fisheye ({:6.1f},{:6.1f}): {} vs {}\n",
                                  region, x, y, src_pt->x, src_pt->y, to, from);
        }
    }
    // Pixels right on a sector edge may legitimately differ.
    if (agree < checked - 2) {
        return std::unexpected(report + std::format("only {} of {} points agree", agree, checked));
    }
    if (dump) {
        if (auto written = write_nv12(*dst, *dump); !written) {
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
