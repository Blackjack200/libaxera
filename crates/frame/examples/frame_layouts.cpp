// Image geometry and frames: how formats lay out their planes, a frame in a
// pool block filled through CPU views of its planes, and the same pixels
// carried with new annotations.

#include <axera/frame/format.hpp>
#include <axera/frame/frame.hpp>
#include <axera/pool/pool.hpp>
#include <axera/sys/sys.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <expected>
#include <format>
#include <iostream>
#include <optional>
#include <string>
#include <utility>

namespace {

using axera::Caching;
using axera::PixelFormat;

std::string describe(const axera::ImageLayout& layout) {
    std::string text = std::format("{:<22} {}x{} stride {:>4} total {:>8} B:", axera::to_string(layout.format()),
                                   layout.width(), layout.height(), layout.stride(), layout.total_bytes());
    for (const auto& plane : layout.planes()) {
        text += std::format("  [+{} {}x{} px, {} B]", plane.offset, plane.stride, plane.rows, plane.bytes);
    }
    return text + '\n';
}

std::expected<std::string, std::string> run() {
    std::string report = "layouts of a 1918x1080 image (stride aligned to 16 px):\n";
    for (const PixelFormat format : {PixelFormat::yuv420_semiplanar, PixelFormat::yuv420_planar,
                                     PixelFormat::yuv422_interleaved_yuyv, PixelFormat::rgb888,
                                     PixelFormat::argb8888, PixelFormat::yuv420_semiplanar_10bit_p010}) {
        const auto layout = axera::ImageLayout::create(format, 1918, 1080);
        if (!layout) {
            return std::unexpected(std::format("{} cannot be laid out", axera::to_string(format)));
        }
        report += "  " + describe(*layout);
    }
    if (!axera::ImageLayout::with_stride(PixelFormat::yuv420_planar, 1917, 1080, 1917)) {
        report += "  I420 with an odd stride has no layout (its U and V planes would need a half-pixel stride)\n";
    }
    if (!axera::ImageLayout::with_stride(PixelFormat::yuv420_semiplanar, 1920, 1080, 1916)) {
        report += "  a stride narrower than the width has no layout\n";
    }

    const auto sys = axera::Sys::acquire();
    if (!sys) {
        return std::unexpected(sys.error());
    }
    const auto layout = axera::ImageLayout::create(PixelFormat::yuv420_semiplanar, 640, 480, axera::StrideAlignment::x128);
    const auto pool   = axera::UserPool<Caching::cached>::create(
        *sys, {.block_size = layout->total_bytes(), .block_count = 2, .meta_size = 0, .partition = std::nullopt},
        "frame_layouts");
    if (!pool) {
        return std::unexpected(pool.error());
    }
    const auto frame = axera::Frame::allocate(*sys, *pool, *layout, {.sequence = 1});
    if (!frame || !*frame) {
        return std::unexpected(frame ? std::string{"pool exhausted"} : frame.error());
    }

    // Fill: a horizontal luma ramp over mid-grey chroma, written through the
    // frame's own cached mapping and flushed for the devices that read it.
    auto planes = (*frame)->map_planes<Caching::cached>();
    if (!planes) {
        return std::unexpected(planes.error());
    }
    const std::uint32_t stride = (*frame)->planes()[0].stride;
    auto luma                   = (*planes)[0].bytes();
    for (std::uint32_t y = 0; y < (*frame)->height(); ++y) {
        for (std::uint32_t x = 0; x < (*frame)->width(); ++x) {
            luma[(std::size_t{y} * stride) + x] = std::byte{static_cast<std::uint8_t>(x * 255U / 639U)};
        }
    }
    std::ranges::fill((*planes)[1].bytes(), std::byte{128});
    for (const auto& plane : *planes) {
        if (auto flushed = plane.flush(); !flushed) {
            return std::unexpected(flushed.error());
        }
    }
    report += std::format("frame {}x{} {} in a pool block:\n", (*frame)->width(), (*frame)->height(),
                          axera::to_string((*frame)->format()));
    for (const auto& plane : (*frame)->planes()) {
        report += std::format("  plane at 0x{:X}, stride {} px, {} rows, {} B\n", std::to_underlying(plane.phys),
                              plane.stride, plane.rows, plane.bytes);
    }

    // The device's view of the same memory agrees with what the CPU wrote.
    const auto device = (*frame)->map_planes<Caching::uncached>();
    if (!device) {
        return std::unexpected(device.error());
    }
    const auto row = (*device)[0].bytes().subspan(std::size_t{240} * stride, 640);
    report += std::format("  row 240 via an uncached view: first {} middle {} last {}\n", std::to_integer<int>(row[0]),
                          std::to_integer<int>(row[320]), std::to_integer<int>(row[639]));

    // Same pixels, new annotations: nothing is copied.
    const auto tagged = (*frame)->with_meta({.pts = axera::PtsClock::time_point{std::chrono::microseconds{40000}},
                                             .sequence = 2,
                                             .crop     = axera::Rect{.x = 0, .y = 0, .width = 320, .height = 240}});
    report += std::format("  re-tagged: sequence {} -> {}, same plane 0: {}\n", (*frame)->meta().sequence,
                          tagged.meta().sequence, tagged.planes()[0] == (*frame)->planes()[0]);
    return report;
}

} // namespace

int main() {
    const auto result = run();
    if (!result) {
        std::cerr << result.error() << '\n';
        return EXIT_FAILURE;
    }
    std::cout << *result;
    return EXIT_SUCCESS;
}
