// Blob detection on the IVE engine: threshold a noisy synthetic scene,
// clean it with a 3x3 opening (erode then dilate), label the connected
// components (CCL), and print every blob's bounding box and area.
//
//   axera_ive_connected_components

#include <axera/ive/ive.hpp>
#include <axera/sys/cmm.hpp>
#include <axera/sys/sys.hpp>
#include <axera/sys/timeout.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <expected>
#include <format>
#include <iostream>
#include <random>
#include <string>
#include <string_view>
#include <vector>

namespace {

namespace ive = axera::ive;
using namespace std::chrono_literals;

constexpr std::uint32_t kW = 320, kH = 240;

struct Blob {
    std::uint32_t x, y, w, h;
};

// Objects planted in the scene: three rectangles and a disc (as its box).
constexpr std::array<Blob, 3> kRects{{{20, 30, 40, 25}, {150, 20, 16, 60}, {230, 150, 70, 50}}};
constexpr double kDiscX = 90, kDiscY = 170, kDiscR = 30;

std::expected<void, std::string> finish(const std::expected<ive::Task, std::string>& task, std::string_view what) {
    if (!task) {
        return std::unexpected(std::format("{}: {}", what, task.error()));
    }
    const auto done = task->wait(*axera::Timeout::after(5s));
    if (!done || *done != ive::Progress::finished) {
        return std::unexpected(std::format("{}: {}", what, done ? "not finished within 5 s" : done.error()));
    }
    return {};
}

std::expected<std::string, std::string> run() {
    const auto sys = axera::Sys::acquire();
    if (!sys) {
        return std::unexpected(sys.error());
    }
    const auto engine = ive::Ive::acquire(*sys);
    if (!engine) {
        return std::unexpected(engine.error());
    }
    auto scene  = ive::Image::allocate(*sys, ive::ImageType::u8c1, kW, kH);
    auto mask   = ive::Image::allocate(*sys, ive::ImageType::u8c1, kW, kH);
    auto eroded = ive::Image::allocate(*sys, ive::ImageType::u8c1, kW, kH);
    auto opened = ive::Image::allocate(*sys, ive::ImageType::u8c1, kW, kH);
    auto labels = ive::Image::allocate(*sys, ive::ImageType::u32c1, kW, kH); // CCL labels are U32C1
    auto blob   = axera::UncachedBuffer::allocate(*sys, 64U << 10U, "ex_ive_ccl_blob");
    if (!scene || !mask || !eroded || !opened || !labels || !blob) {
        return std::unexpected("allocation failed");
    }

    // Dim background with sparse bright speckle noise; objects are bright.
    std::mt19937 rng{2024};
    std::uniform_int_distribution<int> noise{0, 999};
    for (std::uint32_t y = 0; y < kH; ++y) {
        for (std::uint32_t x = 0; x < kW; ++x) {
            bool object = std::hypot(x - kDiscX, y - kDiscY) < kDiscR;
            for (const Blob& r : kRects) {
                object = object || (x >= r.x && x < r.x + r.w && y >= r.y && y < r.y + r.h);
            }
            const std::uint8_t v = object ? std::uint8_t{210} : (noise(rng) < 8 ? std::uint8_t{230} : std::uint8_t{40});
            scene->bytes()[std::size_t{y} * scene->stride() + x] = std::byte{v};
        }
    }
    std::ranges::fill(blob->bytes(), std::byte{0});

    const auto t0 = std::chrono::steady_clock::now();
    const ive::BinaryMask square3{(0x7U << 6U) | (0x7U << 11U) | (0x7U << 16U)};
    const auto memory = ive::Memory::of(*blob);
    if (auto ok = finish(engine->threshold(*scene, *mask, {.mode = ive::ThreshMode::binary, .low = 128}), "threshold");
        !ok) {
        return std::unexpected(ok.error());
    }
    if (auto ok = finish(engine->erode(*mask, *eroded, square3), "erode"); !ok) {
        return std::unexpected(ok.error());
    }
    if (auto ok = finish(engine->dilate(*eroded, *opened, square3), "dilate"); !ok) {
        return std::unexpected(ok.error());
    }
    if (auto ok = finish(engine->ccl(*opened, *labels, memory, ive::CclConnectivity::eight), "ccl"); !ok) {
        return std::unexpected(ok.error());
    }
    const double hw_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    // The engine leaves round shapes split into several labels; ccl_regions
    // joins them on the CPU and measures each component.
    const auto t1      = std::chrono::steady_clock::now();
    const auto regions = ive::ccl_regions(*labels, ive::CclConnectivity::eight);
    if (!regions) {
        return std::unexpected(regions.error());
    }
    const double cpu_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t1).count();

    std::string report = std::format("threshold + opening + CCL on {}x{}: {:.2f} ms on IVE, {:.2f} ms joining; {} blobs\n",
                                     kW, kH, hw_ms, cpu_ms, regions->size());
    std::vector<ive::CclRegion> sorted = *regions;
    std::ranges::sort(sorted, [](const auto& a, const auto& b) { return a.area > b.area; });
    for (const ive::CclRegion& r : sorted) {
        report += std::format("  box x {:3}..{:3} y {:3}..{:3}  area {:5}\n", r.left, r.right, r.top, r.bottom, r.area);
    }
    // The opening removes the single-pixel speckles; the four objects remain.
    if (regions->size() != kRects.size() + 1) {
        return std::unexpected(report + std::format("expected {} blobs", kRects.size() + 1));
    }
    for (const Blob& r : kRects) {
        const bool found = std::ranges::any_of(*regions, [&](const ive::CclRegion& g) {
            return g.left == r.x && g.right == r.x + r.w - 1 && g.top == r.y && g.bottom == r.y + r.h - 1 &&
                   g.area == r.w * r.h;
        });
        if (!found) {
            return std::unexpected(report + std::format("rectangle at ({}, {}) not found exactly", r.x, r.y));
        }
    }
    // The disc is one blob with its bounding box.
    const bool disc = std::ranges::any_of(*regions, [](const ive::CclRegion& g) {
        return std::abs(g.left - (kDiscX - kDiscR)) <= 2 && std::abs(g.right - (kDiscX + kDiscR)) <= 2 &&
               std::abs(g.top - (kDiscY - kDiscR)) <= 2 && std::abs(g.bottom - (kDiscY + kDiscR)) <= 2;
    });
    if (!disc) {
        return std::unexpected(report + "the disc is not one blob");
    }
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
