// Canny edge detection on the IVE engine: Sobel gradients, magnitude and
// angle, non-maximum suppression with a double threshold, then edge tracing.
// Runs on a synthetic scene (a disc and a rectangle), or on a binary PGM (P5)
// given on the command line; the edge map can be written as a PGM.
//
//   axera_ive_edge_detect [out.pgm]
//   axera_ive_edge_detect in.pgm out.pgm

#include <axera/ive/ive.hpp>
#include <axera/sys/sys.hpp>
#include <axera/sys/timeout.hpp>

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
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
#include <vector>

namespace {

namespace ive = axera::ive;
using namespace std::chrono_literals;

struct Gray {
    std::uint32_t width;
    std::uint32_t height;
    std::vector<std::uint8_t> pixels; // row-major, width x height
};

Gray synthetic() {
    Gray g{.width = 320, .height = 240, .pixels = std::vector<std::uint8_t>(320U * 240U, 30)};
    for (std::uint32_t y = 0; y < g.height; ++y) {
        for (std::uint32_t x = 0; x < g.width; ++x) {
            const bool disc = std::hypot(x - 100.0, y - 120.0) < 60.0;
            const bool rect = x >= 180 && x < 290 && y >= 60 && y < 180;
            if (disc || rect) {
                g.pixels[std::size_t{y} * g.width + x] = disc ? 200 : 140;
            }
        }
    }
    return g;
}

std::expected<Gray, std::string> read_pgm(std::string_view path) {
    std::ifstream in{std::string{path}, std::ios::binary};
    std::string magic;
    std::uint32_t w = 0, h = 0, maxval = 0;
    if (!(in >> magic >> w >> h >> maxval) || magic != "P5" || maxval != 255 || w == 0 || h == 0) {
        return std::unexpected(std::format("{}: not an 8-bit binary PGM", path));
    }
    in.get(); // the single whitespace after the header
    std::vector<char> raw(std::size_t{w} * h);
    if (!in.read(raw.data(), static_cast<std::streamsize>(raw.size()))) {
        return std::unexpected(std::format("{}: truncated", path));
    }
    Gray g{.width = w, .height = h, .pixels = std::vector<std::uint8_t>(raw.size())};
    std::ranges::transform(raw, g.pixels.begin(), [](char c) { return std::bit_cast<std::uint8_t>(c); });
    return g;
}

std::expected<void, std::string> write_pgm(const ive::Image& img, std::string_view path) {
    std::ofstream out{std::string{path}, std::ios::binary};
    out << "P5\n" << img.width() << ' ' << img.height() << "\n255\n";
    for (std::uint32_t y = 0; y < img.height(); ++y) {
        const auto row = img.bytes().subspan(std::size_t{y} * img.stride(), img.width());
        out.write(reinterpret_cast<const char*>(row.data()), static_cast<std::streamsize>(row.size()));
    }
    return out ? std::expected<void, std::string>{} : std::unexpected(std::format("writing {} failed", path));
}

std::expected<void, std::string> finish(const std::expected<ive::Task, std::string>& task, std::string_view what) {
    if (!task) {
        return std::unexpected(std::format("{}: {}", what, task.error()));
    }
    const auto done = task->wait(*axera::Timeout::after(5s));
    if (!done) {
        return std::unexpected(std::format("{}: {}", what, done.error()));
    }
    if (*done != ive::Progress::finished) {
        return std::unexpected(std::format("{}: not finished within 5 s", what));
    }
    return {};
}

std::expected<std::string, std::string> run(const Gray& scene, std::optional<std::string_view> out_path,
                                            bool is_synthetic) {
    const auto sys = axera::Sys::acquire();
    if (!sys) {
        return std::unexpected(sys.error());
    }
    const auto engine = ive::Ive::acquire(*sys);
    if (!engine) {
        return std::unexpected(engine.error());
    }
    const auto make = [&](ive::ImageType type) { return ive::Image::allocate(*sys, type, scene.width, scene.height); };
    auto src = make(ive::ImageType::u8c1);
    auto gx = make(ive::ImageType::u16c1), gy = make(ive::ImageType::u16c1);
    auto mag = make(ive::ImageType::u16c1), ang = make(ive::ImageType::u8c1);
    auto hys = make(ive::ImageType::u8c1), edges = make(ive::ImageType::u8c1);
    for (const auto* img : {&src, &gx, &gy, &mag, &ang, &hys, &edges}) {
        if (!*img) {
            return std::unexpected(img->error());
        }
    }
    for (std::uint32_t y = 0; y < scene.height; ++y) {
        for (std::uint32_t x = 0; x < scene.width; ++x) {
            src->bytes()[std::size_t{y} * src->stride() + x] = std::byte{scene.pixels[std::size_t{y} * scene.width + x]};
        }
    }

    // 3x3 Sobel kernels in the centre of the 5x5 grid.
    ive::Kernel sx{}, sy{};
    for (const auto& [row, col, v] : std::array<std::array<int, 3>, 6>{{
             {1, 1, -1}, {1, 3, 1}, {2, 1, -2}, {2, 3, 2}, {3, 1, -1}, {3, 3, 1}}}) {
        sx.at(static_cast<std::size_t>(row * 5 + col)) = v;
        sy.at(static_cast<std::size_t>(col * 5 + row)) = v; // transposed
    }
    const auto t0 = std::chrono::steady_clock::now();
    if (auto s = finish(engine->sobel(*src, *gx, sx), "sobel x"); !s) {
        return std::unexpected(s.error());
    }
    if (auto s = finish(engine->sobel(*src, *gy, sy), "sobel y"); !s) {
        return std::unexpected(s.error());
    }
    if (auto s = finish(engine->magnitude_angle(*gx, *gy, *mag, *ang), "magnitude/angle"); !s) {
        return std::unexpected(s.error());
    }
    if (auto s = finish(engine->canny_hysteresis(*ang, *mag, *hys, 120, 300), "canny hysteresis"); !s) {
        return std::unexpected(s.error());
    }
    if (auto s = finish(engine->canny_edge(*hys, *edges, 128), "canny edge"); !s) {
        return std::unexpected(s.error());
    }
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

    std::size_t edge_pixels = 0;
    for (std::uint32_t y = 0; y < scene.height; ++y) {
        for (std::uint32_t x = 0; x < scene.width; ++x) {
            edge_pixels += std::to_integer<int>(edges->bytes()[std::size_t{y} * edges->stride() + x]) != 0 ? 1U : 0U;
        }
    }
    std::string report = std::format("{}x{}: {} edge pixels, 5 IVE operators in {:.2f} ms\n", scene.width,
                                     scene.height, edge_pixels, ms);
    if (is_synthetic) {
        // Every edge pixel lies within 2 px of the disc's circle or the rectangle's border.
        std::size_t stray = 0;
        for (std::uint32_t y = 0; y < scene.height; ++y) {
            for (std::uint32_t x = 0; x < scene.width; ++x) {
                if (std::to_integer<int>(edges->bytes()[std::size_t{y} * edges->stride() + x]) == 0) {
                    continue;
                }
                const bool on_circle = std::abs(std::hypot(x - 100.0, y - 120.0) - 60.0) <= 2.5;
                const bool on_rect   = (x >= 177 && x <= 292 && y >= 57 && y <= 182) &&
                                       !(x >= 183 && x <= 286 && y >= 63 && y <= 176);
                stray += on_circle || on_rect ? 0U : 1U;
            }
        }
        // The disc's perimeter is ~377 px and the rectangle's ~460.
        report += std::format("  stray edge pixels: {}\n", stray);
        if (edge_pixels < 600 || stray > edge_pixels / 50) {
            return std::unexpected(report + "edges do not follow the shapes");
        }
    }
    if (out_path) {
        if (auto w = write_pgm(*edges, *out_path); !w) {
            return std::unexpected(w.error());
        }
        report += std::format("wrote {}\n", *out_path);
    }
    return report;
}

} // namespace

int main(int argc, char** argv) {
    // The one place argv's bound comes from the C runtime's contract.
#pragma clang unsafe_buffer_usage begin
    const std::span<char*> args{argv, static_cast<std::size_t>(argc)};
#pragma clang unsafe_buffer_usage end
    std::expected<Gray, std::string> scene = synthetic();
    std::optional<std::string_view> out;
    if (args.size() == 2) {
        out = args[1];
    } else if (args.size() == 3) {
        scene = read_pgm(args[1]);
        out   = args[2];
    }
    if (!scene) {
        std::cerr << scene.error() << '\n';
        return EXIT_FAILURE;
    }
    const auto result = run(*scene, out, args.size() < 3);
    if (!result) {
        std::cerr << result.error() << '\n';
        return EXIT_FAILURE;
    }
    std::cout << *result;
    return EXIT_SUCCESS;
}
