// Image operators on a DSP core: scale an NV12 frame to half size, rotate the
// result by 90 degrees, and take the 2-D DFT of a sinusoidal grating,
// checking each result on the CPU.
//
//   axera_dsp_dsp_cv_ops

#include <axera/dsp/core.hpp>
#include <axera/dsp/cv.hpp>
#include <axera/frame/format.hpp>
#include <axera/frame/frame.hpp>
#include <axera/sys/cmm.hpp>
#include <axera/sys/sys.hpp>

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
#include <iostream>
#include <numbers>
#include <string>

namespace {

namespace dsp = axera::dsp;
using axera::UncachedBuffer;

double since(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

std::expected<std::string, std::string> run() {
    const auto sys = axera::Sys::acquire();
    if (!sys) {
        return std::unexpected(sys.error());
    }
    const auto core = dsp::Core::boot(*sys, dsp::CoreId::dsp0,
                                      dsp::Firmware::standard("/opt/data/dsp/sram.bin", "/opt/data/dsp/itcm.bin"));
    if (!core) {
        return std::unexpected(core.error());
    }
    const auto cv = dsp::Cv::attach(*core);
    if (!cv) {
        return std::unexpected(cv.error());
    }
    std::string report;

    auto t0 = std::chrono::steady_clock::now();
    {
    // 1. A 640x480 NV12 frame (luma: x/8 + y/8, at most 138) into a 320x240 image.
    constexpr std::uint32_t W = 640, H = 480;
    const auto layout = axera::ImageLayout::create(axera::PixelFormat::yuv420_semiplanar, W, H, axera::StrideAlignment::x128);
    if (!layout) {
        return std::unexpected("no NV12 layout");
    }
    auto frame_mem  = UncachedBuffer::allocate(*sys, layout->total_bytes(), "ex_dsp_cv");
    auto half_mem   = UncachedBuffer::allocate(*sys, W / 2 * H / 2 * 3 / 2, "ex_dsp_cv");
    auto turned_mem   = UncachedBuffer::allocate(*sys, W / 2 * H / 2 * 3 / 2, "ex_dsp_cv");
    if (!frame_mem || !half_mem || !turned_mem) {
        return std::unexpected("allocation failed");
    }
    const std::uint32_t stride = layout->stride();
    for (std::uint32_t y = 0; y < H; ++y) {
        for (std::uint32_t x = 0; x < W; ++x) {
            frame_mem->bytes()[std::size_t{y} * stride + x] = std::byte{static_cast<std::uint8_t>(x / 8 + y / 8)};
        }
    }
    std::ranges::fill(frame_mem->bytes().subspan(std::size_t{stride} * H), std::byte{128});
    const auto frame = axera::Frame::in_buffer(*sys, *frame_mem, *layout);
    if (!frame) {
        return std::unexpected(frame.error());
    }
    const auto src    = dsp::Nv12::of(*frame);
    const auto half   = dsp::Nv12::in(*half_mem, W / 2, H / 2, W / 2);
    const auto turned = dsp::Nv12::in(*turned_mem, H / 2, W / 2, H / 2);
    if (!src || !half || !turned) {
        return std::unexpected("operand shapes rejected");
    }
    t0 = std::chrono::steady_clock::now();
    if (auto ok = cv->resize(*src, *half, dsp::Interpolation::bilinear); !ok) {
        return std::unexpected(ok.error());
    }
    report += std::format("resize 640x480 -> 320x240 (bilinear): {:.2f} ms\n", since(t0));
    const auto luma = [](const UncachedBuffer& b, std::uint32_t row_stride, std::uint32_t x, std::uint32_t y) {
        return std::to_integer<int>(b.bytes()[std::size_t{y} * row_stride + x]);
    };
    // Halving averages 2x2 blocks: output (x, y) ~ 2x/8 + 2y/8.
    for (const auto [x, y] : {std::array{10U, 10U}, std::array{200U, 100U}, std::array{300U, 230U}}) {
        const int expect = static_cast<int>(x / 4 + y / 4);
        if (std::abs(luma(*half_mem, W / 2, x, y) - expect) > 1) {
            return std::unexpected(report + std::format("resized ({}, {}) is {}, expected {}", x, y,
                                                        luma(*half_mem, W / 2, x, y), expect));
        }
    }

    // 2. Rotate clockwise: output (x, y) = input (y, H' - 1 - x) with H' = 240.
    t0 = std::chrono::steady_clock::now();
    if (auto ok = cv->rotate(*half, *turned, dsp::Rotation::clockwise_90); !ok) {
        return std::unexpected(ok.error());
    }
    report += std::format("rotate 320x240 -> 240x320 (clockwise): {:.2f} ms\n", since(t0));
    for (const auto [x, y] : {std::array{0U, 0U}, std::array{100U, 50U}, std::array{239U, 319U}}) {
        const int got = luma(*turned_mem, H / 2, x, y), expect = luma(*half_mem, W / 2, y, H / 2 - 1 - x);
        if (got != expect) {
            return std::unexpected(report + std::format("rotated ({}, {}) is {}, expected {}", x, y, got, expect));
        }
    }
    }

    // 3. DFT of a 128x64 grating with 5 cycles across and 3 down (a shape
    // the tests verify), source rows padded as in the tested layouts.
    constexpr std::uint32_t W2 = 128, H2 = 64, SS = W2 + 64;
    const auto plan = dsp::DftPlan::create(*cv, {dsp::DftSide::n128, dsp::DftSide::n64}, "ex_dsp_cv_dft");
    if (!plan) {
        return std::unexpected(plan.error());
    }
    auto grating = UncachedBuffer::allocate(*sys, SS * H2, "ex_dsp_cv");
    auto freq    = plan->output("ex_dsp_cv");
    if (!grating || !freq) {
        return std::unexpected("allocation failed");
    }
    std::ranges::fill(grating->bytes(), std::byte{0xEE});
    for (std::uint32_t y = 0; y < H2; ++y) {
        for (std::uint32_t x = 0; x < W2; ++x) {
            const double v = 128 + 100 * std::cos(2 * std::numbers::pi * (5.0 * x / W2 + 3.0 * y / H2));
            grating->bytes()[std::size_t{y} * SS + x] = std::byte{static_cast<std::uint8_t>(std::lround(v))};
        }
    }
    const auto in = dsp::Plane::of(*grating, W2, H2, SS);
    if (!in) {
        return std::unexpected("DFT source rejected");
    }
    t0 = std::chrono::steady_clock::now();
    if (auto ok = plan->run(*in, *freq); !ok) {
        return std::unexpected(ok.error());
    }
    report += std::format("DFT 128x64: {:.2f} ms\n", since(t0));
    const auto magnitude = [&](std::uint32_t u, std::uint32_t v) { return std::abs(freq->at(u, v).value()); };
    // Energy sits at DC and at (5, 3) and its mirror (123, 61).
    std::array<std::uint32_t, 2> peak{};
    float best = 0;
    for (std::uint32_t v = 0; v < H2; ++v) {
        for (std::uint32_t u = 0; u < W2; ++u) {
            if ((u != 0 || v != 0) && magnitude(u, v) > best) {
                best = magnitude(u, v);
                peak = {u, v};
            }
        }
    }
    constexpr float expected = 100.0F * W2 * H2 / 2;
    report += std::format("  DC {:.0f}, strongest other bin ({}, {}) = {:.0f} (expected (5, 3) or (123, 61), ~{:.0f})\n",
                          magnitude(0, 0), peak[0], peak[1], best, expected);
    const bool right_bin = (peak == std::array<std::uint32_t, 2>{5, 3}) || (peak == std::array<std::uint32_t, 2>{123, 61});
    if (!right_bin || std::abs(best - expected) > 0.02F * best) {
        return std::unexpected(report + "the spectrum peak is wrong");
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
