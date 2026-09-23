// Drive DSP firmware through its mailbox: boot core 0 with the board's
// firmware, submit the firmware's Gaussian blur command on a 512x512 image,
// and check the result against a CPU 5x5 binomial filter (and, for the
// vendor's test image, against the vendor's checksum).
//
//   axera_dsp_dsp_blur [sram.bin itcm.bin]

#include <axera/dsp/core.hpp>
#include <axera/sys/cmm.hpp>
#include <axera/sys/sys.hpp>

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <expected>
#include <filesystem>
#include <format>
#include <fstream>
#include <iostream>
#include <optional>
#include <random>
#include <span>
#include <string>
#include <vector>

namespace {

namespace dsp = axera::dsp;
using axera::UncachedBuffer;

constexpr std::uint32_t kSide = 512;
const std::filesystem::path kVendorImage = "/opt/data/dsp/noisyImage_YUV_512x512_8b.yuv";
constexpr std::uint32_t kVendorChecksum = 0xbf1920d6U; // sample_dsp_gaussi.c

std::uint8_t at(const UncachedBuffer& b, std::size_t i) { return std::to_integer<std::uint8_t>(b.bytes()[i]); }

/// The vendor's noisy test image if present, else synthetic noise.
bool load_input(UncachedBuffer& dst) {
    std::ifstream in{kVendorImage, std::ios::binary};
    if (in) {
        std::vector<char> raw(kSide * kSide);
        if (in.read(raw.data(), static_cast<std::streamsize>(raw.size()))) {
            std::ranges::transform(raw, dst.bytes().begin(), [](char c) { return std::bit_cast<std::byte>(c); });
            return true;
        }
    }
    std::mt19937 rng{42};
    std::ranges::generate(dst.bytes(), [&] { return static_cast<std::byte>(rng() & 0xFFU); });
    return false;
}

/// Sum of little-endian u32 words, as the vendor sample computes it.
std::uint32_t checksum(const UncachedBuffer& b) {
    std::uint32_t sum = 0;
    for (std::size_t w = 0; w < kSide * kSide / 4; ++w) {
        std::array<std::byte, 4> word{};
        std::ranges::copy(b.bytes().subspan(4 * w, 4), word.begin());
        sum += std::bit_cast<std::uint32_t>(word);
    }
    return sum;
}

/// Pixels (away from the 2-pixel border) differing from a rounded 5x5 binomial filter.
std::size_t mismatches(const UncachedBuffer& src, const UncachedBuffer& dst) {
    constexpr std::array<int, 5> w{1, 4, 6, 4, 1};
    std::size_t bad = 0;
    for (std::uint32_t y = 2; y < kSide - 2; ++y) {
        for (std::uint32_t x = 2; x < kSide - 2; ++x) {
            int acc = 0;
            for (std::uint32_t i = 0; i < 5; ++i) {
                for (std::uint32_t j = 0; j < 5; ++j) {
                    acc += w.at(i) * w.at(j) * at(src, std::size_t{y + i - 2} * kSide + (x + j - 2));
                }
            }
            bad += (acc + 128) / 256 != at(dst, std::size_t{y} * kSide + x) ? 1U : 0U;
        }
    }
    return bad;
}

std::expected<std::string, std::string> run(const dsp::Firmware& firmware) {
    const auto sys = axera::Sys::acquire();
    if (!sys) {
        return std::unexpected(sys.error());
    }
    auto src = UncachedBuffer::allocate(*sys, kSide * kSide, "ex_dsp_blur_src");
    auto dst = UncachedBuffer::allocate(*sys, kSide * kSide, "ex_dsp_blur_dst");
    if (!src || !dst) {
        return std::unexpected(!src ? src.error() : dst.error());
    }
    const bool vendor = load_input(*src);
    std::ranges::fill(dst->bytes(), std::byte{0});

    const auto t_boot = std::chrono::steady_clock::now();
    const auto core   = dsp::Core::boot(*sys, dsp::CoreId::dsp0, firmware);
    if (!core) {
        return std::unexpected(core.error());
    }
    const double boot_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_boot).count();

    // The firmware's blur command: source and destination addresses as
    // low/high word pairs, then the byte count.
    const auto s = dsp::address_words(src->phys());
    const auto d = dsp::address_words(dst->phys());
    const dsp::Message blur{.command = dsp::Command::test_gaussian_blur,
                            .body    = {s[0], s[1], d[0], d[1], kSide * kSide, 0}};
    constexpr int kRuns = 20;
    const auto t0       = std::chrono::steady_clock::now();
    for (int n = 0; n < kRuns; ++n) {
        const auto job = core->submit(blur, dsp::Priority::p1);
        if (!job) {
            return std::unexpected(job.error());
        }
        if (!*job) {
            return std::unexpected("priority queue full");
        }
        const auto reply = (*job)->wait();
        if (!reply) {
            return std::unexpected(reply.error());
        }
    }
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / kRuns;

    std::string report = std::format("boot dsp0 (power, load, enable): {:.1f} ms\n", boot_ms);
    report += std::format("gaussian blur {}x{} ({} input): {:.3f} ms per command round trip\n", kSide, kSide,
                          vendor ? "vendor" : "synthetic", ms);
    const std::uint32_t sum = checksum(*dst);
    report += std::format("checksum 0x{:08x}{}\n", sum,
                          vendor ? (sum == kVendorChecksum ? " (matches the vendor sample)" : " (vendor: 0xbf1920d6)") : "");
    const std::size_t bad = mismatches(*src, *dst);
    report += std::format("pixels differing from a CPU 5x5 binomial filter: {}\n", bad);
    if (bad != 0 || (vendor && sum != kVendorChecksum)) {
        return std::unexpected(report + "the blur is wrong");
    }
    return report;
}

} // namespace

int main(int argc, char** argv) {
    // The one place argv's bound comes from the C runtime's contract.
#pragma clang unsafe_buffer_usage begin
    const std::span<char*> args{argv, static_cast<std::size_t>(argc)};
#pragma clang unsafe_buffer_usage end
    const dsp::Firmware firmware = args.size() == 3
                                       ? dsp::Firmware::standard(args[1], args[2])
                                       : dsp::Firmware::standard("/opt/data/dsp/sram.bin", "/opt/data/dsp/itcm.bin");
    const auto result = run(firmware);
    if (!result) {
        std::cerr << result.error() << '\n';
        return EXIT_FAILURE;
    }
    std::cout << *result;
    return EXIT_SUCCESS;
}
