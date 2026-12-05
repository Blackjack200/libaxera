// The DMA engines doing real work, each result checked on the CPU:
//   - blocking copy, fill and checksum of a 4 MiB buffer (DMADIM);
//   - a 2-D box copy that cuts a 256x128 tile out of a 1024-byte-wide image;
//   - a batched job on a DMADIM channel (copies with a byte swap, a fill);
//   - a RAID-style parity block from three data blocks on a DMAXOR channel.

#include <axera/dma/dma.hpp>
#include <axera/sys/cmm.hpp>
#include <axera/sys/sys.hpp>
#include <axera/sys/timeout.hpp>

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <expected>
#include <format>
#include <iostream>
#include <span>
#include <string>
#include <vector>

namespace {

using axera::UncachedBuffer;
using Clock = std::chrono::steady_clock;
namespace dma = axera::dma;

double mib_per_s(std::size_t bytes, Clock::duration elapsed) {
    return static_cast<double>(bytes) / (1U << 20U) / std::chrono::duration<double>(elapsed).count();
}

void pattern(std::span<std::byte> bytes, std::uint32_t seed) {
    std::uint32_t x = seed;
    for (std::byte& b : bytes) {
        x = (x * 1103515245U) + 12345U; // a plain LCG: reproducible, not random-looking in hex
        b = std::byte{static_cast<std::uint8_t>(x >> 16U)};
    }
}

std::expected<void, std::string> finish(const std::expected<dma::Job, std::string>& job) {
    if (!job) {
        return std::unexpected(job.error());
    }
    const auto done = job->wait(*axera::Timeout::after(std::chrono::seconds{5}));
    if (!done) {
        return std::unexpected(done.error());
    }
    if (*done != dma::Progress::finished) {
        return std::unexpected("DMA job still running after 5 s");
    }
    return {};
}

std::expected<std::string, std::string> run() {
    const auto sys = axera::Sys::acquire();
    if (!sys) {
        return std::unexpected(sys.error());
    }
    auto alloc = [&](std::uint32_t size) { return UncachedBuffer::allocate(*sys, size, "dma_copy"); };
    std::string report;

    // --- Blocking copy / fill / checksum --------------------------------------------------
    constexpr std::uint32_t big = 4U << 20U;
    auto src                    = alloc(big);
    auto dst                    = alloc(big);
    if (!src || !dst) {
        return std::unexpected(src ? dst.error() : src.error());
    }
    pattern(src->bytes(), 1);
    const auto t0 = Clock::now();
    if (auto ok = dma::copy(*dma::Copy::of(dma::Region::of(*src), dma::Region::of(*dst))); !ok) {
        return std::unexpected(ok.error());
    }
    const auto copy_time = Clock::now() - t0;
    if (!std::ranges::equal(src->bytes(), dst->bytes())) {
        return std::unexpected("copy: destination differs from source");
    }
    const auto sum = dma::checksum(dma::Region::of(*dst));
    if (!sum) {
        return std::unexpected(sum.error());
    }
    std::uint32_t cpu_sum = 0;
    for (std::size_t i = 0; i < big; i += 4) {
        std::array<std::byte, 4> word{};
        std::ranges::copy(dst->bytes().subspan(i, 4), word.begin());
        cpu_sum += std::bit_cast<std::uint32_t>(word);
    }
    if (auto ok = dma::fill(dma::Region::of(*dst), 0x5A); !ok) {
        return std::unexpected(ok.error());
    }
    const bool filled = std::ranges::all_of(dst->bytes(), [](std::byte b) { return b == std::byte{0x5A}; });
    report += std::format("copy 4 MiB: {:.0f} MiB/s, identical; checksum {:08x} (CPU {:08x}); fill 0x5A: {}\n",
                          mib_per_s(big, copy_time), *sum, cpu_sum, filled ? "ok" : "WRONG");

    // --- 2-D box: a tile out of a wider image -----------------------------------------------
    constexpr std::uint32_t image_width = 1024;
    constexpr std::uint32_t image_rows  = 256;
    auto image                          = alloc(image_width * image_rows);
    auto tile                           = alloc(256 * 128);
    if (!image || !tile) {
        return std::unexpected(image ? tile.error() : image.error());
    }
    pattern(image->bytes(), 2);
    const std::size_t origin = (std::size_t{64} * image_width) + 384; // tile's top-left: row 64, byte 384
    const auto box           = dma::BoxCopy::of(*dma::Extent::of(256, 128),
                                                *dma::Region::of(*image).slice(origin, image->size() - origin),
                                                {.row = image_width}, dma::Region::of(*tile), {.row = 256});
    if (!box) {
        return std::unexpected("tile does not fit");
    }
    if (auto ok = dma::copy(*box); !ok) {
        return std::unexpected(ok.error());
    }
    bool tile_ok = true;
    for (std::size_t r = 0; r < 128; ++r) {
        tile_ok = tile_ok
                  && std::ranges::equal(tile->bytes().subspan(r * 256, 256),
                                        image->bytes().subspan(origin + (r * image_width), 256));
    }
    report += std::format("box copy 256x128 tile ({}-D on the engine): {}\n", box->dimensions() + 1,
                          tile_ok ? "matches the image" : "WRONG");

    // --- A batch on a DMADIM channel ----------------------------------------------------------
    const auto dim = dma::DimChannel::open();
    if (!dim) {
        return std::unexpected(dim.error());
    }
    auto words   = alloc(4096);
    auto swapped = alloc(4096);
    if (!words || !swapped) {
        return std::unexpected(words ? swapped.error() : words.error());
    }
    pattern(words->bytes(), 3);
    std::vector<dma::Copy> copies;
    for (std::size_t off = 0; off < 4096; off += 512) {
        copies.push_back(*dma::Copy::of(*dma::Region::of(*words).slice(off, 512),
                                        *dma::Region::of(*swapped).slice(off, 512)));
    }
    if (auto ok = finish(dim->submit(copies, dma::Swap::bytes_in_u32)); !ok) {
        return std::unexpected(ok.error());
    }
    bool swap_ok = true;
    for (std::size_t i = 0; i < 4096; ++i) {
        swap_ok = swap_ok && swapped->bytes()[i] == words->bytes()[(i & ~std::size_t{3}) + 3 - (i & 3)];
    }
    const std::array fills{dma::Fill64{dma::Region::of(*words), 0x0123456789ABCDEFULL}};
    if (auto ok = finish(dim->submit(fills)); !ok) {
        return std::unexpected(ok.error());
    }
    report += std::format("channel: {} copies with 32-bit byte swap {}; 64-bit fill wrote {:02x} {:02x} ... {:02x}\n",
                          copies.size(), swap_ok ? "ok" : "WRONG", std::to_integer<int>(words->bytes()[0]),
                          std::to_integer<int>(words->bytes()[1]), std::to_integer<int>(words->bytes()[7]));

    // --- Parity on the XOR engine ---------------------------------------------------------------
    const auto xor_engine = dma::XorChannel::open();
    if (!xor_engine) {
        return std::unexpected(xor_engine.error());
    }
    constexpr std::uint32_t stripe = 64U << 10U;
    std::vector<UncachedBuffer> data;
    for (std::uint32_t i = 0; i < 3; ++i) {
        auto d = alloc(stripe);
        if (!d) {
            return std::unexpected(d.error());
        }
        pattern(d->bytes(), 10 + i);
        data.push_back(*d);
    }
    auto parity = alloc(stripe);
    if (!parity) {
        return std::unexpected(parity.error());
    }
    const std::array sources{dma::Region::of(data[0]), dma::Region::of(data[1]), dma::Region::of(data[2])};
    const std::array xors{*dma::Xor::of(dma::Region::of(*parity), sources)};
    if (auto ok = finish(xor_engine->submit(xors)); !ok) {
        return std::unexpected(ok.error());
    }
    // Parity lets any one lost block be rebuilt: data[1] == parity ^ data[0] ^ data[2].
    bool rebuilt = true;
    for (std::size_t i = 0; i < stripe; ++i) {
        rebuilt = rebuilt && (parity->bytes()[i] ^ data[0].bytes()[i] ^ data[2].bytes()[i]) == data[1].bytes()[i];
    }
    report += std::format("xor parity of 3 x 64 KiB: block 1 rebuilt from parity {}\n", rebuilt ? "exactly" : "WRONG");

    if (!filled || !tile_ok || !swap_ok || !rebuilt || *sum != cpu_sum) {
        return std::unexpected(report + "a DMA result did not match the CPU");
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
