// Mirrors ax650n_bsp_sdk msp/sample/cmm test_013: write through a cached
// mapping, flush, and observe the bytes through the uncached one.

#include <axera/sys/cmm.hpp>
#include <axera/sys/sys.hpp>

#include <algorithm>
#include <cstddef>
#include <cstdlib>
#include <expected>
#include <format>
#include <iostream>
#include <string>
#include <utility>

namespace {

std::expected<std::string, std::string> run() {
    const auto sys = axera::Sys::acquire();
    if (!sys) {
        return std::unexpected(sys.error());
    }

    std::string report;
    if (const auto partitions = sys->partitions()) {
        for (const axera::Partition& p : *partitions) {
            report += std::format(
                "partition {:<16} base 0x{:X} size {} MiB\n", p.name(),
                std::to_underlying(p.base()), p.size_bytes() >> 20U);
        }
    }

    auto dma = axera::UncachedBuffer::allocate(*sys, 4U << 20U, "libaxera_cmm_roundtrip");
    if (!dma) {
        return std::unexpected(dma.error());
    }
    std::ranges::fill(dma->bytes(), std::byte{0xFD});

    auto cpu = dma->map<axera::Caching::cached>();
    if (!cpu) {
        return std::unexpected(cpu.error());
    }
    std::ranges::fill(cpu->bytes(), std::byte{0xFE});
    if (auto flushed = cpu->flush(); !flushed) {
        return std::unexpected(flushed.error());
    }

    const bool coherent = std::ranges::all_of(
        std::as_const(*dma).bytes(), [](std::byte b) { return b == std::byte{0xFE}; });
    if (!coherent) {
        return std::unexpected("uncached view does not see flushed writes");
    }

    const auto pts = sys->pts();
    report += std::format(
        "cmm roundtrip ok: {} B at 0x{:X}, pts {}\n", dma->size(),
        std::to_underlying(dma->phys()),
        pts ? std::format("{}", pts->time_since_epoch()) : pts.error());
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
