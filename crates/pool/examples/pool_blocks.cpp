// Pool blocks as values: a private pool handed out until exhausted, blocks
// returned by dropping them, per-block metadata, and a common-pool floorplan
// picking the best-fitting pool for each request.

#include <axera/pool/pool.hpp>
#include <axera/sys/sys.hpp>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <expected>
#include <format>
#include <iostream>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace {

using axera::Caching;

std::expected<std::string, std::string> user_pool(const axera::Sys& sys) {
    const auto pool = axera::UserPool<Caching::cached>::create(
        sys, {.block_size = 256U << 10U, .block_count = 4, .meta_size = 64, .partition = std::nullopt},
        "pool_blocks");
    if (!pool) {
        return std::unexpected(pool.error());
    }
    std::string report = std::format("user pool {}: {} x {} KiB\n", pool->sdk_id(), pool->spec().block_count,
                                     pool->spec().block_size >> 10U);

    std::vector<axera::CachedBlock> held;
    for (;;) {
        auto block = pool->acquire();
        if (!block) {
            return std::unexpected(block.error());
        }
        if (!*block) {
            break; // every block is out
        }
        // Stamp the payload and its metadata with the block's position.
        const auto index = static_cast<std::uint8_t>(held.size());
        auto data        = (*block)->data();
        std::ranges::fill(data.bytes(), std::byte{index});
        if (auto flushed = data.flush(); !flushed) {
            return std::unexpected(flushed.error());
        }
        if (auto meta = (*block)->meta()) {
            std::ranges::fill(meta->bytes(), std::byte{static_cast<std::uint8_t>(0xA0U | index)});
        }
        report += std::format("  block {:#x} at 0x{:X}\n", (*block)->sdk_handle(), std::to_underlying(data.phys()));
        held.push_back(**block);
    }
    report += std::format("  exhausted after {} blocks\n", held.size());

    // Return one block by dropping it; the next acquire gets it back.
    const std::uint32_t returned = held.back().sdk_handle();
    held.pop_back();
    const auto again = pool->acquire();
    if (!again || !*again) {
        return std::unexpected("a dropped block did not return to its pool");
    }
    report += std::format("  dropped {:#x}, re-acquired {:#x}\n", returned, (*again)->sdk_handle());

    // What the device will read: the stamp, seen through an uncached mapping.
    const auto uncached = held.front().data().map<Caching::uncached>();
    if (!uncached) {
        return std::unexpected(uncached.error());
    }
    report += std::format("  block 0 through an uncached view: {:#04x} (payload), {:#04x} (meta)\n",
                          std::to_integer<int>(uncached->bytes()[0]),
                          std::to_integer<int>(held.front().meta()->bytes()[0]));
    return report;
}

std::expected<std::string, std::string> common_pools(const axera::Sys& sys) {
    const std::array<axera::PoolSpec, 3> floorplan{{
        {.block_size = 64U << 10U, .block_count = 2, .meta_size = 0, .partition = std::nullopt},
        {.block_size = 1U << 20U, .block_count = 2, .meta_size = 0, .partition = std::nullopt},
        {.block_size = 4U << 20U, .block_count = 1, .meta_size = 0, .partition = std::nullopt},
    }};
    const auto pools = axera::CommonPools<Caching::uncached>::create(sys, floorplan);
    if (!pools) {
        return std::unexpected(pools.error());
    }
    std::string report = "common pools:";
    for (const auto& spec : pools->specs()) {
        report += std::format(" {} x {} KiB", spec.block_count, spec.block_size >> 10U);
    }
    report += '\n';
    std::vector<axera::UncachedBlock> held;
    for (const std::uint32_t request : {10000U, 70000U, 900000U, 2000000U, 3000000U, 8000000U}) {
        const auto block = pools->acquire(request);
        if (!block) {
            return std::unexpected(block.error());
        }
        if (*block) {
            report += std::format("  {:>8} B -> block of {:>8} B\n", request, (*block)->data().size());
            held.push_back(**block);
        } else {
            report += std::format("  {:>8} B -> none free or large enough\n", request);
        }
    }
    return report;
}

std::expected<std::string, std::string> run() {
    const auto sys = axera::Sys::acquire();
    if (!sys) {
        return std::unexpected(sys.error());
    }
    auto a = user_pool(*sys);
    if (!a) {
        return a;
    }
    auto b = common_pools(*sys);
    if (!b) {
        return b;
    }
    return *a + *b;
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
