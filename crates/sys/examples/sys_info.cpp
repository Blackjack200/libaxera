// What SYS knows about the board: chip, CMM layout and occupancy, the PTS
// clock, and where CMM places an allocation (plain and strongly aligned).

#include <axera/sys/cmm.hpp>
#include <axera/sys/sys.hpp>

#include <cstdlib>
#include <expected>
#include <format>
#include <iostream>
#include <string>
#include <string_view>
#include <utility>

namespace {

std::string_view chip_name(axera::Chip chip) {
    switch (chip) {
    case axera::Chip::ax650a: return "AX650A";
    case axera::Chip::ax650n: return "AX650N";
    case axera::Chip::ax650c: return "AX650C";
    case axera::Chip::ax750:  return "AX750";
    }
    return "?";
}

std::expected<std::string, std::string> run() {
    const auto sys = axera::Sys::acquire();
    if (!sys) {
        return std::unexpected(sys.error());
    }

    std::string report;
    const auto chip = sys->chip();
    report += std::format("chip        {}\n", chip ? chip_name(*chip) : chip.error());

    const auto partitions = sys->partitions();
    if (!partitions) {
        return std::unexpected(partitions.error());
    }
    for (const axera::Partition& p : *partitions) {
        report += std::format("partition   {:<12} 0x{:09X} {:>6} MiB\n", p.name(), std::to_underlying(p.base()),
                              p.size_bytes() >> 20U);
    }

    const auto status = sys->cmm_status();
    if (!status) {
        return std::unexpected(status.error());
    }
    report += std::format("cmm         {} MiB free of {} MiB, {} blocks\n", status->remaining_bytes >> 20U,
                          status->total_bytes >> 20U, status->block_count);

    const auto before = sys->pts();
    const auto after  = sys->pts();
    if (!before || !after) {
        return std::unexpected(before ? after.error() : before.error());
    }
    report += std::format("pts         {} (two reads {} apart)\n", before->time_since_epoch(), *after - *before);

    // A plain allocation is only page aligned; a 1 MiB alignment must be asked for.
    const auto plain = axera::CachedBuffer::allocate(*sys, 64U << 10U, "sys_info_plain");
    if (!plain) {
        return std::unexpected(plain.error());
    }
    const auto alignment = axera::CmmAlignment::of(1U << 20U);
    const auto aligned   = axera::CachedBuffer::allocate(*sys, 64U << 10U, *alignment, "sys_info_1m");
    if (!aligned) {
        return std::unexpected(aligned.error());
    }
    for (const auto& [label, buffer] : {std::pair{"plain", *plain}, std::pair{"1 MiB", *aligned}}) {
        const std::uint64_t phys = std::to_underlying(buffer.phys());
        const auto where = sys->locate(buffer.phys());
        if (!where || !*where) {
            return std::unexpected(std::format("CMM does not know its own allocation at 0x{:X}", phys));
        }
        report += std::format("alloc {:<6} 0x{:09X} (phys % 1 MiB = {:>6}), {} B to its end, {}\n", label, phys,
                              phys % (1U << 20U), (*where)->bytes_to_end,
                              (*where)->caching == axera::Caching::cached ? "cached" : "uncached");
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
