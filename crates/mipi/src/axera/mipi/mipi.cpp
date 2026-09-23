#include <axera/mipi/mipi.hpp>
#include <axera/mipi/sdk.hpp>
#include <axera/sys/module_init.hpp>
#include <axera/sys/status.hpp>
#include <axera/sys/sys.hpp>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <format>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include <ax_mipi_rx_api.h>

namespace axera::mipi {

static_assert(static_cast<int>(LaneCombo::l16) == AX_LANE_COMBO_MODE_9);
static_assert(static_cast<int>(LaneCombo::l2x8) == AX_LANE_COMBO_MODE_8);
static_assert(static_cast<int>(Phy::cphy) == AX_MIPI_PHY_TYPE_CPHY);
static_assert(static_cast<int>(LvdsKind::sub_lvds) == AX_INPUT_MODE_SUBLVDS);
static_assert(static_cast<int>(LvdsKind::slvs) == AX_INPUT_MODE_SLVS);
static_assert(static_cast<int>(ParallelKind::bt601) == AX_INPUT_MODE_BT601);
static_assert(static_cast<int>(ParallelKind::dvp) == AX_INPUT_MODE_DVP);

namespace {

constexpr std::array<std::size_t, 4> mipi_lane_counts{1, 2, 4, 8};
constexpr std::array<std::size_t, 6> lvds_lane_counts{2, 4, 8, 10, 12, 16};

[[nodiscard]] bool distinct_below(std::span<const std::uint8_t> lanes, std::size_t limit) {
    std::vector<std::uint8_t> sorted{lanes.begin(), lanes.end()};
    std::ranges::sort(sorted);
    return std::ranges::adjacent_find(sorted) == sorted.end() &&
           std::ranges::all_of(sorted, [limit](std::uint8_t l) { return l < limit; });
}

[[nodiscard]] bool clocks_valid(const ClockLanes& clocks) {
    return std::ranges::all_of(clocks, [](const std::optional<std::uint8_t>& c) { return !c || *c < 127; });
}

template <std::size_t N>
void write_lanes(std::span<const std::uint8_t> lanes, AX_S8 (&map)[N]) noexcept {
    std::span out{map};
    std::ranges::fill(out, AX_S8{-1});
    for (std::size_t i = 0; i < lanes.size() && i < N; ++i) {
        out[i] = static_cast<AX_S8>(lanes[i]);
    }
}

void write_clocks(const ClockLanes& clocks, AX_S8 (&map)[AX_MIPI_CLK_LANE_MAX]) noexcept {
    std::span out{map};
    for (std::size_t i = 0; i < clocks.size(); ++i) {
        out[i] = clocks[i] ? static_cast<AX_S8>(*clocks[i]) : AX_S8{-1};
    }
}

/// The used prefix of an SDK lane map: `count` non-negative entries.
template <std::size_t N>
[[nodiscard]] std::optional<std::vector<std::uint8_t>> read_lanes(const AX_S8 (&map)[N], std::size_t count) {
    if (count > N) {
        return std::nullopt;
    }
    std::vector<std::uint8_t> lanes;
    for (const AX_S8 l : std::span{map}.first(count)) {
        if (l < 0) {
            return std::nullopt;
        }
        lanes.push_back(static_cast<std::uint8_t>(l));
    }
    return lanes;
}

[[nodiscard]] ClockLanes read_clocks(const AX_S8 (&map)[AX_MIPI_CLK_LANE_MAX]) {
    ClockLanes clocks{};
    const std::span in{map};
    for (std::size_t i = 0; i < clocks.size(); ++i) {
        if (in[i] >= 0) {
            clocks[i] = static_cast<std::uint8_t>(in[i]);
        }
    }
    return clocks;
}

} // namespace

class RxConfigSdkAccess {
public:
    static RxConfig make(std::uint8_t mode, Phy phy, std::vector<std::uint8_t> lanes, std::uint32_t rate,
                         ClockLanes clocks) {
        RxConfig c;
        c.input_mode_ = mode;
        c.phy_        = phy;
        c.lanes_      = std::move(lanes);
        c.rate_       = rate;
        c.clocks_     = clocks;
        return c;
    }

    static std::uint8_t mode(const RxConfig& c) noexcept { return c.input_mode_; }
    static Phy phy(const RxConfig& c) noexcept { return c.phy_; }
};

std::optional<RxConfig> RxConfig::mipi(Phy phy, std::span<const std::uint8_t> data_lanes, std::uint32_t data_rate_mbps,
                                       ClockLanes clock_lanes) {
    if (!std::ranges::contains(mipi_lane_counts, data_lanes.size()) ||
        !distinct_below(data_lanes, AX_LVDS_LANE_NUM_MAX) || !clocks_valid(clock_lanes)) {
        return std::nullopt;
    }
    return RxConfigSdkAccess::make(AX_INPUT_MODE_MIPI, phy, {data_lanes.begin(), data_lanes.end()}, data_rate_mbps,
                                   clock_lanes);
}

std::optional<RxConfig> RxConfig::lvds(LvdsKind kind, std::span<const std::uint8_t> data_lanes,
                                       std::uint32_t data_rate_mbps, ClockLanes clock_lanes) {
    if (!std::ranges::contains(lvds_lane_counts, data_lanes.size()) ||
        !distinct_below(data_lanes, AX_LVDS_LANE_NUM_MAX) || !clocks_valid(clock_lanes)) {
        return std::nullopt;
    }
    return RxConfigSdkAccess::make(std::to_underlying(kind), Phy::dphy, {data_lanes.begin(), data_lanes.end()},
                                   data_rate_mbps, clock_lanes);
}

RxConfig RxConfig::parallel(ParallelKind kind) noexcept {
    RxConfig c;
    c.input_mode_ = std::to_underlying(kind);
    return c;
}

RxConfig::Kind RxConfig::kind() const noexcept {
    if (input_mode_ == AX_INPUT_MODE_MIPI) {
        return Kind::mipi;
    }
    if (input_mode_ <= AX_INPUT_MODE_SLVS) {
        return Kind::lvds;
    }
    return Kind::parallel;
}

std::optional<Phy> RxConfig::phy() const noexcept {
    return kind() == Kind::mipi ? std::optional{phy_} : std::nullopt;
}

std::optional<LvdsKind> RxConfig::lvds_kind() const noexcept {
    return kind() == Kind::lvds ? std::optional{static_cast<LvdsKind>(input_mode_)} : std::nullopt;
}

std::optional<ParallelKind> RxConfig::parallel_kind() const noexcept {
    return kind() == Kind::parallel ? std::optional{static_cast<ParallelKind>(input_mode_)} : std::nullopt;
}

namespace sdk {

AX_MIPI_RX_DEV_T to_sdk(const RxConfig& config) noexcept {
    AX_MIPI_RX_DEV_T dev{};
    dev.eInputMode = static_cast<AX_INPUT_MODE_E>(RxConfigSdkAccess::mode(config));
    switch (config.kind()) {
    case RxConfig::Kind::mipi:
        dev.tMipiAttr.ePhyMode  = static_cast<AX_MIPI_PHY_TYPE_E>(RxConfigSdkAccess::phy(config));
        dev.tMipiAttr.eLaneNum  = static_cast<AX_MIPI_LANE_NUM_E>(config.data_lanes().size());
        dev.tMipiAttr.nDataRate = config.data_rate_mbps();
        write_lanes(config.data_lanes(), dev.tMipiAttr.nDataLaneMap);
        write_clocks(config.clock_lanes(), dev.tMipiAttr.nClkLane);
        break;
    case RxConfig::Kind::lvds:
        dev.tLvdsAttr.eLaneNum  = static_cast<AX_SLVDS_LANE_NUM_E>(config.data_lanes().size());
        dev.tLvdsAttr.nDataRate = config.data_rate_mbps();
        write_lanes(config.data_lanes(), dev.tLvdsAttr.nDataLaneMap);
        write_clocks(config.clock_lanes(), dev.tLvdsAttr.nClkLane);
        break;
    case RxConfig::Kind::parallel:
        break;
    }
    return dev;
}

std::expected<RxConfig, std::string> from_sdk(const AX_MIPI_RX_DEV_T& dev) {
    switch (dev.eInputMode) {
    case AX_INPUT_MODE_MIPI: {
        if (dev.tMipiAttr.ePhyMode != AX_MIPI_PHY_TYPE_DPHY && dev.tMipiAttr.ePhyMode != AX_MIPI_PHY_TYPE_CPHY) {
            return std::unexpected(std::format("MIPI RX: unknown PHY {}", static_cast<int>(dev.tMipiAttr.ePhyMode)));
        }
        const auto lanes = read_lanes(dev.tMipiAttr.nDataLaneMap, static_cast<std::size_t>(dev.tMipiAttr.eLaneNum));
        const auto config =
            lanes ? RxConfig::mipi(static_cast<Phy>(dev.tMipiAttr.ePhyMode), *lanes, dev.tMipiAttr.nDataRate,
                                   read_clocks(dev.tMipiAttr.nClkLane))
                  : std::nullopt;
        if (!config) {
            return std::unexpected(std::format("MIPI RX: invalid MIPI lane map ({} lanes)",
                                               static_cast<int>(dev.tMipiAttr.eLaneNum)));
        }
        return *config;
    }
    case AX_INPUT_MODE_SUBLVDS:
    case AX_INPUT_MODE_LVDS:
    case AX_INPUT_MODE_HISPI:
    case AX_INPUT_MODE_SLVS: {
        const auto lanes = read_lanes(dev.tLvdsAttr.nDataLaneMap, static_cast<std::size_t>(dev.tLvdsAttr.eLaneNum));
        const auto config = lanes ? RxConfig::lvds(static_cast<LvdsKind>(dev.eInputMode), *lanes,
                                                   dev.tLvdsAttr.nDataRate, read_clocks(dev.tLvdsAttr.nClkLane))
                                  : std::nullopt;
        if (!config) {
            return std::unexpected(std::format("MIPI RX: invalid LVDS lane map ({} lanes)",
                                               static_cast<int>(dev.tLvdsAttr.eLaneNum)));
        }
        return *config;
    }
    case AX_INPUT_MODE_BT601:
    case AX_INPUT_MODE_BT656:
    case AX_INPUT_MODE_BT1120:
    case AX_INPUT_MODE_DVP:
        return RxConfig::parallel(static_cast<ParallelKind>(dev.eInputMode));
    case AX_INPUT_MODE_MAX:
        break;
    }
    return std::unexpected(std::format("MIPI RX: unknown input mode {}", static_cast<int>(dev.eInputMode)));
}

} // namespace sdk

// --- Module ----------------------------------------------------------------------

namespace {
ModuleRegistry registry;
} // namespace

std::expected<MipiRx, std::string> MipiRx::acquire(const Sys& sys) {
    auto use = acquire_module(
        registry, sys, "AX_MIPI_RX_Init", [] { return AX_MIPI_RX_Init(); }, +[]() -> std::int32_t { return AX_MIPI_RX_DeInit(); },
        "AX_MIPI_RX_DeInit");
    if (!use) {
        return std::unexpected(std::move(use).error());
    }
    return MipiRx{std::move(*use)};
}

std::expected<void, std::string> MipiRx::set_lane_combo(LaneCombo combo) const {
    return check_status("AX_MIPI_RX_SetLaneCombo",
                        AX_MIPI_RX_SetLaneCombo(static_cast<AX_LANE_COMBO_MODE_E>(std::to_underlying(combo))));
}

std::expected<RxConfig, std::string> MipiRx::config(std::uint8_t device) const {
    AX_MIPI_RX_DEV_T dev{};
    if (auto ok = check_status("AX_MIPI_RX_GetAttr", AX_MIPI_RX_GetAttr(device, &dev)); !ok) {
        return std::unexpected(std::move(ok).error());
    }
    return sdk::from_sdk(dev);
}

struct Receiver::Running {
    Running(std::shared_ptr<const void> use, std::uint8_t device) noexcept : use{std::move(use)}, device{device} {}
    Running(const Running&)            = delete;
    Running& operator=(const Running&) = delete;
    ~Running() {
        if (const AX_S32 s = AX_MIPI_RX_Stop(device); s != 0) {
            report_teardown_failure("AX_MIPI_RX_Stop", s);
        }
    }

    std::shared_ptr<const void> use;
    std::uint8_t device;
};

std::expected<Receiver, std::string> MipiRx::start(std::uint8_t device, const RxConfig& config) const {
    const AX_MIPI_RX_DEV_T dev = sdk::to_sdk(config);
    if (auto ok = check_status("AX_MIPI_RX_SetAttr", AX_MIPI_RX_SetAttr(device, &dev)); !ok) {
        return std::unexpected(std::move(ok).error());
    }
    if (auto ok = check_status("AX_MIPI_RX_Reset", AX_MIPI_RX_Reset(device)); !ok) {
        return std::unexpected(std::move(ok).error());
    }
    if (auto ok = check_status("AX_MIPI_RX_Start", AX_MIPI_RX_Start(device)); !ok) {
        return std::unexpected(std::move(ok).error());
    }
    return Receiver{std::make_shared<const Receiver::Running>(use_, device)};
}

std::uint8_t Receiver::device() const noexcept { return running_->device; }

} // namespace axera::mipi
