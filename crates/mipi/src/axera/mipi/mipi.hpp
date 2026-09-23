#pragma once

// MIPI/LVDS/parallel camera receiver (`ax_mipi_rx_api.h`, libax_mipi).
//
// The MSP V3.6.2 headers ship no `ax_mipi_tx_api.h`, although libax_mipi
// exports `AX_MIPI_TX_*`: without a declaration the ABI of those calls is
// unknown, and AX650 boards expose no `/dev/ax_mipi_tx`, so the transmitter
// is not wrapped. Likewise `AX_MIPI_RX_EnableClk`/`DisableClk` are exported
// but undeclared.

#include <axera/sys/sys.hpp>

#include <array>
#include <cstdint>
#include <expected>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace axera::mipi {

/// How the 16 PHY lanes are split between receivers (`AX_LANE_COMBO_MODE_E`).
enum class LaneCombo : std::uint8_t {
    l8_8           = 0,
    l8_4_4         = 1,
    l8_4_2_2       = 2,
    l8_2_2_2_2     = 3,
    l4_4_4_4       = 4,
    l4_4_4_2_2     = 5,
    l4_4_2_2_2_2   = 6,
    l4_2_2_2_2_2_2 = 7,
    l2x8           = 8, // eight 2-lane receivers
    l16            = 9,
};

enum class Phy : std::uint8_t { dphy = 0, cphy = 1 };

/// Serial interfaces sharing the LVDS lane description.
enum class LvdsKind : std::uint8_t { sub_lvds = 1, lvds = 2, hispi = 3, slvs = 4 };

/// Parallel interfaces, which carry no lane description.
enum class ParallelKind : std::uint8_t { bt601 = 5, bt656 = 6, bt1120 = 7, dvp = 8 };

/// Clock lane assignment (`nClkLane[2]`): the PHY lane index each of the two
/// clock inputs uses, or absent.
using ClockLanes = std::array<std::optional<std::uint8_t>, 2>;

/// One receiver's input description (`AX_MIPI_RX_DEV_T`).
///
/// The lane count is not stored: it is the length of the data-lane map, so
/// a count that disagrees with the map cannot be expressed. Named
/// constructors reject maps whose length the SDK has no enumerator for
/// (MIPI: 1, 2, 4, 8; LVDS family: 2, 4, 8, 10, 12, 16), duplicate lanes,
/// and lane indices beyond the PHY's 16.
class RxConfig {
public:
    [[nodiscard]] static std::optional<RxConfig>
        mipi(Phy phy, std::span<const std::uint8_t> data_lanes, std::uint32_t data_rate_mbps, ClockLanes clock_lanes);

    [[nodiscard]] static std::optional<RxConfig> lvds(LvdsKind kind, std::span<const std::uint8_t> data_lanes,
                                                      std::uint32_t data_rate_mbps, ClockLanes clock_lanes);

    [[nodiscard]] static RxConfig parallel(ParallelKind kind) noexcept;

    enum class Kind : std::uint8_t { mipi, lvds, parallel };
    [[nodiscard]] Kind kind() const noexcept;

    /// For `Kind::mipi`.
    [[nodiscard]] std::optional<Phy> phy() const noexcept;
    /// For `Kind::lvds`.
    [[nodiscard]] std::optional<LvdsKind> lvds_kind() const noexcept;
    /// For `Kind::parallel`.
    [[nodiscard]] std::optional<ParallelKind> parallel_kind() const noexcept;

    /// Empty for parallel interfaces.
    [[nodiscard]] std::span<const std::uint8_t> data_lanes() const noexcept { return lanes_; }
    [[nodiscard]] std::uint32_t data_rate_mbps() const noexcept { return rate_; }
    [[nodiscard]] const ClockLanes& clock_lanes() const noexcept { return clocks_; }

    friend bool operator==(const RxConfig&, const RxConfig&) = default;

private:
    friend class RxConfigSdkAccess;

    RxConfig() = default;

    std::uint8_t input_mode_ = 0; // AX_INPUT_MODE_E
    Phy phy_                 = Phy::dphy;
    std::vector<std::uint8_t> lanes_;
    std::uint32_t rate_ = 0;
    ClockLanes clocks_{};
};

class Receiver;

/// The receiver module (`AX_MIPI_RX_Init` / `DeInit`). A shared handle.
///
/// On AX650C the kernel refuses the module (`AX_MIPI_RX_Init` returns
/// NOT_SUPPORT, measured): only AX650N/A carry the camera receivers.
class MipiRx {
public:
    [[nodiscard]] static std::expected<MipiRx, std::string> acquire(const Sys& sys);

    MipiRx(const MipiRx&)            = default;
    MipiRx& operator=(const MipiRx&) = default;
    ~MipiRx()                        = default;

    /// Split the PHY lanes between receivers (`AX_MIPI_RX_SetLaneCombo`).
    /// Global: applies to every receiver.
    [[nodiscard]] std::expected<void, std::string> set_lane_combo(LaneCombo combo) const;

    /// The configuration receiver `device` holds (`AX_MIPI_RX_GetAttr`).
    [[nodiscard]] std::expected<RxConfig, std::string> config(std::uint8_t device) const;

    /// Configure, reset and start receiver `device` (`SetAttr`, `Reset`,
    /// `Start`); the returned handle stops it (`AX_MIPI_RX_Stop`).
    [[nodiscard]] std::expected<Receiver, std::string> start(std::uint8_t device, const RxConfig& config) const;

private:
    explicit MipiRx(std::shared_ptr<const void> use) noexcept : use_{std::move(use)} {}

    std::shared_ptr<const void> use_;
};

/// A started receiver. A shared handle: stopped with the last copy.
class Receiver {
public:
    Receiver(const Receiver&)            = default;
    Receiver& operator=(const Receiver&) = default;
    ~Receiver()                          = default;

    [[nodiscard]] std::uint8_t device() const noexcept;

private:
    friend class MipiRx;
    struct Running;

    explicit Receiver(std::shared_ptr<const Running> running) noexcept : running_{std::move(running)} {}

    std::shared_ptr<const Running> running_;
};

} // namespace axera::mipi
