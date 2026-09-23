#include <axera/mipi/mipi.hpp>
#include <axera/mipi/sdk.hpp>
#include <axera/sys/sys.hpp>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include <fcntl.h>
#include <unistd.h>

#include <gtest/gtest.h>

namespace {

namespace mipi = axera::mipi;
using mipi::ClockLanes;
using mipi::RxConfig;

/// AX650C carries no camera receivers; its kernel refuses the module.
/// Read with one plain read(): the ax_proc files have no llseek handler,
/// and seeking them panics the kernel.
[[nodiscard]] bool camera_less_chip() {
    const int fd = ::open("/proc/ax_proc/chip_type", O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
        return false;
    }
    std::array<char, 64> buf{};
    const ssize_t n = ::read(fd, buf.data(), buf.size());
    ::close(fd);
    return n > 0 && std::string_view{buf.data(), static_cast<std::size_t>(n)}.starts_with("AX650C");
}

constexpr ClockLanes kClocks{std::uint8_t{1}, std::nullopt};

TEST(RxConfig, MipiLaneCountComesFromTheMap) {
    for (const std::vector<std::uint8_t>& lanes : {std::vector<std::uint8_t>{0}, {0, 1}, {0, 1, 2, 3},
                                                   {0, 1, 2, 3, 4, 5, 6, 7}}) {
        const auto c = RxConfig::mipi(mipi::Phy::dphy, lanes, 1440, kClocks);
        ASSERT_TRUE(c) << lanes.size();
        EXPECT_EQ(c->kind(), RxConfig::Kind::mipi);
        EXPECT_EQ(c->phy(), mipi::Phy::dphy);
        EXPECT_EQ(c->data_lanes().size(), lanes.size());
        EXPECT_FALSE(c->lvds_kind());
        EXPECT_FALSE(c->parallel_kind());
    }
}

TEST(RxConfig, RejectsLaneMapsTheSdkCannotEncode) {
    const std::vector<std::uint8_t> three{0, 1, 2};
    const std::vector<std::uint8_t> dup{0, 0};
    const std::vector<std::uint8_t> out_of_range{0, 16};
    const std::vector<std::uint8_t> none;
    EXPECT_FALSE(RxConfig::mipi(mipi::Phy::dphy, three, 800, kClocks));
    EXPECT_FALSE(RxConfig::mipi(mipi::Phy::dphy, dup, 800, kClocks));
    EXPECT_FALSE(RxConfig::mipi(mipi::Phy::dphy, out_of_range, 800, kClocks));
    EXPECT_FALSE(RxConfig::mipi(mipi::Phy::dphy, none, 800, kClocks));
    // LVDS has no 1-lane mode but a 10-lane one.
    const std::vector<std::uint8_t> one{0};
    const std::vector<std::uint8_t> ten{0, 1, 2, 3, 4, 5, 6, 7, 8, 9};
    EXPECT_FALSE(RxConfig::lvds(mipi::LvdsKind::lvds, one, 800, kClocks));
    EXPECT_TRUE(RxConfig::lvds(mipi::LvdsKind::lvds, ten, 800, kClocks));
    // More than 8 lanes is LVDS-only.
    EXPECT_FALSE(RxConfig::mipi(mipi::Phy::cphy, ten, 800, kClocks));
    EXPECT_FALSE(RxConfig::mipi(mipi::Phy::dphy, std::vector<std::uint8_t>{0, 1}, 800,
                                ClockLanes{std::uint8_t{200}, std::nullopt}));
}

TEST(RxConfig, SdkEncodingMatchesTheSampleDummyConfig) {
    // sample/common/common_config.h gDummyMipiRx
    const std::array<std::uint8_t, 4> lanes{0, 1, 2, 3};
    const auto c = RxConfig::mipi(mipi::Phy::dphy, lanes, 400, ClockLanes{std::uint8_t{1}, std::uint8_t{0}});
    ASSERT_TRUE(c);
    const AX_MIPI_RX_DEV_T dev = mipi::sdk::to_sdk(*c);
    EXPECT_EQ(dev.eInputMode, AX_INPUT_MODE_MIPI);
    EXPECT_EQ(dev.tMipiAttr.ePhyMode, AX_MIPI_PHY_TYPE_DPHY);
    EXPECT_EQ(dev.tMipiAttr.eLaneNum, AX_MIPI_DATA_LANE_4);
    EXPECT_EQ(dev.tMipiAttr.nDataRate, 400U);
    const std::array<AX_S8, 8> expected_map{0, 1, 2, 3, -1, -1, -1, -1};
    EXPECT_TRUE(std::ranges::equal(dev.tMipiAttr.nDataLaneMap, expected_map));
    EXPECT_EQ(dev.tMipiAttr.nClkLane[0], 1);
    EXPECT_EQ(dev.tMipiAttr.nClkLane[1], 0);
}

TEST(RxConfig, SdkRoundTripForEveryKind) {
    const std::array<std::uint8_t, 2> two{3, 2};
    const std::array<std::uint8_t, 16> sixteen{15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0};
    std::vector<RxConfig> configs{
        *RxConfig::mipi(mipi::Phy::cphy, two, 2500, ClockLanes{std::nullopt, std::uint8_t{4}}),
        *RxConfig::lvds(mipi::LvdsKind::sub_lvds, sixteen, 594, kClocks),
        *RxConfig::lvds(mipi::LvdsKind::hispi, two, 594, kClocks),
        *RxConfig::lvds(mipi::LvdsKind::slvs, two, 594, kClocks),
    };
    for (const auto kind : {mipi::ParallelKind::bt601, mipi::ParallelKind::bt656, mipi::ParallelKind::bt1120,
                            mipi::ParallelKind::dvp}) {
        configs.push_back(RxConfig::parallel(kind));
    }
    for (const RxConfig& c : configs) {
        const auto back = mipi::sdk::from_sdk(mipi::sdk::to_sdk(c));
        ASSERT_TRUE(back) << back.error();
        EXPECT_EQ(*back, c);
    }
    EXPECT_EQ(configs[3].lvds_kind(), mipi::LvdsKind::slvs);
    EXPECT_EQ(configs[4].parallel_kind(), mipi::ParallelKind::bt601);
    EXPECT_TRUE(configs[4].data_lanes().empty());
}

TEST(RxConfig, DecodingRejectsGarbage) {
    AX_MIPI_RX_DEV_T dev{};
    dev.eInputMode = static_cast<AX_INPUT_MODE_E>(42);
    EXPECT_FALSE(mipi::sdk::from_sdk(dev));
    dev            = {};
    dev.eInputMode = AX_INPUT_MODE_MIPI;
    dev.tMipiAttr.eLaneNum = AX_MIPI_DATA_LANE_4; // map says lane 0 is unused
    std::ranges::fill(dev.tMipiAttr.nDataLaneMap, AX_S8{-1});
    EXPECT_FALSE(mipi::sdk::from_sdk(dev));
    dev.tMipiAttr.ePhyMode = static_cast<AX_MIPI_PHY_TYPE_E>(7);
    EXPECT_FALSE(mipi::sdk::from_sdk(dev));
}

TEST(MipiRx, ModuleOnThisChip) {
    auto sys = axera::Sys::acquire();
    ASSERT_TRUE(sys) << sys.error();
    auto rx = mipi::MipiRx::acquire(*sys);
    if (camera_less_chip()) {
        // Measured on AX650C: the kernel driver refuses the receiver.
        ASSERT_FALSE(rx);
        EXPECT_NE(rx.error().find("AX_MIPI_RX_Init"), std::string::npos) << rx.error();
        EXPECT_NE(rx.error().find("AX_ERR_NOT_SUPPORT"), std::string::npos) << rx.error();
        // A second attempt fails the same way (no half-initialized state kept).
        auto again = mipi::MipiRx::acquire(*sys);
        ASSERT_FALSE(again);
        EXPECT_EQ(again.error(), rx.error());
        return; // lane combo / start / stop need a chip with receivers
    }
    ASSERT_TRUE(rx) << rx.error();
    // Reading a receiver never configured must not crash; its content is SDK-defined.
    (void)rx->config(0);
}

} // namespace
