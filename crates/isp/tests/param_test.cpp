// Parameter blocks without hardware: storage, shared-field accessors, the
// module table against the vendor structs, and the compile-time direction
// rules of read/write.

#include <axera/isp/iq.hpp>
#include <axera/isp/isp.hpp>
#include <axera/isp/param.hpp>
#include <axera/isp/sdk.hpp>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <utility>

#include <gtest/gtest.h>

namespace {

namespace isp = axera::isp;
using isp::Module;

template <Module M>
concept Readable = requires(const isp::IspPipe& p) { isp::read<M>(p); };
template <Module M>
concept Writable = requires(const isp::IspPipe& p, const isp::Param<M>& v) { isp::write(p, v); };
template <Module M>
concept Enableable = requires(isp::Param<M> p) { p.set_enabled(true); };
template <Module M>
concept Tunable = requires(isp::Param<M> p) { p.set_tuning_mode(isp::TuningMode::automatic); };

// Directions are part of the type.
static_assert(Readable<Module::blc> && Writable<Module::blc>);
static_assert(Readable<Module::ae_statistics> && !Writable<Module::ae_statistics>);
static_assert(Readable<Module::ae_status> && !Writable<Module::ae_status>);
static_assert(!Readable<Module::fpn_calibration> && !Writable<Module::fpn_calibration>);
static_assert(!Readable<Module::flicker_params>);
// Shared fields exist exactly where the vendor struct has them.
static_assert(Enableable<Module::blc> && Tunable<Module::blc>);
static_assert(Enableable<Module::gbl> && !Tunable<Module::gbl>);
static_assert(!Enableable<Module::csc> && !Tunable<Module::csc>);
static_assert(!Enableable<Module::dark_shading> && Tunable<Module::dark_shading>);
static_assert(!Enableable<Module::ae_stat_config>); // two enables, before/after HDR

template <std::size_t... I>
void for_each_module(auto&& f, std::index_sequence<I...>) {
    (f(std::integral_constant<Module, static_cast<Module>(I)>{}), ...);
}

TEST(Param, EveryBlockIsItsVendorStructZeroed) {
    for_each_module(
        []<Module M>(std::integral_constant<Module, M>) {
            const isp::Param<M> p;
            const auto bytes = isp::ParamAccess::bytes(p);
            EXPECT_EQ(bytes.size(), sizeof(isp::sdk::sdk_type_t<M>)) << isp::traits(M).name;
            EXPECT_TRUE(std::ranges::all_of(bytes, [](std::byte b) { return b == std::byte{0}; }))
                << isp::traits(M).name;
        },
        std::make_index_sequence<isp::module_count>{});
}

TEST(Param, SharedFieldsMapToTheVendorMembers) {
    isp::BlcParam blc;
    EXPECT_FALSE(blc.enabled());
    blc.set_enabled(true);
    EXPECT_TRUE(blc.enabled());
    EXPECT_EQ(isp::sdk::fields(blc).nBlcEnable, 1);
    blc.set_tuning_mode(isp::TuningMode::automatic);
    EXPECT_EQ(isp::sdk::fields(blc).nAutoMode, 1);
    EXPECT_EQ(blc.tuning_mode(), isp::TuningMode::automatic);
    isp::sdk::fields(blc).nAutoMode = 0;
    EXPECT_EQ(blc.tuning_mode(), isp::TuningMode::manual);

    // AX_BOOL-typed enable (FPN) and a trailing-name enable (DIS).
    isp::FpnParam fpn;
    fpn.set_enabled(true);
    EXPECT_EQ(isp::sdk::fields(fpn).nFpnEnable, AX_TRUE);
    isp::DisParam dis;
    dis.set_enabled(true);
    EXPECT_EQ(isp::sdk::fields(dis).bDisEnable, 1);
    dis.set_enabled(false);
    EXPECT_FALSE(dis.enabled());

    isp::Param<Module::awb1_stat_config> awb1;
    awb1.set_enabled(true);
    EXPECT_EQ(isp::sdk::fields(awb1).nEnable, 1);
}

TEST(Param, ValueSemanticsAndBytewiseEquality) {
    isp::CcParam a;
    isp::sdk::fields(a).nCcEn = 1;
    isp::CcParam b = a;
    EXPECT_EQ(a, b);
    isp::sdk::fields(b).nCcEn = 0;
    EXPECT_NE(a, b);
    EXPECT_TRUE(a.enabled()); // deep copy: a unaffected
    isp::CcParam c = std::move(b);
    EXPECT_FALSE(c.enabled());
}

TEST(Param, StatisticsSequenceAndViews) {
    isp::AeStatistics stats;
    isp::sdk::fields(stats).nSeqNum = 1234;
    EXPECT_EQ(stats.sequence(), 1234U);

    AX_ISP_AWB_STAT_INFO_T raw{};
    raw.nSeqNum                              = 77;
    raw.tAwbGridStats.nZoneRowSize           = 54;
    const isp::View<Module::awb0_statistics> v = isp::sdk::view<Module::awb0_statistics>(raw);
    EXPECT_EQ(v.sequence(), 77U);
    EXPECT_EQ(&isp::sdk::fields(v), &raw); // no copy
    const auto kept = v.copy();
    EXPECT_EQ(kept.sequence(), 77U);
    EXPECT_EQ(isp::sdk::fields(kept).tAwbGridStats.nZoneRowSize, 54);
}

TEST(Traits, NamesTheVendorStructs) {
    EXPECT_EQ(isp::traits(Module::lut3d).name, "AX_ISP_IQ_3DLUT_PARAM_T");
    EXPECT_EQ(isp::traits(Module::af_scan_info).name, "AX_ISP_CAF_SCAN_FV_INFO");
    std::size_t readable = 0;
    std::size_t writable = 0;
    for (std::size_t i = 0; i < isp::module_count; ++i) {
        readable += isp::traits(static_cast<Module>(i)).readable ? 1U : 0U;
        writable += isp::traits(static_cast<Module>(i)).writable ? 1U : 0U;
    }
    EXPECT_EQ(writable, 45U); // 36 IQ + 6 stat configs + 3 3A
    EXPECT_EQ(readable, writable + 13U);
}

TEST(Values, FixedPointAccessors) {
    EXPECT_DOUBLE_EQ(isp::af::Position{-1024}.value(), -1.0);
    EXPECT_DOUBLE_EQ(isp::ae::SyncRatio{}.ratio.value(), 1.0);
    EXPECT_DOUBLE_EQ(isp::awb::SyncRatio{}.b.value(), 1.0);
    EXPECT_DOUBLE_EQ(isp::AwbResult{}.r.value(), 1.0);
}

} // namespace
