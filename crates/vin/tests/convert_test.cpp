// Typed <-> SDK encodings of every VIN value type. These pin the meaning of
// each field against the vendor struct, which the camera-less AX650C cannot
// confirm through the driver.

#include <axera/frame/format.hpp>
#include <axera/frame/frame.hpp>
#include <axera/vin/sdk.hpp>
#include <axera/vin/types.hpp>

#include <array>
#include <cstdint>
#include <optional>
#include <vector>

#include <gtest/gtest.h>

namespace {

namespace vin = axera::vin;
using axera::Compression;
using axera::PixelFormat;

[[nodiscard]] vin::PipeId pipe(std::uint32_t id) { return *vin::PipeId::of(id); }

/// sample/common/common_config.h gDummyDevAttr (TPG, offline, raw10 4K).
[[nodiscard]] vin::DeviceConfig dummy_device() {
    return vin::DeviceConfig{
        .mode         = vin::DeviceMode::offline,
        .interface    = vin::Interface::tpg(),
        .hdr_mode     = vin::HdrMode::linear,
        .bayer        = vin::Bayer::rggb,
        .pixel_format = PixelFormat::bayer_raw_10bpp,
        .regions      = {vin::ExposureRegion{.window = {0, 0, 3840, 2160}, .stride = 0}},
    };
}

TEST(Ids, AreBoundedAtConstruction) {
    EXPECT_TRUE(vin::DeviceId::of(7));
    EXPECT_FALSE(vin::DeviceId::of(8));
    EXPECT_TRUE(vin::PipeId::of(15));
    EXPECT_FALSE(vin::PipeId::of(16));
    EXPECT_TRUE(vin::StitchGroupId::of(3));
    EXPECT_FALSE(vin::StitchGroupId::of(4));
    EXPECT_EQ(vin::PipeId::of(9)->value(), 9);
    EXPECT_LT(*vin::PipeId::of(1), *vin::PipeId::of(2));
}

TEST(Fixed, KeepsTheSdkEncodingExactly) {
    const vin::UFixed<10> gain{0x600};
    EXPECT_DOUBLE_EQ(gain.value(), 1.5);
    const vin::UFixed<8, std::uint16_t> wb{256};
    EXPECT_DOUBLE_EQ(wb.value(), 1.0);
}

TEST(DeviceConfig, SampleDummyEncoding) {
    const AX_VIN_DEV_ATTR_T a = vin::sdk::to_sdk(dummy_device());
    EXPECT_EQ(a.eDevMode, AX_VIN_DEV_OFFLINE);
    EXPECT_EQ(a.eSnsIntfType, AX_SNS_INTF_TYPE_TPG);
    EXPECT_EQ(a.eSnsMode, AX_SNS_LINEAR_MODE);
    EXPECT_EQ(a.ePixelFmt, AX_FORMAT_BAYER_RAW_10BPP);
    EXPECT_EQ(a.bImgDataEnable, AX_TRUE);
    EXPECT_EQ(a.bNonImgDataEnable, AX_FALSE);
    EXPECT_EQ(a.tDevImgRgn[0].nWidth, 3840U);
    EXPECT_EQ(a.tDevImgRgn[0].nHeight, 2160U);
    EXPECT_EQ(a.tDevImgRgn[1].nWidth, 0U);
    EXPECT_EQ(a.tCompressInfo.enCompressMode, AX_COMPRESS_MODE_NONE);
    EXPECT_EQ(a.tFrameRateCtrl.fSrcFrameRate, AX_INVALID_FRMRATE);
    EXPECT_EQ(a.eDevWorkMode, AX_VIN_DEV_WORK_MODE_1MULTIPLEX);
}

TEST(DeviceConfig, RoundTripsEveryInterface) {
    vin::MipiInterface mipi{
        .image_filter = std::array<vin::VcDt, 4>{vin::VcDt{0, 0x2B}, {1, 0x2B}, {2, 0x2C}, {3, 0x2C}},
        .info_filter  = std::nullopt,
        .line_info    = vin::LineInfo{.mode = vin::LineInfoMode::line_info_4px, .mask = {1, 2, 3, 4}, .value = {5, 6, 7, 8}},
    };
    vin::LvdsInterface lvds{.sync_mode = vin::LvdsSyncCode::hispi_packetized_sp_hdr, .lanes = 10,
                            .match_every_frame = true, .info_height = 12};
    lvds.sync_codes.at(15).at(3) = {0xAB0, 0xB60, 0x800, 0x9D0};
    lvds.sync_codes.at(0).at(0)  = {1, 2, 3, 4};
    const vin::DvpInterface dvp{.pins = vin::DvpDataPins::from6,
                                .sync = {vin::SyncPolarity::low, vin::SyncPolarity::high}};
    const vin::BtInterface bt{.channels  = vin::BtDataChannels::dual,
                              .sync_mode = vin::BtSyncMode::external,
                              .sync      = {vin::SyncPolarity::high, vin::SyncPolarity::low},
                              .blank     = {1, 1920, 3, 4, 1080, 6},
                              .header    = vin::BtSyncHeader::bytes8,
                              .data_bits = vin::BtDataBits::bits_7_0,
                              .yc_order  = vin::YcOrder::luma_first};
    const std::vector<vin::Interface> interfaces{
        vin::Interface::mipi_raw(mipi), vin::Interface::mipi_yuv(vin::MipiInterface{}), vin::Interface::sub_lvds(lvds),
        vin::Interface::hispi(lvds),    vin::Interface::dvp(dvp),                       vin::Interface::bt601(bt),
        vin::Interface::bt656(bt),      vin::Interface::bt1120(bt),                     vin::Interface::tpg()};
    for (const vin::Interface& intf : interfaces) {
        vin::DeviceConfig c = dummy_device();
        c.interface         = intf;
        c.hdr_mode          = vin::HdrMode::hdr3x;
        c.regions           = {{{0, 0, 1920, 1080}, 1920}, {{0, 1090, 1920, 1080}, 1920}, {{8, 8, 64, 64}, 64}};
        c.multiplex         = vin::Multiplex::x2;
        c.trigger           = vin::TriggerMode::on_demand;
        c.capture_image     = false;
        c.non_image_bytes   = 4096;
        c.output_mode       = vin::SensorOutputMode::dcg_hdr;
        c.frame_rate        = vin::FrameRate{.source = 30.0F, .target = 15.0F};
        c.compression       = *Compression::lossy(4);
        c.yuv422_to_420_factor = 2;
        const auto back = vin::sdk::from_sdk(vin::sdk::to_sdk(c));
        ASSERT_TRUE(back) << back.error();
        EXPECT_EQ(*back, c) << static_cast<int>(intf.kind());
        EXPECT_EQ(back->interface.kind(), intf.kind());
    }
}

TEST(DeviceConfig, DecodingRejectsUndefinedEnumerators) {
    AX_VIN_DEV_ATTR_T a = vin::sdk::to_sdk(dummy_device());
    a.eSnsIntfType      = static_cast<AX_SNS_INTF_TYPE_E>(77);
    const auto bad_intf = vin::sdk::from_sdk(a);
    ASSERT_FALSE(bad_intf);
    EXPECT_NE(bad_intf.error().find("interface"), std::string::npos) << bad_intf.error();

    a              = vin::sdk::to_sdk(dummy_device());
    a.eBayerPattern = static_cast<AX_BAYER_PATTERN_E>(5); // gap between MONO and RGBIR
    EXPECT_FALSE(vin::sdk::from_sdk(a));

    a          = vin::sdk::to_sdk(dummy_device());
    a.ePixelFmt = static_cast<AX_IMG_FORMAT_E>(0x7F);
    EXPECT_FALSE(vin::sdk::from_sdk(a));

    a = vin::sdk::to_sdk(dummy_device());
    a.tCompressInfo = {AX_COMPRESS_MODE_LOSSY, 11}; // beyond the SDK's lossy range
    EXPECT_FALSE(vin::sdk::from_sdk(a));

    a          = vin::sdk::to_sdk(dummy_device());
    a.eSnsMode = AX_SNS_MODE_NONE;
    EXPECT_FALSE(vin::sdk::from_sdk(a));
}

TEST(PipeConfig, SampleDummyEncodingAndRoundTrip) {
    // sample gDummyPipeAttr: raw10 4K, 3DNR uncompressed, AINR lossless.
    vin::PipeConfig c{
        .mode             = vin::PipeMode::normal0,
        .region           = {0, 0, 3840, 2160},
        .stride           = 3840,
        .bayer            = vin::Bayer::rggb,
        .pixel_format     = PixelFormat::bayer_raw_10bpp,
        .hdr_mode         = vin::HdrMode::linear,
        .ainr_compression = Compression::lossless(),
    };
    const AX_VIN_PIPE_ATTR_T a = vin::sdk::to_sdk(c);
    EXPECT_EQ(a.tNrAttr.t3DnrAttr.tCompressInfo.enCompressMode, AX_COMPRESS_MODE_NONE);
    EXPECT_EQ(a.tNrAttr.tAinrAttr.tCompressInfo.enCompressMode, AX_COMPRESS_MODE_LOSSLESS);
    EXPECT_EQ(a.tNrAttr.t3DnrAttr.bPwlEnable, AX_FALSE);
    EXPECT_EQ(a.tWarpAttr.eWarpEngine, AX_WARP_ENGINE_GDC);
    auto back = vin::sdk::from_sdk(a);
    ASSERT_TRUE(back) << back.error();
    EXPECT_EQ(*back, c);

    c.mode        = vin::PipeMode::sub_yuv;
    c.warp        = vin::Warp::vdsp(vin::VdspCore::balanced);
    c.motion      = {.estimate = true, .compensate = false, .share = true};
    c.fusion      = vin::Fusion::dual_vision;
    c.combination = vin::Combination::mode0;
    c.ai_isp      = true;
    c.frame_rate  = vin::FrameRate{60.0F, 30.0F};
    const AX_VIN_PIPE_ATTR_T v = vin::sdk::to_sdk(c);
    EXPECT_EQ(v.tWarpAttr.eWarpEngine, AX_WARP_ENGINE_VDSP);
    EXPECT_EQ(v.tWarpAttr.uWarpMode.eVdspMode, AX_VDSP_MODE_AUTO);
    EXPECT_EQ(v.ePipeWorkMode, AX_VIN_PIPE_SUB_YUV_MODE);
    back = vin::sdk::from_sdk(v);
    ASSERT_TRUE(back) << back.error();
    EXPECT_EQ(*back, c);
    EXPECT_EQ(back->warp.vdsp_core(), vin::VdspCore::balanced);
    EXPECT_FALSE(vin::Warp::gdc().vdsp_core());

    AX_VIN_PIPE_ATTR_T bad = v;
    bad.ePipeWorkMode      = static_cast<AX_VIN_PIPE_WORK_MODE_E>(5);
    EXPECT_FALSE(vin::sdk::from_sdk(bad));
}

TEST(ChannelConfig, RoundTrip) {
    const vin::ChannelConfig c{.width = 1920, .height = 1080, .stride = 1920,
                               .pixel_format = PixelFormat::yuv420_semiplanar, .depth = 3,
                               .compression = *Compression::lossy(8), .frame_rate = vin::FrameRate{30, 10}};
    const AX_VIN_CHN_ATTR_T a = vin::sdk::to_sdk(c);
    EXPECT_EQ(a.eImgFormat, AX_FORMAT_YUV420_SEMIPLANAR);
    EXPECT_EQ(a.nDepth, 3U);
    const auto back = vin::sdk::from_sdk(a);
    ASSERT_TRUE(back) << back.error();
    EXPECT_EQ(*back, c);
}

TEST(Ftc, RoundTrips) {
    const vin::PowerSync ps{.trigger = vin::SyncTrigger::outside_adaptive, .elec_in_gpio = 12, .sync_out_gpio = 13,
                            .follow_cycle = 2, .tolerance_below = -3, .tolerance_above = 4, .elec_frequency = 50,
                            .trigger_frequency = 25, .delay_us = 100, .strobe_gpios = {1, 2, 3, 4, 5, 6, 7, 8, 9}};
    const auto ps_back = vin::sdk::from_sdk(vin::sdk::to_sdk(ps));
    ASSERT_TRUE(ps_back) << ps_back.error();
    EXPECT_EQ(*ps_back, ps);

    const vin::SyncSignal sig{.index = 1, .polarity = vin::SyncPolarity::low, .frequency = 30, .duty_ratio = 500};
    const auto sig_back = vin::sdk::from_sdk(vin::sdk::to_sdk(sig));
    ASSERT_TRUE(sig_back) << sig_back.error();
    EXPECT_EQ(*sig_back, sig);

    vin::LightSync ls{.vts_lines = 2250, .hts_us = 14, .frame_rate = 25};
    ls.integration_lines.at(7)  = 99;
    ls.frame_length_registers   = std::array<vin::RegisterField, 3>{vin::RegisterField{0xFF, 0x380E},
                                                                    {0xFF00, 0x380F}, {0, 0}};
    ls.shutter_map.at(2)        = {vin::ShutterMode::flash_snap, 3};
    ls.shutter_sequence.at(59)  = vin::ShutterMode::user4;
    ls.shutter_sequence.at(0)   = vin::ShutterMode::video;
    const auto ls_back = vin::sdk::from_sdk(vin::sdk::to_sdk(ls));
    ASSERT_TRUE(ls_back) << ls_back.error();
    EXPECT_EQ(*ls_back, ls);
    AX_VIN_LIGHT_SYNC_INFO_T raw = vin::sdk::to_sdk(ls);
    raw.szShutterMode[10]        = static_cast<AX_VIN_SHUTTER_MODE_E>(42);
    EXPECT_FALSE(vin::sdk::from_sdk(raw));

    const vin::StrobeTiming st{.polarity = vin::SyncPolarity::low, .duty_permille = 250, .delay_permille = 10,
                               .frequency_ratio = 0.5F};
    const auto st_back = vin::sdk::from_sdk(vin::sdk::to_sdk(st));
    ASSERT_TRUE(st_back) << st_back.error();
    EXPECT_EQ(*st_back, st);

    const vin::FlashTiming ft{.polarity = vin::SyncPolarity::high, .duty_lines = 100, .delay_lines = 5,
                              .command = {1, 1, 0, 8, 20, 0x5A}};
    const auto ft_back = vin::sdk::from_sdk(vin::sdk::to_sdk(ft));
    ASSERT_TRUE(ft_back) << ft_back.error();
    EXPECT_EQ(*ft_back, ft);

    const vin::FlashTrigger tr{.count = 3, .interval_frames = 2, .selection = vin::TriggerSelection::replace_video,
                               .user_data = 0xDEADBEEFCAFEULL};
    const auto tr_back = vin::sdk::from_sdk(vin::sdk::to_sdk(tr));
    ASSERT_TRUE(tr_back) << tr_back.error();
    EXPECT_EQ(*tr_back, tr);
}

TEST(StitchConfig, EnableFlagSelectsPresence) {
    const vin::StitchConfig c{
        .main_pipe = pipe(1),
        .pipes     = {vin::StitchPipe{pipe(1), false, {vin::Window{0, 0, 64, 1080}, vin::Window{}}},
                      vin::StitchPipe{pipe(2), true, {vin::Window{1856, 0, 64, 1080}, vin::Window{1, 2, 3, 4}}}},
        .around_view = true,
    };
    const AX_VIN_STITCH_GRP_ATTR_T on = vin::sdk::to_sdk(c, true);
    EXPECT_EQ(on.nStitchPipeNum, 2);
    EXPECT_EQ(on.tStitchPipeAttr[1].tOverlapInfo[0].pOverlapMask, nullptr);
    const auto back = vin::sdk::from_sdk(on);
    ASSERT_TRUE(back) << back.error();
    ASSERT_TRUE(*back);
    EXPECT_EQ(**back, c);
    const auto off = vin::sdk::from_sdk(vin::sdk::to_sdk(c, false));
    ASSERT_TRUE(off);
    EXPECT_FALSE(*off);
    AX_VIN_STITCH_GRP_ATTR_T bad = on;
    bad.tStitchPipeAttr[0].nPipeId = 16;
    EXPECT_FALSE(vin::sdk::from_sdk(bad));
}

TEST(IspFrameInfo, RoundTripAndLenientOptionalEnums) {
    vin::IspFrameInfo info{
        .raw_type    = vin::RawType::raw12,
        .white_level = 4095,
        .black_level = {256, 257, 258, 259},
        .hdr_mode    = vin::HdrMode::hdr2x,
        .hdr_frame   = vin::HdrFrame::short_exposure,
        .bayer       = vin::Bayer::gbrg,
        .exposure    = {.integration_us = 33333, .again = {0x800}, .dgain = {0x400}, .isp_gain = {0x480},
                        .total_gain = {0x1200}, .hcg_lcg = 1, .hcg_lcg_ratio = {0x1000}, .hdr_ratio = {0x4000},
                        .lux = {0x12345}},
        .white_balance = {.r = {0x1A0}, .gr = {0x100}, .gb = {0x100}, .b = {0x1C0}, .color_temperature = 5000},
        .flash         = {.kind = vin::CaptureKind::flash_snap, .active_lights = 2, .events = {}},
    };
    info.flash.events.at(9) = {7, 0x1234, 0x5678};
    const AX_ISP_FRAME_T f  = vin::sdk::to_sdk(info);
    EXPECT_EQ(f.eRawType, AX_RT_RAW12);
    EXPECT_EQ(f.tExpInfo.nAgain, 0x800U);
    EXPECT_EQ(f.tAwbInfo.nColorTemp, 5000);
    const auto back = vin::sdk::from_sdk(f);
    ASSERT_TRUE(back) << back.error();
    EXPECT_EQ(*back, info);

    // Fields the SDK leaves zero on some paths decode as absent, not as errors.
    AX_ISP_FRAME_T zero{};
    const auto z = vin::sdk::from_sdk(zero);
    ASSERT_TRUE(z) << z.error();
    EXPECT_FALSE(z->raw_type);
    EXPECT_FALSE(z->hdr_mode);
    EXPECT_EQ(z->bayer, vin::Bayer::rggb);
    AX_ISP_FRAME_T bad = f;
    bad.nHdrFrame      = static_cast<AX_SNS_HDR_FRAME_E>(9);
    EXPECT_FALSE(vin::sdk::from_sdk(bad));
}

TEST(Compression, SdkRoundTrip) {
    for (const Compression c : {Compression::none(), Compression::lossless(), *Compression::lossy(1),
                                *Compression::lossy(10)}) {
        const auto back = vin::sdk::from_sdk(vin::sdk::to_sdk(c));
        ASSERT_TRUE(back) << back.error();
        EXPECT_EQ(*back, c);
    }
    EXPECT_FALSE(vin::sdk::from_sdk(AX_FRAME_COMPRESS_INFO_T{AX_COMPRESS_MODE_BUTT, 0}));
}

TEST(Enums, SdkParsers) {
    EXPECT_EQ(vin::sdk::hdr_mode_from_sdk(AX_SNS_HDR_2X_MODE), vin::HdrMode::hdr2x);
    EXPECT_FALSE(vin::sdk::hdr_mode_from_sdk(AX_SNS_MODE_NONE));
    EXPECT_EQ(vin::sdk::bayer_from_sdk(AX_BP_RGBIR4x4), vin::Bayer::rgbir4x4);
    EXPECT_FALSE(vin::sdk::bayer_from_sdk(static_cast<AX_BAYER_PATTERN_E>(7)));
    EXPECT_EQ(vin::sdk::raw_type_from_sdk(AX_RT_YUV422), vin::RawType::yuv422);
    EXPECT_FALSE(vin::sdk::raw_type_from_sdk(static_cast<AX_RAW_TYPE_E>(11)));
    EXPECT_EQ(vin::sdk::output_mode_from_sdk(AX_SNS_DOL_HDR), vin::SensorOutputMode::dol_hdr);
    EXPECT_FALSE(vin::sdk::output_mode_from_sdk(AX_SNS_OUTPUT_MODE_MAX));
    EXPECT_EQ(vin::frames_of(vin::HdrMode::hdr4x), 4);
}

} // namespace
