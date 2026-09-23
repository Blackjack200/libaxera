// Typed <-> SDK conversions of the VIN value types.

#include <axera/frame/sdk.hpp>
#include <axera/vin/sdk.hpp>
#include <axera/vin/types.hpp>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <format>
#include <initializer_list>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <ax_vin_api.h>

namespace axera::vin {

// --- Enum correspondences ---------------------------------------------------------

static_assert(static_cast<int>(ChannelId::sub2) == AX_VIN_CHN_ID_SUB2);
static_assert(static_cast<int>(HdrMode::hdr4x) == AX_SNS_HDR_4X_MODE);
static_assert(static_cast<int>(HdrFrame::very_short) == AX_SNS_HDR_FRAME_VS);
static_assert(static_cast<int>(Bayer::rgbir4x4) == AX_BP_RGBIR4x4);
static_assert(static_cast<int>(RawType::yuv420) == AX_RT_YUV420);
static_assert(static_cast<int>(SensorOutputMode::dcg_vs_hdr) == AX_SNS_DCG_VS_HDR);
static_assert(static_cast<int>(DeviceMode::offline) == AX_VIN_DEV_OFFLINE);
static_assert(static_cast<int>(Multiplex::x4) == AX_VIN_DEV_WORK_MODE_4MULTIPLEX);
static_assert(static_cast<int>(TriggerMode::on_demand) == AX_VIN_DEV_TRIGGER_NON_CONTINUE);
static_assert(static_cast<int>(SyncPolarity::low) == AX_VIN_SYNC_POLARITY_LOW);
static_assert(static_cast<int>(LineInfoMode::line_info_8px) == AX_VIN_LI_MODE_LINE_INFO_8PIXEL);
static_assert(static_cast<int>(LvdsSyncCode::hispi_streaming_sp_hdr) == AX_VIN_LVDS_SYNC_MODE_HISPI_STREAMING_SP_HDR_MODE);
static_assert(static_cast<int>(DvpDataPins::from8) == AX_VIN_DVP_DATA_PIN_START_8);
static_assert(static_cast<int>(BtDataChannels::dual) == AX_VIN_INTF_DATA_MODE_DUAL_CHN);
static_assert(static_cast<int>(BtSyncMode::external) == AX_VIN_BT_CTRL_VSYNC_HSYNC);
static_assert(static_cast<int>(BtSyncHeader::bytes8) == AX_VIN_BT_SYNC_HEADER_8_BYTE);
static_assert(static_cast<int>(Interface::Kind::tpg) == AX_SNS_INTF_TYPE_TPG);
static_assert(static_cast<int>(Interface::Kind::hispi) == AX_SNS_INTF_TYPE_HISPI);
static_assert(static_cast<int>(DumpQueue::find) == AX_VIN_DUMP_QUEUE_TYPE_FIND);
static_assert(static_cast<int>(PrivateDataPosition::top) == AX_PRIVATE_DATA_MODE_TOP);
static_assert(static_cast<int>(DeviceIrq::end_of_frame) == AX_VIN_DEV_IRQ_SNS_FEOF);
static_assert(static_cast<int>(SyncTrigger::inside_counter) == AX_VIN_SYNC_INSIDE_COUNTER_TRIGGER);
static_assert(static_cast<int>(ShutterMode::user4) == AX_VIN_SHUTTER_MODE_USER_DEFINED4);
static_assert(static_cast<int>(TriggerSelection::replace_picture) == AX_VIN_SYNC_TRIGGER_REPLACE_PICTURE);
static_assert(static_cast<int>(PipeMode::isp_bypass) == AX_VIN_PIPE_ISP_BYPASS_MODE);
static_assert(static_cast<int>(PipeMode::sub_yuv) == AX_VIN_PIPE_SUB_YUV_MODE);
static_assert(static_cast<int>(Fusion::dual_vision) == AX_VIN_FUSION_DUAL_VISION);
static_assert(static_cast<int>(Combination::mode0) == AX_VIN_COMB_MODE0);
static_assert(static_cast<int>(VdspCore::balanced) == AX_VDSP_MODE_AUTO);
static_assert(static_cast<int>(SourceStage::yuv) == AX_VIN_FRAME_SOURCE_ID_YUV);
static_assert(static_cast<int>(FrameSource::user) == AX_VIN_FRAME_SOURCE_TYPE_USER);
static_assert(static_cast<int>(DumpNode::aice) == AX_VIN_PIPE_DUMP_NODE_AICE);
static_assert(static_cast<int>(SchedPolicy::balance) == AX_VIN_SCHED_POLICY_BALANCE);
static_assert(static_cast<int>(DownScale::x64) == AX_VIN_DOWN_SCALE_RATIO_64X);
static_assert(static_cast<int>(DayNight::night) == AX_DAYNIGHT_MODE_NIGHT);
static_assert(static_cast<int>(FrameMode::ring) == AX_VIN_FRAME_MODE_RING);
static_assert(static_cast<int>(Rotation::deg270) == AX_VIN_ROTATION_270);
static_assert(static_cast<int>(Coordinates::ratio) == AX_VIN_COORD_RATIO);
static_assert(static_cast<int>(CaptureKind::user4) == AX_ISP_FRAME_TYPE_USER_DEFINED4);

namespace {

// --- Parsing helpers ---------------------------------------------------------------

/// Parses SDK enumerators, remembering the first failure so a whole struct
/// can be decoded before checking once.
class Parser {
public:
    template <class E, class S>
    E get(std::string_view what, S value, std::initializer_list<E> all) {
        for (const E e : all) {
            if (static_cast<long long>(std::to_underlying(e)) == static_cast<long long>(value)) {
                return e;
            }
        }
        fail(std::format("{}: unknown value {}", what, static_cast<long long>(value)));
        return *all.begin();
    }

    void fail(std::string message) {
        if (!error_) {
            error_ = std::move(message);
        }
    }

    template <class T>
    [[nodiscard]] std::expected<T, std::string> result(std::string_view type, T value) const {
        if (error_) {
            return std::unexpected(std::format("{}: {}", type, *error_));
        }
        return value;
    }

private:
    std::optional<std::string> error_;
};

template <class E, class S>
[[nodiscard]] std::optional<E> lookup(S value, std::initializer_list<E> all) noexcept {
    for (const E e : all) {
        if (static_cast<long long>(std::to_underlying(e)) == static_cast<long long>(value)) {
            return e;
        }
    }
    return std::nullopt;
}

constexpr auto kHdrModes = {HdrMode::linear, HdrMode::hdr2x, HdrMode::hdr3x, HdrMode::hdr4x};
constexpr auto kHdrFrames = {HdrFrame::long_exposure, HdrFrame::medium, HdrFrame::short_exposure,
                             HdrFrame::very_short};
constexpr auto kBayers = {Bayer::rggb, Bayer::grbg, Bayer::gbrg, Bayer::bggr, Bayer::mono, Bayer::rgbir4x4};
constexpr auto kRawTypes = {RawType::raw8,  RawType::raw10,  RawType::raw12, RawType::raw14,
                            RawType::raw16, RawType::yuv422, RawType::yuv420};
constexpr auto kOutputModes = {SensorOutputMode::normal,            SensorOutputMode::dol_hdr,
                               SensorOutputMode::bme_hdr,           SensorOutputMode::quad_bayer,
                               SensorOutputMode::quad_bayer_hdr2_0, SensorOutputMode::quad_bayer_hdr2_1,
                               SensorOutputMode::quad_bayer_hdr2_2, SensorOutputMode::quad_bayer_hdr3_3,
                               SensorOutputMode::dcg_hdr,           SensorOutputMode::dcg_vs_hdr};
constexpr auto kPolarities = {SyncPolarity::high, SyncPolarity::low};
constexpr auto kShutterModes = {ShutterMode::invalid, ShutterMode::video, ShutterMode::picture,
                                ShutterMode::flash_snap, ShutterMode::user0, ShutterMode::user1,
                                ShutterMode::user2, ShutterMode::user3, ShutterMode::user4};

[[nodiscard]] constexpr AX_BOOL ax_bool(bool b) noexcept { return b ? AX_TRUE : AX_FALSE; }

template <class T, std::size_t N>
[[nodiscard]] constexpr std::span<T, N> view(T (&array)[N]) noexcept {
    return std::span<T, N>{array};
}

template <class T, std::size_t N>
[[nodiscard]] constexpr std::span<const T, N> view(const T (&array)[N]) noexcept {
    return std::span<const T, N>{array};
}

template <class To, class From, std::size_t N>
[[nodiscard]] std::array<To, N> to_array(const From (&in)[N]) noexcept {
    std::array<To, N> out{};
    std::ranges::transform(view(in), out.begin(), [](From v) { return static_cast<To>(v); });
    return out;
}

template <class To, class From, std::size_t N>
void write(const std::array<From, N>& in, To (&out)[N]) noexcept {
    std::ranges::transform(in, view(out).begin(), [](From v) { return static_cast<To>(v); });
}

[[nodiscard]] AX_FRAME_RATE_CTRL_T rate_to_sdk(const std::optional<FrameRate>& rate) noexcept {
    AX_FRAME_RATE_CTRL_T r{};
    r.fSrcFrameRate = rate ? rate->source : AX_INVALID_FRMRATE;
    r.fDstFrameRate = rate ? rate->target : AX_INVALID_FRMRATE;
    return r;
}

[[nodiscard]] std::optional<FrameRate> rate_from_sdk(const AX_FRAME_RATE_CTRL_T& r) noexcept {
    if (r.fSrcFrameRate == AX_INVALID_FRMRATE && r.fDstFrameRate == AX_INVALID_FRMRATE) {
        return std::nullopt;
    }
    return FrameRate{.source = r.fSrcFrameRate, .target = r.fDstFrameRate};
}

[[nodiscard]] AX_VIN_SYNC_CFG_T sync_to_sdk(const SyncPolarities& s) noexcept {
    AX_VIN_SYNC_CFG_T c{};
    c.eVsyncInv = static_cast<AX_VIN_SYNC_POLARITY_E>(s.vsync);
    c.eHsyncInv = static_cast<AX_VIN_SYNC_POLARITY_E>(s.hsync);
    return c;
}

[[nodiscard]] SyncPolarities sync_from_sdk(Parser& p, const AX_VIN_SYNC_CFG_T& c) {
    return SyncPolarities{.vsync = p.get("vsync polarity", c.eVsyncInv, kPolarities),
                          .hsync = p.get("hsync polarity", c.eHsyncInv, kPolarities)};
}

[[nodiscard]] AX_VIN_LINE_INFO_ATTR_T line_info_to_sdk(const LineInfo& l) noexcept {
    AX_VIN_LINE_INFO_ATTR_T a{};
    a.eLineInfoMode = static_cast<AX_VIN_LINE_INFO_MODE_E>(l.mode);
    write(l.mask, a.szLineMask);
    write(l.value, a.szLineSet);
    return a;
}

[[nodiscard]] LineInfo line_info_from_sdk(Parser& p, const AX_VIN_LINE_INFO_ATTR_T& a) {
    return LineInfo{
        .mode  = p.get("line info mode", a.eLineInfoMode,
                       {LineInfoMode::virtual_channel, LineInfoMode::line_info_4px, LineInfoMode::line_info_8px}),
        .mask  = to_array<std::uint16_t>(a.szLineMask),
        .value = to_array<std::uint16_t>(a.szLineSet),
    };
}

void filter_to_sdk(const std::optional<std::array<VcDt, 4>>& filter, AX_U8& enable, AX_U8 (&vc)[AX_HDR_CHN_NUM],
                   AX_U8 (&dt)[AX_HDR_CHN_NUM]) noexcept {
    enable = filter ? 1U : 0U;
    if (filter) {
        std::ranges::transform(*filter, view(vc).begin(), &VcDt::virtual_channel);
        std::ranges::transform(*filter, view(dt).begin(), &VcDt::data_type);
    }
}

[[nodiscard]] std::optional<std::array<VcDt, 4>> filter_from_sdk(AX_U8 enable, const AX_U8 (&vc)[AX_HDR_CHN_NUM],
                                                                 const AX_U8 (&dt)[AX_HDR_CHN_NUM]) {
    if (enable == 0) {
        return std::nullopt;
    }
    std::array<VcDt, 4> f{};
    for (std::size_t i = 0; i < f.size(); ++i) {
        f.at(i) = VcDt{.virtual_channel = view(vc)[i], .data_type = view(dt)[i]};
    }
    return f;
}

[[nodiscard]] AX_VIN_DEV_MIPI_ATTR_T mipi_to_sdk(const MipiInterface& m) noexcept {
    AX_VIN_DEV_MIPI_ATTR_T a{};
    filter_to_sdk(m.image_filter, a.bImgFilterEn, a.szImgVc, a.szImgDt);
    filter_to_sdk(m.info_filter, a.bInfoFilterEn, a.szInfoVc, a.szInfoDt);
    a.tLineInfoAttr = line_info_to_sdk(m.line_info);
    return a;
}

[[nodiscard]] MipiInterface mipi_from_sdk(Parser& p, const AX_VIN_DEV_MIPI_ATTR_T& a) {
    return MipiInterface{
        .image_filter = filter_from_sdk(a.bImgFilterEn, a.szImgVc, a.szImgDt),
        .info_filter  = filter_from_sdk(a.bInfoFilterEn, a.szInfoVc, a.szInfoDt),
        .line_info    = line_info_from_sdk(p, a.tLineInfoAttr),
    };
}

[[nodiscard]] AX_VIN_DEV_LVDS_ATTR_T lvds_to_sdk(const LvdsInterface& l) noexcept {
    AX_VIN_DEV_LVDS_ATTR_T a{};
    a.tLineInfoAttr        = line_info_to_sdk(l.line_info);
    a.eSyncMode            = static_cast<AX_VIN_LVDS_SYNC_CODE_E>(l.sync_mode);
    a.nLineNum             = l.lanes;
    a.nContSyncCodeMatchEn = l.match_every_frame ? 1U : 0U;
    a.nHispiFirCodeEn      = l.hispi_first_code ? 1U : 0U;
    a.nInfoHeight          = l.info_height;
    for (std::size_t lane = 0; lane < l.sync_codes.size(); ++lane) {
        for (std::size_t exp = 0; exp < l.sync_codes.at(lane).size(); ++exp) {
            write(l.sync_codes.at(lane).at(exp), view(view(a.szSyncCode)[lane])[exp]);
        }
    }
    return a;
}

[[nodiscard]] LvdsInterface lvds_from_sdk(Parser& p, const AX_VIN_DEV_LVDS_ATTR_T& a) {
    LvdsInterface l{
        .line_info = line_info_from_sdk(p, a.tLineInfoAttr),
        .sync_mode = p.get("LVDS sync mode", a.eSyncMode,
                           {LvdsSyncCode::sav_eav_normal, LvdsSyncCode::sav_eav_line_info,
                            LvdsSyncCode::sav_eav_interleaved, LvdsSyncCode::sof_eof_normal,
                            LvdsSyncCode::sof_eof_hdr, LvdsSyncCode::hispi_packetized_sp_normal,
                            LvdsSyncCode::hispi_packetized_sp_hdr, LvdsSyncCode::hispi_streaming_sp_normal,
                            LvdsSyncCode::hispi_streaming_sp_hdr}),
        .lanes             = a.nLineNum,
        .match_every_frame = a.nContSyncCodeMatchEn != 0,
        .hispi_first_code  = a.nHispiFirCodeEn != 0,
        .info_height       = a.nInfoHeight,
        .sync_codes        = {},
    };
    for (std::size_t lane = 0; lane < l.sync_codes.size(); ++lane) {
        for (std::size_t exp = 0; exp < l.sync_codes.at(lane).size(); ++exp) {
            l.sync_codes.at(lane).at(exp) = to_array<std::uint16_t>(view(view(a.szSyncCode)[lane])[exp]);
        }
    }
    return l;
}

[[nodiscard]] AX_VIN_DEV_BT_ATTR_T bt_to_sdk(const BtInterface& b) noexcept {
    AX_VIN_DEV_BT_ATTR_T a{};
    a.eDataChnSel     = static_cast<AX_VIN_INTF_DATA_CHN_MODE_E>(b.channels);
    a.eSyncCtrlMode   = static_cast<AX_VIN_BT_CTRL_MODE_E>(b.sync_mode);
    a.tSyncCfg        = sync_to_sdk(b.sync);
    a.tTimingBlank    = AX_VIN_INTF_TIMING_BLANK_T{b.blank.h_front,  b.blank.h_active, b.blank.h_back,
                                                   b.blank.v_front, b.blank.v_active, b.blank.v_back};
    a.eSyncHeaderType = static_cast<AX_VIN_BT_SYNC_HEADER_TYPE_E>(b.header);
    a.nDataActiveMode = std::to_underlying(b.data_bits);
    a.nYcOrder        = std::to_underlying(b.yc_order);
    return a;
}

[[nodiscard]] BtInterface bt_from_sdk(Parser& p, const AX_VIN_DEV_BT_ATTR_T& a) {
    const AX_VIN_INTF_TIMING_BLANK_T& t = a.tTimingBlank;
    return BtInterface{
        .channels  = p.get("BT data channels", a.eDataChnSel, {BtDataChannels::single, BtDataChannels::dual}),
        .sync_mode = p.get("BT sync mode", a.eSyncCtrlMode, {BtSyncMode::sync_code, BtSyncMode::external}),
        .sync      = sync_from_sdk(p, a.tSyncCfg),
        .blank     = TimingBlank{t.nHsyncHfb, t.nHsyncHact, t.nHsyncHbb, t.nVsyncVfb, t.nVsyncVact, t.nVsyncVbb},
        .header    = p.get("BT sync header", a.eSyncHeaderType, {BtSyncHeader::bytes4, BtSyncHeader::bytes8}),
        .data_bits = p.get("BT data bits", a.nDataActiveMode, {BtDataBits::bits_9_2, BtDataBits::bits_7_0}),
        .yc_order  = p.get("BT YC order", a.nYcOrder, {YcOrder::chroma_first, YcOrder::luma_first}),
    };
}

[[nodiscard]] PixelFormat format_from_sdk(Parser& p, AX_IMG_FORMAT_E format) {
    if (const auto f = axera::sdk::from_sdk(format)) {
        return *f;
    }
    p.fail(std::format("pixel format: unknown value {}", static_cast<int>(format)));
    return PixelFormat::yuv420_semiplanar;
}

[[nodiscard]] Compression compression_from_sdk(Parser& p, const AX_FRAME_COMPRESS_INFO_T& c) {
    auto parsed = sdk::from_sdk(c);
    if (!parsed) {
        p.fail(parsed.error());
        return Compression::none();
    }
    return *parsed;
}

} // namespace

namespace sdk {

// --- Shared ------------------------------------------------------------------------

AX_FRAME_COMPRESS_INFO_T to_sdk(Compression compression) noexcept {
    AX_FRAME_COMPRESS_INFO_T c{};
    c.enCompressMode   = static_cast<AX_COMPRESS_MODE_E>(std::to_underlying(compression.mode()));
    c.u32CompressLevel = compression.level();
    return c;
}

std::expected<Compression, std::string> from_sdk(const AX_FRAME_COMPRESS_INFO_T& info) {
    switch (info.enCompressMode) {
    case AX_COMPRESS_MODE_NONE: return Compression::none();
    case AX_COMPRESS_MODE_LOSSLESS: return Compression::lossless();
    case AX_COMPRESS_MODE_LOSSY:
        if (const auto c = Compression::lossy(info.u32CompressLevel)) {
            return *c;
        }
        break;
    case AX_COMPRESS_MODE_BUTT: break;
    }
    return std::unexpected(std::format("compression: mode {} level {}", static_cast<int>(info.enCompressMode),
                                       info.u32CompressLevel));
}

AX_WIN_AREA_T to_sdk(const Window& window) noexcept {
    return AX_WIN_AREA_T{window.x, window.y, window.width, window.height};
}

Window from_sdk(const AX_WIN_AREA_T& area) noexcept {
    return Window{.x = area.nStartX, .y = area.nStartY, .width = area.nWidth, .height = area.nHeight};
}

std::optional<HdrMode> hdr_mode_from_sdk(AX_SNS_HDR_MODE_E mode) noexcept { return lookup(mode, kHdrModes); }
std::optional<Bayer> bayer_from_sdk(AX_BAYER_PATTERN_E bayer) noexcept { return lookup(bayer, kBayers); }
std::optional<RawType> raw_type_from_sdk(AX_RAW_TYPE_E raw) noexcept { return lookup(raw, kRawTypes); }
std::optional<SensorOutputMode> output_mode_from_sdk(AX_SNS_OUTPUT_MODE_E mode) noexcept {
    return lookup(mode, kOutputModes);
}

std::uint8_t to_sdk(PipeId id) noexcept { return id.value(); }

// --- Device ------------------------------------------------------------------------

AX_VIN_DEV_ATTR_T to_sdk(const DeviceConfig& config) noexcept {
    AX_VIN_DEV_ATTR_T a{};
    a.eDevMode          = static_cast<AX_VIN_DEV_MODE_E>(config.mode);
    a.eDevWorkMode      = static_cast<AX_VIN_DEV_WORK_MODE_E>(config.multiplex);
    a.eDevTriggerMode   = static_cast<AX_VIN_DEV_TRIGGER_MODE_E>(config.trigger);
    a.bImgDataEnable    = ax_bool(config.capture_image);
    a.bNonImgDataEnable = ax_bool(config.non_image_bytes.has_value());
    a.nNonImgDataSize   = config.non_image_bytes.value_or(0);
    a.eSnsIntfType      = static_cast<AX_SNS_INTF_TYPE_E>(config.interface.kind());
    a.eSnsMode          = static_cast<AX_SNS_HDR_MODE_E>(config.hdr_mode);
    a.eBayerPattern     = static_cast<AX_BAYER_PATTERN_E>(config.bayer);
    a.ePixelFmt         = axera::sdk::to_sdk(config.pixel_format);
    for (std::size_t i = 0; i < config.regions.size() && i < AX_HDR_CHN_NUM; ++i) {
        view(a.tDevImgRgn)[i]   = to_sdk(config.regions.at(i).window);
        view(a.nWidthStride)[i] = config.regions.at(i).stride;
    }
    a.eSnsOutputMode     = static_cast<AX_SNS_OUTPUT_MODE_E>(config.output_mode);
    a.tFrameRateCtrl     = rate_to_sdk(config.frame_rate);
    a.tCompressInfo      = to_sdk(config.compression);
    a.nConvYuv422To420En = config.yuv422_to_420_factor ? 1U : 0U;
    a.nConvFactor        = config.yuv422_to_420_factor.value_or(0);
    const Interface& intf = config.interface;
    if (intf.mipi()) {
        a.tMipiIntfAttr = mipi_to_sdk(*intf.mipi());
    } else if (intf.lvds()) {
        a.tLvdsIntfAttr = lvds_to_sdk(*intf.lvds());
    } else if (intf.dvp()) {
        a.tDvpIntfAttr.eLaneMapMode = static_cast<AX_VIN_DVP_DATA_PIN_SELECT_E>(intf.dvp()->pins);
        a.tDvpIntfAttr.tSyncCfg     = sync_to_sdk(intf.dvp()->sync);
    } else if (intf.bt()) {
        a.tBtIntfAttr = bt_to_sdk(*intf.bt());
    }
    return a;
}

std::expected<DeviceConfig, std::string> from_sdk(const AX_VIN_DEV_ATTR_T& a) {
    Parser p;
    const HdrMode hdr = p.get("HDR mode", a.eSnsMode, kHdrModes);
    const auto kind   = p.get("interface", a.eSnsIntfType,
                              {Interface::Kind::mipi_raw, Interface::Kind::mipi_yuv, Interface::Kind::sub_lvds,
                               Interface::Kind::dvp, Interface::Kind::hispi, Interface::Kind::bt601,
                               Interface::Kind::bt656, Interface::Kind::bt1120, Interface::Kind::tpg});
    const Interface intf = [&] {
        switch (kind) {
        case Interface::Kind::mipi_raw: return Interface::mipi_raw(mipi_from_sdk(p, a.tMipiIntfAttr));
        case Interface::Kind::mipi_yuv: return Interface::mipi_yuv(mipi_from_sdk(p, a.tMipiIntfAttr));
        case Interface::Kind::sub_lvds: return Interface::sub_lvds(lvds_from_sdk(p, a.tLvdsIntfAttr));
        case Interface::Kind::hispi: return Interface::hispi(lvds_from_sdk(p, a.tLvdsIntfAttr));
        case Interface::Kind::dvp:
            return Interface::dvp(DvpInterface{
                .pins = p.get("DVP pins", a.tDvpIntfAttr.eLaneMapMode,
                              {DvpDataPins::from0, DvpDataPins::from2, DvpDataPins::from4, DvpDataPins::from6,
                               DvpDataPins::from8}),
                .sync = sync_from_sdk(p, a.tDvpIntfAttr.tSyncCfg),
            });
        case Interface::Kind::bt601: return Interface::bt601(bt_from_sdk(p, a.tBtIntfAttr));
        case Interface::Kind::bt656: return Interface::bt656(bt_from_sdk(p, a.tBtIntfAttr));
        case Interface::Kind::bt1120: return Interface::bt1120(bt_from_sdk(p, a.tBtIntfAttr));
        case Interface::Kind::tpg: return Interface::tpg();
        }
        return Interface::tpg();
    }();
    std::vector<ExposureRegion> regions;
    for (std::size_t i = 0; i < frames_of(hdr); ++i) {
        regions.push_back(ExposureRegion{.window = from_sdk(view(a.tDevImgRgn)[i]), .stride = view(a.nWidthStride)[i]});
    }
    DeviceConfig c{
        .mode         = p.get("device mode", a.eDevMode, {DeviceMode::online, DeviceMode::offline}),
        .interface    = intf,
        .hdr_mode     = hdr,
        .bayer        = p.get("bayer", a.eBayerPattern, kBayers),
        .pixel_format = format_from_sdk(p, a.ePixelFmt),
        .regions      = std::move(regions),
        .multiplex    = p.get("multiplex", a.eDevWorkMode, {Multiplex::x1, Multiplex::x2, Multiplex::x3, Multiplex::x4}),
        .trigger      = p.get("trigger", a.eDevTriggerMode, {TriggerMode::continuous, TriggerMode::on_demand}),
        .capture_image   = a.bImgDataEnable == AX_TRUE,
        .non_image_bytes = a.bNonImgDataEnable == AX_TRUE ? std::optional{a.nNonImgDataSize} : std::nullopt,
        .output_mode     = p.get("output mode", a.eSnsOutputMode, kOutputModes),
        .frame_rate      = rate_from_sdk(a.tFrameRateCtrl),
        .compression     = compression_from_sdk(p, a.tCompressInfo),
        .yuv422_to_420_factor = a.nConvYuv422To420En != 0 ? std::optional{a.nConvFactor} : std::nullopt,
    };
    return p.result("AX_VIN_DEV_ATTR_T", std::move(c));
}

// --- Pipe --------------------------------------------------------------------------

AX_VIN_PIPE_ATTR_T to_sdk(const PipeConfig& config) noexcept {
    AX_VIN_PIPE_ATTR_T a{};
    a.ePipeWorkMode = static_cast<AX_VIN_PIPE_WORK_MODE_E>(config.mode);
    a.tPipeImgRgn   = to_sdk(config.region);
    a.nWidthStride  = config.stride;
    a.eBayerPattern = static_cast<AX_BAYER_PATTERN_E>(config.bayer);
    a.ePixelFmt     = axera::sdk::to_sdk(config.pixel_format);
    a.eSnsMode      = static_cast<AX_SNS_HDR_MODE_E>(config.hdr_mode);
    a.eFusionMode   = static_cast<AX_VIN_FUSION_MODE_E>(config.fusion);
    a.bAiIspEnable  = ax_bool(config.ai_isp);
    a.tCompressInfo = to_sdk(config.compression);
    a.eCombMode     = static_cast<AX_VIN_COMB_MODE_E>(config.combination);
    a.tNrAttr.t3DnrAttr.bPwlEnable    = AX_FALSE;
    a.tNrAttr.t3DnrAttr.tCompressInfo = to_sdk(config.tnr_compression);
    a.tNrAttr.tAinrAttr.bPwlEnable    = AX_FALSE;
    a.tNrAttr.tAinrAttr.tCompressInfo = to_sdk(config.ainr_compression);
    a.tFrameRateCtrl                  = rate_to_sdk(config.frame_rate);
    a.tMotionAttr.bMotionEst          = ax_bool(config.motion.estimate);
    a.tMotionAttr.bMotionComp         = ax_bool(config.motion.compensate);
    a.tMotionAttr.bMotionShare        = ax_bool(config.motion.share);
    if (const auto core = config.warp.vdsp_core()) {
        a.tWarpAttr.eWarpEngine         = AX_WARP_ENGINE_VDSP;
        a.tWarpAttr.uWarpMode.eVdspMode = static_cast<AX_VDSP_MODE_E>(*core);
    } else {
        a.tWarpAttr.eWarpEngine        = AX_WARP_ENGINE_GDC;
        a.tWarpAttr.uWarpMode.eGdcMode = AX_GDC_MODE_CORE0;
    }
    return a;
}

std::expected<PipeConfig, std::string> from_sdk(const AX_VIN_PIPE_ATTR_T& a) {
    Parser p;
    const Warp warp = [&] {
        switch (a.tWarpAttr.eWarpEngine) {
        case AX_WARP_ENGINE_GDC: return Warp::gdc();
        case AX_WARP_ENGINE_VDSP:
            return Warp::vdsp(p.get("VDSP core", a.tWarpAttr.uWarpMode.eVdspMode,
                                    {VdspCore::core0, VdspCore::core1, VdspCore::balanced}));
        case AX_WARP_ENGINE_MAX: break;
        }
        p.fail(std::format("warp engine: unknown value {}", static_cast<int>(a.tWarpAttr.eWarpEngine)));
        return Warp::gdc();
    }();
    PipeConfig c{
        .mode = p.get("pipe mode", a.ePipeWorkMode,
                      {PipeMode::normal0, PipeMode::normal1, PipeMode::normal2, PipeMode::sub_yuv, PipeMode::sub_itp,
                       PipeMode::isp_bypass}),
        .region           = from_sdk(a.tPipeImgRgn),
        .stride           = a.nWidthStride,
        .bayer            = p.get("bayer", a.eBayerPattern, kBayers),
        .pixel_format     = format_from_sdk(p, a.ePixelFmt),
        .hdr_mode         = p.get("HDR mode", a.eSnsMode, kHdrModes),
        .fusion           = p.get("fusion", a.eFusionMode, {Fusion::none, Fusion::dual_vision}),
        .ai_isp           = a.bAiIspEnable == AX_TRUE,
        .compression      = compression_from_sdk(p, a.tCompressInfo),
        .combination      = p.get("combination", a.eCombMode, {Combination::none, Combination::mode0}),
        .tnr_compression  = compression_from_sdk(p, a.tNrAttr.t3DnrAttr.tCompressInfo),
        .ainr_compression = compression_from_sdk(p, a.tNrAttr.tAinrAttr.tCompressInfo),
        .frame_rate       = rate_from_sdk(a.tFrameRateCtrl),
        .motion           = Motion{.estimate   = a.tMotionAttr.bMotionEst == AX_TRUE,
                                   .compensate = a.tMotionAttr.bMotionComp == AX_TRUE,
                                   .share      = a.tMotionAttr.bMotionShare == AX_TRUE},
        .warp             = warp,
    };
    return p.result("AX_VIN_PIPE_ATTR_T", std::move(c));
}

// --- Channel -----------------------------------------------------------------------

AX_VIN_CHN_ATTR_T to_sdk(const ChannelConfig& config) noexcept {
    AX_VIN_CHN_ATTR_T a{};
    a.nWidth         = config.width;
    a.nHeight        = config.height;
    a.nWidthStride   = config.stride;
    a.eImgFormat     = axera::sdk::to_sdk(config.pixel_format);
    a.nDepth         = config.depth;
    a.tCompressInfo  = to_sdk(config.compression);
    a.tFrameRateCtrl = rate_to_sdk(config.frame_rate);
    return a;
}

std::expected<ChannelConfig, std::string> from_sdk(const AX_VIN_CHN_ATTR_T& a) {
    Parser p;
    ChannelConfig c{
        .width        = a.nWidth,
        .height       = a.nHeight,
        .stride       = a.nWidthStride,
        .pixel_format = format_from_sdk(p, a.eImgFormat),
        .depth        = a.nDepth,
        .compression  = compression_from_sdk(p, a.tCompressInfo),
        .frame_rate   = rate_from_sdk(a.tFrameRateCtrl),
    };
    return p.result("AX_VIN_CHN_ATTR_T", std::move(c));
}

// --- FTC ---------------------------------------------------------------------------

AX_VIN_POWER_SYNC_ATTR_T to_sdk(const PowerSync& s) noexcept {
    AX_VIN_POWER_SYNC_ATTR_T a{};
    a.ePowerTriggerMode = static_cast<AX_VIN_SYNC_TRIGGER_MODE_E>(s.trigger);
    a.nGpioElecInPin    = s.elec_in_gpio;
    a.nGpioSyncOutPin   = s.sync_out_gpio;
    a.nFollowCycle      = s.follow_cycle;
    a.nFreqTolLeft      = s.tolerance_below;
    a.nFreqTolRight     = s.tolerance_above;
    a.nElecFreq         = s.elec_frequency;
    a.nSyncTriggerFreq  = s.trigger_frequency;
    a.nSyncDelayElcUs   = s.delay_us;
    write(s.strobe_gpios, a.nStrobeGpioNum);
    return a;
}

std::expected<PowerSync, std::string> from_sdk(const AX_VIN_POWER_SYNC_ATTR_T& a) {
    Parser p;
    PowerSync s{
        .trigger           = p.get("power trigger", a.ePowerTriggerMode,
                                   {SyncTrigger::outside_adaptive, SyncTrigger::outside, SyncTrigger::inside_counter}),
        .elec_in_gpio      = a.nGpioElecInPin,
        .sync_out_gpio     = a.nGpioSyncOutPin,
        .follow_cycle      = a.nFollowCycle,
        .tolerance_below   = a.nFreqTolLeft,
        .tolerance_above   = a.nFreqTolRight,
        .elec_frequency    = a.nElecFreq,
        .trigger_frequency = a.nSyncTriggerFreq,
        .delay_us          = a.nSyncDelayElcUs,
        .strobe_gpios      = to_array<std::uint32_t>(a.nStrobeGpioNum),
    };
    return p.result("AX_VIN_POWER_SYNC_ATTR_T", s);
}

AX_VIN_SYNC_SIGNAL_ATTR_T to_sdk(const SyncSignal& s) noexcept {
    AX_VIN_SYNC_SIGNAL_ATTR_T a{};
    a.nSyncIdx       = s.index;
    a.eSyncInv       = static_cast<AX_VIN_SYNC_POLARITY_E>(s.polarity);
    a.nSyncFreq      = s.frequency;
    a.nSyncDutyRatio = s.duty_ratio;
    return a;
}

std::expected<SyncSignal, std::string> from_sdk(const AX_VIN_SYNC_SIGNAL_ATTR_T& a) {
    Parser p;
    const SyncSignal s{.index      = a.nSyncIdx,
                       .polarity   = p.get("sync polarity", a.eSyncInv, kPolarities),
                       .frequency  = a.nSyncFreq,
                       .duty_ratio = a.nSyncDutyRatio};
    return p.result("AX_VIN_SYNC_SIGNAL_ATTR_T", s);
}

AX_VIN_LIGHT_SYNC_INFO_T to_sdk(const LightSync& s) noexcept {
    AX_VIN_LIGHT_SYNC_INFO_T a{};
    a.nVts             = s.vts_lines;
    a.nHts             = s.hts_us;
    a.nFrameRate       = s.frame_rate;
    write(s.integration_lines, a.nIntTime);
    a.nElecToVsyncTime = s.elec_to_vsync_lines;
    a.nVbbTime         = s.vbb_lines;
    a.tFrmLengthRegInfo.bEnable = ax_bool(s.frame_length_registers.has_value());
    if (s.frame_length_registers) {
        std::ranges::transform(*s.frame_length_registers, view(a.tFrmLengthRegInfo.nRegValueMask).begin(),
                               &RegisterField::mask);
        std::ranges::transform(*s.frame_length_registers, view(a.tFrmLengthRegInfo.nRegAddr).begin(),
                               &RegisterField::address);
    }
    for (std::size_t i = 0; i < s.shutter_map.size(); ++i) {
        view(a.szShutterMap)[i].eShutterMode = static_cast<AX_VIN_SHUTTER_MODE_E>(s.shutter_map.at(i).mode);
        view(a.szShutterMap)[i].nPipeId      = s.shutter_map.at(i).pipe;
    }
    std::ranges::transform(s.shutter_sequence, view(a.szShutterMode).begin(),
                           [](ShutterMode m) { return static_cast<AX_VIN_SHUTTER_MODE_E>(m); });
    return a;
}

std::expected<LightSync, std::string> from_sdk(const AX_VIN_LIGHT_SYNC_INFO_T& a) {
    Parser p;
    LightSync s{
        .vts_lines           = a.nVts,
        .hts_us              = a.nHts,
        .frame_rate          = a.nFrameRate,
        .integration_lines   = to_array<std::uint32_t>(a.nIntTime),
        .elec_to_vsync_lines = a.nElecToVsyncTime,
        .vbb_lines           = a.nVbbTime,
        .frame_length_registers = std::nullopt,
        .shutter_map         = {},
        .shutter_sequence    = {},
    };
    if (a.tFrmLengthRegInfo.bEnable == AX_TRUE) {
        std::array<RegisterField, 3> regs{};
        for (std::size_t i = 0; i < regs.size(); ++i) {
            regs.at(i) = RegisterField{.mask    = view(a.tFrmLengthRegInfo.nRegValueMask)[i],
                                       .address = view(a.tFrmLengthRegInfo.nRegAddr)[i]};
        }
        s.frame_length_registers = regs;
    }
    for (std::size_t i = 0; i < s.shutter_map.size(); ++i) {
        s.shutter_map.at(i) = ShutterMapping{
            .mode = p.get("shutter map mode", view(a.szShutterMap)[i].eShutterMode, kShutterModes),
            .pipe = view(a.szShutterMap)[i].nPipeId,
        };
    }
    for (std::size_t i = 0; i < s.shutter_sequence.size(); ++i) {
        s.shutter_sequence.at(i) = p.get("shutter sequence", view(a.szShutterMode)[i], kShutterModes);
    }
    return p.result("AX_VIN_LIGHT_SYNC_INFO_T", s);
}

AX_VIN_STROBE_LIGHT_TIMING_ATTR_T to_sdk(const StrobeTiming& t) noexcept {
    AX_VIN_STROBE_LIGHT_TIMING_ATTR_T a{};
    a.eStrobeSyncInv   = static_cast<AX_VIN_SYNC_POLARITY_E>(t.polarity);
    a.nStrobeDutyTime  = t.duty_permille;
    a.nStrobeDelayTime = t.delay_permille;
    a.fStrobeFreqRatio = t.frequency_ratio;
    return a;
}

std::expected<StrobeTiming, std::string> from_sdk(const AX_VIN_STROBE_LIGHT_TIMING_ATTR_T& a) {
    Parser p;
    const StrobeTiming t{.polarity        = p.get("strobe polarity", a.eStrobeSyncInv, kPolarities),
                         .duty_permille   = a.nStrobeDutyTime,
                         .delay_permille  = a.nStrobeDelayTime,
                         .frequency_ratio = a.fStrobeFreqRatio};
    return p.result("AX_VIN_STROBE_LIGHT_TIMING_ATTR_T", t);
}

AX_VIN_FLASH_LIGHT_TIMING_ATTR_T to_sdk(const FlashTiming& t) noexcept {
    AX_VIN_FLASH_LIGHT_TIMING_ATTR_T a{};
    a.eFlashSyncInv                  = static_cast<AX_VIN_SYNC_POLARITY_E>(t.polarity);
    a.nFlashDutyTime                 = t.duty_lines;
    a.nFlashDelayTime                = t.delay_lines;
    a.tFlashExtendAttr.nCmdLightIdx  = t.command.light;
    a.tFlashExtendAttr.nCmdUpdate    = t.command.update;
    a.tFlashExtendAttr.nCmdType      = t.command.type;
    a.tFlashExtendAttr.nCmdBitWidth  = t.command.bit_width;
    a.tFlashExtendAttr.nCmdTimeWidth = t.command.time_width;
    a.tFlashExtendAttr.nCmdData      = t.command.data;
    return a;
}

std::expected<FlashTiming, std::string> from_sdk(const AX_VIN_FLASH_LIGHT_TIMING_ATTR_T& a) {
    Parser p;
    const AX_VIN_FLASH_CMD_ATTR_T& c = a.tFlashExtendAttr;
    const FlashTiming t{
        .polarity    = p.get("flash polarity", a.eFlashSyncInv, kPolarities),
        .duty_lines  = a.nFlashDutyTime,
        .delay_lines = a.nFlashDelayTime,
        .command     = FlashCommand{c.nCmdLightIdx, c.nCmdUpdate, c.nCmdType, c.nCmdBitWidth, c.nCmdTimeWidth,
                                    c.nCmdData},
    };
    return p.result("AX_VIN_FLASH_LIGHT_TIMING_ATTR_T", t);
}

AX_VIN_FLASH_TRIGGER_DATA_T to_sdk(const FlashTrigger& t) noexcept {
    AX_VIN_FLASH_TRIGGER_DATA_T d{};
    d.nTriggerNum     = t.count;
    d.nIntervalFrmNum = t.interval_frames;
    d.eTriggerSelect  = static_cast<AX_VIN_SYNC_TRIGGER_SELECTION_E>(t.selection);
    d.nUserData       = t.user_data;
    return d;
}

std::expected<FlashTrigger, std::string> from_sdk(const AX_VIN_FLASH_TRIGGER_DATA_T& d) {
    Parser p;
    const FlashTrigger t{
        .count           = d.nTriggerNum,
        .interval_frames = d.nIntervalFrmNum,
        .selection       = p.get("trigger selection", d.eTriggerSelect,
                                 {TriggerSelection::insert, TriggerSelection::replace_current,
                                  TriggerSelection::replace_video, TriggerSelection::replace_picture}),
        .user_data       = d.nUserData,
    };
    return p.result("AX_VIN_FLASH_TRIGGER_DATA_T", t);
}

// --- Stitch ------------------------------------------------------------------------

AX_VIN_STITCH_GRP_ATTR_T to_sdk(const StitchConfig& config, bool enabled) noexcept {
    AX_VIN_STITCH_GRP_ATTR_T a{};
    a.bStitchEn      = enabled ? 1U : 0U;
    a.bAroundView    = config.around_view ? 1U : 0U;
    a.nMainPipeId    = config.main_pipe.value();
    a.nStitchPipeNum = static_cast<AX_U8>(std::min<std::size_t>(config.pipes.size(), AX_VIN_STITCH_MAX_PIPE_NUM));
    for (std::size_t i = 0; i < a.nStitchPipeNum; ++i) {
        AX_VIN_STITICH_PIPE_ATTR_T& s = view(a.tStitchPipeAttr)[i];
        const StitchPipe& in          = config.pipes.at(i);
        s.nPipeId                     = in.pipe.value();
        s.bMirrorFlip                 = in.mirror_flip ? 1U : 0U;
        for (std::size_t o = 0; o < in.overlaps.size(); ++o) {
            view(s.tOverlapInfo)[o].tOverlapArea = to_sdk(in.overlaps.at(o));
            view(s.tOverlapInfo)[o].pOverlapMask = nullptr;
        }
    }
    return a;
}

std::expected<std::optional<StitchConfig>, std::string> from_sdk(const AX_VIN_STITCH_GRP_ATTR_T& a) {
    if (a.bStitchEn == 0) {
        return std::nullopt;
    }
    const auto main = PipeId::of(a.nMainPipeId);
    if (!main || a.nStitchPipeNum > AX_VIN_STITCH_MAX_PIPE_NUM) {
        return std::unexpected(std::format("AX_VIN_STITCH_GRP_ATTR_T: main pipe {} / {} pipes", a.nMainPipeId,
                                           a.nStitchPipeNum));
    }
    StitchConfig c{.main_pipe = *main, .pipes = {}, .around_view = a.bAroundView != 0};
    for (const AX_VIN_STITICH_PIPE_ATTR_T& s : view(a.tStitchPipeAttr).first(a.nStitchPipeNum)) {
        const auto pipe = PipeId::of(s.nPipeId);
        if (!pipe) {
            return std::unexpected(std::format("AX_VIN_STITCH_GRP_ATTR_T: pipe {}", s.nPipeId));
        }
        c.pipes.push_back(StitchPipe{
            .pipe        = *pipe,
            .mirror_flip = s.bMirrorFlip != 0,
            .overlaps    = {from_sdk(view(s.tOverlapInfo)[0].tOverlapArea),
                            from_sdk(view(s.tOverlapInfo)[1].tOverlapArea)},
        });
    }
    return c;
}

// --- ISP frame information ------------------------------------------------------------

AX_ISP_FRAME_T to_sdk(const IspFrameInfo& info) noexcept {
    AX_ISP_FRAME_T f{};
    f.eRawType    = info.raw_type ? static_cast<AX_RAW_TYPE_E>(*info.raw_type) : static_cast<AX_RAW_TYPE_E>(0);
    f.nWhiteLevel = info.white_level;
    write(info.black_level, f.nBlackLevel);
    f.eHdrMode      = info.hdr_mode ? static_cast<AX_SNS_HDR_MODE_E>(*info.hdr_mode) : AX_SNS_MODE_NONE;
    f.nHdrFrame     = static_cast<AX_SNS_HDR_FRAME_E>(info.hdr_frame);
    f.eBayerPattern = info.bayer ? static_cast<AX_BAYER_PATTERN_E>(*info.bayer) : AX_BP_RGGB;
    const Exposure& e = info.exposure;
    f.tExpInfo = AX_FRAME_EXP_INFO_T{e.integration_us, e.again.raw,     e.dgain.raw,        e.isp_gain.raw, e.total_gain.raw,
                                     e.hcg_lcg,        e.hcg_lcg_ratio.raw, e.hdr_ratio.raw, e.lux.raw};
    const WhiteBalance& w = info.white_balance;
    f.tAwbInfo            = AX_AWB_INFO_T{w.r.raw, w.gr.raw, w.gb.raw, w.b.raw, w.color_temperature};
    f.tFtcInfo.eFrmType        = static_cast<AX_ISP_FRAME_TYPE_E>(info.flash.kind);
    f.tFtcInfo.nFlashActiveNum = info.flash.active_lights;
    for (std::size_t i = 0; i < info.flash.events.size(); ++i) {
        const FlashEvent& ev = info.flash.events.at(i);
        view(f.tFtcInfo.tFtcEventInfo)[i] = AX_FTC_EVENT_INFO_T{ev.flash_id, ev.user_data, ev.trigger_pts};
    }
    return f;
}

std::expected<IspFrameInfo, std::string> from_sdk(const AX_ISP_FRAME_T& f) {
    Parser p;
    const AX_FRAME_EXP_INFO_T& e = f.tExpInfo;
    const AX_AWB_INFO_T& w       = f.tAwbInfo;
    IspFrameInfo info{
        .raw_type      = raw_type_from_sdk(f.eRawType),
        .white_level   = f.nWhiteLevel,
        .black_level   = to_array<std::uint32_t>(f.nBlackLevel),
        .hdr_mode      = hdr_mode_from_sdk(f.eHdrMode),
        .hdr_frame     = p.get("HDR frame", f.nHdrFrame, kHdrFrames),
        .bayer         = bayer_from_sdk(f.eBayerPattern),
        .exposure      = Exposure{.integration_us = e.nIntTime,
                                  .again          = {e.nAgain},
                                  .dgain          = {e.nDgain},
                                  .isp_gain       = {e.nIspGain},
                                  .total_gain     = {e.nTotalGain},
                                  .hcg_lcg        = e.nHcgLcgMode,
                                  .hcg_lcg_ratio  = {e.nHcgLcgRatio},
                                  .hdr_ratio      = {e.nHdrRatio},
                                  .lux            = {e.nLux}},
        .white_balance = WhiteBalance{.r = {w.nGainR}, .gr = {w.nGainGr}, .gb = {w.nGainGb}, .b = {w.nGainB},
                                      .color_temperature = w.nColorTemp},
        .flash         = FlashInfo{.kind = p.get("frame type", f.tFtcInfo.eFrmType,
                                                 {CaptureKind::video, CaptureKind::picture, CaptureKind::flash_snap,
                                                  CaptureKind::user0, CaptureKind::user1, CaptureKind::user2,
                                                  CaptureKind::user3, CaptureKind::user4}),
                                   .active_lights = f.tFtcInfo.nFlashActiveNum,
                                   .events        = {}},
    };
    for (std::size_t i = 0; i < info.flash.events.size(); ++i) {
        const AX_FTC_EVENT_INFO_T& ev = view(f.tFtcInfo.tFtcEventInfo)[i];
        info.flash.events.at(i)       = FlashEvent{ev.nFlashId, ev.nUserData, ev.nTriggerPts};
    }
    return p.result("AX_ISP_FRAME_T", info);
}

AX_IMG_INFO_T to_sdk(const IspImage& image) noexcept {
    AX_IMG_INFO_T i{};
    i.tFrameInfo = axera::sdk::to_sdk_info(image.frame);
    i.tIspInfo   = to_sdk(image.isp);
    return i;
}

std::expected<IspImage, std::string>
    adopt(const Sys& sys, const AX_IMG_INFO_T& image, std::shared_ptr<const void> owner) {
    // Parse the side information first: on failure `owner` is dropped here
    // and returns the buffer.
    auto isp = from_sdk(image.tIspInfo);
    if (!isp) {
        return std::unexpected(std::move(isp).error());
    }
    auto frame = axera::sdk::adopt(sys, image.tFrameInfo, std::move(owner));
    if (!frame) {
        return std::unexpected(std::move(frame).error());
    }
    return IspImage{.frame = std::move(*frame), .isp = *isp};
}

} // namespace sdk

} // namespace axera::vin
