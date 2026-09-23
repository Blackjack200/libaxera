#pragma once

// Value types of the capture pipeline (`ax_vin_api.h`, `ax_isp_common.h`).
// Plain data: validation that needs the SDK happens where it is applied.

#include <axera/frame/format.hpp>
#include <axera/frame/frame.hpp>

#include <array>
#include <bitset>
#include <compare>
#include <cstdint>
#include <optional>
#include <vector>

namespace axera::vin {

// --- Identifiers ------------------------------------------------------------------

/// A value in `[0, Limit)`, checked once at construction.
template <class Tag, std::uint8_t Limit>
class BoundedId {
public:
    static constexpr std::uint8_t limit = Limit;

    [[nodiscard]] static constexpr std::optional<BoundedId> of(std::uint32_t value) noexcept {
        if (value >= Limit) {
            return std::nullopt;
        }
        return BoundedId{static_cast<std::uint8_t>(value)};
    }

    [[nodiscard]] constexpr std::uint8_t value() const noexcept { return value_; }

    friend constexpr auto operator<=>(BoundedId, BoundedId) = default;

private:
    explicit constexpr BoundedId(std::uint8_t value) noexcept : value_{value} {}

    std::uint8_t value_;
};

/// Capture device (`AX_VIN_MAX_DEV_NUM` = 8).
using DeviceId = BoundedId<struct DeviceTag, 8>;
/// ISP pipe (`AX_VIN_MAX_PIPE_NUM` = 16).
using PipeId = BoundedId<struct PipeTag, 16>;
/// Stitch group (`AX_VIN_MAX_STITCHGRP_NUM` = 4).
using StitchGroupId = BoundedId<struct StitchGroupTag, 4>;

/// Pipe output (`AX_VIN_CHN_ID_E`): the main path and the two downscalers.
enum class ChannelId : std::uint8_t { main = 0, sub1 = 1, sub2 = 2 };

// --- Common sensor/ISP vocabulary ------------------------------------------------

/// Number of exposures merged into one frame (`AX_SNS_HDR_MODE_E`, minus
/// the SDK's "none").
enum class HdrMode : std::uint8_t { linear = 1, hdr2x = 2, hdr3x = 3, hdr4x = 4 };

[[nodiscard]] constexpr std::uint8_t frames_of(HdrMode mode) noexcept { return static_cast<std::uint8_t>(mode); }

/// One exposure of an HDR frame (`AX_SNS_HDR_FRAME_E`).
enum class HdrFrame : std::uint8_t { long_exposure = 0, medium = 1, short_exposure = 2, very_short = 3 };

/// `AX_BAYER_PATTERN_E`.
enum class Bayer : std::uint8_t { rggb = 0, grbg = 1, gbrg = 2, bggr = 3, mono = 4, rgbir4x4 = 16 };

/// `AX_RAW_TYPE_E`.
enum class RawType : std::uint8_t {
    raw8   = 8,
    raw10  = 10,
    raw12  = 12,
    raw14  = 14,
    raw16  = 16,
    yuv422 = 20,
    yuv420 = 21,
};

/// Sensor readout scheme (`AX_SNS_OUTPUT_MODE_E`).
enum class SensorOutputMode : std::uint8_t {
    normal            = 0,
    dol_hdr           = 1,
    bme_hdr           = 2,
    quad_bayer        = 3,
    quad_bayer_hdr2_0 = 4,
    quad_bayer_hdr2_1 = 5,
    quad_bayer_hdr2_2 = 6,
    quad_bayer_hdr3_3 = 7,
    dcg_hdr           = 8,
    dcg_vs_hdr        = 9,
};

/// A rectangle (`AX_WIN_AREA_T`).
struct Window {
    std::uint32_t x      = 0;
    std::uint32_t y      = 0;
    std::uint32_t width  = 0;
    std::uint32_t height = 0;

    friend constexpr bool operator==(const Window&, const Window&) = default;
};

/// Frame-rate conversion (`AX_FRAME_RATE_CTRL_T`); absent means "pass
/// through", which the SDK encodes as 0/0.
struct FrameRate {
    float source;
    float target;

    friend constexpr bool operator==(const FrameRate&, const FrameRate&) = default;
};

/// An unsigned fixed-point quantity exactly as the SDK reports it
/// (`Accuracy: U22.10` etc.); conversion to floating point is left to the
/// reader.
template <unsigned Frac, class Rep = std::uint32_t>
struct UFixed {
    Rep raw = 0;

    [[nodiscard]] constexpr double value() const noexcept {
        return static_cast<double>(raw) / static_cast<double>(std::uint64_t{1} << Frac);
    }

    friend constexpr auto operator<=>(const UFixed&, const UFixed&) = default;
};

/// Frame counters (`AX_VIN_DEV/PIPE/CHN_STATUS_T`, identical layouts).
struct Status {
    bool enabled;
    std::uint64_t interrupts;
    std::uint64_t sequence;
    float frame_rate;
    std::uint32_t lost_frames;
    std::uint32_t pool_failures;
    std::uint32_t block_id;

    friend constexpr bool operator==(const Status&, const Status&) = default;
};

/// Outcome of waiting for an interrupt.
enum class Wait : std::uint8_t { fired, timed_out };

// --- Device ----------------------------------------------------------------------

enum class DeviceMode : std::uint8_t { online = 0, offline = 1 };

/// Virtual channels multiplexed on one device (`AX_VIN_DEV_WORK_MODE_E`).
enum class Multiplex : std::uint8_t { x1 = 0, x2 = 1, x3 = 2, x4 = 3 };

enum class TriggerMode : std::uint8_t { continuous = 0, on_demand = 1 };

enum class SyncPolarity : std::uint8_t { high = 0, low = 1 };

/// `AX_VIN_SYNC_CFG_T`.
struct SyncPolarities {
    SyncPolarity vsync = SyncPolarity::high;
    SyncPolarity hsync = SyncPolarity::high;

    friend constexpr bool operator==(const SyncPolarities&, const SyncPolarities&) = default;
};

/// Blanking of an externally synchronized parallel input
/// (`AX_VIN_INTF_TIMING_BLANK_T`): cycles horizontally, lines vertically.
struct TimingBlank {
    std::uint32_t h_front  = 0;
    std::uint32_t h_active = 0;
    std::uint32_t h_back   = 0;
    std::uint32_t v_front  = 0;
    std::uint32_t v_active = 0;
    std::uint32_t v_back   = 0;

    friend constexpr bool operator==(const TimingBlank&, const TimingBlank&) = default;
};

/// How HDR exposures are told apart on the wire (`AX_VIN_LINE_INFO_MODE_E`).
enum class LineInfoMode : std::uint8_t { virtual_channel = 0, line_info_4px = 1, line_info_8px = 2 };

/// `AX_VIN_LINE_INFO_ATTR_T`: per exposure, the line-info mask and value.
struct LineInfo {
    LineInfoMode mode = LineInfoMode::virtual_channel;
    std::array<std::uint16_t, 4> mask{};
    std::array<std::uint16_t, 4> value{};

    friend constexpr bool operator==(const LineInfo&, const LineInfo&) = default;
};

/// A CSI-2 virtual channel / data type pair.
struct VcDt {
    std::uint8_t virtual_channel = 0;
    std::uint8_t data_type       = 0;

    friend constexpr bool operator==(VcDt, VcDt) = default;
};

/// `AX_VIN_DEV_MIPI_ATTR_T`: packet filters per exposure, when enabled.
struct MipiInterface {
    std::optional<std::array<VcDt, 4>> image_filter = std::nullopt;
    std::optional<std::array<VcDt, 4>> info_filter  = std::nullopt;
    LineInfo line_info{};

    friend constexpr bool operator==(const MipiInterface&, const MipiInterface&) = default;
};

/// `AX_VIN_LVDS_SYNC_CODE_E`.
enum class LvdsSyncCode : std::uint8_t {
    sav_eav_normal              = 0,
    sav_eav_line_info           = 1,
    sav_eav_interleaved         = 2,
    sof_eof_normal              = 3,
    sof_eof_hdr                 = 4,
    hispi_packetized_sp_normal  = 5,
    hispi_packetized_sp_hdr     = 6,
    hispi_streaming_sp_normal   = 7,
    hispi_streaming_sp_hdr      = 8,
};

/// Sync codes: per lane, per exposure, the four codes (SOF, EOF, SOL, EOL
/// or invalid SAV, invalid EAV, valid SAV, valid EAV).
using LvdsSyncCodes = std::array<std::array<std::array<std::uint16_t, 4>, 4>, 16>;

/// `AX_VIN_DEV_LVDS_ATTR_T` (sub-LVDS and HiSPi).
struct LvdsInterface {
    LineInfo line_info{};
    LvdsSyncCode sync_mode   = LvdsSyncCode::sav_eav_normal;
    std::uint8_t lanes       = 4;
    bool match_every_frame   = false; // nContSyncCodeMatchEn
    bool hispi_first_code    = false; // nHispiFirCodeEn
    std::uint32_t info_height = 0;
    LvdsSyncCodes sync_codes{};

    friend constexpr bool operator==(const LvdsInterface&, const LvdsInterface&) = default;
};

/// First DVP data pin (`AX_VIN_DVP_DATA_PIN_SELECT_E`).
enum class DvpDataPins : std::uint8_t { from0 = 0, from2 = 1, from4 = 2, from6 = 3, from8 = 4 };

/// `AX_VIN_DEV_DVP_ATTR_T`.
struct DvpInterface {
    DvpDataPins pins = DvpDataPins::from0;
    SyncPolarities sync{};

    friend constexpr bool operator==(const DvpInterface&, const DvpInterface&) = default;
};

enum class BtDataChannels : std::uint8_t { single = 0, dual = 1 };
enum class BtSyncMode : std::uint8_t { sync_code = 0, external = 1 };
enum class BtSyncHeader : std::uint8_t { bytes4 = 0, bytes8 = 1 };
/// Where 8-bit data sits on the 10-bit bus (`nDataActiveMode`).
enum class BtDataBits : std::uint8_t { bits_9_2 = 0, bits_7_0 = 1 };
enum class YcOrder : std::uint8_t { chroma_first = 0, luma_first = 1 };

/// `AX_VIN_DEV_BT_ATTR_T` (BT.601/656/1120).
struct BtInterface {
    BtDataChannels channels = BtDataChannels::single;
    BtSyncMode sync_mode    = BtSyncMode::sync_code;
    SyncPolarities sync{};  // external sync only
    TimingBlank blank{};    // external sync only
    BtSyncHeader header = BtSyncHeader::bytes4;
    BtDataBits data_bits = BtDataBits::bits_9_2;
    YcOrder yc_order     = YcOrder::chroma_first;

    friend constexpr bool operator==(const BtInterface&, const BtInterface&) = default;
};

/// The sensor interface of a device (`eSnsIntfType` with its union member).
/// Only the description matching the kind exists.
class Interface {
public:
    enum class Kind : std::uint8_t {
        mipi_raw = 0,
        mipi_yuv = 1,
        sub_lvds = 2,
        dvp      = 3,
        hispi    = 4,
        bt601    = 5,
        bt656    = 6,
        bt1120   = 7,
        tpg      = 8, // ISP test pattern generator
    };

    [[nodiscard]] static Interface mipi_raw(const MipiInterface& m) { return Interface{Kind::mipi_raw, m}; }
    [[nodiscard]] static Interface mipi_yuv(const MipiInterface& m) { return Interface{Kind::mipi_yuv, m}; }
    [[nodiscard]] static Interface sub_lvds(const LvdsInterface& l) { return Interface{Kind::sub_lvds, l}; }
    [[nodiscard]] static Interface hispi(const LvdsInterface& l) { return Interface{Kind::hispi, l}; }
    [[nodiscard]] static Interface dvp(const DvpInterface& d) { return Interface{Kind::dvp, d}; }
    [[nodiscard]] static Interface bt601(const BtInterface& b) { return Interface{Kind::bt601, b}; }
    [[nodiscard]] static Interface bt656(const BtInterface& b) { return Interface{Kind::bt656, b}; }
    [[nodiscard]] static Interface bt1120(const BtInterface& b) { return Interface{Kind::bt1120, b}; }
    [[nodiscard]] static Interface tpg() { return Interface{Kind::tpg}; }

    [[nodiscard]] Kind kind() const noexcept { return kind_; }
    [[nodiscard]] const std::optional<MipiInterface>& mipi() const noexcept { return mipi_; }
    [[nodiscard]] const std::optional<LvdsInterface>& lvds() const noexcept { return lvds_; }
    [[nodiscard]] const std::optional<DvpInterface>& dvp() const noexcept { return dvp_; }
    [[nodiscard]] const std::optional<BtInterface>& bt() const noexcept { return bt_; }

    friend bool operator==(const Interface&, const Interface&) = default;

private:
    explicit Interface(Kind kind) : kind_{kind} {}
    Interface(Kind kind, const MipiInterface& m) : kind_{kind}, mipi_{m} {}
    Interface(Kind kind, const LvdsInterface& l) : kind_{kind}, lvds_{l} {}
    Interface(Kind kind, const DvpInterface& d) : kind_{kind}, dvp_{d} {}
    Interface(Kind kind, const BtInterface& b) : kind_{kind}, bt_{b} {}

    Kind kind_;
    std::optional<MipiInterface> mipi_;
    std::optional<LvdsInterface> lvds_;
    std::optional<DvpInterface> dvp_;
    std::optional<BtInterface> bt_;
};

/// Where one exposure sits in the device's input, with its buffer stride
/// (bytes for YUV input, pixels otherwise, per the SDK).
struct ExposureRegion {
    Window window{};
    std::uint32_t stride = 0;

    friend constexpr bool operator==(const ExposureRegion&, const ExposureRegion&) = default;
};

/// `AX_VIN_DEV_ATTR_T`.
///
/// `regions` holds one entry per exposure of `hdr_mode`; `Device::create`
/// rejects any other count.
struct DeviceConfig {
    DeviceMode mode;
    Interface interface;
    HdrMode hdr_mode;
    Bayer bayer;
    PixelFormat pixel_format;
    std::vector<ExposureRegion> regions;
    Multiplex multiplex        = Multiplex::x1;
    TriggerMode trigger        = TriggerMode::continuous;
    bool capture_image         = true;                     // bImgDataEnable
    std::optional<std::uint32_t> non_image_bytes = std::nullopt; // bNonImgDataEnable + nNonImgDataSize
    SensorOutputMode output_mode = SensorOutputMode::normal;
    std::optional<FrameRate> frame_rate = std::nullopt;
    Compression compression             = Compression::none();
    std::optional<std::uint8_t> yuv422_to_420_factor = std::nullopt; // nConvYuv422To420En + nConvFactor

    friend bool operator==(const DeviceConfig&, const DeviceConfig&) = default;
};

/// A pipe fed by a device, with the exposures it takes (`nHDRSel` bits:
/// long, medium, short, very short).
struct PipeBinding {
    PipeId pipe;
    std::bitset<4> exposures;

    friend bool operator==(const PipeBinding&, const PipeBinding&) = default;
};

/// Frame queues a device can keep (`AX_VIN_DUMP_QUEUE_TYPE_E`).
enum class DumpQueue : std::uint8_t { device = 0, ext = 1, find = 2 };

enum class PrivateDataPosition : std::uint8_t { bottom = 0, top = 1 };

/// Embedded sensor data rows (`AX_VIN_PRIVATE_DATA_ATTR_T`), when enabled.
struct PrivateData {
    PrivateDataPosition position = PrivateDataPosition::bottom;
    std::array<Window, 4> regions{};

    friend constexpr bool operator==(const PrivateData&, const PrivateData&) = default;
};

/// Early frame interrupts per image region (`AX_FRAME_INTERRUPT_ATTR_T`).
using RegionInterrupts = std::bitset<4>;

/// Device interrupts one can wait for (`AX_VIN_DEV_IRQ_TYPE_E`; the SDK
/// documents FEOF as unsupported).
enum class DeviceIrq : std::uint8_t { start_of_frame = 0, end_of_frame = 1 };

// --- Flash / strobe / sync (FTC) ---------------------------------------------------

enum class SyncTrigger : std::uint8_t { outside_adaptive = 0, outside = 1, inside_counter = 2 };

/// `AX_VIN_POWER_SYNC_ATTR_T`.
struct PowerSync {
    SyncTrigger trigger          = SyncTrigger::inside_counter;
    std::uint16_t elec_in_gpio   = 0;
    std::uint16_t sync_out_gpio  = 0;
    std::uint16_t follow_cycle   = 0;
    std::int16_t tolerance_below = 0;
    std::int16_t tolerance_above = 0;
    std::uint16_t elec_frequency = 0;
    std::uint16_t trigger_frequency = 0;
    std::uint16_t delay_us       = 0;
    std::array<std::uint32_t, 9> strobe_gpios{};

    friend constexpr bool operator==(const PowerSync&, const PowerSync&) = default;
};

/// `AX_VIN_SYNC_SIGNAL_ATTR_T` (VSYNC/HSYNC generators).
struct SyncSignal {
    std::uint32_t index       = 0;
    SyncPolarity polarity     = SyncPolarity::high;
    std::uint32_t frequency   = 0;
    std::uint32_t duty_ratio  = 0;

    friend constexpr bool operator==(const SyncSignal&, const SyncSignal&) = default;
};

/// `AX_VIN_SHUTTER_MODE_E`.
enum class ShutterMode : std::uint8_t {
    invalid    = 0,
    video      = 1,
    picture    = 2,
    flash_snap = 3,
    user0      = 4,
    user1      = 5,
    user2      = 6,
    user3      = 7,
    user4      = 8,
};

struct ShutterMapping {
    ShutterMode mode  = ShutterMode::invalid;
    std::uint8_t pipe = 0;

    friend constexpr bool operator==(const ShutterMapping&, const ShutterMapping&) = default;
};

/// One sensor register holding part of the frame length.
struct RegisterField {
    std::uint32_t mask    = 0;
    std::uint32_t address = 0;

    friend constexpr bool operator==(const RegisterField&, const RegisterField&) = default;
};

/// `AX_VIN_LIGHT_SYNC_INFO_T`.
struct LightSync {
    std::uint32_t vts_lines  = 0;
    std::uint32_t hts_us     = 0;
    std::uint32_t frame_rate = 0;
    std::array<std::uint32_t, 8> integration_lines{};
    std::uint32_t elec_to_vsync_lines = 0;
    std::uint32_t vbb_lines           = 0;
    std::optional<std::array<RegisterField, 3>> frame_length_registers = std::nullopt;
    std::array<ShutterMapping, 8> shutter_map{};
    std::array<ShutterMode, 60> shutter_sequence{};

    friend constexpr bool operator==(const LightSync&, const LightSync&) = default;
};

/// `AX_VIN_STROBE_LIGHT_TIMING_ATTR_T`.
struct StrobeTiming {
    SyncPolarity polarity       = SyncPolarity::high;
    std::uint32_t duty_permille = 0;
    std::uint32_t delay_permille = 0;
    float frequency_ratio       = 1.0F;

    friend constexpr bool operator==(const StrobeTiming&, const StrobeTiming&) = default;
};

/// `AX_VIN_FLASH_CMD_ATTR_T`, a user-defined command sent with the flash.
struct FlashCommand {
    std::uint32_t light      = 0;
    std::uint32_t update     = 0;
    std::uint32_t type       = 0;
    std::uint32_t bit_width  = 0;
    std::uint32_t time_width = 0;
    std::uint32_t data       = 0;

    friend constexpr bool operator==(const FlashCommand&, const FlashCommand&) = default;
};

/// `AX_VIN_FLASH_LIGHT_TIMING_ATTR_T`.
struct FlashTiming {
    SyncPolarity polarity     = SyncPolarity::high;
    std::uint32_t duty_lines  = 0;
    std::uint32_t delay_lines = 0;
    FlashCommand command{};

    friend constexpr bool operator==(const FlashTiming&, const FlashTiming&) = default;
};

enum class TriggerSelection : std::uint8_t { insert = 0, replace_current = 1, replace_video = 2, replace_picture = 3 };

/// `AX_VIN_FLASH_TRIGGER_DATA_T`.
struct FlashTrigger {
    std::uint32_t count           = 1;
    std::uint32_t interval_frames = 0;
    TriggerSelection selection    = TriggerSelection::insert;
    std::uint64_t user_data       = 0;

    friend constexpr bool operator==(const FlashTrigger&, const FlashTrigger&) = default;
};

// --- Pipe ------------------------------------------------------------------------

/// `AX_VIN_PIPE_WORK_MODE_E`.
enum class PipeMode : std::uint8_t {
    normal0    = 0,
    normal1    = 1,
    normal2    = 2,
    sub_yuv    = 10, // bypass IFE and the raw/RGB domain
    sub_itp    = 11, // bypass IFE
    isp_bypass = 12,
};

enum class Fusion : std::uint8_t { none = 0, dual_vision = 1 };
enum class Combination : std::uint8_t { none = 0, mode0 = 1 };
enum class VdspCore : std::uint8_t { core0 = 0, core1 = 1, balanced = 2 };

/// The warp engine of a pipe (`AX_VIN_WARP_ATTR_T`).
class Warp {
public:
    [[nodiscard]] static constexpr Warp gdc() noexcept { return Warp{false, VdspCore::core0}; }
    [[nodiscard]] static constexpr Warp vdsp(VdspCore core) noexcept { return Warp{true, core}; }

    /// `nullopt` for GDC.
    [[nodiscard]] constexpr std::optional<VdspCore> vdsp_core() const noexcept {
        return vdsp_ ? std::optional{core_} : std::nullopt;
    }

    friend constexpr bool operator==(Warp, Warp) = default;

private:
    constexpr Warp(bool vdsp, VdspCore core) noexcept : vdsp_{vdsp}, core_{core} {}

    bool vdsp_;
    VdspCore core_;
};

/// `AX_VIN_MOTION_ATTR_T`.
struct Motion {
    bool estimate   = false; // generate motion vectors
    bool compensate = false; // compensate the 3DNR reference
    bool share      = false; // export vectors in frame metadata

    friend constexpr bool operator==(const Motion&, const Motion&) = default;
};

/// `AX_VIN_PIPE_ATTR_T`. The SDK documents the NR "PWL" switches as
/// unsupported; they are always written off.
struct PipeConfig {
    PipeMode mode;
    Window region;
    std::uint32_t stride;
    Bayer bayer;
    PixelFormat pixel_format;
    HdrMode hdr_mode;
    Fusion fusion                = Fusion::none;
    bool ai_isp                  = false;
    Compression compression      = Compression::none();
    Combination combination      = Combination::none;
    Compression tnr_compression  = Compression::none();
    Compression ainr_compression = Compression::none();
    std::optional<FrameRate> frame_rate = std::nullopt;
    Motion motion{};
    Warp warp = Warp::gdc();

    friend bool operator==(const PipeConfig&, const PipeConfig&) = default;
};

/// Stages that can take frames from a device or from the user
/// (`AX_VIN_FRAME_SOURCE_ID_E`).
enum class SourceStage : std::uint8_t { ife = 1, ainr = 2, itp = 3, yuv = 4 };

enum class FrameSource : std::uint8_t { device = 0, user = 1 };

/// Taps where a pipe can keep frames (`AX_VIN_PIPE_DUMP_NODE_E`).
enum class DumpNode : std::uint8_t { ife = 0, ainr = 1, rltm = 2, main = 3, sub1 = 4, sub2 = 5, aice = 6 };

enum class SchedPolicy : std::uint8_t { fifo = 0, balance = 1 };

/// `AX_VIN_SCHED_ATTR_T` (priority 0..15, validated by the SDK).
struct Schedule {
    SchedPolicy policy     = SchedPolicy::fifo;
    std::uint32_t priority = 0;

    friend constexpr bool operator==(const Schedule&, const Schedule&) = default;
};

enum class DownScale : std::uint8_t { x2 = 0, x4 = 1, x8 = 2, x16 = 3, x32 = 4, x64 = 5 };

/// `AX_VIN_EXT_RAW_DUMP_ATTR_T`, when enabled.
struct ExtRawDump {
    std::uint32_t depth = 1;
    DownScale scale     = DownScale::x2;
    Window crop{};

    friend constexpr bool operator==(const ExtRawDump&, const ExtRawDump&) = default;
};

// --- Channel ---------------------------------------------------------------------

/// `AX_VIN_CHN_ATTR_T`. `stride` is in bytes, as the SDK documents.
struct ChannelConfig {
    std::uint32_t width;
    std::uint32_t height;
    std::uint32_t stride;
    PixelFormat pixel_format;
    std::uint32_t depth                 = 2;
    Compression compression             = Compression::none();
    std::optional<FrameRate> frame_rate = std::nullopt;

    friend bool operator==(const ChannelConfig&, const ChannelConfig&) = default;
};

enum class Mirror : std::uint8_t { off = 0, on = 1 };
enum class Flip : std::uint8_t { off = 0, on = 1 };
enum class DayNight : std::uint8_t { day = 0, night = 1 };
enum class FrameMode : std::uint8_t { off = 0, ring = 1 };
enum class Rotation : std::uint8_t { deg0 = 0, deg90 = 1, deg180 = 2, deg270 = 3 };
enum class Coordinates : std::uint8_t { absolute = 0, ratio = 1 }; // ratio: x,y in [0,999], w,h in [1,1000]

/// `AX_VIN_CROP_INFO_T`, when enabled.
struct Crop {
    Coordinates coordinates = Coordinates::absolute;
    Window rect{};

    friend constexpr bool operator==(const Crop&, const Crop&) = default;
};

// --- Stitching -------------------------------------------------------------------

/// One pipe of a stitch group. Overlap masks (`pOverlapMask`) are not
/// exposed: the SDK keeps a raw pointer of undocumented size and lifetime.
struct StitchPipe {
    PipeId pipe;
    bool mirror_flip = false;
    std::array<Window, 2> overlaps{};

    friend constexpr bool operator==(const StitchPipe&, const StitchPipe&) = default;
};

/// `AX_VIN_STITCH_GRP_ATTR_T` (at most 8 pipes).
struct StitchConfig {
    PipeId main_pipe;
    std::vector<StitchPipe> pipes;
    bool around_view = false;

    friend bool operator==(const StitchConfig&, const StitchConfig&) = default;
};

// --- Frames with ISP side information ---------------------------------------------

enum class HcgLcg : std::uint8_t { hcg = 0, lcg = 1, unsupported = 2 };

/// `AX_FRAME_EXP_INFO_T`.
struct Exposure {
    std::uint32_t integration_us = 0;
    UFixed<10> again{};
    UFixed<10> dgain{};
    UFixed<10> isp_gain{};
    UFixed<10> total_gain{};
    std::uint32_t hcg_lcg = 0; // HcgLcg code as reported
    UFixed<10> hcg_lcg_ratio{};
    UFixed<10> hdr_ratio{};
    UFixed<10> lux{};

    friend constexpr bool operator==(const Exposure&, const Exposure&) = default;
};

/// `AX_AWB_INFO_T`.
struct WhiteBalance {
    UFixed<8, std::uint16_t> r{};
    UFixed<8, std::uint16_t> gr{};
    UFixed<8, std::uint16_t> gb{};
    UFixed<8, std::uint16_t> b{};
    std::uint16_t color_temperature = 0;

    friend constexpr bool operator==(const WhiteBalance&, const WhiteBalance&) = default;
};

/// `AX_ISP_FRAME_TYPE_E`.
enum class CaptureKind : std::uint8_t {
    video      = 0,
    picture    = 1,
    flash_snap = 2,
    user0      = 3,
    user1      = 4,
    user2      = 5,
    user3      = 6,
    user4      = 7,
};

struct FlashEvent {
    std::uint32_t flash_id    = 0;
    std::uint64_t user_data   = 0;
    std::uint64_t trigger_pts = 0;

    friend constexpr bool operator==(const FlashEvent&, const FlashEvent&) = default;
};

/// `AX_FTC_INFO_T`.
struct FlashInfo {
    CaptureKind kind          = CaptureKind::video;
    std::uint32_t active_lights = 0;
    std::array<FlashEvent, 10> events{};

    friend constexpr bool operator==(const FlashInfo&, const FlashInfo&) = default;
};

/// `AX_ISP_FRAME_T`: what the ISP knows about a frame. Enumerations the SDK
/// leaves unset on some paths are optional.
struct IspFrameInfo {
    std::optional<RawType> raw_type = std::nullopt;
    std::uint32_t white_level       = 0;
    std::array<std::uint32_t, 4> black_level{};
    std::optional<HdrMode> hdr_mode = std::nullopt;
    HdrFrame hdr_frame              = HdrFrame::long_exposure;
    std::optional<Bayer> bayer      = std::nullopt;
    Exposure exposure{};
    WhiteBalance white_balance{};
    FlashInfo flash{};

    friend constexpr bool operator==(const IspFrameInfo&, const IspFrameInfo&) = default;
};

/// A frame with its ISP information (`AX_IMG_INFO_T`), as the capture
/// queues hand them out and `Pipe::send_raw` takes them.
struct IspImage {
    Frame frame;
    IspFrameInfo isp{};
};

} // namespace axera::vin
