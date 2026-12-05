#include <axera/frame/frame.hpp>
#include <axera/frame/sdk.hpp>
#include <axera/sys/cmm.hpp>
#include <axera/sys/module.hpp>
#include <axera/sys/module_init.hpp>
#include <axera/sys/status.hpp>
#include <axera/sys/sys.hpp>
#include <axera/sys/timeout.hpp>
#include <axera/venc/types.hpp>
#include <axera/venc/venc.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <expected>
#include <format>
#include <iterator>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <ax_venc_api.h>

namespace axera::venc {

namespace {

// --- Enum correspondences ---------------------------------------------------------

static_assert(std::to_underlying(H264Profile::high10) == AX_VENC_H264_HIGH_10_PROFILE);
static_assert(std::to_underlying(H265Profile::main_rext) == AX_VENC_HEVC_MAINREXT);
static_assert(std::to_underlying(H264Level::l1b) == AX_VENC_H264_LEVEL_1_b);
static_assert(std::to_underlying(H264Level::l6_2) == AX_VENC_H264_LEVEL_6_2);
static_assert(std::to_underlying(H265Level::l6_2) == AX_VENC_HEVC_LEVEL_6_2);
static_assert(std::to_underlying(H265Tier::high) == AX_VENC_HEVC_HIGH_TIER);
static_assert(std::to_underlying(CtbRc::quality_and_rate) == AX_VENC_RC_CTBRC_QUALITY_RATE);
static_assert(std::to_underlying(QpMapValues::absolute) == AX_VENC_QPMAP_QP_ABS);
static_assert(std::to_underlying(QpMapFlags::ipcm) == AX_VENC_QPMAP_BLOCK_IPCM);
static_assert(std::to_underlying(QpMapUnit::px64) == AX_VENC_QPMAP_BLOCK_UNIT_64x64);
static_assert(std::to_underlying(QpMapUnit::px16) == AX_VENC_QPMAP_BLOCK_UNIT_16x16);
static_assert(std::to_underlying(DropMode::p_skip) == AX_VENC_DROPFRM_PSKIP);
static_assert(std::to_underlying(RcPriority::bit_rate) == AX_VENC_RC_PRIORITY_BITRATE_FIRST);
static_assert(std::to_underlying(RefreshDirection::columns) == AX_VENC_INTRA_REFRESH_COLUMN);
static_assert(std::to_underlying(HardwareClock::mhz400) == AX_VENC_CLK_FREQUENCY_400M);
static_assert(std::to_underlying(PictureType::not_coded) == AX_VENC_NOTCODED_FRAME);
static_assert(std::to_underlying(Exif::Orientation::rotate_270) == AX_VENC_EXIF_ORIENTATION_ROTATE_270_CLOCKWISE);
static_assert(std::to_underlying(Exif::ResolutionUnit::centimeters) == AX_VENC_EXIF_RES_UNIT_CENTIMETERS);
static_assert(std::to_underlying(Exif::YCbCrPositioning::cosited) == AX_VENC_EXIF_YCBCR_POSITIONING_COSITED);
static_assert(std::to_underlying(Exif::ExposureProgram::landscape) == AX_VENC_EXIF_EXPOSURE_PROGRAM_LANDSCAPE);
static_assert(std::to_underlying(Exif::ColorSpace::uncalibrated) == AX_VENC_EXIF_COLOR_SPACE_UNCALIBRATED);
static_assert(std::to_underlying(Exif::MeteringMode::other) == AX_VENC_EXIF_METERING_MODE_OTHER);
static_assert(std::to_underlying(Exif::Flash::fired_return) == AX_VENC_EXIF_FLASH_FIRED_RETURN_LIGHT);
static_assert(std::to_underlying(Exif::LatitudeRef::south) == AX_VENC_EXIF_GPS_LATITUDE_REF_SOUTH);
static_assert(std::to_underlying(Exif::LongitudeRef::west) == AX_VENC_EXIF_GPS_LONGITUDE_REF_WEST);
static_assert(std::to_underlying(Exif::AltitudeRef::below_sea_level) == AX_VENC_EXIF_GPS_ALTITUDE_REF_BELOW_SEA_LEVEL);
static_assert(std::to_underlying(Exif::SpeedRef::knots) == AX_VENC_EXIF_GPS_SPEED_REF_KNOTS);
static_assert(std::to_underlying(Exif::GpsStatus::active) == AX_VENC_EXIF_GPS_STATUS_ACTIVE);
static_assert(std::to_underlying(Exif::MeasureMode::three_d) == AX_VENC_EXIF_GPS_MEASURE_MODE_3D);
static_assert(std::to_underlying(Exif::DistanceRef::nautical_miles) == AX_VENC_EXIF_GPS_DISTANCE_REF_NAUTICAL_MILES);
static_assert(std::to_underlying(Exif::Differential::applied) == AX_VENC_EXIF_GPS_DIFFERENTIAL_APPLIED);
static_assert(std::to_underlying(Exif::NorthRef::magnetic) == AX_VENC_EXIF_GPS_NORTH_REF_MAGNETIC);

[[nodiscard]] constexpr AX_BOOL ax_bool(bool b) noexcept { return b ? AX_TRUE : AX_FALSE; }

[[nodiscard]] bool empty_or_timeout(AX_S32 status) noexcept {
    const auto error = static_cast<std::uint32_t>(status) & 0xFFU;
    return error == AX_ERR_TIMED_OUT || error == AX_ERR_BUF_EMPTY || error == AX_ERR_QUEUE_EMPTY;
}

[[nodiscard]] bool full_or_timeout(AX_S32 status) noexcept {
    const auto error = static_cast<std::uint32_t>(status) & 0xFFU;
    return error == AX_ERR_TIMED_OUT || error == AX_ERR_BUF_FULL || error == AX_ERR_QUEUE_FULL;
}

// --- Scalars -------------------------------------------------------------------------

[[nodiscard]] AX_PAYLOAD_TYPE_E to_sdk(Payload p) noexcept {
    switch (p) {
    case Payload::h264: return PT_H264;
    case Payload::h265: return PT_H265;
    case Payload::jpeg: return PT_JPEG;
    case Payload::mjpeg: return PT_MJPEG;
    }
    return PT_H264;
}

[[nodiscard]] std::optional<Payload> payload_from_sdk(AX_PAYLOAD_TYPE_E p) noexcept {
    if (p == PT_H264) {
        return Payload::h264;
    }
    if (p == PT_H265) {
        return Payload::h265;
    }
    if (p == PT_JPEG) {
        return Payload::jpeg;
    }
    if (p == PT_MJPEG) {
        return Payload::mjpeg;
    }
    return std::nullopt;
}

[[nodiscard]] AX_FRAME_RATE_CTRL_T to_sdk(FrameRate r) noexcept { return {r.source, r.target}; }
[[nodiscard]] FrameRate from_sdk(const AX_FRAME_RATE_CTRL_T& r) noexcept { return {r.fSrcFrameRate, r.fDstFrameRate}; }

[[nodiscard]] AX_RECT_T to_sdk(Region r) noexcept { return {r.x, r.y, r.width, r.height}; }
[[nodiscard]] Region from_sdk(const AX_RECT_T& r) noexcept { return {r.u32X, r.u32Y, r.u32Width, r.u32Height}; }

[[nodiscard]] std::uint8_t qp_from_sdk(AX_U32 qp) noexcept { return static_cast<std::uint8_t>(std::min<AX_U32>(qp, 255)); }

[[nodiscard]] std::optional<std::uint8_t> start_qp_from_sdk(AX_S32 qp) noexcept {
    if (qp < 0) {
        return std::nullopt;
    }
    return qp_from_sdk(static_cast<AX_U32>(qp));
}

[[nodiscard]] AX_S32 start_qp_to_sdk(std::optional<std::uint8_t> qp) noexcept { return qp ? AX_S32{*qp} : -1; }

/// An enumerator of `E` whose value is `v`, if `v` is one of `all`.
template <class E, std::size_t N>
[[nodiscard]] std::optional<E> enumerator(std::int64_t v, const std::array<E, N>& all) noexcept {
    for (const E e : all) {
        if (static_cast<std::int64_t>(std::to_underlying(e)) == v) {
            return e;
        }
    }
    return std::nullopt;
}

constexpr std::array all_h264_profiles{H264Profile::baseline, H264Profile::main, H264Profile::high, H264Profile::high10};
constexpr std::array all_h265_profiles{H265Profile::main, H265Profile::main_still_picture, H265Profile::main10,
                                       H265Profile::main_rext};
constexpr std::array all_h264_levels{
    H264Level::l1,   H264Level::l1b,  H264Level::l1_1, H264Level::l1_2, H264Level::l1_3, H264Level::l2,
    H264Level::l2_1, H264Level::l2_2, H264Level::l3,   H264Level::l3_1, H264Level::l3_2, H264Level::l4,
    H264Level::l4_1, H264Level::l4_2, H264Level::l5,   H264Level::l5_1, H264Level::l5_2, H264Level::l6,
    H264Level::l6_1, H264Level::l6_2};
constexpr std::array all_h265_levels{H265Level::l1,   H265Level::l2,   H265Level::l2_1, H265Level::l3,   H265Level::l3_1,
                                     H265Level::l4,   H265Level::l4_1, H265Level::l5,   H265Level::l5_1, H265Level::l5_2,
                                     H265Level::l6,   H265Level::l6_1, H265Level::l6_2};

// --- Rate control --------------------------------------------------------------------

[[nodiscard]] AX_VENC_QPMAP_META_T to_sdk(QpMapMeta m) noexcept {
    AX_VENC_QPMAP_META_T out{};
    out.enCtbRcMode      = static_cast<AX_VENC_RC_CTBRC_MODE_E>(std::to_underlying(m.ctb_rc));
    out.enQpmapQpType    = static_cast<AX_VENC_QPMAP_QP_TYPE_E>(std::to_underlying(m.values));
    out.enQpmapBlockType = static_cast<AX_VENC_QPMAP_BLOCK_TYPE_E>(std::to_underlying(m.flags));
    out.enQpmapBlockUnit = static_cast<AX_VENC_QPMAP_BLOCK_UNIT_E>(std::to_underlying(m.unit));
    return out;
}

[[nodiscard]] std::optional<QpMapMeta> from_sdk(const AX_VENC_QPMAP_META_T& m) noexcept {
    const auto ctb    = enumerator(m.enCtbRcMode, std::array{CtbRc::disabled, CtbRc::quality, CtbRc::rate,
                                                              CtbRc::quality_and_rate});
    const auto values = enumerator(m.enQpmapQpType,
                                   std::array{QpMapValues::disabled, QpMapValues::delta, QpMapValues::absolute});
    const auto flags  = enumerator(m.enQpmapBlockType,
                                   std::array{QpMapFlags::disabled, QpMapFlags::skip, QpMapFlags::ipcm});
    const auto unit   = enumerator(m.enQpmapBlockUnit,
                                   std::array{QpMapUnit::px64, QpMapUnit::px32, QpMapUnit::px16});
    if (!ctb || !values || !flags || !unit) {
        return std::nullopt;
    }
    return QpMapMeta{*ctb, *values, *flags, *unit};
}

void qp_limits_to_sdk(const QpLimits& qp, AX_U32& max, AX_U32& min, AX_U32& max_i, AX_U32& min_i) noexcept {
    max   = qp.frames.max;
    min   = qp.frames.min;
    max_i = qp.intra.max;
    min_i = qp.intra.min;
}

[[nodiscard]] QpLimits qp_limits_from_sdk(AX_U32 max, AX_U32 min, AX_U32 max_i, AX_U32 min_i) noexcept {
    return {{qp_from_sdk(min), qp_from_sdk(max)}, {qp_from_sdk(min_i), qp_from_sdk(max_i)}};
}

[[nodiscard]] AX_VENC_H264_CBR_T to_sdk(const Cbr& c) noexcept {
    AX_VENC_H264_CBR_T o{};
    o.u32Gop      = c.gop;
    o.u32StatTime = c.stat_seconds;
    o.u32BitRate  = c.kbps;
    qp_limits_to_sdk(c.qp, o.u32MaxQp, o.u32MinQp, o.u32MaxIQp, o.u32MinIQp);
    o.u32MaxIprop        = c.intra_ratio.max;
    o.u32MinIprop        = c.intra_ratio.min;
    o.s32IntraQpDelta    = c.intra_qp_delta;
    o.u32IdrQpDeltaRange = c.idr_qp_delta_range;
    o.stQpmapInfo        = to_sdk(c.qp_map);
    return o;
}

[[nodiscard]] AX_VENC_H264_VBR_T to_sdk(const Vbr& c) noexcept {
    AX_VENC_H264_VBR_T o{};
    o.u32Gop        = c.gop;
    o.u32StatTime   = c.stat_seconds;
    o.u32MaxBitRate = c.max_kbps;
    o.enVQ          = c.quality ? static_cast<AX_VENC_VBR_QUALITY_LEVEL_E>(AX_VENC_VBR_QUALITY_LEVEL_0 + *c.quality)
                                : AX_VENC_VBR_QUALITY_LEVEL_INV;
    qp_limits_to_sdk(c.qp, o.u32MaxQp, o.u32MinQp, o.u32MaxIQp, o.u32MinIQp);
    o.s32IntraQpDelta    = c.intra_qp_delta;
    o.u32IdrQpDeltaRange = c.idr_qp_delta_range;
    o.stQpmapInfo        = to_sdk(c.qp_map);
    o.u32ChangePos       = c.change_position;
    return o;
}

[[nodiscard]] AX_VENC_H264_AVBR_T to_sdk(const Avbr& c) noexcept {
    AX_VENC_H264_AVBR_T o{};
    o.u32Gop        = c.gop;
    o.u32StatTime   = c.stat_seconds;
    o.u32MaxBitRate = c.max_kbps;
    qp_limits_to_sdk(c.qp, o.u32MaxQp, o.u32MinQp, o.u32MaxIQp, o.u32MinIQp);
    o.s32IntraQpDelta    = c.intra_qp_delta;
    o.u32IdrQpDeltaRange = c.idr_qp_delta_range;
    o.stQpmapInfo        = to_sdk(c.qp_map);
    o.u32ChangePos       = c.change_position;
    o.u32MinStillPercent = c.min_still_percent;
    o.u32MaxStillQp      = c.max_still_qp;
    return o;
}


[[nodiscard]] AX_VENC_H264_CVBR_T to_sdk(const Cvbr& c) noexcept {
    AX_VENC_H264_CVBR_T o{};
    o.u32Gop      = c.gop;
    o.u32StatTime = c.stat_seconds;
    qp_limits_to_sdk(c.qp, o.u32MaxQp, o.u32MinQp, o.u32MaxIQp, o.u32MinIQp);
    o.u32MinQpDelta         = c.min_qp_delta;
    o.u32MaxQpDelta         = c.max_qp_delta;
    o.u32MaxIprop           = c.intra_ratio.max;
    o.u32MinIprop           = c.intra_ratio.min;
    o.u32MaxBitRate         = c.max_kbps;
    o.u32ShortTermStatTime  = c.short_term_seconds;
    o.u32LongTermStatTime   = c.long_term_seconds;
    o.u32LongTermMaxBitrate = c.long_term_max_kbps;
    o.u32LongTermMinBitrate = c.long_term_min_kbps;
    o.stQpmapInfo           = to_sdk(c.qp_map);
    o.s32IntraQpDelta       = c.intra_qp_delta;
    o.u32IdrQpDeltaRange    = c.idr_qp_delta_range;
    return o;
}

[[nodiscard]] AX_VENC_H264_FIXQP_T to_sdk(FixedQp c) noexcept {
    AX_VENC_H264_FIXQP_T o{};
    o.u32Gop = c.gop;
    o.u32IQp = c.intra;
    o.u32PQp = c.predicted;
    o.u32BQp = c.bidirectional;
    return o;
}

/// `AX_VENC_H264_QPMAP_T` and `AX_VENC_H265_QPMAP_T` are distinct structs
/// with the same members.
template <class Sdk>
void fill_qp_map_rc(Sdk& o, const QpMapRc& c) noexcept {
    o.u32Gop           = c.gop;
    o.u32StatTime      = c.stat_seconds;
    o.u32TargetBitRate = c.target_kbps;
    o.stQpmapInfo      = to_sdk(c.qp_map);
}

template <class Sdk>
[[nodiscard]] QpMapRc qp_map_rc_from_sdk(const Sdk& c) noexcept {
    return QpMapRc{.gop          = c.u32Gop,
                   .target_kbps  = c.u32TargetBitRate,
                   .stat_seconds = c.u32StatTime,
                   .qp_map       = from_sdk(c.stQpmapInfo).value_or(QpMapMeta{})};
}

/// Fill the mode and union of `AX_VENC_RC_ATTR_T` or `AX_VENC_RC_PARAM_T`
/// (same member names) for a video codec.
template <class Rc>
void fill_video_rc(Rc& out, Payload codec, const VideoRateControl& rc) noexcept {
    const bool h264 = codec == Payload::h264;
    if (const auto m = rc.as<Cbr>()) {
        out.enRcMode = h264 ? AX_VENC_RC_MODE_H264CBR : AX_VENC_RC_MODE_H265CBR;
        (h264 ? out.stH264Cbr : out.stH265Cbr) = to_sdk(*m);
    } else if (const auto v = rc.as<Vbr>()) {
        out.enRcMode = h264 ? AX_VENC_RC_MODE_H264VBR : AX_VENC_RC_MODE_H265VBR;
        (h264 ? out.stH264Vbr : out.stH265Vbr) = to_sdk(*v);
    } else if (const auto a = rc.as<Avbr>()) {
        out.enRcMode = h264 ? AX_VENC_RC_MODE_H264AVBR : AX_VENC_RC_MODE_H265AVBR;
        (h264 ? out.stH264AVbr : out.stH265AVbr) = to_sdk(*a);
    } else if (const auto c = rc.as<Cvbr>()) {
        out.enRcMode = h264 ? AX_VENC_RC_MODE_H264CVBR : AX_VENC_RC_MODE_H265CVBR;
        (h264 ? out.stH264CVbr : out.stH265CVbr) = to_sdk(*c);
    } else if (const auto f = rc.as<FixedQp>()) {
        out.enRcMode = h264 ? AX_VENC_RC_MODE_H264FIXQP : AX_VENC_RC_MODE_H265FIXQP;
        (h264 ? out.stH264FixQp : out.stH265FixQp) = to_sdk(*f);
    } else if (const auto p = rc.as<QpMapRc>()) {
        out.enRcMode = h264 ? AX_VENC_RC_MODE_H264QPMAP : AX_VENC_RC_MODE_H265QPMAP;
        if (h264) {
            fill_qp_map_rc(out.stH264QpMap, *p);
        } else {
            fill_qp_map_rc(out.stH265QpMap, *p);
        }
    }
}

template <class Rc>
[[nodiscard]] std::expected<VideoRateControl, std::string> video_rc_from_sdk(const Rc& in) {
    const auto meta = [](const AX_VENC_QPMAP_META_T& m) { return from_sdk(m).value_or(QpMapMeta{}); };
    switch (in.enRcMode) {
    case AX_VENC_RC_MODE_H264CBR:
    case AX_VENC_RC_MODE_H265CBR: {
        const auto& c = in.enRcMode == AX_VENC_RC_MODE_H264CBR ? in.stH264Cbr : in.stH265Cbr;
        return VideoRateControl::cbr(Cbr{
            .gop                = c.u32Gop,
            .kbps               = c.u32BitRate,
            .stat_seconds       = c.u32StatTime,
            .qp                 = qp_limits_from_sdk(c.u32MaxQp, c.u32MinQp, c.u32MaxIQp, c.u32MinIQp),
            .intra_ratio        = {c.u32MinIprop, c.u32MaxIprop},
            .intra_qp_delta     = c.s32IntraQpDelta,
            .idr_qp_delta_range = c.u32IdrQpDeltaRange,
            .qp_map             = meta(c.stQpmapInfo),
        });
    }
    case AX_VENC_RC_MODE_H264VBR:
    case AX_VENC_RC_MODE_H265VBR: {
        const auto& c = in.enRcMode == AX_VENC_RC_MODE_H264VBR ? in.stH264Vbr : in.stH265Vbr;
        std::optional<std::uint8_t> quality;
        if (c.enVQ > AX_VENC_VBR_QUALITY_LEVEL_INV && c.enVQ < AX_VENC_VBR_QUALITY_LEVEL_BUTT) {
            quality = static_cast<std::uint8_t>(c.enVQ - AX_VENC_VBR_QUALITY_LEVEL_0);
        }
        return VideoRateControl::vbr(Vbr{
            .gop                = c.u32Gop,
            .max_kbps           = c.u32MaxBitRate,
            .stat_seconds       = c.u32StatTime,
            .quality            = quality,
            .qp                 = qp_limits_from_sdk(c.u32MaxQp, c.u32MinQp, c.u32MaxIQp, c.u32MinIQp),
            .intra_qp_delta     = c.s32IntraQpDelta,
            .idr_qp_delta_range = c.u32IdrQpDeltaRange,
            .qp_map             = meta(c.stQpmapInfo),
            .change_position    = c.u32ChangePos,
        });
    }
    case AX_VENC_RC_MODE_H264AVBR:
    case AX_VENC_RC_MODE_H265AVBR: {
        const auto& c = in.enRcMode == AX_VENC_RC_MODE_H264AVBR ? in.stH264AVbr : in.stH265AVbr;
        return VideoRateControl::avbr(Avbr{
            .gop                = c.u32Gop,
            .max_kbps           = c.u32MaxBitRate,
            .stat_seconds       = c.u32StatTime,
            .qp                 = qp_limits_from_sdk(c.u32MaxQp, c.u32MinQp, c.u32MaxIQp, c.u32MinIQp),
            .intra_qp_delta     = c.s32IntraQpDelta,
            .idr_qp_delta_range = c.u32IdrQpDeltaRange,
            .qp_map             = meta(c.stQpmapInfo),
            .change_position    = c.u32ChangePos,
            .min_still_percent  = c.u32MinStillPercent,
            .max_still_qp       = c.u32MaxStillQp,
        });
    }
    case AX_VENC_RC_MODE_H264CVBR:
    case AX_VENC_RC_MODE_H265CVBR: {
        const auto& c = in.enRcMode == AX_VENC_RC_MODE_H264CVBR ? in.stH264CVbr : in.stH265CVbr;
        return VideoRateControl::cvbr(Cvbr{
            .gop                = c.u32Gop,
            .max_kbps           = c.u32MaxBitRate,
            .long_term_max_kbps = c.u32LongTermMaxBitrate,
            .long_term_min_kbps = c.u32LongTermMinBitrate,
            .stat_seconds       = c.u32StatTime,
            .short_term_seconds = c.u32ShortTermStatTime,
            .long_term_seconds  = c.u32LongTermStatTime,
            .qp                 = qp_limits_from_sdk(c.u32MaxQp, c.u32MinQp, c.u32MaxIQp, c.u32MinIQp),
            .min_qp_delta       = c.u32MinQpDelta,
            .max_qp_delta       = c.u32MaxQpDelta,
            .intra_ratio        = {c.u32MinIprop, c.u32MaxIprop},
            .intra_qp_delta     = c.s32IntraQpDelta,
            .idr_qp_delta_range = c.u32IdrQpDeltaRange,
            .qp_map             = meta(c.stQpmapInfo),
        });
    }
    case AX_VENC_RC_MODE_H264FIXQP:
    case AX_VENC_RC_MODE_H265FIXQP: {
        const auto& c = in.enRcMode == AX_VENC_RC_MODE_H264FIXQP ? in.stH264FixQp : in.stH265FixQp;
        return VideoRateControl::fixed_qp(
            FixedQp{c.u32Gop, qp_from_sdk(c.u32IQp), qp_from_sdk(c.u32PQp), qp_from_sdk(c.u32BQp)});
    }
    case AX_VENC_RC_MODE_H264QPMAP: return VideoRateControl::qp_map(qp_map_rc_from_sdk(in.stH264QpMap));
    case AX_VENC_RC_MODE_H265QPMAP: return VideoRateControl::qp_map(qp_map_rc_from_sdk(in.stH265QpMap));
    case AX_VENC_RC_MODE_H264QVBR: // refused by the SDK, never configured
    case AX_VENC_RC_MODE_H265QVBR:
    case AX_VENC_RC_MODE_MJPEGCBR:
    case AX_VENC_RC_MODE_MJPEGVBR:
    case AX_VENC_RC_MODE_MJPEGFIXQP:
    case AX_VENC_RC_MODE_BUTT: break;
    }
    return std::unexpected(std::format("SDK reported rate-control mode {} on a video channel",
                                       static_cast<int>(in.enRcMode)));
}

template <class Rc>
void fill_mjpeg_rc(Rc& out, const MjpegRateControl& rc) noexcept {
    if (const auto c = rc.as<MjpegCbr>()) {
        out.enRcMode               = AX_VENC_RC_MODE_MJPEGCBR;
        out.stMjpegCbr.u32StatTime = c->stat_seconds;
        out.stMjpegCbr.u32BitRate  = c->kbps;
        out.stMjpegCbr.u32MaxQp    = c->qp.max;
        out.stMjpegCbr.u32MinQp    = c->qp.min;
    } else if (const auto v = rc.as<MjpegVbr>()) {
        out.enRcMode                  = AX_VENC_RC_MODE_MJPEGVBR;
        out.stMjpegVbr.u32StatTime    = v->stat_seconds;
        out.stMjpegVbr.u32MaxBitRate  = v->max_kbps;
        out.stMjpegVbr.u32MaxQp       = v->qp.max;
        out.stMjpegVbr.u32MinQp       = v->qp.min;
    } else if (const auto f = rc.as<MjpegFixedQp>()) {
        out.enRcMode                  = AX_VENC_RC_MODE_MJPEGFIXQP;
        out.stMjpegFixQp.s32FixedQp   = f->qp;
    }
}

template <class Rc>
[[nodiscard]] std::expected<MjpegRateControl, std::string> mjpeg_rc_from_sdk(const Rc& in) {
    if (in.enRcMode == AX_VENC_RC_MODE_MJPEGCBR) {
        return MjpegRateControl::cbr(MjpegCbr{
            .kbps = in.stMjpegCbr.u32BitRate, .stat_seconds = in.stMjpegCbr.u32StatTime,
            .qp = {qp_from_sdk(in.stMjpegCbr.u32MinQp), qp_from_sdk(in.stMjpegCbr.u32MaxQp)}});
    }
    if (in.enRcMode == AX_VENC_RC_MODE_MJPEGVBR) {
        return MjpegRateControl::vbr(MjpegVbr{
            .max_kbps = in.stMjpegVbr.u32MaxBitRate, .stat_seconds = in.stMjpegVbr.u32StatTime,
            .qp = {qp_from_sdk(in.stMjpegVbr.u32MinQp), qp_from_sdk(in.stMjpegVbr.u32MaxQp)}});
    }
    if (in.enRcMode == AX_VENC_RC_MODE_MJPEGFIXQP && in.stMjpegFixQp.s32FixedQp >= 0) {
        return MjpegRateControl::fixed_qp(MjpegFixedQp{qp_from_sdk(static_cast<AX_U32>(in.stMjpegFixQp.s32FixedQp))});
    }
    return std::unexpected(std::format("SDK reported rate-control mode {} on a motion-JPEG channel",
                                       static_cast<int>(in.enRcMode)));
}

// --- GOP / channel attributes --------------------------------------------------------------

[[nodiscard]] AX_VENC_GOP_PIC_CONFIG_T to_sdk(PictureQp p) noexcept { return {p.offset, p.factor}; }
[[nodiscard]] PictureQp from_sdk(const AX_VENC_GOP_PIC_CONFIG_T& p) noexcept { return {p.s32QpOffset, p.f32QpFactor}; }

[[nodiscard]] AX_VENC_GOP_ATTR_T to_sdk(const Gop& gop) noexcept {
    AX_VENC_GOP_ATTR_T out{};
    if (const auto ltr = gop.long_term()) {
        out.enGopMode                                   = AX_VENC_GOPMODE_ONELTR;
        out.stOneLTR.stPicConfig                        = to_sdk(gop.pictures());
        out.stOneLTR.stPicSpecialConfig.s32QpOffset     = ltr->qp.offset;
        out.stOneLTR.stPicSpecialConfig.f32QpFactor     = ltr->qp.factor;
        out.stOneLTR.stPicSpecialConfig.s32Interval     = ltr->interval;
    } else {
        out.enGopMode              = AX_VENC_GOPMODE_NORMALP;
        out.stNormalP.stPicConfig  = to_sdk(gop.pictures());
    }
    return out;
}

[[nodiscard]] std::expected<Gop, std::string> from_sdk(const AX_VENC_GOP_ATTR_T& gop) {
    switch (gop.enGopMode) {
    case AX_VENC_GOPMODE_NORMALP: return Gop::normal_p(from_sdk(gop.stNormalP.stPicConfig));
    case AX_VENC_GOPMODE_ONELTR: {
        const auto& s = gop.stOneLTR.stPicSpecialConfig;
        return Gop::one_ltr(from_sdk(gop.stOneLTR.stPicConfig),
                            Gop::LongTerm{{s.s32QpOffset, s.f32QpFactor}, s.s32Interval});
    }
    case AX_VENC_GOPMODE_SVC_T:
    case AX_VENC_GOPMODE_BUTT: break;
    }
    return std::unexpected(std::format("SDK reported unsupported GOP mode {}", static_cast<int>(gop.enGopMode)));
}

[[nodiscard]] std::uint32_t default_stream_buffer(Size picture) noexcept {
    return static_cast<std::uint32_t>(std::uint64_t{picture.width} * picture.height * 3U / 2U);
}

[[nodiscard]] AX_VENC_ATTR_T to_sdk(const ChannelSettings& s, Payload payload) noexcept {
    AX_VENC_ATTR_T out{};
    out.enType          = to_sdk(payload);
    const Size max      = s.max_picture.value_or(s.picture);
    out.u32MaxPicWidth  = max.width;
    out.u32MaxPicHeight = max.height;
    out.enMemSource     = static_cast<AX_MEMORY_SOURCE_E>(std::to_underlying(s.stream_memory));
    out.u32BufSize      = s.stream_buffer_bytes.value_or(default_stream_buffer(max));
    out.u32PicWidthSrc  = s.picture.width;
    out.u32PicHeightSrc = s.picture.height;
    if (s.crop) {
        out.stCropCfg.bEnable         = AX_TRUE;
        out.stCropCfg.stRect.s32X     = s.crop->x;
        out.stCropCfg.stRect.s32Y     = s.crop->y;
        out.stCropCfg.stRect.u32Width = s.crop->width;
        out.stCropCfg.stRect.u32Height = s.crop->height;
    }
    out.enLinkMode      = s.input == Input::linked ? AX_VENC_LINK_MODE : AX_VENC_UNLINK_MODE;
    out.s32StopWaitTime = s.drain_on_destroy.sdk_milliseconds();
    out.u8InFifoDepth   = s.input_depth;
    out.u8OutFifoDepth  = s.output_depth;
    std::uint32_t flags = AX_VENC_FLAGS_NONE;
    if (s.flags.multicore == Multicore::on) {
        flags |= AX_VENC_CHN_ENABLE_MULTICORE;
    }
    if (s.flags.stream == StreamMemory::cached) {
        flags |= AX_VENC_STREAM_CACHED;
    }
    out.flag = static_cast<AX_S32>(flags);
    return out;
}

static_assert(std::to_underlying(MemorySource::os) == AX_MEMORY_SOURCE_OS);

[[nodiscard]] std::expected<ChannelSettings, std::string> settings_from_sdk(const AX_VENC_ATTR_T& a) {
    const auto memory = enumerator(a.enMemSource, std::array{MemorySource::cmm, MemorySource::pool, MemorySource::os});
    if (!memory) {
        return std::unexpected(std::format("SDK reported memory source {}", static_cast<int>(a.enMemSource)));
    }
    const std::optional<Timeout> drain = a.s32StopWaitTime < 0    ? Timeout::forever()
                                         : a.s32StopWaitTime == 0 ? Timeout::poll()
                                                                  : Timeout::after(std::chrono::milliseconds{a.s32StopWaitTime});
    const auto flags = static_cast<std::uint32_t>(a.flag);
    ChannelSettings s{
        .picture             = {a.u32PicWidthSrc, a.u32PicHeightSrc},
        .max_picture         = Size{a.u32MaxPicWidth, a.u32MaxPicHeight},
        .crop                = std::nullopt,
        .stream_buffer_bytes = a.u32BufSize,
        .stream_memory       = *memory,
        .input               = a.enLinkMode == AX_VENC_LINK_MODE ? Input::linked : Input::sent,
        .drain_on_destroy    = drain.value_or(Timeout::forever()),
        .input_depth         = a.u8InFifoDepth,
        .output_depth        = a.u8OutFifoDepth,
        .flags               = {
            .multicore = (flags & AX_VENC_CHN_ENABLE_MULTICORE) != 0 ? Multicore::on : Multicore::off,
            .stream    = (flags & AX_VENC_STREAM_CACHED) != 0 ? StreamMemory::cached : StreamMemory::uncached,
        },
    };
    if (a.stCropCfg.bEnable == AX_TRUE) {
        const auto& r = a.stCropCfg.stRect;
        s.crop        = Rect{static_cast<std::int16_t>(r.s32X), static_cast<std::int16_t>(r.s32Y),
                             static_cast<std::uint16_t>(r.u32Width), static_cast<std::uint16_t>(r.u32Height)};
    }
    return s;
}

[[nodiscard]] AX_VENC_CHN_ATTR_T to_sdk(const VideoChannelConfig& c) noexcept {
    AX_VENC_CHN_ATTR_T attr{};
    const Payload payload = c.codec.payload();
    attr.stVencAttr       = to_sdk(c.settings, payload);
    const bool shared     = c.reference == ReferenceBuffer::shared;
    if (const auto h264 = c.codec.as_h264()) {
        attr.stVencAttr.enProfile                   = static_cast<AX_VENC_PROFILE_E>(std::to_underlying(h264->profile));
        attr.stVencAttr.enLevel                     = static_cast<AX_VENC_LEVEL_E>(std::to_underlying(h264->level));
        attr.stVencAttr.stAttrH264e.bRcnRefShareBuf = ax_bool(shared);
    } else if (const auto h265 = c.codec.as_h265()) {
        attr.stVencAttr.enProfile                   = static_cast<AX_VENC_PROFILE_E>(std::to_underlying(h265->profile));
        attr.stVencAttr.enLevel                     = static_cast<AX_VENC_LEVEL_E>(std::to_underlying(h265->level));
        attr.stVencAttr.enTier                      = static_cast<AX_VENC_TIER_E>(std::to_underlying(h265->tier));
        attr.stVencAttr.stAttrH265e.bRcnRefShareBuf = ax_bool(shared);
    }
    attr.stVencAttr.enStrmBitDepth =
        c.bit_depth == StreamBitDepth::bit10 ? AX_VENC_STREAM_BIT_10 : AX_VENC_STREAM_BIT_8;
    fill_video_rc(attr.stRcAttr, payload, c.rate);
    attr.stRcAttr.s32FirstFrameStartQp = start_qp_to_sdk(c.first_frame_qp);
    attr.stRcAttr.stFrameRate          = to_sdk(c.frame_rate);
    attr.stGopAttr                     = to_sdk(c.gop);
    return attr;
}

[[nodiscard]] std::expected<VideoChannelConfig, std::string> video_config_from_sdk(const AX_VENC_CHN_ATTR_T& attr) {
    const AX_VENC_ATTR_T& a = attr.stVencAttr;
    std::optional<VideoCodec> codec;
    ReferenceBuffer reference = ReferenceBuffer::separate;
    if (a.enType == PT_H264) {
        const auto profile = enumerator(a.enProfile, all_h264_profiles);
        const auto level   = enumerator(a.enLevel, all_h264_levels);
        if (profile && level) {
            codec = VideoCodec::h264(*profile, *level);
        }
        reference = a.stAttrH264e.bRcnRefShareBuf == AX_TRUE ? ReferenceBuffer::shared : ReferenceBuffer::separate;
    } else if (a.enType == PT_H265) {
        const auto profile = enumerator(a.enProfile, all_h265_profiles);
        const auto level   = enumerator(a.enLevel, all_h265_levels);
        if (profile && level) {
            codec = VideoCodec::h265(*profile, *level,
                                     a.enTier == AX_VENC_HEVC_HIGH_TIER ? H265Tier::high : H265Tier::main);
        }
        reference = a.stAttrH265e.bRcnRefShareBuf == AX_TRUE ? ReferenceBuffer::shared : ReferenceBuffer::separate;
    }
    if (!codec) {
        return std::unexpected(std::format("SDK reported codec {} profile {} level {}", static_cast<int>(a.enType),
                                           static_cast<int>(a.enProfile), static_cast<int>(a.enLevel)));
    }
    auto settings = settings_from_sdk(a);
    auto rate     = video_rc_from_sdk(attr.stRcAttr);
    auto gop      = from_sdk(attr.stGopAttr);
    if (!settings) {
        return std::unexpected(settings.error());
    }
    if (!rate) {
        return std::unexpected(rate.error());
    }
    if (!gop) {
        return std::unexpected(gop.error());
    }
    return VideoChannelConfig{
        .codec          = *codec,
        .settings       = *settings,
        .rate           = *rate,
        .frame_rate     = from_sdk(attr.stRcAttr.stFrameRate),
        .first_frame_qp = start_qp_from_sdk(attr.stRcAttr.s32FirstFrameStartQp),
        .gop            = *gop,
        .bit_depth      = a.enStrmBitDepth == AX_VENC_STREAM_BIT_10 ? StreamBitDepth::bit10 : StreamBitDepth::bit8,
        .reference      = reference,
    };
}

[[nodiscard]] AX_VENC_CHN_ATTR_T to_sdk(const JpegChannelConfig& c) noexcept {
    AX_VENC_CHN_ATTR_T attr{};
    attr.stVencAttr = to_sdk(c.settings, c.mode.payload());
    if (const auto& motion = c.mode.as_motion()) {
        fill_mjpeg_rc(attr.stRcAttr, motion->rate);
        attr.stRcAttr.stFrameRate = to_sdk(motion->frame_rate);
    }
    attr.stGopAttr.enGopMode = AX_VENC_GOPMODE_NORMALP;
    return attr;
}

[[nodiscard]] std::expected<JpegChannelConfig, std::string> jpeg_config_from_sdk(const AX_VENC_CHN_ATTR_T& attr) {
    auto settings = settings_from_sdk(attr.stVencAttr);
    if (!settings) {
        return std::unexpected(settings.error());
    }
    if (attr.stVencAttr.enType == PT_JPEG) {
        return JpegChannelConfig{.mode = JpegMode::still(), .settings = *settings};
    }
    auto rate = mjpeg_rc_from_sdk(attr.stRcAttr);
    if (!rate) {
        return std::unexpected(rate.error());
    }
    return JpegChannelConfig{.mode     = JpegMode::motion(*rate, from_sdk(attr.stRcAttr.stFrameRate)),
                             .settings = *settings};
}

// --- VUI ----------------------------------------------------------------------------------

[[nodiscard]] AX_VENC_VUI_PARAM_T to_sdk(const Vui& v) noexcept {
    AX_VENC_VUI_PARAM_T out{};
    if (v.aspect_ratio) {
        out.stVuiAspectRatio.aspect_ratio_info_present_flag = 1;
        out.stVuiAspectRatio.aspect_ratio_idc               = v.aspect_ratio->idc;
        out.stVuiAspectRatio.sar_width                      = v.aspect_ratio->sar_width;
        out.stVuiAspectRatio.sar_height                     = v.aspect_ratio->sar_height;
    }
    if (v.overscan) {
        out.stVuiAspectRatio.overscan_info_present_flag = 1;
        out.stVuiAspectRatio.overscan_appropriate_flag  = *v.overscan == Vui::Overscan::appropriate ? 1 : 0;
    }
    if (v.timing) {
        out.stVuiTimeInfo.timing_info_present_flag      = 1;
        out.stVuiTimeInfo.num_units_in_tick             = v.timing->num_units_in_tick;
        out.stVuiTimeInfo.time_scale                    = v.timing->time_scale;
        out.stVuiTimeInfo.fixed_frame_rate_flag         = v.timing->fixed_rate == Vui::FixedRate::fixed ? 1 : 0;
        out.stVuiTimeInfo.num_ticks_poc_diff_one_minus1 = v.timing->num_ticks_poc_diff_one_minus1;
    }
    if (v.signal) {
        out.stVuiVideoSignal.video_signal_type_present_flag = 1;
        out.stVuiVideoSignal.video_format                   = v.signal->video_format;
        out.stVuiVideoSignal.video_full_range_flag          = v.signal->range == Vui::Range::full ? 1 : 0;
        if (v.signal->colour) {
            out.stVuiVideoSignal.colour_description_present_flag = 1;
            out.stVuiVideoSignal.colour_primaries                = v.signal->colour->primaries;
            out.stVuiVideoSignal.transfer_characteristics        = v.signal->colour->transfer;
            out.stVuiVideoSignal.matrix_coefficients             = v.signal->colour->matrix;
        }
    }
    out.stVuiBitstreamRestric.bitstream_restriction_flag =
        v.bitstream_restriction == Vui::Restriction::present ? 1 : 0;
    return out;
}

[[nodiscard]] Vui from_sdk(const AX_VENC_VUI_PARAM_T& in) noexcept {
    Vui v;
    const auto& ar = in.stVuiAspectRatio;
    if (ar.aspect_ratio_info_present_flag != 0) {
        v.aspect_ratio = Vui::AspectRatio{ar.aspect_ratio_idc, ar.sar_width, ar.sar_height};
    }
    if (ar.overscan_info_present_flag != 0) {
        v.overscan = ar.overscan_appropriate_flag != 0 ? Vui::Overscan::appropriate : Vui::Overscan::inappropriate;
    }
    const auto& t = in.stVuiTimeInfo;
    if (t.timing_info_present_flag != 0) {
        v.timing = Vui::Timing{t.num_units_in_tick, t.time_scale,
                               t.fixed_frame_rate_flag != 0 ? Vui::FixedRate::fixed : Vui::FixedRate::variable,
                               t.num_ticks_poc_diff_one_minus1};
    }
    const auto& s = in.stVuiVideoSignal;
    if (s.video_signal_type_present_flag != 0) {
        v.signal = Vui::Signal{s.video_format, s.video_full_range_flag != 0 ? Vui::Range::full : Vui::Range::limited,
                               std::nullopt};
        if (s.colour_description_present_flag != 0) {
            v.signal->colour = Vui::Colour{s.colour_primaries, s.transfer_characteristics, s.matrix_coefficients};
        }
    }
    v.bitstream_restriction = in.stVuiBitstreamRestric.bitstream_restriction_flag != 0 ? Vui::Restriction::present
                                                                                       : Vui::Restriction::absent;
    return v;
}

// --- JPEG parameters -------------------------------------------------------------------------

[[nodiscard]] bool all_zero(std::span<const AX_U8> table) noexcept {
    return std::ranges::all_of(table, [](AX_U8 b) { return b == 0; });
}

void copy_table(const QuantTable& from, std::span<AX_U8, 64> to) noexcept { std::ranges::copy(from, to.begin()); }

[[nodiscard]] QuantTable table_from(std::span<const AX_U8, 64> from) noexcept {
    QuantTable t{};
    std::ranges::copy(from, t.begin());
    return t;
}

[[nodiscard]] AX_VENC_JPEG_PARAM_T to_sdk(const JpegParams& p) noexcept {
    AX_VENC_JPEG_PARAM_T out{};
    out.u32Qfactor = p.qfactor;
    if (p.tables) {
        copy_table(p.tables->luma, out.u8YQt);
        copy_table(p.tables->chroma, out.u8CbCrQt);
    }
    if (p.roi) {
        out.bEnableRoi    = AX_TRUE;
        out.bSaveNonRoiQt = ax_bool(p.roi->kept == KeptTables::outside_roi);
        out.u32RoiQfactor = p.roi->qfactor;
        if (p.roi->tables) {
            copy_table(p.roi->tables->luma, out.u8RoiYQt);
            copy_table(p.roi->tables->chroma, out.u8RoiCbCrQt);
        }
        const std::span enable{out.bEnable};
        const std::span area{out.stRoiArea};
        for (std::size_t i = 0; i < p.roi->regions.size(); ++i) {
            if (const auto& r = p.roi->regions.at(i)) {
                enable[i] = AX_TRUE;
                area[i]   = to_sdk(*r);
            }
        }
    }
    out.u32MCUPerECS = p.mcu_per_ecs;
    out.bDblkEnable  = ax_bool(p.deblock == Deblock::on);
    return out;
}

[[nodiscard]] JpegParams from_sdk(const AX_VENC_JPEG_PARAM_T& in) noexcept {
    JpegParams p{.qfactor = in.u32Qfactor};
    if (!all_zero(in.u8YQt) || !all_zero(in.u8CbCrQt)) {
        p.tables = QuantTables{table_from(in.u8YQt), table_from(in.u8CbCrQt)};
    }
    if (in.bEnableRoi == AX_TRUE) {
        JpegRoi roi{.qfactor = in.u32RoiQfactor};
        if (!all_zero(in.u8RoiYQt) || !all_zero(in.u8RoiCbCrQt)) {
            roi.tables = QuantTables{table_from(in.u8RoiYQt), table_from(in.u8RoiCbCrQt)};
        }
        roi.kept = in.bSaveNonRoiQt == AX_TRUE ? KeptTables::outside_roi : KeptTables::inside_roi;
        const std::span enable{in.bEnable};
        const std::span area{in.stRoiArea};
        for (std::size_t i = 0; i < roi.regions.size(); ++i) {
            if (enable[i] == AX_TRUE) {
                roi.regions.at(i) = from_sdk(area[i]);
            }
        }
        p.roi = roi;
    }
    p.mcu_per_ecs = in.u32MCUPerECS;
    p.deblock     = in.bDblkEnable == AX_TRUE ? Deblock::on : Deblock::off;
    return p;
}

// --- EXIF -----------------------------------------------------------------------------------

/// `text` NUL-terminated into `field`; false when it does not fit.
template <std::size_t N>
[[nodiscard]] bool copy_text(std::string_view text, std::span<AX_U8, N> field) noexcept {
    if (text.size() >= N) {
        return false;
    }
    std::ranges::transform(text, field.begin(), [](char c) { return static_cast<AX_U8>(c); });
    return true;
}

template <class E, class S>
[[nodiscard]] S enum_to_sdk(E e) noexcept {
    return static_cast<S>(std::to_underlying(e));
}

[[nodiscard]] std::expected<AX_USER_EXIF_INFO_T, std::string> to_sdk(const Exif& e) {
    AX_USER_EXIF_INFO_T out{};
    out.bExifEnable = AX_TRUE;

    auto& i = out.stExifIFD0Info;
    bool fits = copy_text(e.image.description, std::span{i.u8ImageDescription}) &&
                copy_text(e.image.make, std::span{i.u8Make}) && copy_text(e.image.model, std::span{i.u8Model}) &&
                copy_text(e.image.software, std::span{i.u8Software}) &&
                copy_text(e.image.date_time, std::span{i.u8DateTime});
    i.enOrientation      = enum_to_sdk<Exif::Orientation, AX_VENC_EXIF_ORIENTATION_E>(e.image.orientation);
    i.u32XResolution     = e.image.x_resolution;
    i.u32YResolution     = e.image.y_resolution;
    i.enResolutionUnit   = enum_to_sdk<Exif::ResolutionUnit, AX_VENC_EXIF_RES_UNIT_E>(e.image.resolution_unit);
    std::ranges::copy(e.image.white_point, std::span{i.u32WhitePoint}.begin());
    std::ranges::copy(e.image.primary_chromaticities, std::span{i.u32PrimaryChromaticities}.begin());
    std::ranges::copy(e.image.ycbcr_coefficients, std::span{i.f32YCbCrCoefficients}.begin());
    i.enYCbCrPositioning =
        enum_to_sdk<Exif::YCbCrPositioning, AX_VENC_EXIF_YCBCR_POSITIONING_E>(e.image.ycbcr_positioning);
    std::ranges::copy(e.image.reference_black_white, std::span{i.u16ReferenceBlackWhite}.begin());

    auto& s = out.stExifSubIFDInfo;
    const auto& c = e.capture;
    s.u32EposureTime    = c.exposure_time_denominator;
    s.f32FNumber        = c.f_number;
    s.enExposureProgram = enum_to_sdk<Exif::ExposureProgram, AX_VENC_EXIF_EXPOSURE_PROGRAM_E>(c.exposure_program);
    s.u16ISOSpeedRatings = c.iso;
    std::ranges::copy(c.exif_version, std::span{s.u8ExifVersion}.begin());
    fits = fits && copy_text(c.date_time_original, std::span{s.u8DateTimeOriginal}) &&
           copy_text(c.date_time_digitized, std::span{s.u8DateTimeDigitized});
    std::ranges::copy(c.components_configuration, std::span{s.u8ComponentsConfiguration}.begin());
    s.f32CompressedBitsPerPixel = c.compressed_bits_per_pixel;
    s.u16ShutterSpeedValue      = c.shutter_speed;
    s.u16ApertureValue          = c.aperture;
    s.f32BrightnessValue        = c.brightness;
    s.f32ExposureBiasValue      = c.exposure_bias;
    s.u16MaxApertureValue       = c.max_aperture;
    s.u16SubjectDistance        = c.subject_distance_m;
    s.enMeteringMode            = enum_to_sdk<Exif::MeteringMode, AX_VENC_EXIF_METERING_MODE_E>(c.metering_mode);
    s.u16LightSource            = c.light_source;
    s.enFlash                   = enum_to_sdk<Exif::Flash, AX_VENC_EXIF_FLASH_E>(c.flash);
    s.f32FocalLength            = c.focal_length_mm;
    s.u16SubsecTime             = c.subsec_time;
    s.u16SubsecTimeOriginal     = c.subsec_time_original;
    s.u16SubsecTimeDigitized    = c.subsec_time_digitized;
    std::ranges::copy(c.flashpix_version, std::span{s.u8FlashpixVersion}.begin());
    s.enColorSpace              = enum_to_sdk<Exif::ColorSpace, AX_VENC_EXIF_COLOR_SPACE_E>(c.color_space);
    s.u32ExifImageWidth         = c.image_width;
    s.u32ExifImageHeight        = c.image_height;
    s.u32FocalPlaneXResolution  = c.focal_plane_x_resolution;
    s.u32FocalPlaneYResolution  = c.focal_plane_y_resolution;
    s.enFocalPlaneResolutionUnit =
        enum_to_sdk<Exif::ResolutionUnit, AX_VENC_EXIF_RES_UNIT_E>(c.focal_plane_resolution_unit);
    s.u16SensingMethod = c.sensing_method;

    auto& g = out.stExifGpsInfo;
    const auto& p = e.gps;
    std::ranges::copy(p.version, std::span{g.u8GpsVersionID}.begin());
    g.enGpsLatitudeRef  = enum_to_sdk<Exif::LatitudeRef, AX_VENC_EXIF_GPS_LATITUDE_REF_E>(p.latitude_ref);
    g.f32GpsLatitude    = p.latitude;
    g.enGpsLongitudeRef = enum_to_sdk<Exif::LongitudeRef, AX_VENC_EXIF_GPS_LONGITUDE_REF_E>(p.longitude_ref);
    g.f32GpsLongitude   = p.longitude;
    g.enGpsAltitudeRef  = enum_to_sdk<Exif::AltitudeRef, AX_VENC_EXIF_GPS_ALTITUDE_REF_E>(p.altitude_ref);
    g.u32GpsAltitude    = p.altitude;
    std::ranges::copy(p.time_stamp, std::span{g.u32GpsTimeStamp}.begin());
    fits = fits && copy_text(p.satellites, std::span{g.u8GpsSatellites}) &&
           copy_text(p.map_datum, std::span{g.u8GpsMapDatum}) &&
           copy_text(p.processing_method, std::span{g.u8GpsProcessingMethod}) &&
           copy_text(p.area_information, std::span{g.u8GpsAreaInformation}) &&
           copy_text(p.date_stamp, std::span{g.u8GpsDateStamp});
    g.enGpsStatus          = enum_to_sdk<Exif::GpsStatus, AX_VENC_EXIF_GPS_STATUS_E>(p.status);
    g.enGpsMeasureMode     = enum_to_sdk<Exif::MeasureMode, AX_VENC_EXIF_GPS_MEASURE_MODE_E>(p.measure_mode);
    g.f32GpsDop            = p.dop;
    g.enGpsSpeedRef        = enum_to_sdk<Exif::SpeedRef, AX_VENC_EXIF_GPS_SPEED_REF_E>(p.speed_ref);
    g.f32GpsSpeed          = p.speed;
    g.enGpsTrackRef        = enum_to_sdk<Exif::NorthRef, AX_VENC_EXIF_GPS_NORTH_REF_E>(p.track_ref);
    g.f32GpsTrack          = p.track;
    g.enGpsImgDirectionRef = enum_to_sdk<Exif::NorthRef, AX_VENC_EXIF_GPS_NORTH_REF_E>(p.img_direction_ref);
    g.f32GpsImgDirection   = p.img_direction;
    g.enGpsDstLatitudeRef  = enum_to_sdk<Exif::LatitudeRef, AX_VENC_EXIF_GPS_LATITUDE_REF_E>(p.dest_latitude_ref);
    g.f32GpsDstLatitude    = p.dest_latitude;
    g.enGpsDstLongitudeRef = enum_to_sdk<Exif::LongitudeRef, AX_VENC_EXIF_GPS_LONGITUDE_REF_E>(p.dest_longitude_ref);
    g.f32GpsDstLongitude   = p.dest_longitude;
    g.enGpsDstBearingRef   = enum_to_sdk<Exif::NorthRef, AX_VENC_EXIF_GPS_NORTH_REF_E>(p.dest_bearing_ref);
    g.f32GpsDstBearing     = p.dest_bearing;
    g.enGpsDstDistanceRef  = enum_to_sdk<Exif::DistanceRef, AX_VENC_EXIF_GPS_DISTANCE_REF_E>(p.dest_distance_ref);
    g.f32GpsDstDistance    = p.dest_distance;
    g.enGpsDifferential    = enum_to_sdk<Exif::Differential, AX_VENC_EXIF_GPS_DIFFERENTIAL_E>(p.differential);
    g.f32GpsHPositioningError = p.horizontal_error;

    if (!fits) {
        return std::unexpected(std::string{"EXIF text longer than its SDK field"});
    }
    return out;
}

// --- Frames ---------------------------------------------------------------------------------

[[nodiscard]] AX_VIDEO_FRAME_INFO_T frame_info(const Frame& frame) noexcept {
    AX_VIDEO_FRAME_INFO_T info = sdk::to_sdk_info(frame);
    if (info.enModId == AX_ID_MIN) {
        info.enModId = AX_ID_USER; // frames made by this process
    }
    return info;
}

// --- Module ---------------------------------------------------------------------------------

ModuleRegistry& venc_registry() {
    static ModuleRegistry registry;
    return registry;
}

/// Options the module was initialised with; guarded by the registry mutex.
std::optional<VencOptions>& active_options() {
    static std::optional<VencOptions> options;
    return options;
}

[[nodiscard]] AX_VENC_THREAD_SCHED_POLICY_E to_sdk(SchedulingPolicy p) noexcept {
    switch (p) {
    case SchedulingPolicy::other: return AX_VENC_SCHED_OTHER;
    case SchedulingPolicy::fifo: return AX_VENC_SCHED_FIFO;
    case SchedulingPolicy::round_robin: return AX_VENC_SCHED_RR;
    }
    return AX_VENC_SCHED_OTHER;
}

} // namespace

// --- Venc -----------------------------------------------------------------------------------

std::expected<Venc, std::string> Venc::acquire(const Sys& sys, const VencOptions& options) {
    const auto init = [&options]() -> std::int32_t {
        AX_VENC_MOD_ATTR_T attr{};
        attr.enVencType                     = AX_VENC_MULTI_ENCODER;
        attr.stModThdAttr.u32TotalThreadNum = options.threads;
        if (options.scheduling) {
            attr.stModThdAttr.bExplicitSched   = AX_TRUE;
            attr.stModThdAttr.enSchedPolicy    = to_sdk(options.scheduling->policy);
            attr.stModThdAttr.u32SchedPriority = options.scheduling->priority;
        }
        const AX_S32 status = AX_VENC_Init(&attr);
        if (status == 0) {
            active_options() = options;
        }
        return status;
    };
    auto use = acquire_module(
        venc_registry(), sys, "AX_VENC_Init", init,
        +[]() -> std::int32_t {
            active_options().reset();
            return AX_VENC_Deinit();
        },
        "AX_VENC_Deinit");
    if (!use) {
        return std::unexpected(std::move(use).error());
    }
    {
        const std::scoped_lock lock{venc_registry().mutex};
        if (active_options() != options) {
            return std::unexpected(std::string{"VENC is already initialised in this process with other options"});
        }
    }
    return Venc{sys, std::move(*use)};
}

std::expected<HardwareClock, std::string> Venc::hardware_clock() const {
    AX_VENC_MOD_PARAM_T param{};
    if (auto ok = check_status("AX_VENC_GetModParam", AX_VENC_GetModParam(AX_VENC_VIDEO_ENCODER, &param)); !ok) {
        return std::unexpected(std::move(ok).error());
    }
    const auto clock = enumerator(param.enVencHwClk,
                                  std::array{HardwareClock::mhz624, HardwareClock::mhz500, HardwareClock::mhz400});
    if (!clock) {
        return std::unexpected(std::format("SDK reported clock setting {}", static_cast<int>(param.enVencHwClk)));
    }
    return *clock;
}

std::expected<void, std::string> Venc::set_hardware_clock(HardwareClock clock) const {
    AX_VENC_MOD_PARAM_T param{};
    param.enVencHwClk = static_cast<AX_VENC_HW_CLK_E>(std::to_underlying(clock));
    return check_status("AX_VENC_SetModParam", AX_VENC_SetModParam(AX_VENC_VIDEO_ENCODER, &param));
}

std::expected<std::uint32_t, std::string> Venc::encode_jpeg_into(
    const Frame& src, PhysAddr out_phys, std::span<std::byte> out, Caching caching, const JpegParams& params,
    std::optional<Size> thumbnail) const {
    if (out.size() > std::numeric_limits<AX_U32>::max()) {
        return std::unexpected(std::string{"JPEG output buffer larger than 4 GiB"});
    }
    const AX_VIDEO_FRAME_T frame = sdk::to_sdk(src);
    AX_JPEG_ENCODE_ONCE_PARAMS_T p{};
    p.u32Width    = frame.u32Width;
    p.u32Height   = frame.u32Height;
    p.enImgFormat = frame.enImgFormat;
    std::ranges::copy(frame.u32PicStride, std::span{p.u32PicStride}.begin());
    std::ranges::copy(frame.u64PhyAddr, std::span{p.u64PhyAddr}.begin());
    std::ranges::copy(frame.u64VirAddr, std::span{p.u64VirAddr}.begin());
    p.s16CropX      = frame.s16CropX;
    p.s16CropY      = frame.s16CropY;
    p.s16CropWidth  = frame.s16CropWidth;
    p.s16CropHeight = frame.s16CropHeight;
    std::ranges::copy(frame.u32HeaderSize, std::span{p.u32HeaderSize}.begin());
    p.stCompressInfo = frame.stCompressInfo;
    p.ulPhyAddr      = std::to_underlying(out_phys);
    p.pu8Addr        = reinterpret_cast<AX_U8*>(out.data());
    p.u32Len         = static_cast<AX_U32>(out.size());
    p.enStrmBufType  = caching == Caching::cached ? AX_STREAM_BUF_CACHE : AX_STREAM_BUF_NON_CACHE;
    p.stJpegParam    = to_sdk(params);
    if (thumbnail) {
        p.bThumbEnable   = AX_TRUE;
        p.u32ThumbWidth  = thumbnail->width;
        p.u32ThumbHeight = thumbnail->height;
    }
    if (auto ok = check_status("AX_VENC_JpegEncodeOneFrame", AX_VENC_JpegEncodeOneFrame(&p)); !ok) {
        return std::unexpected(std::move(ok).error());
    }
    if (p.u32Len == 0 || p.u32Len > out.size()) {
        return std::unexpected(std::format("AX_VENC_JpegEncodeOneFrame reported {} bytes for a {}-byte buffer",
                                           p.u32Len, out.size()));
    }
    return p.u32Len;
}

template <Caching C>
std::expected<CmmBuffer<C>, std::string> Venc::encode_jpeg(
    const Frame& src, const CmmBuffer<C>& out, const JpegParams& params, std::optional<Size> thumbnail) const {
    CmmBuffer<C> target = out; // the SDK writes through the mapping
    auto length         = encode_jpeg_into(src, target.phys(), target.bytes(), C, params, thumbnail);
    if (!length) {
        return std::unexpected(std::move(length).error());
    }
    auto image = out.slice(0, *length);
    if (!image) {
        return std::unexpected(std::string{"encoded JPEG outside the output buffer"});
    }
    return *image;
}

template std::expected<CmmBuffer<Caching::uncached>, std::string> Venc::encode_jpeg(
    const Frame&, const CmmBuffer<Caching::uncached>&, const JpegParams&, std::optional<Size>) const;
template std::expected<CmmBuffer<Caching::cached>, std::string> Venc::encode_jpeg(
    const Frame&, const CmmBuffer<Caching::cached>&, const JpegParams&, std::optional<Size>) const;

std::expected<std::optional<std::vector<std::byte>>, std::string>
    Venc::jpeg_thumbnail(std::span<const std::byte> jpeg) const {
    if (jpeg.empty()) {
        return std::nullopt;
    }
    // The SDK ignores the capacity passed in *pThumbSize and writes the whole
    // thumbnail (measured on AX650); the thumbnail is a part of `jpeg`, so a
    // buffer of its size always suffices.
    std::vector<std::byte> thumb(jpeg.size());
    auto size           = static_cast<AX_U32>(thumb.size());
    const AX_S32 status = AX_VENC_JpegGetThumbnail(jpeg.data(), thumb.data(), &size);
    if (status != 0) {
        const auto error = static_cast<std::uint32_t>(status) & 0xFFU;
        if (error == AX_ERR_UNEXIST || error == AX_ERR_NOT_SUPPORT) {
            return std::nullopt;
        }
        return std::unexpected(call_failed("AX_VENC_JpegGetThumbnail", status));
    }
    if (size == 0) {
        return std::nullopt;
    }
    thumb.resize(std::min<std::size_t>(size, thumb.size()));
    return thumb;
}

// --- QpMap ------------------------------------------------------------------------------------

namespace {

[[nodiscard]] std::uint32_t ctb_size(Payload codec) noexcept { return codec == Payload::h265 ? 64U : 16U; }

[[nodiscard]] std::uint32_t align_up(std::uint32_t v, std::uint32_t a) noexcept { return (v + a - 1U) / a * a; }

[[nodiscard]] std::uint32_t unit_pixels(QpMapUnit unit) noexcept {
    switch (unit) {
    case QpMapUnit::px64: return 64;
    case QpMapUnit::px32: return 32;
    case QpMapUnit::px16: return 16;
    }
    return 64;
}

} // namespace

std::uint32_t QpMap::bytes_for(Payload codec, Size picture) noexcept {
    const std::uint32_t ctb = ctb_size(codec);
    return align_up(picture.width, ctb) * align_up(picture.height, ctb) / 64U;
}

std::expected<QpMap, std::string> QpMap::from_blocks(
    const Sys& sys, Payload codec, Size picture, QpMapUnit unit, QpKind kind, std::span<const std::int8_t> values) {
    std::vector<QpBlock> blocks;
    blocks.reserve(values.size());
    for (const std::int8_t v : values) {
        blocks.push_back({.qp = v});
    }
    return from_blocks(sys, codec, picture, unit, kind, blocks);
}

std::expected<QpMap, std::string> QpMap::from_blocks(
    const Sys& sys, Payload codec, Size picture, QpMapUnit unit, QpKind kind, std::span<const QpBlock> values) {
    if (codec != Payload::h264 && codec != Payload::h265) {
        return std::unexpected(std::string{"QP maps exist for H.264/H.265 only"});
    }
    const std::uint32_t unit_px    = unit_pixels(unit);
    const std::uint32_t ctb        = ctb_size(codec);
    const std::uint32_t padded_w   = align_up(picture.width, ctb);
    const std::uint32_t padded_h   = align_up(picture.height, ctb);
    const std::uint32_t columns    = (padded_w + unit_px - 1U) / unit_px;
    const std::uint32_t rows       = (padded_h + unit_px - 1U) / unit_px;
    if (values.size() != std::size_t{columns} * rows) {
        return std::unexpected(std::format("QP map needs {}x{} values, got {}", columns, rows, values.size()));
    }
    auto memory = UncachedBuffer::allocate(sys, bytes_for(codec, picture), "codec_qpmap");
    if (!memory) {
        return std::unexpected(std::move(memory).error());
    }
    const std::span<std::byte> bytes = memory->bytes();
    std::ranges::fill(bytes, std::byte{0});

    // One byte per 8x8 block; blocks are stored CTB by CTB, row-major inside
    // each CTB, CTBs in raster order (the layout of sample_qpmap.c).
    const std::uint32_t blocks_per_ctb = ctb / 8U;
    const std::uint32_t ctbs_per_row   = padded_w / ctb;
    for (std::uint32_t r = 0; r < rows; ++r) {
        for (std::uint32_t c = 0; c < columns; ++c) {
            const QpBlock block  = values[std::size_t{r} * columns + c];
            const std::int32_t v = block.qp;
            std::uint8_t code    = 0;
            if (kind == QpKind::absolute) {
                code = static_cast<std::uint8_t>(((std::clamp(v, 0, 51) & 0x3F) << 1) | 1);
            } else {
                code = static_cast<std::uint8_t>(((-std::clamp(v, -31, 32)) & 0x3F) << 1);
            }
            if (block.mark == BlockMark::marked) {
                code = static_cast<std::uint8_t>(code | 0x80U); // sample_qpmap.c: flag << 7
            }
            // Every 8x8 block covered by this unit.
            for (std::uint32_t by = r * unit_px / 8U; by < (r + 1U) * unit_px / 8U && by * 8U < padded_h; ++by) {
                for (std::uint32_t bx = c * unit_px / 8U; bx < (c + 1U) * unit_px / 8U && bx * 8U < padded_w; ++bx) {
                    const std::uint32_t ctb_index = (by / blocks_per_ctb) * ctbs_per_row + bx / blocks_per_ctb;
                    const std::uint32_t inside    = (by % blocks_per_ctb) * blocks_per_ctb + bx % blocks_per_ctb;
                    bytes[std::size_t{ctb_index} * blocks_per_ctb * blocks_per_ctb + inside] = std::byte{code};
                }
            }
        }
    }
    return QpMap{memory->phys(), bytes, std::make_shared<const UncachedBuffer>(*memory)};
}

// --- Channel ---------------------------------------------------------------------------------

namespace {

/// A frame the encoder may still read, and the QP map sent with it.
struct InFlight {
    std::uint64_t sequence;
    Frame frame;
    std::optional<QpMap> qp_map;
};

} // namespace

struct Channel::State {
    State(const Venc& venc, VENC_CHN id, Payload payload) noexcept : venc{venc}, id{id}, payload{payload} {}
    State(const State&)            = delete;
    State& operator=(const State&) = delete;

    ~State() {
        if (const AX_S32 s = AX_VENC_DestroyChn(id); s != 0) {
            report_teardown_failure("AX_VENC_DestroyChn", s);
        }
        // `in_flight` is released after the channel is gone.
    }

    /// The packet for frame `sequence` is out: it and everything queued
    /// before it are no longer read.
    void retire_through(std::uint64_t sequence) const {
        const std::scoped_lock lock{mutex};
        const auto it = std::ranges::find(in_flight, sequence, &InFlight::sequence);
        if (it != in_flight.end()) {
            in_flight.erase(in_flight.begin(), std::next(it));
        }
    }

    void retire_all() const {
        const std::scoped_lock lock{mutex};
        in_flight.clear();
    }

    Venc venc;
    VENC_CHN id;
    Payload payload;
    mutable std::mutex mutex;
    mutable std::deque<InFlight> in_flight;
    mutable std::weak_ptr<const Encoding::State> encoding;
};

struct Encoding::State {
    explicit State(std::shared_ptr<const Channel::State> channel) noexcept : channel{std::move(channel)} {}
    State(const State&)            = delete;
    State& operator=(const State&) = delete;

    ~State() {
        if (const AX_S32 s = AX_VENC_StopRecvFrame(channel->id); s != 0) {
            report_teardown_failure("AX_VENC_StopRecvFrame", s);
        }
    }

    std::shared_ptr<const Channel::State> channel;
};

namespace {

/// A packet lent by a channel; returned with its last copy.
struct StreamLease {
    StreamLease(std::shared_ptr<const void> keep, VENC_CHN id, const AX_VENC_STREAM_T& stream) noexcept
        : keep{std::move(keep)}, id{id}, stream{stream} {}
    StreamLease(const StreamLease&)            = delete;
    StreamLease& operator=(const StreamLease&) = delete;

    ~StreamLease() {
        if (const AX_S32 s = AX_VENC_ReleaseStream(id, &stream); s != 0) {
            report_teardown_failure("AX_VENC_ReleaseStream", s);
        }
    }

    std::shared_ptr<const void> keep; // the channel
    VENC_CHN id;
    AX_VENC_STREAM_T stream;
};

} // namespace

Payload Channel::payload() const noexcept { return state_->payload; }

ModuleChannel Channel::endpoint() const noexcept {
    const bool jpeg = state_->payload == Payload::jpeg || state_->payload == Payload::mjpeg;
    return {.module = jpeg ? Module::jenc : Module::venc, .group = 0, .channel = static_cast<std::uint16_t>(id_)};
}

std::expected<Encoding, std::string> Channel::start() const {
    const std::scoped_lock lock{state_->mutex};
    if (auto live = state_->encoding.lock()) {
        return Encoding{std::move(live)};
    }
    const AX_VENC_RECV_PIC_PARAM_T param{-1};
    if (auto ok = check_status("AX_VENC_StartRecvFrame", AX_VENC_StartRecvFrame(id_, &param)); !ok) {
        return std::unexpected(std::move(ok).error());
    }
    auto encoding          = std::make_shared<const Encoding::State>(state_);
    state_->encoding       = encoding;
    return Encoding{std::move(encoding)};
}

std::expected<std::optional<Stream>, std::string> Channel::receive(Timeout timeout) const {
    AX_VENC_STREAM_T raw{};
    const AX_S32 status = AX_VENC_GetStream(id_, &raw, timeout.sdk_milliseconds());
    if (status != 0 && empty_or_timeout(status)) {
        return std::nullopt;
    }
    if (auto ok = check_status("AX_VENC_GetStream", status); !ok) {
        return std::unexpected(std::move(ok).error());
    }
    auto lease          = std::make_shared<const StreamLease>(state_, id_, raw);
    const auto& pack    = lease->stream.stPack;
    const auto payload  = payload_from_sdk(pack.enType);
    if (!payload || pack.enCodingType < AX_VENC_INTRA_FRAME || pack.enCodingType > AX_VENC_NOTCODED_FRAME ||
        pack.u32NaluNum > VENC_MAX_NALU_NUM || (pack.u32Len != 0 && pack.pu8Addr == nullptr)) {
        return std::unexpected(std::format("AX_VENC_GetStream returned a malformed packet (type {}, coding {}, {} NALUs)",
                                           static_cast<int>(pack.enType), static_cast<int>(pack.enCodingType),
                                           pack.u32NaluNum));
    }
    Stream stream{lease};
#pragma clang unsafe_buffer_usage begin
    stream.bytes_ = std::span{reinterpret_cast<const std::byte*>(pack.pu8Addr), pack.u32Len};
#pragma clang unsafe_buffer_usage end
    stream.phys_         = PhysAddr{pack.ulPhyAddr};
    stream.payload_      = *payload;
    stream.picture_type_ = static_cast<PictureType>(pack.enCodingType);
    stream.pts_          = PtsClock::time_point{PtsClock::duration{static_cast<PtsClock::rep>(pack.u64PTS)}};
    stream.sequence_     = pack.u64SeqNum;
    stream.user_data_    = pack.u64UserData;
    stream.temporal_id_  = pack.u32TemporalID;
    const std::span nalus = std::span{pack.stNaluInfo}.first(pack.u32NaluNum);
    stream.nalus_.reserve(nalus.size());
    for (const AX_VENC_NALU_INFO_T& n : nalus) {
        if (std::uint64_t{n.u32NaluOffset} + n.u32NaluLength > pack.u32Len) {
            return std::unexpected(std::string{"AX_VENC_GetStream returned a NALU outside its packet"});
        }
        stream.nalus_.push_back(
            {static_cast<std::uint32_t>(n.unNaluType.enH264EType), n.u32NaluOffset, n.u32NaluLength});
    }
    state_->retire_through(pack.u64SeqNum);
    return stream;
}

std::expected<void, std::string> Channel::reset() const {
    if (auto ok = check_status("AX_VENC_ResetChn", AX_VENC_ResetChn(id_)); !ok) {
        return ok;
    }
    state_->retire_all();
    return {};
}

std::expected<ChannelStatus, std::string> Channel::status() const {
    AX_VENC_CHN_STATUS_T s{};
    return check_status("AX_VENC_QueryStatus", AX_VENC_QueryStatus(id_, &s)).transform([&s] {
        return ChannelStatus{s.u32LeftPics, s.u32LeftStreamBytes, s.u32LeftStreamFrames};
    });
}

std::expected<StreamBufferInfo, std::string> Channel::stream_buffer() const {
    AX_VENC_STREAM_BUF_INFO_T info{};
    return check_status("AX_VENC_GetStreamBufInfo", AX_VENC_GetStreamBufInfo(id_, &info)).transform([&info] {
        return StreamBufferInfo{.phys = PhysAddr{info.u64PhyAddr}, .free_bytes = info.u32BufSize};
    });
}

std::expected<void, std::string> Channel::set_user_data(std::optional<std::span<const std::byte>> data) const {
    AX_VENC_USR_DATA_T d{};
    // The SDK's field is not const. Disabling also needs a non-null buffer
    // of non-zero size (NULL_PTR otherwise, measured on AX650).
    std::vector<AX_U8> copy(1);
    d.pu8UsrData  = copy.data();
    d.u32DataSize = 1;
    if (data) {
        const std::size_t limit = state_->payload == Payload::jpeg || state_->payload == Payload::mjpeg
                                      ? MAX_JENC_USER_DATA_SIZE
                                      : MAX_VENC_USER_DATA_SIZE;
        if (data->empty() || data->size() > limit) {
            return std::unexpected(std::format("user data of {} bytes (allowed: 1..{})", data->size(), limit));
        }
        copy.resize(data->size());
        std::ranges::transform(*data, copy.begin(), [](std::byte b) { return std::to_integer<AX_U8>(b); });
        d.bEnable     = AX_TRUE;
        d.pu8UsrData  = copy.data();
        d.u32DataSize = static_cast<AX_U32>(copy.size());
    }
    return check_status("AX_VENC_SetUsrData", AX_VENC_SetUsrData(id_, &d));
}

std::expected<std::optional<std::vector<std::byte>>, std::string> Channel::user_data() const {
    std::vector<AX_U8> buffer(MAX_JENC_USER_DATA_SIZE);
    AX_VENC_USR_DATA_T d{};
    d.pu8UsrData  = buffer.data();
    d.u32DataSize = static_cast<AX_U32>(buffer.size());
    if (auto ok = check_status("AX_VENC_GetUsrData", AX_VENC_GetUsrData(id_, &d)); !ok) {
        return std::unexpected(std::move(ok).error());
    }
    if (d.bEnable != AX_TRUE) {
        return std::nullopt;
    }
    const std::size_t n = std::min<std::size_t>(d.u32DataSize, buffer.size());
    std::vector<std::byte> out(n);
    std::ranges::transform(std::span{buffer}.first(n), out.begin(), [](AX_U8 b) { return std::byte{b}; });
    return out;
}

std::expected<void, std::string> Channel::set_slice_split(std::optional<std::uint32_t> rows) const {
    AX_VENC_SLICE_SPLIT_T s{};
    if (rows) {
        s.bSplit        = AX_TRUE;
        s.u32LcuLineNum = *rows;
    }
    return check_status("AX_VENC_SetSliceSplit", AX_VENC_SetSliceSplit(id_, &s));
}

std::expected<std::optional<std::uint32_t>, std::string> Channel::slice_split() const {
    AX_VENC_SLICE_SPLIT_T s{};
    if (auto ok = check_status("AX_VENC_GetSliceSplit", AX_VENC_GetSliceSplit(id_, &s)); !ok) {
        return std::unexpected(std::move(ok).error());
    }
    if (s.bSplit != AX_TRUE) {
        return std::nullopt;
    }
    return s.u32LcuLineNum;
}

// --- Encoding --------------------------------------------------------------------------------

std::expected<Delivery, std::string> Encoding::send(const Frame& frame, Timeout timeout) const {
    const Channel::State& channel = *state_->channel;
    const AX_VIDEO_FRAME_INFO_T info = frame_info(frame);
    const std::scoped_lock lock{channel.mutex};
    const AX_S32 status = AX_VENC_SendFrame(channel.id, &info, timeout.sdk_milliseconds());
    if (status != 0 && full_or_timeout(status)) {
        return Delivery::queue_full;
    }
    if (auto ok = check_status("AX_VENC_SendFrame", status); !ok) {
        return std::unexpected(std::move(ok).error());
    }
    channel.in_flight.push_back({frame.meta().sequence, frame, std::nullopt});
    return Delivery::accepted;
}

std::expected<Delivery, std::string>
    Encoding::send(const Frame& frame, const FrameControl& control, Timeout timeout) const {
    const Channel::State& channel = *state_->channel;
    AX_USER_FRAME_INFO_T info{};
    info.stUserFrame                = frame_info(frame);
    info.stUserRcInfo.enFrameType   = AX_FRAME_TYPE_AUTO;
    info.stUserRcInfo.u32BlkStartQp = control.block_start_qp;
    if (control.qp_map) {
        info.stUserRcInfo.bQpMapValid        = AX_TRUE;
        info.stUserRcInfo.u64QpMapPhyAddr    = std::to_underlying(control.qp_map->phys());
        info.stUserRcInfo.pQpMapVirAddr      = reinterpret_cast<AX_S8*>(control.qp_map->bytes_.data()); // as the sample fills it
        info.stUserRcInfo.u32RoiMapDeltaSize = static_cast<AX_U32>(control.qp_map->size());
    }
    if (control.exif) {
        auto exif = to_sdk(*control.exif);
        if (!exif) {
            return std::unexpected(std::move(exif).error());
        }
        info.stUserExifInfo = *exif;
    }
    const std::scoped_lock lock{channel.mutex};
    const AX_S32 status = AX_VENC_SendFrameEx(channel.id, &info, timeout.sdk_milliseconds());
    if (status != 0 && full_or_timeout(status)) {
        return Delivery::queue_full;
    }
    if (auto ok = check_status("AX_VENC_SendFrameEx", status); !ok) {
        return std::unexpected(std::move(ok).error());
    }
    channel.in_flight.push_back({frame.meta().sequence, frame, control.qp_map});
    return Delivery::accepted;
}

// --- VideoChannel ---------------------------------------------------------------------------

namespace {

[[nodiscard]] std::expected<VENC_CHN, std::string>
    create_channel(const AX_VENC_CHN_ATTR_T& attr, std::optional<VENC_CHN> requested_id = std::nullopt) {
    VENC_CHN id         = requested_id.value_or(-1);
    const AX_S32 status = requested_id ? AX_VENC_CreateChn(id, &attr) : AX_VENC_CreateChnEx(&id, &attr);
    if (auto ok = check_status(requested_id ? "AX_VENC_CreateChn" : "AX_VENC_CreateChnEx", status); !ok) {
        return std::unexpected(std::move(ok).error());
    }
    return id;
}

[[nodiscard]] std::expected<AX_VENC_CHN_ATTR_T, std::string> channel_attr(VENC_CHN id) {
    AX_VENC_CHN_ATTR_T attr{};
    return check_status("AX_VENC_GetChnAttr", AX_VENC_GetChnAttr(id, &attr)).transform([&attr] { return attr; });
}

} // namespace

std::expected<VideoChannel, std::string> VideoChannel::create(const Venc& venc, const VideoChannelConfig& config) {
    const AX_VENC_CHN_ATTR_T attr = to_sdk(config);
    auto id                       = create_channel(attr);
    if (!id) {
        return std::unexpected(std::move(id).error());
    }
    return VideoChannel{std::make_shared<const State>(venc, *id, config.codec.payload()), *id};
}

std::expected<VideoChannel, std::string>
    VideoChannel::create_at(const Venc& venc, std::int32_t requested_id, const VideoChannelConfig& config) {
    const AX_VENC_CHN_ATTR_T attr = to_sdk(config);
    auto id                       = create_channel(attr, requested_id);
    if (!id) {
        return std::unexpected(std::move(id).error());
    }
    return VideoChannel{std::make_shared<const State>(venc, *id, config.codec.payload()), *id};
}

std::expected<VideoChannelConfig, std::string> VideoChannel::config() const {
    return channel_attr(id_).and_then(video_config_from_sdk);
}

std::expected<void, std::string> VideoChannel::set_config(const VideoChannelConfig& config) const {
    if (config.codec.payload() != state_->payload) {
        return std::unexpected(std::string{"a channel's codec cannot change"});
    }
    const AX_VENC_CHN_ATTR_T attr = to_sdk(config);
    return check_status("AX_VENC_SetChnAttr", AX_VENC_SetChnAttr(id_, &attr));
}

std::expected<VideoRateParams, std::string> VideoChannel::rate_params() const {
    AX_VENC_RC_PARAM_T p{};
    if (auto ok = check_status("AX_VENC_GetRcParam", AX_VENC_GetRcParam(id_, &p)); !ok) {
        return std::unexpected(std::move(ok).error());
    }
    auto rate = video_rc_from_sdk(p);
    if (!rate) {
        return std::unexpected(std::move(rate).error());
    }
    const auto& scene = p.stSceneChangeDetect;
    return VideoRateParams{
        .rate           = *rate,
        .frame_rate     = from_sdk(p.stFrameRate),
        .first_frame_qp = start_qp_from_sdk(p.s32FirstFrameStartQp),
        .row_qp_delta   = p.u32RowQpDelta,
        .scene_change   = scene.bDetectSceneChange != AX_TRUE        ? SceneChange::ignored
                          : scene.bAdaptiveInsertIDRFrame == AX_TRUE ? SceneChange::detected_with_idr
                                                                     : SceneChange::detected,
    };
}

std::expected<void, std::string> VideoChannel::set_rate_params(const VideoRateParams& params) const {
    AX_VENC_RC_PARAM_T p{};
    fill_video_rc(p, state_->payload, params.rate);
    p.stFrameRate          = to_sdk(params.frame_rate);
    p.s32FirstFrameStartQp = start_qp_to_sdk(params.first_frame_qp);
    p.u32RowQpDelta        = params.row_qp_delta;
    p.stSceneChangeDetect.bDetectSceneChange      = ax_bool(params.scene_change != SceneChange::ignored);
    p.stSceneChangeDetect.bAdaptiveInsertIDRFrame = ax_bool(params.scene_change == SceneChange::detected_with_idr);
    return check_status("AX_VENC_SetRcParam", AX_VENC_SetRcParam(id_, &p));
}

std::expected<std::optional<Roi>, std::string> VideoChannel::roi(RoiSlot slot) const {
    AX_VENC_ROI_ATTR_T r{};
    if (auto ok = check_status("AX_VENC_GetRoiAttr", AX_VENC_GetRoiAttr(id_, std::to_underlying(slot), &r)); !ok) {
        return std::unexpected(std::move(ok).error());
    }
    if (r.bEnable != AX_TRUE) {
        return std::nullopt;
    }
    const RoiQp qp = r.bAbsQp == AX_TRUE ? RoiQp::absolute(static_cast<std::uint8_t>(r.s32RoiQp))
                                         : RoiQp::relative(static_cast<std::int8_t>(r.s32RoiQp));
    return Roi{from_sdk(r.stRoiArea), qp};
}

std::expected<void, std::string> VideoChannel::set_roi(RoiSlot slot, std::optional<Roi> roi) const {
    AX_VENC_ROI_ATTR_T r{};
    r.u32Index = std::to_underlying(slot);
    if (roi) {
        r.bEnable   = AX_TRUE;
        r.bAbsQp    = ax_bool(roi->qp.kind() == RoiQp::Kind::absolute);
        r.s32RoiQp  = roi->qp.value();
        r.stRoiArea = to_sdk(roi->area);
    } else {
        // A disabled slot keeps whatever region the SDK last validated.
        AX_VENC_ROI_ATTR_T current{};
        if (AX_VENC_GetRoiAttr(id_, r.u32Index, &current) == 0) {
            r.stRoiArea = current.stRoiArea;
            r.s32RoiQp  = current.s32RoiQp;
            r.bAbsQp    = current.bAbsQp;
        }
    }
    return check_status("AX_VENC_SetRoiAttr", AX_VENC_SetRoiAttr(id_, &r));
}

std::expected<Vui, std::string> VideoChannel::vui() const {
    AX_VENC_VUI_PARAM_T v{};
    return check_status("AX_VENC_GetVuiParam", AX_VENC_GetVuiParam(id_, &v)).transform([&v] { return from_sdk(v); });
}

std::expected<void, std::string> VideoChannel::set_vui(const Vui& vui) const {
    const AX_VENC_VUI_PARAM_T v = to_sdk(vui);
    return check_status("AX_VENC_SetVuiParam", AX_VENC_SetVuiParam(id_, &v));
}

std::expected<std::optional<RateJam>, std::string> VideoChannel::rate_jam() const {
    AX_VENC_RATE_JAM_CFG_T c{};
    if (auto ok = check_status("AX_VENC_GetRateJamStrategy", AX_VENC_GetRateJamStrategy(id_, &c)); !ok) {
        return std::unexpected(std::move(ok).error());
    }
    if (c.bDropFrmEn != AX_TRUE) {
        return std::nullopt;
    }
    return RateJam{c.u32DropFrmThrBps, c.enDropFrmMode == AX_VENC_DROPFRM_PSKIP ? DropMode::p_skip : DropMode::drop,
                   c.u32EncFrmGaps};
}

std::expected<void, std::string> VideoChannel::set_rate_jam(std::optional<RateJam> jam) const {
    AX_VENC_RATE_JAM_CFG_T c{};
    if (auto ok = check_status("AX_VENC_GetRateJamStrategy", AX_VENC_GetRateJamStrategy(id_, &c)); !ok) {
        return ok;
    }
    c.bDropFrmEn = ax_bool(jam.has_value());
    if (jam) {
        c.u32DropFrmThrBps = jam->threshold_bps;
        c.enDropFrmMode    = static_cast<AX_VENC_DROPFRAME_MODE_E>(std::to_underlying(jam->mode));
        c.u32EncFrmGaps    = jam->gaps;
    }
    return check_status("AX_VENC_SetRateJamStrategy", AX_VENC_SetRateJamStrategy(id_, &c));
}

std::expected<std::optional<SuperFrame>, std::string> VideoChannel::super_frame() const {
    AX_VENC_SUPERFRAME_CFG_T c{};
    if (auto ok = check_status("AX_VENC_GetSuperFrameStrategy", AX_VENC_GetSuperFrameStrategy(id_, &c)); !ok) {
        return std::unexpected(std::move(ok).error());
    }
    if (c.bStrategyEn != AX_TRUE) {
        return std::nullopt;
    }
    return SuperFrame{c.u32SuperIFrmBitsThr, c.u32SuperPFrmBitsThr, c.u32SuperBFrmBitsThr,
                      c.enRcPriority == AX_VENC_RC_PRIORITY_BITRATE_FIRST ? RcPriority::bit_rate
                                                                         : RcPriority::frame_bits};
}

std::expected<void, std::string> VideoChannel::set_super_frame(std::optional<SuperFrame> strategy) const {
    AX_VENC_SUPERFRAME_CFG_T c{};
    if (auto ok = check_status("AX_VENC_GetSuperFrameStrategy", AX_VENC_GetSuperFrameStrategy(id_, &c)); !ok) {
        return ok;
    }
    c.bStrategyEn = ax_bool(strategy.has_value());
    if (strategy) {
        c.u32SuperIFrmBitsThr = strategy->intra_bits;
        c.u32SuperPFrmBitsThr = strategy->predicted_bits;
        c.u32SuperBFrmBitsThr = strategy->bidirectional_bits;
        c.enRcPriority        = static_cast<AX_VENC_RC_PRIORITY_E>(std::to_underlying(strategy->priority));
    }
    return check_status("AX_VENC_SetSuperFrameStrategy", AX_VENC_SetSuperFrameStrategy(id_, &c));
}

std::expected<std::optional<IntraRefresh>, std::string> VideoChannel::intra_refresh() const {
    AX_VENC_INTRA_REFRESH_T c{};
    if (auto ok = check_status("AX_VENC_GetIntraRefresh", AX_VENC_GetIntraRefresh(id_, &c)); !ok) {
        return std::unexpected(std::move(ok).error());
    }
    if (c.bRefresh != AX_TRUE) {
        return std::nullopt;
    }
    return IntraRefresh{c.u32RefreshNum, c.u32ReqIQp,
                        c.enIntraRefreshMode == AX_VENC_INTRA_REFRESH_COLUMN ? RefreshDirection::columns
                                                                            : RefreshDirection::rows};
}

std::expected<void, std::string> VideoChannel::set_intra_refresh(std::optional<IntraRefresh> refresh) const {
    AX_VENC_INTRA_REFRESH_T c{};
    if (auto ok = check_status("AX_VENC_GetIntraRefresh", AX_VENC_GetIntraRefresh(id_, &c)); !ok) {
        return ok;
    }
    c.bRefresh = ax_bool(refresh.has_value());
    if (refresh) {
        c.u32RefreshNum      = refresh->frames;
        c.u32ReqIQp          = refresh->intra_qp;
        c.enIntraRefreshMode = static_cast<AX_VENC_INTRA_REFRESH_MODE_E>(std::to_underlying(refresh->direction));
    }
    return check_status("AX_VENC_SetIntraRefresh", AX_VENC_SetIntraRefresh(id_, &c));
}

std::expected<void, std::string> VideoChannel::request_idr(IdrTiming timing) const {
    return check_status("AX_VENC_RequestIDR", AX_VENC_RequestIDR(id_, ax_bool(timing == IdrTiming::instant)));
}

// --- JpegChannel ------------------------------------------------------------------------------

std::expected<JpegChannel, std::string> JpegChannel::create(const Venc& venc, const JpegChannelConfig& config) {
    const AX_VENC_CHN_ATTR_T attr = to_sdk(config);
    auto id                       = create_channel(attr);
    if (!id) {
        return std::unexpected(std::move(id).error());
    }
    return JpegChannel{std::make_shared<const State>(venc, *id, config.mode.payload()), *id};
}

std::expected<JpegChannel, std::string>
    JpegChannel::create_at(const Venc& venc, std::int32_t requested_id, const JpegChannelConfig& config) {
    const AX_VENC_CHN_ATTR_T attr = to_sdk(config);
    auto id                       = create_channel(attr, requested_id);
    if (!id) {
        return std::unexpected(std::move(id).error());
    }
    return JpegChannel{std::make_shared<const State>(venc, *id, config.mode.payload()), *id};
}

std::expected<JpegChannelConfig, std::string> JpegChannel::config() const {
    return channel_attr(id_).and_then(jpeg_config_from_sdk);
}

std::expected<void, std::string> JpegChannel::set_config(const JpegChannelConfig& config) const {
    if (config.mode.payload() != state_->payload) {
        return std::unexpected(std::string{"a channel's codec cannot change"});
    }
    const AX_VENC_CHN_ATTR_T attr = to_sdk(config);
    return check_status("AX_VENC_SetChnAttr", AX_VENC_SetChnAttr(id_, &attr));
}

std::expected<JpegParams, std::string> JpegChannel::jpeg_params() const {
    AX_VENC_JPEG_PARAM_T p{};
    return check_status("AX_VENC_GetJpegParam", AX_VENC_GetJpegParam(id_, &p)).transform([&p] { return from_sdk(p); });
}

std::expected<void, std::string> JpegChannel::set_jpeg_params(const JpegParams& params) const {
    const AX_VENC_JPEG_PARAM_T p = to_sdk(params);
    return check_status("AX_VENC_SetJpegParam", AX_VENC_SetJpegParam(id_, &p));
}

std::expected<MjpegRateParams, std::string> JpegChannel::rate_params() const {
    AX_VENC_RC_PARAM_T p{};
    if (auto ok = check_status("AX_VENC_GetRcParam", AX_VENC_GetRcParam(id_, &p)); !ok) {
        return std::unexpected(std::move(ok).error());
    }
    return mjpeg_rc_from_sdk(p).transform(
        [&p](MjpegRateControl rate) { return MjpegRateParams{rate, from_sdk(p.stFrameRate)}; });
}

std::expected<void, std::string> JpegChannel::set_rate_params(const MjpegRateParams& params) const {
    AX_VENC_RC_PARAM_T p{};
    fill_mjpeg_rc(p, params.rate);
    p.stFrameRate          = to_sdk(params.frame_rate);
    p.s32FirstFrameStartQp = -1;
    return check_status("AX_VENC_SetRcParam", AX_VENC_SetRcParam(id_, &p));
}

// --- Select groups --------------------------------------------------------------------------

namespace {

std::mutex& select_mutex() {
    static std::mutex m;
    return m;
}

std::array<bool, SelectGroup::max_groups>& select_taken() {
    static std::array<bool, SelectGroup::max_groups> taken{};
    return taken;
}

} // namespace

struct SelectGroup::State {
    State(const Venc& venc, std::uint8_t id) noexcept : venc{venc}, id{id} {}
    State(const State&)            = delete;
    State& operator=(const State&) = delete;

    ~State() {
        if (const AX_S32 s = AX_VENC_SelectClearGrp(id); s != 0) {
            report_teardown_failure("AX_VENC_SelectClearGrp", s);
        }
        const std::scoped_lock lock{select_mutex()};
        select_taken().at(id) = false;
    }

    Venc venc;
    std::uint8_t id;
};

namespace {

struct Member {
    Member(std::shared_ptr<const void> group, std::shared_ptr<const void> channel, std::uint8_t group_id,
           VENC_CHN channel_id) noexcept
        : group{std::move(group)}, channel{std::move(channel)}, group_id{group_id}, channel_id{channel_id} {}
    Member(const Member&)            = delete;
    Member& operator=(const Member&) = delete;

    ~Member() {
        if (const AX_S32 s = AX_VENC_SelectGrpDeleteChn(group_id, channel_id); s != 0) {
            report_teardown_failure("AX_VENC_SelectGrpDeleteChn", s);
        }
    }

    std::shared_ptr<const void> group;
    std::shared_ptr<const void> channel;
    std::uint8_t group_id;
    VENC_CHN channel_id;
};

} // namespace

std::expected<SelectGroup, std::string> SelectGroup::create(const Venc& venc, std::uint8_t id) {
    if (id >= max_groups) {
        return std::unexpected(std::format("select group {} (allowed: 0..{})", id, max_groups - 1));
    }
    {
        const std::scoped_lock lock{select_mutex()};
        if (select_taken().at(id)) {
            return std::unexpected(std::format("select group {} is already in use in this process", id));
        }
        if (auto ok = check_status("AX_VENC_SelectClearGrp", AX_VENC_SelectClearGrp(id)); !ok) {
            return std::unexpected(std::move(ok).error());
        }
        select_taken().at(id) = true;
    }
    return SelectGroup{std::make_shared<const State>(venc, id), id};
}

std::expected<SelectMembership, std::string> SelectGroup::add(const Channel& channel) const {
    if (auto ok = check_status("AX_VENC_SelectGrpAddChn", AX_VENC_SelectGrpAddChn(id_, channel.id_)); !ok) {
        return std::unexpected(std::move(ok).error());
    }
    return SelectMembership{std::make_shared<const Member>(state_, channel.state_, id_, channel.id_)};
}

std::expected<std::vector<std::int32_t>, std::string> SelectGroup::members() const {
    AX_VENC_SELECT_GRP_PARAM_T p{};
    if (auto ok = check_status("AX_VENC_SelectGrpQuery", AX_VENC_SelectGrpQuery(id_, &p)); !ok) {
        return std::unexpected(std::move(ok).error());
    }
    const std::span ids = std::span{p.u16ChnInGrp}.first(std::min<std::size_t>(p.u16TotalChnNum, MAX_VENC_CHN_NUM));
    return std::vector<std::int32_t>(ids.begin(), ids.end());
}

std::expected<std::optional<std::vector<ReadyChannel>>, std::string> SelectGroup::wait(Timeout timeout) const {
    AX_CHN_STREAM_STATUS_T s{};
    const AX_S32 status = AX_VENC_SelectGrp(id_, &s, timeout.sdk_milliseconds());
    if (status != 0 && empty_or_timeout(status)) {
        return std::nullopt;
    }
    if (auto ok = check_status("AX_VENC_SelectGrp", status); !ok) {
        return std::unexpected(std::move(ok).error());
    }
    const std::size_t n  = std::min<std::size_t>(s.u32TotalChnNum, MAX_VENC_CHN_NUM);
    const std::span ids  = std::span{s.au32ChnIndex}.first(n);
    const std::span type = std::span{s.aenChnCodecType};
    std::vector<ReadyChannel> ready;
    for (std::size_t i = 0; i < n; ++i) {
        // The SDK indexes the codec array by channel id (sample_select_channel.c).
        const AX_U32 id    = ids[i];
        const auto payload = id < type.size() ? payload_from_sdk(type[id]) : std::nullopt;
        if (!payload) {
            return std::unexpected(std::format("AX_VENC_SelectGrp reported channel {} with an unknown codec", id));
        }
        ready.push_back({static_cast<std::int32_t>(id), *payload});
    }
    if (ready.empty()) {
        return std::nullopt;
    }
    return ready;
}

} // namespace axera::venc
