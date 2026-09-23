#pragma once

#include <axera/frame/frame.hpp>
#include <axera/sys/timeout.hpp>

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <variant>

namespace axera::venc {

// --- Codecs ----------------------------------------------------------------------

/// Enumerator values are the SDK's (`AX_VENC_PROFILE_E` / `AX_VENC_LEVEL_E`).
enum class H264Profile : std::uint8_t { baseline = 9, main = 10, high = 11, high10 = 12 };
enum class H265Profile : std::uint8_t { main = 0, main_still_picture = 1, main10 = 2, main_rext = 3 };

enum class H264Level : std::uint8_t {
    l1   = 10,
    l1b  = 99,
    l1_1 = 11,
    l1_2 = 12,
    l1_3 = 13,
    l2   = 20,
    l2_1 = 21,
    l2_2 = 22,
    l3   = 30,
    l3_1 = 31,
    l3_2 = 32,
    l4   = 40,
    l4_1 = 41,
    l4_2 = 42,
    l5   = 50,
    l5_1 = 51,
    l5_2 = 52,
    l6   = 60,
    l6_1 = 61,
    l6_2 = 62,
};

enum class H265Level : std::uint8_t {
    l1   = 30,
    l2   = 60,
    l2_1 = 63,
    l3   = 90,
    l3_1 = 93,
    l4   = 120,
    l4_1 = 123,
    l5   = 150,
    l5_1 = 153,
    l5_2 = 156,
    l6   = 180,
    l6_1 = 183,
    l6_2 = 186,
};

enum class H265Tier : std::uint8_t { main, high };

/// What an encoded stream carries (`AX_PAYLOAD_TYPE_E`, the codec subset).
enum class Payload : std::uint8_t { h264, h265, jpeg, mjpeg };

/// H.264 or H.265, with the profile and level the stream declares.
class VideoCodec {
public:
    struct H264 {
        H264Profile profile;
        H264Level level;
        friend constexpr bool operator==(H264, H264) = default;
    };
    struct H265 {
        H265Profile profile;
        H265Level level;
        H265Tier tier;
        friend constexpr bool operator==(H265, H265) = default;
    };

    [[nodiscard]] static constexpr VideoCodec h264(H264Profile profile = H264Profile::high,
                                                   H264Level level     = H264Level::l5_1) noexcept {
        return VideoCodec{H264{profile, level}};
    }
    [[nodiscard]] static constexpr VideoCodec h265(H265Profile profile = H265Profile::main,
                                                   H265Level level     = H265Level::l5_1,
                                                   H265Tier tier       = H265Tier::main) noexcept {
        return VideoCodec{H265{profile, level, tier}};
    }

    [[nodiscard]] constexpr Payload payload() const noexcept {
        return std::holds_alternative<H264>(codec_) ? Payload::h264 : Payload::h265;
    }
    [[nodiscard]] constexpr std::optional<H264> as_h264() const noexcept {
        if (const auto* c = std::get_if<H264>(&codec_)) {
            return *c;
        }
        return std::nullopt;
    }
    [[nodiscard]] constexpr std::optional<H265> as_h265() const noexcept {
        if (const auto* c = std::get_if<H265>(&codec_)) {
            return *c;
        }
        return std::nullopt;
    }

    friend constexpr bool operator==(const VideoCodec&, const VideoCodec&) = default;

private:
    explicit constexpr VideoCodec(std::variant<H264, H265> codec) noexcept : codec_{codec} {}
    std::variant<H264, H265> codec_;
};

// --- Rate control -------------------------------------------------------------------

/// Frame-rate conversion done by the encoder (`AX_FRAME_RATE_CTRL_T`), frames per second.
struct FrameRate {
    float source;
    float target;
    friend constexpr bool operator==(FrameRate, FrameRate) = default;
};

/// An inclusive QP interval, [0, 51].
struct QpRange {
    std::uint8_t min;
    std::uint8_t max;
    friend constexpr bool operator==(QpRange, QpRange) = default;
};

/// QP bounds for P/B frames and for I frames.
struct QpLimits {
    QpRange frames = {10, 51};
    QpRange intra  = {10, 51};
    friend constexpr bool operator==(QpLimits, QpLimits) = default;
};

/// Bounds of the I-frame to P-frame size ratio, [1, 100].
struct IntraRatio {
    std::uint32_t min = 1;
    std::uint32_t max = 100;
    friend constexpr bool operator==(IntraRatio, IntraRatio) = default;
};

/// Per-CTB QP adjustment (`AX_VENC_RC_CTBRC_MODE_E`).
enum class CtbRc : std::uint8_t { disabled, quality, rate, quality_and_rate };
/// How the per-block values of a QP map read (`AX_VENC_QPMAP_QP_TYPE_E`).
enum class QpMapValues : std::uint8_t { disabled, delta, absolute };
/// Block flags a QP map may carry (`AX_VENC_QPMAP_BLOCK_TYPE_E`).
enum class QpMapFlags : std::uint8_t { disabled, skip, ipcm };
/// Size of one QP-map entry (`AX_VENC_QPMAP_BLOCK_UNIT_E`). The SDK's
/// `NONE` (-1) is refused by channel creation even with the map disabled
/// (measured on AX650), so it has no counterpart here.
enum class QpMapUnit : std::uint8_t { px64 = 0, px32 = 1, px16 = 2 };

/// QP-map interpretation attached to a rate controller (`AX_VENC_QPMAP_META_T`).
struct QpMapMeta {
    CtbRc ctb_rc       = CtbRc::disabled;
    QpMapValues values = QpMapValues::disabled;
    QpMapFlags flags   = QpMapFlags::disabled;
    QpMapUnit unit     = QpMapUnit::px64;
    friend constexpr bool operator==(QpMapMeta, QpMapMeta) = default;
};

/// Constant bit rate (`AX_VENC_H264_CBR_T`, same for H.265).
struct Cbr {
    std::uint32_t gop;
    std::uint32_t kbps;
    std::uint32_t stat_seconds          = 1; // [1, 60]
    QpLimits qp                         = {};
    IntraRatio intra_ratio              = {};
    std::int32_t intra_qp_delta         = 0; // [-51, 51]
    std::uint32_t idr_qp_delta_range    = 2; // [2, 10]
    QpMapMeta qp_map                    = {};
    friend constexpr bool operator==(const Cbr&, const Cbr&) = default;
};

/// Variable bit rate. With a `quality` level the encoder picks QPs itself
/// and `qp` is ignored.
struct Vbr {
    std::uint32_t gop;
    std::uint32_t max_kbps;
    std::uint32_t stat_seconds         = 1;
    std::optional<std::uint8_t> quality = std::nullopt; // level [0, 8]
    QpLimits qp                        = {};
    std::int32_t intra_qp_delta        = 0;
    std::uint32_t idr_qp_delta_range   = 2;
    QpMapMeta qp_map                   = {};
    std::uint32_t change_position      = 90; // [20, 100]
    friend constexpr bool operator==(const Vbr&, const Vbr&) = default;
};

/// Adaptive variable bit rate: spends less on still scenes.
struct Avbr {
    std::uint32_t gop;
    std::uint32_t max_kbps;
    std::uint32_t stat_seconds          = 1;
    QpLimits qp                         = {};
    std::int32_t intra_qp_delta         = 0;
    std::uint32_t idr_qp_delta_range    = 2;
    QpMapMeta qp_map                    = {};
    std::uint32_t change_position       = 90; // [20, 100]
    std::uint32_t min_still_percent     = 25; // [10, 100]
    std::uint32_t max_still_qp          = 36; // [intra.min, intra.max]
    friend constexpr bool operator==(const Avbr&, const Avbr&) = default;
};

/// Constrained variable bit rate: short-term cap plus long-term bounds.
struct Cvbr {
    std::uint32_t gop;
    std::uint32_t max_kbps;
    std::uint32_t long_term_max_kbps;
    std::uint32_t long_term_min_kbps;
    std::uint32_t stat_seconds            = 1;
    std::uint32_t short_term_seconds      = 1;  // [1, 120]
    std::uint32_t long_term_seconds       = 60; // [1, 1440]
    QpLimits qp                           = {};
    std::uint32_t min_qp_delta            = 0; // [0, 4], frame-level min QP above `qp`
    std::uint32_t max_qp_delta            = 0; // [0, 4], frame-level max QP below `qp`
    IntraRatio intra_ratio                = {};
    std::int32_t intra_qp_delta           = 0;
    std::uint32_t idr_qp_delta_range      = 2;
    QpMapMeta qp_map                      = {};
    friend constexpr bool operator==(const Cvbr&, const Cvbr&) = default;
};

/// Fixed QPs per frame type.
struct FixedQp {
    std::uint32_t gop;
    std::uint8_t intra;
    std::uint8_t predicted;
    std::uint8_t bidirectional;
    friend constexpr bool operator==(FixedQp, FixedQp) = default;
};

/// QPs from the per-frame QP map sent with each frame (`FrameControl::qp_map`).
struct QpMapRc {
    std::uint32_t gop;
    std::uint32_t target_kbps;
    std::uint32_t stat_seconds = 1;
    QpMapMeta qp_map           = {};
    friend constexpr bool operator==(const QpMapRc&, const QpMapRc&) = default;
};

/// Rate control of an H.264/H.265 channel; the codec comes from the channel.
/// The SDK's QVBR modes are not offered: channel creation and
/// `AX_VENC_SetRcParam` refuse them for both codecs (ILLEGAL_PARAM, measured
/// on AX650).
class VideoRateControl {
public:
    [[nodiscard]] static constexpr VideoRateControl cbr(const Cbr& c) noexcept { return VideoRateControl{c}; }
    [[nodiscard]] static constexpr VideoRateControl vbr(const Vbr& c) noexcept { return VideoRateControl{c}; }
    [[nodiscard]] static constexpr VideoRateControl avbr(const Avbr& c) noexcept { return VideoRateControl{c}; }
    [[nodiscard]] static constexpr VideoRateControl cvbr(const Cvbr& c) noexcept { return VideoRateControl{c}; }
    [[nodiscard]] static constexpr VideoRateControl fixed_qp(const FixedQp& c) noexcept {
        return VideoRateControl{c};
    }
    [[nodiscard]] static constexpr VideoRateControl qp_map(const QpMapRc& c) noexcept {
        return VideoRateControl{c};
    }

    /// The settings, when this is a controller of that kind.
    template <class Kind>
    [[nodiscard]] constexpr std::optional<Kind> as() const noexcept {
        if (const auto* m = std::get_if<Kind>(&mode_)) {
            return *m;
        }
        return std::nullopt;
    }

    friend constexpr bool operator==(const VideoRateControl&, const VideoRateControl&) = default;

private:
    using Mode = std::variant<Cbr, Vbr, Avbr, Cvbr, FixedQp, QpMapRc>;
    explicit constexpr VideoRateControl(Mode mode) noexcept : mode_{mode} {}
    Mode mode_;
};

/// Motion-JPEG rate control; `qp` bounds the quality factor.
struct MjpegCbr {
    std::uint32_t kbps;
    std::uint32_t stat_seconds = 1;
    QpRange qp                 = {0, 51};
    friend constexpr bool operator==(MjpegCbr, MjpegCbr) = default;
};
struct MjpegVbr {
    std::uint32_t max_kbps;
    std::uint32_t stat_seconds = 1;
    QpRange qp                 = {0, 51};
    friend constexpr bool operator==(MjpegVbr, MjpegVbr) = default;
};
struct MjpegFixedQp {
    std::uint8_t qp; // [0, 51]
    friend constexpr bool operator==(MjpegFixedQp, MjpegFixedQp) = default;
};

class MjpegRateControl {
public:
    [[nodiscard]] static constexpr MjpegRateControl cbr(MjpegCbr c) noexcept { return MjpegRateControl{c}; }
    [[nodiscard]] static constexpr MjpegRateControl vbr(MjpegVbr c) noexcept { return MjpegRateControl{c}; }
    [[nodiscard]] static constexpr MjpegRateControl fixed_qp(MjpegFixedQp c) noexcept {
        return MjpegRateControl{c};
    }

    /// The settings, when this is a controller of that kind.
    template <class Kind>
    [[nodiscard]] constexpr std::optional<Kind> as() const noexcept {
        if (const auto* m = std::get_if<Kind>(&mode_)) {
            return *m;
        }
        return std::nullopt;
    }

    friend constexpr bool operator==(const MjpegRateControl&, const MjpegRateControl&) = default;

private:
    using Mode = std::variant<MjpegCbr, MjpegVbr, MjpegFixedQp>;
    explicit constexpr MjpegRateControl(Mode mode) noexcept : mode_{mode} {}
    Mode mode_;
};

enum class SceneChange : std::uint8_t { ignored, detected, detected_with_idr };

/// Run-time rate-control parameters of a video channel (`AX_VENC_RC_PARAM_T`).
struct VideoRateParams {
    VideoRateControl rate;
    FrameRate frame_rate;
    std::optional<std::uint8_t> first_frame_qp = std::nullopt; // nullopt: encoder decides
    std::uint32_t row_qp_delta                 = 0;            // [0, 10]
    SceneChange scene_change                   = SceneChange::ignored;
    friend constexpr bool operator==(const VideoRateParams&, const VideoRateParams&) = default;
};

/// Run-time rate-control parameters of a motion-JPEG channel.
struct MjpegRateParams {
    MjpegRateControl rate;
    FrameRate frame_rate;
    friend constexpr bool operator==(const MjpegRateParams&, const MjpegRateParams&) = default;
};

// --- GOP -----------------------------------------------------------------------------

/// QP offset and quality preference of one class of pictures
/// (`AX_VENC_GOP_PIC_CONFIG_T`); the SDK suggests factors in [0.3, 1].
struct PictureQp {
    std::int32_t offset = 0;
    float factor        = 0.0F;
    friend constexpr bool operator==(PictureQp, PictureQp) = default;
};

/// Structure of the prediction chain (`AX_VENC_GOP_ATTR_T`). SVC-T is not
/// offered: its configuration is an undocumented list of strings.
class Gop {
public:
    [[nodiscard]] static constexpr Gop normal_p(PictureQp p = {}) noexcept { return Gop{p, std::nullopt}; }
    /// P frames plus a long-term reference picture every `interval` frames.
    struct LongTerm {
        PictureQp qp;
        std::int32_t interval;
        friend constexpr bool operator==(LongTerm, LongTerm) = default;
    };
    [[nodiscard]] static constexpr Gop one_ltr(PictureQp p, LongTerm ltr) noexcept { return Gop{p, ltr}; }

    [[nodiscard]] constexpr PictureQp pictures() const noexcept { return pictures_; }
    [[nodiscard]] constexpr std::optional<LongTerm> long_term() const noexcept { return long_term_; }

    friend constexpr bool operator==(const Gop&, const Gop&) = default;

private:
    constexpr Gop(PictureQp p, std::optional<LongTerm> ltr) noexcept : pictures_{p}, long_term_{ltr} {}
    PictureQp pictures_;
    std::optional<LongTerm> long_term_;
};

// --- Channel settings ---------------------------------------------------------------------

struct Size {
    std::uint32_t width;
    std::uint32_t height;
    friend constexpr bool operator==(Size, Size) = default;
};

/// Where the channel's stream buffer comes from (`AX_MEMORY_SOURCE_E`).
enum class MemorySource : std::uint8_t { cmm, pool, os };

/// How frames reach the channel: sent by the user, or through a `Link`.
enum class Input : std::uint8_t { linked, sent };

enum class StreamBitDepth : std::uint8_t { bit8, bit10 };

/// Both encoder cores on one channel. Measured on AX650: packets come out
/// one frame late (the packet of frame k after frame k+1 is sent), and the
/// last frame sent is never output, not even after stopping the channel.
enum class Multicore : std::uint8_t { off, on };
/// Caching of the stream buffer's CPU mapping; the packets read the same
/// either way (measured across ring-buffer wrap-arounds).
enum class StreamMemory : std::uint8_t { uncached, cached };

/// `AX_VENC_CHN_FLAGS_E`, one named choice per flag. Two flags are not
/// offered, measured on AX650:
/// - `AX_VENC_HEADER_ATTACH_TO_PB`: channels accept it and report it back,
///   but P frames carried no parameter sets with it, under fixed QP and CBR,
///   H.264 and H.265 alike.
/// - `AX_VENC_QPMAP_MEM_COPY`: identical frames and maps came out at sizes
///   that changed from run to run, between the map's QP and the rate target:
///   the map was not applied as sent. Without it the encoder reads a frame's
///   map when it encodes the frame, exactly (the channel keeps the map alive
///   until then).
struct ChannelFlags {
    Multicore multicore = Multicore::off;
    StreamMemory stream = StreamMemory::uncached;
    friend constexpr bool operator==(ChannelFlags, ChannelFlags) = default;
};

/// Whether reference and reconstruction pictures share one buffer (H.264/H.265).
enum class ReferenceBuffer : std::uint8_t { separate, shared };

/// Settings every channel has (`AX_VENC_ATTR_T`).
struct ChannelSettings {
    Size picture;                                      // source width/height, even
    std::optional<Size> max_picture   = std::nullopt;  // for later resolution changes; default `picture`
    std::optional<Rect> crop          = std::nullopt;
    std::optional<std::uint32_t> stream_buffer_bytes = std::nullopt; // default: 1.5 bytes per pixel
    MemorySource stream_memory        = MemorySource::cmm;
    Input input                       = Input::sent;
    /// How long destroying the channel waits for its output queue to drain.
    Timeout drain_on_destroy          = Timeout::poll();
    std::uint8_t input_depth          = 4;
    std::uint8_t output_depth         = 4;
    ChannelFlags flags                = {};
    friend constexpr bool operator==(const ChannelSettings&, const ChannelSettings&) = default;
};

/// An H.264/H.265 channel (`AX_VENC_CHN_ATTR_T`).
struct VideoChannelConfig {
    VideoCodec codec;
    ChannelSettings settings;
    VideoRateControl rate;
    FrameRate frame_rate                       = {30.0F, 30.0F};
    std::optional<std::uint8_t> first_frame_qp = std::nullopt;
    Gop gop                                    = Gop::normal_p();
    StreamBitDepth bit_depth                   = StreamBitDepth::bit8;
    ReferenceBuffer reference                  = ReferenceBuffer::separate;
    friend constexpr bool operator==(const VideoChannelConfig&, const VideoChannelConfig&) = default;
};

/// JPEG stills, or a motion-JPEG stream with rate control.
class JpegMode {
public:
    [[nodiscard]] static constexpr JpegMode still() noexcept { return JpegMode{std::nullopt}; }
    struct Motion {
        MjpegRateControl rate;
        FrameRate frame_rate;
        friend constexpr bool operator==(const Motion&, const Motion&) = default;
    };
    [[nodiscard]] static constexpr JpegMode motion(MjpegRateControl rate, FrameRate frame_rate) noexcept {
        return JpegMode{Motion{rate, frame_rate}};
    }
    [[nodiscard]] constexpr const std::optional<Motion>& as_motion() const noexcept { return motion_; }
    [[nodiscard]] constexpr Payload payload() const noexcept { return motion_ ? Payload::mjpeg : Payload::jpeg; }

    friend constexpr bool operator==(const JpegMode&, const JpegMode&) = default;

private:
    explicit constexpr JpegMode(std::optional<Motion> motion) noexcept : motion_{motion} {}
    std::optional<Motion> motion_;
};

struct JpegChannelConfig {
    JpegMode mode;
    ChannelSettings settings;
    friend constexpr bool operator==(const JpegChannelConfig&, const JpegChannelConfig&) = default;
};

// --- Run-time channel parameters ----------------------------------------------------------

/// A rectangle with non-negative origin (`AX_RECT_T`).
struct Region {
    std::uint32_t x;
    std::uint32_t y;
    std::uint32_t width;
    std::uint32_t height;
    friend constexpr bool operator==(Region, Region) = default;
};

enum class RoiSlot : std::uint8_t { r0, r1, r2, r3, r4, r5, r6, r7 };

/// QP of a region of interest: relative to the frame QP, [-51, 51], or absolute, [0, 51].
class RoiQp {
public:
    [[nodiscard]] static constexpr RoiQp relative(std::int8_t delta) noexcept { return RoiQp{Kind::relative, delta}; }
    [[nodiscard]] static constexpr RoiQp absolute(std::uint8_t qp) noexcept {
        return RoiQp{Kind::absolute, static_cast<std::int8_t>(qp)};
    }
    enum class Kind : std::uint8_t { relative, absolute };
    [[nodiscard]] constexpr Kind kind() const noexcept { return kind_; }
    [[nodiscard]] constexpr std::int8_t value() const noexcept { return value_; }
    friend constexpr bool operator==(RoiQp, RoiQp) = default;

private:
    constexpr RoiQp(Kind kind, std::int8_t value) noexcept : kind_{kind}, value_{value} {}
    Kind kind_;
    std::int8_t value_;
};

/// A region of interest of a video channel (`AX_VENC_ROI_ATTR_T`).
struct Roi {
    Region area;
    RoiQp qp;
    friend constexpr bool operator==(Roi, Roi) = default;
};

/// Video usability information written into the SPS (`AX_VENC_VUI_PARAM_T`).
struct Vui {
    struct AspectRatio {
        std::uint8_t idc;          // 255: extended, use sar_width/sar_height
        std::uint16_t sar_width;
        std::uint16_t sar_height;
        friend constexpr bool operator==(AspectRatio, AspectRatio) = default;
    };
    enum class Overscan : std::uint8_t { inappropriate, appropriate };
    enum class FixedRate : std::uint8_t { variable, fixed };
    struct Timing {
        std::uint32_t num_units_in_tick;
        std::uint32_t time_scale;
        FixedRate fixed_rate                     = FixedRate::variable; // H.264
        std::uint32_t num_ticks_poc_diff_one_minus1 = 0;                // H.265
        friend constexpr bool operator==(Timing, Timing) = default;
    };
    enum class Range : std::uint8_t { limited, full };
    struct Colour {
        std::uint8_t primaries;
        std::uint8_t transfer;
        std::uint8_t matrix;
        friend constexpr bool operator==(Colour, Colour) = default;
    };
    struct Signal {
        std::uint8_t video_format; // 5: unspecified
        Range range;
        std::optional<Colour> colour = std::nullopt;
        friend constexpr bool operator==(Signal, Signal) = default;
    };
    enum class Restriction : std::uint8_t { absent, present };

    std::optional<AspectRatio> aspect_ratio = std::nullopt;
    std::optional<Overscan> overscan        = std::nullopt;
    std::optional<Timing> timing            = std::nullopt;
    std::optional<Signal> signal            = std::nullopt;
    Restriction bitstream_restriction       = Restriction::absent;
    friend constexpr bool operator==(const Vui&, const Vui&) = default;
};

enum class DropMode : std::uint8_t { drop, p_skip };

/// Frame dropping when the instant bit rate exceeds a threshold (`AX_VENC_RATE_JAM_CFG_T`).
struct RateJam {
    std::uint32_t threshold_bps; // [64k, 163840k]
    DropMode mode         = DropMode::drop;
    std::uint32_t gaps    = 0;   // frames between drops, [0, 65535]
    friend constexpr bool operator==(RateJam, RateJam) = default;
};

enum class RcPriority : std::uint8_t { frame_bits, bit_rate };

/// Handling of oversized frames (`AX_VENC_SUPERFRAME_CFG_T`), thresholds in bits.
struct SuperFrame {
    std::uint32_t intra_bits;
    std::uint32_t predicted_bits;
    std::uint32_t bidirectional_bits;
    RcPriority priority = RcPriority::frame_bits;
    friend constexpr bool operator==(SuperFrame, SuperFrame) = default;
};

enum class RefreshDirection : std::uint8_t { rows, columns };

/// Gradual decoder refresh instead of periodic I frames (`AX_VENC_INTRA_REFRESH_T`).
struct IntraRefresh {
    std::uint32_t frames;         // [1, gop]: frames to refresh the whole picture
    std::uint32_t intra_qp;
    RefreshDirection direction = RefreshDirection::rows;
    friend constexpr bool operator==(IntraRefresh, IntraRefresh) = default;
};

/// Status of a channel's queues (`AX_VENC_CHN_STATUS_T`; its other fields
/// are documented as unsupported).
struct ChannelStatus {
    std::uint32_t pending_pictures;
    std::uint32_t pending_stream_bytes;
    std::uint32_t pending_stream_frames;
};

/// The channel's stream ring buffer (`AX_VENC_STREAM_BUF_INFO_T`). The SDK
/// reports its free part: on an idle channel `phys` is the buffer start and
/// `free_bytes` its size; with packets pending, `free_bytes` shrinks by the
/// bytes they hold (measured on AX650).
struct StreamBufferInfo {
    PhysAddr phys;
    std::uint32_t free_bytes;
};

/// How soon a requested IDR takes effect (`AX_VENC_RequestIDR`'s `bInstant`).
enum class IdrTiming : std::uint8_t { deferred, instant };

// --- JPEG ------------------------------------------------------------------------------

using QuantTable = std::array<std::uint8_t, 64>;

struct QuantTables {
    QuantTable luma;
    QuantTable chroma;
    friend constexpr bool operator==(const QuantTables&, const QuantTables&) = default;
};

enum class KeptTables : std::uint8_t { outside_roi, inside_roi };
enum class Deblock : std::uint8_t { off, on };

/// JPEG quality inside regions of interest.
struct JpegRoi {
    std::uint32_t qfactor;                                // [1, 99]
    std::optional<QuantTables> tables                     = std::nullopt;
    std::array<std::optional<Region>, 8> regions          = {};
    KeptTables kept                                       = KeptTables::outside_roi;
    friend constexpr bool operator==(const JpegRoi&, const JpegRoi&) = default;
};

/// JPEG coding parameters (`AX_VENC_JPEG_PARAM_T`). Without tables the
/// encoder derives them from `qfactor`.
struct JpegParams {
    std::uint32_t qfactor;                            // [1, 99]
    std::optional<QuantTables> tables = std::nullopt;
    std::optional<JpegRoi> roi        = std::nullopt;
    std::uint32_t mcu_per_ecs         = 0;
    Deblock deblock                   = Deblock::off;
    friend constexpr bool operator==(const JpegParams&, const JpegParams&) = default;
};

// --- Per-frame control (AX_VENC_SendFrameEx) ------------------------------------------------

/// EXIF metadata for one JPEG frame (`AX_USER_EXIF_INFO_T`). Strings longer
/// than the SDK's fields are refused.
struct Exif {
    enum class Orientation : std::uint8_t {
        none, normal, flip_horizontal, rotate_180, flip_vertical, transpose, rotate_90, transverse, rotate_270,
    };
    enum class ResolutionUnit : std::uint8_t { none, unknown, inches, centimeters };
    enum class YCbCrPositioning : std::uint8_t { none, centered, cosited };
    enum class ExposureProgram : std::uint8_t {
        none, manual, normal, aperture_priority, shutter_priority, creative, action, portrait, landscape,
    };
    enum class ColorSpace : std::uint16_t { none = 0, srgb = 1, uncalibrated = 65535 };
    enum class MeteringMode : std::uint8_t {
        none = 0, unknown = 1, average = 2, center_weighted = 3, spot = 4, multi_spot = 5, other = 255,
    };
    enum class Flash : std::uint8_t { none = 0, no_light = 1, fired = 2, fired_no_return = 6, fired_return = 8 };
    enum class LatitudeRef : std::uint8_t { none, north, south };
    enum class LongitudeRef : std::uint8_t { none, east, west };
    enum class AltitudeRef : std::uint8_t { none, above_sea_level, below_sea_level };
    enum class SpeedRef : std::uint8_t { none, kmh, mph, knots };
    enum class GpsStatus : std::uint8_t { none, void_, active };
    enum class MeasureMode : std::uint8_t { none = 0, two_d = 2, three_d = 3 };
    enum class DistanceRef : std::uint8_t { none, kilometers, meters, nautical_miles };
    enum class Differential : std::uint8_t { none, not_applied, applied };
    enum class NorthRef : std::uint8_t { none, true_north, magnetic };

    struct Image {
        std::string description;       // < 128 bytes
        std::string make;              // < 32
        std::string model;             // < 32
        Orientation orientation            = Orientation::normal;
        std::uint32_t x_resolution         = 72;
        std::uint32_t y_resolution         = 72;
        ResolutionUnit resolution_unit     = ResolutionUnit::inches;
        std::string software;          // < 32
        std::string date_time;         // "YYYY:MM:DD HH:MM:SS"
        std::array<std::uint32_t, 2> white_point              = {};
        std::array<std::uint32_t, 6> primary_chromaticities   = {};
        std::array<float, 3> ycbcr_coefficients               = {};
        YCbCrPositioning ycbcr_positioning                    = YCbCrPositioning::centered;
        std::array<std::uint16_t, 6> reference_black_white    = {};
    };
    struct Capture {
        std::uint32_t exposure_time_denominator = 0;
        float f_number                          = 0.0F;
        ExposureProgram exposure_program        = ExposureProgram::none;
        std::uint16_t iso                       = 0;
        std::array<std::uint8_t, 4> exif_version = {'0', '2', '3', '0'};
        std::string date_time_original;
        std::string date_time_digitized;
        std::array<std::uint8_t, 4> components_configuration = {1, 2, 3, 0};
        float compressed_bits_per_pixel     = 0.0F;
        std::uint16_t shutter_speed         = 0; // APEX
        std::uint16_t aperture              = 0; // APEX
        float brightness                    = 0.0F;
        float exposure_bias                 = 0.0F;
        std::uint16_t max_aperture          = 0;
        std::uint16_t subject_distance_m    = 0;
        MeteringMode metering_mode          = MeteringMode::none;
        std::uint16_t light_source          = 0;
        Flash flash                         = Flash::none;
        float focal_length_mm               = 0.0F;
        std::uint16_t subsec_time           = 0; // [0, 999]
        std::uint16_t subsec_time_original  = 0;
        std::uint16_t subsec_time_digitized = 0;
        std::array<std::uint8_t, 4> flashpix_version = {'0', '1', '0', '0'};
        ColorSpace color_space              = ColorSpace::srgb;
        std::uint32_t image_width           = 0;
        std::uint32_t image_height          = 0;
        std::uint32_t focal_plane_x_resolution = 0;
        std::uint32_t focal_plane_y_resolution = 0;
        ResolutionUnit focal_plane_resolution_unit = ResolutionUnit::none;
        std::uint16_t sensing_method        = 0;
    };
    struct Gps {
        std::array<std::uint8_t, 4> version = {2, 2, 0, 0};
        LatitudeRef latitude_ref            = LatitudeRef::none;
        float latitude                      = 0.0F; // [0, 90)
        LongitudeRef longitude_ref          = LongitudeRef::none;
        float longitude                     = 0.0F; // [0, 180)
        AltitudeRef altitude_ref            = AltitudeRef::none;
        std::uint32_t altitude              = 0;
        std::array<std::uint32_t, 3> time_stamp = {};
        std::string satellites;
        GpsStatus status                    = GpsStatus::none;
        MeasureMode measure_mode            = MeasureMode::none;
        float dop                           = 0.0F;
        SpeedRef speed_ref                  = SpeedRef::none;
        float speed                         = 0.0F;
        NorthRef track_ref                  = NorthRef::none;
        float track                         = 0.0F; // [0, 360)
        NorthRef img_direction_ref          = NorthRef::none;
        float img_direction                 = 0.0F;
        std::string map_datum;
        LatitudeRef dest_latitude_ref       = LatitudeRef::none;
        float dest_latitude                 = 0.0F;
        LongitudeRef dest_longitude_ref     = LongitudeRef::none;
        float dest_longitude                = 0.0F;
        NorthRef dest_bearing_ref           = NorthRef::none;
        float dest_bearing                  = 0.0F;
        DistanceRef dest_distance_ref       = DistanceRef::none;
        float dest_distance                 = 0.0F;
        std::string processing_method;
        std::string area_information;
        std::string date_stamp;             // "YYYY:MM:DD"
        Differential differential           = Differential::none;
        float horizontal_error              = 0.0F;
    };

    Image image     = {};
    Capture capture = {};
    Gps gps         = {};
};

} // namespace axera::venc
