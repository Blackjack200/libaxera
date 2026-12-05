#include <axera/frame/format.hpp>
#include <axera/frame/frame.hpp>
#include <axera/frame/sdk.hpp>
#include <axera/sys/cmm.hpp>
#include <axera/sys/module.hpp>
#include <axera/sys/module_init.hpp>
#include <axera/sys/status.hpp>
#include <axera/sys/sys.hpp>
#include <axera/sys/timeout.hpp>
#include <axera/vdec/types.hpp>
#include <axera/vdec/vdec.hpp>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <format>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <ax_buffer_tool.h>
#include <ax_vdec_api.h>

namespace axera::vdec {

namespace {

static_assert(std::to_underlying(InputMode::nal) == AX_VDEC_INPUT_MODE_NAL);
static_assert(std::to_underlying(InputMode::frame) == AX_VDEC_INPUT_MODE_FRAME);
static_assert(std::to_underlying(InputMode::stream) == AX_VDEC_INPUT_MODE_STREAM);
static_assert(std::to_underlying(InputMode::compat) == AX_VDEC_INPUT_MODE_COMPAT);
static_assert(std::to_underlying(OutputOrder::decode) == AX_VDEC_OUTPUT_ORDER_DEC);
static_assert(std::to_underlying(DecodeMode::gdr) == VIDEO_DEC_MODE_GDR);
static_assert(std::to_underlying(DisplayMode::playback) == AX_VDEC_DISPLAY_MODE_PLAYBACK);
static_assert(std::to_underlying(OutputGeometry::Mode::scale) == AX_VDEC_OUTPUT_SCALE);
static_assert(std::to_underlying(Decoders::jpeg) == AX_ENABLE_ONLY_JDEC);

[[nodiscard]] constexpr AX_BOOL ax_bool(bool b) noexcept { return b ? AX_TRUE : AX_FALSE; }

[[nodiscard]] std::uint32_t error_of(AX_S32 status) noexcept { return static_cast<std::uint32_t>(status) & 0xFFU; }

[[nodiscard]] bool empty_or_timeout(AX_S32 status) noexcept {
    const auto error = error_of(status);
    return error == AX_ERR_TIMED_OUT || error == AX_ERR_BUF_EMPTY || error == AX_ERR_QUEUE_EMPTY;
}

[[nodiscard]] bool full_or_timeout(AX_S32 status) noexcept {
    const auto error = error_of(status);
    return error == AX_ERR_TIMED_OUT || error == AX_ERR_BUF_FULL || error == AX_ERR_QUEUE_FULL;
}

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

[[nodiscard]] bool is_video(Payload p) noexcept { return p == Payload::h264 || p == Payload::h265; }

[[nodiscard]] std::uint32_t align_up(std::uint32_t v, std::uint32_t a) noexcept { return (v + a - 1U) / a * a; }

[[nodiscard]] AX_FRAME_COMPRESS_INFO_T to_sdk(Compression c) noexcept {
    AX_FRAME_COMPRESS_INFO_T out{};
    switch (c.mode()) {
    case Compression::Mode::none: out.enCompressMode = AX_COMPRESS_MODE_NONE; break;
    case Compression::Mode::lossless: out.enCompressMode = AX_COMPRESS_MODE_LOSSLESS; break;
    case Compression::Mode::lossy: out.enCompressMode = AX_COMPRESS_MODE_LOSSY; break;
    }
    out.u32CompressLevel = c.level();
    return out;
}

[[nodiscard]] Compression from_sdk(const AX_FRAME_COMPRESS_INFO_T& c) noexcept {
    switch (c.enCompressMode) {
    case AX_COMPRESS_MODE_LOSSLESS: return Compression::lossless();
    case AX_COMPRESS_MODE_LOSSY: return Compression::lossy(c.u32CompressLevel).value_or(Compression::none());
    case AX_COMPRESS_MODE_NONE:
    case AX_COMPRESS_MODE_BUTT: break;
    }
    return Compression::none();
}

// `u32FrameStride`, and the width `AX_VDEC_GetPicBufferSize` takes, are row
// pitches in BYTES: the SDK sample computes ALIGN(width * bits, 256 * 8) / 8
// for them. libaxera strides are in pixels of the first plane, so they
// convert here and only here; for 8-bit formats the two coincide.
[[nodiscard]] std::uint32_t first_plane_bits(PixelFormat format) noexcept {
    const auto planes = planes_of(format);
    return planes && !planes->empty() ? planes->front().bits_per_pixel : 8U;
}

[[nodiscard]] AX_U32 stride_bytes(std::uint32_t pixels, PixelFormat format) noexcept {
    return static_cast<AX_U32>((std::uint64_t{pixels} * first_plane_bits(format) + 7U) / 8U);
}

[[nodiscard]] std::uint32_t stride_pixels(AX_U32 bytes, PixelFormat format) noexcept {
    return static_cast<std::uint32_t>(std::uint64_t{bytes} * 8U / first_plane_bits(format));
}

/// The SDK's default pitch (256-byte rows for H.264/H.265, 64-byte for
/// JPEG), in pixels.
[[nodiscard]] std::uint32_t default_stride(Payload payload, std::uint32_t width, PixelFormat format) noexcept {
    const std::uint32_t bytes = align_up(stride_bytes(width, format), is_video(payload) ? 256U : 64U);
    return stride_pixels(bytes, format);
}

[[nodiscard]] AX_VDEC_CHN_ATTR_T to_sdk(const ChannelOutput& o, const FrameBuffers& buffers, Payload payload) noexcept {
    AX_VDEC_CHN_ATTR_T a{};
    const Size size      = o.geometry.size();
    const std::uint32_t stride = o.stride.value_or(default_stride(payload, size.width, o.format));
    a.u32PicWidth        = size.width;
    a.u32PicHeight       = size.height;
    a.u32FrameStride     = stride_bytes(stride, o.format);
    a.u32FramePadding    = o.padding;
    a.u32CropX           = o.geometry.x();
    a.u32CropY           = o.geometry.y();
    a.u32OutputFifoDepth = o.fifo_depth;
    a.enOutputMode       = static_cast<AX_VDEC_OUTPUT_MODE_E>(std::to_underlying(o.geometry.mode()));
    a.enImgFormat        = sdk::to_sdk(o.format);
    a.stCompressInfo     = to_sdk(o.compression.frames());
    if (o.frame_rate) {
        a.stOutputFrmRate.bFrmRateCtrl  = AX_TRUE;
        a.stOutputFrmRate.f32DstFrmRate = *o.frame_rate;
    }
    if (const auto count = buffers.private_count()) {
        a.u32FrameBufCnt  = *count;
        a.u32FrameBufSize = frame_buffer_bytes(payload, o.format, stride, size.height, o.compression.frames());
    }
    return a;
}

[[nodiscard]] std::expected<ChannelOutput, std::string> from_sdk(const AX_VDEC_CHN_ATTR_T& a) {
    const auto format = sdk::from_sdk(a.enImgFormat);
    if (!format) {
        return std::unexpected(std::format("SDK reported output format {}", static_cast<int>(a.enImgFormat)));
    }
    const Size size{a.u32PicWidth, a.u32PicHeight};
    std::optional<OutputGeometry> geometry;
    switch (a.enOutputMode) {
    case AX_VDEC_OUTPUT_ORIGINAL: geometry = OutputGeometry::original(size); break;
    case AX_VDEC_OUTPUT_CROP: geometry = OutputGeometry::crop(a.u32CropX, a.u32CropY, size); break;
    case AX_VDEC_OUTPUT_SCALE: geometry = OutputGeometry::scale(size); break;
    case AX_VDEC_OUTPUT_MODE_BUTT: break;
    }
    if (!geometry) {
        return std::unexpected(std::format("SDK reported output mode {}", static_cast<int>(a.enOutputMode)));
    }
    const Compression frames = from_sdk(a.stCompressInfo);
    std::optional<OutputCompression> compression;
    switch (frames.mode()) {
    case Compression::Mode::none: compression = OutputCompression::none(); break;
    case Compression::Mode::lossy: compression = OutputCompression::lossy(frames.level()); break;
    case Compression::Mode::lossless: break;
    }
    if (!compression) {
        return std::unexpected(std::string{"SDK reported lossless output compression, which libaxera does not offer"});
    }
    return ChannelOutput{
        .geometry    = *geometry,
        .format      = *format,
        .fifo_depth  = static_cast<std::uint8_t>(std::min<AX_U32>(a.u32OutputFifoDepth, 255)),
        .stride      = stride_pixels(a.u32FrameStride, *format),
        .padding     = a.u32FramePadding,
        .compression = *compression,
        .frame_rate  = a.stOutputFrmRate.bFrmRateCtrl == AX_TRUE ? std::optional{a.stOutputFrmRate.f32DstFrmRate}
                                                                 : std::nullopt,
    };
}

[[nodiscard]] AX_VDEC_GRP_PARAM_T to_sdk(GroupParams p) noexcept {
    AX_VDEC_GRP_PARAM_T out{};
    out.stVdecVideoParam.enOutputOrder = static_cast<AX_VDEC_OUTPUT_ORDER_E>(std::to_underlying(p.order));
    out.stVdecVideoParam.enVdecMode    = static_cast<AX_VDEC_MODE_E>(std::to_underlying(p.mode));
    out.f32SrcFrmRate                  = p.source_fps;
    return out;
}

[[nodiscard]] Vui from_sdk(const AX_VDEC_VUI_PARAM_T& in) noexcept {
    Vui v{};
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

ModuleRegistry& vdec_registry() {
    static ModuleRegistry registry;
    return registry;
}

/// Options the module was initialised with; guarded by the registry mutex.
std::optional<VdecOptions>& active_options() {
    static std::optional<VdecOptions> options;
    return options;
}

} // namespace

// --- Free functions -----------------------------------------------------------------------------

std::optional<Size> jpeg_size(std::span<const std::byte> jpeg) noexcept {
    const auto at = [&](std::size_t i) { return std::to_integer<std::uint32_t>(jpeg[i]); };
    if (jpeg.size() < 4 || at(0) != 0xFF || at(1) != 0xD8) {
        return std::nullopt;
    }
    std::size_t i = 2;
    while (i + 4 <= jpeg.size()) {
        if (at(i) != 0xFF) {
            return std::nullopt;
        }
        const std::uint32_t marker = at(i + 1);
        if (marker == 0xFF) { // fill byte
            ++i;
            continue;
        }
        if (marker == 0xD8 || marker == 0x01 || (marker >= 0xD0 && marker <= 0xD7)) { // no length
            i += 2;
            continue;
        }
        const std::size_t length = (at(i + 2) << 8U) | at(i + 3);
        const bool sof = marker >= 0xC0 && marker <= 0xCF && marker != 0xC4 && marker != 0xC8 && marker != 0xCC;
        if (sof) {
            if (i + 9 > jpeg.size()) {
                return std::nullopt;
            }
            return Size{(at(i + 7) << 8U) | at(i + 8), (at(i + 5) << 8U) | at(i + 6)};
        }
        if (marker == 0xD9 || marker == 0xDA || length < 2) { // end or scan data before any SOF
            return std::nullopt;
        }
        i += 2 + length;
    }
    return std::nullopt;
}

std::uint32_t jpeg_output_bytes(Size size) noexcept {
    return static_cast<std::uint32_t>(std::uint64_t{align_up(size.height, 2)} * align_up(size.width, 64) * 3U / 2U);
}

std::expected<StreamInfo, std::string> Vdec::stream_info(VideoCodec codec, std::span<const std::byte> stream) const {
    if (stream.empty() || stream.size() > std::numeric_limits<AX_U32>::max()) {
        return std::unexpected(std::format("stream of {} bytes", stream.size()));
    }
    AX_VDEC_STREAM_T s{};
    // The SDK reads, never writes, the stream; its field is just not const.
    s.pu8Addr          = const_cast<AX_U8*>(reinterpret_cast<const AX_U8*>(stream.data()));
    s.u32StreamPackLen = static_cast<AX_U32>(stream.size());
    AX_VDEC_BITSTREAM_INFO_T info{};
    const AX_PAYLOAD_TYPE_E type = codec == VideoCodec::h264 ? PT_H264 : PT_H265;
    return check_status("AX_VDEC_ExtractStreamHeaderInfo", AX_VDEC_ExtractStreamHeaderInfo(&s, type, &info))
        .transform([&info] {
            return StreamInfo{{info.u32Width, info.u32Height}, info.u32RefFramesNum, info.u32BitDepthY, info.u32BitDepthC};
        });
}

std::uint32_t frame_buffer_bytes(Payload payload, PixelFormat format, std::uint32_t stride, std::uint32_t height,
                                 Compression compression) {
    AX_FRAME_COMPRESS_INFO_T c = to_sdk(compression);
    return AX_VDEC_GetPicBufferSize(stride_bytes(stride, format), height, sdk::to_sdk(format), &c, to_sdk(payload));
}

// --- Vdec ------------------------------------------------------------------------------------------

std::expected<Vdec, std::string> Vdec::acquire(const Sys& sys, const VdecOptions& options) {
    const auto init = [&options]() -> std::int32_t {
        AX_VDEC_MOD_ATTR_T attr{};
        attr.u32MaxGroupCount = options.max_groups;
        attr.enDecModule      = static_cast<AX_VDEC_ENABLE_MOD_E>(std::to_underlying(options.decoders));
        attr.bVdecMc          = ax_bool(options.multicore == Multicore::on);
        attr.VdecVirtChn      = options.jpeg_virtual_channel;
        const AX_S32 status   = AX_VDEC_Init(&attr);
        if (status == 0) {
            active_options() = options;
        }
        return status;
    };
    auto use = acquire_module(
        vdec_registry(), sys, "AX_VDEC_Init", init,
        +[]() -> std::int32_t {
            active_options().reset();
            return AX_VDEC_Deinit();
        },
        "AX_VDEC_Deinit");
    if (!use) {
        return std::unexpected(std::move(use).error());
    }
    {
        const std::scoped_lock lock{vdec_registry().mutex};
        if (active_options() != options) {
            return std::unexpected(std::string{"VDEC is already initialised in this process with other options"});
        }
    }
    return Vdec{sys, std::move(*use)};
}

std::expected<std::optional<std::vector<ReadyGroup>>, std::string> Vdec::ready(Timeout timeout) const {
    auto set            = std::make_unique<AX_VDEC_GRP_SET_INFO_T>();
    const AX_S32 status = AX_VDEC_SelectGrp(set.get(), timeout.sdk_milliseconds());
    if (status != 0 && empty_or_timeout(status)) {
        return std::nullopt;
    }
    if (auto ok = check_status("AX_VDEC_SelectGrp", status); !ok) {
        return std::unexpected(std::move(ok).error());
    }
    std::vector<ReadyGroup> ready;
    for (const auto& g : std::span{set->stChnSet}.first(std::min<std::size_t>(set->u32GrpCount, AX_VDEC_MAX_GRP_NUM))) {
        ReadyGroup r{.group = g.VdGrp, .channels = {}};
        const std::size_t n = std::min<std::size_t>(g.u32ChnCount, AX_DEC_MAX_CHN_NUM);
        const std::span ids{g.VdChn};
        const std::span frames{g.u64ChnFrameNum};
        for (std::size_t i = 0; i < n; ++i) {
            r.channels.push_back({static_cast<std::uint8_t>(ids[i]), frames[i]});
        }
        ready.push_back(std::move(r));
    }
    if (ready.empty()) {
        return std::nullopt;
    }
    return ready;
}

std::expected<Frame, std::string> Vdec::decode_jpeg_into(
    PhysAddr jpeg_phys, std::span<const std::byte> jpeg, PhysAddr out_phys, std::span<std::byte> out,
    JpegOutput format, std::shared_ptr<const void> keep) const {
    const auto size = jpeg_size(jpeg);
    if (!size) {
        return std::unexpected(std::string{"no JPEG frame header (SOF) found"});
    }
    const std::uint32_t needed = jpeg_output_bytes(*size);
    if (out.size() < needed) {
        return std::unexpected(std::format("a {}x{} JPEG needs {} output bytes, the buffer has {}", size->width,
                                           size->height, needed, out.size()));
    }
    if (jpeg.size() > std::numeric_limits<AX_U32>::max()) {
        return std::unexpected(std::string{"JPEG larger than 4 GiB"});
    }
    const std::uint32_t stride = align_up(size->width, 64);
    const std::uint32_t rows   = align_up(size->height, 2);
    AX_VDEC_DEC_ONE_FRM_T p{};
    p.stStream.pu8Addr          = const_cast<AX_U8*>(reinterpret_cast<const AX_U8*>(jpeg.data()));
    p.stStream.u64PhyAddr       = std::to_underlying(jpeg_phys);
    p.stStream.u32StreamPackLen = static_cast<AX_U32>(jpeg.size());
    p.stFrame.u64PhyAddr[0]     = std::to_underlying(out_phys);
    p.stFrame.u64VirAddr[0]     = reinterpret_cast<AX_U64>(out.data());
    p.stFrame.u64PhyAddr[1]     = std::to_underlying(out_phys) + std::uint64_t{stride} * rows;
    p.stFrame.u64VirAddr[1]     = reinterpret_cast<AX_U64>(out.subspan(std::size_t{stride} * rows).data());
    p.enImgFormat = format == JpegOutput::nv21 ? AX_FORMAT_YUV420_SEMIPLANAR_VU : AX_FORMAT_YUV420_SEMIPLANAR;
    p.enOutputMode = AX_VDEC_OUTPUT_ORIGINAL;
    if (auto ok = check_status("AX_VDEC_JpegDecodeOneFrame", AX_VDEC_JpegDecodeOneFrame(&p)); !ok) {
        return std::unexpected(std::move(ok).error());
    }
    p.stFrame.u64VirAddr[0] = 0; // the adopted frame maps on demand
    p.stFrame.u64VirAddr[1] = 0;
    return sdk::adopt(sys_, p.stFrame, std::move(keep));
}

template <Caching C, Caching D>
std::expected<Frame, std::string> Vdec::decode_jpeg(
    const CmmBuffer<C>& jpeg, const CmmBuffer<D>& out, JpegOutput format) const {
    CmmBuffer<D> target = out;
    return decode_jpeg_into(jpeg.phys(), jpeg.bytes(), target.phys(), target.bytes(), format,
                            std::make_shared<const CmmBuffer<D>>(out));
}

template std::expected<Frame, std::string> Vdec::decode_jpeg(
    const CmmBuffer<Caching::uncached>&, const CmmBuffer<Caching::uncached>&, JpegOutput) const;
template std::expected<Frame, std::string> Vdec::decode_jpeg(
    const CmmBuffer<Caching::uncached>&, const CmmBuffer<Caching::cached>&, JpegOutput) const;
template std::expected<Frame, std::string> Vdec::decode_jpeg(
    const CmmBuffer<Caching::cached>&, const CmmBuffer<Caching::uncached>&, JpegOutput) const;
template std::expected<Frame, std::string> Vdec::decode_jpeg(
    const CmmBuffer<Caching::cached>&, const CmmBuffer<Caching::cached>&, JpegOutput) const;

// --- Group -------------------------------------------------------------------------------------

struct Group::State {
    State(const Vdec& vdec, AX_VDEC_GRP id, std::array<std::optional<OutputChannel>, 3> outputs) noexcept
        : vdec{vdec}, id{id}, outputs{std::move(outputs)} {}
    State(const State&)            = delete;
    State& operator=(const State&) = delete;

    ~State() {
        for (std::size_t c = 0; c < outputs.size(); ++c) {
            if (!outputs.at(c)) {
                continue;
            }
            const auto chn = static_cast<AX_VDEC_CHN>(c);
            if (const AX_S32 s = AX_VDEC_DisableChn(id, chn); s != 0) {
                report_teardown_failure("AX_VDEC_DisableChn", s);
            }
            if (outputs.at(c)->buffers.pool_id()) {
                if (const AX_S32 s = AX_VDEC_DetachPool(id, chn); s != 0) {
                    report_teardown_failure("AX_VDEC_DetachPool", s);
                }
            }
        }
        if (const AX_S32 s = AX_VDEC_DestroyGrp(id); s != 0) {
            report_teardown_failure("AX_VDEC_DestroyGrp", s);
        }
    }

    Vdec vdec;
    AX_VDEC_GRP id;
    std::array<std::optional<OutputChannel>, 3> outputs; // keeps user pools alive while attached
    mutable std::mutex mutex;
    mutable std::weak_ptr<const Decoding::State> decoding;
};

struct Decoding::State {
    explicit State(std::shared_ptr<const Group::State> group) noexcept : group{std::move(group)} {}
    State(const State&)            = delete;
    State& operator=(const State&) = delete;

    ~State() {
        if (const AX_S32 s = AX_VDEC_StopRecvStream(group->id); s != 0) {
            report_teardown_failure("AX_VDEC_StopRecvStream", s);
        }
    }

    std::shared_ptr<const Group::State> group;
};

std::expected<Group, std::string> Group::create(const Vdec& vdec, const GroupConfig& config) {
    return create_impl(vdec, std::nullopt, config);
}

std::expected<Group, std::string> Group::create_at(const Vdec& vdec, std::int32_t id, const GroupConfig& config) {
    return create_impl(vdec, id, config);
}

std::expected<Group, std::string>
    Group::create_impl(const Vdec& vdec, std::optional<std::int32_t> requested_id, const GroupConfig& config) {
    std::optional<bool> private_pools;
    for (const auto& o : config.outputs) {
        if (!o) {
            continue;
        }
        const bool is_private = o->buffers.private_count().has_value();
        if (private_pools && *private_pools != is_private) {
            return std::unexpected(std::string{"a group's channels must all use private pools or all user pools"});
        }
        private_pools = is_private;
    }
    if (!private_pools) {
        return std::unexpected(std::string{"a group needs at least one output channel"});
    }

    AX_VDEC_GRP_ATTR_T attr{};
    attr.enCodecType       = to_sdk(config.payload);
    attr.enInputMode       = static_cast<AX_VDEC_INPUT_MODE_E>(std::to_underlying(config.input));
    attr.u32MaxPicWidth    = config.max_picture.width;
    attr.u32MaxPicHeight   = config.max_picture.height;
    attr.u32StreamBufSize  = config.stream_buffer_bytes;
    attr.bSdkAutoFramePool = ax_bool(*private_pools);
    attr.u32RefNum         = config.reference_frames.value_or(0);

    AX_VDEC_GRP id = requested_id.value_or(-1);
    const AX_S32 status = requested_id ? AX_VDEC_CreateGrp(id, &attr) : AX_VDEC_CreateGrpEx(&id, &attr);
    if (auto ok = check_status(requested_id ? "AX_VDEC_CreateGrp" : "AX_VDEC_CreateGrpEx", status); !ok) {
        return std::unexpected(std::move(ok).error());
    }
    // From here on the state's destructor undoes what was done.
    std::array<std::optional<OutputChannel>, 3> done{};
    const auto abandon = [&](std::string error) -> std::expected<Group, std::string> {
        { const State undo{vdec, id, done}; }
        return std::unexpected(std::move(error));
    };
    const AX_VDEC_GRP_PARAM_T params = to_sdk(config.params);
    if (auto ok = check_status("AX_VDEC_SetGrpParam", AX_VDEC_SetGrpParam(id, &params)); !ok) {
        return abandon(std::move(ok).error());
    }
    for (std::size_t c = 0; c < config.outputs.size(); ++c) {
        const auto& o = config.outputs.at(c);
        if (!o) {
            continue;
        }
        const auto chn                  = static_cast<AX_VDEC_CHN>(c);
        const AX_VDEC_CHN_ATTR_T chattr = to_sdk(o->output, o->buffers, config.payload);
        if (auto ok = check_status("AX_VDEC_SetChnAttr", AX_VDEC_SetChnAttr(id, chn, &chattr)); !ok) {
            return abandon(std::format("channel {}: {}", c, ok.error()));
        }
        if (auto ok = check_status("AX_VDEC_EnableChn", AX_VDEC_EnableChn(id, chn)); !ok) {
            return abandon(std::format("channel {}: {}", c, ok.error()));
        }
        if (const auto pool = o->buffers.pool_id()) {
            if (auto ok = check_status("AX_VDEC_AttachPool", AX_VDEC_AttachPool(id, chn, *pool)); !ok) {
                (void)AX_VDEC_DisableChn(id, chn);
                return abandon(std::format("channel {}: {}", c, ok.error()));
            }
        }
        done.at(c) = o;
    }
    if (auto ok = check_status("AX_VDEC_SetDisplayMode",
                               AX_VDEC_SetDisplayMode(id, static_cast<AX_VDEC_DISPLAY_MODE_E>(
                                                              std::to_underlying(config.display))));
        !ok) {
        return abandon(std::move(ok).error());
    }
    return Group{std::make_shared<const State>(vdec, id, config.outputs), id, config.payload};
}

std::optional<Channel> Group::channel(std::size_t index) const noexcept {
    if (index >= state_->outputs.size() || !state_->outputs.at(index)) {
        return std::nullopt;
    }
    return Channel{state_, id_, static_cast<std::uint8_t>(index), payload_};
}

std::expected<Decoding, std::string> Group::start() const {
    const std::scoped_lock lock{state_->mutex};
    if (auto live = state_->decoding.lock()) {
        return Decoding{std::move(live)};
    }
    const AX_VDEC_RECV_PIC_PARAM_T param{-1};
    if (auto ok = check_status("AX_VDEC_StartRecvStream", AX_VDEC_StartRecvStream(id_, &param)); !ok) {
        return std::unexpected(std::move(ok).error());
    }
    auto decoding    = std::make_shared<const Decoding::State>(state_);
    state_->decoding = decoding;
    return Decoding{std::move(decoding)};
}

std::expected<GroupStatus, std::string> Group::status() const {
    AX_VDEC_GRP_STATUS_T s{};
    if (auto ok = check_status("AX_VDEC_QueryStatus", AX_VDEC_QueryStatus(id_, &s)); !ok) {
        return std::unexpected(std::move(ok).error());
    }
    const auto& e = s.stVdecDecErr;
    GroupStatus out{
        .payload               = payload_from_sdk(s.enCodecType).value_or(payload_),
        .pending_stream_bytes  = s.u32LeftStreamBytes,
        .pending_stream_frames = s.u32LeftStreamFrames,
        .pending_pictures      = {},
        .receiving             = s.bStartRecvStream == AX_TRUE ? GroupStatus::Receiving::started
                                                               : GroupStatus::Receiving::stopped,
        .received_frames       = s.u32RecvStreamFrames,
        .decoded_frames        = s.u32DecodeStreamFrames,
        .picture               = {s.u32PicWidth, s.u32PicHeight},
        .input_fifo = s.bInputFifoIsFull == AX_TRUE ? GroupStatus::InputFifo::full : GroupStatus::InputFifo::has_room,
        .errors     = {e.s32FormatErr, e.s32PicSizeErrSet, e.s32StreamUnsprt, e.s32PackErr, e.s32RefErrSet,
                       e.s32PicBufSizeErrSet, e.s32StreamSizeOver, e.s32VdecStreamNotRelease},
    };
    std::ranges::copy(std::span{s.u32LeftPics}.first(out.pending_pictures.size()), out.pending_pictures.begin());
    return out;
}

std::expected<void, std::string> Group::reset() const { return check_status("AX_VDEC_ResetGrp", AX_VDEC_ResetGrp(id_)); }

std::expected<GroupAttributes, std::string> Group::attributes() const {
    AX_VDEC_GRP_ATTR_T a{};
    if (auto ok = check_status("AX_VDEC_GetGrpAttr", AX_VDEC_GetGrpAttr(id_, &a)); !ok) {
        return std::unexpected(std::move(ok).error());
    }
    const auto payload = payload_from_sdk(a.enCodecType);
    if (!payload || a.enInputMode < AX_VDEC_INPUT_MODE_NAL || a.enInputMode >= AX_VDEC_INPUT_MODE_BUTT ||
        a.enInputMode == AX_VDEC_INPUT_MODE_SLICE) {
        return std::unexpected(std::format("SDK reported codec {} input mode {}", static_cast<int>(a.enCodecType),
                                           static_cast<int>(a.enInputMode)));
    }
    return GroupAttributes{*payload, static_cast<InputMode>(a.enInputMode), {a.u32MaxPicWidth, a.u32MaxPicHeight},
                           a.u32StreamBufSize, a.u32RefNum};
}

std::expected<void, std::string> Group::set_attributes(const GroupAttributes& attributes) const {
    if (attributes.payload != payload_) {
        return std::unexpected(std::string{"a group's payload cannot change"});
    }
    AX_VDEC_GRP_ATTR_T a{};
    if (auto ok = check_status("AX_VDEC_GetGrpAttr", AX_VDEC_GetGrpAttr(id_, &a)); !ok) {
        return ok;
    }
    a.enInputMode      = static_cast<AX_VDEC_INPUT_MODE_E>(std::to_underlying(attributes.input));
    a.u32MaxPicWidth   = attributes.max_picture.width;
    a.u32MaxPicHeight  = attributes.max_picture.height;
    a.u32StreamBufSize = attributes.stream_buffer_bytes;
    a.u32RefNum        = attributes.reference_frames;
    return check_status("AX_VDEC_SetGrpAttr", AX_VDEC_SetGrpAttr(id_, &a));
}

std::expected<GroupParams, std::string> Group::params() const {
    AX_VDEC_GRP_PARAM_T p{};
    if (auto ok = check_status("AX_VDEC_GetGrpParam", AX_VDEC_GetGrpParam(id_, &p)); !ok) {
        return std::unexpected(std::move(ok).error());
    }
    const auto& v = p.stVdecVideoParam;
    if (v.enOutputOrder < AX_VDEC_OUTPUT_ORDER_DISP || v.enOutputOrder >= AX_VDEC_OUTPUT_ORDER_BUTT ||
        v.enVdecMode < VIDEO_DEC_MODE_IPB || v.enVdecMode >= VIDEO_DEC_MODE_BUTT) {
        return std::unexpected(std::string{"SDK reported out-of-range group parameters"});
    }
    return GroupParams{static_cast<OutputOrder>(v.enOutputOrder), static_cast<DecodeMode>(v.enVdecMode),
                       p.f32SrcFrmRate};
}

std::expected<void, std::string> Group::set_params(const GroupParams& params) const {
    const AX_VDEC_GRP_PARAM_T p = to_sdk(params);
    return check_status("AX_VDEC_SetGrpParam", AX_VDEC_SetGrpParam(id_, &p));
}

std::expected<DisplayMode, std::string> Group::display_mode() const {
    AX_VDEC_DISPLAY_MODE_E mode{};
    if (auto ok = check_status("AX_VDEC_GetDisplayMode", AX_VDEC_GetDisplayMode(id_, &mode)); !ok) {
        return std::unexpected(std::move(ok).error());
    }
    return mode == AX_VDEC_DISPLAY_MODE_PLAYBACK ? DisplayMode::playback : DisplayMode::preview;
}

std::expected<void, std::string> Group::set_display_mode(DisplayMode mode) const {
    return check_status("AX_VDEC_SetDisplayMode",
                        AX_VDEC_SetDisplayMode(id_, static_cast<AX_VDEC_DISPLAY_MODE_E>(std::to_underlying(mode))));
}

std::expected<StreamBufferInfo, std::string> Group::stream_buffer() const {
    AX_VDEC_STREAM_BUF_INFO_T i{};
    return check_status("AX_VDEC_GetStreamBufInfo", AX_VDEC_GetStreamBufInfo(id_, &i)).transform([&i] {
        return StreamBufferInfo{PhysAddr{i.phyStart}, i.totalSize,  i.readAbleSize,
                                i.writeAbleSize,     i.readOffset, i.writeOffset};
    });
}

std::expected<Vui, std::string> Group::vui() const {
    AX_VDEC_VUI_PARAM_T v{};
    return check_status("AX_VDEC_GetVuiParam", AX_VDEC_GetVuiParam(id_, &v)).transform([&v] { return from_sdk(v); });
}

namespace {

struct UserDataLease {
    UserDataLease(std::shared_ptr<const void> keep, AX_VDEC_GRP id, const AX_VDEC_USERDATA_T& data) noexcept
        : keep{std::move(keep)}, id{id}, data{data} {}
    UserDataLease(const UserDataLease&)            = delete;
    UserDataLease& operator=(const UserDataLease&) = delete;
    ~UserDataLease() {
        if (const AX_S32 s = AX_VDEC_ReleaseUserData(id, &data); s != 0) {
            report_teardown_failure("AX_VDEC_ReleaseUserData", s);
        }
    }
    std::shared_ptr<const void> keep;
    AX_VDEC_GRP id;
    AX_VDEC_USERDATA_T data;
};

struct UserPictureState {
    UserPictureState(std::shared_ptr<const void> keep, AX_VDEC_GRP id, std::array<std::optional<Frame>, 3> frames) noexcept
        : keep{std::move(keep)}, id{id}, frames{std::move(frames)} {}
    UserPictureState(const UserPictureState&)            = delete;
    UserPictureState& operator=(const UserPictureState&) = delete;
    ~UserPictureState() {
        if (const AX_S32 s = AX_VDEC_DisableUserPic(id); s != 0) {
            report_teardown_failure("AX_VDEC_DisableUserPic", s);
        }
    }
    std::shared_ptr<const void> keep;
    AX_VDEC_GRP id;
    std::array<std::optional<Frame>, 3> frames; // the SDK reads them while enabled
};

} // namespace

std::expected<std::optional<UserData>, std::string> Group::user_data() const {
    AX_VDEC_USERDATA_T d{};
    const AX_S32 status = AX_VDEC_GetUserData(id_, &d);
    if (status != 0 && (empty_or_timeout(status) || error_of(status) == AX_ERR_UNEXIST)) {
        return std::nullopt;
    }
    if (auto ok = check_status("AX_VDEC_GetUserData", status); !ok) {
        return std::unexpected(std::move(ok).error());
    }
    if (d.bValid != AX_TRUE || d.pu8Addr == nullptr || d.u32Len == 0) {
        if (d.bValid == AX_TRUE) {
            (void)AX_VDEC_ReleaseUserData(id_, &d);
        }
        return std::nullopt;
    }
    auto lease = std::make_shared<const UserDataLease>(state_, id_, d);
    UserData out{lease};
    const auto& held = lease->data;
#pragma clang unsafe_buffer_usage begin
    out.bytes_ = std::span{reinterpret_cast<const std::byte*>(held.pu8Addr), held.u32Len};
#pragma clang unsafe_buffer_usage end
    std::size_t offset = 0;
    for (const AX_U32 len : std::span{held.u32DataLen}.first(std::min<std::size_t>(held.u32UserDataCnt, AX_MAX_VDEC_USER_DATA_CNT))) {
        if (offset + len > out.bytes_.size()) {
            return std::unexpected(std::string{"AX_VDEC_GetUserData reported units beyond its data"});
        }
        out.units_.push_back(out.bytes_.subspan(offset, len));
        offset += len;
    }
    return out;
}

std::expected<UserPicture, std::string>
    Group::show_user_picture(const std::array<std::optional<Frame>, 3>& pictures, UserPictureTiming timing) const {
    AX_VDEC_USRPIC_T pic{};
    pic.bInstant = ax_bool(timing == UserPictureTiming::instant);
    const std::span infos{pic.stFrmInfo};
    const std::span enable{pic.bEnable};
    for (std::size_t c = 0; c < pictures.size(); ++c) {
        if (const auto& f = pictures.at(c)) {
            infos[c] = sdk::to_sdk_info(*f);
            if (infos[c].stVFrame.u32BlkId[0] == 0) {
                // ILLEGAL_PARAM from the SDK otherwise (measured on AX650).
                return std::unexpected(std::format("user picture for channel {} is not in a pool block", c));
            }
            infos[c].enModId = AX_ID_VDEC;
            infos[c].bEndOfStream = AX_TRUE; // as the SDK sample fills it
            enable[c]             = AX_TRUE;
        }
    }
    // As the SDK sample does: disable before setting.
    if (auto ok = check_status("AX_VDEC_DisableUserPic", AX_VDEC_DisableUserPic(id_)); !ok) {
        return std::unexpected(std::move(ok).error());
    }
    if (auto ok = check_status("AX_VDEC_SetUserPic", AX_VDEC_SetUserPic(id_, &pic)); !ok) {
        return std::unexpected(std::move(ok).error());
    }
    if (auto ok = check_status("AX_VDEC_EnableUserPic", AX_VDEC_EnableUserPic(id_)); !ok) {
        return std::unexpected(std::move(ok).error());
    }
    return UserPicture{std::make_shared<const UserPictureState>(state_, id_, pictures)};
}

// --- Decoding ----------------------------------------------------------------------------------

std::expected<Delivery, std::string>
    Decoding::send(std::span<const std::byte> packet, const Packet& meta, Timeout timeout) const {
    if (packet.empty() || packet.size() > std::numeric_limits<AX_U32>::max()) {
        return std::unexpected(std::format("packet of {} bytes", packet.size()));
    }
    AX_VDEC_STREAM_T s{};
    s.u64PTS           = static_cast<AX_U64>(meta.pts.time_since_epoch().count());
    s.u64PrivateData   = meta.private_data;
    s.u64UserData      = meta.user_data;
    s.bEndOfFrame      = ax_bool(meta.end == FrameEnd::complete);
    s.u32StreamPackLen = static_cast<AX_U32>(packet.size());
    // The SDK copies the packet into its stream buffer; it only reads it.
    s.pu8Addr = const_cast<AX_U8*>(reinterpret_cast<const AX_U8*>(packet.data()));
    const AX_S32 status = AX_VDEC_SendStream(state_->group->id, &s, timeout.sdk_milliseconds());
    if (status != 0 && full_or_timeout(status)) {
        return Delivery::queue_full;
    }
    return check_status("AX_VDEC_SendStream", status).transform([] { return Delivery::accepted; });
}

std::expected<Delivery, std::string> Decoding::finish(Timeout timeout) const {
    AX_VDEC_STREAM_T s{};
    s.bEndOfStream      = AX_TRUE;
    const AX_S32 status = AX_VDEC_SendStream(state_->group->id, &s, timeout.sdk_milliseconds());
    if (status != 0 && full_or_timeout(status)) {
        return Delivery::queue_full;
    }
    return check_status("AX_VDEC_SendStream", status).transform([] { return Delivery::accepted; });
}

// --- Channel ------------------------------------------------------------------------------------

namespace {

struct FrameLease {
    FrameLease(std::shared_ptr<const void> keep, AX_VDEC_GRP grp, AX_VDEC_CHN chn, const AX_VIDEO_FRAME_INFO_T& frame) noexcept
        : keep{std::move(keep)}, grp{grp}, chn{chn}, frame{frame} {}
    FrameLease(const FrameLease&)            = delete;
    FrameLease& operator=(const FrameLease&) = delete;
    ~FrameLease() {
        if (const AX_S32 s = AX_VDEC_ReleaseChnFrame(grp, chn, &frame); s != 0) {
            report_teardown_failure("AX_VDEC_ReleaseChnFrame", s);
        }
    }
    std::shared_ptr<const void> keep; // the group
    AX_VDEC_GRP grp;
    AX_VDEC_CHN chn;
    AX_VIDEO_FRAME_INFO_T frame;
};

struct Paused {
    Paused(std::shared_ptr<const void> keep, AX_VDEC_GRP grp, AX_VDEC_CHN chn) noexcept
        : keep{std::move(keep)}, grp{grp}, chn{chn} {}
    Paused(const Paused&)            = delete;
    Paused& operator=(const Paused&) = delete;
    ~Paused() {
        if (const AX_S32 s = AX_VDEC_EnableChn(grp, chn); s != 0) {
            report_teardown_failure("AX_VDEC_EnableChn", s);
        }
    }
    std::shared_ptr<const void> keep;
    AX_VDEC_GRP grp;
    AX_VDEC_CHN chn;
};

} // namespace

ModuleChannel Channel::endpoint() const noexcept {
    const bool jpeg = payload_ == Payload::jpeg || payload_ == Payload::mjpeg;
    return {.module  = jpeg ? Module::jdec : Module::vdec,
            .group   = static_cast<std::uint16_t>(group_id_),
            .channel = index_};
}

std::expected<std::optional<Decoded>, std::string> Channel::receive(Timeout timeout) const {
    const auto& group = *std::static_pointer_cast<const Group::State>(group_);
    AX_VIDEO_FRAME_INFO_T info{};
    const AX_S32 status = AX_VDEC_GetChnFrame(group_id_, index_, &info, timeout.sdk_milliseconds());
    if (status != 0 && empty_or_timeout(status)) {
        return std::nullopt;
    }
    if (status != 0 && error_of(status) == AX_ERR_FLOW_END) {
        // After the end-of-stream packet: nothing to release (measured on AX650).
        return Decoded::end_of_stream();
    }
    if (auto ok = check_status("AX_VDEC_GetChnFrame", status); !ok) {
        return std::unexpected(std::move(ok).error());
    }
    auto lease = std::make_shared<const FrameLease>(group_, group_id_, index_, info);
    return sdk::adopt(group.vdec.sys(), info, std::move(lease)).transform([](Frame f) {
        return std::optional{Decoded::picture(std::move(f))};
    });
}

std::expected<ChannelOutput, std::string> Channel::output() const {
    AX_VDEC_CHN_ATTR_T a{};
    if (auto ok = check_status("AX_VDEC_GetChnAttr", AX_VDEC_GetChnAttr(group_id_, index_, &a)); !ok) {
        return std::unexpected(std::move(ok).error());
    }
    return from_sdk(a);
}

std::expected<void, std::string> Channel::set_output(const ChannelOutput& output) const {
    const auto& group = *std::static_pointer_cast<const Group::State>(group_);
    AX_VDEC_CHN_ATTR_T current{};
    if (auto ok = check_status("AX_VDEC_GetChnAttr", AX_VDEC_GetChnAttr(group_id_, index_, &current)); !ok) {
        return ok;
    }
    AX_VDEC_CHN_ATTR_T a = to_sdk(output, group.outputs.at(index_)->buffers, payload_);
    a.u32FrameBufCnt     = current.u32FrameBufCnt;
    a.u32FrameBufSize    = std::max(a.u32FrameBufSize, current.u32FrameBufSize);
    return check_status("AX_VDEC_SetChnAttr", AX_VDEC_SetChnAttr(group_id_, index_, &a));
}

std::expected<ChannelPause, std::string> Channel::pause() const {
    if (auto ok = check_status("AX_VDEC_DisableChn", AX_VDEC_DisableChn(group_id_, index_)); !ok) {
        return std::unexpected(std::move(ok).error());
    }
    return ChannelPause{std::make_shared<const Paused>(group_, group_id_, index_)};
}

} // namespace axera::vdec
