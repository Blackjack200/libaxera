#pragma once

#include <axera/frame/frame.hpp>
#include <axera/sys/cmm.hpp>
#include <axera/sys/module.hpp>
#include <axera/sys/sys.hpp>
#include <axera/sys/timeout.hpp>
#include <axera/venc/types.hpp>

#include <cstddef>
#include <cstdint>
#include <expected>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace axera::venc {

/// Clock of the video encoder block (`AX_VENC_HW_CLK_E`).
enum class HardwareClock : std::uint8_t { mhz624, mhz500, mhz400 };

enum class SchedulingPolicy : std::uint8_t { other, fifo, round_robin };
struct ThreadScheduling {
    SchedulingPolicy policy;
    std::uint32_t priority; // [1, 99]
    friend constexpr bool operator==(ThreadScheduling, ThreadScheduling) = default;
};

/// Module-wide settings (`AX_VENC_MOD_ATTR_T`). The module is initialised
/// once per process, for every codec; later `acquire`s must ask for the same
/// options.
struct VencOptions {
    std::uint32_t threads                         = 1; // [1, 9], encoding threads for all channels
    std::optional<ThreadScheduling> scheduling    = std::nullopt; // nullopt: inherit from the caller
    friend constexpr bool operator==(const VencOptions&, const VencOptions&) = default;
};

/// The encoder module (`AX_VENC_Init` / `Deinit`). A shared handle; every
/// channel keeps it alive.
class Venc {
public:
    [[nodiscard]] static std::expected<Venc, std::string> acquire(const Sys& sys, const VencOptions& options = {});

    Venc(const Venc&)            = default;
    Venc& operator=(const Venc&) = default;
    ~Venc()                      = default;

    [[nodiscard]] const Sys& sys() const noexcept { return sys_; }

    /// Clock of the H.264/H.265 block (`AX_VENC_GetModParam` / `SetModParam`
    /// for `AX_VENC_VIDEO_ENCODER`). Setting it changes the clock for every
    /// process on the chip. The JPEG block's parameters answer NOT_SUPPORT
    /// with the module initialised for all codecs (measured on AX650), so
    /// they are not offered.
    [[nodiscard]] std::expected<HardwareClock, std::string> hardware_clock() const;
    [[nodiscard]] std::expected<void, std::string> set_hardware_clock(HardwareClock clock) const;

    /// Encode `src` (cropped by its `meta().crop`, if any) into `out` as one
    /// JPEG (`AX_VENC_JpegEncodeOneFrame`), optionally embedding a
    /// `thumbnail`-sized preview. The encoded image: the front of `out`.
    template <Caching C>
    [[nodiscard]] std::expected<CmmBuffer<C>, std::string> encode_jpeg(
        const Frame& src, const CmmBuffer<C>& out, const JpegParams& params,
        std::optional<Size> thumbnail = std::nullopt) const;

    /// The preview embedded by `encode_jpeg` (`AX_VENC_JpegGetThumbnail`).
    /// `nullopt` when `jpeg` has none.
    [[nodiscard]] std::expected<std::optional<std::vector<std::byte>>, std::string>
        jpeg_thumbnail(std::span<const std::byte> jpeg) const;

private:
    Venc(const Sys& sys, std::shared_ptr<const void> use) noexcept : sys_{sys}, use_{std::move(use)} {}

    [[nodiscard]] std::expected<std::uint32_t, std::string> encode_jpeg_into(
        const Frame& src, PhysAddr out_phys, std::span<std::byte> out, Caching caching, const JpegParams& params,
        std::optional<Size> thumbnail) const;

    Sys sys_;
    std::shared_ptr<const void> use_;
};

/// Class of an encoded picture (`AX_VENC_PICTURE_CODING_TYPE_E`).
enum class PictureType : std::uint8_t { intra, predicted, bidirectional, virtual_intra, not_coded };

/// One unit inside a stream packet: an H.264/H.265 NAL unit (`type` is its
/// `nal_unit_type`) or a JPEG pack (`AX_JPEGE_PACK_TYPE_E`).
struct Nalu {
    std::uint32_t type;
    std::uint32_t offset; // from the start of the packet
    std::uint32_t length;
    friend constexpr bool operator==(Nalu, Nalu) = default;
};

/// An encoded packet lent by a channel (`AX_VENC_GetStream`), returned to it
/// (`AX_VENC_ReleaseStream`) with the last copy. Its bytes live in the
/// channel's stream buffer and are valid while any copy is alive.
class Stream {
public:
    Stream(const Stream&)            = default;
    Stream& operator=(const Stream&) = default;
    ~Stream()                        = default;

    [[nodiscard]] std::span<const std::byte> bytes() const noexcept { return bytes_; }
    [[nodiscard]] PhysAddr phys() const noexcept { return phys_; }
    [[nodiscard]] Payload payload() const noexcept { return payload_; }
    [[nodiscard]] PictureType picture_type() const noexcept { return picture_type_; }
    [[nodiscard]] PtsClock::time_point pts() const noexcept { return pts_; }
    /// Sequence number and user data of the frame this packet encodes.
    [[nodiscard]] std::uint64_t sequence() const noexcept { return sequence_; }
    [[nodiscard]] std::uint64_t user_data() const noexcept { return user_data_; }
    [[nodiscard]] std::uint32_t temporal_id() const noexcept { return temporal_id_; }
    [[nodiscard]] std::span<const Nalu> nalus() const noexcept { return nalus_; }

private:
    friend class Channel;
    explicit Stream(std::shared_ptr<const void> lease) noexcept : lease_{std::move(lease)} {}

    std::shared_ptr<const void> lease_;
    std::span<const std::byte> bytes_;
    PhysAddr phys_{};
    Payload payload_           = Payload::h264;
    PictureType picture_type_  = PictureType::intra;
    PtsClock::time_point pts_{};
    std::uint64_t sequence_    = 0;
    std::uint64_t user_data_   = 0;
    std::uint32_t temporal_id_ = 0;
    std::vector<Nalu> nalus_;
};

/// How the values handed to `QpMap::from_blocks` read.
enum class QpKind : std::uint8_t { delta, absolute };

/// A block flag whose meaning the channel's `QpMapMeta::flags` gives: under
/// `QpMapFlags::skip` a marked block is coded as skipped (a copy of the
/// reference picture), under `QpMapFlags::ipcm` it is stored uncompressed.
/// The SDK sample restricts the unit of such maps: skip in 64/32 px (H.265)
/// or 64/32/16 px (H.264), IPCM in 64 px (H.265) or 16 px (H.264).
enum class BlockMark : std::uint8_t { none, marked };

/// One `unit`-sized block of a QP map.
struct QpBlock {
    std::int8_t qp;
    BlockMark mark = BlockMark::none;
    friend constexpr bool operator==(QpBlock, QpBlock) = default;
};

/// A per-frame QP map in the encoder's memory layout: one byte per 8x8
/// block, blocks grouped by coding tree unit (16x16 for H.264, 64x64 for
/// H.265), bit 0 marking an absolute value, bits 1..6 holding the value and
/// bit 7 the block mark.
class QpMap {
public:
    /// Encode `values`, one per `unit`-sized block of the picture in raster
    /// order (`ceil(width / unit) * ceil(height / unit)` of them, after
    /// padding the picture to whole coding units): absolute QPs in [0, 51]
    /// or deltas in [-31, 32], as `kind` says.
    [[nodiscard]] static std::expected<QpMap, std::string> from_blocks(
        const Sys& sys, Payload codec, Size picture, QpMapUnit unit, QpKind kind,
        std::span<const std::int8_t> values);

    /// As above, each block also carrying its mark.
    [[nodiscard]] static std::expected<QpMap, std::string> from_blocks(
        const Sys& sys, Payload codec, Size picture, QpMapUnit unit, QpKind kind,
        std::span<const QpBlock> blocks);

    /// A map the caller laid out; `memory` must stay as filled while in use.
    template <Caching C>
    [[nodiscard]] static QpMap raw(const CmmBuffer<C>& memory) {
        CmmBuffer<C> keep = memory;
        return QpMap{keep.phys(), keep.bytes(), std::make_shared<const CmmBuffer<C>>(keep)};
    }

    /// Bytes a map for `picture` occupies.
    [[nodiscard]] static std::uint32_t bytes_for(Payload codec, Size picture) noexcept;

    [[nodiscard]] PhysAddr phys() const noexcept { return phys_; }
    [[nodiscard]] std::size_t size() const noexcept { return bytes_.size(); }

private:
    friend class Encoding;

    QpMap(PhysAddr phys, std::span<std::byte> bytes, std::shared_ptr<const void> memory) noexcept
        : phys_{phys}, bytes_{bytes}, memory_{std::move(memory)} {}

    PhysAddr phys_;
    std::span<std::byte> bytes_;        // CPU view, passed with the physical address as the sample does
    std::shared_ptr<const void> memory_; // keeps `bytes_` mapped
};

/// Per-frame additions for `Encoding::send` (`AX_USER_FRAME_INFO_T`). The
/// SDK's per-frame type (`enFrameType`) is not offered: a frame sent as IDR
/// came out as a P frame under CBR and QP-map rate control alike (measured on
/// AX650); use `VideoChannel::request_idr`.
struct FrameControl {
    std::optional<QpMap> qp_map        = std::nullopt; // needs a rate control with a QP map
    std::uint32_t block_start_qp       = 0;            // QP of the first 16x16 block, QP-map mode
    std::optional<Exif> exif           = std::nullopt; // JPEG channels
};

class Encoding;

/// What every encoder channel can do. Obtained as a `VideoChannel` or `JpegChannel`.
class Channel {
public:
    Channel(const Channel&)            = default;
    Channel& operator=(const Channel&) = default;
    ~Channel()                         = default;

    [[nodiscard]] std::int32_t sdk_id() const noexcept { return id_; }
    [[nodiscard]] Payload payload() const noexcept;

    /// The channel as a link sink (its settings must say `Input::linked`).
    [[nodiscard]] ModuleChannel endpoint() const noexcept;

    /// Start accepting frames (`AX_VENC_StartRecvFrame`); stopped
    /// (`StopRecvFrame`) with the last copy of the handle. While one is
    /// alive, `start` returns it again. The SDK's frame-count limit is not
    /// offered: it is not enforced (measured on AX650: a limit of 2 encoded
    /// every frame sent).
    [[nodiscard]] std::expected<Encoding, std::string> start() const;

    /// The next encoded packet (`AX_VENC_GetStream`); `nullopt` on timeout.
    [[nodiscard]] std::expected<std::optional<Stream>, std::string> receive(Timeout timeout) const;

    /// Drop queued frames and packets (`AX_VENC_ResetChn`); refused while encoding.
    [[nodiscard]] std::expected<void, std::string> reset() const;

    [[nodiscard]] std::expected<ChannelStatus, std::string> status() const;
    [[nodiscard]] std::expected<StreamBufferInfo, std::string> stream_buffer() const;

    /// User data inserted into the stream (SEI for video, APP for JPEG);
    /// `nullopt` stops inserting it (`AX_VENC_SetUsrData` / `GetUsrData`).
    [[nodiscard]] std::expected<void, std::string> set_user_data(std::optional<std::span<const std::byte>> data) const;
    [[nodiscard]] std::expected<std::optional<std::vector<std::byte>>, std::string> user_data() const;

    /// Slices of `rows` coding-unit rows each; `nullopt`: one slice per picture.
    [[nodiscard]] std::expected<void, std::string> set_slice_split(std::optional<std::uint32_t> rows) const;
    [[nodiscard]] std::expected<std::optional<std::uint32_t>, std::string> slice_split() const;

protected:
    struct State;
    Channel(std::shared_ptr<const State> state, std::int32_t id) noexcept : state_{std::move(state)}, id_{id} {}

    std::shared_ptr<const State> state_;
    std::int32_t id_;

private:
    friend class Encoding;
    friend class SelectGroup;
};

/// An H.264/H.265 channel (`AX_VENC_CreateChn` / `CreateChnEx` / `DestroyChn`). A shared handle.
class VideoChannel : public Channel {
public:
    [[nodiscard]] static std::expected<VideoChannel, std::string> create(const Venc& venc, const VideoChannelConfig& config);
    [[nodiscard]] static std::expected<VideoChannel, std::string>
        create_at(const Venc& venc, std::int32_t id, const VideoChannelConfig& config);

    /// `AX_VENC_GetChnAttr` / `SetChnAttr` (resolution, rate control, GOP, ...).
    /// The codec cannot change.
    [[nodiscard]] std::expected<VideoChannelConfig, std::string> config() const;
    [[nodiscard]] std::expected<void, std::string> set_config(const VideoChannelConfig& config) const;

    [[nodiscard]] std::expected<VideoRateParams, std::string> rate_params() const;
    [[nodiscard]] std::expected<void, std::string> set_rate_params(const VideoRateParams& params) const;

    [[nodiscard]] std::expected<std::optional<Roi>, std::string> roi(RoiSlot slot) const;
    [[nodiscard]] std::expected<void, std::string> set_roi(RoiSlot slot, std::optional<Roi> roi) const;

    /// `AX_VENC_GetVuiParam` / `SetVuiParam`. Measured on AX650 (H.264, by
    /// parsing the SPS): `get` returns what was set, but the stream carries
    /// no aspect ratio, and its timing is 1/(2 x frame rate) whatever was
    /// asked; the video-signal fields (range, colour) are written as set.
    [[nodiscard]] std::expected<Vui, std::string> vui() const;
    [[nodiscard]] std::expected<void, std::string> set_vui(const Vui& vui) const;

    [[nodiscard]] std::expected<std::optional<RateJam>, std::string> rate_jam() const;
    [[nodiscard]] std::expected<void, std::string> set_rate_jam(std::optional<RateJam> jam) const;

    [[nodiscard]] std::expected<std::optional<SuperFrame>, std::string> super_frame() const;
    [[nodiscard]] std::expected<void, std::string> set_super_frame(std::optional<SuperFrame> strategy) const;

    [[nodiscard]] std::expected<std::optional<IntraRefresh>, std::string> intra_refresh() const;
    [[nodiscard]] std::expected<void, std::string> set_intra_refresh(std::optional<IntraRefresh> refresh) const;

    /// Make an upcoming frame an IDR (`AX_VENC_RequestIDR`).
    [[nodiscard]] std::expected<void, std::string> request_idr(IdrTiming timing) const;

private:
    VideoChannel(std::shared_ptr<const State> state, std::int32_t id) noexcept : Channel{std::move(state), id} {}
};

/// A JPEG or motion-JPEG channel. A shared handle.
class JpegChannel : public Channel {
public:
    [[nodiscard]] static std::expected<JpegChannel, std::string> create(const Venc& venc, const JpegChannelConfig& config);
    [[nodiscard]] static std::expected<JpegChannel, std::string>
        create_at(const Venc& venc, std::int32_t id, const JpegChannelConfig& config);

    [[nodiscard]] std::expected<JpegChannelConfig, std::string> config() const;
    [[nodiscard]] std::expected<void, std::string> set_config(const JpegChannelConfig& config) const;

    [[nodiscard]] std::expected<JpegParams, std::string> jpeg_params() const;
    [[nodiscard]] std::expected<void, std::string> set_jpeg_params(const JpegParams& params) const;

    /// Motion-JPEG channels only.
    [[nodiscard]] std::expected<MjpegRateParams, std::string> rate_params() const;
    [[nodiscard]] std::expected<void, std::string> set_rate_params(const MjpegRateParams& params) const;

private:
    JpegChannel(std::shared_ptr<const State> state, std::int32_t id) noexcept : Channel{std::move(state), id} {}
};

/// A channel that accepts frames (see `Channel::start`). Frames sent are kept
/// alive by the channel until the packet encoding them has been received,
/// or the channel is reset or destroyed.
class Encoding {
public:
    Encoding(const Encoding&)            = default;
    Encoding& operator=(const Encoding&) = default;
    ~Encoding()                          = default;

    /// Queue a frame (`AX_VENC_SendFrame`); a full input queue after
    /// `timeout` is `Delivery::queue_full`.
    [[nodiscard]] std::expected<Delivery, std::string> send(const Frame& frame, Timeout timeout) const;

    /// With per-frame overrides (`AX_VENC_SendFrameEx`).
    [[nodiscard]] std::expected<Delivery, std::string>
        send(const Frame& frame, const FrameControl& control, Timeout timeout) const;

private:
    friend class Channel;
    struct State;
    explicit Encoding(std::shared_ptr<const State> state) noexcept : state_{std::move(state)} {}
    std::shared_ptr<const State> state_;
};

/// A channel with a pending packet, as reported by `SelectGroup::wait`.
struct ReadyChannel {
    std::int32_t channel;
    Payload payload;
    friend constexpr bool operator==(ReadyChannel, ReadyChannel) = default;
};

/// While alive, the channel belongs to the group (`AX_VENC_SelectGrpAddChn` /
/// `SelectGrpDeleteChn`).
class SelectMembership {
public:
    SelectMembership(const SelectMembership&)            = default;
    SelectMembership& operator=(const SelectMembership&) = default;
    ~SelectMembership()                                  = default;

private:
    friend class SelectGroup;
    explicit SelectMembership(std::shared_ptr<const void> state) noexcept : state_{std::move(state)} {}
    std::shared_ptr<const void> state_;
};

/// A set of channels to wait on together (`AX_VENC_SelectGrp`). The SDK
/// numbers groups [0, 32) process-wide and the caller picks the number;
/// `create` refuses one this process already holds. Emptied
/// (`AX_VENC_SelectClearGrp`) on creation and with the last copy.
class SelectGroup {
public:
    static constexpr std::uint8_t max_groups = 32;

    [[nodiscard]] static std::expected<SelectGroup, std::string> create(const Venc& venc, std::uint8_t id);

    SelectGroup(const SelectGroup&)            = default;
    SelectGroup& operator=(const SelectGroup&) = default;
    ~SelectGroup()                             = default;

    [[nodiscard]] std::uint8_t id() const noexcept { return id_; }

    [[nodiscard]] std::expected<SelectMembership, std::string> add(const Channel& channel) const;

    /// Channel ids in the group (`AX_VENC_SelectGrpQuery`).
    [[nodiscard]] std::expected<std::vector<std::int32_t>, std::string> members() const;

    /// Channels with pending packets; `nullopt` on timeout.
    [[nodiscard]] std::expected<std::optional<std::vector<ReadyChannel>>, std::string> wait(Timeout timeout) const;

private:
    struct State;
    SelectGroup(std::shared_ptr<const State> state, std::uint8_t id) noexcept : state_{std::move(state)}, id_{id} {}
    std::shared_ptr<const State> state_;
    std::uint8_t id_;
};

extern template std::expected<CmmBuffer<Caching::uncached>, std::string> Venc::encode_jpeg(
    const Frame&, const CmmBuffer<Caching::uncached>&, const JpegParams&, std::optional<Size>) const;
extern template std::expected<CmmBuffer<Caching::cached>, std::string> Venc::encode_jpeg(
    const Frame&, const CmmBuffer<Caching::cached>&, const JpegParams&, std::optional<Size>) const;

} // namespace axera::venc
