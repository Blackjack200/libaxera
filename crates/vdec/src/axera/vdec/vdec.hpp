#pragma once

#include <axera/frame/format.hpp>
#include <axera/frame/frame.hpp>
#include <axera/sys/cmm.hpp>
#include <axera/sys/module.hpp>
#include <axera/sys/sys.hpp>
#include <axera/sys/timeout.hpp>
#include <axera/vdec/types.hpp>

#include <array>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace axera::vdec {

/// Which decoders the module brings up (`AX_VDEC_ENABLE_MOD_E`).
enum class Decoders : std::uint8_t { all, video, jpeg };
enum class Multicore : std::uint8_t { off, on };

/// Module-wide settings (`AX_VDEC_MOD_ATTR_T`). The module is initialised
/// once per process; later `acquire`s must ask for the same options.
struct VdecOptions {
    std::uint32_t max_groups           = 16; // [1, 164]
    Decoders decoders                  = Decoders::all;
    Multicore multicore                = Multicore::off; // H.264/H.265
    std::uint8_t jpeg_virtual_channel  = 0; // 0: none; 1/2: JPEG channel 0 also shows as that channel
    friend constexpr bool operator==(const VdecOptions&, const VdecOptions&) = default;
};

/// Layouts `Vdec::decode_jpeg` produces. Of the others tried on AX650, I420
/// answers NOT_SUPPORT and YUV400 ILLEGAL_PARAM.
enum class JpegOutput : std::uint8_t { nv12, nv21 };

/// A group with decoded pictures waiting, as reported by `Vdec::ready`.
struct ReadyGroup {
    std::int32_t group;
    struct ChannelFrames {
        std::uint8_t channel;
        std::uint64_t frames;
        friend constexpr bool operator==(ChannelFrames, ChannelFrames) = default;
    };
    std::vector<ChannelFrames> channels;
};

/// The decoder module (`AX_VDEC_Init` / `Deinit`). A shared handle; every
/// group keeps it alive.
class Vdec {
public:
    [[nodiscard]] static std::expected<Vdec, std::string> acquire(const Sys& sys, const VdecOptions& options = {});

    Vdec(const Vdec&)            = default;
    Vdec& operator=(const Vdec&) = default;
    ~Vdec()                      = default;

    [[nodiscard]] const Sys& sys() const noexcept { return sys_; }

    /// Groups of this process with pictures waiting (`AX_VDEC_SelectGrp`);
    /// `nullopt` on timeout.
    [[nodiscard]] std::expected<std::optional<std::vector<ReadyGroup>>, std::string> ready(Timeout timeout) const;

    /// What the headers at the start of an H.264/H.265 stream declare
    /// (`AX_VDEC_ExtractStreamHeaderInfo`). A member because the SDK needs
    /// the module up for it (NOT_INIT otherwise, measured on AX650). The SDK
    /// refuses JPEG here (NOT_SUPPORT, measured); use `jpeg_size`.
    [[nodiscard]] std::expected<StreamInfo, std::string> stream_info(VideoCodec codec,
                                                                     std::span<const std::byte> stream) const;

    /// Decode one JPEG (`jpeg`, exactly the image's bytes) into `out`
    /// (`AX_VDEC_JpegDecodeOneFrame`). The SDK takes no output capacity, so
    /// the image size is read from the JPEG header first and `out` must hold
    /// `jpeg_output_bytes` of it. The stream needs a physical address (the
    /// SDK refuses a virtual-only one). The result: a frame over `out`,
    /// keeping it alive.
    template <Caching C, Caching D>
    [[nodiscard]] std::expected<Frame, std::string> decode_jpeg(
        const CmmBuffer<C>& jpeg, const CmmBuffer<D>& out, JpegOutput format = JpegOutput::nv12) const;

private:
    Vdec(const Sys& sys, std::shared_ptr<const void> use) noexcept : sys_{sys}, use_{std::move(use)} {}

    [[nodiscard]] std::expected<Frame, std::string> decode_jpeg_into(
        PhysAddr jpeg_phys, std::span<const std::byte> jpeg, PhysAddr out_phys, std::span<std::byte> out,
        JpegOutput format, std::shared_ptr<const void> keep) const;

    Sys sys_;
    std::shared_ptr<const void> use_;
};

/// The picture size a baseline/progressive JPEG declares (its SOF segment);
/// `nullopt` when `jpeg` has none.
[[nodiscard]] std::optional<Size> jpeg_size(std::span<const std::byte> jpeg) noexcept;

/// Bytes `Vdec::decode_jpeg` writes for a picture of `size`.
[[nodiscard]] std::uint32_t jpeg_output_bytes(Size size) noexcept;

/// Bytes one frame buffer of a channel needs (`AX_VDEC_GetPicBufferSize`),
/// for sizing user pools: `stride` (pixels) x `height` pictures of `format`.
[[nodiscard]] std::uint32_t frame_buffer_bytes(Payload payload, PixelFormat format, std::uint32_t stride,
                                               std::uint32_t height, Compression compression = Compression::none());

/// What a channel yields: a picture, or the end of the stream after
/// `Decoding::finish`.
class Decoded {
public:
    [[nodiscard]] static Decoded picture(Frame frame) { return Decoded{std::move(frame)}; }
    [[nodiscard]] static Decoded end_of_stream() { return Decoded{std::nullopt}; }

    /// `nullopt` at the end of the stream.
    [[nodiscard]] const std::optional<Frame>& frame() const noexcept { return frame_; }

private:
    explicit Decoded(std::optional<Frame> frame) : frame_{std::move(frame)} {}
    std::optional<Frame> frame_;
};

/// While alive, the channel is disabled (`AX_VDEC_DisableChn`); enabled
/// again on destruction.
class ChannelPause {
public:
    ChannelPause(const ChannelPause&)            = default;
    ChannelPause& operator=(const ChannelPause&) = default;
    ~ChannelPause()                              = default;

private:
    friend class Channel;
    explicit ChannelPause(std::shared_ptr<const void> state) noexcept : state_{std::move(state)} {}
    std::shared_ptr<const void> state_;
};

/// One output channel of a group; only obtainable for configured channels.
class Channel {
public:
    [[nodiscard]] std::uint8_t index() const noexcept { return index_; }

    /// The channel as a link source.
    [[nodiscard]] ModuleChannel endpoint() const noexcept;

    /// A decoded picture (`AX_VDEC_GetChnFrame`), returned to the channel
    /// with the frame's last copy; `nullopt` on timeout.
    [[nodiscard]] std::expected<std::optional<Decoded>, std::string> receive(Timeout timeout) const;

    /// `AX_VDEC_GetChnAttr` / `SetChnAttr`; the frame buffers stay as created.
    [[nodiscard]] std::expected<ChannelOutput, std::string> output() const;
    [[nodiscard]] std::expected<void, std::string> set_output(const ChannelOutput& output) const;

    [[nodiscard]] std::expected<ChannelPause, std::string> pause() const;

private:
    friend class Group;
    Channel(std::shared_ptr<const void> group, std::int32_t group_id, std::uint8_t index, Payload payload) noexcept
        : group_{std::move(group)}, group_id_{group_id}, index_{index}, payload_{payload} {}

    std::shared_ptr<const void> group_;
    std::int32_t group_id_;
    std::uint8_t index_;
    Payload payload_;
};

/// Decoder-owned user data found in the stream (SEI user data for video)
/// (`AX_VDEC_GetUserData`), returned (`ReleaseUserData`) with the last copy.
class UserData {
public:
    UserData(const UserData&)            = default;
    UserData& operator=(const UserData&) = default;
    ~UserData()                          = default;

    /// All user data, back to back.
    [[nodiscard]] std::span<const std::byte> bytes() const noexcept { return bytes_; }
    /// One span per user-data unit.
    [[nodiscard]] std::span<const std::span<const std::byte>> units() const noexcept { return units_; }

private:
    friend class Group;
    explicit UserData(std::shared_ptr<const void> lease) noexcept : lease_{std::move(lease)} {}
    std::shared_ptr<const void> lease_;
    std::span<const std::byte> bytes_;
    std::vector<std::span<const std::byte>> units_;
};

/// While alive, the group outputs the user pictures instead of decoded ones
/// (`AX_VDEC_SetUserPic` + `EnableUserPic`; `DisableUserPic` on destruction).
class UserPicture {
public:
    UserPicture(const UserPicture&)            = default;
    UserPicture& operator=(const UserPicture&) = default;
    ~UserPicture()                             = default;

private:
    friend class Group;
    explicit UserPicture(std::shared_ptr<const void> state) noexcept : state_{std::move(state)} {}
    std::shared_ptr<const void> state_;
};

class Decoding;

/// A decoder group (`AX_VDEC_CreateGrp` / `CreateGrpEx` + group parameters + channel
/// attributes + pools + `EnableChn`, in one step; torn down in reverse).
/// A shared handle.
class Group {
public:
    [[nodiscard]] static std::expected<Group, std::string> create(const Vdec& vdec, const GroupConfig& config);
    [[nodiscard]] static std::expected<Group, std::string>
        create_at(const Vdec& vdec, std::int32_t id, const GroupConfig& config);

    Group(const Group&)            = default;
    Group& operator=(const Group&) = default;
    ~Group()                       = default;

    [[nodiscard]] std::int32_t sdk_id() const noexcept { return id_; }
    [[nodiscard]] Payload payload() const noexcept { return payload_; }

    /// A configured channel.
    [[nodiscard]] std::optional<Channel> channel(std::size_t index) const noexcept;

    /// Start taking packets (`AX_VDEC_StartRecvStream`); stopped
    /// (`StopRecvStream`) with the last copy of the handle. While one is
    /// alive, `start` returns it again.
    [[nodiscard]] std::expected<Decoding, std::string> start() const;

    [[nodiscard]] std::expected<GroupStatus, std::string> status() const;

    /// Drop queued packets and pictures (`AX_VDEC_ResetGrp`); receiving must be stopped.
    [[nodiscard]] std::expected<void, std::string> reset() const;

    [[nodiscard]] std::expected<GroupAttributes, std::string> attributes() const;
    /// The payload cannot change.
    [[nodiscard]] std::expected<void, std::string> set_attributes(const GroupAttributes& attributes) const;

    [[nodiscard]] std::expected<GroupParams, std::string> params() const;
    [[nodiscard]] std::expected<void, std::string> set_params(const GroupParams& params) const;

    [[nodiscard]] std::expected<DisplayMode, std::string> display_mode() const;
    [[nodiscard]] std::expected<void, std::string> set_display_mode(DisplayMode mode) const;

    [[nodiscard]] std::expected<StreamBufferInfo, std::string> stream_buffer() const;

    /// The VUI of the stream decoded so far (`AX_VDEC_GetVuiParam`).
    [[nodiscard]] std::expected<Vui, std::string> vui() const;

    /// User data decoded so far; `nullopt` when there is none.
    [[nodiscard]] std::expected<std::optional<UserData>, std::string> user_data() const;

    /// Output `pictures[i]` on channel i instead of decoded pictures; channels
    /// without a picture keep their output. The frames stay alive while shown.
    /// Measured on AX650: the pictures must live in pool blocks
    /// (ILLEGAL_PARAM otherwise), and enabling is refused (NOT_PERM) unless
    /// the group has received and then stopped receiving.
    [[nodiscard]] std::expected<UserPicture, std::string>
        show_user_picture(const std::array<std::optional<Frame>, 3>& pictures, UserPictureTiming timing) const;

private:
    friend class Channel;
    friend class Decoding;
    struct State;
    [[nodiscard]] static std::expected<Group, std::string>
        create_impl(const Vdec& vdec, std::optional<std::int32_t> id, const GroupConfig& config);
    Group(std::shared_ptr<const State> state, std::int32_t id, Payload payload) noexcept
        : state_{std::move(state)}, id_{id}, payload_{payload} {}

    std::shared_ptr<const State> state_;
    std::int32_t id_;
    Payload payload_;
};

/// A group that takes packets (see `Group::start`).
class Decoding {
public:
    Decoding(const Decoding&)            = default;
    Decoding& operator=(const Decoding&) = default;
    ~Decoding()                          = default;

    /// Queue a packet (`AX_VDEC_SendStream`); the SDK copies it into its
    /// stream buffer. A full buffer after `timeout` is `Delivery::queue_full`.
    [[nodiscard]] std::expected<Delivery, std::string>
        send(std::span<const std::byte> packet, const Packet& meta, Timeout timeout) const;

    /// Signal the end of the stream: the remaining pictures are output and
    /// then each channel yields `Decoded::end_of_stream()`.
    [[nodiscard]] std::expected<Delivery, std::string> finish(Timeout timeout) const;

private:
    friend class Group;
    struct State;
    explicit Decoding(std::shared_ptr<const State> state) noexcept : state_{std::move(state)} {}
    std::shared_ptr<const State> state_;
};

extern template std::expected<Frame, std::string> Vdec::decode_jpeg(
    const CmmBuffer<Caching::uncached>&, const CmmBuffer<Caching::uncached>&, JpegOutput) const;
extern template std::expected<Frame, std::string> Vdec::decode_jpeg(
    const CmmBuffer<Caching::uncached>&, const CmmBuffer<Caching::cached>&, JpegOutput) const;
extern template std::expected<Frame, std::string> Vdec::decode_jpeg(
    const CmmBuffer<Caching::cached>&, const CmmBuffer<Caching::uncached>&, JpegOutput) const;
extern template std::expected<Frame, std::string> Vdec::decode_jpeg(
    const CmmBuffer<Caching::cached>&, const CmmBuffer<Caching::cached>&, JpegOutput) const;

} // namespace axera::vdec
