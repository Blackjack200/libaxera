#pragma once

#include <axera/frame/format.hpp>
#include <axera/frame/frame.hpp>
#include <axera/pool/pool.hpp>
#include <axera/sys/cmm.hpp>

#include <array>
#include <cstdint>
#include <memory>
#include <optional>
#include <utility>

namespace axera::vdec {

/// What a group decodes (`AX_PAYLOAD_TYPE_E`, the codec subset).
enum class Payload : std::uint8_t { h264, h265, jpeg, mjpeg };

/// The codecs whose headers `Vdec::stream_info` reads.
enum class VideoCodec : std::uint8_t { h264, h265 };

struct Size {
    std::uint32_t width;
    std::uint32_t height;
    friend constexpr bool operator==(Size, Size) = default;
};

/// How packets are cut (`AX_VDEC_INPUT_MODE_E`; values are the SDK's): one
/// NAL unit, one frame, arbitrary stream chunks, or frames split over
/// several packets. Measured on AX650: `nal` decodes single-slice pictures
/// sent unit by unit, but pictures of several slices sent slice by slice came
/// out as garbage (about 9 dB PSNR, end-of-frame flags or not); send those
/// whole. The SDK's SLICE mode did the same with slices and behaved as FRAME
/// mode with whole frames, so it is not offered.
enum class InputMode : std::uint8_t { nal = 0, frame = 1, stream = 3, compat = 4 };

enum class OutputOrder : std::uint8_t { display, decode };

/// Which pictures are decoded (`AX_VDEC_MODE_E`): all, skip B, only I, or
/// gradual decoder refresh. Measured on AX650 with `i` on an IDR-every-10
/// H.264 stream: the first IDR was output, each skipped P picture made
/// `Channel::receive` fail with the SDK's STRM_ERROR (0x81), and the second
/// IDR was not output.
enum class DecodeMode : std::uint8_t { ipb, ip, i, gdr };

/// What a group does when a channel's output queue is full (measured on
/// AX650, 20 pictures into a 4-deep queue nobody read): `preview` decodes on
/// and keeps only the newest pictures (the last 3 came out), for live
/// sources; `playback` waits for the queue to drain and loses none, for files.
enum class DisplayMode : std::uint8_t { preview, playback };

/// Run-time group parameters (`AX_VDEC_GRP_PARAM_T`).
struct GroupParams {
    OutputOrder order  = OutputOrder::display;
    DecodeMode mode    = DecodeMode::ipb;
    float source_fps   = 0.0F; // 0: unknown
    friend constexpr bool operator==(GroupParams, GroupParams) = default;
};

/// The picture a channel produces: the decoded size, a crop of it, or a
/// scaled copy (channel 1 up to 4096x4096, channel 2 up to 1920x1080).
class OutputGeometry {
public:
    enum class Mode : std::uint8_t { original, crop, scale };

    [[nodiscard]] static constexpr OutputGeometry original(Size size) noexcept {
        return OutputGeometry{Mode::original, size, 0, 0};
    }
    [[nodiscard]] static constexpr OutputGeometry crop(std::uint32_t x, std::uint32_t y, Size size) noexcept {
        return OutputGeometry{Mode::crop, size, x, y};
    }
    [[nodiscard]] static constexpr OutputGeometry scale(Size size) noexcept {
        return OutputGeometry{Mode::scale, size, 0, 0};
    }

    [[nodiscard]] constexpr Mode mode() const noexcept { return mode_; }
    [[nodiscard]] constexpr Size size() const noexcept { return size_; }
    [[nodiscard]] constexpr std::uint32_t x() const noexcept { return x_; }
    [[nodiscard]] constexpr std::uint32_t y() const noexcept { return y_; }

    friend constexpr bool operator==(OutputGeometry, OutputGeometry) = default;

private:
    constexpr OutputGeometry(Mode mode, Size size, std::uint32_t x, std::uint32_t y) noexcept
        : mode_{mode}, size_{size}, x_{x}, y_{y} {}
    Mode mode_;
    Size size_;
    std::uint32_t x_;
    std::uint32_t y_;
};

/// Compression of a channel's pictures: none, or lossy at a level in
/// [0, `Compression::max_lossy_level`]. Lossless is not offered: every
/// channel refused it (`AX_VDEC_SetChnAttr`: NOT_SUPPORT, measured on AX650).
class OutputCompression {
public:
    [[nodiscard]] static constexpr OutputCompression none() noexcept { return OutputCompression{Compression::none()}; }
    /// `nullopt` beyond `Compression::max_lossy_level`.
    [[nodiscard]] static constexpr std::optional<OutputCompression> lossy(std::uint32_t level) noexcept {
        if (const auto c = Compression::lossy(level)) {
            return OutputCompression{*c};
        }
        return std::nullopt;
    }

    /// As the channel's frames carry it (`FrameMeta::compression`).
    [[nodiscard]] constexpr Compression frames() const noexcept { return compression_; }

    friend constexpr bool operator==(OutputCompression, OutputCompression) = default;

private:
    explicit constexpr OutputCompression(Compression c) noexcept : compression_{c} {}
    Compression compression_;
};

/// What a channel's pictures look like (`AX_VDEC_CHN_ATTR_T` minus the
/// frame buffers); changeable at run time.
struct ChannelOutput {
    OutputGeometry geometry;
    PixelFormat format                       = PixelFormat::yuv420_semiplanar;
    std::uint8_t fifo_depth                  = 4;            // [0, 34]; 0 when the channel only feeds a link
    std::optional<std::uint32_t> stride      = std::nullopt; // pixels; default: rows padded to 256 bytes (H.264/H.265) or 64 (JPEG)
    std::uint32_t padding                    = 0;
    OutputCompression compression            = OutputCompression::none();
    std::optional<float> frame_rate          = std::nullopt; // output rate control, frames per second
    friend constexpr bool operator==(const ChannelOutput&, const ChannelOutput&) = default;
};

/// Where a channel's pictures are allocated: a pool the SDK makes for the
/// channel, or a user pool attached to it (`AX_VDEC_AttachPool`). A group
/// uses one kind for all its channels.
class FrameBuffers {
public:
    [[nodiscard]] static FrameBuffers private_pool(std::uint32_t count) noexcept {
        return FrameBuffers{count, 0, nullptr};
    }
    template <Caching C>
    [[nodiscard]] static FrameBuffers user(const UserPool<C>& pool) {
        return FrameBuffers{0, pool.sdk_id(), std::make_shared<const UserPool<C>>(pool)};
    }

    /// Frames of the private pool; `nullopt` for a user pool.
    [[nodiscard]] std::optional<std::uint32_t> private_count() const noexcept {
        if (pool_) {
            return std::nullopt;
        }
        return count_;
    }
    [[nodiscard]] std::optional<std::uint32_t> pool_id() const noexcept {
        if (!pool_) {
            return std::nullopt;
        }
        return pool_id_;
    }

private:
    FrameBuffers(std::uint32_t count, std::uint32_t pool_id, std::shared_ptr<const void> pool) noexcept
        : count_{count}, pool_id_{pool_id}, pool_{std::move(pool)} {}
    std::uint32_t count_;
    std::uint32_t pool_id_;
    std::shared_ptr<const void> pool_; // keeps a user pool alive while attached
};

struct OutputChannel {
    ChannelOutput output;
    FrameBuffers buffers;
};

/// Everything a group is created with (`AX_VDEC_GRP_ATTR_T` and its
/// channels). The stream buffer is always the SDK's: with
/// `bSkipSdkStreamPool` and a user buffer the SDK still used its own and
/// never wrote the user's (measured on AX650), so that is not offered.
struct GroupConfig {
    Payload payload;
    Size max_picture;
    std::uint32_t stream_buffer_bytes;
    std::array<std::optional<OutputChannel>, 3> outputs;
    InputMode input                              = InputMode::frame;
    std::optional<std::uint32_t> reference_frames = std::nullopt;
    GroupParams params                           = {};
    DisplayMode display                          = DisplayMode::preview;
};

/// COMPAT mode: whether more packets of this frame follow. Measured on
/// AX650: frames split this way yield one picture each, but some decode
/// corrupted (8-18 dB PSNR where whole packets give 52), depending on
/// earlier groups; prefer whole frames.
enum class FrameEnd : std::uint8_t { complete, continues };

/// The creation attributes a group reports and accepts back
/// (`AX_VDEC_GetGrpAttr` / `SetGrpAttr`); where its buffers come from is
/// fixed at creation.
struct GroupAttributes {
    Payload payload;
    InputMode input;
    Size max_picture;
    std::uint32_t stream_buffer_bytes;
    std::uint32_t reference_frames;
    friend constexpr bool operator==(GroupAttributes, GroupAttributes) = default;
};

/// Metadata of one packet (`AX_VDEC_STREAM_T`). The SDK's `bSkipDisplay`
/// is not offered: a packet sent with it was output all the same, in
/// preview and playback mode (measured on AX650, FRAME input).
struct Packet {
    PtsClock::time_point pts{};
    std::uint64_t user_data    = 0;
    std::uint64_t private_data = 0;
    FrameEnd end               = FrameEnd::complete;
};

/// Counters of decoding problems (`AX_VDEC_DECODE_ERROR_T`).
struct DecodeErrors {
    std::int32_t format;
    std::int32_t picture_size;
    std::int32_t unsupported_stream;
    std::int32_t packet;
    std::int32_t reference;
    std::int32_t picture_buffer_size;
    std::int32_t stream_size;
    std::int32_t stream_not_released;
    friend constexpr bool operator==(DecodeErrors, DecodeErrors) = default;
};

/// `AX_VDEC_GRP_STATUS_T`.
struct GroupStatus {
    Payload payload;
    std::uint32_t pending_stream_bytes;
    std::uint32_t pending_stream_frames;
    std::array<std::uint32_t, 3> pending_pictures;
    enum class Receiving : std::uint8_t { stopped, started };
    Receiving receiving;
    std::uint32_t received_frames;
    std::uint32_t decoded_frames;
    Size picture;
    enum class InputFifo : std::uint8_t { has_room, full };
    InputFifo input_fifo;
    DecodeErrors errors;
};

/// The group's stream ring buffer (`AX_VDEC_STREAM_BUF_INFO_T`).
struct StreamBufferInfo {
    PhysAddr phys;
    std::uint32_t total;
    std::uint32_t readable;
    std::uint32_t writable;
    std::uint32_t read_offset;
    std::uint32_t write_offset;
};

/// What the stream's headers declare (`AX_VDEC_BITSTREAM_INFO_T`).
struct StreamInfo {
    Size picture;
    std::uint32_t reference_frames;
    std::uint32_t luma_bit_depth;
    std::uint32_t chroma_bit_depth;
    friend constexpr bool operator==(StreamInfo, StreamInfo) = default;
};

/// Video usability information found in the stream (`AX_VDEC_VUI_PARAM_T`).
struct Vui {
    struct AspectRatio {
        std::uint8_t idc;
        std::uint16_t sar_width;
        std::uint16_t sar_height;
        friend constexpr bool operator==(AspectRatio, AspectRatio) = default;
    };
    enum class Overscan : std::uint8_t { inappropriate, appropriate };
    enum class FixedRate : std::uint8_t { variable, fixed };
    struct Timing {
        std::uint32_t num_units_in_tick;
        std::uint32_t time_scale;
        FixedRate fixed_rate;
        std::uint32_t num_ticks_poc_diff_one_minus1;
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
        std::uint8_t video_format;
        Range range;
        std::optional<Colour> colour;
        friend constexpr bool operator==(Signal, Signal) = default;
    };
    enum class Restriction : std::uint8_t { absent, present };

    std::optional<AspectRatio> aspect_ratio;
    std::optional<Overscan> overscan;
    std::optional<Timing> timing;
    std::optional<Signal> signal;
    Restriction bitstream_restriction;
    friend constexpr bool operator==(const Vui&, const Vui&) = default;
};

/// When a user picture replaces decoded output (`AX_VDEC_USRPIC_T::bInstant`):
/// at once, or after the pictures already decoded have been output.
enum class UserPictureTiming : std::uint8_t { after_queued, instant };

} // namespace axera::vdec
