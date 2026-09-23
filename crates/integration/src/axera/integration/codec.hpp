#pragma once

// Encoded scene streams, for the pipelines that start from a bitstream.

#include <axera/integration/scene.hpp>
#include <axera/sys/sys.hpp>
#include <axera/sys/timeout.hpp>
#include <axera/vdec/types.hpp>
#include <axera/venc/types.hpp>
#include <axera/venc/venc.hpp>

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <format>
#include <string>
#include <vector>

namespace axera::integration {

/// One encoded picture, copied out of the encoder.
struct Packet {
    std::vector<std::byte> bytes;
    std::uint64_t sequence;
    std::uint64_t user_data;
    PtsClock::time_point pts;
};

[[nodiscard]] inline Packet copy_out(const venc::Stream& s) {
    return {{s.bytes().begin(), s.bytes().end()}, s.sequence(), s.user_data(), s.pts()};
}

/// Metadata the decoder should carry for `p`.
[[nodiscard]] inline vdec::Packet decoder_meta(const Packet& p) noexcept {
    return {.pts = p.pts, .user_data = p.user_data};
}

[[nodiscard]] inline venc::VideoRateControl fixed_qp(std::uint8_t qp, std::uint32_t gop = 30) {
    return venc::VideoRateControl::fixed_qp({.gop = gop, .intra = qp, .predicted = qp, .bidirectional = qp});
}

/// A sent-input video channel for `size`.
[[nodiscard]] inline venc::VideoChannelConfig video_config(venc::VideoCodec codec, Size size, venc::VideoRateControl rate) {
    return {.codec = codec, .settings = {.picture = {size.width, size.height}}, .rate = rate};
}

/// Scene frames `0..count` at `size`, encoded one at a time on a fresh
/// channel with `config`.
[[nodiscard]] inline std::expected<std::vector<Packet>, std::string>
    encode_scene(const Sys& sys, const venc::Venc& venc, const Scene& scene, Size size, std::uint32_t count,
                 const venc::VideoChannelConfig& config) {
    using namespace std::chrono_literals;
    const auto channel = venc::VideoChannel::create(venc, config);
    if (!channel) {
        return std::unexpected(channel.error());
    }
    const auto encoding = channel->start();
    if (!encoding) {
        return std::unexpected(encoding.error());
    }
    std::vector<Packet> packets;
    for (std::uint32_t k = 0; k < count; ++k) {
        const auto frame = painted(sys, scene, k, size, "e2e_scene");
        if (!frame) {
            return std::unexpected(frame.error());
        }
        const auto sent = encoding->send(*frame, *Timeout::after(1s));
        if (!sent) {
            return std::unexpected(sent.error());
        }
        if (*sent != Delivery::accepted) {
            return std::unexpected(std::format("encoder queue full at frame {}", k));
        }
        const auto got = channel->receive(*Timeout::after(2s));
        if (!got) {
            return std::unexpected(got.error());
        }
        if (!*got) {
            return std::unexpected(std::format("no packet for frame {}", k));
        }
        packets.push_back(copy_out(**got));
    }
    return packets;
}

} // namespace axera::integration
