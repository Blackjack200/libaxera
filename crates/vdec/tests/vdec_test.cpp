#include <axera/frame/format.hpp>
#include <axera/frame/frame.hpp>
#include <axera/ivps/group.hpp>
#include <axera/ivps/ivps.hpp>
#include <axera/pool/pool.hpp>
#include <axera/sys/cmm.hpp>
#include <axera/sys/module.hpp>
#include <axera/sys/sys.hpp>
#include <axera/sys/timeout.hpp>
#include <axera/vdec/types.hpp>
#include <axera/vdec/vdec.hpp>
#include <axera/venc/types.hpp>
#include <axera/venc/venc.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <format>
#include <functional>
#include <iostream>
#include <optional>
#include <span>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

namespace {

using namespace std::chrono_literals;
using axera::Frame;
using axera::ImageLayout;
using axera::PixelFormat;
using axera::Sys;
using axera::Timeout;
using axera::UncachedBuffer;
namespace vdec = axera::vdec;
namespace venc = axera::venc;

constexpr std::uint32_t kW = 640;
constexpr std::uint32_t kH = 480;

[[nodiscard]] std::uint8_t luma(std::size_t r, std::size_t c, std::uint32_t k) {
    return static_cast<std::uint8_t>(c / 2 + r / 4 + 3 * k);
}
[[nodiscard]] std::uint8_t chroma(std::size_t r, std::size_t c) {
    return static_cast<std::uint8_t>((c & 1U) != 0 ? 100 + r / 8 : 150 - c / 16);
}

/// A frame with its own buffer, writable from the CPU.
struct Image {
    UncachedBuffer buffer;
    Frame frame;
};

/// An encoded packet, copied out of the encoder.
struct Packet {
    std::vector<std::byte> bytes;
    std::uint64_t sequence;
};

/// Mean absolute difference and PSNR of a decoded NV12 luma plane against
/// the synthetic source of frame `k`, over `w x h` from (`x0`, `y0`) of the source.
struct Quality {
    double mad;
    double psnr;
};

[[nodiscard]] Quality luma_quality(const Frame& decoded, std::uint32_t k, std::uint32_t x0 = 0, std::uint32_t y0 = 0) {
    const auto planes = decoded.map_planes<axera::Caching::uncached>();
    EXPECT_TRUE(planes) << planes.error();
    if (!planes) {
        return {255, 0};
    }
    const auto y         = (*planes)[0].bytes();
    const std::size_t st = decoded.planes()[0].stride;
    double sad = 0;
    double sse = 0;
    for (std::size_t r = 0; r < decoded.height(); ++r) {
        for (std::size_t c = 0; c < decoded.width(); ++c) {
            const double d = std::to_integer<int>(y[r * st + c]) - luma(r + y0, c + x0, k);
            sad += std::abs(d);
            sse += d * d;
        }
    }
    const double n   = static_cast<double>(decoded.width()) * decoded.height();
    const double mse = sse / n;
    return {sad / n, mse == 0 ? 99.0 : 10.0 * std::log10(255.0 * 255.0 / mse)};
}

[[nodiscard]] double chroma_mad(const Frame& decoded) {
    const auto planes = decoded.map_planes<axera::Caching::uncached>();
    if (!planes || planes->size() < 2) {
        return 255;
    }
    const auto uv        = (*planes)[1].bytes();
    const std::size_t st = decoded.planes()[1].stride;
    double sad = 0;
    for (std::size_t r = 0; r < decoded.height() / 2; ++r) {
        for (std::size_t c = 0; c < decoded.width(); ++c) {
            sad += std::abs(std::to_integer<int>(uv[r * st + c]) - chroma(r, c));
        }
    }
    return sad / (static_cast<double>(decoded.width()) * decoded.height() / 2);
}

/// Exp-Golomb reader over an RBSP.
class Bits {
public:
    explicit Bits(std::vector<std::uint8_t> rbsp) : rbsp_{std::move(rbsp)} {}
    std::uint32_t u(std::uint32_t n) {
        std::uint32_t v = 0;
        for (std::uint32_t i = 0; i < n; ++i) {
            const std::size_t byte = pos_ / 8;
            const std::uint32_t bit = byte < rbsp_.size() ? (rbsp_[byte] >> (7U - pos_ % 8U)) & 1U : 0U;
            v = (v << 1U) | bit;
            ++pos_;
        }
        return v;
    }
    std::uint32_t ue() {
        std::uint32_t zeros = 0;
        while (u(1) == 0 && zeros < 32) {
            ++zeros;
        }
        return ((1U << zeros) - 1U) + u(zeros);
    }

private:
    std::vector<std::uint8_t> rbsp_;
    std::size_t pos_ = 0;
};

/// The VUI fields of the first H.264 SPS in `packet`, parsed from the bits
/// (High profile without scaling matrices, POC type 0 or 2, as the encoder writes).
struct SpsVui {
    std::optional<std::array<std::uint32_t, 3>> aspect; // idc, sar w, sar h
    std::optional<std::array<std::uint32_t, 2>> timing; // num_units_in_tick, time_scale
    std::optional<std::uint32_t> full_range;
};

[[nodiscard]] std::optional<SpsVui> parse_sps_vui(std::span<const std::byte> packet) {
    std::size_t start = 0;
    for (std::size_t i = 0; i + 4 < packet.size(); ++i) {
        if (packet[i] == std::byte{0} && packet[i + 1] == std::byte{0} && packet[i + 2] == std::byte{1} &&
            (std::to_integer<std::uint8_t>(packet[i + 3]) & 0x1FU) == 7U) {
            start = i + 4;
            break;
        }
    }
    if (start == 0) {
        return std::nullopt;
    }
    std::vector<std::uint8_t> rbsp;
    for (std::size_t i = start; i < packet.size(); ++i) {
        if (i + 2 < packet.size() && packet[i] == std::byte{0} && packet[i + 1] == std::byte{0} &&
            packet[i + 2] == std::byte{1}) {
            break; // next NAL unit
        }
        if (rbsp.size() >= 2 && rbsp[rbsp.size() - 1] == 0 && rbsp[rbsp.size() - 2] == 0 && packet[i] == std::byte{3}) {
            continue; // emulation prevention
        }
        rbsp.push_back(std::to_integer<std::uint8_t>(packet[i]));
    }
    Bits b{rbsp};
    const std::uint32_t profile = b.u(8);
    (void)b.u(16); // constraint flags, level
    (void)b.ue();  // sps id
    if (profile == 100 || profile == 110 || profile == 122 || profile == 244) {
        if (b.ue() == 3) {
            (void)b.u(1);
        }
        (void)b.ue();
        (void)b.ue();
        (void)b.u(1);
        if (b.u(1) != 0) {
            return std::nullopt; // scaling matrices: not written by this encoder
        }
    }
    (void)b.ue(); // log2_max_frame_num
    const std::uint32_t poc = b.ue();
    if (poc == 0) {
        (void)b.ue();
    } else if (poc == 1) {
        return std::nullopt;
    }
    (void)b.ue();   // max refs
    (void)b.u(1);   // gaps
    (void)b.ue();   // width in MBs
    (void)b.ue();   // height in map units
    if (b.u(1) == 0) {
        (void)b.u(1);
    }
    (void)b.u(1); // direct_8x8
    if (b.u(1) != 0) {
        (void)b.ue();
        (void)b.ue();
        (void)b.ue();
        (void)b.ue();
    }
    SpsVui v;
    if (b.u(1) == 0) {
        return v; // no VUI
    }
    if (b.u(1) != 0) {
        const std::uint32_t idc = b.u(8);
        std::array<std::uint32_t, 3> a{idc, 0, 0};
        if (idc == 255) {
            a[1] = b.u(16);
            a[2] = b.u(16);
        }
        v.aspect = a;
    }
    if (b.u(1) != 0) {
        (void)b.u(1);
    }
    if (b.u(1) != 0) {
        (void)b.u(3);
        v.full_range = b.u(1);
        if (b.u(1) != 0) {
            (void)b.u(24);
        }
    }
    if (b.u(1) != 0) {
        (void)b.ue();
        (void)b.ue();
    }
    if (b.u(1) != 0) {
        const std::uint32_t units = b.u(32);
        v.timing                  = std::array<std::uint32_t, 2>{units, b.u(32)};
    }
    return v;
}

/// The Annex-B units of `stream`, each with its start code.
[[nodiscard]] std::vector<std::span<const std::byte>> nal_units(std::span<const std::byte> stream) {
    std::vector<std::size_t> starts;
    for (std::size_t i = 0; i + 3 <= stream.size(); ++i) {
        if (stream[i] == std::byte{0} && stream[i + 1] == std::byte{0} && stream[i + 2] == std::byte{1}) {
            starts.push_back(i > 0 && stream[i - 1] == std::byte{0} ? i - 1 : i);
            i += 2;
        }
    }
    std::vector<std::span<const std::byte>> units;
    for (std::size_t n = 0; n < starts.size(); ++n) {
        const std::size_t end = n + 1 < starts.size() ? starts[n + 1] : stream.size();
        units.push_back(stream.subspan(starts[n], end - starts[n]));
    }
    return units;
}

/// Mean absolute luma difference of two decoded frames over rows [r0, r1).
[[nodiscard]] double luma_mad_between(const Frame& a, const Frame& b, std::size_t r0, std::size_t r1) {
    const auto pa = a.map_planes<axera::Caching::uncached>();
    const auto pb = b.map_planes<axera::Caching::uncached>();
    if (!pa || !pb) {
        return 255;
    }
    const auto ya = (*pa)[0].bytes();
    const auto yb = (*pb)[0].bytes();
    const std::size_t sa = a.planes()[0].stride;
    const std::size_t sb = b.planes()[0].stride;
    double sad = 0;
    for (std::size_t r = r0; r < r1; ++r) {
        for (std::size_t c = 0; c < a.width(); ++c) {
            sad += std::abs(std::to_integer<int>(ya[r * sa + c]) - std::to_integer<int>(yb[r * sb + c]));
        }
    }
    return sad / (static_cast<double>(r1 - r0) * a.width());
}

/// Mean absolute luma difference against the source of frame `k` over rows [r0, r1).
[[nodiscard]] double luma_mad_rows(const Frame& decoded, std::uint32_t k, std::size_t r0, std::size_t r1) {
    const auto planes = decoded.map_planes<axera::Caching::uncached>();
    if (!planes) {
        return 255;
    }
    const auto y         = (*planes)[0].bytes();
    const std::size_t st = decoded.planes()[0].stride;
    double sad = 0;
    for (std::size_t r = r0; r < r1; ++r) {
        for (std::size_t c = 0; c < decoded.width(); ++c) {
            sad += std::abs(std::to_integer<int>(y[r * st + c]) - luma(r, c, k));
        }
    }
    return sad / (static_cast<double>(r1 - r0) * decoded.width());
}

class Vdec : public ::testing::Test {
protected:
    // One set of modules for the whole suite: VENC plus VDEC init and deinit
    // took ~3 s per test (measured), which dominated the suite.
    static void SetUpTestSuite() {
        auto sys = Sys::acquire();
        if (!sys) {
            suite_error_ = sys.error();
            return;
        }
        auto enc = venc::Venc::acquire(*sys);
        if (!enc) {
            suite_error_ = enc.error();
            return;
        }
        auto dec = vdec::Vdec::acquire(*sys);
        if (!dec) {
            suite_error_ = dec.error();
            return;
        }
        suite_sys_.emplace(*sys);
        suite_venc_.emplace(*enc);
        suite_vdec_.emplace(*dec);
    }
    static void TearDownTestSuite() {
        suite_vdec_.reset();
        suite_venc_.reset();
        suite_sys_.reset();
    }

    void SetUp() override {
        ASSERT_TRUE(suite_vdec_) << suite_error_;
        sys_  = suite_sys_;
        venc_ = suite_venc_;
        vdec_ = suite_vdec_;
    }

    static inline std::optional<Sys> suite_sys_;
    static inline std::optional<venc::Venc> suite_venc_;
    static inline std::optional<vdec::Vdec> suite_vdec_;
    static inline std::string suite_error_;

    Image nv12(std::uint32_t k, std::uint32_t w = kW, std::uint32_t h = kH) {
        const auto layout = ImageLayout::create(PixelFormat::yuv420_semiplanar, w, h, axera::StrideAlignment::x16);
        EXPECT_TRUE(layout);
        auto buffer = UncachedBuffer::allocate(*sys_, layout->total_bytes(), "codec_vdec_test");
        EXPECT_TRUE(buffer) << buffer.error();
        auto frame = Frame::in_buffer(*sys_, *buffer, *layout,
                                      {.pts = axera::PtsClock::time_point{std::chrono::microseconds{1000 + 40000 * k}},
                                       .sequence = k, .user_data = 0});
        EXPECT_TRUE(frame) << frame.error();
        Image img{*buffer, *frame};
        const std::uint32_t stride = img.frame.planes()[0].stride;
        auto bytes                 = img.buffer.bytes();
        for (std::size_t r = 0; r < h; ++r) {
            for (std::size_t c = 0; c < w; ++c) {
                bytes[r * stride + c] = std::byte{luma(r, c, k)};
            }
        }
        const std::size_t uv0 = std::size_t{stride} * h;
        for (std::size_t r = 0; r < h / 2; ++r) {
            for (std::size_t c = 0; c < w; ++c) {
                bytes[uv0 + r * stride + c] = std::byte{chroma(r, c)};
            }
        }
        return img;
    }

    /// Encode frames 0..count-1 with `config`; `control(k)` gives frame k's
    /// per-frame additions, if any.
    std::vector<Packet> encode(const venc::VideoChannelConfig& config, std::uint32_t count,
                               const std::optional<venc::Vui>& vui = std::nullopt,
                               const std::optional<std::string>& user_data = std::nullopt,
                               const std::optional<std::uint32_t>& slice_rows = std::nullopt,
                               const std::function<std::optional<venc::FrameControl>(std::uint32_t)>& control = {}) {
        const auto chn = venc::VideoChannel::create(*venc_, config);
        EXPECT_TRUE(chn) << chn.error();
        std::vector<Packet> packets;
        if (!chn) {
            return packets;
        }
        if (vui) {
            EXPECT_TRUE(chn->set_vui(*vui));
        }
        if (user_data) {
            EXPECT_TRUE(chn->set_user_data(std::as_bytes(std::span{*user_data})));
        }
        if (slice_rows) {
            EXPECT_TRUE(chn->set_slice_split(*slice_rows));
        }
        auto encoding = chn->start();
        EXPECT_TRUE(encoding);
        for (std::uint32_t k = 0; k < count; ++k) {
            const Image img = nv12(k);
            const auto extra = control ? control(k) : std::nullopt;
            const auto sent  = extra ? encoding->send(img.frame, *extra, *Timeout::after(1s))
                                     : encoding->send(img.frame, *Timeout::after(1s));
            EXPECT_TRUE(sent) << sent.error();
            const auto got = chn->receive(*Timeout::after(2s));
            EXPECT_TRUE(got && got->has_value());
            if (got && *got) {
                packets.push_back({{(*got)->bytes().begin(), (*got)->bytes().end()}, (*got)->sequence()});
            }
        }
        return packets;
    }

    [[nodiscard]] static venc::VideoChannelConfig h264() {
        return {.codec    = venc::VideoCodec::h264(),
                .settings = {.picture = {kW, kH}},
                .rate     = venc::VideoRateControl::fixed_qp({.gop = 10, .intra = 20, .predicted = 22, .bidirectional = 22})};
    }

    [[nodiscard]] static vdec::GroupConfig group_config(vdec::Payload payload, std::uint8_t fifo = 4) {
        return {
            .payload     = payload,
            .max_picture = {kW, kH},
            .stream_buffer_bytes = 1U << 20,
            .outputs     = {vdec::OutputChannel{
                .output  = {.geometry = vdec::OutputGeometry::original({kW, kH}), .fifo_depth = fifo},
                // Tests hold every decoded picture; with fewer buffers than
                // pictures held the decoder stalls silently.
                .buffers = vdec::FrameBuffers::private_pool(16),
            }},
        };
    }

    [[nodiscard]] static vdec::Packet meta(std::uint32_t k) {
        return {.pts = axera::PtsClock::time_point{std::chrono::microseconds{5000 + 40000 * k}}, .user_data = 100 + k};
    }

    /// Send every packet, receiving one picture after each; then finish and
    /// expect the end of the stream.
    std::vector<Frame> decode(const vdec::Group& group, std::span<const Packet> packets) {
        auto decoding = group.start();
        EXPECT_TRUE(decoding) << decoding.error();
        std::vector<Frame> frames;
        for (std::uint32_t k = 0; k < packets.size(); ++k) {
            const auto sent = decoding->send(packets[k].bytes, meta(k), *Timeout::after(1s));
            EXPECT_TRUE(sent && *sent == axera::Delivery::accepted) << (sent ? "full" : sent.error());
            const auto got = group.channel(0)->receive(*Timeout::after(1s));
            EXPECT_TRUE(got) << got.error();
            if (got && *got && (*got)->frame()) {
                frames.push_back(*(*got)->frame());
            }
        }
        EXPECT_TRUE(decoding->finish(*Timeout::after(1s)));
        for (int tries = 0; tries < 20; ++tries) {
            const auto got = group.channel(0)->receive(*Timeout::after(200ms));
            EXPECT_TRUE(got) << got.error();
            if (!got || !*got) {
                continue;
            }
            if (!(*got)->frame()) {
                return frames; // end of stream
            }
            frames.push_back(*(*got)->frame());
        }
        ADD_FAILURE() << "no end of stream";
        return frames;
    }

    std::optional<Sys> sys_;
    std::optional<venc::Venc> venc_;
    std::optional<vdec::Vdec> vdec_;
};

// --- Round trips ------------------------------------------------------------------------------

TEST_F(Vdec, GroupCanUseRequestedId) {
    constexpr std::int32_t id = 3;
    const auto config = group_config(vdec::Payload::h264);
    {
        const auto group = vdec::Group::create_at(*vdec_, id, config);
        ASSERT_TRUE(group) << group.error();
        EXPECT_EQ(group->sdk_id(), id);
        EXPECT_FALSE(vdec::Group::create_at(*vdec_, id, config));
    }
    const auto recreated = vdec::Group::create_at(*vdec_, id, config);
    ASSERT_TRUE(recreated) << recreated.error();
}

TEST_F(Vdec, DecodesOwnH264AndMatchesTheSource) {
    const auto packets = encode(h264(), 12);
    ASSERT_EQ(packets.size(), 12U);
    const auto info = vdec_->stream_info(vdec::VideoCodec::h264, packets[0].bytes);
    ASSERT_TRUE(info) << info.error();
    EXPECT_EQ(info->picture, (vdec::Size{kW, kH}));
    EXPECT_EQ(info->luma_bit_depth, 8U);
    EXPECT_GE(info->reference_frames, 1U);

    const auto group = vdec::Group::create(*vdec_, group_config(vdec::Payload::h264));
    ASSERT_TRUE(group) << group.error();
    EXPECT_FALSE(group->channel(1).has_value());
    const auto frames = decode(*group, packets);
    ASSERT_EQ(frames.size(), 12U);
    for (std::uint32_t k = 0; k < frames.size(); ++k) {
        const Frame& f = frames[k];
        EXPECT_EQ(f.format(), PixelFormat::yuv420_semiplanar);
        EXPECT_EQ(f.width(), kW);
        EXPECT_EQ(f.height(), kH);
        EXPECT_EQ(f.planes()[0].stride, 768U) << "256-aligned stride";
        EXPECT_EQ(f.meta().pts.time_since_epoch(), std::chrono::microseconds{5000 + 40000 * k});
        EXPECT_EQ(f.meta().user_data, 100U + k);
        const Quality q = luma_quality(f, k);
        EXPECT_LT(q.mad, 2.0) << "frame " << k;
        EXPECT_GT(q.psnr, 38.0) << "frame " << k;
        EXPECT_LT(chroma_mad(f), 2.0) << "frame " << k;
    }
    const Quality q0 = luma_quality(frames[0], 0);
    std::cout << "H.264 QP 20 round trip: MAD " << q0.mad << ", PSNR " << q0.psnr << " dB\n";

    const auto status = group->status();
    ASSERT_TRUE(status) << status.error();
    EXPECT_EQ(status->payload, vdec::Payload::h264);
    EXPECT_EQ(status->received_frames, 12U);
    EXPECT_EQ(status->decoded_frames, 12U);
    EXPECT_EQ(status->picture, (vdec::Size{kW, kH}));
    EXPECT_EQ(status->errors, (vdec::DecodeErrors{}));
}

TEST_F(Vdec, DecodesOwnH265) {
    auto config  = h264();
    config.codec = venc::VideoCodec::h265();
    const auto packets = encode(config, 8);
    ASSERT_EQ(packets.size(), 8U);
    const auto info = vdec_->stream_info(vdec::VideoCodec::h265, packets[0].bytes);
    ASSERT_TRUE(info) << info.error();
    EXPECT_EQ(info->picture, (vdec::Size{kW, kH}));
    const auto group = vdec::Group::create(*vdec_, group_config(vdec::Payload::h265));
    ASSERT_TRUE(group) << group.error();
    const auto frames = decode(*group, packets);
    ASSERT_EQ(frames.size(), 8U);
    for (std::uint32_t k = 0; k < frames.size(); ++k) {
        const Quality q = luma_quality(frames[k], k);
        EXPECT_GT(q.psnr, 38.0) << "frame " << k;
    }
}

TEST_F(Vdec, ScaledAndCroppedChannels) {
    const auto packets = encode(h264(), 3);
    ASSERT_EQ(packets.size(), 3U);
    auto config       = group_config(vdec::Payload::h264);
    config.outputs[1] = vdec::OutputChannel{
        .output  = {.geometry = vdec::OutputGeometry::scale({320, 240})},
        .buffers = vdec::FrameBuffers::private_pool(6),
    };
    config.outputs[2] = vdec::OutputChannel{
        .output  = {.geometry = vdec::OutputGeometry::crop(128, 64, {256, 192})},
        .buffers = vdec::FrameBuffers::private_pool(6),
    };
    const auto group = vdec::Group::create(*vdec_, config);
    ASSERT_TRUE(group) << group.error();
    auto decoding = group->start();
    ASSERT_TRUE(decoding);
    ASSERT_TRUE(decoding->send(packets[0].bytes, meta(0), *Timeout::after(1s)));
    std::array<std::optional<Frame>, 3> out;
    for (std::size_t c = 0; c < 3; ++c) {
        const auto got = group->channel(c)->receive(*Timeout::after(1s));
        ASSERT_TRUE(got) << got.error();
        ASSERT_TRUE(got->has_value()) << "channel " << c;
        out.at(c) = *(*got)->frame();
    }
    EXPECT_EQ(out[1]->width(), 320U);
    EXPECT_EQ(out[1]->height(), 240U);
    EXPECT_EQ(out[2]->width(), 256U);
    EXPECT_EQ(out[2]->height(), 192U);
    // Crop: pixels of the source region; scale: the gradient halves its slope.
    const Quality crop = luma_quality(*out[2], 0, 128, 64);
    std::cout << "crop channel MAD " << crop.mad << '\n';
    EXPECT_LT(crop.mad, 3.0);
    const auto planes = out[1]->map_planes<axera::Caching::uncached>();
    ASSERT_TRUE(planes);
    const auto y  = (*planes)[0].bytes();
    const auto st = out[1]->planes()[0].stride;
    // luma(r, c) = c/2 + r/4 in the source; at half size, (r, c) -> 2r, 2c.
    double sad = 0;
    for (std::size_t r = 8; r < 232; ++r) {
        for (std::size_t c = 8; c < 312; ++c) {
            sad += std::abs(std::to_integer<int>(y[r * st + c]) - static_cast<int>(luma(2 * r, 2 * c, 0)));
        }
    }
    const double mad = sad / (224.0 * 304.0);
    std::cout << "scaled channel MAD vs subsampled source " << mad << '\n';
    EXPECT_LT(mad, 3.0);
}

TEST_F(Vdec, UserPoolsHoldTheFrames) {
    const auto packets = encode(h264(), 4);
    ASSERT_EQ(packets.size(), 4U);
    const std::uint32_t bytes = vdec::frame_buffer_bytes(vdec::Payload::h264, PixelFormat::yuv420_semiplanar, 768, kH);
    std::cout << "VDEC frame buffer for 768x480 NV12: " << bytes << " B\n";
    EXPECT_GE(bytes, 768U * kH * 3 / 2);
    const auto pool = axera::UserPool<axera::Caching::uncached>::create(
        *sys_, {.block_size = bytes, .block_count = 8}, "codec_vdec_pool");
    ASSERT_TRUE(pool) << pool.error();
    auto config = group_config(vdec::Payload::h264);
    config.outputs[0]->buffers = vdec::FrameBuffers::user(*pool);
    const auto group = vdec::Group::create(*vdec_, config);
    ASSERT_TRUE(group) << group.error();
    const auto frames = decode(*group, packets);
    ASSERT_EQ(frames.size(), 4U);
    EXPECT_GT(luma_quality(frames[3], 3).psnr, 38.0);

    // Private and user pools do not mix in one group.
    auto mixed       = group_config(vdec::Payload::h264);
    mixed.outputs[1] = vdec::OutputChannel{.output  = {.geometry = vdec::OutputGeometry::scale({320, 240})},
                                           .buffers = vdec::FrameBuffers::user(*pool)};
    EXPECT_FALSE(vdec::Group::create(*vdec_, mixed));
}

TEST_F(Vdec, FrameOutlivesTheGroupHandleAndHoldsItsBuffer) {
    const auto packets = encode(h264(), 2);
    ASSERT_EQ(packets.size(), 2U);
    std::optional<Frame> kept;
    {
        const auto group = vdec::Group::create(*vdec_, group_config(vdec::Payload::h264));
        ASSERT_TRUE(group) << group.error();
        auto decoding = group->start();
        ASSERT_TRUE(decoding);
        ASSERT_TRUE(decoding->send(packets[0].bytes, meta(0), *Timeout::after(1s)));
        const auto got = group->channel(0)->receive(*Timeout::after(1s));
        ASSERT_TRUE(got && got->has_value());
        kept = *(*got)->frame();
        EXPECT_EQ(group->status().value().pending_pictures[0], 0U);
    }
    ASSERT_TRUE(kept);
    EXPECT_GT(luma_quality(*kept, 0).psnr, 38.0);
    kept.reset(); // returns the frame, then destroys the group
}

TEST_F(Vdec, ReceiveTimesOutAndReadyReportsPictures) {
    const auto packets = encode(h264(), 2);
    ASSERT_EQ(packets.size(), 2U);
    const auto group = vdec::Group::create(*vdec_, group_config(vdec::Payload::h264));
    ASSERT_TRUE(group) << group.error();
    auto decoding = group->start();
    ASSERT_TRUE(decoding);
    const auto nothing = group->channel(0)->receive(*Timeout::after(50ms));
    ASSERT_TRUE(nothing) << nothing.error();
    EXPECT_FALSE(nothing->has_value());
    const auto idle = vdec_->ready(*Timeout::after(50ms));
    ASSERT_TRUE(idle) << idle.error();
    EXPECT_FALSE(idle->has_value());

    ASSERT_TRUE(decoding->send(packets[0].bytes, meta(0), *Timeout::after(1s)));
    const auto ready = vdec_->ready(*Timeout::after(1s));
    ASSERT_TRUE(ready) << ready.error();
    ASSERT_TRUE(ready->has_value());
    const auto it = std::ranges::find(**ready, group->sdk_id(), &vdec::ReadyGroup::group);
    ASSERT_NE(it, (*ready)->end());
    ASSERT_EQ(it->channels.size(), 1U);
    EXPECT_EQ(it->channels[0].channel, 0U);
    EXPECT_EQ(it->channels[0].frames, 1U);
    EXPECT_TRUE(group->channel(0)->receive(Timeout::poll()).value().has_value());
}

// --- Parameters ------------------------------------------------------------------------------

TEST_F(Vdec, ParametersRoundTrip) {
    const auto group = vdec::Group::create(*vdec_, group_config(vdec::Payload::h264));
    ASSERT_TRUE(group) << group.error();
    const vdec::GroupParams params{.order = vdec::OutputOrder::decode, .mode = vdec::DecodeMode::ip, .source_fps = 25.0F};
    ASSERT_TRUE(group->set_params(params));
    EXPECT_EQ(group->params().value(), params);

    EXPECT_EQ(group->display_mode().value(), vdec::DisplayMode::preview);
    ASSERT_TRUE(group->set_display_mode(vdec::DisplayMode::playback));
    EXPECT_EQ(group->display_mode().value(), vdec::DisplayMode::playback);

    const auto buffer = group->stream_buffer();
    ASSERT_TRUE(buffer) << buffer.error();
    EXPECT_EQ(buffer->total, 1U << 20);

    const auto output = group->channel(0)->output();
    ASSERT_TRUE(output) << output.error();
    EXPECT_EQ(output->geometry, vdec::OutputGeometry::original({kW, kH}));
    EXPECT_EQ(output->stride, 768U);
    EXPECT_EQ(output->fifo_depth, 4U);
    auto changed       = *output;
    changed.fifo_depth = 2;
    const auto set     = group->channel(0)->set_output(changed);
    ASSERT_TRUE(set) << set.error();
    EXPECT_EQ(group->channel(0)->output().value().fifo_depth, 2U);

    const auto paused = group->channel(0)->pause();
    ASSERT_TRUE(paused) << paused.error();
}

TEST_F(Vdec, DecodeModeIOutputsOnlyIntraPictures) {
    const auto packets = encode(h264(), 12); // IDR at 0 and 10
    ASSERT_EQ(packets.size(), 12U);
    auto config        = group_config(vdec::Payload::h264);
    config.params.mode = vdec::DecodeMode::i;
    const auto group   = vdec::Group::create(*vdec_, config);
    ASSERT_TRUE(group) << group.error();
    // Measured: P pictures come back as STRM_ERROR from GetChnFrame instead
    // of being skipped silently, so this cannot use `decode`.
    auto decoding = group->start();
    ASSERT_TRUE(decoding);
    std::vector<std::uint64_t> shown;
    std::size_t refused = 0;
    for (std::uint32_t k = 0; k < packets.size(); ++k) {
        ASSERT_TRUE(decoding->send(packets[k].bytes, meta(k), *Timeout::after(1s)));
        const auto got = group->channel(0)->receive(*Timeout::after(300ms));
        if (!got) {
            ++refused;
        } else if (*got && (*got)->frame()) {
            shown.push_back((*got)->frame()->meta().user_data);
        }
    }
    std::cout << "I-only decode of 12 packets (IDR at 0, 10): pictures";
    for (const auto u : shown) {
        std::cout << ' ' << u;
    }
    std::cout << ", " << refused << " receive errors\n";
    ASSERT_FALSE(shown.empty());
    EXPECT_EQ(shown[0], 100U);
    for (const auto u : shown) {
        EXPECT_TRUE(u == 100U || u == 110U) << "P picture " << u << " output in I-only mode";
    }
}

TEST_F(Vdec, VuiAndUserDataTravelFromTheEncoder) {
    const venc::Vui vui{
        .aspect_ratio = venc::Vui::AspectRatio{255, 4, 3},
        .overscan     = std::nullopt,
        .timing       = venc::Vui::Timing{1, 50, venc::Vui::FixedRate::fixed, 0},
        .signal       = venc::Vui::Signal{5, venc::Vui::Range::full, venc::Vui::Colour{1, 1, 1}},
    };
    const std::string text = "0123456789abcdef-codec-user-data";
    const auto packets     = encode(h264(), 3, vui, text);
    ASSERT_EQ(packets.size(), 3U);
    const auto group = vdec::Group::create(*vdec_, group_config(vdec::Payload::h264));
    ASSERT_TRUE(group) << group.error();
    const auto frames = decode(*group, packets);
    ASSERT_EQ(frames.size(), 3U);

    const auto got = group->vui();
    ASSERT_TRUE(got) << got.error();
    std::cout << "decoder VUI: aspect=" << got->aspect_ratio.has_value() << " overscan=" << got->overscan.has_value()
              << " timing=" << got->timing.has_value() << " signal=" << got->signal.has_value() << '\n';
    // What the encoder actually wrote, read from the SPS bits.
    const auto sps = parse_sps_vui(packets[0].bytes);
    ASSERT_TRUE(sps) << "SPS not parsed";
    std::cout << "SPS VUI in the bitstream: aspect="
              << (sps->aspect ? std::format("{}:{}x{}", (*sps->aspect)[0], (*sps->aspect)[1], (*sps->aspect)[2]) : "none")
              << " timing=" << (sps->timing ? std::format("{}/{}", (*sps->timing)[0], (*sps->timing)[1]) : "none")
              << " full_range=" << (sps->full_range ? std::to_string(*sps->full_range) : "none") << '\n';
    if (got->timing) {
        std::cout << "decoder timing " << got->timing->num_units_in_tick << '/' << got->timing->time_scale << '\n';
    }
    // The decoder reports what the stream says.
    EXPECT_EQ(got->aspect_ratio.has_value(), sps->aspect.has_value());
    if (got->aspect_ratio && sps->aspect) {
        EXPECT_EQ(got->aspect_ratio->idc, (*sps->aspect)[0]);
        EXPECT_EQ(got->aspect_ratio->sar_width, (*sps->aspect)[1]);
        EXPECT_EQ(got->aspect_ratio->sar_height, (*sps->aspect)[2]);
    }
    ASSERT_TRUE(got->timing && sps->timing);
    EXPECT_EQ(got->timing->num_units_in_tick, (*sps->timing)[0]);
    EXPECT_EQ(got->timing->time_scale, (*sps->timing)[1]);
    ASSERT_TRUE(got->signal && sps->full_range);
    EXPECT_EQ(got->signal->range == vdec::Vui::Range::full, *sps->full_range == 1U);
    // Of what the encoder was told, the colour range made it into the stream.
    EXPECT_EQ(*sps->full_range, 1U);

    const auto data = group->user_data();
    ASSERT_TRUE(data) << data.error();
    ASSERT_TRUE(data->has_value()) << "no user data decoded";
    std::cout << "user data: " << (*data)->units().size() << " units, " << (*data)->bytes().size() << " bytes\n";
    const auto bytes = (*data)->bytes();
    const auto hit   = std::ranges::search(bytes, text, [](std::byte b, char c) { return std::to_integer<char>(b) == c; });
    EXPECT_FALSE(hit.empty()) << "the encoder's user data is in what the decoder reports";
}

// --- Group control ----------------------------------------------------------------------------

TEST_F(Vdec, ResetDropsQueuedPictures) {
    const auto packets = encode(h264(), 4);
    ASSERT_EQ(packets.size(), 4U);
    const auto group = vdec::Group::create(*vdec_, group_config(vdec::Payload::h264));
    ASSERT_TRUE(group) << group.error();
    {
        auto decoding = group->start();
        ASSERT_TRUE(decoding);
        EXPECT_EQ(group->start().value().send(packets[0].bytes, meta(0), *Timeout::after(1s)).value(),
                  axera::Delivery::accepted)
            << "start returns the live handle";
        for (std::uint32_t k = 1; k < 4; ++k) {
            ASSERT_TRUE(decoding->send(packets[k].bytes, meta(k), *Timeout::after(1s)));
        }
        std::this_thread::sleep_for(100ms);
        const auto status = group->status();
        ASSERT_TRUE(status);
        EXPECT_EQ(status->receiving, vdec::GroupStatus::Receiving::started);
        EXPECT_EQ(status->received_frames, 4U);
        EXPECT_EQ(status->decoded_frames, 4U);
        // Measured: the per-channel pending count stays 0 with 4 pictures
        // waiting in the output fifo.
        std::cout << "pending pictures reported with 4 waiting: " << status->pending_pictures[0] << '\n';
        const auto busy = group->reset();
        EXPECT_FALSE(busy) << "reset is refused while receiving";
    }
    const auto ok = group->reset();
    ASSERT_TRUE(ok) << ok.error();
    const auto status = group->status();
    ASSERT_TRUE(status) << status.error();
    EXPECT_EQ(status->receiving, vdec::GroupStatus::Receiving::stopped);
    const auto refused = group->channel(0)->receive(Timeout::poll());
    std::cout << "receive after reset, before restarting: " << (refused ? "no error" : refused.error()) << '\n';
    auto again = group->start();
    ASSERT_TRUE(again);
    const auto nothing = group->channel(0)->receive(*Timeout::after(100ms));
    ASSERT_TRUE(nothing) << nothing.error();
    EXPECT_FALSE(nothing->has_value()) << "the waiting pictures were dropped";
    // And decoding resumes from the next IDR.
    ASSERT_TRUE(again->send(packets[0].bytes, meta(0), *Timeout::after(1s)));
    EXPECT_TRUE(group->channel(0)->receive(*Timeout::after(1s)).value().has_value());
}

TEST_F(Vdec, UserPictureReplacesDecodedOutput) {
    const auto packets = encode(h264(), 2);
    ASSERT_EQ(packets.size(), 2U);
    const auto group = vdec::Group::create(*vdec_, group_config(vdec::Payload::h264));
    ASSERT_TRUE(group) << group.error();
    {
        auto decoding = group->start();
        ASSERT_TRUE(decoding);
        ASSERT_TRUE(decoding->send(packets[0].bytes, meta(0), *Timeout::after(1s)));
        EXPECT_TRUE(group->channel(0)->receive(*Timeout::after(1s)).value().has_value());
    }
    // A flat grey picture in the channel's own geometry, in a pool block.
    const auto layout = ImageLayout::with_stride(PixelFormat::yuv420_semiplanar, kW, kH, 768);
    ASSERT_TRUE(layout);
    auto buffer = UncachedBuffer::allocate(*sys_, layout->total_bytes(), "codec_vdec_userpic");
    ASSERT_TRUE(buffer);
    const auto plain = Frame::in_buffer(*sys_, *buffer, *layout);
    ASSERT_TRUE(plain);
    EXPECT_FALSE(group->show_user_picture({*plain, std::nullopt, std::nullopt}, vdec::UserPictureTiming::instant))
        << "a frame outside any pool block is refused";
    const auto pool = axera::UserPool<axera::Caching::uncached>::create(
        *sys_, {.block_size = layout->total_bytes(), .block_count = 1}, "codec_vdec_userpic");
    ASSERT_TRUE(pool) << pool.error();
    const auto grey = Frame::allocate(*sys_, *pool, *layout);
    ASSERT_TRUE(grey && grey->has_value());
    {
        auto planes = (*grey)->map_planes<axera::Caching::uncached>();
        ASSERT_TRUE(planes);
        std::ranges::fill((*planes)[0].bytes(), std::byte{77});
        std::ranges::fill((*planes)[1].bytes(), std::byte{128});
    }
    const auto shown = group->show_user_picture({**grey, std::nullopt, std::nullopt}, vdec::UserPictureTiming::instant);
    ASSERT_TRUE(shown) << shown.error();
    const auto got = group->channel(0)->receive(*Timeout::after(1s));
    ASSERT_TRUE(got) << got.error();
    ASSERT_TRUE(got->has_value()) << "no user picture";
    const auto& f = *(*got)->frame();
    const auto planes = f.map_planes<axera::Caching::uncached>();
    ASSERT_TRUE(planes);
    EXPECT_EQ(f.width(), kW);
    const auto y = (*planes)[0].bytes();
    EXPECT_EQ(std::to_integer<int>(y[0]), 77);
    EXPECT_EQ(std::to_integer<int>(y[100 * f.planes()[0].stride + 300]), 77);
}

// --- JPEG ------------------------------------------------------------------------------------------

TEST_F(Vdec, OneShotJpegRoundTrip) {
    const Image src = nv12(0);
    auto jpeg_buf   = axera::CachedBuffer::allocate(*sys_, 512 * 1024, "codec_vdec_jpeg");
    ASSERT_TRUE(jpeg_buf);
    const auto jpeg = venc_->encode_jpeg(src.frame, *jpeg_buf, {.qfactor = 90});
    ASSERT_TRUE(jpeg) << jpeg.error();
    ASSERT_TRUE(jpeg->invalidate()); // cached: drop stale lines before the CPU reads the encoder's output
    const auto size = vdec::jpeg_size(jpeg->bytes());
    ASSERT_TRUE(size);
    EXPECT_EQ(*size, (vdec::Size{kW, kH}));
    EXPECT_FALSE(vdec::jpeg_size(std::as_bytes(std::span{"not a jpeg"})));

    auto small = UncachedBuffer::allocate(*sys_, 4096, "codec_vdec_jpeg");
    ASSERT_TRUE(small);
    EXPECT_FALSE(vdec_->decode_jpeg(*jpeg, *small)) << "output capacity is checked before decoding";

    auto out = UncachedBuffer::allocate(*sys_, vdec::jpeg_output_bytes(*size), "codec_vdec_jpeg");
    ASSERT_TRUE(out);
    const auto frame = vdec_->decode_jpeg(*jpeg, *out);
    ASSERT_TRUE(frame) << frame.error();
    EXPECT_EQ(frame->width(), kW);
    EXPECT_EQ(frame->height(), kH);
    EXPECT_EQ(frame->planes()[0].phys, out->phys());
    const Quality q = luma_quality(*frame, 0);
    std::cout << "JPEG q90 one-shot round trip: MAD " << q.mad << ", PSNR " << q.psnr << " dB\n";
    EXPECT_GT(q.psnr, 35.0);
    EXPECT_LT(chroma_mad(*frame), 3.0);

    // NV21: same luma, chroma bytes swapped.
    auto vu_out = axera::CachedBuffer::allocate(*sys_, vdec::jpeg_output_bytes(*size), "codec_vdec_jpeg");
    ASSERT_TRUE(vu_out);
    const auto vu = vdec_->decode_jpeg(*jpeg, *vu_out, vdec::JpegOutput::nv21);
    ASSERT_TRUE(vu) << vu.error();
    ASSERT_TRUE(vu_out->invalidate());
    EXPECT_EQ(vu->format(), PixelFormat::yuv420_semiplanar_vu);
    EXPECT_GT(luma_quality(*vu, 0).psnr, 35.0);
    const auto a = frame->map_planes<axera::Caching::uncached>().value();
    const auto b = vu->map_planes<axera::Caching::uncached>().value();
    const std::size_t row = 100 * frame->planes()[1].stride;
    EXPECT_NEAR(std::to_integer<int>(a[1].bytes()[row + 20]), std::to_integer<int>(b[1].bytes()[row + 21]), 2);
    EXPECT_NEAR(std::to_integer<int>(a[1].bytes()[row + 21]), std::to_integer<int>(b[1].bytes()[row + 20]), 2);
}

TEST_F(Vdec, JpegGroupDecodesChannelStills) {
    const auto chn = venc::JpegChannel::create(*venc_, {.mode = venc::JpegMode::still(), .settings = {.picture = {kW, kH}}});
    ASSERT_TRUE(chn) << chn.error();
    ASSERT_TRUE(chn->set_jpeg_params({.qfactor = 90}));
    std::vector<Packet> packets;
    {
        auto encoding = chn->start();
        ASSERT_TRUE(encoding);
        for (std::uint32_t k = 0; k < 3; ++k) {
            const Image img = nv12(k);
            ASSERT_TRUE(encoding->send(img.frame, *Timeout::after(1s)));
            const auto got = chn->receive(*Timeout::after(2s));
            ASSERT_TRUE(got && got->has_value());
            packets.push_back({{(*got)->bytes().begin(), (*got)->bytes().end()}, (*got)->sequence()});
        }
    }
    auto config = group_config(vdec::Payload::jpeg);
    config.outputs[0]->output.stride = std::nullopt;
    const auto group = vdec::Group::create(*vdec_, config);
    ASSERT_TRUE(group) << group.error();
    auto decoding = group->start();
    ASSERT_TRUE(decoding);
    for (std::uint32_t k = 0; k < packets.size(); ++k) {
        const auto sent = decoding->send(packets[k].bytes, meta(k), *Timeout::after(1s));
        ASSERT_TRUE(sent) << sent.error();
        const auto got = group->channel(0)->receive(*Timeout::after(1s));
        ASSERT_TRUE(got) << got.error();
        ASSERT_TRUE(got->has_value()) << "no picture for JPEG " << k;
        const Frame& f = *(*got)->frame();
        EXPECT_EQ(f.planes()[0].stride, 640U) << "64-aligned stride";
        const Quality q = luma_quality(f, k);
        EXPECT_GT(q.psnr, 35.0) << "JPEG " << k;
    }
    EXPECT_EQ(group->channel(0)->endpoint().module, axera::Module::jdec);
}

// --- Linked output ----------------------------------------------------------------------------------

TEST_F(Vdec, FeedsIvpsThroughALink) {
    auto ivps = axera::ivps::Ivps::acquire(*sys_);
    ASSERT_TRUE(ivps) << ivps.error();
    const axera::ivps::GroupConfig half{
        .input   = {},
        .outputs = {axera::ivps::OutputChannel{
            .pipe       = {.first = axera::ivps::Filter::tdp(
                               {.width = kW / 2, .height = kH / 2, .stride = kW / 2, .format = PixelFormat::yuv420_semiplanar})},
            .fifo_depth = 2,
            .pool       = axera::ivps::PoolSource::private_frames(3),
        }},
        .pool = axera::ivps::PoolSource::private_frames(3),
    };
    const auto resize = axera::ivps::Group::create(*ivps, half);
    ASSERT_TRUE(resize) << resize.error();
    const auto packets = encode(h264(), 4);
    ASSERT_EQ(packets.size(), 4U);
    const auto group = vdec::Group::create(*vdec_, group_config(vdec::Payload::h264, 0));
    ASSERT_TRUE(group) << group.error();
    const auto link = axera::Link::create(*sys_, group->channel(0)->endpoint(), resize->endpoint());
    ASSERT_TRUE(link) << link.error();
    auto decoding = group->start();
    ASSERT_TRUE(decoding);
    for (std::uint32_t k = 0; k < packets.size(); ++k) {
        ASSERT_TRUE(decoding->send(packets[k].bytes, meta(k), *Timeout::after(1s)));
        const auto got = resize->channel(0)->receive(*Timeout::after(1s));
        ASSERT_TRUE(got) << got.error();
        ASSERT_TRUE(got->has_value()) << "no IVPS output for packet " << k;
        const Frame& f = **got;
        EXPECT_EQ(f.width(), kW / 2);
        EXPECT_EQ(f.meta().user_data, 100U + k) << "metadata travels through the link";
        const auto planes = f.map_planes<axera::Caching::uncached>();
        ASSERT_TRUE(planes);
        const auto y = (*planes)[0].bytes();
        const auto st = f.planes()[0].stride;
        double sad = 0;
        for (std::size_t r = 8; r < kH / 2 - 8; ++r) {
            for (std::size_t c = 8; c < kW / 2 - 8; ++c) {
                sad += std::abs(std::to_integer<int>(y[r * st + c]) - static_cast<int>(luma(2 * r, 2 * c, k)));
            }
        }
        EXPECT_LT(sad / ((kH / 2 - 16.0) * (kW / 2 - 16.0)), 3.0) << "packet " << k;
    }
}

TEST_F(Vdec, AttributesRoundTrip) {
    const auto group = vdec::Group::create(*vdec_, group_config(vdec::Payload::h264));
    ASSERT_TRUE(group) << group.error();
    const auto attrs = group->attributes();
    ASSERT_TRUE(attrs) << attrs.error();
    EXPECT_EQ(attrs->payload, vdec::Payload::h264);
    EXPECT_EQ(attrs->input, vdec::InputMode::frame);
    EXPECT_EQ(attrs->max_picture, (vdec::Size{kW, kH}));
    EXPECT_EQ(attrs->stream_buffer_bytes, 1U << 20);
    const auto same = group->set_attributes(*attrs);
    EXPECT_TRUE(same) << same.error();
    auto stream  = *attrs;
    stream.input = vdec::InputMode::stream;
    const auto changed = group->set_attributes(stream);
    std::cout << "switching input mode to STREAM: " << (changed ? "accepted" : changed.error()) << '\n';
    if (changed) {
        EXPECT_EQ(group->attributes().value().input, vdec::InputMode::stream);
    }
    auto other    = *attrs;
    other.payload = vdec::Payload::h265;
    EXPECT_FALSE(group->set_attributes(other));
}

TEST_F(Vdec, StreamModeTakesArbitraryChunks) {
    const auto packets = encode(h264(), 6);
    ASSERT_EQ(packets.size(), 6U);
    std::vector<std::byte> stream;
    for (const Packet& p : packets) {
        stream.insert(stream.end(), p.bytes.begin(), p.bytes.end());
    }
    auto config  = group_config(vdec::Payload::h264);
    config.input = vdec::InputMode::stream;
    const auto group = vdec::Group::create(*vdec_, config);
    ASSERT_TRUE(group) << group.error();
    auto decoding = group->start();
    ASSERT_TRUE(decoding);
    constexpr std::size_t chunk = 1000; // cuts NAL units anywhere
    for (std::size_t at = 0; at < stream.size(); at += chunk) {
        const auto part = std::span{stream}.subspan(at, std::min(chunk, stream.size() - at));
        ASSERT_TRUE(decoding->send(part, {}, *Timeout::after(1s)));
    }
    ASSERT_TRUE(decoding->finish(*Timeout::after(1s)));
    std::vector<Frame> frames;
    for (int tries = 0; tries < 20; ++tries) {
        const auto got = group->channel(0)->receive(*Timeout::after(300ms));
        ASSERT_TRUE(got) << got.error();
        if (!*got) {
            continue;
        }
        if (!(*got)->frame()) {
            break;
        }
        frames.push_back(*(*got)->frame());
    }
    ASSERT_EQ(frames.size(), 6U);
    for (std::uint32_t k = 0; k < frames.size(); ++k) {
        EXPECT_GT(luma_quality(frames[k], k).psnr, 38.0) << "frame " << k;
    }
}

TEST_F(Vdec, CompatModeJoinsSplitFrames) {
    const auto packets = encode(h264(), 3);
    ASSERT_EQ(packets.size(), 3U);
    auto config  = group_config(vdec::Payload::h264);
    config.input = vdec::InputMode::compat;
    // Whole frames, one packet each: exact.
    {
        const auto whole = vdec::Group::create(*vdec_, config);
        ASSERT_TRUE(whole) << whole.error();
        auto decoding = whole->start();
        ASSERT_TRUE(decoding);
        for (std::uint32_t k = 0; k < packets.size(); ++k) {
            ASSERT_TRUE(decoding->send(packets[k].bytes, meta(k), *Timeout::after(1s)));
            const auto got = whole->channel(0)->receive(*Timeout::after(1s));
            ASSERT_TRUE(got && got->has_value()) << "frame " << k;
            EXPECT_GT(luma_quality(*(*got)->frame(), k).psnr, 38.0) << "frame " << k;
        }
    }
    // Frames split in two packets: one picture per frame, but the pixels are
    // unreliable (measured: some frames at 8-18 dB PSNR instead of 52, which
    // ones depending on earlier groups), so only the count is asserted.
    const auto group = vdec::Group::create(*vdec_, config);
    ASSERT_TRUE(group) << group.error();
    auto decoding = group->start();
    ASSERT_TRUE(decoding);
    for (std::uint32_t k = 0; k < packets.size(); ++k) {
        const std::span all{packets[k].bytes};
        const std::size_t half = all.size() / 2;
        auto first = meta(k);
        first.end  = vdec::FrameEnd::continues;
        ASSERT_TRUE(decoding->send(all.first(half), first, *Timeout::after(1s)));
        ASSERT_TRUE(decoding->send(all.subspan(half), meta(k), *Timeout::after(1s)));
        const auto got = group->channel(0)->receive(*Timeout::after(1s));
        ASSERT_TRUE(got) << got.error();
        ASSERT_TRUE(got->has_value()) << "no picture for split frame " << k;
        const auto& f = *(*got)->frame();
        EXPECT_EQ(f.meta().user_data, 100U + k);
        std::cout << "COMPAT split frame " << k << ": PSNR " << luma_quality(f, k).psnr << " dB\n";
    }
    const auto extra = group->channel(0)->receive(*Timeout::after(300ms));
    ASSERT_TRUE(extra) << extra.error();
    EXPECT_FALSE(extra->has_value()) << "one picture per frame, not per packet";
}

TEST_F(Vdec, PausedChannelYieldsNothing) {
    const auto packets = encode(h264(), 3);
    ASSERT_EQ(packets.size(), 3U);
    auto config       = group_config(vdec::Payload::h264);
    config.outputs[1] = vdec::OutputChannel{.output  = {.geometry = vdec::OutputGeometry::scale({320, 240})},
                                            .buffers = vdec::FrameBuffers::private_pool(6)};
    const auto group = vdec::Group::create(*vdec_, config);
    ASSERT_TRUE(group) << group.error();
    auto decoding = group->start();
    ASSERT_TRUE(decoding);
    {
        const auto paused = group->channel(1)->pause();
        ASSERT_TRUE(paused) << paused.error();
        ASSERT_TRUE(decoding->send(packets[0].bytes, meta(0), *Timeout::after(1s)));
        EXPECT_TRUE(group->channel(0)->receive(*Timeout::after(1s)).value().has_value());
        const auto none = group->channel(1)->receive(*Timeout::after(200ms));
        std::cout << "receive on a disabled channel: "
                  << (none ? (none->has_value() ? "picture" : "nothing") : none.error()) << '\n';
        EXPECT_FALSE(none && none->has_value());
    }
    ASSERT_TRUE(decoding->send(packets[1].bytes, meta(1), *Timeout::after(1s)));
    EXPECT_TRUE(group->channel(0)->receive(*Timeout::after(1s)).value().has_value());
    const auto again = group->channel(1)->receive(*Timeout::after(1s));
    ASSERT_TRUE(again) << again.error();
    EXPECT_TRUE(again->has_value()) << "enabled again with the pause gone";
}

// --- Input modes ----------------------------------------------------------------------------------

/// Pictures a started group yields until the end of the stream.
std::vector<Frame> drain(const vdec::Group& group) {
    std::vector<Frame> frames;
    for (int tries = 0; tries < 30; ++tries) {
        const auto got = group.channel(0)->receive(*Timeout::after(300ms));
        EXPECT_TRUE(got) << got.error();
        if (!got || !*got) {
            continue;
        }
        if (!(*got)->frame()) {
            return frames;
        }
        frames.push_back(*(*got)->frame());
    }
    ADD_FAILURE() << "no end of stream";
    return frames;
}

TEST_F(Vdec, NalModeTakesOneUnitPerPacket) {
    const auto packets = encode(h264(), 6);
    ASSERT_EQ(packets.size(), 6U);
    auto config  = group_config(vdec::Payload::h264);
    config.input = vdec::InputMode::nal;
    const auto group = vdec::Group::create(*vdec_, config);
    ASSERT_TRUE(group) << group.error();
    EXPECT_EQ(group->attributes().value().input, vdec::InputMode::nal);
    auto decoding = group->start();
    ASSERT_TRUE(decoding);
    std::size_t units = 0;
    for (std::uint32_t k = 0; k < packets.size(); ++k) {
        for (const auto unit : nal_units(packets[k].bytes)) {
            ASSERT_TRUE(decoding->send(unit, meta(k), *Timeout::after(1s)));
            ++units;
        }
    }
    EXPECT_EQ(units, 3U + 5U) << "SPS, PPS and IDR of frame 0, one slice per P frame";
    ASSERT_TRUE(decoding->finish(*Timeout::after(1s)));
    const auto frames = drain(*group);
    ASSERT_EQ(frames.size(), 6U);
    for (std::uint32_t k = 0; k < frames.size(); ++k) {
        EXPECT_GT(luma_quality(frames[k], k).psnr, 38.0) << "frame " << k;
        EXPECT_EQ(frames[k].meta().user_data, 100U + k) << "each picture carries its units' metadata";
    }
}

TEST_F(Vdec, PreviewDropsOnAFullQueuePlaybackWaits) {
    // Twenty packets sent before any picture is taken, into a channel whose
    // output queue holds four.
    const auto packets = encode(h264(), 20);
    ASSERT_EQ(packets.size(), 20U);
    std::array<std::size_t, 2> pictures{};
    for (const auto mode : {vdec::DisplayMode::preview, vdec::DisplayMode::playback}) {
        auto config                        = group_config(vdec::Payload::h264, 4);
        config.outputs[0]->buffers         = vdec::FrameBuffers::private_pool(8);
        config.display                     = mode;
        const auto group = vdec::Group::create(*vdec_, config);
        ASSERT_TRUE(group) << group.error();
        auto decoding = group->start();
        ASSERT_TRUE(decoding);
        for (std::uint32_t k = 0; k < packets.size(); ++k) {
            const auto sent = decoding->send(packets[k].bytes, meta(k), *Timeout::after(1s));
            ASSERT_TRUE(sent && *sent == axera::Delivery::accepted) << "packet " << k;
        }
        ASSERT_TRUE(decoding->finish(*Timeout::after(1s)));
        std::this_thread::sleep_for(200ms); // let the decoder run into the full queue
        // Take the pictures one by one, returning each at once: holding them
        // all would exhaust the channel's eight buffers and stall the decoder.
        std::vector<std::uint64_t> order;
        for (int idle = 0; idle < 5;) {
            const auto got = group->channel(0)->receive(*Timeout::after(300ms));
            ASSERT_TRUE(got) << got.error();
            if (!*got) {
                ++idle;
                continue;
            }
            if (!(*got)->frame()) {
                break; // end of stream
            }
            order.push_back((*got)->frame()->meta().user_data - 100U);
        }
        pictures.at(mode == vdec::DisplayMode::playback ? 1 : 0) = order.size();
        std::cout << (mode == vdec::DisplayMode::playback ? "playback" : "preview ") << ": " << order.size()
                  << " of 20 pictures, frames";
        for (const auto u : order) {
            std::cout << ' ' << u;
        }
        std::cout << '\n';
        EXPECT_TRUE(std::ranges::is_sorted(order)) << "pictures come out in order";
    }
    EXPECT_LT(pictures[0], 20U) << "preview drops pictures while the queue is full";
    EXPECT_EQ(pictures[1], 20U) << "playback loses none";
}

TEST_F(Vdec, StreamInfoNeedsNoGroup) {
    // `Vdec::stream_info` is a member because the SDK call needs the module
    // (it answered NOT_INIT from a process without one, measured).
    const auto packets = encode(h264(), 1);
    ASSERT_EQ(packets.size(), 1U);
    const auto info = vdec_->stream_info(vdec::VideoCodec::h264, packets[0].bytes);
    ASSERT_TRUE(info) << info.error();
    EXPECT_EQ(info->picture, (vdec::Size{kW, kH}));
    EXPECT_FALSE(vdec_->stream_info(vdec::VideoCodec::h264, {})) << "an empty stream is refused";
}

TEST_F(Vdec, MultiSlicePicturesDecodeWhenSentWhole) {
    // Three slices per picture. Sent one packet per frame they decode
    // exactly; sent slice by slice (NAL mode) the pictures are garbage
    // (measured, ~9 dB), which is why `InputMode` warns about it.
    const auto packets = encode(h264(), 4, std::nullopt, std::nullopt, 10U);
    ASSERT_EQ(packets.size(), 4U);
    ASSERT_EQ(nal_units(packets[0].bytes).size(), 5U) << "SPS, PPS and three IDR slices";
    ASSERT_EQ(nal_units(packets[1].bytes).size(), 3U);
    const auto whole_group = vdec::Group::create(*vdec_, group_config(vdec::Payload::h264));
    ASSERT_TRUE(whole_group) << whole_group.error();
    const auto whole = decode(*whole_group, packets);
    ASSERT_EQ(whole.size(), 4U);
    for (std::uint32_t k = 0; k < whole.size(); ++k) {
        EXPECT_GT(luma_quality(whole[k], k).psnr, 38.0) << "frame " << k;
    }

    auto config  = group_config(vdec::Payload::h264);
    config.input = vdec::InputMode::nal;
    const auto split_group = vdec::Group::create(*vdec_, config);
    ASSERT_TRUE(split_group) << split_group.error();
    auto decoding = split_group->start();
    ASSERT_TRUE(decoding);
    for (std::uint32_t k = 0; k < packets.size(); ++k) {
        for (const auto unit : nal_units(packets[k].bytes)) {
            ASSERT_TRUE(decoding->send(unit, meta(k), *Timeout::after(1s)));
        }
    }
    ASSERT_TRUE(decoding->finish(*Timeout::after(1s)));
    const auto split = drain(*split_group);
    std::cout << "slice by slice in NAL mode: " << split.size() << " pictures, PSNR";
    for (std::uint32_t k = 0; k < split.size(); ++k) {
        std::cout << ' ' << luma_quality(split[k], k).psnr;
    }
    std::cout << '\n';
    EXPECT_EQ(split.size(), 4U) << "one picture per frame, not per slice";
}

// --- QP-map block marks, observed through the decoder ------------------------------------------------

TEST_F(Vdec, SkipMarkedBlocksRepeatTheReferencePicture) {
    // P frames with their top half skip-marked: those blocks are copies of
    // the previous picture while the source keeps changing; the bottom half
    // follows the source.
    constexpr std::uint32_t columns = kW / 16;
    constexpr std::uint32_t rows    = kH / 16;
    std::vector<venc::QpBlock> blocks;
    for (std::uint32_t r = 0; r < rows; ++r) {
        for (std::uint32_t c = 0; c < columns; ++c) {
            blocks.push_back({.qp = 20, .mark = r < rows / 2 ? venc::BlockMark::marked : venc::BlockMark::none});
        }
    }
    const auto marked = venc::QpMap::from_blocks(*sys_, venc::Payload::h264, {kW, kH}, venc::QpMapUnit::px16,
                                                 venc::QpKind::absolute, blocks);
    ASSERT_TRUE(marked) << marked.error();
    const venc::QpMapMeta meta{.values = venc::QpMapValues::absolute,
                               .flags  = venc::QpMapFlags::skip,
                               .unit   = venc::QpMapUnit::px16};
    auto config = h264();
    config.rate = venc::VideoRateControl::qp_map({.gop = 30, .target_kbps = 4000, .qp_map = meta});
    const auto packets = encode(config, 4, std::nullopt, std::nullopt, std::nullopt, [&](std::uint32_t) {
        return std::optional<venc::FrameControl>{venc::FrameControl{.qp_map = *marked, .block_start_qp = 20}};
    });
    ASSERT_EQ(packets.size(), 4U);
    const auto group = vdec::Group::create(*vdec_, group_config(vdec::Payload::h264));
    ASSERT_TRUE(group) << group.error();
    const auto frames = decode(*group, packets);
    ASSERT_EQ(frames.size(), 4U);
    // Stay 8 rows clear of the boundary, where deblocking touches skipped blocks.
    constexpr std::size_t top_end      = kH / 2 - 8;
    constexpr std::size_t bottom_start = kH / 2 + 8;
    for (std::uint32_t k = 1; k < frames.size(); ++k) {
        const double repeat = luma_mad_between(frames[k], frames[k - 1], 0, top_end);
        const double stale  = luma_mad_rows(frames[k], k, 0, top_end);
        const double fresh  = luma_mad_rows(frames[k], k, bottom_start, kH);
        std::cout << "frame " << k << ": top vs previous picture MAD " << repeat << ", top vs source " << stale
                  << ", bottom vs source " << fresh << '\n';
        EXPECT_EQ(repeat, 0.0) << "frame " << k;
        EXPECT_GT(stale, 2.0 * k) << "frame " << k << ": the source moved 3 levels per frame";
        EXPECT_LT(fresh, 2.0) << "frame " << k;
    }
}

TEST_F(Vdec, IpcmMarkedBlocksDecodeLosslessly) {
    // Every eighth macroblock row IPCM-marked (H.264 IPCM maps use 16 px
    // units), everything else at QP 45: the marked rows come back exactly.
    constexpr std::uint32_t columns = kW / 16;
    constexpr std::uint32_t rows    = kH / 16;
    const auto is_marked = [](std::uint32_t r) { return r % 8 == 0; };
    std::vector<venc::QpBlock> blocks;
    for (std::uint32_t r = 0; r < rows; ++r) {
        for (std::uint32_t c = 0; c < columns; ++c) {
            blocks.push_back({.qp = 45, .mark = is_marked(r) ? venc::BlockMark::marked : venc::BlockMark::none});
        }
    }
    const auto map = venc::QpMap::from_blocks(*sys_, venc::Payload::h264, {kW, kH}, venc::QpMapUnit::px16,
                                              venc::QpKind::absolute, blocks);
    ASSERT_TRUE(map) << map.error();
    const auto packets_with = [&](venc::QpMapFlags flags) {
        const venc::QpMapMeta meta{.values = venc::QpMapValues::absolute, .flags = flags, .unit = venc::QpMapUnit::px16};
        auto config = h264();
        config.rate = venc::VideoRateControl::qp_map({.gop = 30, .target_kbps = 4000, .qp_map = meta});
        return encode(config, 3, std::nullopt, std::nullopt, std::nullopt, [&](std::uint32_t) {
            return std::optional<venc::FrameControl>{venc::FrameControl{.qp_map = *map, .block_start_qp = 45}};
        });
    };
    const auto plain = packets_with(venc::QpMapFlags::disabled);
    const auto ipcm  = packets_with(venc::QpMapFlags::ipcm);
    ASSERT_EQ(plain.size(), 3U);
    ASSERT_EQ(ipcm.size(), 3U);
    // 4 marked rows x 40 macroblocks x 384 raw bytes each, per frame.
    constexpr std::size_t raw_bytes = 4U * columns * 384U;
    for (std::size_t k = 0; k < 3; ++k) {
        std::cout << "frame " << k << ": " << plain[k].bytes.size() << " B plain, " << ipcm[k].bytes.size()
                  << " B with IPCM rows\n";
        EXPECT_GE(ipcm[k].bytes.size(), plain[k].bytes.size() + raw_bytes) << "frame " << k;
    }
    const auto group = vdec::Group::create(*vdec_, group_config(vdec::Payload::h264));
    ASSERT_TRUE(group) << group.error();
    const auto frames = decode(*group, ipcm);
    ASSERT_EQ(frames.size(), 3U);
    for (std::uint32_t k = 0; k < frames.size(); ++k) {
        for (std::uint32_t r = 0; r < rows; ++r) {
            // Rows 3..12 of each macroblock row: clear of horizontal-edge deblocking.
            const double mad = luma_mad_rows(frames[k], k, r * 16 + 3, r * 16 + 13);
            if (is_marked(r)) {
                EXPECT_EQ(mad, 0.0) << "frame " << k << " macroblock row " << r;
            } else if (r == 4) {
                EXPECT_GT(mad, 0.0) << "frame " << k << ": QP 45 rows are lossy";
            }
        }
    }
}

// --- Output compression -----------------------------------------------------------------------------

TEST_F(Vdec, LossyOutputIsReportedAndSmaller) {
    const auto packets = encode(h264(), 3);
    ASSERT_EQ(packets.size(), 3U);
    const auto lossy                      = *vdec::OutputCompression::lossy(4);
    auto config                           = group_config(vdec::Payload::h264);
    config.outputs[0]->output.compression = lossy;
    const auto group = vdec::Group::create(*vdec_, config);
    ASSERT_TRUE(group) << group.error();
    EXPECT_EQ(group->channel(0)->output().value().compression, lossy);
    EXPECT_FALSE(vdec::OutputCompression::lossy(axera::Compression::max_lossy_level + 1));
    const auto frames = decode(*group, packets);
    ASSERT_EQ(frames.size(), 3U);
    for (std::uint32_t k = 0; k < frames.size(); ++k) {
        EXPECT_EQ(frames[k].meta().compression, lossy.frames()) << "frame " << k;
        EXPECT_EQ(frames[k].meta().user_data, 100U + k);
    }
    const std::uint32_t plain_bytes = vdec::frame_buffer_bytes(vdec::Payload::h264, PixelFormat::yuv420_semiplanar, 768, kH);
    const std::uint32_t fbc_bytes   = vdec::frame_buffer_bytes(vdec::Payload::h264, PixelFormat::yuv420_semiplanar, 768, kH,
                                                               lossy.frames());
    std::cout << "frame buffer: " << plain_bytes << " B plain, " << fbc_bytes << " B lossy level 4\n";
    EXPECT_LT(fbc_bytes, plain_bytes * 6 / 10) << "level 4 keeps 128 of 256 bytes per 128x2 tile";
}

TEST_F(Vdec, LossyOutputDecompressesThroughALink) {
    // The pixels of a lossy channel, as IVPS receives them over a link and
    // writes them uncompressed. (Handing a received compressed frame to the
    // one-shot IVPS engines instead produced garbage, measured.)
    auto ivps = axera::ivps::Ivps::acquire(*sys_);
    ASSERT_TRUE(ivps) << ivps.error();
    const axera::ivps::GroupConfig same{
        .input   = {},
        .outputs = {axera::ivps::OutputChannel{
            .pipe       = {.first = axera::ivps::Filter::tdp(
                               {.width = kW, .height = kH, .stride = kW, .format = PixelFormat::yuv420_semiplanar})},
            .fifo_depth = 2,
            .pool       = axera::ivps::PoolSource::private_frames(3),
        }},
        .pool = axera::ivps::PoolSource::private_frames(3),
    };
    const auto resize = axera::ivps::Group::create(*ivps, same);
    ASSERT_TRUE(resize) << resize.error();
    const auto packets = encode(h264(), 3);
    ASSERT_EQ(packets.size(), 3U);
    auto config = group_config(vdec::Payload::h264, 0);
    config.outputs[0]->output.compression = *vdec::OutputCompression::lossy(4);
    const auto group = vdec::Group::create(*vdec_, config);
    ASSERT_TRUE(group) << group.error();
    const auto link = axera::Link::create(*sys_, group->channel(0)->endpoint(), resize->endpoint());
    ASSERT_TRUE(link) << link.error();
    auto decoding = group->start();
    ASSERT_TRUE(decoding);
    for (std::uint32_t k = 0; k < packets.size(); ++k) {
        ASSERT_TRUE(decoding->send(packets[k].bytes, meta(k), *Timeout::after(1s)));
        const auto got = resize->channel(0)->receive(*Timeout::after(1s));
        ASSERT_TRUE(got) << got.error();
        ASSERT_TRUE(got->has_value()) << "no IVPS output for packet " << k;
        const Frame& f = **got;
        EXPECT_EQ(f.meta().compression, axera::Compression::none());
        EXPECT_EQ(f.meta().user_data, 100U + k);
        const Quality q = luma_quality(f, k);
        const double chroma = chroma_mad(f);
        std::cout << "lossy level 4 through a link: frame " << k << " PSNR " << q.psnr << " dB, chroma MAD " << chroma
                  << '\n';
        EXPECT_GT(q.psnr, 38.0) << "frame " << k;
        EXPECT_LT(chroma, 3.0) << "frame " << k;
    }
}

TEST_F(Vdec, OneShotEnginesRefuseCompressedFrames) {
    auto ivps = axera::ivps::Ivps::acquire(*sys_);
    ASSERT_TRUE(ivps) << ivps.error();
    const auto packets = encode(h264(), 3);
    ASSERT_EQ(packets.size(), 3U);
    auto config                           = group_config(vdec::Payload::h264);
    config.outputs[0]->output.compression = *vdec::OutputCompression::lossy(4);
    const auto group                      = vdec::Group::create(*vdec_, config);
    ASSERT_TRUE(group) << group.error();
    const auto frames = decode(*group, packets);
    ASSERT_EQ(frames.size(), 3U);

    const auto layout = axera::ImageLayout::create(PixelFormat::yuv420_semiplanar, kW, kH);
    ASSERT_TRUE(layout);
    for (std::uint32_t k = 0; k < frames.size(); ++k) {
        auto buffer = UncachedBuffer::allocate(*sys_, layout->total_bytes(), "codec_vdec_oneshot");
        ASSERT_TRUE(buffer) << buffer.error();
        auto plain = Frame::in_buffer(*sys_, *buffer, *layout);
        ASSERT_TRUE(plain) << plain.error();
        // Measured on AX650: TDP, VPP and VGP all return success and write
        // garbage (8.5-9 dB) for a compressed source, with the SDK struct
        // byte-identical to what the link path decompresses correctly. So the
        // one-shot engines refuse compressed sources instead.
        const auto stretch = axera::ivps::AspectRatio::stretch();
        EXPECT_FALSE(ivps->tdp().crop_resize(frames[k], *plain, stretch)) << "frame " << k;
        EXPECT_FALSE(ivps->vpp().crop_resize(frames[k], *plain, stretch)) << "frame " << k;
        EXPECT_FALSE(ivps->vgp().crop_resize(frames[k], *plain, stretch)) << "frame " << k;
    }
}

// --- 10-bit ---------------------------------------------------------------------------------------

/// Every 16-bit sample of plane `i` of a P010 frame, row by row (stride
/// padding skipped), full frame.
[[nodiscard]] std::vector<std::uint16_t> p010_samples(const Frame& f, std::size_t i) {
    std::vector<std::uint16_t> out;
    const auto planes = f.map_planes<axera::Caching::uncached>();
    EXPECT_TRUE(planes) << planes.error();
    if (!planes) {
        return out;
    }
    const auto bytes          = (*planes)[i].bytes();
    const std::size_t pitch   = std::size_t{f.planes()[i].stride} * 2; // 16-bit samples
    const std::size_t rows    = i == 0 ? f.height() : f.height() / 2;
    const std::size_t samples = f.width(); // luma: width; interleaved UV: width/2 pairs
    EXPECT_GE(bytes.size(), pitch * (rows - 1) + samples * 2) << "plane " << i << " holds its last row";
    for (std::size_t r = 0; r < rows; ++r) {
        for (std::size_t c = 0; c < samples; ++c) {
            const std::size_t at = r * pitch + c * 2;
            out.push_back(static_cast<std::uint16_t>(std::to_integer<unsigned>(bytes[at]) |
                                                     (std::to_integer<unsigned>(bytes[at + 1]) << 8U)));
        }
    }
    return out;
}

TEST_F(Vdec, TenBitH265RoundTripsThroughP010) {
    // A P010 source (the 8-bit test pattern scaled to 10 bits) encoded as
    // H.265 Main10 and decoded back to P010: every sample of every row, the
    // last one included, comes back close. A pixel-for-byte stride mix-up on
    // either side halves the pitch of these 16-bit planes and shows here.
    const auto layout = ImageLayout::create(PixelFormat::yuv420_semiplanar_10bit_p010, kW, kH, axera::StrideAlignment::x16);
    ASSERT_TRUE(layout);
    const auto source_value = [](std::size_t plane, std::size_t r, std::size_t c, std::uint32_t k) -> std::uint16_t {
        const std::uint32_t v8 = plane == 0 ? luma(r, c, k) : chroma(r, c);
        return static_cast<std::uint16_t>(v8 * 4U << 6U); // P010: 10 significant bits at the top
    };
    std::vector<Image> sources;
    for (std::uint32_t k = 0; k < 4; ++k) {
        auto buffer = UncachedBuffer::allocate(*sys_, layout->total_bytes(), "codec_vdec_p010");
        ASSERT_TRUE(buffer) << buffer.error();
        auto frame = Frame::in_buffer(*sys_, *buffer, *layout, {.sequence = k});
        ASSERT_TRUE(frame) << frame.error();
        for (std::size_t i = 0; i < 2; ++i) {
            auto planes = frame->map_planes<axera::Caching::uncached>();
            ASSERT_TRUE(planes);
            auto bytes              = (*planes)[i].bytes();
            const std::size_t pitch = std::size_t{frame->planes()[i].stride} * 2;
            for (std::size_t r = 0; r < (i == 0 ? kH : kH / 2); ++r) {
                for (std::size_t c = 0; c < kW; ++c) {
                    const std::uint16_t v = source_value(i, r, c, k);
                    bytes[r * pitch + c * 2]     = std::byte{static_cast<std::uint8_t>(v & 0xFFU)};
                    bytes[r * pitch + c * 2 + 1] = std::byte{static_cast<std::uint8_t>(v >> 8U)};
                }
            }
        }
        sources.push_back({*buffer, *frame});
    }

    venc::VideoChannelConfig config{
        .codec     = venc::VideoCodec::h265(venc::H265Profile::main10),
        .settings  = {.picture = {kW, kH}},
        .rate      = venc::VideoRateControl::fixed_qp({.gop = 10, .intra = 16, .predicted = 18, .bidirectional = 18}),
        .bit_depth = venc::StreamBitDepth::bit10,
    };
    const auto chn = venc::VideoChannel::create(*venc_, config);
    ASSERT_TRUE(chn) << chn.error();
    std::vector<Packet> packets;
    {
        auto encoding = chn->start();
        ASSERT_TRUE(encoding);
        for (const Image& src : sources) {
            const auto sent = encoding->send(src.frame, *Timeout::after(1s));
            ASSERT_TRUE(sent) << sent.error();
            const auto got = chn->receive(*Timeout::after(2s));
            ASSERT_TRUE(got && got->has_value()) << (got ? "timeout" : got.error());
            packets.push_back({{(*got)->bytes().begin(), (*got)->bytes().end()}, (*got)->sequence()});
        }
    }
    const auto info = vdec_->stream_info(vdec::VideoCodec::h265, packets[0].bytes);
    ASSERT_TRUE(info) << info.error();
    EXPECT_EQ(info->luma_bit_depth, 10U);
    EXPECT_EQ(info->chroma_bit_depth, 10U);

    auto group_cfg                   = group_config(vdec::Payload::h265);
    group_cfg.outputs[0]->output.format = PixelFormat::yuv420_semiplanar_10bit_p010;
    const auto group = vdec::Group::create(*vdec_, group_cfg);
    ASSERT_TRUE(group) << group.error();
    const auto output = group->channel(0)->output();
    ASSERT_TRUE(output) << output.error();
    std::cout << "P010 channel stride " << output->stride.value_or(0) << " px\n";
    EXPECT_EQ(output->stride, std::optional<std::uint32_t>{kW}) << "1280-byte rows are already 256-aligned";
    const auto frames = decode(*group, packets);
    ASSERT_EQ(frames.size(), 4U);
    for (std::uint32_t k = 0; k < frames.size(); ++k) {
        const Frame& f = frames[k];
        ASSERT_EQ(f.format(), PixelFormat::yuv420_semiplanar_10bit_p010);
        ASSERT_EQ(f.width(), kW);
        ASSERT_EQ(f.height(), kH);
        EXPECT_EQ(f.planes()[0].stride, kW) << "frame " << k;
        for (std::size_t i = 0; i < 2; ++i) {
            const auto got = p010_samples(f, i);
            ASSERT_EQ(got.size(), (i == 0 ? std::size_t{kW} * kH : std::size_t{kW} * kH / 2));
            double sad         = 0;
            double sad_last    = 0;
            const std::size_t rows = i == 0 ? kH : kH / 2;
            for (std::size_t r = 0; r < rows; ++r) {
                for (std::size_t c = 0; c < kW; ++c) {
                    const double d = std::abs(static_cast<double>(got[r * kW + c] >> 6U) -
                                              static_cast<double>(source_value(i, r, c, k) >> 6U));
                    sad += d;
                    if (r == rows - 1) {
                        sad_last += d;
                    }
                }
            }
            const double mad      = sad / static_cast<double>(got.size());
            const double mad_last = sad_last / kW;
            if (k == 0) {
                std::cout << (i == 0 ? "luma" : "chroma") << " 10-bit MAD " << mad << ", last row " << mad_last
                          << " (first sample " << (got[0] >> 6U) << " vs " << (source_value(i, 0, 0, k) >> 6U) << ")\n";
            }
            EXPECT_LT(mad, 8.0) << "frame " << k << " plane " << i;
            EXPECT_LT(mad_last, 8.0) << "frame " << k << " plane " << i << " last row";
        }
    }
}

TEST_F(Vdec, PackedYuyvInputEncodesTheWholePicture) {
    // YUYV is one plane of 16-bit pixels: its row pitch in bytes is twice its
    // stride in pixels (the SDK sample uses 2 * width). Encoded as H.264 and
    // decoded, every luma row including the last matches the source.
    const auto layout = ImageLayout::create(PixelFormat::yuv422_interleaved_yuyv, kW, kH, axera::StrideAlignment::x16);
    ASSERT_TRUE(layout);
    std::vector<Image> sources;
    for (std::uint32_t k = 0; k < 3; ++k) {
        auto buffer = UncachedBuffer::allocate(*sys_, layout->total_bytes(), "codec_vdec_yuyv");
        ASSERT_TRUE(buffer) << buffer.error();
        auto frame = Frame::in_buffer(*sys_, *buffer, *layout, {.sequence = k});
        ASSERT_TRUE(frame) << frame.error();
        auto bytes              = buffer->bytes();
        const std::size_t pitch = std::size_t{frame->planes()[0].stride} * 2;
        ASSERT_GE(bytes.size(), pitch * kH);
        for (std::size_t r = 0; r < kH; ++r) {
            for (std::size_t c = 0; c < kW; ++c) {
                bytes[r * pitch + c * 2]     = std::byte{luma(r, c, k)};
                bytes[r * pitch + c * 2 + 1] = std::byte{128}; // U and V alternate: grey chroma
            }
        }
        sources.push_back({*buffer, *frame});
    }
    const auto chn = venc::VideoChannel::create(*venc_, h264());
    ASSERT_TRUE(chn) << chn.error();
    std::vector<Packet> packets;
    {
        auto encoding = chn->start();
        ASSERT_TRUE(encoding);
        for (const Image& src : sources) {
            const auto sent = encoding->send(src.frame, *Timeout::after(1s));
            ASSERT_TRUE(sent) << sent.error();
            const auto got = chn->receive(*Timeout::after(2s));
            ASSERT_TRUE(got && got->has_value()) << (got ? "timeout" : got.error());
            packets.push_back({{(*got)->bytes().begin(), (*got)->bytes().end()}, (*got)->sequence()});
        }
    }
    const auto group = vdec::Group::create(*vdec_, group_config(vdec::Payload::h264));
    ASSERT_TRUE(group) << group.error();
    const auto frames = decode(*group, packets);
    ASSERT_EQ(frames.size(), 3U);
    for (std::uint32_t k = 0; k < frames.size(); ++k) {
        const double all  = luma_mad_rows(frames[k], k, 0, kH);
        const double last = luma_mad_rows(frames[k], k, kH - 1, kH);
        std::cout << "YUYV frame " << k << ": luma MAD " << all << ", last row " << last << '\n';
        EXPECT_LT(all, 2.0) << "frame " << k;
        EXPECT_LT(last, 2.0) << "frame " << k;
    }
}

TEST_F(Vdec, OptionsMustMatchTheLiveModule) {
    EXPECT_FALSE(vdec::Vdec::acquire(*sys_, {.max_groups = 4}));
    EXPECT_TRUE(vdec::Vdec::acquire(*sys_));
}

} // namespace
