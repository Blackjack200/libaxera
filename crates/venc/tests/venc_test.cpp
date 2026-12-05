#include <axera/frame/format.hpp>
#include <axera/frame/frame.hpp>
#include <axera/ivps/group.hpp>
#include <axera/ivps/ivps.hpp>
#include <axera/sys/cmm.hpp>
#include <axera/sys/module.hpp>
#include <axera/sys/sys.hpp>
#include <axera/sys/timeout.hpp>
#include <axera/venc/types.hpp>
#include <axera/venc/venc.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <optional>
#include <random>
#include <span>
#include <string>
#include <string_view>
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
namespace venc = axera::venc;

constexpr std::uint32_t kW = 640;
constexpr std::uint32_t kH = 480;
constexpr float kFps       = 30.0F;

/// A frame with its own uncached buffer, writable from the CPU.
struct Image {
    UncachedBuffer buffer;
    Frame frame;

    [[nodiscard]] std::span<std::byte> plane(std::size_t i) const {
        const auto& p       = frame.planes()[i];
        UncachedBuffer view = buffer;
        return view.bytes().subspan(std::to_underlying(p.phys) - std::to_underlying(buffer.phys()), p.bytes);
    }
};

/// Synthetic content: a moving gradient (cheap to code), moving texture
/// with light noise (moderately hard), or white noise (incompressible).
enum class Pattern : std::uint8_t { gradient, texture, noise };

/// One NAL unit found by scanning Annex-B start codes.
struct Unit {
    std::size_t offset; // of the NAL header
    std::uint8_t header;
};

[[nodiscard]] std::vector<Unit> annexb_units(std::span<const std::byte> bytes) {
    std::vector<Unit> units;
    for (std::size_t i = 0; i + 3 < bytes.size(); ++i) {
        if (bytes[i] == std::byte{0} && bytes[i + 1] == std::byte{0} && bytes[i + 2] == std::byte{1}) {
            units.push_back({i + 3, std::to_integer<std::uint8_t>(bytes[i + 3])});
            i += 2;
        }
    }
    return units;
}

[[nodiscard]] std::uint8_t h264_type(std::uint8_t header) { return header & 0x1FU; }
[[nodiscard]] std::uint8_t h265_type(std::uint8_t header) { return (header >> 1U) & 0x3FU; }

[[nodiscard]] std::vector<std::uint8_t> nal_types(std::span<const std::byte> bytes, venc::Payload codec) {
    std::vector<std::uint8_t> types;
    for (const Unit& u : annexb_units(bytes)) {
        types.push_back(codec == venc::Payload::h264 ? h264_type(u.header) : h265_type(u.header));
    }
    return types;
}

[[nodiscard]] bool contains(std::span<const std::byte> hay, std::string_view needle) {
    const auto it = std::ranges::search(hay, needle, [](std::byte b, char c) {
        return std::to_integer<char>(b) == c;
    });
    return !it.empty();
}

/// A received packet, copied out of the channel's buffer.
struct Packet {
    std::vector<std::byte> bytes;
    venc::PictureType type;
    std::uint64_t sequence;
    std::uint64_t user_data;
    axera::PtsClock::time_point pts;
    std::vector<venc::Nalu> nalus;
};

[[nodiscard]] Packet copy_out(const venc::Stream& s) {
    return {{s.bytes().begin(), s.bytes().end()}, s.picture_type(), s.sequence(), s.user_data(), s.pts(),
            {s.nalus().begin(), s.nalus().end()}};
}

[[nodiscard]] bool is_jpeg(std::span<const std::byte> b) {
    return b.size() > 4 && b[0] == std::byte{0xFF} && b[1] == std::byte{0xD8} && b[b.size() - 2] == std::byte{0xFF} &&
           b[b.size() - 1] == std::byte{0xD9};
}

[[nodiscard]] std::size_t total_bytes(std::span<const Packet> packets) {
    std::size_t n = 0;
    for (const Packet& p : packets) {
        n += p.bytes.size();
    }
    return n;
}

[[nodiscard]] double kbps(std::span<const Packet> packets, float fps) {
    return static_cast<double>(total_bytes(packets)) * 8.0 / 1000.0 / (static_cast<double>(packets.size()) / fps);
}

/// Factors of the texture pattern, computed once: sin((c + 4k) / 3) by
/// column index and cos(r / 5) by row (the same doubles as computing them
/// per pixel, at a fraction of the cost).
struct TextureTables {
    std::vector<double> sin_by_column;
    std::vector<double> cos_by_row;

    static const TextureTables& get() {
        static const TextureTables tables = [] {
            TextureTables t;
            for (std::size_t i = 0; i < 4096; ++i) {
                t.sin_by_column.push_back(std::sin(static_cast<double>(i) / 3.0));
            }
            for (std::size_t r = 0; r < 2048; ++r) {
                t.cos_by_row.push_back(std::cos(static_cast<double>(r) / 5.0));
            }
            return t;
        }();
        return tables;
    }
};

class Venc : public ::testing::Test {
protected:
    // One module for the whole suite: AX_VENC_Init plus Deinit took ~2 s
    // together (measured), which dominated every test when done per test.
    static void SetUpTestSuite() {
        auto sys = Sys::acquire();
        if (!sys) {
            suite_error_ = sys.error();
            return;
        }
        auto venc = venc::Venc::acquire(*sys);
        if (!venc) {
            suite_error_ = venc.error();
            return;
        }
        suite_sys_.emplace(*sys);
        suite_venc_.emplace(*venc);
    }
    static void TearDownTestSuite() {
        suite_venc_.reset();
        suite_sys_.reset();
    }

    void SetUp() override {
        ASSERT_TRUE(suite_venc_) << suite_error_;
        sys_  = suite_sys_;
        venc_ = suite_venc_;
    }

    static inline std::optional<Sys> suite_sys_;
    static inline std::optional<venc::Venc> suite_venc_;
    static inline std::string suite_error_;

    Image nv12(Pattern pattern, std::uint32_t k, std::uint32_t w = kW, std::uint32_t h = kH) {
        const auto layout = ImageLayout::create(PixelFormat::yuv420_semiplanar, w, h, axera::StrideAlignment::x16);
        EXPECT_TRUE(layout);
        auto buffer = UncachedBuffer::allocate(*sys_, layout->total_bytes(), "codec_venc_test");
        EXPECT_TRUE(buffer) << buffer.error();
        auto frame = Frame::in_buffer(*sys_, *buffer, *layout,
                                      {.pts = axera::PtsClock::time_point{std::chrono::microseconds{1000 + 33333 * k}},
                                       .sequence  = k,
                                       .user_data = 0xC0DE0000U + k});
        EXPECT_TRUE(frame) << frame.error();
        Image img{*buffer, *frame};
        const std::uint32_t stride = img.frame.planes()[0].stride;
        auto y                     = img.plane(0);
        auto uv                    = img.plane(1);
        if (pattern == Pattern::gradient) {
            for (std::size_t r = 0; r < h; ++r) {
                for (std::size_t c = 0; c < w; ++c) {
                    y[r * stride + c] = std::byte{static_cast<std::uint8_t>(c / 2 + r / 4 + 3 * k)};
                }
            }
            for (std::size_t r = 0; r < h / 2; ++r) {
                for (std::size_t c = 0; c < w; ++c) {
                    uv[r * stride + c] = std::byte{static_cast<std::uint8_t>((c & 1U) != 0 ? 100 + r / 8 : 150 - c / 16)};
                }
            }
        } else if (pattern == Pattern::texture) {
            std::mt19937 rng{k + 1};
            const TextureTables& t = TextureTables::get();
            for (std::size_t r = 0; r < h; ++r) {
                for (std::size_t c = 0; c < w; ++c) {
                    const double v = 128.0 + 60.0 * t.sin_by_column.at(c + 4 * std::size_t{k}) * t.cos_by_row.at(r);
                    y[r * stride + c] = std::byte{static_cast<std::uint8_t>(std::clamp(v + static_cast<double>(rng() % 17) - 8.0, 0.0, 255.0))};
                }
            }
            std::ranges::fill(uv, std::byte{128});
        } else {
            std::mt19937 rng{k + 1};
            for (std::byte& b : y) {
                b = std::byte{static_cast<std::uint8_t>(rng())};
            }
            for (std::byte& b : uv) {
                b = std::byte{static_cast<std::uint8_t>(128 + (rng() % 32) - 16)};
            }
        }
        return img;
    }

    [[nodiscard]] static venc::ChannelSettings settings(std::uint32_t w = kW, std::uint32_t h = kH) {
        return {.picture = {w, h}};
    }

    [[nodiscard]] static venc::VideoChannelConfig h264(venc::VideoRateControl rc) {
        return {.codec = venc::VideoCodec::h264(), .settings = settings(), .rate = rc};
    }

    [[nodiscard]] static venc::VideoRateControl cbr(std::uint32_t kbps, std::uint32_t gop = 30) {
        return venc::VideoRateControl::cbr({.gop = gop, .kbps = kbps});
    }

    [[nodiscard]] static venc::VideoRateControl fixed(std::uint8_t qp, std::uint32_t gop = 30) {
        return venc::VideoRateControl::fixed_qp({.gop = gop, .intra = qp, .predicted = qp, .bidirectional = qp});
    }

    /// Encode `count` frames one at a time; one packet per frame expected.
    std::vector<Packet> encode(const venc::Channel& channel, Pattern pattern, std::uint32_t count,
                               std::uint32_t first = 0) {
        auto encoding = channel.start();
        EXPECT_TRUE(encoding) << encoding.error();
        std::vector<Packet> packets;
        for (std::uint32_t k = first; k < first + count; ++k) {
            const Image img = nv12(pattern, k);
            const auto sent = encoding->send(img.frame, *Timeout::after(1s));
            EXPECT_TRUE(sent && *sent == axera::Delivery::accepted) << (sent ? "queue full" : sent.error());
            const auto got = channel.receive(*Timeout::after(2s));
            EXPECT_TRUE(got && got->has_value()) << (got ? "timeout" : got.error());
            if (got && *got) {
                packets.push_back(copy_out(**got));
            }
        }
        return packets;
    }

    std::optional<Sys> sys_;
    std::optional<venc::Venc> venc_;
};

// --- Streams ---------------------------------------------------------------------------

TEST_F(Venc, VideoChannelCanUseRequestedId) {
    constexpr std::int32_t id = 3;
    {
        const auto channel = venc::VideoChannel::create_at(*venc_, id, h264(cbr(2000)));
        ASSERT_TRUE(channel) << channel.error();
        EXPECT_EQ(channel->sdk_id(), id);
        EXPECT_FALSE(venc::VideoChannel::create_at(*venc_, id, h264(cbr(2000))));
    }
    const auto recreated = venc::VideoChannel::create_at(*venc_, id, h264(cbr(2000)));
    ASSERT_TRUE(recreated) << recreated.error();
}

TEST_F(Venc, H264StreamIsAnnexBWithParameterSetsAtEachIdr) {
    const auto chn = venc::VideoChannel::create(*venc_, h264(cbr(2000, 10)));
    ASSERT_TRUE(chn) << chn.error();
    EXPECT_EQ(chn->payload(), venc::Payload::h264);
    const auto packets = encode(*chn, Pattern::gradient, 25);
    ASSERT_EQ(packets.size(), 25U);
    for (std::size_t i = 0; i < packets.size(); ++i) {
        const Packet& p = packets[i];
        ASSERT_GE(p.bytes.size(), 5U);
        EXPECT_EQ(p.bytes[0], std::byte{0});
        EXPECT_EQ(p.bytes[1], std::byte{0});
        EXPECT_EQ(p.bytes[2], std::byte{0});
        EXPECT_EQ(p.bytes[3], std::byte{1});
        EXPECT_EQ(p.sequence, i);
        EXPECT_EQ(p.user_data, 0xC0DE0000U + i);
        EXPECT_EQ(p.pts.time_since_epoch(), std::chrono::microseconds{1000 + 33333 * i});
        // The SDK's NALU table agrees with the start codes in the bytes.
        const auto types = nal_types(p.bytes, venc::Payload::h264);
        ASSERT_EQ(types.size(), p.nalus.size()) << "packet " << i;
        for (std::size_t n = 0; n < types.size(); ++n) {
            EXPECT_EQ(types[n], p.nalus[n].type);
            EXPECT_EQ(std::to_integer<std::uint8_t>(p.bytes[p.nalus[n].offset + 4]) & 0x1FU, p.nalus[n].type);
        }
        if (i % 10 == 0) {
            EXPECT_EQ(p.type, venc::PictureType::intra) << "packet " << i;
            EXPECT_EQ(types, (std::vector<std::uint8_t>{7, 8, 5})) << "packet " << i;
        } else {
            EXPECT_EQ(p.type, venc::PictureType::predicted) << "packet " << i;
            EXPECT_EQ(types, (std::vector<std::uint8_t>{1})) << "packet " << i;
        }
    }
}

TEST_F(Venc, H265StreamCarriesVpsSpsPpsAndIdr) {
    auto config  = h264(fixed(30, 8));
    config.codec = venc::VideoCodec::h265();
    const auto chn = venc::VideoChannel::create(*venc_, config);
    ASSERT_TRUE(chn) << chn.error();
    EXPECT_EQ(chn->payload(), venc::Payload::h265);
    const auto packets = encode(*chn, Pattern::gradient, 10);
    ASSERT_EQ(packets.size(), 10U);
    EXPECT_EQ(nal_types(packets[0].bytes, venc::Payload::h265), (std::vector<std::uint8_t>{32, 33, 34, 19}));
    EXPECT_EQ(nal_types(packets[8].bytes, venc::Payload::h265), (std::vector<std::uint8_t>{32, 33, 34, 19}));
    EXPECT_EQ(nal_types(packets[1].bytes, venc::Payload::h265), (std::vector<std::uint8_t>{1}));
    EXPECT_EQ(packets[0].nalus.size(), 4U);
}

TEST_F(Venc, RequestIdrMakesTheNextFrameAnIdr) {
    const auto chn = venc::VideoChannel::create(*venc_, h264(cbr(2000, 1000)));
    ASSERT_TRUE(chn) << chn.error();
    auto encoding = chn->start();
    ASSERT_TRUE(encoding) << encoding.error();
    std::vector<Packet> packets;
    const auto one = [&](std::uint32_t k) {
        const Image img = nv12(Pattern::gradient, k);
        ASSERT_TRUE(encoding->send(img.frame, *Timeout::after(1s)));
        const auto got = chn->receive(*Timeout::after(2s));
        ASSERT_TRUE(got && got->has_value());
        packets.push_back(copy_out(**got));
    };
    for (std::uint32_t k = 0; k < 4; ++k) {
        one(k);
    }
    ASSERT_TRUE(chn->request_idr(venc::IdrTiming::deferred));
    for (std::uint32_t k = 4; k < 7; ++k) {
        one(k);
    }
    ASSERT_TRUE(chn->request_idr(venc::IdrTiming::instant));
    for (std::uint32_t k = 7; k < 10; ++k) {
        one(k);
    }
    ASSERT_EQ(packets.size(), 10U);
    for (std::size_t i = 0; i < packets.size(); ++i) {
        const bool idr = i == 0 || i == 4 || i == 7;
        EXPECT_EQ(packets[i].type == venc::PictureType::intra, idr) << "packet " << i;
        EXPECT_EQ(nal_types(packets[i].bytes, venc::Payload::h264).back(), idr ? 5 : 1) << "packet " << i;
    }
}

TEST_F(Venc, RequestIdrWithQueuedFrames) {
    // Measures which frame an IDR request lands on while earlier frames are
    // still queued, for both timings.
    for (const auto timing : {venc::IdrTiming::deferred, venc::IdrTiming::instant}) {
        const auto chn = venc::VideoChannel::create(*venc_, h264(cbr(2000, 1000)));
        ASSERT_TRUE(chn) << chn.error();
        auto encoding = chn->start();
        ASSERT_TRUE(encoding);
        std::vector<Image> images;
        for (std::uint32_t k = 0; k < 4; ++k) {
            images.push_back(nv12(Pattern::gradient, k));
            ASSERT_TRUE(encoding->send(images.back().frame, *Timeout::after(1s)));
        }
        ASSERT_TRUE(chn->request_idr(timing));
        for (std::uint32_t k = 4; k < 8; ++k) {
            images.push_back(nv12(Pattern::gradient, k));
            ASSERT_TRUE(encoding->send(images.back().frame, *Timeout::after(1s)));
        }
        std::vector<std::uint64_t> idrs;
        for (std::uint32_t k = 0; k < 8; ++k) {
            const auto got = chn->receive(*Timeout::after(2s));
            ASSERT_TRUE(got && got->has_value());
            if ((*got)->picture_type() == venc::PictureType::intra) {
                idrs.push_back((*got)->sequence());
            }
        }
        std::cout << (timing == venc::IdrTiming::instant ? "instant" : "deferred") << " IDR on frames:";
        for (const auto s : idrs) {
            std::cout << ' ' << s;
        }
        std::cout << '\n';
        ASSERT_GE(idrs.size(), 2U);
        EXPECT_EQ(idrs[0], 0U);
        EXPECT_GE(idrs[1], 1U);
        EXPECT_LE(idrs[1], 4U);
    }
}

// --- Rate control ---------------------------------------------------------------------------

TEST_F(Venc, CbrHoldsTheTargetBitRate) {
    std::array<double, 2> measured{};
    constexpr std::array<std::uint32_t, 2> targets{600, 3000};
    for (std::size_t t = 0; t < targets.size(); ++t) {
        const auto chn = venc::VideoChannel::create(*venc_, h264(cbr(targets.at(t), 30)));
        ASSERT_TRUE(chn) << chn.error();
        const auto packets = encode(*chn, Pattern::texture, 60);
        ASSERT_EQ(packets.size(), 60U);
        // Skip the first second while the controller settles.
        measured.at(t) = kbps(std::span{packets}.subspan(30), kFps);
        std::cout << "CBR target " << targets.at(t) << " kbps -> " << measured.at(t) << " kbps\n";
        EXPECT_GT(measured.at(t), targets.at(t) * 0.5);
        EXPECT_LT(measured.at(t), targets.at(t) * 1.5);
    }
    EXPECT_GT(measured[1], measured[0] * 3.0);
}

TEST_F(Venc, FixedQpAndQpLimitsControlSize) {
    const auto size_with = [&](venc::VideoRateControl rc) {
        const auto chn = venc::VideoChannel::create(*venc_, h264(rc));
        EXPECT_TRUE(chn) << chn.error();
        if (!chn) {
            return std::size_t{0};
        }
        const auto packets = encode(*chn, Pattern::gradient, 8);
        return total_bytes(packets);
    };
    const std::size_t fine   = size_with(fixed(12));
    const std::size_t coarse = size_with(fixed(45));
    std::cout << "fixed QP 12: " << fine << " B, QP 45: " << coarse << " B\n";
    EXPECT_GT(fine, coarse * 4);

    // A generous CBR target clamped to QP 45 lands where fixed QP 45 does.
    const std::size_t clamped = size_with(venc::VideoRateControl::cbr(
        {.gop = 30, .kbps = 20000, .qp = {.frames = {45, 45}, .intra = {45, 45}}}));
    std::cout << "CBR 20 Mbps with QP in [45, 45]: " << clamped << " B\n";
    EXPECT_LT(clamped, coarse * 2);
    EXPECT_LT(clamped * 3, fine);
}

TEST_F(Venc, QpMapDrivesPerBlockQuality) {
    const venc::QpMapMeta meta{.ctb_rc = venc::CtbRc::disabled,
                               .values = venc::QpMapValues::absolute,
                               .flags  = venc::QpMapFlags::disabled,
                               .unit   = venc::QpMapUnit::px16};
    const auto size_with = [&](std::int8_t qp) -> std::size_t {
        auto config = h264(venc::VideoRateControl::qp_map({.gop = 30, .target_kbps = 4000, .qp_map = meta}));
        const auto chn = venc::VideoChannel::create(*venc_, config);
        EXPECT_TRUE(chn) << chn.error();
        if (!chn) {
            return 0;
        }
        const std::vector<std::int8_t> values(std::size_t{kW / 16} * (kH / 16), qp);
        const auto map = venc::QpMap::from_blocks(*sys_, venc::Payload::h264, {kW, kH}, venc::QpMapUnit::px16,
                                                  venc::QpKind::absolute, values);
        EXPECT_TRUE(map) << map.error();
        auto encoding = chn->start();
        EXPECT_TRUE(encoding);
        std::size_t bytes = 0;
        for (std::uint32_t k = 0; k < 4; ++k) {
            const Image img = nv12(Pattern::gradient, k);
            const auto sent = encoding->send(img.frame, {.qp_map = *map, .block_start_qp = static_cast<std::uint32_t>(qp)},
                                             *Timeout::after(1s));
            EXPECT_TRUE(sent) << sent.error();
            const auto got = chn->receive(*Timeout::after(2s));
            EXPECT_TRUE(got && got->has_value());
            if (got && *got) {
                bytes += (*got)->bytes().size();
            }
        }
        return bytes;
    };
    const std::size_t fine   = size_with(12);
    const std::size_t coarse = size_with(45);
    std::cout << "QP map 12: " << fine << " B, QP map 45: " << coarse << " B\n";
    EXPECT_GT(fine, coarse * 3);
}

TEST_F(Venc, QpMapMarksLandInBitSevenOfTheirBlocks) {
    // H.264, 16 px units: one unit is one 16x16 CTB, i.e. four consecutive
    // bytes (its 8x8 blocks). Mark every third unit.
    constexpr std::uint32_t columns = kW / 16;
    constexpr std::uint32_t rows    = kH / 16;
    std::vector<venc::QpBlock> blocks;
    for (std::uint32_t i = 0; i < columns * rows; ++i) {
        blocks.push_back({.qp = static_cast<std::int8_t>(20 + i % 7),
                          .mark = i % 3 == 0 ? venc::BlockMark::marked : venc::BlockMark::none});
    }
    const auto map = venc::QpMap::from_blocks(*sys_, venc::Payload::h264, {kW, kH}, venc::QpMapUnit::px16,
                                              venc::QpKind::absolute, blocks);
    ASSERT_TRUE(map) << map.error();
    ASSERT_EQ(map->size(), venc::QpMap::bytes_for(venc::Payload::h264, {kW, kH}));
    const auto view = UncachedBuffer::map_unchecked(*sys_, map->phys(), static_cast<std::uint32_t>(map->size()), nullptr);
    ASSERT_TRUE(view) << view.error();
    const auto bytes = std::as_const(*view).bytes();
    for (std::uint32_t i = 0; i < columns * rows; ++i) {
        const std::uint8_t expected = static_cast<std::uint8_t>(((20 + i % 7) << 1) | 1 | (i % 3 == 0 ? 0x80 : 0));
        for (std::uint32_t b = 0; b < 4; ++b) {
            ASSERT_EQ(std::to_integer<std::uint8_t>(bytes[i * 4 + b]), expected) << "unit " << i << " byte " << b;
        }
    }
    // Without marks the plain overload writes the same bytes minus bit 7.
    std::vector<std::int8_t> values;
    for (const venc::QpBlock& b : blocks) {
        values.push_back(b.qp);
    }
    const auto plain = venc::QpMap::from_blocks(*sys_, venc::Payload::h264, {kW, kH}, venc::QpMapUnit::px16,
                                                venc::QpKind::absolute, values);
    ASSERT_TRUE(plain) << plain.error();
    const auto plain_view =
        UncachedBuffer::map_unchecked(*sys_, plain->phys(), static_cast<std::uint32_t>(plain->size()), nullptr);
    ASSERT_TRUE(plain_view);
    const auto plain_bytes = std::as_const(*plain_view).bytes();
    for (std::size_t i = 0; i < bytes.size(); ++i) {
        ASSERT_EQ(std::to_integer<std::uint8_t>(plain_bytes[i]), std::to_integer<std::uint8_t>(bytes[i]) & 0x7FU) << i;
    }
}

TEST_F(Venc, SkipMarkedBlocksCostAlmostNothing) {
    constexpr std::size_t units = std::size_t{kW / 16} * (kH / 16);
    const venc::QpMapMeta meta{.values = venc::QpMapValues::absolute,
                               .flags  = venc::QpMapFlags::skip,
                               .unit   = venc::QpMapUnit::px16};
    const auto p_bytes_with = [&](venc::BlockMark mark) -> std::size_t {
        const auto chn = venc::VideoChannel::create(
            *venc_, h264(venc::VideoRateControl::qp_map({.gop = 30, .target_kbps = 4000, .qp_map = meta})));
        EXPECT_TRUE(chn) << chn.error();
        if (!chn) {
            return 0;
        }
        const auto map = venc::QpMap::from_blocks(*sys_, venc::Payload::h264, {kW, kH}, venc::QpMapUnit::px16,
                                                  venc::QpKind::absolute,
                                                  std::vector<venc::QpBlock>(units, {.qp = 26, .mark = mark}));
        EXPECT_TRUE(map) << map.error();
        auto encoding = chn->start();
        EXPECT_TRUE(encoding);
        std::size_t p_bytes = 0;
        for (std::uint32_t k = 0; k < 5; ++k) {
            const Image img = nv12(Pattern::noise, k);
            EXPECT_TRUE(encoding->send(img.frame, {.qp_map = *map, .block_start_qp = 26}, *Timeout::after(1s)));
            const auto got = chn->receive(*Timeout::after(2s));
            EXPECT_TRUE(got && got->has_value());
            if (got && *got && (*got)->picture_type() == venc::PictureType::predicted) {
                p_bytes += (*got)->bytes().size();
            }
        }
        return p_bytes;
    };
    const std::size_t coded   = p_bytes_with(venc::BlockMark::none);
    const std::size_t skipped = p_bytes_with(venc::BlockMark::marked);
    std::cout << "4 noise P frames: " << coded << " B coded, " << skipped << " B with every block skip-marked\n";
    EXPECT_GT(coded, 0U);
    EXPECT_LT(skipped * 50, coded);
}

TEST_F(Venc, QpMapIsReadWhenTheFrameIsEncoded) {
    // Six frames queued with a QP 12 map whose memory is rewritten with a
    // QP 45 map right after sending: the frames still queued are encoded with
    // what the memory holds by then, byte for byte like a QP 45 run
    // (QP-map encoding is deterministic, measured).
    constexpr std::size_t units = std::size_t{kW / 16} * (kH / 16);
    const venc::QpMapMeta meta{.values = venc::QpMapValues::absolute, .unit = venc::QpMapUnit::px16};
    const auto map_of = [&](std::int8_t qp) {
        return venc::QpMap::from_blocks(*sys_, venc::Payload::h264, {kW, kH}, venc::QpMapUnit::px16,
                                        venc::QpKind::absolute, std::vector<std::int8_t>(units, qp));
    };
    const auto sizes_with = [&](std::int8_t qp, bool overwrite) {
        auto config                 = h264(venc::VideoRateControl::qp_map({.gop = 30, .target_kbps = 4000, .qp_map = meta}));
        config.settings.input_depth = 8;
        const auto chn              = venc::VideoChannel::create(*venc_, config);
        EXPECT_TRUE(chn) << chn.error();
        std::vector<std::size_t> sizes;
        if (!chn) {
            return sizes;
        }
        const auto fine   = map_of(qp);
        const auto coarse = map_of(45);
        EXPECT_TRUE(fine && coarse);
        auto encoding = chn->start();
        EXPECT_TRUE(encoding);
        std::vector<Image> images;
        for (std::uint32_t k = 0; k < 6; ++k) {
            images.push_back(nv12(Pattern::gradient, k));
        }
        for (const Image& img : images) {
            const auto sent = encoding->send(img.frame, {.qp_map = *fine, .block_start_qp = static_cast<std::uint32_t>(qp)},
                                             *Timeout::after(1s));
            EXPECT_TRUE(sent) << sent.error();
            if (!sent) {
                return sizes;
            }
        }
        if (overwrite) {
            auto dst = UncachedBuffer::map_unchecked(*sys_, fine->phys(), static_cast<std::uint32_t>(fine->size()), nullptr);
            const auto src =
                UncachedBuffer::map_unchecked(*sys_, coarse->phys(), static_cast<std::uint32_t>(coarse->size()), nullptr);
            EXPECT_TRUE(dst && src);
            std::ranges::copy(std::as_const(*src).bytes(), dst->bytes().begin());
        }
        for (std::size_t k = 0; k < images.size(); ++k) {
            const auto got = chn->receive(*Timeout::after(2s));
            EXPECT_TRUE(got && got->has_value());
            if (got && *got) {
                sizes.push_back((*got)->bytes().size());
            }
        }
        return sizes;
    };
    const auto print = [](const char* what, const std::vector<std::size_t>& sizes) {
        std::cout << what << ':';
        for (const std::size_t s : sizes) {
            std::cout << ' ' << s;
        }
        std::cout << '\n';
    };
    const auto fine      = sizes_with(12, false);
    const auto fine_too  = sizes_with(12, false);
    const auto coarse    = sizes_with(45, false);
    const auto rewritten = sizes_with(12, true);
    print("QP 12 map          ", fine);
    print("QP 45 map          ", coarse);
    print("QP 12, then QP 45  ", rewritten);
    ASSERT_EQ(fine.size(), 6U);
    ASSERT_EQ(coarse.size(), 6U);
    ASSERT_EQ(rewritten.size(), 6U);
    EXPECT_EQ(fine, fine_too) << "same frames, same map: same packets";
    ASSERT_GT(std::ranges::min(fine), std::ranges::max(coarse) * 2) << "QP 12 and 45 must be told apart by size";
    // Frames 2..5 are certainly still queued when the memory changes.
    for (std::size_t k = 2; k < 6; ++k) {
        EXPECT_EQ(rewritten[k], coarse[k]) << "frame " << k << " did not read the rewritten map";
    }
}

TEST_F(Venc, RateParamsRoundTrip) {
    const auto chn = venc::VideoChannel::create(*venc_, h264(cbr(2000)));
    ASSERT_TRUE(chn) << chn.error();
    const auto initial = chn->rate_params();
    ASSERT_TRUE(initial) << initial.error();
    EXPECT_EQ(initial->rate.as<venc::Cbr>()->kbps, 2000U);

    const venc::VideoRateParams vbr{
        .rate = venc::VideoRateControl::vbr({.gop = 60, .max_kbps = 3000, .qp = {.frames = {20, 40}, .intra = {18, 38}}}),
        .frame_rate     = {30.0F, 15.0F},
        .first_frame_qp = 30,
        .row_qp_delta   = 2,
        .scene_change   = venc::SceneChange::detected,
    };
    ASSERT_TRUE(chn->set_rate_params(vbr));
    const auto got = chn->rate_params();
    ASSERT_TRUE(got) << got.error();
    EXPECT_EQ(*got, vbr);

    const std::array<std::pair<const char*, venc::VideoRateControl>, 4> modes{{
        {"cbr", cbr(1500)},
        {"avbr", venc::VideoRateControl::avbr({.gop = 30, .max_kbps = 2500})},
        {"cvbr", venc::VideoRateControl::cvbr(
                     {.gop = 30, .max_kbps = 4000, .long_term_max_kbps = 3000, .long_term_min_kbps = 500})},
        {"fixed", fixed(33)},
    }};
    for (const auto& [name, rc] : modes) {
        const venc::VideoRateParams p{.rate = rc, .frame_rate = {30.0F, 30.0F}};
        const auto set = chn->set_rate_params(p);
        EXPECT_TRUE(set) << name << ": " << set.error();
        const auto back = chn->rate_params();
        ASSERT_TRUE(back) << back.error();
        if (set) {
            EXPECT_EQ(back->rate, rc) << name;
        }
    }
}

TEST_F(Venc, VariableRateModesStayUnderTheirCaps) {
    constexpr std::uint32_t cap = 800;
    const std::array<std::pair<const char*, venc::VideoRateControl>, 3> modes{{
        {"vbr", venc::VideoRateControl::vbr({.gop = 30, .max_kbps = cap})},
        {"avbr", venc::VideoRateControl::avbr({.gop = 30, .max_kbps = cap})},
        {"cvbr", venc::VideoRateControl::cvbr(
                     {.gop = 30, .max_kbps = cap, .long_term_max_kbps = 600, .long_term_min_kbps = 100})},
    }};
    for (const auto& [name, rc] : modes) {
        auto config  = h264(rc);
        config.codec = venc::VideoCodec::h265();
        const auto chn = venc::VideoChannel::create(*venc_, config);
        ASSERT_TRUE(chn) << name << ": " << chn.error();
        const auto packets = encode(*chn, Pattern::texture, 60);
        ASSERT_EQ(packets.size(), 60U);
        const double rate = kbps(std::span{packets}.subspan(30), kFps);
        std::cout << "H.265 " << name << " capped at " << cap << " kbps -> " << rate << " kbps\n";
        EXPECT_GT(rate, 50.0) << name;
        EXPECT_LT(rate, cap * 1.5) << name;
    }
}

TEST_F(Venc, FrameRateConversionDropsFrames) {
    auto config       = h264(cbr(2000));
    config.frame_rate = {30.0F, 15.0F};
    const auto chn    = venc::VideoChannel::create(*venc_, config);
    ASSERT_TRUE(chn) << chn.error();
    auto encoding = chn->start();
    ASSERT_TRUE(encoding);
    std::size_t received = 0;
    std::vector<std::uint64_t> kept;
    for (std::uint32_t k = 0; k < 20; ++k) {
        const Image img = nv12(Pattern::gradient, k);
        ASSERT_TRUE(encoding->send(img.frame, *Timeout::after(1s)));
        const auto got = chn->receive(*Timeout::after(200ms));
        ASSERT_TRUE(got) << got.error();
        if (*got) {
            ++received;
            kept.push_back((*got)->sequence());
        }
    }
    std::cout << "30 -> 15 fps: " << received << " packets from 20 frames, kept:";
    for (const auto s : kept) {
        std::cout << ' ' << s;
    }
    std::cout << '\n';
    EXPECT_GE(received, 9U);
    EXPECT_LE(received, 11U);
}

// --- Channel configuration ---------------------------------------------------------------

TEST_F(Venc, ConfigRoundTripsAndResolutionChanges) {
    auto config = h264(cbr(2000));
    config.settings.max_picture = venc::Size{kW, kH};
    config.gop = venc::Gop::one_ltr({.offset = 0, .factor = 0.5F}, {.qp = {.offset = -2, .factor = 0.4F}, .interval = 10});
    const auto chn = venc::VideoChannel::create(*venc_, config);
    ASSERT_TRUE(chn) << chn.error();
    const auto got = chn->config();
    ASSERT_TRUE(got) << got.error();
    EXPECT_EQ(got->codec, config.codec);
    EXPECT_EQ(got->rate, config.rate);
    EXPECT_EQ(got->gop, config.gop);
    EXPECT_EQ(got->settings.picture, config.settings.picture);
    EXPECT_EQ(got->settings.input, venc::Input::sent);
    EXPECT_EQ(got->frame_rate, config.frame_rate);

    // Same attributes are accepted any time; a new resolution only once the
    // channel has been started and stopped (measured).
    EXPECT_TRUE(chn->set_config(*got));
    auto smaller             = *got;
    smaller.settings.picture = {320, 240};
    EXPECT_FALSE(chn->set_config(smaller)) << "never started";
    {
        auto started = chn->start();
        ASSERT_TRUE(started);
        EXPECT_FALSE(chn->set_config(smaller)) << "while encoding";
    }
    const auto set = chn->set_config(smaller);
    ASSERT_TRUE(set) << set.error();
    const auto now = chn->config();
    ASSERT_TRUE(now);
    EXPECT_EQ(now->settings.picture, (venc::Size{320, 240}));

    auto encoding = chn->start();
    ASSERT_TRUE(encoding);
    const Image img = nv12(Pattern::gradient, 0, 320, 240);
    ASSERT_TRUE(encoding->send(img.frame, *Timeout::after(1s)));
    const auto packet = chn->receive(*Timeout::after(2s));
    ASSERT_TRUE(packet && packet->has_value());
    EXPECT_EQ(nal_types((*packet)->bytes(), venc::Payload::h264), (std::vector<std::uint8_t>{7, 8, 5}));

    auto other_codec  = *now;
    other_codec.codec = venc::VideoCodec::h265();
    EXPECT_FALSE(chn->set_config(other_codec));
}

TEST_F(Venc, CachedStreamMemoryDeliversTheSameStream) {
    // Fixed QP makes the encoder deterministic, so a cached-stream channel
    // must hand out exactly the bytes of an uncached one. The texture frames
    // are large enough to wrap the stream ring buffer twice: stale cache lines
    // from the first pass would show up on the second.
    auto plain  = h264(fixed(24, 10));
    auto cached = plain;
    cached.settings.flags.stream = venc::StreamMemory::cached;
    const auto a = venc::VideoChannel::create(*venc_, plain);
    const auto b = venc::VideoChannel::create(*venc_, cached);
    ASSERT_TRUE(a && b) << (a ? b.error() : a.error());
    EXPECT_EQ(b->config().value().settings.flags.stream, venc::StreamMemory::cached);
    const auto ring = a->stream_buffer();
    ASSERT_TRUE(ring) << ring.error();
    const auto from_a = encode(*a, Pattern::texture, 30);
    const auto from_b = encode(*b, Pattern::texture, 30);
    ASSERT_EQ(from_a.size(), 30U);
    ASSERT_EQ(from_b.size(), 30U);
    std::cout << "30 texture frames: " << total_bytes(from_a) << " B through a " << ring->free_bytes
              << " B ring buffer\n";
    EXPECT_GT(total_bytes(from_a), std::size_t{ring->free_bytes} * 2);
    for (std::size_t i = 0; i < from_a.size(); ++i) {
        EXPECT_EQ(from_a[i].bytes, from_b[i].bytes) << "packet " << i;
    }
}

TEST_F(Venc, MulticoreChannelRunsOneFrameBehind) {
    auto config                     = h264(fixed(26, 10));
    config.settings.flags.multicore = venc::Multicore::on;
    const auto chn                  = venc::VideoChannel::create(*venc_, config);
    ASSERT_TRUE(chn) << chn.error();
    EXPECT_EQ(chn->config().value().settings.flags.multicore, venc::Multicore::on);
    std::vector<Packet> multi;
    {
        auto encoding = chn->start();
        ASSERT_TRUE(encoding);
        for (std::uint32_t k = 0; k < 12; ++k) {
            const Image img = nv12(Pattern::texture, k);
            ASSERT_TRUE(encoding->send(img.frame, *Timeout::after(1s)));
            const auto got = chn->receive(*Timeout::after(300ms));
            ASSERT_TRUE(got) << got.error();
            if (k == 0) {
                EXPECT_FALSE(got->has_value()) << "the first packet waits for the second frame";
                continue;
            }
            ASSERT_TRUE(got->has_value()) << "no packet after frame " << k;
            EXPECT_EQ((**got).sequence(), k - 1);
            multi.push_back(copy_out(**got));
        }
    }
    // Stopped: the last frame's packet never comes.
    const auto last = chn->receive(*Timeout::after(500ms));
    ASSERT_TRUE(last) << last.error();
    EXPECT_FALSE(last->has_value());

    ASSERT_EQ(multi.size(), 11U);
    const auto single_chn = venc::VideoChannel::create(*venc_, h264(fixed(26, 10)));
    ASSERT_TRUE(single_chn);
    const auto single = encode(*single_chn, Pattern::texture, 11);
    ASSERT_EQ(single.size(), 11U);
    for (std::size_t i = 0; i < multi.size(); ++i) {
        const auto types = nal_types(multi[i].bytes, venc::Payload::h264);
        ASSERT_FALSE(types.empty());
        EXPECT_EQ(types.back(), i % 10 == 0 ? 5 : 1) << "packet " << i;
    }
    std::cout << "multicore " << total_bytes(multi) << " B, single core " << total_bytes(single) << " B\n";
    // Same QP, same content: close to each other.
    EXPECT_LT(std::abs(static_cast<double>(total_bytes(multi)) - static_cast<double>(total_bytes(single))),
              0.1 * static_cast<double>(total_bytes(single)));
}

TEST_F(Venc, CropEncodesTheCroppedArea) {
    auto config          = h264(cbr(2000));
    config.settings.crop = axera::Rect{64, 32, 320, 240};
    const auto chn       = venc::VideoChannel::create(*venc_, config);
    ASSERT_TRUE(chn) << chn.error();
    const auto got = chn->config();
    ASSERT_TRUE(got);
    EXPECT_EQ(got->settings.crop, config.settings.crop);
    const auto packets = encode(*chn, Pattern::gradient, 2);
    ASSERT_EQ(packets.size(), 2U);
    const auto full = venc::VideoChannel::create(*venc_, h264(cbr(2000)));
    ASSERT_TRUE(full);
    const auto full_packets = encode(*full, Pattern::gradient, 2);
    EXPECT_LT(packets[0].bytes.size(), full_packets[0].bytes.size());
}

TEST_F(Venc, RoiRoundTrip) {
    const auto chn = venc::VideoChannel::create(*venc_, h264(cbr(2000)));
    ASSERT_TRUE(chn) << chn.error();
    const auto empty = chn->roi(venc::RoiSlot::r2);
    ASSERT_TRUE(empty) << empty.error();
    EXPECT_FALSE(empty->has_value());

    const venc::Roi relative{{64, 64, 128, 96}, venc::RoiQp::relative(-8)};
    const venc::Roi absolute{{320, 160, 64, 64}, venc::RoiQp::absolute(20)};
    ASSERT_TRUE(chn->set_roi(venc::RoiSlot::r2, relative));
    ASSERT_TRUE(chn->set_roi(venc::RoiSlot::r7, absolute));
    EXPECT_EQ(chn->roi(venc::RoiSlot::r2).value(), relative);
    EXPECT_EQ(chn->roi(venc::RoiSlot::r7).value(), absolute);
    const auto packets = encode(*chn, Pattern::gradient, 3);
    EXPECT_EQ(packets.size(), 3U);
    ASSERT_TRUE(chn->set_roi(venc::RoiSlot::r2, std::nullopt));
    EXPECT_FALSE(chn->roi(venc::RoiSlot::r2).value().has_value());
}

TEST_F(Venc, VuiRoundTripAndLandsInTheSps) {
    const auto chn = venc::VideoChannel::create(*venc_, h264(cbr(2000)));
    ASSERT_TRUE(chn) << chn.error();
    const venc::Vui vui{
        .aspect_ratio = venc::Vui::AspectRatio{255, 4, 3},
        .overscan     = venc::Vui::Overscan::appropriate,
        .timing       = venc::Vui::Timing{1, 60, venc::Vui::FixedRate::fixed, 0},
        .signal       = venc::Vui::Signal{5, venc::Vui::Range::full, venc::Vui::Colour{1, 1, 1}},
        .bitstream_restriction = venc::Vui::Restriction::present,
    };
    ASSERT_TRUE(chn->set_vui(vui));
    const auto got = chn->vui();
    ASSERT_TRUE(got) << got.error();
    std::cout << "VUI after set: aspect=" << got->aspect_ratio.has_value() << " overscan=" << got->overscan.has_value()
              << " timing=" << got->timing.has_value() << " signal=" << got->signal.has_value()
              << " colour=" << (got->signal && got->signal->colour.has_value()) << '\n';
    EXPECT_EQ(got->aspect_ratio, vui.aspect_ratio);
    EXPECT_EQ(got->timing, vui.timing);
    ASSERT_TRUE(got->signal);
    EXPECT_EQ(got->signal->range, venc::Vui::Range::full);
    const auto without = venc::VideoChannel::create(*venc_, h264(cbr(2000)));
    ASSERT_TRUE(without);
    const auto with_vui    = encode(*chn, Pattern::gradient, 1);
    const auto without_vui = encode(*without, Pattern::gradient, 1);
    ASSERT_EQ(with_vui.size(), 1U);
    ASSERT_EQ(without_vui.size(), 1U);
    // The SPS (first NALU) carries the VUI fields.
    const auto sps = [](const Packet& p) {
        return std::vector<std::byte>(p.bytes.begin() + p.nalus[0].offset,
                                      p.bytes.begin() + p.nalus[0].offset + p.nalus[0].length);
    };
    EXPECT_NE(sps(with_vui[0]), sps(without_vui[0]));
}

TEST_F(Venc, StrategyParametersRoundTrip) {
    const auto chn = venc::VideoChannel::create(*venc_, h264(cbr(2000)));
    ASSERT_TRUE(chn) << chn.error();

    const venc::RateJam jam{.threshold_bps = 1'000'000, .mode = venc::DropMode::p_skip, .gaps = 3};
    ASSERT_TRUE(chn->set_rate_jam(jam));
    EXPECT_EQ(chn->rate_jam().value(), jam);
    ASSERT_TRUE(chn->set_rate_jam(std::nullopt));
    EXPECT_FALSE(chn->rate_jam().value().has_value());

    const venc::SuperFrame super{.intra_bits = 400'000, .predicted_bits = 100'000, .bidirectional_bits = 80'000,
                                 .priority = venc::RcPriority::bit_rate};
    ASSERT_TRUE(chn->set_super_frame(super));
    EXPECT_EQ(chn->super_frame().value(), super);
    ASSERT_TRUE(chn->set_super_frame(std::nullopt));
    EXPECT_FALSE(chn->super_frame().value().has_value());

    const venc::IntraRefresh refresh{.frames = 10, .intra_qp = 30, .direction = venc::RefreshDirection::columns};
    const auto set_refresh = chn->set_intra_refresh(refresh);
    ASSERT_TRUE(set_refresh) << set_refresh.error();
    EXPECT_EQ(chn->intra_refresh().value(), refresh);
    ASSERT_TRUE(chn->set_intra_refresh(std::nullopt));
    EXPECT_FALSE(chn->intra_refresh().value().has_value());
}

TEST_F(Venc, SliceSplitProducesSeveralSlicesPerPicture) {
    const auto chn = venc::VideoChannel::create(*venc_, h264(cbr(2000)));
    ASSERT_TRUE(chn) << chn.error();
    EXPECT_FALSE(chn->slice_split().value().has_value());
    ASSERT_TRUE(chn->set_slice_split(10U)); // 480 / 16 = 30 macroblock rows -> 3 slices
    EXPECT_EQ(chn->slice_split().value(), 10U);
    const auto packets = encode(*chn, Pattern::gradient, 2);
    ASSERT_EQ(packets.size(), 2U);
    EXPECT_EQ(nal_types(packets[0].bytes, venc::Payload::h264), (std::vector<std::uint8_t>{7, 8, 5, 5, 5}));
    EXPECT_EQ(nal_types(packets[1].bytes, venc::Payload::h264), (std::vector<std::uint8_t>{1, 1, 1}));
    ASSERT_TRUE(chn->set_slice_split(std::nullopt));
    EXPECT_FALSE(chn->slice_split().value().has_value());
}

TEST_F(Venc, UserDataBecomesAnSeiUnit) {
    const auto chn = venc::VideoChannel::create(*venc_, h264(cbr(2000)));
    ASSERT_TRUE(chn) << chn.error();
    EXPECT_FALSE(chn->user_data().value().has_value());
    const std::string text = "codec-user-data-0123456789";
    const auto bytes       = std::as_bytes(std::span{text});
    ASSERT_TRUE(chn->set_user_data(bytes));
    const auto got = chn->user_data();
    ASSERT_TRUE(got && got->has_value()) << (got ? "disabled" : got.error());
    EXPECT_TRUE(std::ranges::equal(**got, bytes));
    const auto packets = encode(*chn, Pattern::gradient, 2);
    ASSERT_EQ(packets.size(), 2U);
    const auto types = nal_types(packets[0].bytes, venc::Payload::h264);
    std::cout << "NAL types with user data:";
    for (const auto t : types) {
        std::cout << ' ' << int{t};
    }
    std::cout << '\n';
    EXPECT_NE(std::ranges::find(types, std::uint8_t{6}), types.end());
    EXPECT_TRUE(contains(packets[0].bytes, text));
    ASSERT_TRUE(chn->set_user_data(std::nullopt));
    EXPECT_FALSE(chn->user_data().value().has_value());
    EXPECT_FALSE(chn->set_user_data(std::span<const std::byte>{}));
}

// --- Channel mechanics ---------------------------------------------------------------------

TEST_F(Venc, ReceiveTimesOutWhenNothingIsPending) {
    const auto chn = venc::VideoChannel::create(*venc_, h264(cbr(2000)));
    ASSERT_TRUE(chn) << chn.error();
    const auto before = chn->receive(Timeout::poll());
    ASSERT_TRUE(before) << before.error();
    EXPECT_FALSE(before->has_value());
    auto encoding = chn->start();
    ASSERT_TRUE(encoding);
    const auto t0     = std::chrono::steady_clock::now();
    const auto waited = chn->receive(*Timeout::after(100ms));
    const auto spent  = std::chrono::steady_clock::now() - t0;
    ASSERT_TRUE(waited) << waited.error();
    EXPECT_FALSE(waited->has_value());
    std::cout << "empty receive with 100 ms timeout returned after "
              << std::chrono::duration_cast<std::chrono::milliseconds>(spent).count() << " ms\n";
}

TEST_F(Venc, StartReturnsTheLiveEncodingAndStopsWithIt) {
    const auto chn = venc::VideoChannel::create(*venc_, h264(cbr(2000)));
    ASSERT_TRUE(chn) << chn.error();
    {
        auto a = chn->start();
        auto b = chn->start();
        ASSERT_TRUE(a && b);
        const Image img = nv12(Pattern::gradient, 0);
        ASSERT_TRUE(b->send(img.frame, *Timeout::after(1s)));
        EXPECT_TRUE(chn->receive(*Timeout::after(2s)).value().has_value());
    }
    // Stopped; a new start works and encodes again.
    auto again = chn->start();
    ASSERT_TRUE(again) << again.error();
    for (std::uint32_t k = 0; k < 4; ++k) {
        const Image img = nv12(Pattern::gradient, k);
        ASSERT_TRUE(again->send(img.frame, *Timeout::after(1s)));
    }
    std::size_t received = 0;
    while (chn->receive(*Timeout::after(300ms)).value().has_value()) {
        ++received;
    }
    EXPECT_EQ(received, 4U);
}

TEST_F(Venc, StreamLeaseKeepsBytesAndChannelAlive) {
    std::optional<venc::Stream> kept;
    std::vector<std::byte> copy;
    {
        const auto chn = venc::VideoChannel::create(*venc_, h264(cbr(2000)));
        ASSERT_TRUE(chn) << chn.error();
        auto encoding = chn->start();
        ASSERT_TRUE(encoding);
        for (std::uint32_t k = 0; k < 3; ++k) {
            const Image img = nv12(Pattern::gradient, k);
            ASSERT_TRUE(encoding->send(img.frame, *Timeout::after(1s)));
        }
        auto first = chn->receive(*Timeout::after(2s));
        ASSERT_TRUE(first && first->has_value());
        kept = **first;
        copy.assign(kept->bytes().begin(), kept->bytes().end());
        // Later packets can be taken while the first is held.
        EXPECT_TRUE(chn->receive(*Timeout::after(2s)).value().has_value());
        EXPECT_TRUE(chn->receive(*Timeout::after(2s)).value().has_value());
        const auto status = chn->status();
        ASSERT_TRUE(status) << status.error();
    }
    // Channel and encoding handles are gone; the packet still reads.
    ASSERT_TRUE(kept);
    EXPECT_TRUE(std::ranges::equal(kept->bytes(), copy));
    EXPECT_EQ(nal_types(kept->bytes(), venc::Payload::h264), (std::vector<std::uint8_t>{7, 8, 5}));
    kept.reset(); // releases the packet, then destroys the channel
}

TEST_F(Venc, SentFramesStayAliveUntilEncoded) {
    const auto chn = venc::VideoChannel::create(*venc_, h264(cbr(2000)));
    ASSERT_TRUE(chn) << chn.error();
    auto encoding = chn->start();
    ASSERT_TRUE(encoding);
    for (std::uint32_t k = 0; k < 4; ++k) {
        // The only handle to the pixels is dropped right after sending.
        ASSERT_TRUE(encoding->send(nv12(Pattern::gradient, k).frame, *Timeout::after(1s)));
    }
    for (std::uint32_t k = 0; k < 4; ++k) {
        const auto got = chn->receive(*Timeout::after(2s));
        ASSERT_TRUE(got && got->has_value());
        EXPECT_EQ((*got)->sequence(), k);
    }
}

TEST_F(Venc, ResetDropsQueuedWork) {
    const auto chn = venc::VideoChannel::create(*venc_, h264(cbr(2000)));
    ASSERT_TRUE(chn) << chn.error();
    const auto idle = chn->stream_buffer();
    ASSERT_TRUE(idle) << idle.error();
    EXPECT_GE(idle->free_bytes, kW * kH * 3 / 2);
    {
        auto encoding = chn->start();
        ASSERT_TRUE(encoding);
        for (std::uint32_t k = 0; k < 3; ++k) {
            ASSERT_TRUE(encoding->send(nv12(Pattern::gradient, k).frame, *Timeout::after(1s)));
        }
        std::this_thread::sleep_for(100ms);
        const auto status = chn->status();
        ASSERT_TRUE(status) << status.error();
        std::cout << "before reset: " << status->pending_pictures << " pictures, " << status->pending_stream_frames
                  << " packets, " << status->pending_stream_bytes << " bytes pending\n";
        EXPECT_EQ(status->pending_stream_frames, 3U);
        const auto busy = chn->stream_buffer();
        ASSERT_TRUE(busy) << busy.error();
        std::cout << "stream buffer: idle 0x" << std::hex << std::to_underlying(idle->phys) << std::dec << " + "
                  << idle->free_bytes << " B free; busy 0x" << std::hex << std::to_underlying(busy->phys) << std::dec
                  << " + " << busy->free_bytes << " B free\n";
        EXPECT_EQ(idle->free_bytes - busy->free_bytes, status->pending_stream_bytes);
        const auto refused = chn->reset();
        std::cout << "reset while encoding: " << (refused ? "accepted" : refused.error()) << '\n';
    }
    const auto ok = chn->reset();
    ASSERT_TRUE(ok) << ok.error();
    const auto after = chn->status();
    ASSERT_TRUE(after) << after.error();
    EXPECT_EQ(after->pending_stream_frames, 0U);
    // Measured: after a reset, GetStream answers NOT_PERM until the next start.
    const auto refused = chn->receive(Timeout::poll());
    EXPECT_FALSE(refused);
    auto restarted = chn->start();
    ASSERT_TRUE(restarted);
    const auto nothing = chn->receive(Timeout::poll());
    ASSERT_TRUE(nothing) << nothing.error();
    EXPECT_FALSE(nothing->has_value()) << "the dropped packets do not come back";
}

// --- Select groups --------------------------------------------------------------------------

TEST_F(Venc, SelectGroupReportsChannelsWithPackets) {
    const auto a = venc::VideoChannel::create(*venc_, h264(cbr(2000)));
    auto hevc    = h264(cbr(2000));
    hevc.codec   = venc::VideoCodec::h265();
    const auto b = venc::VideoChannel::create(*venc_, hevc);
    ASSERT_TRUE(a && b);
    const auto group = venc::SelectGroup::create(*venc_, 29);
    ASSERT_TRUE(group) << group.error();
    EXPECT_FALSE(venc::SelectGroup::create(*venc_, 29)) << "already held";
    EXPECT_FALSE(venc::SelectGroup::create(*venc_, 32));
    auto ma = group->add(*a);
    auto mb = group->add(*b);
    ASSERT_TRUE(ma && mb) << (ma ? mb.error() : ma.error());
    auto members = group->members();
    ASSERT_TRUE(members) << members.error();
    std::ranges::sort(*members);
    EXPECT_EQ(*members, (std::vector{std::min(a->sdk_id(), b->sdk_id()), std::max(a->sdk_id(), b->sdk_id())}));

    const auto idle = group->wait(*Timeout::after(50ms));
    ASSERT_TRUE(idle) << idle.error();
    EXPECT_FALSE(idle->has_value());

    auto encoding = b->start();
    ASSERT_TRUE(encoding);
    const Image img = nv12(Pattern::gradient, 0);
    ASSERT_TRUE(encoding->send(img.frame, *Timeout::after(1s)));
    const auto ready = group->wait(*Timeout::after(2s));
    ASSERT_TRUE(ready) << ready.error();
    ASSERT_TRUE(ready->has_value());
    ASSERT_EQ((*ready)->size(), 1U);
    EXPECT_EQ((**ready)[0].channel, b->sdk_id());
    EXPECT_EQ((**ready)[0].payload, venc::Payload::h265);
    EXPECT_TRUE(b->receive(Timeout::poll()).value().has_value());

    mb = ma; // b leaves the group
    members = group->members();
    ASSERT_TRUE(members);
    EXPECT_EQ(*members, (std::vector{a->sdk_id()}));
}

// --- JPEG --------------------------------------------------------------------------------------

TEST_F(Venc, JpegChannelCanUseRequestedId) {
    const auto channel = venc::JpegChannel::create_at(
        *venc_, 4, {.mode = venc::JpegMode::still(), .settings = settings()});
    ASSERT_TRUE(channel) << channel.error();
    EXPECT_EQ(channel->sdk_id(), 4);
}

TEST_F(Venc, JpegChannelEncodesStills) {
    const auto chn = venc::JpegChannel::create(*venc_, {.mode = venc::JpegMode::still(), .settings = settings()});
    ASSERT_TRUE(chn) << chn.error();
    EXPECT_EQ(chn->payload(), venc::Payload::jpeg);
    EXPECT_EQ(chn->endpoint().module, axera::Module::jenc);
    const auto params = chn->jpeg_params();
    ASSERT_TRUE(params) << params.error();
    std::cout << "default JPEG qfactor " << params->qfactor << " tables " << params->tables.has_value() << '\n';

    const auto size_at = [&](std::uint32_t q) {
        const auto set = chn->set_jpeg_params({.qfactor = q});
        EXPECT_TRUE(set) << set.error();
        EXPECT_EQ(chn->jpeg_params().value().qfactor, q);
        const auto packets = encode(*chn, Pattern::gradient, 1);
        EXPECT_EQ(packets.size(), 1U);
        if (packets.empty()) {
            return std::size_t{0};
        }
        EXPECT_TRUE(is_jpeg(packets[0].bytes));
        EXPECT_EQ(packets[0].type, venc::PictureType::intra);
        return packets[0].bytes.size();
    };
    const std::size_t low  = size_at(20);
    const std::size_t high = size_at(95);
    std::cout << "JPEG q20 " << low << " B, q95 " << high << " B\n";
    EXPECT_GT(high, low * 2);

    // A region of interest at another quality round-trips.
    venc::JpegParams roi{.qfactor = 30};
    roi.roi = venc::JpegRoi{.qfactor = 90};
    roi.roi->regions[1] = venc::Region{64, 64, 128, 128};
    const auto set = chn->set_jpeg_params(roi);
    ASSERT_TRUE(set) << set.error();
    const auto back = chn->jpeg_params();
    ASSERT_TRUE(back && back->roi);
    EXPECT_EQ(back->roi->qfactor, 90U);
    EXPECT_EQ(back->roi->regions[1], roi.roi->regions[1]);
    EXPECT_FALSE(back->roi->regions[0].has_value());
}

TEST_F(Venc, MotionJpegRateControl) {
    const auto mode = venc::JpegMode::motion(venc::MjpegRateControl::fixed_qp({30}), {30.0F, 30.0F});
    const auto chn  = venc::JpegChannel::create(*venc_, {.mode = mode, .settings = settings()});
    ASSERT_TRUE(chn) << chn.error();
    EXPECT_EQ(chn->payload(), venc::Payload::mjpeg);
    const auto config = chn->config();
    ASSERT_TRUE(config) << config.error();
    EXPECT_EQ(config->mode, mode);
    const auto packets = encode(*chn, Pattern::gradient, 3);
    ASSERT_EQ(packets.size(), 3U);
    for (const Packet& p : packets) {
        EXPECT_TRUE(is_jpeg(p.bytes));
    }
    const venc::MjpegRateParams cbr{venc::MjpegRateControl::cbr({.kbps = 8000, .qp = {10, 50}}), {30.0F, 30.0F}};
    ASSERT_TRUE(chn->set_rate_params(cbr));
    const auto got = chn->rate_params();
    ASSERT_TRUE(got) << got.error();
    EXPECT_EQ(*got, cbr);
}

TEST_F(Venc, ExifTravelsWithAJpegFrame) {
    const auto chn = venc::JpegChannel::create(*venc_, {.mode = venc::JpegMode::still(), .settings = settings()});
    ASSERT_TRUE(chn) << chn.error();
    auto encoding = chn->start();
    ASSERT_TRUE(encoding);
    venc::Exif exif;
    exif.image.make      = "CodecMakeX";
    exif.image.model     = "ModelY650";
    exif.image.date_time = "2026:09:21 12:00:00";
    exif.gps.latitude_ref = venc::Exif::LatitudeRef::north;
    exif.gps.latitude     = 31.2F;
    const Image img = nv12(Pattern::gradient, 0);
    const auto sent = encoding->send(img.frame, {.exif = exif}, *Timeout::after(1s));
    ASSERT_TRUE(sent) << sent.error();
    const auto got = chn->receive(*Timeout::after(2s));
    ASSERT_TRUE(got && got->has_value());
    EXPECT_TRUE(is_jpeg((*got)->bytes()));
    EXPECT_TRUE(contains((*got)->bytes(), "Exif"));
    EXPECT_TRUE(contains((*got)->bytes(), "CodecMakeX"));
    EXPECT_TRUE(contains((*got)->bytes(), "ModelY650"));

    venc::Exif too_long;
    too_long.image.make = std::string(40, 'x');
    EXPECT_FALSE(encoding->send(img.frame, {.exif = too_long}, *Timeout::after(1s)));
}

TEST_F(Venc, OneShotJpegWithThumbnail) {
    const Image img = nv12(Pattern::gradient, 0);
    auto out        = axera::CachedBuffer::allocate(*sys_, 512 * 1024, "codec_venc_jpeg");
    ASSERT_TRUE(out) << out.error();
    const auto plain = venc_->encode_jpeg(img.frame, *out, {.qfactor = 80});
    ASSERT_TRUE(plain) << plain.error();
    ASSERT_TRUE(plain->invalidate()); // cached: drop stale lines before the CPU reads the encoder's output
    EXPECT_TRUE(is_jpeg(plain->bytes()));
    EXPECT_EQ(plain->phys(), out->phys());
    const std::vector<std::byte> plain_copy(plain->bytes().begin(), plain->bytes().end());
    const auto no_thumb = venc_->jpeg_thumbnail(plain_copy);
    ASSERT_TRUE(no_thumb) << no_thumb.error();
    std::cout << "thumbnail of a JPEG without one: "
              << (no_thumb->has_value() ? std::to_string((*no_thumb)->size()) + " B" : "none") << '\n';

    const auto with = venc_->encode_jpeg(img.frame, *out, {.qfactor = 80}, venc::Size{160, 120});
    ASSERT_TRUE(with) << with.error();
    ASSERT_TRUE(with->invalidate());
    EXPECT_TRUE(is_jpeg(with->bytes()));
    EXPECT_GT(with->size(), plain_copy.size());
    const std::vector<std::byte> jpeg(with->bytes().begin(), with->bytes().end()); // ordinary memory
    const auto thumb = venc_->jpeg_thumbnail(jpeg);
    ASSERT_TRUE(thumb) << thumb.error();
    ASSERT_TRUE(thumb->has_value());
    EXPECT_TRUE(is_jpeg(**thumb));
    EXPECT_LT((*thumb)->size(), jpeg.size() / 2);

    // A crop in the frame's metadata encodes only that area.
    auto meta           = img.frame.meta();
    meta.crop           = axera::Rect{0, 0, 320, 240};
    const auto cropped  = venc_->encode_jpeg(img.frame.with_meta(meta), *out, {.qfactor = 80});
    ASSERT_TRUE(cropped) << cropped.error();
    ASSERT_TRUE(cropped->invalidate());
    EXPECT_TRUE(is_jpeg(cropped->bytes()));
    EXPECT_LT(cropped->size(), plain_copy.size());

    auto tiny = axera::UncachedBuffer::allocate(*sys_, 4096, "codec_venc_jpeg");
    ASSERT_TRUE(tiny);
    const auto overflow = venc_->encode_jpeg(nv12(Pattern::noise, 1).frame, *tiny, {.qfactor = 99});
    std::cout << "noise JPEG into 4 KiB: " << (overflow ? "fit?" : overflow.error()) << '\n';
    EXPECT_FALSE(overflow);
}

// --- Linked input -------------------------------------------------------------------------------

TEST_F(Venc, LinkedFromIvps) {
    auto ivps = axera::ivps::Ivps::acquire(*sys_);
    ASSERT_TRUE(ivps) << ivps.error();
    const axera::ivps::GroupConfig resize{
        .input   = {},
        .outputs = {axera::ivps::OutputChannel{
            .pipe       = {.first = axera::ivps::Filter::tdp(
                               {.width = 320, .height = 240, .stride = 320, .format = PixelFormat::yuv420_semiplanar})},
            .fifo_depth = 0,
            .pool       = axera::ivps::PoolSource::private_frames(4),
        }},
        .pool = axera::ivps::PoolSource::private_frames(3),
    };
    const auto group = axera::ivps::Group::create(*ivps, resize);
    ASSERT_TRUE(group) << group.error();
    auto config             = h264(cbr(1000));
    config.settings.picture = {320, 240};
    config.settings.input   = venc::Input::linked;
    const auto chn          = venc::VideoChannel::create(*venc_, config);
    ASSERT_TRUE(chn) << chn.error();
    const auto link = axera::Link::create(*sys_, group->channel(0)->endpoint(), chn->endpoint());
    ASSERT_TRUE(link) << link.error();
    auto encoding = chn->start();
    ASSERT_TRUE(encoding);
    std::vector<Packet> packets;
    for (std::uint32_t k = 0; k < 5; ++k) {
        const Image img = nv12(Pattern::gradient, k);
        ASSERT_TRUE(group->send(img.frame, *Timeout::after(1s)));
        const auto got = chn->receive(*Timeout::after(2s));
        ASSERT_TRUE(got) << got.error();
        ASSERT_TRUE(got->has_value()) << "no packet for linked frame " << k;
        packets.push_back(copy_out(**got));
    }
    EXPECT_EQ(nal_types(packets[0].bytes, venc::Payload::h264), (std::vector<std::uint8_t>{7, 8, 5}));
    EXPECT_EQ(packets[3].sequence, 3U) << "sequence numbers travel through the link";
}

// --- Module ---------------------------------------------------------------------------------------

TEST_F(Venc, HardwareClockAndOptions) {
    const auto clock = venc_->hardware_clock();
    ASSERT_TRUE(clock) << clock.error();
    std::cout << "video encoder clock setting " << static_cast<int>(*clock) << '\n';
    // Re-applying the current clock changes nothing on the board.
    const auto same = venc_->set_hardware_clock(*clock);
    EXPECT_TRUE(same) << same.error();
    EXPECT_EQ(venc_->hardware_clock().value(), *clock);

    const auto other = venc::Venc::acquire(*sys_, {.threads = 2});
    EXPECT_FALSE(other) << "options differ from the live module's";
    const auto again = venc::Venc::acquire(*sys_);
    EXPECT_TRUE(again) << again.error();
}

/// Bring the module up with `options` in this (fresh) process, encode a few
/// frames and return 0, or a distinct code per failure.
int encode_with_options(const venc::VencOptions& options) {
    const auto sys = Sys::acquire();
    if (!sys) {
        std::cerr << sys.error() << '\n';
        return 2;
    }
    const auto module = venc::Venc::acquire(*sys, options);
    if (!module) {
        std::cerr << module.error() << '\n';
        return 3;
    }
    if (venc::Venc::acquire(*sys)) {
        std::cerr << "default options accepted by a module started with others\n";
        return 4;
    }
    const auto chn = venc::VideoChannel::create(
        *module, {.codec    = venc::VideoCodec::h264(),
                  .settings = {.picture = {kW, kH}},
                  .rate     = venc::VideoRateControl::fixed_qp({.gop = 30, .intra = 30, .predicted = 30, .bidirectional = 30})});
    if (!chn) {
        std::cerr << chn.error() << '\n';
        return 5;
    }
    const auto layout = ImageLayout::create(PixelFormat::yuv420_semiplanar, kW, kH, axera::StrideAlignment::x16);
    auto buffer       = UncachedBuffer::allocate(*sys, layout->total_bytes(), "codec_venc_test");
    if (!buffer) {
        return 6;
    }
    std::ranges::fill(buffer->bytes(), std::byte{128});
    auto encoding = chn->start();
    if (!encoding) {
        return 7;
    }
    for (std::uint32_t k = 0; k < 3; ++k) {
        const auto frame = Frame::in_buffer(*sys, *buffer, *layout, {.sequence = k});
        if (!frame || !encoding->send(*frame, *Timeout::after(1s))) {
            return 8;
        }
        const auto got = chn->receive(*Timeout::after(2s));
        if (!got || !*got || (*got)->sequence() != k) {
            std::cerr << "no packet for frame " << k << '\n';
            return 9;
        }
        const auto types = nal_types((*got)->bytes(), venc::Payload::h264);
        if (types.empty() || types.back() != (k == 0 ? 5 : 1)) {
            return 10;
        }
    }
    return 0;
}

// The module is initialised once per process, so other options need a
// process of their own; "threadsafe" death tests re-execute the binary.
TEST(VencModule, ThreadOptionsApplyInAFreshProcess) {
    GTEST_FLAG_SET(death_test_style, "threadsafe");
    // gtest's death-test macro reports through fprintf.
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wunsafe-buffer-usage-in-libc-call"
    EXPECT_EXIT(std::exit(encode_with_options(
                    {.threads    = 4,
                     .scheduling = venc::ThreadScheduling{venc::SchedulingPolicy::round_robin, 10}})),
                ::testing::ExitedWithCode(0), "");
    EXPECT_EXIT(std::exit(encode_with_options({.threads = 9})), ::testing::ExitedWithCode(0), "");
    EXPECT_EXIT(std::exit(encode_with_options({.threads = 10})), ::testing::ExitedWithCode(3), "")
        << "more than 9 threads is refused";
#pragma clang diagnostic pop
}

} // namespace
