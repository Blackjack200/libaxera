// DMA moving frames into the encoder: a frame the DMA engine copied, or
// restrided, must encode to exactly the bitstream of the original.

#include <axera/dma/dma.hpp>
#include <axera/frame/format.hpp>
#include <axera/frame/frame.hpp>
#include <axera/integration/codec.hpp>
#include <axera/integration/scene.hpp>
#include <axera/sys/cmm.hpp>
#include <axera/sys/sys.hpp>
#include <axera/sys/timeout.hpp>
#include <axera/venc/venc.hpp>

#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <vector>

#include <gtest/gtest.h>

namespace {

using namespace std::chrono_literals;
namespace ai   = axera::integration;
namespace dma  = axera::dma;
namespace venc = axera::venc;
using axera::Timeout;

constexpr ai::Size kSize{640, 480};
constexpr std::uint32_t kFrames = 6;

class DmaVenc : public ::testing::Test {
protected:
    void SetUp() override {
        auto sys = axera::Sys::acquire();
        ASSERT_TRUE(sys) << sys.error();
        sys_.emplace(*sys);
        auto enc = venc::Venc::acquire(*sys_);
        ASSERT_TRUE(enc) << enc.error();
        venc_.emplace(*enc);
    }

    /// Each frame of `frames`, encoded on a fresh fixed-QP channel.
    std::vector<std::vector<std::byte>> encode(std::span<const axera::Frame> frames) {
        const auto channel = venc::VideoChannel::create(
            *venc_, ai::video_config(venc::VideoCodec::h264(), kSize, ai::fixed_qp(28, 3)));
        EXPECT_TRUE(channel) << channel.error();
        std::vector<std::vector<std::byte>> out;
        if (!channel) {
            return out;
        }
        const auto encoding = channel->start();
        EXPECT_TRUE(encoding) << encoding.error();
        for (const axera::Frame& f : frames) {
            EXPECT_TRUE(encoding->send(f, *Timeout::after(1s)));
            const auto got = channel->receive(*Timeout::after(2s));
            EXPECT_TRUE(got && got->has_value());
            if (got && *got) {
                out.emplace_back((*got)->bytes().begin(), (*got)->bytes().end());
            }
        }
        return out;
    }

    std::optional<axera::Sys> sys_;
    std::optional<venc::Venc> venc_;
};

TEST_F(DmaVenc, CopiedAndRestridedFramesEncodeIdentically) {
    const auto packed = axera::ImageLayout::with_stride(axera::PixelFormat::yuv420_semiplanar, kSize.width,
                                                        kSize.height, kSize.width);
    const auto wide   = axera::ImageLayout::with_stride(axera::PixelFormat::yuv420_semiplanar, kSize.width,
                                                        kSize.height, 1024);
    ASSERT_TRUE(packed && wide);
    const auto channel = dma::DimChannel::open();
    ASSERT_TRUE(channel) << channel.error();

    std::vector<axera::Frame> originals;
    std::vector<axera::Frame> copies;
    std::vector<axera::Frame> restrided;
    for (std::uint32_t k = 0; k < kFrames; ++k) {
        auto src_memory  = axera::UncachedBuffer::allocate(*sys_, packed->total_bytes(), "e2e_dma_src");
        auto copy_memory = axera::CachedBuffer::allocate(*sys_, packed->total_bytes(), "e2e_dma_copy");
        auto wide_memory = axera::UncachedBuffer::allocate(*sys_, wide->total_bytes(), "e2e_dma_wide");
        ASSERT_TRUE(src_memory && copy_memory && wide_memory);
        const auto original = axera::Frame::in_buffer(*sys_, *src_memory, *packed, ai::frame_meta(k));
        ASSERT_TRUE(original) << original.error();
        ASSERT_TRUE(ai::paint(ai::Scene::waves(kSize), k, *original));
        // Fill the cached copy with the CPU first, then write those lines back
        // so no dirty line lands over the transfer's result later.
        std::ranges::fill(copy_memory->bytes(), std::byte{0x55});
        ASSERT_TRUE(copy_memory->flush());

        // A plain copy through the blocking helper...
        const auto whole = dma::Copy::of(dma::Region::of(*src_memory), dma::Region::of(*copy_memory));
        ASSERT_TRUE(whole);
        ASSERT_TRUE(dma::copy(*whole));
        // ...and a restride to 1024-pixel rows through a channel job.
        const std::size_t w = kSize.width;
        const std::size_t h = kSize.height;
        const auto src = dma::Region::of(*src_memory);
        const auto dst = dma::Region::of(*wide_memory);
        const auto luma   = dma::BoxCopy::of(*dma::Extent::of(kSize.width, kSize.height), *src.slice(0, w * h),
                                             {.row = kSize.width}, *dst.slice(0, 1024 * h), {.row = 1024});
        const auto chroma = dma::BoxCopy::of(*dma::Extent::of(kSize.width, kSize.height / 2), *src.slice(w * h, w * h / 2),
                                             {.row = kSize.width}, *dst.slice(1024 * h, 1024 * h / 2), {.row = 1024});
        ASSERT_TRUE(luma && chroma);
        const std::array boxes{*luma, *chroma};
        const auto job = channel->submit(std::span<const dma::BoxCopy>{boxes});
        ASSERT_TRUE(job) << job.error();
        const auto done = job->wait(*Timeout::after(1s));
        ASSERT_TRUE(done && *done == dma::Progress::finished);

        const auto copied = axera::Frame::in_buffer(*sys_, *copy_memory, *packed, ai::frame_meta(k));
        const auto spread = axera::Frame::in_buffer(*sys_, *wide_memory, *wide, ai::frame_meta(k));
        ASSERT_TRUE(copied && spread);
        originals.push_back(*original);
        copies.push_back(*copied);
        restrided.push_back(*spread);
    }

    const auto reference = encode(originals);
    ASSERT_EQ(reference.size(), kFrames);
    EXPECT_EQ(encode(copies), reference) << "the DMA-copied frames encode differently";
    EXPECT_EQ(encode(restrided), reference) << "the restrided frames encode differently";
}

} // namespace
