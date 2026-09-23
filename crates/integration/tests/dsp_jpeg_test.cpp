// IVPS -> DSP -> JPEG encoder -> JPEG decoder: a scaled frame rotated on the
// DSP and stored as a still must decode to the rotated scene.

#include <axera/dsp/core.hpp>
#include <axera/dsp/cv.hpp>
#include <axera/frame/frame.hpp>
#include <axera/integration/pipeline.hpp>
#include <axera/integration/scene.hpp>
#include <axera/ivps/group.hpp>
#include <axera/ivps/ivps.hpp>
#include <axera/sys/cmm.hpp>
#include <axera/sys/sys.hpp>
#include <axera/sys/timeout.hpp>
#include <axera/vdec/vdec.hpp>
#include <axera/venc/venc.hpp>

#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <iostream>

#include <gtest/gtest.h>

namespace {

using namespace std::chrono_literals;
namespace ai   = axera::integration;
namespace dsp  = axera::dsp;
namespace ivps = axera::ivps;
using axera::Timeout;

const std::filesystem::path kSram = "/opt/data/dsp/sram.bin";
const std::filesystem::path kItcm = "/opt/data/dsp/itcm.bin";

constexpr ai::Size kCamera{1280, 720};
constexpr ai::Size kScaled{640, 480};

TEST(DspJpeg, RotatedStillDecodesToTheRotatedScene) {
    if (!std::filesystem::exists(kSram) || !std::filesystem::exists(kItcm)) {
        GTEST_SKIP() << "no DSP firmware";
    }
    const auto sys = axera::Sys::acquire();
    ASSERT_TRUE(sys) << sys.error();
    const auto core = dsp::Core::boot(*sys, dsp::CoreId::dsp0, dsp::Firmware::standard(kSram, kItcm));
    ASSERT_TRUE(core) << core.error();
    const auto cv = dsp::Cv::attach(*core);
    ASSERT_TRUE(cv) << cv.error();
    const auto ivp = ivps::Ivps::acquire(*sys);
    const auto enc = axera::venc::Venc::acquire(*sys);
    const auto dec = axera::vdec::Vdec::acquire(*sys);
    ASSERT_TRUE(ivp && enc && dec);

    const ai::Scene scene = ai::Scene::waves(kCamera);
    constexpr std::uint32_t k = 4;
    const auto group = ivps::Group::create(*ivp, ai::scaler_config(kScaled, 2, 3));
    ASSERT_TRUE(group) << group.error();
    const auto camera = ai::painted(*sys, scene, k, kCamera, "e2e_dspj_camera");
    ASSERT_TRUE(camera) << camera.error();
    ASSERT_TRUE(group->send(*camera, *Timeout::after(1s)));
    const auto scaled = group->channel(0)->receive(*Timeout::after(1s));
    ASSERT_TRUE(scaled && scaled->has_value());

    auto portrait = ai::nv12_frame(*sys, {kScaled.height, kScaled.width}, "e2e_dspj_portrait");
    ASSERT_TRUE(portrait) << portrait.error();
    const auto src = dsp::Nv12::of(**scaled);
    const auto dst = dsp::Nv12::of(*portrait);
    ASSERT_TRUE(src && dst);
    const auto turned = cv->rotate(*src, *dst, dsp::Rotation::clockwise_90);
    ASSERT_TRUE(turned) << turned.error();

    auto jpeg_memory = axera::UncachedBuffer::allocate(*sys, 512U << 10U, "e2e_dspj_jpeg");
    ASSERT_TRUE(jpeg_memory);
    const auto jpeg = enc->encode_jpeg(*portrait, *jpeg_memory, {.qfactor = 95});
    ASSERT_TRUE(jpeg) << jpeg.error();
    const auto size = axera::vdec::jpeg_size(jpeg->bytes());
    ASSERT_TRUE(size);
    EXPECT_EQ(size->width, kScaled.height);
    EXPECT_EQ(size->height, kScaled.width);
    auto decoded_memory = axera::UncachedBuffer::allocate(*sys, axera::vdec::jpeg_output_bytes(*size), "e2e_dspj_out");
    ASSERT_TRUE(decoded_memory);
    const auto decoded = dec->decode_jpeg(*jpeg, *decoded_memory);
    ASSERT_TRUE(decoded) << decoded.error();

    // Clockwise: portrait pixel (r, c) shows landscape pixel (row H-1-c, column r).
    const auto planes = decoded->map_planes<axera::Caching::uncached>();
    ASSERT_TRUE(planes);
    const auto y             = (*planes)[0].bytes();
    const std::size_t stride = decoded->planes()[0].stride;
    const std::uint32_t pw   = decoded->width();
    const std::uint32_t ph   = decoded->height();
    double sse = 0.0;
    double sad = 0.0;
    for (std::uint32_t r = 2; r + 2 < ph; ++r) {
        for (std::uint32_t c = 2; c + 2 < pw; ++c) {
            const std::uint32_t lr = kScaled.height - 1 - c; // landscape row
            const std::uint32_t lc = r;                      // landscape column
            const double ref = std::round(scene.luma(ai::to_source(lc, kScaled.width, kCamera.width),
                                                     ai::to_source(lr, kScaled.height, kCamera.height), k));
            const double d   = std::to_integer<int>(y[r * stride + c]) - ref;
            sse += d * d;
            sad += std::abs(d);
        }
    }
    const auto q = ai::quality(sad, sse, static_cast<double>(pw - 4) * (ph - 4));
    std::cout << "IVPS -> DSP rotate -> JPEG q95 -> decode vs rotated scene: MAD " << q.mad << ", PSNR " << q.psnr << " dB\n";
    EXPECT_GT(q.psnr, 32.0);
}

} // namespace
