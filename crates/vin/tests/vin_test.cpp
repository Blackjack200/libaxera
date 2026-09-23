// VIN against the driver. The test board is an AX650C, which has no camera
// front end: the module initializes, but the driver refuses devices, pipes
// and pools with AX_ERR_NOT_SUPPORT (measured). On such a chip these tests
// pin that behavior and the wrappers' error reporting; on a chip with a
// camera path they exercise the TPG pipeline instead.

#include <axera/frame/format.hpp>
#include <axera/frame/frame.hpp>
#include <axera/pool/pool.hpp>
#include <axera/sys/module.hpp>
#include <axera/sys/sys.hpp>
#include <axera/sys/timeout.hpp>
#include <axera/vin/types.hpp>
#include <axera/vin/vin.hpp>

#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include <fcntl.h>
#include <unistd.h>

#include <gtest/gtest.h>

namespace {

using namespace std::chrono_literals;
namespace vin = axera::vin;
using axera::PixelFormat;
using axera::Sys;
using axera::Timeout;

/// AX650C carries no camera front end. Read with one plain read(): the
/// ax_proc files have no llseek handler, and seeking them panics the kernel.
[[nodiscard]] bool camera_less_chip() {
    const int fd = ::open("/proc/ax_proc/chip_type", O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
        return false;
    }
    std::array<char, 64> buf{};
    const ssize_t n = ::read(fd, buf.data(), buf.size());
    ::close(fd);
    return n > 0 && std::string_view{buf.data(), static_cast<std::size_t>(n)}.starts_with("AX650C");
}

[[nodiscard]] bool not_supported(const std::string& error, const std::string& call) {
    return error.find(call) != std::string::npos && error.find("AX_ERR_NOT_SUPPORT") != std::string::npos;
}

constexpr std::uint32_t kW = 1920;
constexpr std::uint32_t kH = 1080;

[[nodiscard]] vin::DeviceConfig tpg_device() {
    return vin::DeviceConfig{
        .mode         = vin::DeviceMode::offline,
        .interface    = vin::Interface::tpg(),
        .hdr_mode     = vin::HdrMode::linear,
        .bayer        = vin::Bayer::rggb,
        .pixel_format = PixelFormat::bayer_raw_10bpp,
        .regions      = {vin::ExposureRegion{.window = {0, 0, kW, kH}, .stride = 0}},
    };
}

[[nodiscard]] vin::PipeConfig tpg_pipe() {
    return vin::PipeConfig{
        .mode             = vin::PipeMode::normal0,
        .region           = {0, 0, kW, kH},
        .stride           = kW,
        .bayer            = vin::Bayer::rggb,
        .pixel_format     = PixelFormat::bayer_raw_10bpp,
        .hdr_mode         = vin::HdrMode::linear,
        .ainr_compression = axera::Compression::lossless(),
    };
}

class Vin : public ::testing::Test {
protected:
    void SetUp() override {
        auto sys = Sys::acquire();
        ASSERT_TRUE(sys) << sys.error();
        auto v = vin::Vin::acquire(*sys);
        ASSERT_TRUE(v) << v.error();
        sys_.emplace(*sys);
        vin_.emplace(*v);
    }

    std::optional<Sys> sys_;
    std::optional<vin::Vin> vin_;
};

TEST_F(Vin, ModuleIsReferenceCounted) {
    // A second handle shares the initialization; the module outlives the
    // first handle and can be initialized again after the last one.
    auto second = vin::Vin::acquire(*sys_);
    ASSERT_TRUE(second) << second.error();
    vin_.reset();
    EXPECT_TRUE(second->set_pools({}));
    auto third = vin::Vin::acquire(*sys_);
    ASSERT_TRUE(third) << third.error();
}

TEST_F(Vin, ModuleCanBeReinitializedAfterRelease) {
    vin_.reset(); // last handle: AX_VIN_Deinit (reports FAILED on AX650C)
    for (int i = 0; i < 3; ++i) {
        auto again = vin::Vin::acquire(*sys_);
        ASSERT_TRUE(again) << again.error();
        EXPECT_TRUE(again->set_pools({}));
    }
}

TEST_F(Vin, EmptyFloorplanIsAccepted) {
    // Measured: an empty floorplan is accepted even where pools are refused.
    const auto ok = vin_->set_pools({});
    EXPECT_TRUE(ok) << ok.error();
}

TEST_F(Vin, FloorplanValidation) {
    const vin::VinPool too_long{.shape   = {.block_size = 4096, .block_count = 1},
                                .caching = axera::Caching::uncached,
                                .name    = std::string(40, 'x')};
    const auto named = vin_->set_pools(std::vector{too_long});
    ASSERT_FALSE(named);
    EXPECT_NE(named.error().find("too long"), std::string::npos) << named.error();

    const std::vector<vin::VinPool> many(65, vin::VinPool{{4096, 1}, axera::Caching::uncached, "vin_x"});
    const auto excess = vin_->set_pools(many);
    ASSERT_FALSE(excess);
    EXPECT_NE(excess.error().find("65 pools"), std::string::npos) << excess.error();
}

TEST_F(Vin, RawFloorplan) {
    const vin::VinPool raw{.shape   = {.block_size = kW * kH * 2, .block_count = 3},
                           .caching = axera::Caching::uncached,
                           .name    = "vin_test_raw16"};
    const auto ok = vin_->set_pools(std::vector{raw});
    if (camera_less_chip()) {
        ASSERT_FALSE(ok);
        EXPECT_TRUE(not_supported(ok.error(), "AX_VIN_SetPoolAttr")) << ok.error();
        return;
    }
    ASSERT_TRUE(ok) << ok.error();
    ASSERT_TRUE(vin_->set_pools({}));
}

TEST_F(Vin, DeviceConfigIsValidatedBeforeTheSdk) {
    vin::DeviceConfig c = tpg_device();
    c.hdr_mode          = vin::HdrMode::hdr2x; // one region for two exposures
    const auto dev      = vin::Device::create(*vin_, *vin::DeviceId::of(0), c);
    ASSERT_FALSE(dev);
    EXPECT_NE(dev.error().find("1 regions for 2 exposures"), std::string::npos) << dev.error();
}

TEST_F(Vin, StitchGroups) {
    const auto id  = *vin::StitchGroupId::of(0);
    const auto cfg = vin_->stitch_config(id);
    if (camera_less_chip()) {
        // Measured: 0x80010115 (ISP module id, NOT_PERM) on AX650C.
        ASSERT_FALSE(cfg);
        EXPECT_NE(cfg.error().find("AX_VIN_GetStitchGrpAttr"), std::string::npos) << cfg.error();
        const vin::StitchConfig c{.main_pipe = *vin::PipeId::of(0),
                                  .pipes = {vin::StitchPipe{*vin::PipeId::of(0), false, {}}}};
        const auto group = vin_->stitch(id, c);
        EXPECT_FALSE(group);
        std::vector<vin::StitchPipe> nine(9, vin::StitchPipe{*vin::PipeId::of(0), false, {}});
        const auto too_many = vin_->stitch(id, vin::StitchConfig{.main_pipe = *vin::PipeId::of(0), .pipes = nine});
        ASSERT_FALSE(too_many);
        EXPECT_NE(too_many.error().find("9 pipes"), std::string::npos) << too_many.error();
        return;
    }
    ASSERT_TRUE(cfg) << cfg.error();
}

TEST_F(Vin, TpgPipeline) {
    const auto dev_id  = *vin::DeviceId::of(0);
    const auto pipe_id = *vin::PipeId::of(0);
    auto dev           = vin::Device::create(*vin_, dev_id, tpg_device());
    auto pipe          = vin::Pipe::create(*vin_, pipe_id, tpg_pipe());
    if (camera_less_chip()) {
        ASSERT_FALSE(dev);
        EXPECT_TRUE(not_supported(dev.error(), "AX_VIN_CreateDev")) << dev.error();
        ASSERT_FALSE(pipe);
        EXPECT_TRUE(not_supported(pipe.error(), "AX_VIN_CreatePipe")) << pipe.error();
        // Nothing was created, so nothing is destroyed: creating again fails
        // the same way instead of reporting "exists".
        const auto again = vin::Device::create(*vin_, dev_id, tpg_device());
        ASSERT_FALSE(again);
        EXPECT_TRUE(not_supported(again.error(), "AX_VIN_CreateDev")) << again.error();
        return;
    }
    ASSERT_TRUE(dev) << dev.error();
    ASSERT_TRUE(pipe) << pipe.error();

    // Configuration read-back.
    const auto dev_cfg = dev->config();
    ASSERT_TRUE(dev_cfg) << dev_cfg.error();
    EXPECT_EQ(dev_cfg->interface.kind(), vin::Interface::Kind::tpg);
    ASSERT_TRUE(dev->bind_pipes(std::vector{vin::PipeBinding{pipe_id, 0b0001}}));
    const auto bound = dev->bound_pipes();
    ASSERT_TRUE(bound) << bound.error();
    ASSERT_EQ(bound->size(), 1U);
    EXPECT_EQ(bound->front().pipe, pipe_id);
    ASSERT_TRUE(dev->set_dump(vin::DumpQueue::device, 3));
    EXPECT_EQ(dev->dump(vin::DumpQueue::device).value_or(std::nullopt), std::optional<std::uint32_t>{3});

    const vin::Channel main = pipe->channel(vin::ChannelId::main);
    const vin::ChannelConfig chn{.width = kW, .height = kH, .stride = kW,
                                 .pixel_format = PixelFormat::yuv420_semiplanar};
    ASSERT_TRUE(main.configure(chn));
    const auto chn_back = main.config();
    ASSERT_TRUE(chn_back) << chn_back.error();
    EXPECT_EQ(*chn_back, chn);
    EXPECT_EQ(main.endpoint(), (axera::ModuleChannel{axera::Module::vin, 0, 0}));

    auto output  = main.enable();
    ASSERT_TRUE(output) << output.error();
    auto running = pipe->start();
    ASSERT_TRUE(running) << running.error();
    auto stream = dev->enable();
    ASSERT_TRUE(stream) << stream.error();
    const auto frame = main.frame(*Timeout::after(2000ms));
    ASSERT_TRUE(frame) << frame.error();
    ASSERT_TRUE(*frame) << "TPG produced no frame";
    EXPECT_EQ((*frame)->frame.width(), kW);
    EXPECT_EQ((*frame)->frame.height(), kH);
    EXPECT_EQ((*frame)->frame.format(), PixelFormat::yuv420_semiplanar);
}

} // namespace
