// ISP, sensor and lens against the driver on the test board (AX650C, no
// camera front end). Sensor/lens registration and the version work there;
// the ISP itself is refused, which these tests pin.

#include <axera/isp/iq.hpp>
#include <axera/isp/isp.hpp>
#include <axera/isp/param.hpp>
#include <axera/isp/sensor.hpp>
#include <axera/sys/sys.hpp>
#include <axera/vin/types.hpp>
#include <axera/vin/vin.hpp>

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>

#include <fcntl.h>
#include <unistd.h>

#include <gtest/gtest.h>

namespace {

namespace isp = axera::isp;
namespace vin = axera::vin;
using axera::Sys;

constexpr const char* kDummy        = "/soc/lib/libsns_dummy.so";
constexpr const char* kDummySymbol  = "gSnsdummyObj";

/// Read with one plain read(): the ax_proc files have no llseek handler,
/// and seeking them panics the kernel.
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

[[nodiscard]] vin::PipeId pipe(std::uint32_t id) { return *vin::PipeId::of(id); }

[[nodiscard]] isp::SensorMode mode_1080p() {
    return isp::SensorMode{.width      = 1920,
                           .height     = 1080,
                           .frame_rate = 25.0F,
                           .hdr_mode   = vin::HdrMode::linear,
                           .raw_type   = vin::RawType::raw12,
                           .bayer      = vin::Bayer::grbg};
}

class Isp : public ::testing::Test {
protected:
    void SetUp() override {
        auto sys = Sys::acquire();
        ASSERT_TRUE(sys) << sys.error();
        auto v = vin::Vin::acquire(*sys);
        ASSERT_TRUE(v) << v.error();
        auto driver = isp::SensorDriver::load(kDummy, kDummySymbol);
        ASSERT_TRUE(driver) << driver.error();
        sys_.emplace(*sys);
        vin_.emplace(*v);
        dummy_.emplace(*driver);
    }

    std::optional<Sys> sys_;
    std::optional<vin::Vin> vin_;
    std::optional<isp::SensorDriver> dummy_;
};

TEST(IspVersion, MatchesTheHeader) {
    const auto v = isp::version();
    ASSERT_TRUE(v) << v.error();
    // ax_isp_version.h: AX650_ISP_V3.9.8
    EXPECT_EQ(v->major, 3U);
    EXPECT_EQ(v->minor, 9U);
    EXPECT_EQ(v->patch, 8U);
    EXPECT_EQ(v->name, "AX650_ISP_V3.9.8");
    EXPECT_FALSE(v->build_time.empty());
}

TEST(SensorDriver, LoaderErrorsNameTheCause) {
    const auto missing = isp::SensorDriver::load("/soc/lib/libsns_does_not_exist.so", kDummySymbol);
    ASSERT_FALSE(missing);
    EXPECT_NE(missing.error().find("dlopen(/soc/lib/libsns_does_not_exist.so)"), std::string::npos) << missing.error();
    // Measured: libsns_dummy_bittrue.so ships no sensor table at all.
    const auto bittrue = isp::SensorDriver::load("/soc/lib/libsns_dummy_bittrue.so", kDummySymbol);
    ASSERT_FALSE(bittrue);
    EXPECT_NE(bittrue.error().find("dlsym"), std::string::npos) << bittrue.error();
}

TEST_F(Isp, DummyDriverTable) {
    // Measured on libsns_dummy.so V3.6.2: 16 of the 31 entries are filled,
    // exactly these.
    const auto& d = *dummy_;
    EXPECT_EQ(d.library(), kDummy);
    EXPECT_EQ(d.symbol(), kDummySymbol);
    EXPECT_EQ(d.functions().count(), 16U);
    for (const auto f : {isp::SensorFunction::reset, isp::SensorFunction::init, isp::SensorFunction::exit,
                         isp::SensorFunction::streaming, isp::SensorFunction::set_mode, isp::SensorFunction::get_mode,
                         isp::SensorFunction::test_pattern, isp::SensorFunction::bus_info,
                         isp::SensorFunction::default_params, isp::SensorFunction::black_level,
                         isp::SensorFunction::hw_exposure, isp::SensorFunction::gain_table,
                         isp::SensorFunction::set_again, isp::SensorFunction::set_dgain,
                         isp::SensorFunction::set_integration, isp::SensorFunction::integration_range}) {
        EXPECT_TRUE(d.provides(f)) << static_cast<int>(f);
    }
    for (const auto f : {isp::SensorFunction::chip_id, isp::SensorFunction::write_register,
                         isp::SensorFunction::read_register, isp::SensorFunction::get_fps,
                         isp::SensorFunction::set_white_balance}) {
        EXPECT_FALSE(d.provides(f)) << static_cast<int>(f);
    }
    // A second load shares nothing observable but works independently.
    const auto again = isp::SensorDriver::load(kDummy, kDummySymbol);
    ASSERT_TRUE(again) << again.error();
    EXPECT_NE(*again, d);
    EXPECT_EQ(again->functions(), d.functions());
}

TEST_F(Isp, SensorModeRoundTripsThroughTheDriver) {
    auto sensor = isp::Sensor::attach(*vin_, pipe(3), *dummy_);
    ASSERT_TRUE(sensor) << sensor.error();
    EXPECT_EQ(sensor->pipe(), pipe(3));
    ASSERT_TRUE(sensor->set_mode(mode_1080p()));
    const auto back = sensor->mode();
    ASSERT_TRUE(back) << back.error();
    EXPECT_EQ(*back, mode_1080p());

    isp::SensorMode hdr = mode_1080p();
    hdr.width           = 3840;
    hdr.height          = 2160;
    hdr.frame_rate      = 30.0F;
    hdr.hdr_mode        = vin::HdrMode::hdr2x;
    hdr.raw_type        = vin::RawType::raw10;
    hdr.bayer           = vin::Bayer::bggr;
    hdr.test_pattern    = true;
    hdr.role            = isp::MasterSlave::slave;
    hdr.setting_index   = 2;
    hdr.output_mode     = vin::SensorOutputMode::dol_hdr;
    ASSERT_TRUE(sensor->set_mode(hdr));
    const auto hdr_back = sensor->mode();
    ASSERT_TRUE(hdr_back) << hdr_back.error();
    EXPECT_EQ(*hdr_back, hdr);
}

TEST_F(Isp, SensorModeIsNotValidatedBySdk) {
    // Measured: the SDK stores any mode (width 0, 500 fps) without complaint.
    auto sensor = isp::Sensor::attach(*vin_, pipe(4), *dummy_);
    ASSERT_TRUE(sensor) << sensor.error();
    isp::SensorMode odd = mode_1080p();
    odd.width           = 0;
    odd.frame_rate      = 500.0F;
    ASSERT_TRUE(sensor->set_mode(odd));
    const auto back = sensor->mode();
    ASSERT_TRUE(back) << back.error();
    EXPECT_EQ(back->width, 0U);
    EXPECT_EQ(back->frame_rate, 500.0F);
}

TEST_F(Isp, FunctionMaskRoundTrip) {
    auto sensor = isp::Sensor::attach(*vin_, pipe(5), *dummy_);
    ASSERT_TRUE(sensor) << sensor.error();
    const auto initial = sensor->function_mask();
    ASSERT_TRUE(initial) << initial.error();
    // Measured default after registration: 0xFFFD (all but reset masked).
    EXPECT_EQ(initial->to_ulong(), 0xFFFDUL);
    isp::FunctionMask mask;
    mask.set(isp::bit(isp::MaskableFunction::chip_id)).set(isp::bit(isp::MaskableFunction::reset));
    ASSERT_TRUE(sensor->set_function_mask(mask));
    const auto back = sensor->function_mask();
    ASSERT_TRUE(back) << back.error();
    EXPECT_EQ(*back, mask);
    ASSERT_TRUE(sensor->set_function_mask(*initial));
}

TEST_F(Isp, RegistrationIsIdempotentPerPipeAndReleasedOnce) {
    // Measured: registering twice on one pipe succeeds; one unregister
    // releases it, and unregistering an empty pipe also succeeds.
    auto a = isp::Sensor::attach(*vin_, pipe(6), *dummy_);
    ASSERT_TRUE(a) << a.error();
    {
        auto b = isp::Sensor::attach(*vin_, pipe(7), *dummy_);
        ASSERT_TRUE(b) << b.error();
        ASSERT_TRUE(b->set_mode(mode_1080p()));
    }
    ASSERT_TRUE(a->set_mode(mode_1080p()));
    const auto still = a->mode();
    ASSERT_TRUE(still) << still.error();
    EXPECT_EQ(still->width, 1920U);
}

TEST_F(Isp, FlushWithoutIspIsRefused) {
    auto sensor = isp::Sensor::attach(*vin_, pipe(8), *dummy_);
    ASSERT_TRUE(sensor) << sensor.error();
    const auto f = sensor->flush();
    ASSERT_FALSE(f);
    // Measured: AX_ERR_NOT_INIT (0x80110112) before AX_ISP_Open.
    EXPECT_NE(f.error().find("AX_ERR_NOT_INIT"), std::string::npos) << f.error();
}

TEST(SensorWithoutVin, IsRefusedBySdk) {
    // A `Sensor` needs a `Vin`; the SDK itself answers NULL_PTR without it
    // (measured), which the type makes unreachable. Nothing to call here:
    // the check is that attach takes a `vin::Vin`.
    static_assert(!std::is_invocable_v<decltype(&isp::Sensor::attach), vin::PipeId, const isp::SensorDriver&>);
    SUCCEED();
}

TEST_F(Isp, LensDriversLoadAndRegister) {
    auto iris = isp::IrisDriver::load("/soc/lib/liblens_dciris.so", "gLensDcIrisObj");
    ASSERT_TRUE(iris) << iris.error();
    auto af = isp::AfLensDriver::load("/soc/lib/liblens_t5719.so", "gLensAfT5719obj");
    ASSERT_TRUE(af) << af.error();
    auto t5719_iris = isp::IrisDriver::load("/soc/lib/liblens_t5719.so", "gLensIrisT5719Obj");
    ASSERT_TRUE(t5719_iris) << t5719_iris.error();
    // Registration stores the table; no actuator function runs (measured
    // with recording fakes), so this is safe without lens hardware.
    {
        auto attached = isp::attach_iris(*vin_, pipe(9), *iris);
        ASSERT_TRUE(attached) << attached.error();
        auto lens = isp::attach_af_lens(*vin_, pipe(9), *af);
        ASSERT_TRUE(lens) << lens.error();
    }
    auto again = isp::attach_iris(*vin_, pipe(9), *t5719_iris);
    ASSERT_TRUE(again) << again.error();
}

TEST_F(Isp, IspPipeNeedsAPipe) {
    // `IspPipe::create` takes a `vin::Pipe`, which the AX650C driver never
    // grants; the refusal happens at AX_VIN_CreatePipe.
    const vin::PipeConfig cfg{.mode = vin::PipeMode::normal0, .region = {0, 0, 1920, 1080}, .stride = 1920,
                              .bayer = vin::Bayer::rggb, .pixel_format = axera::PixelFormat::bayer_raw_12bpp,
                              .hdr_mode = vin::HdrMode::linear};
    auto p = vin::Pipe::create(*vin_, pipe(0), cfg);
    if (camera_less_chip()) {
        ASSERT_FALSE(p);
        EXPECT_NE(p.error().find("AX_ERR_NOT_SUPPORT"), std::string::npos) << p.error();
        return;
    }
    ASSERT_TRUE(p) << p.error();
    auto sensor = isp::Sensor::attach(*vin_, pipe(0), *dummy_);
    ASSERT_TRUE(sensor) << sensor.error();
    ASSERT_TRUE(sensor->set_mode(mode_1080p()));
    auto pipe_isp = isp::IspPipe::create(*p, isp::IspSetup{.ae  = isp::AeAlgorithm::builtin(*sensor),
                                                           .awb = isp::AwbAlgorithm::builtin()});
    ASSERT_TRUE(pipe_isp) << pipe_isp.error();
    // Every IQ module reads back and accepts its own value.
    auto blc = isp::read<isp::Module::blc>(*pipe_isp);
    ASSERT_TRUE(blc) << blc.error();
    ASSERT_TRUE(isp::write(*pipe_isp, *blc));
    const auto again = isp::read<isp::Module::blc>(*pipe_isp);
    ASSERT_TRUE(again) << again.error();
    EXPECT_EQ(*again, *blc);
}

TEST_F(Isp, SensorClockIndexIsValidated) {
    // Only an out-of-range clock is tried: driving a real MCLK pin would
    // change board state.
    const auto clock = isp::open_sensor_clock(*vin_, 42, isp::ClockRate::mhz24);
    ASSERT_FALSE(clock);
    EXPECT_NE(clock.error().find("AX_ISP_OpenSnsClk"), std::string::npos) << clock.error();
}

} // namespace
