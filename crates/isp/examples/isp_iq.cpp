// Tune one IQ block at run time: read the sharpen parameters of an open ISP,
// switch them to manual with a stronger strength, write them, check the ISP
// reports them back, and restore the original.
//
//   axera_isp_isp_iq
//
// IQ blocks are `Param<Module::x>` values holding the vendor struct; shared
// fields (enable, auto/manual) are typed accessors, every other field is
// reached through `axera/isp/sdk.hpp`.
//
// On a chip without a camera front end (AX650C, the libaxera test board) no
// ISP pipe can be opened: VIN refuses the pipe with AX_ERR_NOT_SUPPORT. The
// example prints the IQ catalogue, which needs no hardware, says so, and
// exits with status 2.

#include <axera/frame/format.hpp>
#include <axera/isp/iq.hpp>
#include <axera/isp/isp.hpp>
#include <axera/isp/param.hpp>
#include <axera/isp/sdk.hpp>
#include <axera/isp/sensor.hpp>
#include <axera/sys/sys.hpp>
#include <axera/vin/types.hpp>
#include <axera/vin/vin.hpp>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <expected>
#include <format>
#include <iostream>
#include <string>

namespace {

namespace isp = axera::isp;
namespace vin = axera::vin;

enum class Outcome : std::uint8_t { tuned, no_camera_front_end };

/// Which blocks can be read and written, from the static module table.
std::string catalogue() {
    std::size_t both = 0;
    std::size_t read_only = 0;
    std::size_t inputs = 0;
    for (std::size_t i = 0; i < isp::module_count; ++i) {
        const isp::ModuleTraits t = isp::traits(static_cast<isp::Module>(i));
        both += t.readable && t.writable ? 1U : 0U;
        read_only += t.readable && !t.writable ? 1U : 0U;
        inputs += !t.readable ? 1U : 0U;
    }
    // Sharpen has both shared fields, so its Param offers enabled() and tuning_mode().
    static_assert(isp::traits(isp::Module::sharpen).has_enable && isp::traits(isp::Module::sharpen).has_tuning_mode);
    return std::format("IQ catalogue: {} blocks ({} read/write, {} read-only statistics, {} one-shot inputs);\n"
                       "  sharpen is {}, {} B\n",
                       isp::module_count, both, read_only, inputs, isp::traits(isp::Module::sharpen).name,
                       sizeof(isp::sdk::sdk_type_t<isp::Module::sharpen>));
}

std::expected<Outcome, std::string> run() {
    const auto sys = axera::Sys::acquire();
    if (!sys) {
        return std::unexpected(sys.error());
    }
    const auto video_in = vin::Vin::acquire(*sys);
    if (!video_in) {
        return std::unexpected(video_in.error());
    }
    const vin::PipeId pipe_id = *vin::PipeId::of(0);
    const auto pipe           = vin::Pipe::create(*video_in, pipe_id,
                                                  {.mode         = vin::PipeMode::normal0,
                                                   .region       = {0, 0, 1920, 1080},
                                                   .stride       = 1920,
                                                   .bayer        = vin::Bayer::rggb,
                                                   .pixel_format = axera::PixelFormat::bayer_raw_12bpp,
                                                   .hdr_mode     = vin::HdrMode::linear});
    if (!pipe) {
        std::cout << "VIN pipe 0: " << pipe.error() << '\n';
        return pipe.error().find("AX_ERR_NOT_SUPPORT") != std::string::npos
                   ? std::expected<Outcome, std::string>{Outcome::no_camera_front_end}
                   : std::unexpected(pipe.error());
    }
    const auto driver = isp::SensorDriver::load("/soc/lib/libsns_dummy.so", "gSnsdummyObj");
    if (!driver) {
        return std::unexpected(driver.error());
    }
    const auto sensor = isp::Sensor::attach(*video_in, pipe_id, *driver);
    if (!sensor) {
        return std::unexpected(sensor.error());
    }
    const auto image = isp::IspPipe::create(*pipe, {.ae = isp::AeAlgorithm::builtin(*sensor), .awb = isp::AwbAlgorithm::builtin()});
    if (!image) {
        return std::unexpected(image.error());
    }

    const auto original = isp::read<isp::Module::sharpen>(*image);
    if (!original) {
        return std::unexpected(original.error());
    }
    std::cout << std::format("sharpen: {}, {} mode, manual strength {} (still) / {} (motion)\n",
                             original->enabled() ? "on" : "off",
                             original->tuning_mode() == isp::TuningMode::automatic ? "auto" : "manual",
                             isp::sdk::fields(*original).tManualParam.nShpStillStren,
                             isp::sdk::fields(*original).tManualParam.nShpMotionStren);

    isp::SharpenParam stronger = *original;
    stronger.set_enabled(true);
    stronger.set_tuning_mode(isp::TuningMode::manual);
    auto& manual           = isp::sdk::fields(stronger).tManualParam;
    manual.nShpStillStren  = static_cast<AX_S16>(std::min(manual.nShpStillStren + 128, 1023));
    manual.nShpMotionStren = static_cast<AX_S16>(std::min(manual.nShpMotionStren + 128, 1023));
    if (auto ok = isp::write(*image, stronger); !ok) {
        return std::unexpected(ok.error());
    }
    const auto back = isp::read<isp::Module::sharpen>(*image);
    if (!back) {
        return std::unexpected(back.error());
    }
    std::cout << std::format("written manual strength {} / {}; the ISP reports {}\n", manual.nShpStillStren,
                             manual.nShpMotionStren, *back == stronger ? "the same block" : "a different block");
    if (auto ok = isp::write(*image, *original); !ok) {
        return std::unexpected(ok.error());
    }
    std::cout << "original sharpen parameters restored\n";
    return Outcome::tuned;
}

} // namespace

int main() {
    std::cout << catalogue();
    const auto outcome = run();
    if (!outcome) {
        std::cerr << outcome.error() << '\n';
        return EXIT_FAILURE;
    }
    if (*outcome == Outcome::no_camera_front_end) {
        std::cout << "this chip has no camera front end (AX650C): no ISP to tune\n";
        return 2;
    }
    return EXIT_SUCCESS;
}
