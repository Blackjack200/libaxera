// The canonical camera bring-up, step by step: MIPI receiver, sensor driver,
// VIN device, ISP pipe with 3A, output channel, and a few YUV frames.
//
//   axera_isp_camera_pipeline [frames]
//
// The device runs from the ISP's test pattern generator, so frames flow with
// the dummy sensor driver and no sensor attached; for a real sensor, use
// `vin::Interface::mipi_raw` and its driver library instead.
//
// On a chip without a camera front end (AX650C, the libaxera test board)
// the driver refuses the MIPI receiver and VIN devices with
// AX_ERR_NOT_SUPPORT. The example then says so and exits with status 2
// after the steps that do work there (driver loading, sensor registration).

#include <axera/frame/format.hpp>
#include <axera/frame/frame.hpp>
#include <axera/isp/isp.hpp>
#include <axera/isp/sensor.hpp>
#include <axera/mipi/mipi.hpp>
#include <axera/sys/sys.hpp>
#include <axera/sys/timeout.hpp>
#include <axera/vin/types.hpp>
#include <axera/vin/vin.hpp>

#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <expected>
#include <format>
#include <iostream>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace {

using namespace std::chrono_literals;
namespace isp  = axera::isp;
namespace mipi = axera::mipi;
namespace vin  = axera::vin;

constexpr std::uint32_t kWidth  = 1920;
constexpr std::uint32_t kHeight = 1080;

/// How the bring-up ended.
enum class Outcome : std::uint8_t { frames_received, no_camera_front_end };

[[nodiscard]] bool not_supported(const std::string& error) {
    return error.find("AX_ERR_NOT_SUPPORT") != std::string::npos;
}

/// Prints "step ... ok" or fails the bring-up with the step's error.
template <class T>
std::expected<T, std::string> step(std::string_view name, std::expected<T, std::string> result) {
    std::cout << std::format("  {:<44} {}\n", name, result ? "ok" : result.error());
    if (!result) {
        return std::unexpected(result.error());
    }
    return result;
}

std::expected<Outcome, std::string> run(std::uint32_t frames) {
    const auto sys = step("SYS", axera::Sys::acquire());
    if (!sys) {
        return std::unexpected(sys.error());
    }
    const auto video_in = step("VIN module", vin::Vin::acquire(*sys));
    if (!video_in) {
        return std::unexpected(video_in.error());
    }

    // 1. Sensor driver: the vendor's dummy sensor, registered on pipe 0.
    const vin::PipeId pipe_id = *vin::PipeId::of(0);
    const auto driver         = step("load libsns_dummy.so", isp::SensorDriver::load("/soc/lib/libsns_dummy.so", "gSnsdummyObj"));
    if (!driver) {
        return std::unexpected(driver.error());
    }
    const auto sensor = step("register the sensor on pipe 0", isp::Sensor::attach(*video_in, pipe_id, *driver));
    if (!sensor) {
        return std::unexpected(sensor.error());
    }
    const isp::SensorMode mode{.width      = kWidth,
                               .height     = kHeight,
                               .frame_rate = 25.0F,
                               .hdr_mode   = vin::HdrMode::linear,
                               .raw_type   = vin::RawType::raw12,
                               .bayer      = vin::Bayer::rggb};
    if (auto ok = step("sensor mode 1080p25 RAW12", sensor->set_mode(mode).transform([] { return true; })); !ok) {
        return std::unexpected(ok.error());
    }

    // 2. MIPI receiver 0: four data lanes as the SDK's dummy configuration.
    const auto rx = mipi::MipiRx::acquire(*sys);
    std::cout << std::format("  {:<44} {}\n", "MIPI RX module", rx ? "ok" : rx.error());
    if (!rx) {
        return not_supported(rx.error()) ? std::expected<Outcome, std::string>{Outcome::no_camera_front_end}
                                         : std::unexpected(rx.error());
    }
    const std::array<std::uint8_t, 4> lanes{0, 1, 2, 3};
    const auto lane_config = mipi::RxConfig::mipi(mipi::Phy::dphy, lanes, 400, {std::uint8_t{1}, std::uint8_t{0}});
    const auto receiver    = step("start receiver 0 (4 lanes, 400 Mbps)", rx->start(0, *lane_config));
    if (!receiver) {
        return std::unexpected(receiver.error());
    }

    // 3. VIN device 0 from the test pattern generator, feeding pipe 0.
    const vin::DeviceConfig device_config{
        .mode         = vin::DeviceMode::offline,
        .interface    = vin::Interface::tpg(),
        .hdr_mode     = vin::HdrMode::linear,
        .bayer        = vin::Bayer::rggb,
        .pixel_format = axera::PixelFormat::bayer_raw_12bpp,
        .regions      = {vin::ExposureRegion{.window = {0, 0, kWidth, kHeight}, .stride = 0}},
    };
    const auto device = vin::Device::create(*video_in, *vin::DeviceId::of(0), device_config);
    std::cout << std::format("  {:<44} {}\n", "VIN device 0 (test pattern)", device ? "ok" : device.error());
    if (!device) {
        return not_supported(device.error()) ? std::expected<Outcome, std::string>{Outcome::no_camera_front_end}
                                             : std::unexpected(device.error());
    }
    if (auto ok = step("bind pipe 0", device->bind_pipes(std::vector{vin::PipeBinding{pipe_id, 0b0001}})
                                          .transform([] { return true; }));
        !ok) {
        return std::unexpected(ok.error());
    }

    // 4. ISP pipe with the built-in AE (driving the sensor) and AWB.
    const auto pipe = step("VIN pipe 0",
                           vin::Pipe::create(*video_in, pipe_id,
                                             {.mode         = vin::PipeMode::normal0,
                                              .region       = {0, 0, kWidth, kHeight},
                                              .stride       = kWidth,
                                              .bayer        = vin::Bayer::rggb,
                                              .pixel_format = axera::PixelFormat::bayer_raw_12bpp,
                                              .hdr_mode     = vin::HdrMode::linear}));
    if (!pipe) {
        return std::unexpected(pipe.error());
    }
    const auto image = step("ISP with built-in AE/AWB",
                            isp::IspPipe::create(*pipe, {.ae  = isp::AeAlgorithm::builtin(*sensor),
                                                         .awb = isp::AwbAlgorithm::builtin()}));
    if (!image) {
        return std::unexpected(image.error());
    }

    // 5. Main output channel, NV12.
    const vin::Channel main = pipe->channel(vin::ChannelId::main);
    if (auto ok = step("main channel 1080p NV12",
                       main.configure({.width        = kWidth,
                                       .height       = kHeight,
                                       .stride       = kWidth,
                                       .pixel_format = axera::PixelFormat::yuv420_semiplanar})
                           .transform([] { return true; }));
        !ok) {
        return std::unexpected(ok.error());
    }

    // 6. Switch on, downstream first; each token switches its part off again.
    const auto output    = step("enable the channel", main.enable());
    const auto isp_run   = output ? step("start the ISP", image->start()) : std::unexpected(output.error());
    const auto pipe_run  = isp_run ? step("start the pipe", pipe->start()) : std::unexpected(isp_run.error());
    const auto capturing = pipe_run ? step("enable the device", device->enable()) : std::unexpected(pipe_run.error());
    const auto streaming = capturing ? step("sensor stream on", sensor->stream()) : std::unexpected(capturing.error());
    if (!streaming) {
        return std::unexpected(streaming.error());
    }

    for (std::uint32_t k = 0; k < frames; ++k) {
        const auto got = main.frame(*axera::Timeout::after(2s));
        if (!got) {
            return std::unexpected(got.error());
        }
        if (!*got) {
            return std::unexpected(std::format("no frame {} within 2 s", k));
        }
        const axera::Frame& f = (*got)->frame;
        std::cout << std::format("  frame {}: {}x{} seq {} pts {} us\n", k, f.width(), f.height(), f.meta().sequence,
                                 f.meta().pts.time_since_epoch().count());
    }
    return Outcome::frames_received;
}

/// The one place `argv` becomes a sized view.
std::span<char* const> arguments(int argc, char** argv) noexcept {
#pragma clang unsafe_buffer_usage begin
    return {argv, static_cast<std::size_t>(argc)};
#pragma clang unsafe_buffer_usage end
}

} // namespace

int main(int argc, char** argv) {
    const auto args            = arguments(argc, argv);
    const std::uint32_t frames = args.size() > 1 && std::string_view{args[1]} == "1" ? 1U : 5U;
    std::cout << "camera bring-up:\n";
    const auto outcome = run(frames);
    if (!outcome) {
        std::cerr << "bring-up failed: " << outcome.error() << '\n';
        return EXIT_FAILURE;
    }
    if (*outcome == Outcome::no_camera_front_end) {
        std::cout << "this chip has no camera front end (AX650C): the capture path stops here\n";
        return 2;
    }
    std::cout << std::format("received {} frames\n", frames);
    return EXIT_SUCCESS;
}
