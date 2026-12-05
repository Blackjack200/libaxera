// Frames -> IVPS -> NPU: TDP scales camera-sized NV12 frames to the model's
// input and converts them to its colour format, writing straight into the
// input tensor's memory; the NPU then runs on that memory, no CPU copy.
//
// usage: npu_pipeline [model.axmodel [iterations]]

#include <axera/engine/engine.hpp>
#include <axera/frame/format.hpp>
#include <axera/frame/frame.hpp>
#include <axera/integration/npu.hpp>
#include <axera/integration/scene.hpp>
#include <axera/integration/support.hpp>
#include <axera/ivps/ivps.hpp>
#include <axera/sys/cmm.hpp>
#include <axera/sys/sys.hpp>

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

namespace ai   = axera::integration;
namespace ivps = axera::ivps;

constexpr ai::Size kCamera{1280, 720};

std::expected<std::string, std::string> run(std::span<const std::string_view> args) {
    const std::string path = args.empty() ? std::string{"/root/talos/models/compiled.axmodel"} : std::string{args[0]};
    const auto iterations = args.size() > 1 ? ai::parse_count(args[1]) : std::optional<std::uint32_t>{30};
    if (!iterations || *iterations == 0) {
        return std::unexpected(std::format("bad iteration count '{}'", args[1]));
    }

    const auto sys = axera::Sys::acquire();
    if (!sys) {
        return std::unexpected(sys.error());
    }
    const auto ivp = ivps::Ivps::acquire(*sys);
    if (!ivp) {
        return std::unexpected(ivp.error());
    }
    const auto npu = axera::Npu::acquire(*sys, axera::VirtualNpu::disabled);
    if (!npu) {
        return std::unexpected(npu.error());
    }
    const auto bytes = ai::read_file(path);
    if (!bytes) {
        return std::unexpected(bytes.error());
    }
    const auto model = axera::Model::load(*npu, *bytes, {.name = "e2e_npu_pipeline"});
    if (!model) {
        return std::unexpected(model.error());
    }

    std::string report = std::format("model {} (runtime {}, tools {})\n", path, npu->version(), model->tools_version());
    for (const auto& t : model->io().inputs) {
        report += std::format("  input  {}\n", ai::describe(t));
    }
    for (const auto& t : model->io().outputs) {
        report += std::format("  output {}\n", ai::describe(t));
    }
    if (model->io().inputs.size() != 1) {
        return std::unexpected(report + "only single-input models are driven by this example");
    }
    const auto input = ai::ModelInput::of(model->io().inputs[0]);
    if (!input) {
        return std::unexpected(report + input.error());
    }

    // The input tensor's memory, with a frame laid over it for IVPS.
    auto tensor = axera::UncachedBuffer::allocate(*sys, input->bytes(), "e2e_npu_input");
    if (!tensor) {
        return std::unexpected(tensor.error());
    }
    const auto layout = axera::ImageLayout::with_stride(input->format(), input->size().width, input->size().height,
                                                        input->size().width);
    if (!layout || layout->total_bytes() != input->bytes()) {
        return std::unexpected(report + "no packed layout matching the tensor");
    }
    auto tensor_frame = axera::Frame::in_buffer(*sys, *tensor, *layout);
    if (!tensor_frame) {
        return std::unexpected(tensor_frame.error());
    }
    const bool yuv_input = input->format() == axera::PixelFormat::yuv420_semiplanar;
    auto resized         = ai::nv12_frame(*sys, input->size(), "e2e_npu_resized");
    if (!resized) {
        return std::unexpected(resized.error());
    }

    std::vector<axera::Frame> camera;
    for (std::uint32_t k = 0; k < 4; ++k) {
        auto frame = ai::painted(*sys, ai::Scene::waves(kCamera), k * 10, kCamera, "e2e_npu_camera");
        if (!frame) {
            return std::unexpected(frame.error());
        }
        camera.push_back(*frame);
    }

    std::vector<axera::CachedBuffer> outputs;
    for (const auto& t : model->io().outputs) {
        auto b = axera::CachedBuffer::allocate(*sys, t.size_bytes, "e2e_npu_output");
        if (!b) {
            return std::unexpected(b.error());
        }
        outputs.push_back(*b);
    }
    std::vector<axera::TensorView> out_views;
    for (auto& b : outputs) {
        out_views.push_back(axera::TensorView::of(b));
    }
    const std::vector<axera::TensorView> in_views{axera::TensorView::of(*tensor)};
    const auto context = model->create_context();
    if (!context) {
        return std::unexpected(context.error());
    }

    const auto tdp = ivp->tdp();
    ai::Latency resize_ms;
    ai::Latency csc_ms;
    ai::Latency npu_ms;
    for (std::uint32_t i = 0; i < *iterations; ++i) {
        const axera::Frame& src = camera[i % camera.size()];
        const ai::Stopwatch resize_clock;
        auto resized_ok = tdp.crop_resize(src, yuv_input ? *tensor_frame : *resized, ivps::AspectRatio::stretch());
        if (!resized_ok) {
            return std::unexpected(std::format("resize: {}", resized_ok.error()));
        }
        resize_ms.add(resize_clock.elapsed_ms());
        if (!yuv_input) {
            const ai::Stopwatch csc_clock;
            if (auto converted = tdp.csc(*resized, *tensor_frame); !converted) {
                return std::unexpected(std::format("csc: {}", converted.error()));
            }
            csc_ms.add(csc_clock.elapsed_ms());
        }
        const ai::Stopwatch npu_clock;
        if (auto ran = context->run(in_views, out_views); !ran) {
            return std::unexpected(std::format("inference: {}", ran.error()));
        }
        npu_ms.add(npu_clock.elapsed_ms());
    }

    report += std::format("{} iterations, {}x{} NV12 -> {}x{} {}:\n", *iterations, kCamera.width, kCamera.height,
                          input->size().width, input->size().height, axera::to_string(input->format()));
    report += std::format("  TDP resize  mean {:.2f} ms  max {:.2f} ms\n", resize_ms.mean(), resize_ms.max());
    if (!yuv_input) {
        report += std::format("  TDP csc     mean {:.2f} ms  max {:.2f} ms\n", csc_ms.mean(), csc_ms.max());
    }
    report += std::format("  NPU run     mean {:.2f} ms  max {:.2f} ms\n", npu_ms.mean(), npu_ms.max());
    for (std::size_t o = 0; o < outputs.size(); ++o) {
        if (auto ok = outputs[o].invalidate(); !ok) { // before the CPU reads the NPU's result
            return std::unexpected(ok.error());
        }
        const auto values = ai::elements(model->io().outputs[o], std::as_const(outputs[o]).bytes());
        if (!values) {
            report += std::format("  output {}: {}\n", o, values.error());
            continue;
        }
        const ai::Stats s = ai::stats(*values);
        report += std::format("  output {}: {} values, min {:.4g} max {:.4g} mean {:.4g}\n", o, values->size(), s.min,
                              s.max, s.mean);
    }
    return report;
}

} // namespace

int main(int argc, char** argv) {
    const auto args   = axera::integration::arguments(argc, argv);
    const auto result = run(args);
    if (!result) {
        std::cerr << result.error() << '\n';
        return EXIT_FAILURE;
    }
    std::cout << *result;
    return EXIT_SUCCESS;
}
