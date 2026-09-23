// Describe a compiled model: runtime version, target core configuration,
// every input and output tensor, IO groups, and the CMM it occupies.
//
//   model_info [model.axmodel]

#include <axera/engine/engine.hpp>
#include <axera/sys/sys.hpp>

#include <algorithm>
#include <cstddef>
#include <cstdlib>
#include <expected>
#include <format>
#include <fstream>
#include <iostream>
#include <iterator>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace {

constexpr std::string_view default_model = "/root/talos/models/compiled.axmodel";

std::expected<std::vector<std::byte>, std::string> read_file(const std::string& path) {
    std::ifstream in{path, std::ios::binary};
    if (!in) {
        return std::unexpected(std::format("cannot open {}", path));
    }
    const std::vector<char> chars{std::istreambuf_iterator<char>{in}, {}};
    std::vector<std::byte> bytes(chars.size());
    std::ranges::transform(chars, bytes.begin(), [](char c) { return static_cast<std::byte>(c); });
    return bytes;
}

std::string_view to_string(axera::DataType type) {
    using enum axera::DataType;
    switch (type) {
    case unknown:        return "unknown";
    case uint8:          return "u8";
    case uint16:         return "u16";
    case float32:        return "f32";
    case sint16:         return "s16";
    case sint8:          return "s8";
    case sint32:         return "s32";
    case uint32:         return "u32";
    case float64:        return "f64";
    case bfloat16:       return "bf16";
    case uint10_packed:  return "u10p";
    case uint12_packed:  return "u12p";
    case uint14_packed:  return "u14p";
    case uint16_packed:  return "u16p";
    }
    return "?";
}

std::string_view to_string(axera::TensorLayout layout) {
    switch (layout) {
    case axera::TensorLayout::unknown: return "-";
    case axera::TensorLayout::nhwc:    return "NHWC";
    case axera::TensorLayout::nchw:    return "NCHW";
    }
    return "?";
}

std::string_view to_string(axera::ModelType type) {
    switch (type) {
    case axera::ModelType::type0: return "1 core (type0)";
    case axera::ModelType::type1: return "2 cores (type1)";
    case axera::ModelType::type2: return "3 cores (type2)";
    }
    return "?";
}

std::string_view to_string(std::optional<axera::ColorSpace> space) {
    if (!space) {
        return "";
    }
    using enum axera::ColorSpace;
    switch (*space) {
    case featuremap: return "";
    case raw8:       return "raw8";
    case raw10:      return "raw10";
    case raw12:      return "raw12";
    case raw14:      return "raw14";
    case raw16:      return "raw16";
    case nv12:       return "nv12";
    case nv21:       return "nv21";
    case rgb:        return "rgb";
    case bgr:        return "bgr";
    case rgba:       return "rgba";
    case gray:       return "gray";
    case yuv444:     return "yuv444";
    }
    return "?";
}

std::string describe(const axera::TensorInfo& t) {
    std::string shape;
    for (const std::int32_t d : t.shape) {
        shape += std::format("{}{}", shape.empty() ? "" : "x", d);
    }
    return std::format("  {:<24} {:<16} {:<5} {:<4} {:>10} B  {}\n", t.name, shape, to_string(t.data_type),
                       to_string(t.layout), t.size_bytes, to_string(t.color_space));
}

std::expected<std::string, std::string> run(const std::string& path) {
    const auto data = read_file(path);
    if (!data) {
        return std::unexpected(data.error());
    }
    const auto sys = axera::Sys::acquire();
    if (!sys) {
        return std::unexpected(sys.error());
    }
    const auto npu = axera::Npu::acquire(*sys, axera::VirtualNpu::disabled);
    if (!npu) {
        return std::unexpected(npu.error());
    }
    const auto model = axera::Model::load(*npu, *data, {.affinity = std::nullopt, .name = "model_info"});
    if (!model) {
        return std::unexpected(model.error());
    }

    std::string report = std::format("model       {} ({} bytes)\nruntime     {}\ntoolchain   {}\ntarget      {}\n",
                                     path, data->size(), npu->version(), model->tools_version(),
                                     to_string(model->type()));
    if (const auto cmm = model->cmm_usage()) {
        report += std::format("cmm         {} KiB\n", *cmm >> 10U);
    }
    const auto& io = model->io();
    report += std::format("batch       {} {}\ninputs\n", io.batch == axera::BatchSize::fixed ? "fixed" : "up to",
                          io.max_batch);
    for (const auto& t : io.inputs) {
        report += describe(t);
    }
    report += "outputs\n";
    for (const auto& t : io.outputs) {
        report += describe(t);
    }
    report += std::format("io groups   {}\n", model->groups().size());
    return report;
}

} // namespace

int main(int argc, char** argv) {
    // The one place argv becomes a sized view; the C runtime guarantees argc entries.
#pragma clang unsafe_buffer_usage begin
    const std::span args{argv, static_cast<std::size_t>(argc)};
#pragma clang unsafe_buffer_usage end
    const std::string path = args.size() > 1 ? std::string{args[1]} : std::string{default_model};
    const auto result = run(path);
    if (!result) {
        std::cerr << result.error() << '\n';
        return EXIT_FAILURE;
    }
    std::cout << *result;
    return EXIT_SUCCESS;
}
