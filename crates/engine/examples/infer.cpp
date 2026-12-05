// Run a compiled model repeatedly and report latency: one CMM buffer per
// tensor (cached, so the CPU fills inputs and reads outputs at full speed;
// inputs are flushed before the runs and outputs invalidated after, as in the
// SDK samples), a deterministic input pattern, and
// a checksum of every output so runs can be compared.
//
//   infer [model.axmodel] [iterations]

#include <axera/engine/engine.hpp>
#include <axera/sys/cmm.hpp>
#include <axera/sys/sys.hpp>

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <expected>
#include <format>
#include <fstream>
#include <iostream>
#include <iterator>
#include <memory>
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

/// FNV-1a, to tell outputs apart at a glance.
std::uint32_t fnv1a(std::span<const std::byte> bytes) {
    std::uint32_t h = 2166136261U;
    for (const std::byte b : bytes) {
        h = (h ^ std::to_integer<std::uint32_t>(b)) * 16777619U;
    }
    return h;
}

std::expected<std::vector<axera::CachedBuffer>, std::string>
    buffers_for(const axera::Sys& sys, const std::vector<axera::TensorInfo>& tensors, std::string_view label) {
    std::vector<axera::CachedBuffer> buffers;
    for (const auto& t : tensors) {
        auto b = axera::CachedBuffer::allocate(sys, t.size_bytes, label);
        if (!b) {
            return std::unexpected(std::format("{}: {}", t.name, b.error()));
        }
        buffers.push_back(*b);
    }
    return buffers;
}

std::expected<std::string, std::string> run(const std::string& path, int iterations) {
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
    const auto model = axera::Model::load(*npu, *data, {.affinity = std::nullopt, .name = "infer"});
    if (!model) {
        return std::unexpected(model.error());
    }
    const auto context = model->create_context();
    if (!context) {
        return std::unexpected(context.error());
    }

    auto inputs  = buffers_for(*sys, model->io().inputs, "infer_in");
    auto outputs = buffers_for(*sys, model->io().outputs, "infer_out");
    if (!inputs || !outputs) {
        return std::unexpected(inputs ? outputs.error() : inputs.error());
    }
    // A ramp, identical on every run of this program.
    for (auto& buffer : *inputs) {
        std::uint8_t v = 0;
        std::ranges::generate(buffer.bytes(), [&v] { return std::byte{v++}; });
        if (auto ok = buffer.flush(); !ok) {
            return std::unexpected(ok.error());
        }
    }
    std::vector<axera::TensorView> in_views;
    std::vector<axera::TensorView> out_views;
    for (auto& b : *inputs) {
        in_views.push_back(axera::TensorView::of(b));
    }
    for (auto& b : *outputs) {
        out_views.push_back(axera::TensorView::of(b));
    }

    // The first run pays for lazy setup in the runtime; keep it out of the stats.
    if (auto warm = context->run(in_views, out_views); !warm) {
        return std::unexpected(warm.error());
    }
    using Clock = std::chrono::steady_clock;
    std::vector<double> ms;
    for (int i = 0; i < iterations; ++i) {
        const auto start = Clock::now();
        if (auto ran = context->run(in_views, out_views); !ran) {
            return std::unexpected(std::format("run {}: {}", i, ran.error()));
        }
        ms.push_back(std::chrono::duration<double, std::milli>(Clock::now() - start).count());
    }
    std::ranges::sort(ms);
    for (const auto& buffer : *outputs) {
        if (auto ok = buffer.invalidate(); !ok) {
            return std::unexpected(ok.error());
        }
    }

    std::string report = std::format("{}: {} runs, min {:.3f} ms, median {:.3f} ms, max {:.3f} ms\n", path,
                                     iterations, ms.front(), ms[ms.size() / 2], ms.back());
    for (std::size_t i = 0; i < outputs->size(); ++i) {
        report += std::format("  output {:<24} {:>10} B  fnv1a {:08x}\n", model->io().outputs[i].name,
                              (*outputs)[i].size(), fnv1a((*outputs)[i].bytes()));
    }
    return report;
}

} // namespace

int main(int argc, char** argv) {
    // The one place argv becomes a sized view; the C runtime guarantees argc entries.
#pragma clang unsafe_buffer_usage begin
    const std::span args{argv, static_cast<std::size_t>(argc)};
#pragma clang unsafe_buffer_usage end
    const std::string path = args.size() > 1 ? std::string{args[1]} : std::string{default_model};
    int iterations         = 20;
    if (args.size() > 2) {
        const std::string_view text{args[2]};
        const char* last     = std::to_address(text.end());
        const auto [end, ec] = std::from_chars(std::to_address(text.begin()), last, iterations);
        if (ec != std::errc{} || end != last || iterations <= 0) {
            std::cerr << "iterations must be a positive integer\n";
            return EXIT_FAILURE;
        }
    }
    const auto result = run(path, iterations);
    if (!result) {
        std::cerr << result.error() << '\n';
        return EXIT_FAILURE;
    }
    std::cout << *result;
    return EXIT_SUCCESS;
}
