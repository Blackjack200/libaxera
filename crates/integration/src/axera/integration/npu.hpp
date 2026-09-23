#pragma once

// Bridging IVPS frames and NPU tensors.

#include <axera/engine/engine.hpp>
#include <axera/frame/format.hpp>
#include <axera/integration/scene.hpp>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <expected>
#include <format>
#include <limits>
#include <span>
#include <string>
#include <vector>

namespace axera::integration {

[[nodiscard]] inline std::string_view to_string(ColorSpace c) noexcept {
    switch (c) {
    case ColorSpace::featuremap: return "featuremap";
    case ColorSpace::raw8:       return "raw8";
    case ColorSpace::raw10:      return "raw10";
    case ColorSpace::raw12:      return "raw12";
    case ColorSpace::raw14:      return "raw14";
    case ColorSpace::raw16:      return "raw16";
    case ColorSpace::nv12:       return "nv12";
    case ColorSpace::nv21:       return "nv21";
    case ColorSpace::rgb:        return "rgb";
    case ColorSpace::bgr:        return "bgr";
    case ColorSpace::rgba:       return "rgba";
    case ColorSpace::gray:       return "gray";
    case ColorSpace::yuv444:     return "yuv444";
    }
    return "?";
}

[[nodiscard]] inline std::string describe(const TensorInfo& t) {
    std::string shape;
    for (const std::int32_t d : t.shape) {
        shape += std::format("{}{}", shape.empty() ? "" : "x", d);
    }
    return std::format("{} [{}] {} B, color {}, dtype {}", t.name, shape, t.size_bytes,
                       t.color_space ? to_string(*t.color_space) : std::string_view{"none"},
                       static_cast<int>(t.data_type));
}

/// The image a model's input tensor holds, as IVPS must produce it: packed
/// rows of exactly `size.width` pixels, so the frame's bytes are the tensor.
/// `bytes()` always agrees with `size()`/`format()`, because only `of()`
/// computes them, together, from the tensor's declared byte count.
class ModelInput {
public:
    /// What IVPS must produce for input tensor `t`. Byte order note: the SDK
    /// names packed formats by register order, so `PixelFormat::rgb888` holds
    /// B, G, R in memory; a model reading R, G, B bytes wants `bgr888`.
    [[nodiscard]] static std::expected<ModelInput, std::string> of(const TensorInfo& t) {
        if (t.shape.size() != 4 || t.layout == TensorLayout::nchw) {
            return std::unexpected(std::format("not an NHWC image tensor: {}", describe(t)));
        }
        if (t.data_type != DataType::uint8 && t.data_type != DataType::unknown) {
            return std::unexpected(std::format("not an 8-bit image tensor: {}", describe(t)));
        }
        const auto h = static_cast<std::uint32_t>(t.shape[1]);
        const auto w = static_cast<std::uint32_t>(t.shape[2]);
        const auto c = static_cast<std::uint32_t>(t.shape[3]);
        const ColorSpace space = t.color_space.value_or(c == 3 ? ColorSpace::rgb : ColorSpace::gray);
        const auto fits = [&](Size size, PixelFormat format, std::uint32_t bytes) -> std::expected<ModelInput, std::string> {
            if (bytes != t.size_bytes) {
                return std::unexpected(
                    std::format("{}: expected {} B for {}x{}", describe(t), bytes, size.width, size.height));
            }
            return ModelInput{size, format, bytes};
        };
        switch (space) {
        case ColorSpace::nv12:
        case ColorSpace::nv21: {
            const PixelFormat f =
                space == ColorSpace::nv12 ? PixelFormat::yuv420_semiplanar : PixelFormat::yuv420_semiplanar_vu;
            // Either [1, H, W, 3] of an H-row picture or [1, 3H/2, W, 1] of its planes.
            const std::uint32_t rows = c == 1 ? h * 2 / 3 : h;
            return fits({w, rows}, f, w * rows * 3 / 2);
        }
        case ColorSpace::rgb:
        case ColorSpace::featuremap: return fits({w, h}, PixelFormat::bgr888, w * h * 3);
        case ColorSpace::bgr:        return fits({w, h}, PixelFormat::rgb888, w * h * 3);
        case ColorSpace::gray:       return fits({w, h}, PixelFormat::yuv400, w * h);
        case ColorSpace::raw8:
        case ColorSpace::raw10:
        case ColorSpace::raw12:
        case ColorSpace::raw14:
        case ColorSpace::raw16:
        case ColorSpace::rgba:
        case ColorSpace::yuv444:
            break;
        }
        return std::unexpected(std::format("no IVPS format for {}", describe(t)));
    }

    [[nodiscard]] Size size() const noexcept { return size_; }
    [[nodiscard]] PixelFormat format() const noexcept { return format_; }
    [[nodiscard]] std::uint32_t bytes() const noexcept { return bytes_; }

private:
    constexpr ModelInput(Size size, PixelFormat format, std::uint32_t bytes) noexcept
        : size_{size}, format_{format}, bytes_{bytes} {}

    Size size_;
    PixelFormat format_;
    std::uint32_t bytes_;
};

/// Elements of an output tensor as doubles, for the data types models emit.
[[nodiscard]] inline std::expected<std::vector<double>, std::string>
    elements(const TensorInfo& t, std::span<const std::byte> bytes) {
    const auto read = [&]<typename T>() {
        std::vector<double> out(bytes.size() / sizeof(T));
        for (std::size_t i = 0; i < out.size(); ++i) {
            std::array<std::byte, sizeof(T)> raw{};
            std::ranges::copy(bytes.subspan(i * sizeof(T), sizeof(T)), raw.begin());
            out[i] = static_cast<double>(std::bit_cast<T>(raw));
        }
        return out;
    };
    switch (t.data_type) {
    case DataType::float32: return read.template operator()<float>();
    case DataType::uint8:   return read.template operator()<std::uint8_t>();
    case DataType::sint8:   return read.template operator()<std::int8_t>();
    case DataType::uint16:  return read.template operator()<std::uint16_t>();
    case DataType::sint16:  return read.template operator()<std::int16_t>();
    case DataType::sint32:  return read.template operator()<std::int32_t>();
    case DataType::uint32:  return read.template operator()<std::uint32_t>();
    case DataType::float64: return read.template operator()<double>();
    case DataType::unknown:
    case DataType::bfloat16:
    case DataType::uint10_packed:
    case DataType::uint12_packed:
    case DataType::uint14_packed:
    case DataType::uint16_packed:
        break;
    }
    return std::unexpected(std::format("no element reader for {}", describe(t)));
}

struct Stats {
    double min;
    double max;
    double mean;
};

[[nodiscard]] inline Stats stats(std::span<const double> v) noexcept {
    Stats s{std::numeric_limits<double>::infinity(), -std::numeric_limits<double>::infinity(), 0.0};
    for (const double x : v) {
        s.min = std::min(s.min, x);
        s.max = std::max(s.max, x);
        s.mean += x;
    }
    s.mean = v.empty() ? 0.0 : s.mean / static_cast<double>(v.size());
    return s;
}

/// Cosine similarity of two equally long vectors (1 for identical direction).
[[nodiscard]] inline double cosine(std::span<const double> a, std::span<const double> b) noexcept {
    double ab = 0.0;
    double aa = 0.0;
    double bb = 0.0;
    for (std::size_t i = 0; i < std::min(a.size(), b.size()); ++i) {
        ab += a[i] * b[i];
        aa += a[i] * a[i];
        bb += b[i] * b[i];
    }
    return aa == 0.0 || bb == 0.0 ? (aa == bb ? 1.0 : 0.0) : ab / std::sqrt(aa * bb);
}

} // namespace axera::integration
