#pragma once

// Ground truth for cross-module checks: a synthetic moving picture defined on
// continuous source coordinates. It is sampled only where a frame is painted
// or compared, so a frame of any size, and any scaled or rotated view of one,
// is checked against the same reference instead of against another
// approximation.

#include <axera/frame/format.hpp>
#include <axera/frame/frame.hpp>
#include <axera/sys/cmm.hpp>
#include <axera/sys/sys.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <numbers>
#include <string>
#include <string_view>
#include <vector>

namespace axera::integration {

struct Size {
    std::uint32_t width;
    std::uint32_t height;
    friend constexpr bool operator==(Size, Size) = default;
};

/// An axis-aligned box in pixels.
struct Box {
    std::uint32_t x;
    std::uint32_t y;
    std::uint32_t width;
    std::uint32_t height;
    friend constexpr bool operator==(Box, Box) = default;
};

/// Frame `k` of a synthetic video. Coordinates are those of a `source()`
/// sized image, pixel centres at `index + 0.5`.
class Scene {
public:
    /// Smooth luma and chroma waves drifting right: every scaled view has a
    /// well-defined reference.
    [[nodiscard]] static constexpr Scene waves(Size source) noexcept { return Scene{source, Kind::waves}; }

    /// Low-contrast waves with two bright squares that move with `k`: blobs
    /// for connected-component and edge operators.
    [[nodiscard]] static constexpr Scene squares(Size source) noexcept { return Scene{source, Kind::squares}; }

    [[nodiscard]] constexpr Size source() const noexcept { return source_; }

    [[nodiscard]] double luma(double x, double y, std::uint32_t k) const noexcept {
        const double wave = std::sin(2.0 * std::numbers::pi * (x + 3.0 * k) / 160.0) *
                            std::cos(2.0 * std::numbers::pi * y / 128.0);
        if (kind_ == Kind::waves) {
            return 128.0 + 80.0 * wave;
        }
        if (inside(square(0, k), x, y) || inside(square(1, k), x, y)) {
            return 235.0;
        }
        return 60.0 + 16.0 * wave;
    }

    [[nodiscard]] static double cb(double x, double /*y*/) noexcept {
        return 128.0 + 40.0 * std::cos(2.0 * std::numbers::pi * x / 200.0);
    }
    [[nodiscard]] static double cr(double /*x*/, double y) noexcept {
        return 128.0 + 40.0 * std::sin(2.0 * std::numbers::pi * y / 150.0);
    }

    /// The squares of frame `k` (none for `waves`).
    [[nodiscard]] std::vector<Box> squares_at(std::uint32_t k) const {
        if (kind_ == Kind::waves) {
            return {};
        }
        return {square(0, k), square(1, k)};
    }

private:
    enum class Kind : std::uint8_t { waves, squares };

    [[nodiscard]] constexpr Box square(std::uint32_t i, std::uint32_t k) const noexcept {
        const std::uint32_t side = source_.height / 6;
        return i == 0 ? Box{source_.width / 8 + 4 * k, source_.height / 6 + 2 * k, side, side}
                      : Box{source_.width / 2 + 2 * k, source_.height / 2 + 3 * k, side, side};
    }

    [[nodiscard]] static constexpr bool inside(Box b, double x, double y) noexcept {
        return x >= b.x && x < b.x + b.width && y >= b.y && y < b.y + b.height;
    }

    constexpr Scene(Size source, Kind kind) noexcept : source_{source}, kind_{kind} {}

    Size source_;
    Kind kind_;
};

[[nodiscard]] inline std::byte to_sample(double v) noexcept {
    return std::byte{static_cast<std::uint8_t>(std::lround(std::clamp(v, 0.0, 255.0)))};
}

/// A CPU-writable NV12 frame over its own uncached CMM buffer (which the
/// frame keeps alive). `label` shows up in the kernel's CMM accounting.
[[nodiscard]] inline std::expected<Frame, std::string> nv12_frame(
    const Sys& sys, Size size, std::string_view label, const FrameMeta& meta = {},
    StrideAlignment alignment = StrideAlignment::x16) {
    const auto layout = ImageLayout::create(PixelFormat::yuv420_semiplanar, size.width, size.height, alignment);
    if (!layout) {
        return std::unexpected("no NV12 layout for that size");
    }
    const auto buffer = UncachedBuffer::allocate(sys, layout->total_bytes(), label);
    if (!buffer) {
        return std::unexpected(buffer.error());
    }
    return Frame::in_buffer(sys, *buffer, *layout, meta);
}

/// Metadata of synthetic frame `k` at 30 fps.
[[nodiscard]] inline FrameMeta frame_meta(std::uint32_t k) noexcept {
    return {.pts       = PtsClock::time_point{std::chrono::microseconds{33'333LL * k}},
            .sequence  = k,
            .user_data = 0xE2E0'0000ULL + k};
}

/// Source coordinate of pixel `index` of a view that shows `source` pixels
/// in `view` pixels.
[[nodiscard]] inline double to_source(std::uint32_t index, std::uint32_t view, std::uint32_t source) noexcept {
    return (index + 0.5) * static_cast<double>(source) / static_cast<double>(view);
}

/// Paint scene frame `k` into NV12 `frame`, which shows the whole source
/// scaled to the frame's size, writing through a mapping of caching `V`
/// (a cached mapping leaves the cache maintenance to the caller).
template <Caching V = Caching::uncached>
[[nodiscard]] std::expected<void, std::string> paint(const Scene& scene, std::uint32_t k, const Frame& frame) {
    if (frame.format() != PixelFormat::yuv420_semiplanar) {
        return std::unexpected("paint: NV12 only");
    }
    auto planes = frame.map_planes<V>();
    if (!planes) {
        return std::unexpected(planes.error());
    }
    const Size src = scene.source();
    const std::uint32_t w = frame.width();
    const std::uint32_t h = frame.height();
    const std::span<std::byte> y  = (*planes)[0].bytes();
    const std::span<std::byte> uv = (*planes)[1].bytes();
    const std::size_t ys  = frame.planes()[0].stride;
    const std::size_t uvs = frame.planes()[1].stride;
    for (std::uint32_t r = 0; r < h; ++r) {
        const double sy = to_source(r, h, src.height);
        for (std::uint32_t c = 0; c < w; ++c) {
            y[r * ys + c] = to_sample(scene.luma(to_source(c, w, src.width), sy, k));
        }
    }
    for (std::uint32_t r = 0; r < h / 2; ++r) {
        const double sy = to_source(r, h / 2, src.height);
        for (std::uint32_t c = 0; c < w / 2; ++c) {
            const double sx       = to_source(c, w / 2, src.width);
            uv[r * uvs + 2 * c]     = to_sample(Scene::cb(sx, sy));
            uv[r * uvs + 2 * c + 1] = to_sample(Scene::cr(sx, sy));
        }
    }
    return {};
}

/// A fresh NV12 frame of `size` holding scene frame `k`, with `frame_meta(k)`.
[[nodiscard]] inline std::expected<Frame, std::string>
    painted(const Sys& sys, const Scene& scene, std::uint32_t k, Size size, std::string_view label) {
    auto frame = nv12_frame(sys, size, label, frame_meta(k));
    if (!frame) {
        return frame;
    }
    if (auto ok = paint(scene, k, *frame); !ok) {
        return std::unexpected(ok.error());
    }
    return frame;
}

struct Quality {
    double mad;  // mean absolute difference
    double psnr; // dB; 99 for identical
};

[[nodiscard]] inline Quality quality(double sad, double sse, double n) noexcept {
    const double mse = sse / n;
    return {sad / n, mse == 0.0 ? 99.0 : 10.0 * std::log10(255.0 * 255.0 / mse)};
}

/// Luma of `frame` (showing the whole source scaled to its size) against
/// scene frame `k`, ignoring `margin` pixels at each border, where scalers
/// legitimately differ.
[[nodiscard]] inline std::expected<Quality, std::string>
    luma_quality(const Frame& frame, const Scene& scene, std::uint32_t k, std::uint32_t margin = 0) {
    const auto planes = frame.map_planes<Caching::uncached>();
    if (!planes) {
        return std::unexpected(planes.error());
    }
    const Size src  = scene.source();
    const std::uint32_t w = frame.width();
    const std::uint32_t h = frame.height();
    if (2 * margin >= w || 2 * margin >= h) {
        return std::unexpected("margin swallows the frame");
    }
    const std::span<const std::byte> y = (*planes)[0].bytes();
    const std::size_t stride           = frame.planes()[0].stride;
    double sad = 0.0;
    double sse = 0.0;
    for (std::uint32_t r = margin; r < h - margin; ++r) {
        const double sy = to_source(r, h, src.height);
        for (std::uint32_t c = margin; c < w - margin; ++c) {
            const double ref = std::clamp(scene.luma(to_source(c, w, src.width), sy, k), 0.0, 255.0);
            const double d   = std::to_integer<int>(y[r * stride + c]) - std::round(ref);
            sad += std::abs(d);
            sse += d * d;
        }
    }
    return quality(sad, sse, static_cast<double>(w - 2 * margin) * (h - 2 * margin));
}

} // namespace axera::integration
