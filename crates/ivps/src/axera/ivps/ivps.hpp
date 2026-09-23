#pragma once

#include <axera/frame/frame.hpp>
#include <axera/ivps/types.hpp>
#include <axera/sys/cmm.hpp>
#include <axera/sys/sys.hpp>

#include <cstddef>
#include <cstdint>
#include <expected>
#include <memory>
#include <optional>
#include <span>
#include <string>

namespace axera::ivps {

/// Busy share of each IVPS engine, in percent (`AX_IVPS_DUTY_CYCLE_ATTR_T`).
struct DutyCycle {
    std::uint64_t tdp0;
    std::uint64_t tdp1;
    std::uint64_t gdc;
    std::uint64_t vpp;
    std::uint64_t vgp;
    std::uint64_t vdsp0;
    std::uint64_t vdsp1;
};

/// One-shot geometric correction on GDC (`AX_IVPS_Dewarp`). The output
/// geometry is `dst`'s; the source may be cropped first.
struct Dewarp {
    std::optional<Rect> crop                     = std::nullopt;
    std::optional<PerspectiveMatrix> perspective = std::nullopt;
};

enum class Fill : std::uint8_t { outline, solid };

/// Corner-only rectangles: `horizontal x vertical` strokes at each corner.
struct Corners {
    std::uint32_t horizontal;
    std::uint32_t vertical;
};

enum class Coordinates : std::uint8_t { absolute, ratio };

/// Stroke for CPU drawing (`AX_IVPS_GDI_ATTR_T`).
struct Pen {
    std::uint16_t thickness;
    std::uint16_t alpha;
    Rgb color;
    Fill fill               = Fill::outline;
    Coordinates coordinates        = Coordinates::absolute;
    std::optional<Corners> corners = std::nullopt;
};

class TdpEngine;
class VppEngine;
class VgpEngine;

/// The IVPS module (`AX_IVPS_Init` / `Deinit`). A shared handle; every
/// engine, group and region keeps it alive.
class Ivps {
public:
    [[nodiscard]] static std::expected<Ivps, std::string> acquire(const Sys& sys);

    Ivps(const Ivps&)            = default;
    Ivps& operator=(const Ivps&) = default;
    ~Ivps()                      = default;

    [[nodiscard]] const Sys& sys() const noexcept { return sys_; }

    [[nodiscard]] TdpEngine tdp() const noexcept;
    [[nodiscard]] VppEngine vpp() const noexcept;
    [[nodiscard]] VgpEngine vgp() const noexcept;

    [[nodiscard]] std::expected<void, std::string> dewarp(const Frame& src, Frame& dst, const Dewarp& how) const;

    /// CPU drawing into `canvas` (`AX_IVPS_DrawLine`/`DrawPolygon`/`DrawRect`).
    [[nodiscard]] std::expected<void, std::string>
        draw_line(Frame& canvas, const Pen& pen, std::span<const Point> points) const;
    [[nodiscard]] std::expected<void, std::string>
        draw_polygon(Frame& canvas, const Pen& pen, std::span<const Point> points) const;
    [[nodiscard]] std::expected<void, std::string> draw_rect(Frame& canvas, const Pen& pen, Rect rect) const;

    [[nodiscard]] std::expected<DutyCycle, std::string> duty_cycle() const;

    /// Close every channel fd handed out by `Channel::fd` (`AX_IVPS_CloseAllFd`).
    [[nodiscard]] std::expected<void, std::string> close_all_fds() const;

private:
    Ivps(const Sys& sys, std::shared_ptr<const void> use) noexcept : sys_{sys}, use_{std::move(use)} {}

    Sys sys_;
    std::shared_ptr<const void> use_;
};

/// The two-dimensional pixel engine (`AX_IVPS_*Tdp`).
class TdpEngine {
public:
    /// Physical copy of `src` into the start of `dst`, which must be at least
    /// as large. TDP copies whole 64 KiB units only (`copy_unit`, measured on
    /// AX650); other sizes are refused before reaching the SDK.
    static constexpr std::size_t copy_unit = std::size_t{64} << 10U;

    template <Caching A, Caching B>
    [[nodiscard]] std::expected<void, std::string> copy(const CmmBuffer<A>& src, const CmmBuffer<B>& dst) const {
        return copy_physical(src.phys(), dst.phys(), src.size(), dst.size());
    }
    [[nodiscard]] std::expected<void, std::string>
        flip_rotate(const Frame& src, Flip flip, Rotation rotation, Frame& dst) const;
    [[nodiscard]] std::expected<void, std::string> csc(const Frame& src, Frame& dst) const;
    /// Resize `src` (cropped by its `meta().crop`, if any) into `dst`.
    [[nodiscard]] std::expected<void, std::string>
        crop_resize(const Frame& src, Frame& dst, const AspectRatio& aspect) const;
    /// One output per box; `boxes.size() == dsts.size()`.
    [[nodiscard]] std::expected<void, std::string> crop_resize(
        const Frame& src, std::span<const Rect> boxes, std::span<Frame> dsts, const AspectRatio& aspect) const;
    [[nodiscard]] std::expected<void, std::string>
        alpha_blend(const Frame& src, const Frame& overlay, Point at, std::uint8_t alpha, Frame& dst) const;
    [[nodiscard]] std::expected<void, std::string>
        alpha_blend(const Frame& src, const Overlay& overlay, Frame& dst) const;
    [[nodiscard]] std::expected<void, std::string> draw_osd(Frame& frame, std::span<const OsdBitmap> bitmaps) const;
    [[nodiscard]] std::expected<void, std::string> draw_mosaic(Frame& frame, std::span<const Mosaic> areas) const;

private:
    friend class Ivps;
    explicit TdpEngine(const Ivps& ivps) noexcept : ivps_{ivps} {}

    [[nodiscard]] std::expected<void, std::string>
        copy_physical(PhysAddr src, PhysAddr dst, std::size_t src_size, std::size_t dst_size) const;

    Ivps ivps_;
};

/// The video post-processor (`AX_IVPS_*Vpp`). No `copy`: `AX_IVPS_CmmCopyVpp`
/// rejects every size and alignment tried on AX650 (ILLEGAL_PARAM); use TDP.
class VppEngine {
public:
    [[nodiscard]] std::expected<void, std::string> csc(const Frame& src, Frame& dst) const;
    [[nodiscard]] std::expected<void, std::string>
        crop_resize(const Frame& src, Frame& dst, const AspectRatio& aspect) const;
    [[nodiscard]] std::expected<void, std::string> crop_resize(
        const Frame& src, std::span<const Rect> boxes, std::span<Frame> dsts, const AspectRatio& aspect) const;
    /// The whole `src` into every `dsts[i]`, each at its own size (`CropResizeV3Vpp`).
    [[nodiscard]] std::expected<void, std::string>
        resize_into(const Frame& src, std::span<Frame> dsts, const AspectRatio& aspect) const;
    [[nodiscard]] std::expected<void, std::string> draw_mosaic(Frame& frame, std::span<const Mosaic> areas) const;
    [[nodiscard]] std::expected<void, std::string>
        set_scale_coefficients(ScaleRange range, const ScaleCoefLevels& levels) const;
    [[nodiscard]] std::expected<ScaleCoefLevels, std::string> scale_coefficients(ScaleRange range) const;

private:
    friend class Ivps;
    explicit VppEngine(const Ivps& ivps) noexcept : ivps_{ivps} {}

    Ivps ivps_;
};

/// The video graphics processor (`AX_IVPS_*Vgp`). No `copy`, as for VPP.
class VgpEngine {
public:
    [[nodiscard]] std::expected<void, std::string> csc(const Frame& src, Frame& dst) const;
    [[nodiscard]] std::expected<void, std::string>
        crop_resize(const Frame& src, Frame& dst, const AspectRatio& aspect) const;
    [[nodiscard]] std::expected<void, std::string> crop_resize(
        const Frame& src, std::span<const Rect> boxes, std::span<Frame> dsts, const AspectRatio& aspect) const;
    /// With explicit scale steps (`CropResizeV4Vgp`).
    [[nodiscard]] std::expected<void, std::string>
        crop_resize(const Frame& src, Frame& dst, const AspectRatio& aspect, ScaleStep step) const;
    [[nodiscard]] std::expected<void, std::string>
        alpha_blend(const Frame& src, const Frame& overlay, Point at, std::uint8_t alpha, Frame& dst) const;
    /// With per-pixel alpha from `lut` (`AlphaBlendingV2Vgp`).
    [[nodiscard]] std::expected<void, std::string>
        alpha_blend(const Frame& src, const Frame& overlay, Point at, const AlphaLut& lut, Frame& dst) const;
    [[nodiscard]] std::expected<void, std::string>
        alpha_blend(const Frame& src, const Overlay& overlay, Frame& dst) const;
    // No `draw_osd` / `draw_mosaic`: after any VGP alpha blend (V1, V2, V3),
    // `AX_IVPS_DrawOsdVgp` and `AX_IVPS_DrawMosaicVgp` block ~10 s and fail
    // BUF_EMPTY until some other VGP operation (csc, resize) runs, in any
    // process (measured on AX650). Draw on TDP (OSD, mosaic) or VPP (mosaic).
    [[nodiscard]] std::expected<void, std::string>
        set_scale_coefficients(ScaleRange range, const ScaleCoefLevels& levels) const;
    [[nodiscard]] std::expected<ScaleCoefLevels, std::string> scale_coefficients(ScaleRange range) const;

private:
    friend class Ivps;
    explicit VgpEngine(const Ivps& ivps) noexcept : ivps_{ivps} {}

    Ivps ivps_;
};

} // namespace axera::ivps
