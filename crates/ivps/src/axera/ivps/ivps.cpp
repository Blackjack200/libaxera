#include <axera/frame/format.hpp>
#include <axera/frame/frame.hpp>
#include <axera/frame/sdk.hpp>
#include <axera/ivps/gdc.hpp>
#include <axera/ivps/group.hpp>
#include <axera/ivps/ivps.hpp>
#include <axera/ivps/types.hpp>
#include <axera/sys/module.hpp>
#include <axera/sys/module_init.hpp>
#include <axera/sys/status.hpp>
#include <axera/sys/sys.hpp>
#include <axera/sys/timeout.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <format>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <ax_ivps_api.h>

namespace axera::ivps {

namespace {

// --- Enum correspondences ---------------------------------------------------------

static_assert(static_cast<int>(Rotation::deg270) == AX_IVPS_ROTATION_270);
static_assert(static_cast<int>(Flip::flip_and_mirror) == AX_IVPS_CHN_FLIP_AND_MIRROR);
static_assert(static_cast<int>(MosaicBlock::px64) == AX_IVPS_MOSAIC_BLK_SIZE_64);
static_assert(static_cast<int>(ScaleRange::above_1) == AX_IVPS_SCALE_RANGE_8);
static_assert(static_cast<int>(CoefLevel::level6) == AX_IVPS_COEF_LEVEL_6);
static_assert(static_cast<int>(FilterEngine::dsp) == AX_IVPS_ENGINE_DSP);
static_assert(static_cast<int>(ScaleMode::down) == AX_IVPS_SCALE_DOWN);
static_assert(static_cast<int>(VdspCore::balanced) == AX_VDSP_MODE_AUTO);
static_assert(static_cast<int>(FisheyeMount::wall) == AX_IVPS_FISHEYE_MOUNT_MODE_WALL);
static_assert(static_cast<int>(FisheyeView::bypass) == AX_IVPS_FISHEYE_VIEW_MODE_BYPASS);

[[nodiscard]] constexpr AX_BOOL ax_bool(bool b) noexcept { return b ? AX_TRUE : AX_FALSE; }

/// The error of the first failed result, in argument order.
template <typename... Results>
[[nodiscard]] std::optional<std::string> first_error(const Results&... results) {
    std::optional<std::string> error;
    ((error || results ? void() : void(error = results.error())), ...);
    return error;
}

// SDK strides are bytes; libaxera's are pixels (see frame/sdk.cpp). These
// convert the first plane's stride of `format`, as the IVPS attribute
// structs carry it; formats without a documented layout pass through.
[[nodiscard]] AX_U32 stride_to_sdk(PixelFormat format, std::uint32_t pixels) noexcept {
    const auto planes = planes_of(format);
    if (!planes || planes->empty()) {
        return pixels;
    }
    return static_cast<AX_U32>(std::uint64_t{pixels} * (*planes)[0].bits_per_pixel / 8U);
}

[[nodiscard]] std::uint32_t stride_from_sdk(PixelFormat format, AX_U32 bytes) noexcept {
    const auto planes = planes_of(format);
    if (!planes || planes->empty() || (*planes)[0].bits_per_pixel == 0) {
        return bytes;
    }
    return static_cast<std::uint32_t>(std::uint64_t{bytes} * 8U / (*planes)[0].bits_per_pixel);
}

[[nodiscard]] bool empty_or_timeout(AX_S32 status) noexcept {
    const auto error = static_cast<std::uint32_t>(status) & 0xFFU;
    return error == AX_ERR_TIMED_OUT || error == AX_ERR_BUF_EMPTY || error == AX_ERR_QUEUE_EMPTY;
}

[[nodiscard]] bool full_or_timeout(AX_S32 status) noexcept {
    const auto error = static_cast<std::uint32_t>(status) & 0xFFU;
    return error == AX_ERR_TIMED_OUT || error == AX_ERR_BUF_FULL || error == AX_ERR_QUEUE_FULL;
}

// --- Geometry --------------------------------------------------------------------

[[nodiscard]] AX_IVPS_RECT_T to_sdk(Rect r) noexcept { return {r.x, r.y, r.width, r.height}; }
[[nodiscard]] Rect from_sdk(const AX_IVPS_RECT_T& r) noexcept { return {r.nX, r.nY, r.nW, r.nH}; }
[[nodiscard]] AX_IVPS_POINT_T to_sdk(Point p) noexcept { return {p.x, p.y}; }
[[nodiscard]] AX_POINT_T to_sdk_point(Point p) noexcept { return {p.x, p.y}; }

[[nodiscard]] AX_IVPS_ASPECT_RATIO_T to_sdk(const AspectRatio& a) noexcept {
    AX_IVPS_ASPECT_RATIO_T out{}; // nBgColor stays 0: no engine paints it
    switch (a.mode()) {
    case AspectRatio::Mode::stretch: out.eMode = AX_IVPS_ASPECT_RATIO_STRETCH; break;
    case AspectRatio::Mode::fit:
        out.eMode = AX_IVPS_ASPECT_RATIO_AUTO;
        out.eAligns[0] = static_cast<AX_IVPS_ASPECT_RATIO_ALIGN_E>(std::to_underlying(a.horizontal()));
        out.eAligns[1] = static_cast<AX_IVPS_ASPECT_RATIO_ALIGN_E>(std::to_underlying(a.vertical()));
        break;
    case AspectRatio::Mode::manual:
        out.eMode = AX_IVPS_ASPECT_RATIO_MANUAL;
        out.tRect = to_sdk(a.area());
        break;
    }
    return out;
}

[[nodiscard]] std::expected<AspectRatio, std::string> from_sdk(const AX_IVPS_ASPECT_RATIO_T& a) {
    switch (a.eMode) {
    case AX_IVPS_ASPECT_RATIO_STRETCH: return AspectRatio::stretch();
    case AX_IVPS_ASPECT_RATIO_AUTO: {
        const auto h = static_cast<std::uint8_t>(a.eAligns[0]);
        const auto v = static_cast<std::uint8_t>(a.eAligns[1]);
        if (h > 2 || v > 2) {
            break;
        }
        return AspectRatio::fit(HorizontalAlign{h}, VerticalAlign{v});
    }
    case AX_IVPS_ASPECT_RATIO_MANUAL: return AspectRatio::manual(from_sdk(a.tRect));
    case AX_IVPS_ASPECT_RATIO_BUTT: break;
    }
    return std::unexpected(std::string{"SDK reported an unknown aspect-ratio setting"});
}

[[nodiscard]] AX_IVPS_RGN_MOSAIC_T to_sdk(const Mosaic& m) noexcept {
    return {to_sdk(m.area), static_cast<AX_IVPS_MOSAIC_BLK_SIZE_E>(std::to_underlying(m.block))};
}

[[nodiscard]] AX_BITCOLOR_T to_sdk(const BitmapColors& c) noexcept {
    AX_BITCOLOR_T out{};
    out.nColor = std::to_underlying(c.color);
    if (c.inversion) {
        out.bColorInvEn  = AX_TRUE;
        out.nColorInv    = std::to_underlying(c.inversion->color);
        out.nColorInvThr = std::to_underlying(c.inversion->threshold);
    }
    return out;
}

[[nodiscard]] AX_COLORKEY_T to_sdk(const std::optional<ColorKey>& k) noexcept {
    AX_COLORKEY_T out{};
    if (k) {
        out.u16Enable  = 1;
        out.u16Inv     = k->transparent == ColorKey::Range::outside ? 1U : 0U;
        out.u32KeyLow  = std::to_underlying(k->low);
        out.u32KeyHigh = std::to_underlying(k->high);
    }
    return out;
}

[[nodiscard]] AX_OSD_BMP_ATTR_T to_sdk(const OsdBitmap& b) noexcept {
    AX_OSD_BMP_ATTR_T out{};
    out.u16Alpha      = b.alpha();
    out.enRgbFormat   = sdk::to_sdk(b.format());
    // The SDK reads, never writes, the bitmap; its field is just not const.
    out.pBitmap       = const_cast<AX_U8*>(reinterpret_cast<const AX_U8*>(b.pixels().data()));
    out.u64PhyAddr    = std::to_underlying(b.phys());
    out.u32BmpWidth   = b.width();
    out.u32BmpHeight  = b.height();
    out.u32DstXoffset = static_cast<AX_U32>(std::max<std::int16_t>(b.at().x, 0));
    out.u32DstYoffset = static_cast<AX_U32>(std::max<std::int16_t>(b.at().y, 0));
    if (b.colors()) {
        const AX_BITCOLOR_T c = to_sdk(*b.colors());
        out.u32Color          = c.nColor;
        out.bColorInv         = c.bColorInvEn;
        out.u32ColorInv       = c.nColorInv;
        out.u32ColorInvThr    = c.nColorInvThr;
    }
    return out;
}

[[nodiscard]] std::expected<AX_OVERLAY_T, std::string> to_sdk(const Overlay& o) {
    const Frame& image = o.image;
    if (image.planes().empty() || image.width() > UINT16_MAX || image.height() > UINT16_MAX) {
        return std::unexpected(std::string{"overlay image unusable (no planes or larger than 65535)"});
    }
    const auto planes = planes_of(image.format());
    if (!planes || planes->empty()) {
        return std::unexpected(std::format("overlay format {} has no documented layout", to_string(image.format())));
    }
    AX_OVERLAY_T out{};
    out.bEnable        = AX_TRUE;
    out.nWidth         = static_cast<AX_U16>(image.width());
    out.nHeight        = static_cast<AX_U16>(image.height());
    // In bytes, like every SDK stride (measured on AX650: a pixel stride makes
    // V3 blending read RGB888 rows 3x too short); see frame/sdk.cpp.
    out.nStride        = image.planes()[0].stride * (*planes)[0].bits_per_pixel / 8U;
    out.eFormat        = sdk::to_sdk(image.format());
    out.u64PhyAddr[0]  = std::to_underlying(image.planes()[0].phys);
    if (image.planes().size() > 1) {
        out.u64PhyAddr[1] = std::to_underlying(image.planes()[1].phys);
    }
    out.stCompressInfo.enCompressMode   = static_cast<AX_COMPRESS_MODE_E>(image.meta().compression.mode());
    out.stCompressInfo.u32CompressLevel = image.meta().compression.level();
    out.nAlpha    = o.alpha;
    out.tOffset   = to_sdk_point(o.at);
    out.tColorKey = to_sdk(o.color_key);
    if (o.bitmap) {
        out.tBitColor = to_sdk(*o.bitmap);
    }
    return out;
}

/// `value` inside `[lo, hi]`, in the header comment's units. Nothing else
/// checks these: out-of-range fields used to reach the driver unchanged
/// (measured: a negative LDC v2 focus wrapped to a huge AX_U32 silently).
[[nodiscard]] std::expected<void, std::string>
    ranged(std::string_view what, std::int64_t value, std::int64_t lo, std::int64_t hi) {
    if (value < lo || value > hi) {
        return std::unexpected(std::format("{} = {} is outside [{}, {}]", what, value, lo, hi));
    }
    return {};
}

[[nodiscard]] std::expected<AX_IVPS_LDC_ATTR_T, std::string> to_sdk(const LdcAttr& l) {
    const std::int16_t xy_ratio = l.keep_aspect ? l.keep_aspect->ratio : std::int16_t{0};
    if (auto ok = ranged("LDC field-of-view ratio", xy_ratio, 0, 100); !ok) {
        return std::unexpected(std::move(ok).error());
    }
    if (auto ok = ranged("LDC horizontal field-of-view ratio", l.per_axis.x_ratio, 0, 100); !ok) {
        return std::unexpected(std::move(ok).error());
    }
    if (auto ok = ranged("LDC vertical field-of-view ratio", l.per_axis.y_ratio, 0, 100); !ok) {
        return std::unexpected(std::move(ok).error());
    }
    if (auto ok = ranged("LDC center x offset", l.center_x_offset, -511, 511); !ok) {
        return std::unexpected(std::move(ok).error());
    }
    if (auto ok = ranged("LDC center y offset", l.center_y_offset, -511, 511); !ok) {
        return std::unexpected(std::move(ok).error());
    }
    if (auto ok = ranged("LDC distortion ratio", l.distortion_ratio, -10000, 10000); !ok) {
        return std::unexpected(std::move(ok).error());
    }
    if (auto ok = ranged("LDC spread coefficient", l.spread_coefficient, -18, 18); !ok) {
        return std::unexpected(std::move(ok).error());
    }
    AX_IVPS_LDC_ATTR_T out{};
    out.bAspect          = ax_bool(l.keep_aspect.has_value());
    out.nXYRatio         = xy_ratio;
    out.nXRatio          = l.per_axis.x_ratio;
    out.nYRatio          = l.per_axis.y_ratio;
    out.nCenterXOffset   = l.center_x_offset;
    out.nCenterYOffset   = l.center_y_offset;
    out.nDistortionRatio = l.distortion_ratio;
    out.nSpreadCoef      = l.spread_coefficient;
    return out;
}

[[nodiscard]] LdcAttr from_sdk(const AX_IVPS_LDC_ATTR_T& l) noexcept {
    LdcAttr out{};
    if (l.bAspect == AX_TRUE) {
        out.keep_aspect = LdcAttr::KeepAspect{l.nXYRatio};
    }
    out.per_axis           = {l.nXRatio, l.nYRatio};
    out.center_x_offset    = l.nCenterXOffset;
    out.center_y_offset    = l.nCenterYOffset;
    out.distortion_ratio   = l.nDistortionRatio;
    out.spread_coefficient = l.nSpreadCoef;
    return out;
}

// Real-valued parameters meet the SDK's fixed point here, and only here.
// Matches ive.cpp's fixed_as: checked, not merely cast, so an out-of-range or
// non-finite value is refused instead of silently wrapping (measured: casting
// straight to AX_U32 wrapped a negative LDC v2 focus to a huge value).
template <typename T>
[[nodiscard]] std::expected<T, std::string>
    fixed_as(std::string_view what, double value, double scale, std::int64_t lo, std::int64_t hi) {
    if (!std::isfinite(value)) {
        return std::unexpected(std::format("{} is not finite", what));
    }
    const std::int64_t q = std::llround(value * scale);
    if (q < lo || q > hi) {
        return std::unexpected(std::format(
            "{} = {} is outside [{}, {}]", what, value, static_cast<double>(lo) / scale, static_cast<double>(hi) / scale));
    }
    return static_cast<T>(q);
}

[[nodiscard]] std::expected<AX_IVPS_LDC_V2_ATTR_T, std::string> to_sdk(const LdcV2Attr& l) {
    // nXFocus/nYFocus/nXCenter/nYCenter are AX_U32: negative values would
    // otherwise wrap silently on the static_cast below.
    const auto x_focus = fixed_as<AX_U32>("LDC v2 x focus", l.focus_x, 1e2, 0, std::numeric_limits<AX_U32>::max());
    const auto y_focus = fixed_as<AX_U32>("LDC v2 y focus", l.focus_y, 1e2, 0, std::numeric_limits<AX_U32>::max());
    const auto x_center = fixed_as<AX_U32>("LDC v2 x center", l.center_x, 1e2, 0, std::numeric_limits<AX_U32>::max());
    const auto y_center = fixed_as<AX_U32>("LDC v2 y center", l.center_y, 1e2, 0, std::numeric_limits<AX_U32>::max());
    if (auto err = first_error(x_focus, y_focus, x_center, y_center)) {
        return std::unexpected(*std::move(err));
    }
    AX_IVPS_LDC_V2_ATTR_T out{};
    out.nXFocus  = *x_focus;
    out.nYFocus  = *y_focus;
    out.nXCenter = *x_center;
    out.nYCenter = *y_center;
    const std::span coefficients{out.nDistortionCoeff};
    for (std::size_t i = 0; i < l.distortion.size(); ++i) {
        // nDistortionCoeff is AX_S64: any finite value fits after *1e6.
        const auto c = fixed_as<AX_S64>(
            "LDC v2 distortion coefficient", l.distortion[i], 1e6, std::numeric_limits<AX_S64>::min(),
            std::numeric_limits<AX_S64>::max());
        if (!c) {
            return std::unexpected(c.error());
        }
        coefficients[i] = *c;
    }
    return out;
}

[[nodiscard]] std::expected<AX_IVPS_PERSPECTIVE_ATTR_T, std::string> to_sdk(const PerspectiveMatrix& m) {
    AX_IVPS_PERSPECTIVE_ATTR_T out{};
    const std::span matrix{out.nMatrix};
    for (std::size_t i = 0; i < m.size(); ++i) {
        const auto c = fixed_as<AX_S64>(
            "perspective matrix element", m[i], 1e6, std::numeric_limits<AX_S64>::min(), std::numeric_limits<AX_S64>::max());
        if (!c) {
            return std::unexpected(c.error());
        }
        matrix[i] = *c;
    }
    // "m(2,2) is not 0" (SDK header note): with it 0 the transform has no
    // well-defined inverse, and [0,0,1] in the last row is what makes it
    // affine rather than a general perspective transform.
    if (matrix[8] == 0) {
        return std::unexpected(std::string{"perspective matrix element [2][2] must not be 0"});
    }
    return out;
}

[[nodiscard]] AX_IVPS_FISHEYE_RGN_ATTR_T to_sdk(const FisheyeRegion& r) noexcept {
    AX_IVPS_FISHEYE_RGN_ATTR_T out{};
    out.eViewMode  = static_cast<AX_IVPS_FISHEYE_VIEW_MODE_E>(std::to_underlying(r.view));
    out.nInRadius  = r.inner_radius;
    out.nOutRadius = r.outer_radius;
    out.nPan       = r.pan;
    out.nTilt      = r.tilt;
    out.nCenterX   = r.center_x;
    out.nCenterY   = r.center_y;
    out.nHorZoom   = r.horizontal_zoom;
    out.nVerZoom   = r.vertical_zoom;
    out.tOutRect   = to_sdk(r.output);
    return out;
}

[[nodiscard]] std::expected<AX_IVPS_FISHEYE_ATTR_T, std::string> to_sdk(const FisheyeAttr& f) {
    AX_IVPS_FISHEYE_ATTR_T out{};
    const std::span regions{out.tFisheyeRgnAttr};
    if (f.regions.empty() || f.regions.size() > regions.size()) {
        return std::unexpected(std::format("fisheye needs 1..{} regions, got {}", regions.size(), f.regions.size()));
    }
    if (f.update_only && *f.update_only >= f.regions.size()) {
        return std::unexpected(std::format("fisheye update index {} of {} regions", *f.update_only, f.regions.size()));
    }
    if (auto err = first_error(
            ranged("fisheye horizontal offset", f.horizontal_offset, -511, 511),
            ranged("fisheye vertical offset", f.vertical_offset, -511, 511),
            ranged("fisheye trapezoid coefficient", f.trapezoid, 0, 32),
            ranged("fisheye fan strength", f.fan_strength, -760, 760))) {
        return std::unexpected(*std::move(err));
    }
    out.bBgColor       = ax_bool(f.background.has_value());
    out.nBgColor       = f.background ? std::to_underlying(*f.background) : 0U;
    out.nHorOffset     = f.horizontal_offset;
    out.nVerOffset     = f.vertical_offset;
    out.nTrapezoidCoef = f.trapezoid;
    out.nFanStrength   = f.fan_strength;
    out.eMountMode     = static_cast<AX_IVPS_FISHEYE_MOUNT_MODE_E>(std::to_underlying(f.mount));
    out.nRgnNum        = static_cast<AX_U8>(f.regions.size());
    out.bRgnUpdate     = ax_bool(f.update_only.has_value());
    out.nRgnUpdateIdx  = f.update_only.value_or(0);
    out.bRoiXY         = ax_bool(f.coordinates == FisheyeCoordinates::planar);
    for (std::size_t i = 0; i < f.regions.size(); ++i) {
        regions[i] = to_sdk(f.regions[i]);
    }
    return out;
}

// --- Shared call shapes -------------------------------------------------------------

using CropResizeFn = AX_S32 (*)(const AX_VIDEO_FRAME_T*, AX_VIDEO_FRAME_T*, const AX_IVPS_ASPECT_RATIO_T*);
using CscFn        = AX_S32 (*)(const AX_VIDEO_FRAME_T*, AX_VIDEO_FRAME_T*);
using CopyFn       = AX_S32 (*)(AX_U64, AX_U64, AX_U64);
using BoxesFn      = AX_S32 (*)(const AX_VIDEO_FRAME_T*, const AX_IVPS_RECT_T[], AX_U32, AX_VIDEO_FRAME_T*[],
                           const AX_IVPS_ASPECT_RATIO_T*);
using MosaicFn     = AX_S32 (*)(const AX_VIDEO_FRAME_T*, AX_IVPS_RGN_MOSAIC_T[], AX_U32);
using OsdFn        = AX_S32 (*)(const AX_VIDEO_FRAME_T*, const AX_OSD_BMP_ATTR_T[], AX_U32);
using BlendFn      = AX_S32 (*)(const AX_VIDEO_FRAME_T*, const AX_VIDEO_FRAME_T*, const AX_IVPS_POINT_T, AX_U8,
                           AX_VIDEO_FRAME_T*);
using OverlayFn    = AX_S32 (*)(const AX_VIDEO_FRAME_T*, const AX_OVERLAY_T*, AX_VIDEO_FRAME_T*);
using SetCoefFn    = AX_S32 (*)(const AX_IVPS_SCALE_RANGE_T*, const AX_IVPS_SCALE_COEF_LEVEL_T*);
using GetCoefFn    = AX_S32 (*)(const AX_IVPS_SCALE_RANGE_T*, AX_IVPS_SCALE_COEF_LEVEL_T*);

/// A frame a one-shot engine call reads. Those calls do not decompress: a
/// lossy-compressed VDEC frame came out of TDP, VPP and VGP crop-resize as
/// garbage (8.5-9 dB PSNR) with success returned, where a linked group
/// decompresses the same frame (measured on AX650). So compressed input is
/// refused before the SDK sees it.
[[nodiscard]] std::expected<AX_VIDEO_FRAME_T, std::string> source_of(std::string_view call, const Frame& f) {
    if (f.meta().compression != Compression::none()) {
        return std::unexpected(std::format(
            "{} cannot read a compressed frame (one-shot engines do not decompress); send it through a group",
            call));
    }
    return sdk::to_sdk(f);
}

[[nodiscard]] std::expected<void, std::string> copy_with(
    std::string_view call, CopyFn fn, PhysAddr src, PhysAddr dst, std::size_t src_size, std::size_t dst_size) {
    if (dst_size < src_size) {
        return std::unexpected(std::format("{}: {} B into {} B", call, src_size, dst_size));
    }
    return check_status(call, fn(std::to_underlying(src), std::to_underlying(dst), src_size));
}

[[nodiscard]] std::expected<void, std::string>
    csc_with(std::string_view call, CscFn fn, const Frame& src, Frame& dst) {
    const auto s = source_of(call, src);
    if (!s) {
        return std::unexpected(s.error());
    }
    AX_VIDEO_FRAME_T d = sdk::to_sdk(dst);
    return check_status(call, fn(&*s, &d));
}

[[nodiscard]] std::expected<void, std::string> crop_resize_with(
    std::string_view call, CropResizeFn fn, const Frame& src, Frame& dst, const AspectRatio& aspect) {
    const auto s = source_of(call, src);
    if (!s) {
        return std::unexpected(s.error());
    }
    AX_VIDEO_FRAME_T d              = sdk::to_sdk(dst);
    const AX_IVPS_ASPECT_RATIO_T ar = to_sdk(aspect);
    return check_status(call, fn(&*s, &d, &ar));
}

[[nodiscard]] std::expected<void, std::string> boxes_with(
    std::string_view call, BoxesFn fn, const Frame& src, std::span<const Rect> boxes, std::span<Frame> dsts,
    const AspectRatio& aspect) {
    if (boxes.size() != dsts.size() || boxes.empty()) {
        return std::unexpected(std::format("{}: {} boxes for {} outputs", call, boxes.size(), dsts.size()));
    }
    const auto s = source_of(call, src);
    if (!s) {
        return std::unexpected(s.error());
    }
    std::vector<AX_IVPS_RECT_T> rects;
    std::vector<AX_VIDEO_FRAME_T> outs;
    std::vector<AX_VIDEO_FRAME_T*> out_ptrs;
    rects.reserve(boxes.size());
    outs.reserve(dsts.size());
    out_ptrs.reserve(dsts.size());
    for (const Rect& r : boxes) {
        rects.push_back(to_sdk(r));
    }
    for (const Frame& d : dsts) {
        outs.push_back(sdk::to_sdk(d));
    }
    for (AX_VIDEO_FRAME_T& o : outs) {
        out_ptrs.push_back(&o);
    }
    const AX_IVPS_ASPECT_RATIO_T ar = to_sdk(aspect);
    return check_status(call, fn(&*s, rects.data(), static_cast<AX_U32>(rects.size()), out_ptrs.data(), &ar));
}

[[nodiscard]] std::expected<void, std::string>
    mosaic_with(std::string_view call, MosaicFn fn, const Frame& frame, std::span<const Mosaic> areas) {
    const auto f = source_of(call, frame); // read and written in place
    if (!f) {
        return std::unexpected(f.error());
    }
    std::vector<AX_IVPS_RGN_MOSAIC_T> m;
    m.reserve(areas.size());
    for (const Mosaic& a : areas) {
        m.push_back(to_sdk(a));
    }
    return check_status(call, fn(&*f, m.data(), static_cast<AX_U32>(m.size())));
}

[[nodiscard]] std::expected<void, std::string>
    osd_with(std::string_view call, OsdFn fn, const Frame& frame, std::span<const OsdBitmap> bitmaps) {
    const auto f = source_of(call, frame); // read and written in place
    if (!f) {
        return std::unexpected(f.error());
    }
    std::vector<AX_OSD_BMP_ATTR_T> b;
    b.reserve(bitmaps.size());
    for (const OsdBitmap& o : bitmaps) {
        b.push_back(to_sdk(o));
    }
    return check_status(call, fn(&*f, b.data(), static_cast<AX_U32>(b.size())));
}

[[nodiscard]] std::expected<void, std::string> blend_with(
    std::string_view call, BlendFn fn, const Frame& src, const Frame& overlay, Point at, std::uint8_t alpha,
    Frame& dst) {
    const auto s = source_of(call, src);
    const auto o = source_of(call, overlay);
    if (!s || !o) {
        return std::unexpected(!s ? s.error() : o.error());
    }
    AX_VIDEO_FRAME_T d = sdk::to_sdk(dst);
    return check_status(call, fn(&*s, &*o, to_sdk(at), alpha, &d));
}

[[nodiscard]] std::expected<void, std::string>
    overlay_with(std::string_view call, OverlayFn fn, const Frame& src, const Overlay& overlay, Frame& dst) {
    const auto checked = source_of(call, overlay.image);
    if (!checked) {
        return std::unexpected(checked.error());
    }
    const auto o = to_sdk(overlay);
    if (!o) {
        return std::unexpected(o.error());
    }
    const auto s = source_of(call, src);
    if (!s) {
        return std::unexpected(s.error());
    }
    AX_VIDEO_FRAME_T d = sdk::to_sdk(dst);
    return check_status(call, fn(&*s, &*o, &d));
}

[[nodiscard]] std::expected<void, std::string>
    set_coef_with(std::string_view call, SetCoefFn fn, ScaleRange range, const ScaleCoefLevels& levels) {
    const AX_IVPS_SCALE_RANGE_T r{static_cast<AX_IVPS_SCALE_RANGE_TYPE_E>(std::to_underlying(range)),
                                  AX_IVPS_SCALE_RANGE_0};
    const AX_IVPS_SCALE_COEF_LEVEL_T l{
        static_cast<AX_IVPS_COEF_LEVEL_E>(std::to_underlying(levels.horizontal_luma)),
        static_cast<AX_IVPS_COEF_LEVEL_E>(std::to_underlying(levels.horizontal_chroma)),
        static_cast<AX_IVPS_COEF_LEVEL_E>(std::to_underlying(levels.vertical_luma)),
        static_cast<AX_IVPS_COEF_LEVEL_E>(std::to_underlying(levels.vertical_chroma)),
    };
    return check_status(call, fn(&r, &l));
}

[[nodiscard]] std::expected<ScaleCoefLevels, std::string>
    get_coef_with(std::string_view call, GetCoefFn fn, ScaleRange range) {
    const AX_IVPS_SCALE_RANGE_T r{static_cast<AX_IVPS_SCALE_RANGE_TYPE_E>(std::to_underlying(range)),
                                  AX_IVPS_SCALE_RANGE_0};
    AX_IVPS_SCALE_COEF_LEVEL_T l{};
    if (auto ok = check_status(call, fn(&r, &l)); !ok) {
        return std::unexpected(std::move(ok).error());
    }
    const auto level = [](AX_IVPS_COEF_LEVEL_E e) -> std::optional<CoefLevel> {
        if (e < AX_IVPS_COEF_LEVEL_0 || e >= AX_IVPS_COEF_LEVEL_BUTT) {
            return std::nullopt;
        }
        return static_cast<CoefLevel>(e);
    };
    const auto hl = level(l.eHorLuma);
    const auto hc = level(l.eHorChroma);
    const auto vl = level(l.eVerLuma);
    const auto vc = level(l.eVerChroma);
    if (!hl || !hc || !vl || !vc) {
        return std::unexpected(std::format("{}: unknown coefficient level", call));
    }
    return ScaleCoefLevels{*hl, *hc, *vl, *vc};
}

ModuleRegistry& ivps_registry() noexcept {
    static ModuleRegistry instance;
    return instance;
}

} // namespace

// --- Ivps ------------------------------------------------------------------------

std::expected<Ivps, std::string> Ivps::acquire(const Sys& sys) {
    return acquire_module(
               ivps_registry(), sys, "AX_IVPS_Init", [] { return AX_IVPS_Init(); },
               +[]() -> std::int32_t { return AX_IVPS_Deinit(); }, "AX_IVPS_Deinit")
        .transform([&sys](std::shared_ptr<const void> use) { return Ivps{sys, std::move(use)}; });
}

TdpEngine Ivps::tdp() const noexcept { return TdpEngine{*this}; }
VppEngine Ivps::vpp() const noexcept { return VppEngine{*this}; }
VgpEngine Ivps::vgp() const noexcept { return VgpEngine{*this}; }

std::expected<void, std::string> Ivps::dewarp(const Frame& src, Frame& dst, const Dewarp& how) const {
    AX_IVPS_DEWARP_ATTR_T attr{};
    if (how.crop) {
        attr.bCrop     = AX_TRUE;
        attr.tCropRect = to_sdk(*how.crop);
    }
    attr.nDstWidth  = static_cast<AX_U16>(std::min<std::uint32_t>(dst.width(), UINT16_MAX));
    attr.nDstHeight = static_cast<AX_U16>(std::min<std::uint32_t>(dst.height(), UINT16_MAX));
    attr.nDstStride = dst.planes().empty() ? 0U : stride_to_sdk(dst.format(), dst.planes()[0].stride);
    attr.eImgFormat = sdk::to_sdk(dst.format());

    attr.eDewarpType = AX_IVPS_DEWARP_BYPASS;
    if (how.perspective) {
        const auto m = to_sdk(*how.perspective);
        if (!m) {
            return std::unexpected(m.error());
        }
        attr.eDewarpType      = AX_IVPS_DEWARP_PERSPECTIVE;
        attr.bPerspective     = AX_TRUE;
        attr.tPerspectiveAttr = *m;
    }
    const auto s = source_of("AX_IVPS_Dewarp", src);
    if (!s) {
        return std::unexpected(s.error());
    }
    AX_VIDEO_FRAME_T d = sdk::to_sdk(dst);
    return check_status("AX_IVPS_Dewarp", AX_IVPS_Dewarp(&*s, &d, &attr));
}

namespace {

using DrawFn = AX_S32 (*)(const AX_IVPS_RGN_CANVAS_INFO_T*, AX_IVPS_GDI_ATTR_T, const AX_IVPS_POINT_T[], AX_U32);

[[nodiscard]] AX_IVPS_GDI_ATTR_T to_sdk(const Pen& pen) noexcept {
    AX_IVPS_GDI_ATTR_T out{};
    out.nThick  = pen.thickness;
    out.nAlpha  = pen.alpha;
    out.nColor  = std::to_underlying(pen.color);
    out.bSolid  = ax_bool(pen.fill == Fill::solid);
    out.bAbsCoo = ax_bool(pen.coordinates == Coordinates::absolute);
    if (pen.corners) {
        out.tCornerRect.bEnable    = AX_TRUE;
        out.tCornerRect.nHorLength = pen.corners->horizontal;
        out.tCornerRect.nVerLength = pen.corners->vertical;
    }
    return out;
}

/// The CPU draws through a virtual address: the canvas's first plane, mapped
/// uncached so the strokes reach memory without a flush. Kept alive by the
/// returned buffers for the duration of the draw.
struct Canvas {
    std::vector<UncachedBuffer> planes;
    AX_IVPS_RGN_CANVAS_INFO_T info{};
};

[[nodiscard]] std::expected<Canvas, std::string> canvas_of(const Frame& frame) {
    if (auto readable = source_of("IVPS CPU drawing", frame); !readable) {
        return std::unexpected(std::move(readable).error());
    }
    auto planes = frame.map_planes<Caching::uncached>();
    if (!planes) {
        return std::unexpected(std::move(planes).error());
    }
    if (planes->empty() || frame.width() > UINT16_MAX || frame.height() > UINT16_MAX) {
        return std::unexpected(std::string{"canvas unusable (no planes or larger than 65535)"});
    }
    Canvas canvas{.planes = *std::move(planes), .info = {}};
    canvas.info.nPhyAddr = std::to_underlying(frame.planes()[0].phys);
    canvas.info.pVirAddr = canvas.planes[0].bytes().data();
    // Bytes (measured on AX650: a rect at row 180 of an RGB888 canvas given a
    // pixel stride landed at row 60, of an ARGB8888 one at row 45).
    canvas.info.nStride  = stride_to_sdk(frame.format(), frame.planes()[0].stride);
    canvas.info.nW       = static_cast<AX_U16>(frame.width());
    canvas.info.nH       = static_cast<AX_U16>(frame.height());
    canvas.info.eFormat  = sdk::to_sdk(frame.format());
    if (frame.planes().size() > 1) {
        canvas.info.nUVOffset = static_cast<AX_U32>(
            std::to_underlying(frame.planes()[1].phys) - std::to_underlying(frame.planes()[0].phys));
    }
    return canvas;
}

[[nodiscard]] std::expected<void, std::string>
    draw_with(std::string_view call, DrawFn fn, const Frame& canvas, const Pen& pen, std::span<const Point> points) {
    auto c = canvas_of(canvas);
    if (!c) {
        return std::unexpected(std::move(c).error());
    }
    std::vector<AX_IVPS_POINT_T> pts;
    pts.reserve(points.size());
    for (const Point& p : points) {
        pts.push_back(to_sdk(p));
    }
    return check_status(call, fn(&c->info, to_sdk(pen), pts.data(), static_cast<AX_U32>(pts.size())));
}

} // namespace

std::expected<void, std::string> Ivps::draw_line(Frame& canvas, const Pen& pen, std::span<const Point> points) const {
    return draw_with("AX_IVPS_DrawLine", AX_IVPS_DrawLine, canvas, pen, points);
}

std::expected<void, std::string>
    Ivps::draw_polygon(Frame& canvas, const Pen& pen, std::span<const Point> points) const {
    return draw_with("AX_IVPS_DrawPolygon", AX_IVPS_DrawPolygon, canvas, pen, points);
}

std::expected<void, std::string> Ivps::draw_rect(Frame& canvas, const Pen& pen, Rect rect) const {
    auto c = canvas_of(canvas);
    if (!c) {
        return std::unexpected(std::move(c).error());
    }
    return check_status("AX_IVPS_DrawRect", AX_IVPS_DrawRect(&c->info, to_sdk(pen), to_sdk(rect)));
}

std::expected<DutyCycle, std::string> Ivps::duty_cycle() const {
    AX_IVPS_DUTY_CYCLE_ATTR_T d{};
    return check_status("AX_IVPS_GetEngineDutyCycle", AX_IVPS_GetEngineDutyCycle(&d)).transform([&d] {
        return DutyCycle{d.TDP0_duty_cycle, d.TDP1_duty_cycle, d.GDC_duty_cycle, d.VPP_duty_cycle,
                         d.VGP_duty_cycle,  d.VDSP0_duty_cycle, d.VDSP1_duty_cycle};
    });
}

// --- TDP -------------------------------------------------------------------------

std::expected<void, std::string>
    TdpEngine::copy_physical(PhysAddr src, PhysAddr dst, std::size_t src_size, std::size_t dst_size) const {
    if (src_size == 0 || src_size % copy_unit != 0) {
        return std::unexpected(std::format(
            "AX_IVPS_CmmCopyTdp copies whole {} KiB units; {} B is not one", copy_unit >> 10U, src_size));
    }
    return copy_with("AX_IVPS_CmmCopyTdp", AX_IVPS_CmmCopyTdp, src, dst, src_size, dst_size);
}

std::expected<void, std::string>
    TdpEngine::flip_rotate(const Frame& src, Flip flip, Rotation rotation, Frame& dst) const {
    // The SDK returns success for a converting or scaling destination and
    // writes nothing (measured on AX650), so the shape is checked here.
    const bool turned       = rotation == Rotation::deg90 || rotation == Rotation::deg270;
    const std::uint32_t w   = turned ? src.height() : src.width();
    const std::uint32_t h   = turned ? src.width() : src.height();
    if (dst.format() != src.format() || dst.width() != w || dst.height() != h) {
        return std::unexpected(std::format(
            "AX_IVPS_FlipAndRotationTdp neither converts nor scales: needs a {} {}x{} destination, not {} {}x{}",
            to_string(src.format()), w, h, to_string(dst.format()), dst.width(), dst.height()));
    }
    const auto s = source_of("AX_IVPS_FlipAndRotationTdp", src);
    if (!s) {
        return std::unexpected(s.error());
    }
    AX_VIDEO_FRAME_T d = sdk::to_sdk(dst);
    return check_status(
        "AX_IVPS_FlipAndRotationTdp",
        AX_IVPS_FlipAndRotationTdp(
            &*s, static_cast<AX_IVPS_CHN_FLIP_MODE_E>(std::to_underlying(flip)),
            static_cast<AX_IVPS_ROTATION_E>(std::to_underlying(rotation)), &d));
}

namespace {

/// TDP writes BGR888 in RGB888's byte order (blue first; measured on AX650
/// for csc and crop-resize), where VPP and VGP write red first.
[[nodiscard]] std::expected<void, std::string> tdp_writes(std::string_view call, const Frame& dst) {
    if (dst.format() == PixelFormat::bgr888) {
        return std::unexpected(std::format("{} writes BGR888 as RGB888; use VPP or VGP for BGR888", call));
    }
    return {};
}

} // namespace

std::expected<void, std::string> TdpEngine::csc(const Frame& src, Frame& dst) const {
    return tdp_writes("AX_IVPS_CscTdp", dst).and_then([&] { return csc_with("AX_IVPS_CscTdp", AX_IVPS_CscTdp, src, dst); });
}

std::expected<void, std::string> TdpEngine::crop_resize(const Frame& src, Frame& dst, const AspectRatio& aspect) const {
    return tdp_writes("AX_IVPS_CropResizeTdp", dst).and_then([&] {
        return crop_resize_with("AX_IVPS_CropResizeTdp", AX_IVPS_CropResizeTdp, src, dst, aspect);
    });
}

std::expected<void, std::string> TdpEngine::crop_resize(
    const Frame& src, std::span<const Rect> boxes, std::span<Frame> dsts, const AspectRatio& aspect) const {
    for (const Frame& d : dsts) {
        if (auto ok = tdp_writes("AX_IVPS_CropResizeV2Tdp", d); !ok) {
            return ok;
        }
    }
    return boxes_with("AX_IVPS_CropResizeV2Tdp", AX_IVPS_CropResizeV2Tdp, src, boxes, dsts, aspect);
}

std::expected<void, std::string>
    TdpEngine::alpha_blend(const Frame& src, const Frame& overlay, Point at, std::uint8_t alpha, Frame& dst) const {
    return blend_with("AX_IVPS_AlphaBlendingTdp", AX_IVPS_AlphaBlendingTdp, src, overlay, at, alpha, dst);
}

std::expected<void, std::string> TdpEngine::alpha_blend(const Frame& src, const Overlay& overlay, Frame& dst) const {
    return overlay_with("AX_IVPS_AlphaBlendingV3Tdp", AX_IVPS_AlphaBlendingV3Tdp, src, overlay, dst);
}

std::expected<void, std::string> TdpEngine::draw_osd(Frame& frame, std::span<const OsdBitmap> bitmaps) const {
    return osd_with("AX_IVPS_DrawOsdTdp", AX_IVPS_DrawOsdTdp, frame, bitmaps);
}

std::expected<void, std::string> TdpEngine::draw_mosaic(Frame& frame, std::span<const Mosaic> areas) const {
    return mosaic_with("AX_IVPS_DrawMosaicTdp", AX_IVPS_DrawMosaicTdp, frame, areas);
}

// --- VPP -------------------------------------------------------------------------

std::expected<void, std::string> VppEngine::csc(const Frame& src, Frame& dst) const {
    return csc_with("AX_IVPS_CscVpp", AX_IVPS_CscVpp, src, dst);
}

std::expected<void, std::string> VppEngine::crop_resize(const Frame& src, Frame& dst, const AspectRatio& aspect) const {
    return crop_resize_with("AX_IVPS_CropResizeVpp", AX_IVPS_CropResizeVpp, src, dst, aspect);
}

std::expected<void, std::string> VppEngine::crop_resize(
    const Frame& src, std::span<const Rect> boxes, std::span<Frame> dsts, const AspectRatio& aspect) const {
    return boxes_with("AX_IVPS_CropResizeV2Vpp", AX_IVPS_CropResizeV2Vpp, src, boxes, dsts, aspect);
}

std::expected<void, std::string>
    VppEngine::resize_into(const Frame& src, std::span<Frame> dsts, const AspectRatio& aspect) const {
    if (dsts.empty()) {
        return std::unexpected(std::string{"AX_IVPS_CropResizeV3Vpp: no outputs"});
    }
    const auto s = source_of("AX_IVPS_CropResizeV3Vpp", src);
    if (!s) {
        return std::unexpected(s.error());
    }
    std::vector<AX_VIDEO_FRAME_T> outs;
    std::vector<AX_VIDEO_FRAME_T*> ptrs;
    outs.reserve(dsts.size());
    ptrs.reserve(dsts.size());
    for (const Frame& d : dsts) {
        outs.push_back(sdk::to_sdk(d));
    }
    for (AX_VIDEO_FRAME_T& o : outs) {
        ptrs.push_back(&o);
    }
    const AX_IVPS_ASPECT_RATIO_T ar = to_sdk(aspect);
    return check_status(
        "AX_IVPS_CropResizeV3Vpp", AX_IVPS_CropResizeV3Vpp(&*s, ptrs.data(), static_cast<AX_U32>(ptrs.size()), &ar));
}

std::expected<void, std::string> VppEngine::draw_mosaic(Frame& frame, std::span<const Mosaic> areas) const {
    return mosaic_with("AX_IVPS_DrawMosaicVpp", AX_IVPS_DrawMosaicVpp, frame, areas);
}

std::expected<void, std::string>
    VppEngine::set_scale_coefficients(ScaleRange range, const ScaleCoefLevels& levels) const {
    return set_coef_with("AX_IVPS_SetScaleCoefLevelVpp", AX_IVPS_SetScaleCoefLevelVpp, range, levels);
}

std::expected<ScaleCoefLevels, std::string> VppEngine::scale_coefficients(ScaleRange range) const {
    return get_coef_with("AX_IVPS_GetScaleCoefLevelVpp", AX_IVPS_GetScaleCoefLevelVpp, range);
}

// --- VGP -------------------------------------------------------------------------

std::expected<void, std::string> VgpEngine::csc(const Frame& src, Frame& dst) const {
    return csc_with("AX_IVPS_CscVgp", AX_IVPS_CscVgp, src, dst);
}

std::expected<void, std::string> VgpEngine::crop_resize(const Frame& src, Frame& dst, const AspectRatio& aspect) const {
    return crop_resize_with("AX_IVPS_CropResizeVgp", AX_IVPS_CropResizeVgp, src, dst, aspect);
}

std::expected<void, std::string> VgpEngine::crop_resize(
    const Frame& src, std::span<const Rect> boxes, std::span<Frame> dsts, const AspectRatio& aspect) const {
    return boxes_with("AX_IVPS_CropResizeV2Vgp", AX_IVPS_CropResizeV2Vgp, src, boxes, dsts, aspect);
}

std::expected<void, std::string>
    VgpEngine::crop_resize(const Frame& src, Frame& dst, const AspectRatio& aspect, ScaleStep step) const {
    const auto s = source_of("AX_IVPS_CropResizeV4Vgp", src);
    if (!s) {
        return std::unexpected(s.error());
    }
    AX_VIDEO_FRAME_T d              = sdk::to_sdk(dst);
    const AX_IVPS_ASPECT_RATIO_T ar = to_sdk(aspect);
    const AX_IVPS_SCALE_STEP_T st{AX_TRUE, step.width, step.height};
    return check_status("AX_IVPS_CropResizeV4Vgp", AX_IVPS_CropResizeV4Vgp(&*s, &d, &ar, &st));
}

std::expected<void, std::string>
    VgpEngine::alpha_blend(const Frame& src, const Frame& overlay, Point at, std::uint8_t alpha, Frame& dst) const {
    return blend_with("AX_IVPS_AlphaBlendingVgp", AX_IVPS_AlphaBlendingVgp, src, overlay, at, alpha, dst);
}

std::expected<void, std::string>
    VgpEngine::alpha_blend(const Frame& src, const Frame& overlay, Point at, const AlphaLut& lut, Frame& dst) const {
    const auto s = source_of("AX_IVPS_AlphaBlendingV2Vgp", src);
    const auto o = source_of("AX_IVPS_AlphaBlendingV2Vgp", overlay);
    if (!s || !o) {
        return std::unexpected(!s ? s.error() : o.error());
    }
    AX_VIDEO_FRAME_T d = sdk::to_sdk(dst);
    const AX_IVPS_ALPHA_LUT_T l{AX_TRUE, ax_bool(lut.polarity == AlphaLut::Polarity::reversed),
                                std::to_underlying(lut.table)};
    return check_status("AX_IVPS_AlphaBlendingV2Vgp", AX_IVPS_AlphaBlendingV2Vgp(&*s, &*o, to_sdk(at), &l, &d));
}

std::expected<void, std::string> VgpEngine::alpha_blend(const Frame& src, const Overlay& overlay, Frame& dst) const {
    return overlay_with("AX_IVPS_AlphaBlendingV3Vgp", AX_IVPS_AlphaBlendingV3Vgp, src, overlay, dst);
}

std::expected<void, std::string>
    VgpEngine::set_scale_coefficients(ScaleRange range, const ScaleCoefLevels& levels) const {
    return set_coef_with("AX_IVPS_SetScaleCoefLevelVgp", AX_IVPS_SetScaleCoefLevelVgp, range, levels);
}

std::expected<ScaleCoefLevels, std::string> VgpEngine::scale_coefficients(ScaleRange range) const {
    return get_coef_with("AX_IVPS_GetScaleCoefLevelVgp", AX_IVPS_GetScaleCoefLevelVgp, range);
}

// --- Filters -----------------------------------------------------------------------

Filter Filter::tdp(const FilterOutput& out, Flip flip, Rotation rotation) {
    Filter f{FilterEngine::tdp, out, Placement::copy};
    f.flip_     = flip;
    f.rotation_ = rotation;
    return f;
}

Filter Filter::gdc(const FilterOutput& out, const GdcTransform& transform) {
    Filter f{FilterEngine::gdc, out, Placement::copy};
    f.gdc_ = transform;
    return f;
}

Filter Filter::on(FilterEngine engine, const FilterOutput& out) {
    Filter f{engine, out, Placement::copy};
    if (engine == FilterEngine::gdc) {
        f.gdc_ = GdcTransform{};
    }
    return f;
}

Filter Filter::in_place(InPlaceEngine engine, const FilterOutput& frame) {
    const FilterEngine e = [engine] {
        switch (engine) {
        case InPlaceEngine::tdp: return FilterEngine::tdp;
        case InPlaceEngine::vpp: return FilterEngine::vpp;
        case InPlaceEngine::vgp: return FilterEngine::vgp;
        }
        std::unreachable();
    }();
    return Filter{e, frame, Placement::in_place};
}

Filter Filter::with_crop(Rect crop) const {
    Filter f = *this;
    f.crop_  = crop;
    return f;
}

Filter Filter::with_frame_rate(FrameRate rate) const {
    Filter f      = *this;
    f.frame_rate_ = rate;
    return f;
}

Filter Filter::with_aspect(const AspectRatio& aspect) const {
    Filter f  = *this;
    f.aspect_ = aspect;
    return f;
}

Filter Filter::with_scale_mode(ScaleMode mode) const {
    Filter f      = *this;
    f.scale_mode_ = mode;
    return f;
}

namespace {

void set_flip(Flip flip, AX_BOOL& mirror, AX_BOOL& vertical) noexcept {
    mirror   = ax_bool(flip == Flip::mirror || flip == Flip::flip_and_mirror);
    vertical = ax_bool(flip == Flip::flip || flip == Flip::flip_and_mirror);
}

[[nodiscard]] std::expected<void, std::string> fill_gdc(const GdcTransform& t, AX_IVPS_GDC_CFG_T& out) {
    out.eRotation   = static_cast<AX_IVPS_ROTATION_E>(std::to_underlying(t.rotation));
    out.bHwRotation = ax_bool(t.dsp_rotation == DspRotation::hardware);
    out.eVdspMode   = static_cast<AX_VDSP_MODE_E>(std::to_underlying(t.vdsp));
    set_flip(t.flip, out.bMirror, out.bFlip);
    if (t.perspective) {
        const auto m = to_sdk(*t.perspective);
        if (!m) {
            return std::unexpected(m.error());
        }
        out.tPerspectiveAttr = *m;
    }
    const Correction& c = t.correction;
    if (c.ldc()) {
        const auto ldc = to_sdk(*c.ldc());
        if (!ldc) {
            return std::unexpected(ldc.error());
        }
        out.eDewarpType = t.perspective ? AX_IVPS_DEWARP_LDC_PERSPECTIVE : AX_IVPS_DEWARP_LDC;
        out.tLdcAttr    = *ldc;
    } else if (c.ldc_v2()) {
        if (t.perspective) {
            return std::unexpected(std::string{"GDC cannot combine LDC v2 with a perspective transform"});
        }
        const auto ldc_v2 = to_sdk(*c.ldc_v2());
        if (!ldc_v2) {
            return std::unexpected(ldc_v2.error());
        }
        out.eDewarpType = AX_IVPS_DEWARP_LDC_V2;
        out.tLdcV2Attr  = *ldc_v2;
    } else {
        out.eDewarpType = t.perspective ? AX_IVPS_DEWARP_PERSPECTIVE : AX_IVPS_DEWARP_BYPASS;
    }
    return {};
}

[[nodiscard]] std::expected<void, std::string> fill_filter(const Filter& f, AX_IVPS_FILTER_T& out) {
    out.bEngage = AX_TRUE;
    out.eEngine = static_cast<AX_IVPS_ENGINE_E>(std::to_underlying(f.engine()));
    if (f.frame_rate()) {
        out.tFRC = {f.frame_rate()->source, f.frame_rate()->target};
    }
    if (f.crop()) {
        out.bCrop     = AX_TRUE;
        out.tCropRect = to_sdk(*f.crop());
    }
    out.nDstPicWidth                   = f.output().width;
    out.nDstPicHeight                  = f.output().height;
    // Bytes (measured on AX650: an RGB888 channel with stride 320 wrote rows at a 320-byte pitch).
    out.nDstPicStride                  = stride_to_sdk(f.output().format, f.output().stride);
    out.eDstPicFormat                  = sdk::to_sdk(f.output().format);
    out.tCompressInfo.enCompressMode   = static_cast<AX_COMPRESS_MODE_E>(f.output().compression.mode());
    out.tCompressInfo.u32CompressLevel = f.output().compression.level();
    out.bInplace                       = ax_bool(f.placement() == Filter::Placement::in_place);
    out.tAspectRatio = to_sdk(f.aspect());
    out.eScaleMode   = static_cast<AX_IVPS_SCALE_MODE_E>(std::to_underlying(f.scale_mode()));
    if (f.engine() == FilterEngine::tdp) {
        out.tTdpCfg.eRotation = static_cast<AX_IVPS_ROTATION_E>(std::to_underlying(f.rotation()));
        set_flip(f.flip(), out.tTdpCfg.bMirror, out.tTdpCfg.bFlip);
    } else if (f.gdc_transform()) {
        return fill_gdc(*f.gdc_transform(), out.tGdcCfg);
    }
    return {};
}

struct SdkPipeline {
    AX_IVPS_PIPELINE_ATTR_T attr{};
};

[[nodiscard]] std::expected<void, std::string> fill_pipe(const Pipe& pipe, std::span<AX_IVPS_FILTER_T> slots) {
    const auto fill_slot = [](const std::optional<Filter>& filter, AX_IVPS_FILTER_T& slot) -> std::expected<void, std::string> {
        if (!filter) {
            return {};
        }
        return fill_filter(*filter, slot);
    };
    if (auto ok = fill_slot(pipe.first, slots[0]); !ok) {
        return ok;
    }
    return fill_slot(pipe.second, slots[1]);
}

[[nodiscard]] std::expected<void, std::string> fill_pipeline(
    const Pipe& input, std::span<const OutputChannel> outputs, std::uint16_t debug_fifo_depth, SdkPipeline& out) {
    if (outputs.empty() || outputs.size() > AX_IVPS_MAX_OUTCHN_NUM) {
        return std::unexpected(
            std::format("an IVPS group has 1..{} output channels, got {}", AX_IVPS_MAX_OUTCHN_NUM, outputs.size()));
    }
    if (debug_fifo_depth > 1024) {
        return std::unexpected(std::format("debug fifo depth {} exceeds 1024", debug_fifo_depth));
    }
    out.attr.nOutChnNum        = static_cast<AX_U8>(outputs.size());
    out.attr.nInDebugFifoDepth = debug_fifo_depth;
    const std::span pipes{out.attr.tFilter};
    const std::span fifos{out.attr.nOutFifoDepth};
    if (auto ok = fill_pipe(input, pipes[0]); !ok) {
        return std::unexpected(std::format("input pipe: {}", ok.error()));
    }
    for (std::size_t c = 0; c < outputs.size(); ++c) {
        if (outputs[c].fifo_depth > 4) {
            return std::unexpected(std::format("channel {}: fifo depth {} exceeds 4", c, outputs[c].fifo_depth));
        }
        fifos[c] = outputs[c].fifo_depth;
        if (auto ok = fill_pipe(outputs[c].pipe, pipes[c + 1]); !ok) {
            return std::unexpected(std::format("channel {}: {}", c, ok.error()));
        }
    }
    return {};
}

[[nodiscard]] AX_IVPS_POOL_ATTR_T to_sdk(const PoolSource& p) noexcept {
    AX_IVPS_POOL_ATTR_T out{};
    switch (p.kind()) {
    case PoolSource::Kind::common: out.ePoolSrc = POOL_SOURCE_COMMON; break;
    case PoolSource::Kind::private_pool:
        out.ePoolSrc   = POOL_SOURCE_PRIVATE;
        out.nFrmBufNum = p.frame_count();
        break;
    case PoolSource::Kind::user:
        out.ePoolSrc = POOL_SOURCE_USER;
        out.PoolId   = p.pool_id();
        break;
    }
    return out;
}

[[nodiscard]] std::expected<AX_IVPS_USER_FRAME_RATE_CTRL_T, std::string>
    to_sdk(std::optional<std::span<const FrameSlot>> pattern) {
    AX_IVPS_USER_FRAME_RATE_CTRL_T out{};
    if (!pattern) {
        return out;
    }
    const std::span slots{out.bRateCtrl};
    if (pattern->empty() || pattern->size() > slots.size()) {
        return std::unexpected(std::format("frame pattern needs 1..{} slots, got {}", slots.size(), pattern->size()));
    }
    out.bEnable  = AX_TRUE;
    out.nArryNum = static_cast<AX_U8>(pattern->size());
    for (std::size_t i = 0; i < pattern->size(); ++i) {
        slots[i] = ax_bool((*pattern)[i] == FrameSlot::keep);
    }
    return out;
}

/// Region attachment names a filter as (pipe << 4) | slot, pipe 0 being the
/// group and pipe n channel n - 1 (as the SDK's region sample does).
[[nodiscard]] constexpr IVPS_FILTER filter_id(std::size_t pipe, Slot slot) noexcept {
    return static_cast<IVPS_FILTER>((pipe << 4U) | std::to_underlying(slot));
}

/// The per-channel attribute calls name the filter by slot alone; given the
/// (pipe << 4) form they fail with ILLEGAL_PARAM (measured on AX650, despite
/// sample_ivps_change passing 0x11).
[[nodiscard]] constexpr IVPS_FILTER slot_index(Slot slot) noexcept {
    return static_cast<IVPS_FILTER>(std::to_underlying(slot));
}

/// A frame lent by the group; returned by `release` with its last copy.
struct Lease {
    using Release = AX_S32 (*)(IVPS_GRP, IVPS_CHN, AX_VIDEO_FRAME_T*);

    Lease(std::shared_ptr<const void> keep, IVPS_GRP grp, IVPS_CHN chn, const AX_VIDEO_FRAME_T& frame,
          Release release, std::string_view release_name) noexcept
        : keep{std::move(keep)}, grp{grp}, chn{chn}, frame{frame}, release{release}, release_name{release_name} {}
    Lease(const Lease&)            = delete;
    Lease& operator=(const Lease&) = delete;

    ~Lease() {
        AX_VIDEO_FRAME_T copy = frame;
        if (const AX_S32 status = release(grp, chn, &copy); status != 0) {
            report_teardown_failure(release_name, status);
        }
    }

    std::shared_ptr<const void> keep; // the group (or backup) the frame came from
    IVPS_GRP grp;
    IVPS_CHN chn;
    AX_VIDEO_FRAME_T frame;
    Release release;
    std::string_view release_name;
};

[[nodiscard]] std::expected<std::optional<Frame>, std::string> lend(
    const Sys& sys, std::shared_ptr<const void> keep, IVPS_GRP grp, IVPS_CHN chn, const AX_VIDEO_FRAME_T& frame,
    Lease::Release release, std::string_view release_name) {
    auto lease = std::make_shared<const Lease>(std::move(keep), grp, chn, frame, release, release_name);
    return sdk::adopt(sys, frame, lease).transform([](Frame f) { return std::optional{std::move(f)}; });
}

} // namespace

// --- Group -----------------------------------------------------------------------------

struct Group::State {
    State(const Ivps& ivps, IVPS_GRP id, std::size_t channels, std::vector<PoolSource> pools,
          std::optional<std::uint8_t> backup_depth) noexcept
        : ivps{ivps}, id{id}, channels{channels}, pools{std::move(pools)}, backup_depth{backup_depth} {}
    State(const State&)            = delete;
    State& operator=(const State&) = delete;

    ~State() {
        if (const AX_S32 s = AX_IVPS_StopGrp(id); s != 0) {
            report_teardown_failure("AX_IVPS_StopGrp", s);
        }
        if (backup_depth) {
            if (const AX_S32 s = AX_IVPS_DisableBackupFrame(id); s != 0) {
                report_teardown_failure("AX_IVPS_DisableBackupFrame", s);
            }
        }
        for (std::size_t c = 0; c < channels; ++c) {
            if (const AX_S32 s = AX_IVPS_DisableChn(id, static_cast<IVPS_CHN>(c)); s != 0) {
                report_teardown_failure("AX_IVPS_DisableChn", s);
            }
        }
        if (const AX_S32 s = AX_IVPS_DestoryGrp(id); s != 0) {
            report_teardown_failure("AX_IVPS_DestoryGrp", s);
        }
    }

    Ivps ivps;
    IVPS_GRP id;
    std::size_t channels;
    std::vector<PoolSource> pools; // user pools stay alive while the group uses them
    std::optional<std::uint8_t> backup_depth;
};

std::expected<Group, std::string> Group::create(const Ivps& ivps, const GroupConfig& config) {
    return create_impl(ivps, std::nullopt, config);
}

std::expected<Group, std::string> Group::create_at(const Ivps& ivps, std::int32_t id, const GroupConfig& config) {
    return create_impl(ivps, id, config);
}

std::expected<Group, std::string>
    Group::create_impl(const Ivps& ivps, std::optional<std::int32_t> requested_id, const GroupConfig& config) {
    SdkPipeline pipeline;
    if (auto ok = fill_pipeline(config.input, config.outputs, config.debug_fifo_depth, pipeline); !ok) {
        return std::unexpected(std::move(ok).error());
    }

    AX_IVPS_GRP_ATTR_T grp_attr{};
    grp_attr.nInFifoDepth = config.input_fifo_depth;
    grp_attr.ePipeline    = AX_IVPS_PIPELINE_DEFAULT;
    IVPS_GRP id         = requested_id.value_or(0);
    const AX_S32 status = requested_id ? AX_IVPS_CreateGrp(id, &grp_attr) : AX_IVPS_CreateGrpEx(&id, &grp_attr);
    if (auto ok = check_status(requested_id ? "AX_IVPS_CreateGrp" : "AX_IVPS_CreateGrpEx", status); !ok) {
        return std::unexpected(std::move(ok).error());
    }

    // Undo exactly what has been done when a later step fails.
    std::size_t enabled = 0;
    bool backed_up      = false;
    const auto abandon  = [&](std::string error) -> std::expected<Group, std::string> {
        if (backed_up) {
            (void)AX_IVPS_DisableBackupFrame(id);
        }
        for (std::size_t c = 0; c < enabled; ++c) {
            (void)AX_IVPS_DisableChn(id, static_cast<IVPS_CHN>(c));
        }
        (void)AX_IVPS_DestoryGrp(id);
        return std::unexpected(std::move(error));
    };

    if (auto ok = check_status("AX_IVPS_SetPipelineAttr", AX_IVPS_SetPipelineAttr(id, &pipeline.attr)); !ok) {
        return abandon(std::move(ok).error());
    }
    const AX_IVPS_POOL_ATTR_T grp_pool = to_sdk(config.pool);
    if (auto ok = check_status("AX_IVPS_SetGrpPoolAttr", AX_IVPS_SetGrpPoolAttr(id, &grp_pool)); !ok) {
        return abandon(std::move(ok).error());
    }
    std::vector<PoolSource> pools{config.pool};
    for (std::size_t c = 0; c < config.outputs.size(); ++c) {
        const AX_IVPS_POOL_ATTR_T chn_pool = to_sdk(config.outputs[c].pool);
        if (auto ok = check_status(
                "AX_IVPS_SetChnPoolAttr", AX_IVPS_SetChnPoolAttr(id, static_cast<IVPS_CHN>(c), &chn_pool));
            !ok) {
            return abandon(std::format("channel {}: {}", c, ok.error()));
        }
        pools.push_back(config.outputs[c].pool);
    }
    for (; enabled < config.outputs.size(); ++enabled) {
        if (auto ok = check_status("AX_IVPS_EnableChn", AX_IVPS_EnableChn(id, static_cast<IVPS_CHN>(enabled))); !ok) {
            return abandon(std::format("channel {}: {}", enabled, ok.error()));
        }
    }
    if (config.backup_depth) {
        if (auto ok = check_status(
                "AX_IVPS_EnableBackupFrame", AX_IVPS_EnableBackupFrame(id, *config.backup_depth));
            !ok) {
            return abandon(std::move(ok).error());
        }
        backed_up = true;
    }
    if (auto ok = check_status("AX_IVPS_StartGrp", AX_IVPS_StartGrp(id)); !ok) {
        return abandon(std::move(ok).error());
    }
    return Group{
        std::make_shared<const State>(ivps, id, config.outputs.size(), std::move(pools), config.backup_depth), id,
        config.outputs.size()};
}

ModuleChannel Group::endpoint() const noexcept {
    return {.module = Module::ivps, .group = static_cast<std::uint16_t>(id_), .channel = 0};
}

std::optional<Channel> Group::channel(std::size_t index) const noexcept {
    if (index >= channels_) {
        return std::nullopt;
    }
    return Channel{state_, id_, index};
}

FilterRef Group::filter(Slot slot) const noexcept { return FilterRef{state_, id_, filter_id(0, slot)}; }

std::expected<Delivery, std::string> Group::send(const Frame& frame, Timeout timeout) const {
    const AX_VIDEO_FRAME_T f = sdk::to_sdk(frame);
    const AX_S32 status      = AX_IVPS_SendFrame(id_, &f, timeout.sdk_milliseconds());
    if (status != 0 && full_or_timeout(status)) {
        return Delivery::queue_full;
    }
    return check_status("AX_IVPS_SendFrame", status).transform([] { return Delivery::accepted; });
}

std::expected<void, std::string> Group::set_crop(std::optional<GroupCrop> crop) const {
    AX_IVPS_CROP_INFO_T info{};
    if (crop) {
        if (crop->coordinates == Coordinates::ratio) {
            // Ratio coordinates are thousandths (GroupCrop's doc comment):
            // x/y in [0, 999], width/height in [1, 1000]. Nothing else checks
            // this before it reaches the driver.
            if (auto err = first_error(
                    ranged("group crop ratio x", crop->rect.x, 0, 999), ranged("group crop ratio y", crop->rect.y, 0, 999),
                    ranged("group crop ratio width", crop->rect.width, 1, 1000),
                    ranged("group crop ratio height", crop->rect.height, 1, 1000))) {
                return std::unexpected(*std::move(err));
            }
        }
        info.bEnable    = AX_TRUE;
        info.eCoordMode = crop->coordinates == Coordinates::ratio ? AX_COORD_RATIO : AX_COORD_ABS;
        info.tCropRect  = to_sdk(crop->rect);
    }
    return check_status("AX_IVPS_SetGrpCrop", AX_IVPS_SetGrpCrop(id_, &info));
}

std::expected<std::optional<GroupCrop>, std::string> Group::crop() const {
    AX_IVPS_CROP_INFO_T info{};
    if (auto ok = check_status("AX_IVPS_GetGrpCrop", AX_IVPS_GetGrpCrop(id_, &info)); !ok) {
        return std::unexpected(std::move(ok).error());
    }
    if (info.bEnable != AX_TRUE) {
        return std::nullopt;
    }
    return GroupCrop{from_sdk(info.tCropRect),
                     info.eCoordMode == AX_COORD_RATIO ? Coordinates::ratio : Coordinates::absolute};
}

std::expected<void, std::string> Group::set_ldc(Slot slot, const LdcAttr& ldc) const {
    const auto attr = to_sdk(ldc);
    if (!attr) {
        return std::unexpected(attr.error());
    }
    return check_status("AX_IVPS_SetGrpLDCAttr", AX_IVPS_SetGrpLDCAttr(id_, slot_index(slot), &*attr));
}

std::expected<LdcAttr, std::string> Group::ldc(Slot slot) const {
    AX_IVPS_LDC_ATTR_T attr{};
    return check_status("AX_IVPS_GetGrpLDCAttr", AX_IVPS_GetGrpLDCAttr(id_, slot_index(slot), &attr))
        .transform([&attr] { return from_sdk(attr); });
}

std::expected<void, std::string> Group::set_frame_pattern(std::optional<std::span<const FrameSlot>> pattern) const {
    const auto ctrl = to_sdk(pattern);
    if (!ctrl) {
        return std::unexpected(ctrl.error());
    }
    return check_status("AX_IVPS_SetGrpUserFRC", AX_IVPS_SetGrpUserFRC(id_, &*ctrl));
}

namespace {

AX_S32 release_group_frame(IVPS_GRP grp, IVPS_CHN /*chn*/, AX_VIDEO_FRAME_T* frame) {
    return AX_IVPS_ReleaseGrpFrame(grp, frame);
}

AX_S32 release_debug_frame(IVPS_GRP grp, IVPS_CHN /*chn*/, AX_VIDEO_FRAME_T* frame) {
    return AX_IVPS_ReleaseDebugFifoFrame(grp, frame);
}

} // namespace

std::optional<Backup> Group::backup() const {
    if (!state_->backup_depth) {
        return std::nullopt;
    }
    return Backup{state_};
}

std::expected<std::optional<Frame>, std::string> Backup::receive(Timeout timeout) const {
    const auto& backup = *std::static_pointer_cast<const Group::State>(state_);
    AX_VIDEO_FRAME_T frame{};
    const AX_S32 status = AX_IVPS_GetGrpFrame(backup.id, &frame, timeout.sdk_milliseconds());
    if (status != 0 && empty_or_timeout(status)) {
        return std::nullopt;
    }
    if (auto ok = check_status("AX_IVPS_GetGrpFrame", status); !ok) {
        return std::unexpected(std::move(ok).error());
    }
    return lend(backup.ivps.sys(), state_, backup.id, 0, frame, release_group_frame, "AX_IVPS_ReleaseGrpFrame");
}

std::expected<std::optional<Frame>, std::string> Group::debug_frame() const {
    AX_VIDEO_FRAME_T frame{};
    const AX_S32 status = AX_IVPS_GetDebugFifoFrame(id_, &frame);
    if (status != 0 && empty_or_timeout(status)) {
        return std::nullopt;
    }
    if (auto ok = check_status("AX_IVPS_GetDebugFifoFrame", status); !ok) {
        return std::unexpected(std::move(ok).error());
    }
    return lend(state_->ivps.sys(), state_, id_, 0, frame, release_debug_frame, "AX_IVPS_ReleaseDebugFifoFrame");
}

std::expected<void, std::string> Group::reset() const {
    return check_status("AX_IVPS_ResetGrp", AX_IVPS_ResetGrp(id_));
}

// --- Channel -----------------------------------------------------------------------------

ModuleChannel Channel::endpoint() const noexcept {
    return {.module  = Module::ivps,
            .group   = static_cast<std::uint16_t>(group_id_),
            .channel = static_cast<std::uint16_t>(index_)};
}

FilterRef Channel::filter(Slot slot) const noexcept { return FilterRef{group_, group_id_, filter_id(index_ + 1, slot)}; }

std::expected<std::optional<Frame>, std::string> Channel::receive(Timeout timeout) const {
    const auto& group = *std::static_pointer_cast<const Group::State>(group_);
    const auto chn    = static_cast<IVPS_CHN>(index_);
    AX_VIDEO_FRAME_T frame{};
    const AX_S32 status = AX_IVPS_GetChnFrame(group_id_, chn, &frame, timeout.sdk_milliseconds());
    if (status != 0 && empty_or_timeout(status)) {
        return std::nullopt;
    }
    if (auto ok = check_status("AX_IVPS_GetChnFrame", status); !ok) {
        return std::unexpected(std::move(ok).error());
    }
    return lend(group.ivps.sys(), group_, group_id_, chn, frame, AX_IVPS_ReleaseChnFrame, "AX_IVPS_ReleaseChnFrame");
}

namespace {

struct PauseState {
    PauseState(std::shared_ptr<const void> group, IVPS_GRP grp, IVPS_CHN chn) noexcept
        : group{std::move(group)}, grp{grp}, chn{chn} {}
    PauseState(const PauseState&)            = delete;
    PauseState& operator=(const PauseState&) = delete;
    ~PauseState() {
        if (const AX_S32 s = AX_IVPS_EnableChn(grp, chn); s != 0) {
            report_teardown_failure("AX_IVPS_EnableChn", s);
        }
    }
    std::shared_ptr<const void> group;
    IVPS_GRP grp;
    IVPS_CHN chn;
};

} // namespace

std::expected<ChannelPause, std::string> Channel::pause() const {
    const auto chn = static_cast<IVPS_CHN>(index_);
    if (auto ok = check_status("AX_IVPS_DisableChn", AX_IVPS_DisableChn(group_id_, chn)); !ok) {
        return std::unexpected(std::move(ok).error());
    }
    return ChannelPause{std::make_shared<const PauseState>(group_, group_id_, chn)};
}

std::expected<void, std::string> Channel::set_output(Slot slot, const ChannelOutput& output) const {
    AX_IVPS_CHN_ATTR_T attr{};
    if (output.frame_rate) {
        attr.tFRC = {output.frame_rate->source, output.frame_rate->target};
    }
    attr.nDstPicWidth  = output.width;
    attr.nDstPicHeight = output.height;
    attr.nDstPicStride = stride_to_sdk(output.format, output.stride);
    attr.eDstPicFormat = sdk::to_sdk(output.format);
    attr.tAspectRatio  = to_sdk(output.aspect);
    attr.nOutFifoDepth = output.fifo_depth;
    return check_status(
        "AX_IVPS_SetChnAttr",
        AX_IVPS_SetChnAttr(group_id_, static_cast<IVPS_CHN>(index_), slot_index(slot), &attr));
}

std::expected<ChannelOutput, std::string> Channel::output(Slot slot) const {
    AX_IVPS_CHN_ATTR_T attr{};
    if (auto ok = check_status(
            "AX_IVPS_GetChnAttr",
            AX_IVPS_GetChnAttr(group_id_, static_cast<IVPS_CHN>(index_), slot_index(slot), &attr));
        !ok) {
        return std::unexpected(std::move(ok).error());
    }
    const auto format = sdk::from_sdk(attr.eDstPicFormat);
    if (!format) {
        return std::unexpected(std::string{"AX_IVPS_GetChnAttr: unknown output format"});
    }
    auto aspect = from_sdk(attr.tAspectRatio);
    if (!aspect) {
        return std::unexpected(std::move(aspect).error());
    }
    ChannelOutput out{
        .width      = attr.nDstPicWidth,
        .height     = attr.nDstPicHeight,
        .stride     = stride_from_sdk(*format, attr.nDstPicStride),
        .format     = *format,
        .frame_rate = std::nullopt,
        .aspect     = *aspect,
        .fifo_depth = attr.nOutFifoDepth,
    };
    if (attr.tFRC.fSrcFrameRate > 0.0F || attr.tFRC.fDstFrameRate > 0.0F) {
        out.frame_rate = FrameRate{attr.tFRC.fSrcFrameRate, attr.tFRC.fDstFrameRate};
    }
    return out;
}

std::expected<void, std::string> Channel::set_ldc(Slot slot, const LdcAttr& ldc) const {
    const auto attr = to_sdk(ldc);
    if (!attr) {
        return std::unexpected(attr.error());
    }
    return check_status(
        "AX_IVPS_SetChnLDCAttr",
        AX_IVPS_SetChnLDCAttr(group_id_, static_cast<IVPS_CHN>(index_), slot_index(slot), &*attr));
}

std::expected<LdcAttr, std::string> Channel::ldc(Slot slot) const {
    AX_IVPS_LDC_ATTR_T attr{};
    return check_status(
               "AX_IVPS_GetChnLDCAttr",
               AX_IVPS_GetChnLDCAttr(group_id_, static_cast<IVPS_CHN>(index_), slot_index(slot), &attr))
        .transform([&attr] { return from_sdk(attr); });
}

std::expected<void, std::string> Channel::set_frame_pattern(std::optional<std::span<const FrameSlot>> pattern) const {
    const auto ctrl = to_sdk(pattern);
    if (!ctrl) {
        return std::unexpected(ctrl.error());
    }
    return check_status("AX_IVPS_SetChnUserFRC", AX_IVPS_SetChnUserFRC(group_id_, static_cast<IVPS_CHN>(index_), &*ctrl));
}

// --- Region ------------------------------------------------------------------------------

RegionShape RegionShape::line(Point from, Point to, std::uint32_t width, Rgb color, std::uint8_t alpha) {
    RegionShape s{Kind::line};
    s.points_ = {from, to};
    s.width_  = width;
    s.color_  = color;
    s.alpha_  = alpha;
    return s;
}

RegionShape RegionShape::rect(
    Rect rect, std::uint32_t line_width, Rgb color, std::uint8_t alpha, Fill fill, std::optional<Corners> corners) {
    RegionShape s{Kind::rect};
    s.rect_    = rect;
    s.width_   = line_width;
    s.color_   = color;
    s.alpha_   = alpha;
    s.fill_    = fill;
    s.corners_ = corners;
    return s;
}

std::optional<RegionShape> RegionShape::polygon(
    std::span<const Point> points, std::uint32_t line_width, Rgb color, std::uint8_t alpha, Fill fill) {
    // `AX_IVPS_RGN_Update` refuses outlined polygons of 5..10 points
    // (ILLEGAL_PARAM, measured on AX650) although the header allows them;
    // filled polygons take the documented 4..10.
    const std::size_t most = fill == Fill::solid ? AX_IVPS_MAX_POLYGON_POINT_NUM : AX_IVPS_MIN_POLYGON_POINT_NUM;
    if (points.size() < AX_IVPS_MIN_POLYGON_POINT_NUM || points.size() > most) {
        return std::nullopt;
    }
    RegionShape s{Kind::polygon};
    s.points_.assign(points.begin(), points.end());
    s.width_ = line_width;
    s.color_ = color;
    s.alpha_ = alpha;
    s.fill_  = fill;
    return s;
}

RegionShape RegionShape::mosaic(const Mosaic& area) {
    RegionShape s{Kind::mosaic};
    s.rect_  = area.area;
    s.block_ = area.block;
    return s;
}

RegionShape RegionShape::osd(const OsdBitmap& bitmap) {
    RegionShape s{Kind::osd};
    s.osd_ = bitmap;
    return s;
}

RegionShape RegionShape::hidden() const {
    RegionShape s = *this;
    s.shown_      = false;
    return s;
}

struct Region::State {
    State(const Ivps& ivps, IVPS_RGN_HANDLE handle) noexcept : ivps{ivps}, handle{handle} {}
    State(const State&)            = delete;
    State& operator=(const State&) = delete;
    ~State() {
        if (const AX_S32 s = AX_IVPS_RGN_Destroy(handle); s != 0) {
            report_teardown_failure("AX_IVPS_RGN_Destroy", s);
        }
    }
    Ivps ivps;
    IVPS_RGN_HANDLE handle;
};

std::expected<Region, std::string> Region::create(const Ivps& ivps) {
    const IVPS_RGN_HANDLE handle = AX_IVPS_RGN_Create();
    if (handle == AX_IVPS_INVALID_REGION_HANDLE) {
        return std::unexpected(std::string{"AX_IVPS_RGN_Create: no region handle left"});
    }
    return Region{std::make_shared<const State>(ivps, handle)};
}

namespace {

struct AttachmentState {
    AttachmentState(std::shared_ptr<const void> region, std::shared_ptr<const void> group, IVPS_RGN_HANDLE handle,
                    IVPS_GRP grp, IVPS_FILTER filter) noexcept
        : region{std::move(region)}, group{std::move(group)}, handle{handle}, grp{grp}, filter{filter} {}
    AttachmentState(const AttachmentState&)            = delete;
    AttachmentState& operator=(const AttachmentState&) = delete;
    ~AttachmentState() {
        if (const AX_S32 s = AX_IVPS_RGN_DetachFromFilter(handle, grp, filter); s != 0) {
            report_teardown_failure("AX_IVPS_RGN_DetachFromFilter", s);
        }
    }
    std::shared_ptr<const void> region;
    std::shared_ptr<const void> group;
    IVPS_RGN_HANDLE handle;
    IVPS_GRP grp;
    IVPS_FILTER filter;
};

} // namespace

std::expected<RegionAttachment, std::string> Region::attach(const FilterRef& filter) const {
    if (auto ok = check_status(
            "AX_IVPS_RGN_AttachToFilter",
            AX_IVPS_RGN_AttachToFilter(state_->handle, filter.group_, filter.filter_));
        !ok) {
        return std::unexpected(std::move(ok).error());
    }
    return RegionAttachment{
        std::make_shared<const AttachmentState>(state_, filter.keep_, state_->handle, filter.group_, filter.filter_)};
}

std::expected<void, std::string> Region::update(const RegionLayer& layer, std::span<const RegionShape> shapes) const {
    AX_IVPS_RGN_DISP_GROUP_T group{};
    const std::span displays{group.arrDisp};
    if (shapes.size() > displays.size()) {
        return std::unexpected(std::format("a region holds at most {} shapes, got {}", displays.size(), shapes.size()));
    }
    group.nNum                   = static_cast<AX_U32>(shapes.size());
    group.tChnAttr.nZindex       = layer.z_index;
    group.tChnAttr.bSingleCanvas = ax_bool(layer.canvas == RegionLayer::Canvas::single);
    group.tChnAttr.nAlpha        = layer.alpha;
    group.tChnAttr.eFormat       = sdk::to_sdk(layer.format);
    if (layer.bitmap) {
        group.tChnAttr.nBitColor = to_sdk(*layer.bitmap);
    }
    group.tChnAttr.nColorKey = to_sdk(layer.color_key);

    for (std::size_t i = 0; i < shapes.size(); ++i) {
        const RegionShape& s  = shapes[i];
        AX_IVPS_RGN_DISP_T& d = displays[i];
        d.bShow               = ax_bool(s.shown_);
        switch (s.kind_) {
        case RegionShape::Kind::line: {
            d.eType                     = AX_IVPS_RGN_TYPE_LINE;
            d.uDisp.tLine.tPTs[0]       = to_sdk_point(s.points_[0]);
            d.uDisp.tLine.tPTs[1]       = to_sdk_point(s.points_[1]);
            d.uDisp.tLine.nLineWidth    = s.width_;
            d.uDisp.tLine.nColor        = std::to_underlying(s.color_);
            d.uDisp.tLine.nAlpha        = s.alpha_;
            break;
        }
        case RegionShape::Kind::rect:
        case RegionShape::Kind::polygon: {
            d.eType = s.kind_ == RegionShape::Kind::rect ? AX_IVPS_RGN_TYPE_RECT : AX_IVPS_RGN_TYPE_POLYGON;
            AX_IVPS_RGN_POLYGON_T& p = d.uDisp.tPolygon;
            if (s.kind_ == RegionShape::Kind::rect) {
                p.tRect = to_sdk(s.rect_);
            } else {
                const std::span pts{p.tPTs};
                for (std::size_t k = 0; k < s.points_.size(); ++k) {
                    pts[k] = to_sdk(s.points_[k]);
                }
                p.nPointNum = static_cast<AX_U8>(s.points_.size());
            }
            p.nLineWidth = s.width_;
            p.nColor     = std::to_underlying(s.color_);
            p.nAlpha     = s.alpha_;
            p.bSolid     = ax_bool(s.fill_ == Fill::solid);
            if (s.corners_) {
                p.tCornerRect.bEnable    = AX_TRUE;
                p.tCornerRect.nHorLength = s.corners_->horizontal;
                p.tCornerRect.nVerLength = s.corners_->vertical;
            }
            break;
        }
        case RegionShape::Kind::mosaic:
            d.eType         = AX_IVPS_RGN_TYPE_MOSAIC;
            d.uDisp.tMosaic = to_sdk(Mosaic{s.rect_, s.block_});
            break;
        case RegionShape::Kind::osd:
            d.eType      = AX_IVPS_RGN_TYPE_OSD;
            d.uDisp.tOSD = to_sdk(*s.osd_);
            break;
        }
    }
    return check_status("AX_IVPS_RGN_Update", AX_IVPS_RGN_Update(state_->handle, &group));
}

// --- GDC work ---------------------------------------------------------------------------

GdcAttr GdcAttr::bypass(std::uint16_t src_width, std::uint16_t src_height, const ImageLayout& dst) {
    return GdcAttr{src_width, src_height, dst};
}

GdcAttr GdcAttr::fisheye(std::uint16_t src_width, std::uint16_t src_height, const ImageLayout& dst, FisheyeAttr attr) {
    GdcAttr a{src_width, src_height, dst};
    a.fisheye_ = std::move(attr);
    return a;
}

namespace {

[[nodiscard]] std::expected<AX_IVPS_GDC_ATTR_T, std::string> to_sdk(const GdcAttr& a) {
    const ImageLayout& dst = a.dst();
    if (dst.format() != PixelFormat::yuv420_semiplanar && dst.format() != PixelFormat::yuv420_semiplanar_vu) {
        return std::unexpected(std::format("GDC outputs NV12 or NV21, not {}", to_string(dst.format())));
    }
    if (dst.width() > UINT16_MAX || dst.height() > UINT16_MAX || dst.stride() > UINT16_MAX) {
        return std::unexpected(std::string{"GDC output larger than 65535"});
    }
    AX_IVPS_GDC_ATTR_T out{};
    out.nSrcWidth  = a.src_width();
    out.nSrcHeight = a.src_height();
    out.nDstStride = static_cast<AX_U16>(stride_to_sdk(dst.format(), dst.stride())); // NV12/NV21: bytes == pixels
    out.nDstWidth  = static_cast<AX_U16>(dst.width());
    out.nDstHeight = static_cast<AX_U16>(dst.height());
    out.eDstFormat = sdk::to_sdk(dst.format());
    if (a.fisheye()) {
        auto f = to_sdk(*a.fisheye());
        if (!f) {
            return std::unexpected(std::move(f).error());
        }
        out.eGdcType     = AX_IVPS_GDC_FISHEYE;
        out.tFisheyeAttr = *f;
    } else {
        out.eGdcType = AX_IVPS_GDC_BYPASS;
    }
    return out;
}

} // namespace

struct GdcWork::State {
    State(const Ivps& ivps, GDC_HANDLE handle) noexcept : ivps{ivps}, handle{handle} {}
    State(const State&)            = delete;
    State& operator=(const State&) = delete;
    ~State() {
        if (const AX_S32 s = AX_IVPS_GdcWorkDestroy(handle); s != 0) {
            report_teardown_failure("AX_IVPS_GdcWorkDestroy", s);
        }
    }
    Ivps ivps;
    GDC_HANDLE handle;
};

std::expected<GdcWork, std::string> GdcWork::create(const Ivps& ivps, const GdcAttr& attr) {
    GDC_HANDLE handle = 0;
    if (auto ok = check_status("AX_IVPS_GdcWorkCreate", AX_IVPS_GdcWorkCreate(&handle)); !ok) {
        return std::unexpected(std::move(ok).error());
    }
    auto state = std::make_shared<const State>(ivps, handle); // destroys the work on any failure below
    GdcWork work{state};
    if (auto ok = work.reconfigure(attr); !ok) {
        return std::unexpected(std::move(ok).error());
    }
    return work;
}

std::expected<void, std::string> GdcWork::reconfigure(const GdcAttr& attr) const {
    auto sdk_attr = to_sdk(attr);
    if (!sdk_attr) {
        return std::unexpected(std::move(sdk_attr).error());
    }
    return check_status("AX_IVPS_GdcWorkAttrSet", AX_IVPS_GdcWorkAttrSet(state_->handle, &*sdk_attr));
}

std::expected<void, std::string> GdcWork::run(const Frame& src, Frame& dst) const {
    const auto s = source_of("AX_IVPS_GdcWorkRun", src);
    if (!s) {
        return std::unexpected(s.error());
    }
    AX_VIDEO_FRAME_T d = sdk::to_sdk(dst);
    return check_status("AX_IVPS_GdcWorkRun", AX_IVPS_GdcWorkRun(state_->handle, &*s, &d));
}

// --- Point queries and LDCH -------------------------------------------------------------

namespace {

using FisheyeQuery = AX_S32 (*)(AX_IVPS_POINT_NICE_T*, const AX_IVPS_POINT_NICE_T*, AX_U16, AX_U16, AX_U8,
                                const AX_IVPS_FISHEYE_ATTR_T*);

[[nodiscard]] std::expected<PointF, std::string> fisheye_query(
    std::string_view call, FisheyeQuery fn, PointF in, std::uint16_t w, std::uint16_t h, std::uint8_t region,
    const FisheyeAttr& attr) {
    const auto a = to_sdk(attr);
    if (!a) {
        return std::unexpected(a.error());
    }
    const AX_IVPS_POINT_NICE_T from{in.x, in.y};
    AX_IVPS_POINT_NICE_T to{};
    return check_status(call, fn(&to, &from, w, h, region, &*a)).transform([&to] { return PointF{to.fX, to.fY}; });
}

[[nodiscard]] std::expected<AX_IVPS_LDCH_ATTR_T, std::string> to_sdk(const LdchAttr& a) {
    // Ranges from the SDK header: horizontal/vertical offset [-1023, 1023];
    // radius, offset_left and offset_right are cross-field against the
    // source picture, checked here since the fields are self-contained.
    const double max_radius = 0.75 * std::max(a.src_width, a.src_height);
    if (auto err = first_error(
            ranged("LDCH horizontal offset", a.horizontal_offset, -1023, 1023),
            ranged("LDCH vertical offset", a.vertical_offset, -1023, 1023),
            ranged("LDCH radius", a.radius, 0, static_cast<std::int64_t>(max_radius)),
            ranged("LDCH left offset", a.offset_left, 0, a.src_width),
            ranged("LDCH right offset", a.offset_right, 0, a.src_width))) {
        return std::unexpected(*std::move(err));
    }
    return AX_IVPS_LDCH_ATTR_T{a.horizontal_offset, a.vertical_offset, a.radius,       a.src_width, a.src_height,
                               a.offset_left,        a.offset_right,   a.dst_width,    a.dst_height};
}

} // namespace

std::expected<PointF, std::string> fisheye_source_of(
    PointF output, std::uint16_t input_width, std::uint16_t input_height, std::uint8_t region, const FisheyeAttr& attr) {
    return fisheye_query(
        "AX_IVPS_FisheyePointQueryDst2Src", AX_IVPS_FisheyePointQueryDst2Src, output, input_width, input_height,
        region, attr);
}

std::expected<PointF, std::string> fisheye_output_of(
    PointF source, std::uint16_t input_width, std::uint16_t input_height, std::uint8_t region, const FisheyeAttr& attr) {
    return fisheye_query(
        "AX_IVPS_FisheyePointQuerySrc2Dst", AX_IVPS_FisheyePointQuerySrc2Dst, source, input_width, input_height,
        region, attr);
}

std::expected<PointF, std::string> ldch_source_of(PointF output, const LdchAttr& attr) {
    const auto a = to_sdk(attr);
    if (!a) {
        return std::unexpected(a.error());
    }
    const AX_IVPS_POINT_NICE_T dst{output.x, output.y};
    AX_IVPS_POINT_NICE_T src{};
    return check_status("AX_IVPS_LDCH_PointQueryDst2Src", AX_IVPS_LDCH_PointQueryDst2Src(&dst, &src, &*a))
        .transform([&src] { return PointF{src.fX, src.fY}; });
}

} // namespace axera::ivps
