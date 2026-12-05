#include <axera/dsp/core.hpp>
#include <axera/dsp/cv.hpp>
#include <axera/dsp/status.hpp>
#include <axera/frame/format.hpp>
#include <axera/frame/frame.hpp>
#include <axera/sys/cmm.hpp>
#include <axera/sys/module_init.hpp>
#include <axera/sys/sys.hpp>

#include <algorithm>
#include <array>
#include <bit>
#include <complex>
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

#include <ax_dsp_cv_api.h>

namespace axera::dsp {

namespace {

static_assert(AX_DSP_CV_RESIZE_INNER_TYPE_BILINEAR == static_cast<int>(Interpolation::bilinear));
static_assert(AX_DSP_CV_RESIZE_INNER_TYPE_NEAREST == static_cast<int>(Interpolation::nearest));
static_assert(AX_DSP_CV_SAD_MODE_MB_16X16 == 0 && AX_DSP_CV_SAD_MODE_MB_8X8 == 1 && AX_DSP_CV_SAD_MODE_MB_4X4 == 2);

/// Rotation codes as the firmware implements them: 1 turns clockwise, 3
/// counter-clockwise. The header's "0:90 1:270" is wrong: 0 produces a
/// garbled copy and 2 is refused (measured).
constexpr int rotate_clockwise        = 1;
constexpr int rotate_counterclockwise = 3;

/// The operator library's context calls need at least this much (measured:
/// the same for every size from 1x1 to 2048x2048).
constexpr std::uint32_t dft_context_bytes = 100U * 1024U;
// DFT_Run writes about 180 KiB from the destination whatever the shape
// (measured on AX650, 183808 bytes at most); see DftOutput.
constexpr std::uint32_t dft_output_floor_bytes = 256U * 1024U;

/// MAP and SAD process rows in 64-byte vectors: other widths make the DSP
/// fail the operator and leave the library wedged (measured with 8..100).
/// The raw8 packer refuses other widths itself.
constexpr std::uint32_t vector_bytes = 64;

[[nodiscard]] AX_MEM_INFO_T mem(const Plane& p) noexcept {
    // The library addresses operands physically; it never touches the
    // virtual field (planes of frames have no CPU mapping to put there).
    const std::uint64_t extent = std::uint64_t{p.stride()} * (p.rows() - 1) + p.row_bytes();
    return {std::to_underlying(p.phys()), 0, static_cast<AX_U32>(extent)};
}

[[nodiscard]] AX_U64 phys(const Plane& p) noexcept { return std::to_underlying(p.phys()); }

/// Operator arguments are `int`; every dimension and stride passes through here.
[[nodiscard]] bool fits_int(std::uint32_t v) noexcept { return v <= static_cast<std::uint32_t>(std::numeric_limits<int>::max()); }

[[nodiscard]] bool fits_int(const Plane& p) noexcept { return fits_int(p.row_bytes()) && fits_int(p.rows()) && fits_int(p.stride()); }

[[nodiscard]] int i(std::uint32_t v) noexcept { return static_cast<int>(v); }

[[nodiscard]] std::expected<void, std::string> require(bool ok, std::string_view op, std::string_view what) {
    if (ok) {
        return {};
    }
    return std::unexpected(std::format("{}: {}", op, what));
}

template <Caching C>
[[nodiscard]] std::shared_ptr<const void> keep(const CmmBuffer<C>& buffer) {
    return std::make_shared<const CmmBuffer<C>>(buffer);
}

[[nodiscard]] bool plain_8bit(const Frame& frame) noexcept {
    return frame.meta().compression.mode() == Compression::Mode::none;
}

[[nodiscard]] bool fits_frame_plane(const FramePlane& plane, std::uint32_t row_bytes, std::uint32_t rows) noexcept {
    return row_bytes > 0 && rows > 0 && plane.stride >= row_bytes &&
           std::uint64_t{plane.stride} * (rows - 1) + row_bytes <= plane.bytes;
}

ModuleRegistry& cv_registry(CoreId id) noexcept {
    static std::array<ModuleRegistry, 2> instances;
    return instances.at(std::to_underlying(id));
}

} // namespace

// --- Operands --------------------------------------------------------------------------

template <Caching C>
std::optional<Plane> Plane::of(const CmmBuffer<C>& buffer, std::uint32_t row_bytes, std::uint32_t rows, std::uint32_t stride) {
    if (row_bytes == 0 || rows == 0 || stride < row_bytes) {
        return std::nullopt;
    }
    const std::uint64_t extent = std::uint64_t{stride} * (rows - 1) + row_bytes;
    if (extent > buffer.size()) {
        return std::nullopt;
    }
    return Plane{buffer.phys(), row_bytes, rows, stride, keep(buffer)};
}

std::optional<Plane> Plane::of(const Frame& gray) {
    if (gray.format() != PixelFormat::yuv400 || gray.planes().empty() || !plain_8bit(gray)) {
        return std::nullopt;
    }
    const FramePlane& p = gray.planes()[0];
    if (!fits_frame_plane(p, gray.width(), gray.height())) {
        return std::nullopt;
    }
    return Plane{p.phys, gray.width(), gray.height(), p.stride, std::make_shared<const Frame>(gray)};
}

template <Caching C>
std::optional<Nv12> Nv12::in(const CmmBuffer<C>& buffer, std::uint32_t width, std::uint32_t height, std::uint32_t stride) {
    if (width == 0 || height == 0 || ((width | height) & 1U) != 0 || stride < width) {
        return std::nullopt;
    }
    const std::uint64_t luma_bytes = std::uint64_t{stride} * height;
    if (luma_bytes > buffer.size() || std::uint64_t{stride} * (height / 2 - 1) + width > buffer.size() - luma_bytes) {
        return std::nullopt;
    }
    auto owner = keep(buffer);
    return Nv12{Plane{buffer.phys(), width, height, stride, owner},
                Plane{PhysAddr{std::to_underlying(buffer.phys()) + luma_bytes}, width, height / 2, stride, owner}};
}

std::optional<Nv12> Nv12::of(const Frame& frame) {
    if (frame.format() != PixelFormat::yuv420_semiplanar || frame.planes().size() != 2 || !plain_8bit(frame)) {
        return std::nullopt;
    }
    const FramePlane& y  = frame.planes()[0];
    const FramePlane& uv = frame.planes()[1];
    const std::uint32_t w = frame.width();
    const std::uint32_t h = frame.height();
    if (((w | h) & 1U) != 0 || y.stride != uv.stride || !fits_frame_plane(y, w, h) ||
        !fits_frame_plane(uv, w, h / 2)) {
        return std::nullopt;
    }
    auto owner = std::make_shared<const Frame>(frame);
    return Nv12{Plane{y.phys, w, h, y.stride, owner}, Plane{uv.phys, w, h / 2, uv.stride, owner}};
}

std::optional<Planar3> Planar3::of(Plane first, Plane second, Plane third) {
    if (!first.same_shape(second) || !first.same_shape(third) || first.stride() != second.stride() ||
        first.stride() != third.stride()) {
        return std::nullopt;
    }
    return Planar3{std::move(first), std::move(second), std::move(third)};
}

template <Caching C>
std::optional<Lut> Lut::of(const CmmBuffer<C>& buffer) {
    if (buffer.size() < 256) {
        return std::nullopt;
    }
    return Lut{buffer.phys(), keep(buffer)};
}

template std::optional<Plane> Plane::of(const CmmBuffer<Caching::uncached>&, std::uint32_t, std::uint32_t, std::uint32_t);
template std::optional<Plane> Plane::of(const CmmBuffer<Caching::cached>&, std::uint32_t, std::uint32_t, std::uint32_t);
template std::optional<Nv12> Nv12::in(const CmmBuffer<Caching::uncached>&, std::uint32_t, std::uint32_t, std::uint32_t);
template std::optional<Nv12> Nv12::in(const CmmBuffer<Caching::cached>&, std::uint32_t, std::uint32_t, std::uint32_t);
template std::optional<Lut> Lut::of(const CmmBuffer<Caching::uncached>&);
template std::optional<Lut> Lut::of(const CmmBuffer<Caching::cached>&);

// --- Cv ------------------------------------------------------------------------------------

std::expected<Cv, std::string> Cv::attach(const Core& core) {
    const int id = std::to_underlying(core.id());
    auto use     = core.id() == CoreId::dsp0
                       ? acquire_module(
                         cv_registry(core.id()), core.sys(), "AX_DSP_CV_Init", [id] { return AX_DSP_CV_Init(id); },
                         +[]() -> std::int32_t { return AX_DSP_CV_Exit(0); }, "AX_DSP_CV_Exit")
                       : acquire_module(
                         cv_registry(core.id()), core.sys(), "AX_DSP_CV_Init", [id] { return AX_DSP_CV_Init(id); },
                         +[]() -> std::int32_t { return AX_DSP_CV_Exit(1); }, "AX_DSP_CV_Exit");
    if (!use) {
        return std::unexpected(std::move(use).error());
    }
    return Cv{core, std::move(*use)};
}

namespace {

/// Geometry of a resize in the library's terms: luma dimensions, one stride.
struct ResizeGeometry {
    std::uint32_t src_w, src_h, src_stride, dst_w, dst_h, dst_stride;
};

[[nodiscard]] std::expected<void, std::string> resize_all(
    int id, int format, std::array<AX_MEM_INFO_T, 3> in, std::array<AX_MEM_INFO_T, 3> out, ResizeGeometry g,
    Interpolation interpolation) {
    AX_DSP_CV_RESIZE_PARAM_T param{format,    i(g.src_h), i(g.src_w),         i(g.src_stride),
                                   i(g.dst_h), i(g.dst_w), i(g.dst_stride), static_cast<int>(interpolation)};
    return check_cv("AX_DSP_CV_ResizeAll", AX_DSP_CV_ResizeAll(id, in.data(), out.data(), &param));
}

} // namespace

std::expected<void, std::string>
    Cv::resize(const Nv12& src, const Nv12& dst, Interpolation interpolation, Nv12Planes planes) const {
    if (auto ok = require(fits_int(src.luma()) && fits_int(dst.luma()), "resize", "dimensions exceed int"); !ok) {
        return ok;
    }
    const int id = std::to_underlying(core_.id());
    const ResizeGeometry g{src.width(), src.height(), src.stride(), dst.width(), dst.height(), dst.stride()};
    switch (planes) {
    case Nv12Planes::both:
        return resize_all(id, AX_DSP_CV_FORMAT_NV12, {mem(src.luma()), mem(src.chroma()), {}},
                          {mem(dst.luma()), mem(dst.chroma()), {}}, g, interpolation);
    case Nv12Planes::luma:
        return resize_all(id, AX_DSP_CV_FORMAT_Y8, {mem(src.luma()), {}, {}}, {mem(dst.luma()), {}, {}}, g,
                          interpolation);
    case Nv12Planes::chroma:
        // UV8 takes the image's luma dimensions (measured).
        return resize_all(id, AX_DSP_CV_FORMAT_UV8, {mem(src.chroma()), {}, {}}, {mem(dst.chroma()), {}, {}}, g,
                          interpolation);
    }
    std::unreachable();
}

std::expected<void, std::string> Cv::resize(const Plane& src, const Plane& dst, Interpolation interpolation) const {
    if (auto ok = require(fits_int(src) && fits_int(dst), "resize", "dimensions exceed int"); !ok) {
        return ok;
    }
    return resize_all(
        std::to_underlying(core_.id()), AX_DSP_CV_FORMAT_Y8, {mem(src), {}, {}}, {mem(dst), {}, {}},
        {src.row_bytes(), src.rows(), src.stride(), dst.row_bytes(), dst.rows(), dst.stride()}, interpolation);
}

namespace {

[[nodiscard]] std::expected<void, std::string> cvt(
    int id, int format, std::array<AX_MEM_INFO_T, 3> in, std::array<AX_MEM_INFO_T, 3> out, std::uint32_t width,
    std::uint32_t height, std::uint32_t src_stride, std::uint32_t src_stride_uv, std::uint32_t dst_stride) {
    AX_DSP_CV_CVTCOLOR_PARAM_T param{i(height), i(width), i(src_stride), i(src_stride_uv), i(dst_stride)};
    return check_cv("AX_DSP_CV_CvtColor", AX_DSP_CV_CvtColor(id, format, in.data(), out.data(), &param));
}

} // namespace

std::expected<void, std::string> Cv::to_yuyv(const Nv12& src, const Plane& dst) const {
    if (auto ok = require(
            fits_int(src.luma()) && fits_int(dst) && dst.row_bytes() == 2 * src.width() && dst.rows() == src.height(),
            "to_yuyv", "destination must be 2*width bytes by height rows");
        !ok) {
        return ok;
    }
    return cvt(std::to_underlying(core_.id()), AX_DSP_CV_CVTCOLOR_NV12_YUYV, {mem(src.luma()), mem(src.chroma()), {}},
               {mem(dst), {}, {}}, src.width(), src.height(), src.stride(), src.stride(), dst.stride());
}

std::expected<void, std::string> Cv::yuv444_to_rgbx(const Planar3& yuv, const Plane& dst) const {
    const Plane& y = yuv.first();
    if (auto ok = require(
            fits_int(y) && fits_int(dst) && dst.row_bytes() == 4 * y.row_bytes() && dst.rows() == y.rows(),
            "yuv444_to_rgbx", "destination must be 4*width bytes by height rows");
        !ok) {
        return ok;
    }
    return cvt(std::to_underlying(core_.id()), AX_DSP_CV_CVTCOLOR_YUV444_RGBX,
               {mem(y), mem(yuv.second()), mem(yuv.third())}, {mem(dst), {}, {}}, y.row_bytes(), y.rows(), y.stride(),
               yuv.second().stride(), dst.stride());
}

std::expected<void, std::string> Cv::deinterleave(const Plane& packed, const Planar3& planes) const {
    const Plane& p = planes.first();
    if (auto ok = require(
            fits_int(p) && fits_int(packed) && packed.row_bytes() == 3 * p.row_bytes() && packed.rows() == p.rows(),
            "deinterleave", "packed plane must be 3*width bytes by height rows");
        !ok) {
        return ok;
    }
    return cvt(std::to_underlying(core_.id()), AX_DSP_CV_CVTCOLOR_RGB_DEINTERLEAVE, {mem(packed), {}, {}},
               {mem(p), mem(planes.second()), mem(planes.third())}, p.row_bytes(), p.rows(), packed.stride(),
               packed.stride(), p.stride());
}

std::expected<void, std::string> Cv::interleave(const Planar3& planes, const Plane& packed) const {
    const Plane& p = planes.first();
    if (auto ok = require(
            fits_int(p) && fits_int(packed) && packed.row_bytes() == 3 * p.row_bytes() && packed.rows() == p.rows(),
            "interleave", "packed plane must be 3*width bytes by height rows");
        !ok) {
        return ok;
    }
    return cvt(std::to_underlying(core_.id()), AX_DSP_CV_CVTCOLOR_RGB_INTERLEAVE,
               {mem(p), mem(planes.second()), mem(planes.third())}, {mem(packed), {}, {}}, p.row_bytes(), p.rows(),
               p.stride(), p.stride(), packed.stride());
}

std::expected<void, std::string> Cv::pack_raw8(const Plane& raw, const Nv12& dst) const {
    if (auto ok = require(
            fits_int(raw) && fits_int(dst.luma()) && raw.row_bytes() % (3 * vector_bytes) == 0 &&
                dst.width() == raw.row_bytes() / 3 * 2 && dst.height() == raw.rows(),
            "pack_raw8", "raw must be a multiple of 192 bytes wide (3n); destination 2n wide and as tall");
        !ok) {
        return ok;
    }
    return cvt(std::to_underlying(core_.id()), AX_DSP_CV_CVTCOLOR_AX_BAYER_RAW_8BPP_YUV, {mem(raw), {}, {}},
               {mem(dst.luma()), mem(dst.chroma()), {}}, raw.row_bytes(), raw.rows(), raw.stride(), raw.stride(),
               dst.stride());
}

std::expected<void, std::string> Cv::join(const Plane& left, const Plane& right, const Plane& dst) const {
    if (auto ok = require(
            fits_int(left) && fits_int(dst) && left.same_shape(right) && left.row_bytes() % 2 == 0 &&
                left.stride() == left.row_bytes() && right.stride() == right.row_bytes() &&
                dst.row_bytes() == 2 * left.row_bytes() && dst.rows() == left.rows(),
            "join", "halves must share a tightly packed, even-width shape; destination twice as wide");
        !ok) {
        return ok;
    }
    AX_DSP_CV_JOINTLR_PARAM_T param{phys(left),
                                    phys(right),
                                    phys(dst),
                                    i(left.row_bytes() / 2),
                                    i(right.row_bytes() / 2),
                                    i(left.rows()),
                                    i(left.stride()),
                                    i(right.stride()),
                                    i(dst.stride())};
    return check_cv("AX_DSP_CV_JointLR", AX_DSP_CV_JointLR(std::to_underlying(core_.id()), &param));
}

std::expected<void, std::string> Cv::disparity(
    const Plane& left, const Plane& right, const Plane& dst, SadWindow window, std::uint8_t max_disparity) const {
    if (auto ok = require(
            fits_int(left) && fits_int(right) && fits_int(dst) && left.same_shape(right) && left.same_shape(dst) &&
                left.row_bytes() % vector_bytes == 0,
            "disparity", "left, right and destination must share a shape, a multiple of 64 bytes wide");
        !ok) {
        return ok;
    }
    AX_DSP_CV_SAD_PARAM_T param{phys(left),
                                phys(right),
                                phys(dst),
                                i(left.row_bytes()),
                                i(left.rows()),
                                i(left.stride()),
                                i(right.stride()),
                                i(dst.stride()),
                                static_cast<int>(std::to_underlying(window)),
                                static_cast<int>(max_disparity)};
    return check_cv("AX_DSP_CV_SAD", AX_DSP_CV_SAD(std::to_underlying(core_.id()), &param));
}

namespace {

[[nodiscard]] AX_DSP_CV_IMAGE_T u8_image(const Plane& p) noexcept {
    AX_DSP_CV_IMAGE_T im{};
    im.au64PhyAddr[0] = std::to_underlying(p.phys());
    im.au32Stride[0]  = p.stride();
    im.u32Width       = p.row_bytes();
    im.u32Height      = p.rows();
    im.enType         = AX_DSP_CV_IMAGE_TYPE_U8C1;
    return im;
}

[[nodiscard]] AX_DSP_CV_SAD_MODE_E sad_mode(SadBlock block) noexcept {
    switch (block) {
    case SadBlock::b16: return AX_DSP_CV_SAD_MODE_MB_16X16;
    case SadBlock::b8: return AX_DSP_CV_SAD_MODE_MB_8X8;
    case SadBlock::b4: return AX_DSP_CV_SAD_MODE_MB_4X4;
    }
    std::unreachable();
}

} // namespace

std::expected<void, std::string> Cv::block_sad(
    const Plane& a, const Plane& b, SadBlock block, SadThreshold threshold, const Plane& sad,
    const Plane& thresholded) const {
    const std::uint32_t n = std::to_underlying(block);
    if (auto ok = require(
            a.same_shape(b) && a.row_bytes() % n == 0 && a.rows() % n == 0 && sad.row_bytes() == a.row_bytes() / n &&
                sad.rows() == a.rows() / n && sad.same_shape(thresholded),
            "block_sad", "inputs must share a shape divisible by the block; outputs one byte per block");
        !ok) {
        return ok;
    }
    AX_DSP_CV_SAD_EX_PARAM_T param{};
    param.stSrc1    = u8_image(a);
    param.stSrc2    = u8_image(b);
    param.stSad     = u8_image(sad);
    param.stThr     = u8_image(thresholded);
    param.stSadCtrl = {sad_mode(block), AX_DSP_CV_SAD_OUT_CTRL_8BIT_BOTH, threshold.threshold, threshold.at_or_below,
                       threshold.above};
    return check_cv("AX_DSP_CV_SAD_EX", AX_DSP_CV_SAD_EX(std::to_underlying(core_.id()), &param));
}

std::expected<void, std::string> Cv::lookup(const Plane& src, const Lut& table, const Plane& dst) const {
    if (auto ok = require(
            fits_int(src) && fits_int(dst) && src.same_shape(dst) && src.row_bytes() % vector_bytes == 0, "lookup",
            "source and destination must share a shape, a multiple of 64 bytes wide");
        !ok) {
        return ok;
    }
    AX_DSP_CV_MAP_PARAM_T param{phys(src),         std::to_underlying(table.phys()), phys(dst),
                                i(src.row_bytes()), i(src.rows()),                   i(src.stride()),
                                i(dst.stride()),    0};
    return check_cv("AX_DSP_CV_MAP", AX_DSP_CV_MAP(std::to_underlying(core_.id()), &param));
}

std::expected<void, std::string> Cv::copy(const Plane& src, const Plane& dst) const {
    if (auto ok = require(fits_int(src) && fits_int(dst) && src.same_shape(dst), "copy", "shapes differ"); !ok) {
        return ok;
    }
    AX_DSP_CV_COPY_PARAM_T param{phys(src),           phys(dst),     i(src.stride()), i(dst.stride()),
                                 i(src.row_bytes()), i(src.rows()), 0};
    return check_cv("AX_DSP_CV_COPY", AX_DSP_CV_COPY(std::to_underlying(core_.id()), &param));
}

std::expected<void, std::string>
    Cv::copy_window(const Nv12& src, Window window, const Nv12& dst, std::uint32_t x, std::uint32_t y) const {
    const auto inside = [](std::uint32_t at, std::uint32_t len, std::uint32_t limit) {
        return at <= limit && len <= limit - at;
    };
    if (auto ok = require(
            fits_int(src.luma()) && fits_int(dst.luma()) && ((x | y) & 1U) == 0 &&
                inside(window.x(), window.width(), src.width()) && inside(window.y(), window.height(), src.height()) &&
                inside(x, window.width(), dst.width()) && inside(y, window.height(), dst.height()),
            "copy_window", "window must lie inside the source and, at an even (x, y), inside the destination");
        !ok) {
        return ok;
    }
    AX_DSP_CV_NV12COPY_PARAM_T param{phys(src.luma()),
                                     phys(src.chroma()),
                                     phys(dst.luma()),
                                     phys(dst.chroma()),
                                     i(src.height()),
                                     i(src.stride()),
                                     i(dst.width()),
                                     i(dst.height()),
                                     i(dst.stride()),
                                     i(window.x()),
                                     i(window.y()),
                                     i(window.width()),
                                     i(window.height()),
                                     i(x),
                                     i(y),
                                     0};
    return check_cv("AX_DSP_CV_NV12COPY", AX_DSP_CV_NV12COPY(std::to_underlying(core_.id()), &param));
}

std::expected<void, std::string> Cv::rotate(const Nv12& src, const Nv12& dst, Rotation rotation) const {
    if (auto ok = require(
            fits_int(src.luma()) && fits_int(dst.luma()) && dst.width() == src.height() && dst.height() == src.width(),
            "rotate", "destination must be the source's size transposed");
        !ok) {
        return ok;
    }
    AX_DSP_CV_NV12Rotate_PARAM_T param{phys(src.luma()),
                                       phys(src.chroma()),
                                       phys(dst.luma()),
                                       phys(dst.chroma()),
                                       i(src.width()),
                                       i(src.height()),
                                       i(src.stride()),
                                       i(src.stride()),
                                       i(dst.stride()),
                                       i(dst.stride()),
                                       rotation == Rotation::clockwise_90 ? rotate_clockwise : rotate_counterclockwise};
    return check_cv("AX_DSP_CV_NV12Rotate", AX_DSP_CV_NV12Rotate(std::to_underlying(core_.id()), &param));
}

// --- DftPlan -------------------------------------------------------------------------------

std::expected<DftPlan, std::string> DftPlan::create(const Cv& cv, DftShape shape, std::string_view label) {
    auto context = UncachedBuffer::allocate(cv.core().sys(), dft_context_bytes, label);
    if (!context) {
        return std::unexpected(std::move(context).error());
    }
    AX_DSP_CV_DFT_INIT_PARAM_T param{i(length(shape.width)), i(length(shape.height)), 0,
                                     std::to_underlying(context->phys()), context->size()};
    if (auto ok = check_cv("AX_DSP_CV_DFT_Init", AX_DSP_CV_DFT_Init(std::to_underlying(cv.core().id()), &param)); !ok) {
        return std::unexpected(std::move(ok).error());
    }
    return DftPlan{cv, shape, *context};
}

std::span<const std::byte> DftOutput::bytes() const noexcept {
    return std::as_const(buffer_).bytes().first(std::size_t{8} * length(shape_.width) * length(shape_.height));
}

std::optional<std::complex<float>> DftOutput::at(std::uint32_t u, std::uint32_t v) const noexcept {
    const std::uint32_t w = length(shape_.width);
    if (u >= w || v >= length(shape_.height)) {
        return std::nullopt;
    }
    std::array<std::byte, 8> cell{};
    std::ranges::copy(bytes().subspan((std::size_t{v} * w + u) * 8, 8), cell.begin());
    const auto c = std::bit_cast<std::array<float, 2>>(cell);
    return std::complex<float>{c[0], c[1]};
}

std::expected<DftOutput, std::string> DftPlan::output(std::string_view label) const {
    const std::uint64_t result = std::uint64_t{8} * length(shape_.width) * length(shape_.height);
    if (result > std::numeric_limits<std::uint32_t>::max()) {
        return std::unexpected(std::format("dft output of {} bytes does not fit a CMM allocation", result));
    }
    const auto size = std::max(static_cast<std::uint32_t>(result), dft_output_floor_bytes);
    return UncachedBuffer::allocate(cv_.core().sys(), size, label).transform([this](UncachedBuffer b) {
        return DftOutput{shape_, std::move(b)};
    });
}

std::expected<void, std::string> DftPlan::run(const Plane& src, DftOutput& dst) const {
    const std::uint32_t w = length(shape_.width);
    const std::uint32_t h = length(shape_.height);
    constexpr std::uint32_t stride_limit = std::numeric_limits<AX_U16>::max();
    if (auto ok = require(dst.shape() == shape_, "dft", "destination made for another shape"); !ok) {
        return ok;
    }
    if (auto ok = require(src.row_bytes() == w && src.rows() == h && src.stride() <= stride_limit, "dft",
                          "source must be W x H bytes with a stride < 64 KiB");
        !ok) {
        return ok;
    }
    AX_DSP_CV_DFT_RUN_PARAM_T param{phys(src),
                                    std::to_underlying(dst.buffer_.phys()),
                                    std::to_underlying(context_.phys()),
                                    static_cast<AX_U16>(w),
                                    static_cast<AX_U16>(h),
                                    static_cast<AX_U16>(src.stride()),
                                    static_cast<AX_U16>(w),
                                    static_cast<AX_U16>(h),
                                    static_cast<AX_U16>(8 * w),
                                    context_.size()};
    return check_cv("AX_DSP_CV_DFT_Run", AX_DSP_CV_DFT_Run(std::to_underlying(cv_.core().id()), &param));
}

} // namespace axera::dsp
