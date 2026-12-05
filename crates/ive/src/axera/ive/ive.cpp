#include <axera/engine/engine.hpp>
#include <axera/frame/format.hpp>
#include <axera/frame/frame.hpp>
#include <axera/frame/sdk.hpp>
#include <axera/ive/ive.hpp>
#include <axera/sys/cmm.hpp>
#include <axera/sys/module_init.hpp>
#include <axera/sys/status.hpp>
#include <axera/sys/sys.hpp>

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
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

#include <ax_ive_api.h>

namespace axera::ive {

namespace {

static_assert(static_cast<int>(ImageType::u64c1) == AX_IVE_IMAGE_TYPE_U64C1);
static_assert(static_cast<int>(Engine::mau) == AX_IVE_ENGINE_MAU);
static_assert(static_cast<int>(ThreshMode::ori_mid_ori) == AX_IVE_THRESH_MODE_ORI_MID_ORI);
static_assert(static_cast<int>(Narrowing::u16_to_u8) == AX_IVE_16BIT_TO_8BIT_MODE_U16_TO_U8);
static_assert(static_cast<int>(IntegOutput::squared_sum) == AX_IVE_INTEG_OUT_CTRL_SQSUM);
static_assert(static_cast<int>(MatrixType::bfloat16) == AX_IVE_MAU_DT_BFLOAT16);

[[nodiscard]] constexpr AX_BOOL ax_bool(bool b) noexcept { return b ? AX_TRUE : AX_FALSE; }

// --- Element layouts ----------------------------------------------------------------

constexpr PlaneFormat p8{8, 0, 0};
constexpr std::array kC1_8{p8};
constexpr std::array kC1_16{PlaneFormat{16, 0, 0}};
constexpr std::array kC1_24{PlaneFormat{24, 0, 0}};
constexpr std::array kC1_32{PlaneFormat{32, 0, 0}};
constexpr std::array kC1_64{PlaneFormat{64, 0, 0}};
constexpr std::array kSp420{p8, PlaneFormat{8, 0, 1}};
constexpr std::array kSp422{p8, p8};
constexpr std::array kP420{p8, PlaneFormat{8, 1, 1}, PlaneFormat{8, 1, 1}};
constexpr std::array kP422{p8, PlaneFormat{8, 1, 0}, PlaneFormat{8, 1, 0}};
constexpr std::array kPlanar3{p8, p8, p8};

[[nodiscard]] std::span<const PlaneFormat> planes_of(ImageType t) noexcept {
    switch (t) {
    case ImageType::u8c1:
    case ImageType::s8c1: return kC1_8;
    case ImageType::yuv420sp: return kSp420;
    case ImageType::yuv422sp:
    case ImageType::s8c2_planar: return kSp422;
    case ImageType::yuv420p: return kP420;
    case ImageType::yuv422p: return kP422;
    case ImageType::s8c2_package:
    case ImageType::s16c1:
    case ImageType::u16c1: return kC1_16;
    case ImageType::u8c3_package: return kC1_24;
    case ImageType::u8c3_planar: return kPlanar3;
    case ImageType::s32c1:
    case ImageType::u32c1: return kC1_32;
    case ImageType::s64c1:
    case ImageType::u64c1: return kC1_64;
    }
    return kC1_8;
}

struct PlanePlacement {
    std::uint32_t stride;
    std::uint64_t offset;
};

/// Plane strides/offsets of a `type` image with luma stride `stride`, and
/// its total size.
[[nodiscard]] std::pair<std::vector<PlanePlacement>, std::uint64_t>
    place(ImageType type, std::uint32_t height, std::uint32_t stride) {
    std::vector<PlanePlacement> planes;
    std::uint64_t offset = 0;
    for (const PlaneFormat& p : planes_of(type)) {
        const std::uint32_t pstride   = stride >> p.horizontal_shift;
        const std::uint64_t rows      = (std::uint64_t{height} + (1U << p.vertical_shift) - 1U) >> p.vertical_shift;
        const std::uint64_t row_bytes = std::uint64_t{pstride} * p.bits_per_pixel / 8U;
        if (rows > (UINT32_MAX - offset) / row_bytes) {
            return {std::move(planes), std::uint64_t{UINT32_MAX} + 1U};
        }
        planes.push_back({pstride, offset});
        offset += row_bytes * rows;
    }
    return {std::move(planes), offset};
}

[[nodiscard]] AX_IVE_IMAGE_T to_sdk(const Image& image) {
    AX_IVE_IMAGE_T out{};
    out.u32Width  = image.width();
    out.u32Height = image.height();
    out.enType    = static_cast<AX_IVE_IMAGE_TYPE_E>(std::to_underlying(image.type()));
    const auto [planes, total] = place(image.type(), image.height(), image.stride());
    const std::span phys{out.au64PhyAddr};
    const std::span vir{out.au64VirAddr};
    const std::span stride{out.au32Stride};
    const auto vir_base = reinterpret_cast<std::uintptr_t>(image.bytes().data());
    for (std::size_t i = 0; i < planes.size(); ++i) {
        phys[i]   = std::to_underlying(image.phys()) + planes[i].offset;
        vir[i]    = vir_base + planes[i].offset;
        stride[i] = planes[i].stride;
    }
    return out;
}

/// A frame as an IVE image in its global format.
[[nodiscard]] AX_IVE_IMAGE_T to_sdk(const Frame& frame) {
    const AX_VIDEO_FRAME_T f = sdk::to_sdk(frame);
    AX_IVE_IMAGE_T out{};
    out.u32Width   = f.u32Width;
    out.u32Height  = f.u32Height;
    out.enGlbType  = f.enImgFormat;
    std::ranges::copy(f.u64PhyAddr, std::span{out.au64PhyAddr}.begin());
    std::ranges::copy(f.u64VirAddr, std::span{out.au64VirAddr}.begin());
    // IVE strides are pixels, unlike the frame's byte pitch in `f`.
    const std::span stride{out.au32Stride};
    for (std::size_t i = 0; i < frame.planes().size() && i < stride.size(); ++i) {
        stride[i] = frame.planes()[i].stride;
    }
    return out;
}

[[nodiscard]] AX_IVE_MEM_INFO_T to_sdk(const Memory& m) noexcept {
    return {std::to_underlying(m.phys()), reinterpret_cast<std::uintptr_t>(m.bytes().data()),
            static_cast<AX_U32>(m.bytes().size())};
}

[[nodiscard]] AX_IVE_DATA_T to_sdk(const Data& d) noexcept {
    AX_IVE_DATA_T out{};
    out.u64PhyAddr = std::to_underlying(d.memory().phys());
    out.u64VirAddr = reinterpret_cast<std::uintptr_t>(d.memory().bytes().data());
    out.u32Stride  = d.stride();
    out.u32Width   = d.width();
    out.u32Height  = d.height();
    return out;
}

[[nodiscard]] AX_IVE_RECT_U16_T to_sdk(const Box& b) noexcept { return {b.x, b.y, b.width, b.height}; }

// Real-valued parameters meet the SDK's fixed point here, and only here.
[[nodiscard]] std::expected<std::int64_t, std::string>
    fixed(std::string_view what, double value, double scale, std::int64_t lo, std::int64_t hi) {
    if (!std::isfinite(value)) {
        return std::unexpected(std::format("{} is not finite", what));
    }
    const std::int64_t q = std::llround(value * scale);
    if (q < lo || q > hi) {
        return std::unexpected(std::format(
            "{} = {} is outside [{}, {}]", what, value, static_cast<double>(lo) / scale, static_cast<double>(hi) / scale));
    }
    return q;
}

/// The error of the first failed result, in argument order.
template <typename... Results>
[[nodiscard]] std::optional<std::string> first_error(const Results&... results) {
    std::optional<std::string> error;
    ((error || results ? void() : void(error = results.error())), ...);
    return error;
}

template <typename T>
[[nodiscard]] std::expected<T, std::string> fixed_as(std::string_view what, double value, double scale, std::int64_t lo, std::int64_t hi) {
    return fixed(what, value, scale, lo, hi).transform([](std::int64_t q) { return static_cast<T>(q); });
}

[[nodiscard]] std::expected<std::array<AX_S6Q10, 25>, std::string> to_sdk(const Kernel& k) {
    std::array<AX_S6Q10, 25> out{};
    for (std::size_t i = 0; i < k.size(); ++i) {
        // S6Q10 in an int: sign, 6 integer and 10 fraction bits, [-64, 64).
        // The SDK samples' own masks use this whole range.
        auto q = fixed_as<AX_S6Q10>("kernel coefficient", k[i], 1024.0, -65536, 65535);
        if (!q) {
            return std::unexpected(std::move(q).error());
        }
        out[i] = *q;
    }
    return out;
}

[[nodiscard]] std::array<AX_U8, 25> to_sdk(const BinaryMask& m) noexcept {
    std::array<AX_U8, 25> out{};
    for (std::size_t i = 0; i < out.size(); ++i) {
        out[i] = m.test(i) ? AX_U8{255} : AX_U8{0};
    }
    return out;
}

[[nodiscard]] std::expected<AX_IVE_MAU_BLOB_T, std::string> to_sdk(const Tensor& t, std::vector<AX_S32>& shape) {
    if (t.shape.empty() || t.shape.size() > UINT8_MAX) {
        return std::unexpected(std::format("tensor of rank {}", t.shape.size()));
    }
    shape.assign(t.shape.begin(), t.shape.end());
    AX_IVE_MAU_BLOB_T out{};
    out.u64PhyAddr  = std::to_underlying(t.memory.phys());
    out.pVirAddr    = t.memory.bytes().data();
    out.pShape      = shape.data();
    out.u8ShapeSize = static_cast<AX_U8>(shape.size());
    out.enDataType  = static_cast<AX_IVE_MAU_DATA_TYPE_E>(std::to_underlying(t.type));
    return out;
}

ModuleRegistry& ive_registry() noexcept {
    static ModuleRegistry instance;
    return instance;
}

} // namespace

// --- Images -----------------------------------------------------------------------

std::optional<std::uint32_t> Image::pitch_of(ImageType type, std::uint32_t width) noexcept {
    // The SDK refuses strides that are not multiples of 16 elements, yet the
    // engine walks rows of `width` elements rounded up to 16 bytes (measured
    // on AX650: U16 at width 100 declared with stride 112 is walked at 104,
    // declared with 104 refused). Only widths where the two agree work.
    const std::uint64_t element = planes_of(type)[0].bits_per_pixel / 8U;
    if (width == 0 || element == 0) {
        return std::nullopt;
    }
    const std::uint64_t elements = (std::uint64_t{width} + 15U) / 16U * 16U;
    const std::uint64_t walked   = (std::uint64_t{width} * element + 15U) / 16U * 16U;
    if (walked != elements * element || elements > UINT32_MAX) {
        return std::nullopt;
    }
    return static_cast<std::uint32_t>(elements);
}

std::expected<Image, std::string>
    Image::allocate(const Sys& sys, ImageType type, std::uint32_t width, std::uint32_t height) {
    const auto pitch = pitch_of(type, width);
    if (!pitch || height == 0) {
        return std::unexpected(std::format("no IVE layout for a {}x{} image of type {}", width, height,
                                           std::to_underlying(type)));
    }
    const std::uint32_t stride = *pitch;
    const auto [planes, total] = place(type, height, stride);
    if (total > UINT32_MAX) {
        return std::unexpected(std::format("IVE image of {}x{} is larger than 4 GiB", width, height));
    }
    auto buffer = UncachedBuffer::allocate(sys, static_cast<std::uint32_t>(total), "libaxera_ive");
    if (!buffer) {
        return std::unexpected(std::move(buffer).error());
    }
    return Image{type, width, height, stride, buffer->phys(), buffer->bytes(),
                 std::make_shared<const UncachedBuffer>(*buffer)};
}

template <Caching C>
std::optional<Image>
    Image::view(const CmmBuffer<C>& buffer, ImageType type, std::uint32_t width, std::uint32_t height) {
    const auto pitch = pitch_of(type, width);
    if (!pitch || height == 0) {
        return std::nullopt;
    }
    const std::uint32_t stride = *pitch;
    const auto [planes, total] = place(type, height, stride);
    if (total > buffer.size()) {
        return std::nullopt;
    }
    CmmBuffer<C> copy = buffer;
    return Image{type, width, height, stride, buffer.phys(), copy.bytes().first(static_cast<std::size_t>(total)),
                 std::make_shared<const CmmBuffer<C>>(copy)};
}

template std::optional<Image>
    Image::view(const CmmBuffer<Caching::uncached>&, ImageType, std::uint32_t, std::uint32_t);
template std::optional<Image>
    Image::view(const CmmBuffer<Caching::cached>&, ImageType, std::uint32_t, std::uint32_t);

// --- Module and tasks ---------------------------------------------------------------

std::expected<Ive, std::string> Ive::acquire(const Sys& sys) {
    return acquire_module(
               ive_registry(), sys, "AX_IVE_Init", [] { return AX_IVE_Init(); },
               +[]() -> std::int32_t {
                   AX_IVE_Exit();
                   return 0;
               },
               "AX_IVE_Exit")
        .transform([&sys](std::shared_ptr<const void> use) { return Ive{sys, std::move(use)}; });
}

std::expected<Progress, std::string> Task::wait(Timeout timeout) const {
    // A blocking query returns QUERY_TIMEOUT on its own internal limit; ask
    // again until our deadline (as the SDK samples do, without one).
    using Clock         = std::chrono::steady_clock;
    const auto deadline = timeout == Timeout::forever()
                              ? Clock::time_point::max()
                              : Clock::now() + std::chrono::milliseconds{timeout.sdk_milliseconds()};
    for (;;) {
        AX_BOOL finished    = AX_FALSE;
        const AX_BOOL block = timeout == Timeout::poll() ? AX_FALSE : AX_TRUE;
        const AX_S32 status = AX_IVE_Query(handle_, &finished, block);
        if (status != AX_ERR_IVE_QUERY_TIMEOUT) {
            if (auto ok = check_status("AX_IVE_Query", status); !ok) {
                return std::unexpected(std::move(ok).error());
            }
            if (finished == AX_TRUE) {
                return Progress::finished;
            }
        }
        if (block == AX_FALSE || Clock::now() >= deadline) {
            return Progress::running;
        }
    }
}

std::expected<Progress, std::string> Task::poll() const {
    AX_BOOL finished = AX_FALSE;
    return check_status("AX_IVE_Query", AX_IVE_Query(handle_, &finished, AX_FALSE)).transform([&finished] {
        return finished == AX_TRUE ? Progress::finished : Progress::running;
    });
}

namespace {

/// Keepalives of every image and buffer a task touches.
template <typename... Parts>
[[nodiscard]] std::vector<std::shared_ptr<const void>> keep(const Parts&... parts) {
    std::vector<std::shared_ptr<const void>> out;
    out.reserve(sizeof...(parts));
    (out.push_back(parts.keepalive()), ...);
    return out;
}

} // namespace

#define AXERA_IVE_SUBMIT(call, keepalives, ...)                                                              \
    do {                                                                                                     \
        AX_IVE_HANDLE handle = 0;                                                                            \
        if (auto ok = check_status(#call, call(&handle, __VA_ARGS__, AX_FALSE)); !ok) { /* queued */         \
            return std::unexpected(std::move(ok).error());                                                   \
        }                                                                                                    \
        return Task{use_, handle, keepalives};                                                              \
    } while (false)

std::expected<Task, std::string> Ive::dma(const Data& src, const Data& dst, const Dma& how) const {
    AX_IVE_SRC_DATA_T s = to_sdk(src);
    AX_IVE_DST_DATA_T d = to_sdk(dst);
    AX_IVE_DMA_CTRL_T ctrl{};
    switch (how.mode()) {
    case Dma::Mode::copy:
        ctrl.enMode   = AX_IVE_DMA_MODE_DIRECT_COPY;
        ctrl.u16CrpX0 = how.x();
        ctrl.u16CrpY0 = how.y();
        break;
    case Dma::Mode::interval:
        ctrl.enMode       = AX_IVE_DMA_MODE_INTERVAL_COPY;
        ctrl.u8HorSegSize = how.segment();
        ctrl.u8ElemSize   = how.element();
        ctrl.u8VerSegRows = how.rows();
        break;
    case Dma::Mode::fill3:
        ctrl.enMode = AX_IVE_DMA_MODE_SET_3BYTE;
        ctrl.u64Val = how.value();
        break;
    case Dma::Mode::fill8:
        ctrl.enMode = AX_IVE_DMA_MODE_SET_8BYTE;
        ctrl.u64Val = how.value();
        break;
    }
    AXERA_IVE_SUBMIT(AX_IVE_DMA, keep(src.memory(), dst.memory()), &s, &d, &ctrl);
}

std::expected<Task, std::string>
    Ive::add(const Image& a, const Image& b, const Image& dst, double x, double y) const {
    const auto qx = fixed_as<AX_U1Q7>("add weight x", x, 128.0, 0, 128);
    const auto qy = fixed_as<AX_U1Q7>("add weight y", y, 128.0, 0, 128);
    if (!qx || !qy) {
        return std::unexpected(!qx ? qx.error() : qy.error());
    }
    AX_IVE_SRC_IMAGE_T s1 = to_sdk(a);
    AX_IVE_SRC_IMAGE_T s2 = to_sdk(b);
    AX_IVE_DST_IMAGE_T d  = to_sdk(dst);
    AX_IVE_ADD_CTRL_T ctrl{*qx, *qy};
    AXERA_IVE_SUBMIT(AX_IVE_Add, keep(a, b, dst), &s1, &s2, &d, &ctrl);
}

std::expected<Task, std::string> Ive::sub(const Image& a, const Image& b, const Image& dst, SubMode mode) const {
    AX_IVE_SRC_IMAGE_T s1 = to_sdk(a);
    AX_IVE_SRC_IMAGE_T s2 = to_sdk(b);
    AX_IVE_DST_IMAGE_T d  = to_sdk(dst);
    AX_IVE_SUB_CTRL_T ctrl{mode == SubMode::shift ? AX_IVE_SUB_MODE_SHIFT : AX_IVE_SUB_MODE_ABS};
    AXERA_IVE_SUBMIT(AX_IVE_Sub, keep(a, b, dst), &s1, &s2, &d, &ctrl);
}

std::expected<Task, std::string> Ive::bit_and(const Image& a, const Image& b, const Image& dst) const {
    AX_IVE_SRC_IMAGE_T s1 = to_sdk(a);
    AX_IVE_SRC_IMAGE_T s2 = to_sdk(b);
    AX_IVE_DST_IMAGE_T d  = to_sdk(dst);
    AXERA_IVE_SUBMIT(AX_IVE_And, keep(a, b, dst), &s1, &s2, &d);
}

std::expected<Task, std::string> Ive::bit_or(const Image& a, const Image& b, const Image& dst) const {
    AX_IVE_SRC_IMAGE_T s1 = to_sdk(a);
    AX_IVE_SRC_IMAGE_T s2 = to_sdk(b);
    AX_IVE_DST_IMAGE_T d  = to_sdk(dst);
    AXERA_IVE_SUBMIT(AX_IVE_Or, keep(a, b, dst), &s1, &s2, &d);
}

std::expected<Task, std::string> Ive::bit_xor(const Image& a, const Image& b, const Image& dst) const {
    AX_IVE_SRC_IMAGE_T s1 = to_sdk(a);
    AX_IVE_SRC_IMAGE_T s2 = to_sdk(b);
    AX_IVE_DST_IMAGE_T d  = to_sdk(dst);
    AXERA_IVE_SUBMIT(AX_IVE_Xor, keep(a, b, dst), &s1, &s2, &d);
}

std::expected<Task, std::string>
    Ive::mse(const Image& a, const Image& b, const Image& dst, double gain) const {
    const auto q = fixed_as<AX_U1Q15>("mse gain", gain, 8.0, 0, 65535);
    if (!q) {
        return std::unexpected(q.error());
    }
    AX_IVE_SRC_IMAGE_T s1 = to_sdk(a);
    AX_IVE_SRC_IMAGE_T s2 = to_sdk(b);
    AX_IVE_DST_IMAGE_T d  = to_sdk(dst);
    AX_IVE_MSE_CTRL_T ctrl{*q};
    AXERA_IVE_SUBMIT(AX_IVE_Mse, keep(a, b, dst), &s1, &s2, &d, &ctrl);
}

std::expected<Task, std::string> Ive::canny_hysteresis(
    const Image& angle, const Image& magnitude, const Image& dst, std::uint16_t low, std::uint16_t high) const {
    AX_IVE_SRC_IMAGE_T s1 = to_sdk(angle);
    AX_IVE_SRC_IMAGE_T s2 = to_sdk(magnitude);
    AX_IVE_DST_IMAGE_T d  = to_sdk(dst);
    AX_IVE_HYS_EDGE_CTRL_T ctrl{low, high};
    AXERA_IVE_SUBMIT(AX_IVE_CannyHysEdge, keep(angle, magnitude, dst), &s1, &s2, &d, &ctrl);
}

std::expected<Task, std::string> Ive::canny_edge(const Image& src, const Image& dst, std::uint8_t threshold) const {
    AX_IVE_SRC_IMAGE_T s = to_sdk(src);
    AX_IVE_DST_IMAGE_T d = to_sdk(dst);
    AX_IVE_CANNY_EDGE_CTRL_T ctrl{threshold};
    AXERA_IVE_SUBMIT(AX_IVE_CannyEdge, keep(src, dst), &s, &d, &ctrl);
}

std::expected<Task, std::string>
    Ive::ccl(const Image& src, const Image& labels, const Memory& blob, CclConnectivity connectivity) const {
    if (blob.bytes().size() < sizeof(AX_IVE_CCBLOB_T)) {
        return std::unexpected(std::format("CCL blob of {} B, needs {} B", blob.bytes().size(), sizeof(AX_IVE_CCBLOB_T)));
    }
    AX_IVE_SRC_IMAGE_T s    = to_sdk(src);
    AX_IVE_DST_IMAGE_T d    = to_sdk(labels);
    AX_IVE_DST_MEM_INFO_T m = to_sdk(blob);
    AX_IVE_CCL_CTRL_T ctrl{connectivity == CclConnectivity::four ? AX_IVE_CCL_MODE_4C : AX_IVE_CCL_MODE_8C};
    AXERA_IVE_SUBMIT(AX_IVE_CCL, keep(src, labels, blob), &s, &d, &m, &ctrl);
}

std::expected<Task, std::string> Ive::erode(const Image& src, const Image& dst, const BinaryMask& mask) const {
    AX_IVE_SRC_IMAGE_T s = to_sdk(src);
    AX_IVE_DST_IMAGE_T d = to_sdk(dst);
    AX_IVE_ERODE_CTRL_T ctrl{};
    // AX_IVE_Erode reads its mask inverted relative to AX_IVE_Dilate: 0
    // marks a structuring-element cell, 255 excludes it (measured on AX650:
    // an all-255 mask erodes nothing away and yields all 255; all-0 erodes
    // by the full 5x5). `BinaryMask` means "set = in the element" for both.
    std::ranges::copy(to_sdk(~mask), std::span{ctrl.au8Mask}.begin());
    AXERA_IVE_SUBMIT(AX_IVE_Erode, keep(src, dst), &s, &d, &ctrl);
}

std::expected<Task, std::string> Ive::dilate(const Image& src, const Image& dst, const BinaryMask& mask) const {
    AX_IVE_SRC_IMAGE_T s = to_sdk(src);
    AX_IVE_DST_IMAGE_T d = to_sdk(dst);
    AX_IVE_DILATE_CTRL_T ctrl{};
    std::ranges::copy(to_sdk(mask), std::span{ctrl.au8Mask}.begin());
    AXERA_IVE_SUBMIT(AX_IVE_Dilate, keep(src, dst), &s, &d, &ctrl);
}

std::expected<Task, std::string> Ive::filter(const Image& src, const Image& dst, const Kernel& kernel) const {
    const auto k = to_sdk(kernel);
    if (!k) {
        return std::unexpected(k.error());
    }
    AX_IVE_SRC_IMAGE_T s = to_sdk(src);
    AX_IVE_DST_IMAGE_T d = to_sdk(dst);
    AX_IVE_FILTER_CTRL_T ctrl{};
    std::ranges::copy(*k, std::span{ctrl.as6q10Mask}.begin());
    AXERA_IVE_SUBMIT(AX_IVE_Filter, keep(src, dst), &s, &d, &ctrl);
}

std::expected<Task, std::string> Ive::histogram(const Image& src, const Memory& histogram) const {
    if (histogram.bytes().size() < AX_IVE_HIST_NUM * sizeof(AX_U32)) {
        return std::unexpected(std::format("histogram buffer of {} B, needs {} B", histogram.bytes().size(),
                                           AX_IVE_HIST_NUM * sizeof(AX_U32)));
    }
    AX_IVE_SRC_IMAGE_T s    = to_sdk(src);
    AX_IVE_DST_MEM_INFO_T m = to_sdk(histogram);
    AXERA_IVE_SUBMIT(AX_IVE_Hist, keep(src, histogram), &s, &m);
}

std::expected<Task, std::string>
    Ive::equalize_histogram(const Image& src, const Memory& dst, double coefficient) const {
    const auto q = fixed_as<AX_U0Q20>("equalization coefficient", coefficient, 1048576.0, 0, 1048575);
    if (!q) {
        return std::unexpected(q.error());
    }
    AX_IVE_SRC_IMAGE_T s    = to_sdk(src);
    AX_IVE_DST_MEM_INFO_T m = to_sdk(dst);
    AX_IVE_EQUALIZE_HIST_CTRL_T ctrl{*q};
    AXERA_IVE_SUBMIT(AX_IVE_EqualizeHist, keep(src, dst), &s, &m, &ctrl);
}

std::expected<Task, std::string> Ive::integral(const Image& src, const Image& dst, IntegOutput output) const {
    AX_IVE_SRC_IMAGE_T s = to_sdk(src);
    AX_IVE_DST_IMAGE_T d = to_sdk(dst);
    AX_IVE_INTEG_CTRL_T ctrl{static_cast<AX_IVE_INTEG_OUT_CTRL_E>(std::to_underlying(output))};
    AXERA_IVE_SUBMIT(AX_IVE_Integ, keep(src, dst), &s, &d, &ctrl);
}

std::expected<Task, std::string>
    Ive::magnitude_angle(const Image& gx, const Image& gy, const Image& magnitude, const Image& angle) const {
    AX_IVE_SRC_IMAGE_T s1 = to_sdk(gx);
    AX_IVE_SRC_IMAGE_T s2 = to_sdk(gy);
    AX_IVE_DST_IMAGE_T m  = to_sdk(magnitude);
    AX_IVE_DST_IMAGE_T a  = to_sdk(angle);
    AXERA_IVE_SUBMIT(AX_IVE_MagAndAng, keep(gx, gy, magnitude, angle), &s1, &s2, &m, &a);
}

std::expected<Task, std::string> Ive::sobel(const Image& src, const Image& dst, const Kernel& kernel) const {
    const auto k = to_sdk(kernel);
    if (!k) {
        return std::unexpected(k.error());
    }
    AX_IVE_SRC_IMAGE_T s = to_sdk(src);
    AX_IVE_DST_IMAGE_T d = to_sdk(dst);
    AX_IVE_SOBEL_CTRL_T ctrl{};
    std::ranges::copy(*k, std::span{ctrl.as6q10Mask}.begin());
    AXERA_IVE_SUBMIT(AX_IVE_Sobel, keep(src, dst), &s, &d, &ctrl);
}

std::expected<Task, std::string> Ive::gmm(const Image& src, const Image& foreground, const Image& background,
                                          const Memory& model, const GmmParams& p) const {
    const auto init_var = fixed_as<AX_U14Q4>("initial variance", p.initial_variance, 16.0, 0, 262143);
    const auto min_var  = fixed_as<AX_U14Q4>("min variance", p.min_variance, 16.0, 0, 262143);
    const auto weight   = fixed_as<AX_U1Q10>("initial weight", p.initial_weight, 1024.0, 0, 1024);
    const auto learn    = fixed_as<AX_U1Q7>("learn rate", p.learn_rate, 128.0, 0, 128);
    const auto bg_ratio = fixed_as<AX_U1Q7>("background ratio", p.background_ratio, 128.0, 0, 128);
    const auto var_thr  = fixed_as<AX_U4Q4>("variance threshold", p.variance_threshold, 16.0, 0, 255);
    if (auto e = first_error(init_var, min_var, weight, learn, bg_ratio, var_thr)) {
        return std::unexpected(std::move(*e));
    }
    AX_IVE_SRC_IMAGE_T s    = to_sdk(src);
    AX_IVE_DST_IMAGE_T fg   = to_sdk(foreground);
    AX_IVE_DST_IMAGE_T bg   = to_sdk(background);
    AX_IVE_MEM_INFO_T m     = to_sdk(model);
    AX_IVE_GMM_CTRL_T ctrl{*init_var, *min_var, *weight, *learn, *bg_ratio, *var_thr, p.threshold};
    AXERA_IVE_SUBMIT(AX_IVE_GMM, keep(src, foreground, background, model), &s, &fg, &bg, &m, &ctrl);
}

std::expected<Task, std::string> Ive::gmm2(const Image& src, const Image& foreground, const Image& background,
                                           const Memory& model, const Gmm2Params& p) const {
    const auto init_var  = fixed_as<AX_U14Q4>("initial variance", p.initial_variance, 16.0, 0, 262143);
    const auto min_var   = fixed_as<AX_U14Q4>("min variance", p.min_variance, 16.0, 0, 262143);
    const auto max_var   = fixed_as<AX_U14Q4>("max variance", p.max_variance, 16.0, 0, 262143);
    const auto learn     = fixed_as<AX_U1Q7>("learn rate", p.learn_rate, 128.0, 0, 128);
    const auto bg_ratio  = fixed_as<AX_U1Q7>("background ratio", p.background_ratio, 128.0, 0, 128);
    const auto var_thr   = fixed_as<AX_U4Q4>("variance threshold", p.variance_threshold, 16.0, 0, 255);
    const auto var_check = fixed_as<AX_U4Q4>("variance threshold check", p.variance_threshold_check, 16.0, 0, 255);
    const auto ct        = fixed_as<AX_S1Q7>("ct", p.ct, 128.0, -255, 255);
    if (auto e = first_error(init_var, min_var, max_var, learn, bg_ratio, var_thr, var_check, ct)) {
        return std::unexpected(std::move(*e));
    }
    AX_IVE_SRC_IMAGE_T s  = to_sdk(src);
    AX_IVE_DST_IMAGE_T fg = to_sdk(foreground);
    AX_IVE_DST_IMAGE_T bg = to_sdk(background);
    AX_IVE_MEM_INFO_T m   = to_sdk(model);
    AX_IVE_GMM2_CTRL_T ctrl{*init_var, *min_var, *max_var, *learn, *bg_ratio, *var_thr, *var_check, *ct, p.threshold};
    AXERA_IVE_SUBMIT(AX_IVE_GMM2, keep(src, foreground, background, model), &s, &fg, &bg, &m, &ctrl);
}

std::expected<Task, std::string> Ive::threshold(const Image& src, const Image& dst, const Thresh& how) const {
    AX_IVE_SRC_IMAGE_T s = to_sdk(src);
    AX_IVE_DST_IMAGE_T d = to_sdk(dst);
    AX_IVE_THRESH_CTRL_T ctrl{static_cast<AX_IVE_THRESH_MODE_E>(std::to_underlying(how.mode)),
                              how.low, how.high, how.min, how.mid, how.max};
    AXERA_IVE_SUBMIT(AX_IVE_Thresh, keep(src, dst), &s, &d, &ctrl);
}

std::expected<Task, std::string> Ive::narrow(const Image& src, const Image& dst, const Narrow& how) const {
    const auto gain = fixed_as<AX_S1Q14>("gain", how.gain, 16384.0, -16383, 16383);
    if (!gain) {
        return std::unexpected(gain.error());
    }
    AX_IVE_SRC_IMAGE_T s = to_sdk(src);
    AX_IVE_DST_IMAGE_T d = to_sdk(dst);
    AX_IVE_16BIT_TO_8BIT_CTRL_T ctrl{static_cast<AX_IVE_16BIT_TO_8BIT_MODE_E>(std::to_underlying(how.mode)), *gain,
                                     how.bias};
    AXERA_IVE_SUBMIT(AX_IVE_16BitTo8Bit, keep(src, dst), &s, &d, &ctrl);
}

#undef AXERA_IVE_SUBMIT

// --- Geometric operators on frames ------------------------------------------------------

namespace {

/// Arrays of images and boxes, and the arrays of pointers the SDK takes.
struct FrameArgs {
    std::vector<AX_IVE_IMAGE_T> images;
    std::vector<AX_IVE_IMAGE_T*> image_ptrs;
    std::vector<AX_IVE_RECT_U16_T> boxes;
    std::vector<AX_IVE_RECT_U16_T*> box_ptrs;
};

void fill_images(std::span<const Frame> frames, FrameArgs& out) {
    out.images.clear();
    out.images.reserve(frames.size());
    for (const Frame& f : frames) {
        out.images.push_back(to_sdk(f));
    }
    out.image_ptrs.clear();
    for (AX_IVE_IMAGE_T& i : out.images) {
        out.image_ptrs.push_back(&i);
    }
}

void fill_boxes(std::span<const Box> boxes, FrameArgs& out) {
    out.boxes.clear();
    out.boxes.reserve(boxes.size());
    for (const Box& b : boxes) {
        out.boxes.push_back(to_sdk(b));
    }
    out.box_ptrs.clear();
    for (AX_IVE_RECT_U16_T& b : out.boxes) {
        out.box_ptrs.push_back(&b);
    }
}

[[nodiscard]] AX_IVE_ASPECT_RATIO_ALIGN_MODE_E to_sdk(Align a) noexcept {
    switch (a) {
    case Align::stretch: return AX_IVE_ASPECT_RATIO_FORCE_RESIZE;
    case Align::start: return AX_IVE_ASPECT_RATIO_HORIZONTAL_LEFT;
    case Align::center: return AX_IVE_ASPECT_RATIO_HORIZONTAL_CENTER;
    case Align::end: return AX_IVE_ASPECT_RATIO_HORIZONTAL_RIGHT;
    }
    std::unreachable();
}

[[nodiscard]] std::expected<AX_IVE_CROP_RESIZE_CTRL_T, std::string>
    to_sdk(const CropResizeStyle& style, std::size_t count) {
    if (count == 0 || count > UINT16_MAX) {
        return std::unexpected(std::format("{} crop boxes", count));
    }
    AX_IVE_CROP_RESIZE_CTRL_T ctrl{};
    ctrl.u16Num         = static_cast<AX_U16>(count);
    ctrl.enAlign[0]     = to_sdk(style.horizontal);
    ctrl.enAlign[1]     = to_sdk(style.vertical);
    ctrl.u32BorderColor = std::to_underlying(style.border);
    return ctrl;
}

[[nodiscard]] AX_IVE_ENGINE_E to_sdk(Engine e) noexcept { return static_cast<AX_IVE_ENGINE_E>(std::to_underlying(e)); }

/// A frame as the given engine reads it. The IVE engine reads the image
/// field as an IVE image type, the others as a global pixel format (the two
/// share a union and differ in value: NV12 is 3 globally, 2 for IVE).
[[nodiscard]] std::expected<AX_IVE_IMAGE_T, std::string> for_engine(const Frame& frame, Engine engine) {
    AX_IVE_IMAGE_T out = to_sdk(frame);
    if (engine != Engine::ive) {
        return out;
    }
    static constexpr std::array<std::pair<PixelFormat, AX_IVE_IMAGE_TYPE_E>, 4> types{{
        {PixelFormat::yuv400, AX_IVE_IMAGE_TYPE_U8C1},
        {PixelFormat::yuv420_semiplanar, AX_IVE_IMAGE_TYPE_YUV420SP},
        {PixelFormat::yuv422_semiplanar, AX_IVE_IMAGE_TYPE_YUV422SP},
        {PixelFormat::rgb888, AX_IVE_IMAGE_TYPE_U8C3_PACKAGE},
    }};
    const auto it = std::ranges::find(types, frame.format(), &std::pair<PixelFormat, AX_IVE_IMAGE_TYPE_E>::first);
    if (it == types.end()) {
        return std::unexpected(std::format("the IVE engine has no image type for {}", to_string(frame.format())));
    }
    out.enType = it->second;
    return out;
}

/// Luma and chroma of an NV12/NV21 frame as two images, the way
/// sample_ive_crop_resize builds them: both typed with the frame's format,
/// chroma at half size with its stride counted in UV pairs.
[[nodiscard]] std::expected<std::pair<AX_IVE_IMAGE_T, AX_IVE_IMAGE_T>, std::string> split_planes(const Frame& frame) {
    if ((frame.format() != PixelFormat::yuv420_semiplanar && frame.format() != PixelFormat::yuv420_semiplanar_vu) ||
        frame.planes().size() != 2) {
        return std::unexpected(std::format("split planes need NV12 or NV21, not {}", to_string(frame.format())));
    }
    const AX_IVE_IMAGE_T whole = to_sdk(frame);
    AX_IVE_IMAGE_T luma{};
    luma.u32Width       = whole.u32Width;
    luma.u32Height      = whole.u32Height;
    luma.enGlbType      = whole.enGlbType;
    luma.au64PhyAddr[0] = whole.au64PhyAddr[0];
    luma.au64VirAddr[0] = whole.au64VirAddr[0];
    luma.au32Stride[0]  = whole.au32Stride[0];
    AX_IVE_IMAGE_T chroma{};
    chroma.u32Width       = whole.u32Width / 2;
    chroma.u32Height      = whole.u32Height / 2;
    chroma.enGlbType      = whole.enGlbType;
    chroma.au64PhyAddr[0] = whole.au64PhyAddr[1];
    chroma.au64VirAddr[0] = whole.au64VirAddr[1];
    chroma.au32Stride[0]  = whole.au32Stride[1] / 2;
    return std::pair{luma, chroma};
}

/// Images and pointers to them, for the SDK's pointer arrays.
struct ImageArray {
    std::vector<AX_IVE_IMAGE_T> images;
    std::vector<AX_IVE_IMAGE_T*> ptrs;

    void point() {
        ptrs.clear();
        for (AX_IVE_IMAGE_T& i : images) {
            ptrs.push_back(&i);
        }
    }
};

/// Luma and chroma arrays of NV12/NV21 frames.
[[nodiscard]] std::expected<std::pair<ImageArray, ImageArray>, std::string> split_all(std::span<const Frame> frames) {
    ImageArray y;
    ImageArray uv;
    for (const Frame& f : frames) {
        auto planes = split_planes(f);
        if (!planes) {
            return std::unexpected(std::move(planes).error());
        }
        y.images.push_back(planes->first);
        uv.images.push_back(planes->second);
    }
    y.point();
    uv.point();
    return std::pair{std::move(y), std::move(uv)};
}

} // namespace

std::expected<void, std::string>
    Ive::crop(const Frame& src, std::span<const Box> boxes, std::span<Frame> dsts, Engine engine) const {
    if (boxes.size() != dsts.size() || boxes.empty() || boxes.size() > UINT16_MAX) {
        return std::unexpected(std::format("{} boxes for {} outputs", boxes.size(), dsts.size()));
    }
    auto s = for_engine(src, engine);
    if (!s) {
        return std::unexpected(std::move(s).error());
    }
    FrameArgs args;
    fill_boxes(boxes, args);
    for (const Frame& d : dsts) {
        auto image = for_engine(d, engine);
        if (!image) {
            return std::unexpected(std::move(image).error());
        }
        args.images.push_back(*image);
    }
    for (AX_IVE_IMAGE_T& i : args.images) {
        args.image_ptrs.push_back(&i);
    }
    AX_IVE_CROP_IMAGE_CTRL_T ctrl{static_cast<AX_U16>(boxes.size())};
    AX_IVE_HANDLE handle = 0;
    return check_status(
        "AX_IVE_CropImage",
        AX_IVE_CropImage(&handle, &*s, args.image_ptrs.data(), args.box_ptrs.data(), &ctrl, to_sdk(engine), AX_TRUE));
}

std::expected<void, std::string> Ive::crop_resize(
    const Frame& src, std::span<const Box> boxes, std::span<Frame> dsts, const CropResizeStyle& style,
    Engine engine) const {
    if (boxes.size() != dsts.size()) {
        return std::unexpected(std::format("{} boxes for {} outputs", boxes.size(), dsts.size()));
    }
    auto ctrl = to_sdk(style, boxes.size());
    if (!ctrl) {
        return std::unexpected(std::move(ctrl).error());
    }
    AX_IVE_SRC_IMAGE_T s = to_sdk(src);
    FrameArgs args;
    fill_images(dsts, args);
    fill_boxes(boxes, args);
    AX_IVE_HANDLE handle = 0;
    return check_status(
        "AX_IVE_CropResize",
        AX_IVE_CropResize(&handle, &s, args.image_ptrs.data(), args.box_ptrs.data(), &*ctrl, to_sdk(engine), AX_TRUE));
}

std::expected<void, std::string> Ive::crop_resize_split(
    const Frame& src, std::span<const Box> boxes, std::span<Frame> dsts, const CropResizeStyle& style,
    Engine engine) const {
    if (boxes.size() != dsts.size()) {
        return std::unexpected(std::format("{} boxes for {} outputs", boxes.size(), dsts.size()));
    }
    auto ctrl = to_sdk(style, boxes.size());
    auto s    = split_planes(src);
    auto outs = split_all(dsts);
    if (!ctrl || !s || !outs) {
        return std::unexpected(!ctrl ? ctrl.error() : !s ? s.error() : outs.error());
    }
    FrameArgs b;
    fill_boxes(boxes, b);
    AX_IVE_HANDLE handle = 0;
    return check_status(
        "AX_IVE_CropResizeForSplitYUV",
        AX_IVE_CropResizeForSplitYUV(&handle, &s->first, &s->second, outs->first.ptrs.data(), outs->second.ptrs.data(),
                                     b.box_ptrs.data(), &*ctrl, to_sdk(engine), AX_TRUE));
}

std::expected<void, std::string> Ive::csc(const Frame& src, Frame& dst, Engine engine) const {
    AX_IVE_SRC_IMAGE_T s = to_sdk(src);
    AX_IVE_DST_IMAGE_T d = to_sdk(dst);
    AX_IVE_HANDLE handle = 0;
    return check_status("AX_IVE_CSC", AX_IVE_CSC(&handle, &s, &d, to_sdk(engine), AX_TRUE));
}

std::expected<void, std::string> Ive::crop_resize_onto(
    const Frame& src, Frame& canvas, std::span<const Box> src_boxes, std::span<const Box> dst_boxes,
    Engine engine) const {
    if (src_boxes.size() != dst_boxes.size() || src_boxes.empty() || src_boxes.size() > UINT16_MAX) {
        return std::unexpected(std::format("{} source boxes for {} target boxes", src_boxes.size(), dst_boxes.size()));
    }
    AX_IVE_SRC_IMAGE_T s = to_sdk(src);
    FrameArgs targets;
    FrameArgs sources;
    const std::vector<Frame> canvases(src_boxes.size(), canvas);
    fill_images(canvases, targets);
    fill_boxes(dst_boxes, targets);
    fill_boxes(src_boxes, sources);
    AX_IVE_CROP_IMAGE_CTRL_T ctrl{static_cast<AX_U16>(src_boxes.size())};
    AX_IVE_HANDLE handle = 0;
    return check_status(
        "AX_IVE_CropResize2",
        AX_IVE_CropResize2(&handle, &s, targets.image_ptrs.data(), sources.box_ptrs.data(), targets.box_ptrs.data(),
                           &ctrl, to_sdk(engine), AX_TRUE));
}

std::expected<void, std::string> Ive::crop_resize_onto_split(
    const Frame& src, Frame& canvas, std::span<const Box> src_boxes, std::span<const Box> dst_boxes,
    Engine engine) const {
    if (src_boxes.size() != dst_boxes.size() || src_boxes.empty() || src_boxes.size() > UINT16_MAX) {
        return std::unexpected(std::format("{} source boxes for {} target boxes", src_boxes.size(), dst_boxes.size()));
    }
    auto s = split_planes(src);
    const std::vector<Frame> canvases(src_boxes.size(), canvas);
    auto outs = split_all(canvases);
    if (!s || !outs) {
        return std::unexpected(!s ? s.error() : outs.error());
    }
    FrameArgs targets;
    FrameArgs sources;
    fill_boxes(dst_boxes, targets);
    fill_boxes(src_boxes, sources);
    AX_IVE_CROP_IMAGE_CTRL_T ctrl{static_cast<AX_U16>(src_boxes.size())};
    AX_IVE_HANDLE handle = 0;
    return check_status(
        "AX_IVE_CropResize2ForSplitYUV",
        AX_IVE_CropResize2ForSplitYUV(&handle, &s->first, &s->second, outs->first.ptrs.data(), outs->second.ptrs.data(),
                                      sources.box_ptrs.data(), targets.box_ptrs.data(), &ctrl, to_sdk(engine), AX_TRUE));
}

// --- Matrix multiplication --------------------------------------------------------------

std::expected<void, std::string> Ive::mau_matmul(
    const Npu& /*npu: the runtime must be up while the MAU runs*/, const Tensor& q, const Tensor& b,
    const std::optional<Tensor>& product, const std::optional<Tensor>& top_n, const MauMatMul& how) const {
    if ((how.products == Products::keep) != product.has_value() || how.top_n.has_value() != top_n.has_value()) {
        return std::unexpected(std::string{"MAU outputs must match the requested results"});
    }
    std::vector<AX_S32> q_shape;
    std::vector<AX_S32> b_shape;
    std::vector<AX_S32> p_shape;
    std::vector<AX_S32> t_shape;
    AX_IVE_MAU_MATMUL_INPUT_T in{};
    AX_IVE_MAU_MATMUL_OUTPUT_T out{};
    auto qb = to_sdk(q, q_shape);
    auto bb = to_sdk(b, b_shape);
    if (!qb || !bb) {
        return std::unexpected(!qb ? qb.error() : bb.error());
    }
    in.stMatQ = *qb;
    in.stMatB = *bb;
    if (product) {
        auto pb = to_sdk(*product, p_shape);
        if (!pb) {
            return std::unexpected(std::move(pb).error());
        }
        out.stMulRes = *pb;
    }
    if (top_n) {
        auto tb = to_sdk(*top_n, t_shape);
        if (!tb) {
            return std::unexpected(std::move(tb).error());
        }
        out.stTopNRes = *tb;
    }
    AX_IVE_MAU_MATMUL_CTRL_T ctrl{};
    ctrl.enMauId                  = AX_IVE_MAU_ID_0;
    ctrl.s32DdrReadBandwidthLimit = how.ddr_read_bandwidth_limit;
    ctrl.bEnableMulRes            = ax_bool(how.products == Products::keep);
    ctrl.bEnableTopNRes           = ax_bool(how.top_n.has_value());
    ctrl.enOrder                  = how.order == Order::ascending ? AX_IVE_MAU_ORDER_ASCEND : AX_IVE_MAU_ORDER_DESCEND;
    ctrl.s32TopN                  = how.top_n.value_or(0);
    AX_IVE_HANDLE handle          = 0;
    return check_status(
        "AX_IVE_MAU_MatMul", AX_IVE_MAU_MatMul(&handle, &in, &out, &ctrl, AX_IVE_ENGINE_MAU, AX_TRUE));
}

struct NpuMatMul::State {
    State(const Ive& ive, const Npu& npu, std::vector<AX_CHAR> dir) : ive{ive}, npu{npu}, dir{std::move(dir)} {}
    State(const State&)            = delete;
    State& operator=(const State&) = delete;
    ~State() {
        if (handle != nullptr) {
            if (const AX_S32 s = AX_IVE_NPU_DestroyMatMulHandle(&handle); s != 0) {
                report_teardown_failure("AX_IVE_NPU_DestroyMatMulHandle", s);
            }
        }
    }
    Ive ive;
    Npu npu; // the NPU runtime outlives the handle
    std::vector<AX_CHAR> dir;
    mutable AX_IVE_MATMUL_HANDLE handle = nullptr;
};

std::expected<NpuMatMul, std::string> NpuMatMul::create(
    const Ive& ive, const Npu& npu, const std::string& model_dir, MatrixType type, std::int32_t k,
    std::optional<NpuSet> affinity) {
    std::vector<AX_CHAR> dir(model_dir.begin(), model_dir.end());
    dir.push_back('\0');
    auto state = std::make_shared<State>(ive, npu, std::move(dir));
    const auto dt = static_cast<AX_IVE_MAU_DATA_TYPE_E>(std::to_underlying(type));
    AX_S32 status = 0;
    if (affinity) {
        AX_IVE_NPU_MATMUL_CTRL_AF_T ctrl{state->dir.data(), dt, k, std::to_underlying(*affinity)};
        status = AX_IVE_NPU_CreateMatMulHandle_Affinity(&state->handle, &ctrl);
    } else {
        AX_IVE_NPU_MATMUL_CTRL_T ctrl{state->dir.data(), dt, k};
        status = AX_IVE_NPU_CreateMatMulHandle(&state->handle, &ctrl);
    }
    if (auto ok = check_status("AX_IVE_NPU_CreateMatMulHandle", status); !ok) {
        state->handle = nullptr;
        return std::unexpected(std::move(ok).error());
    }
    return NpuMatMul{std::move(state)};
}

std::expected<void, std::string> NpuMatMul::run(const Tensor& q, const Tensor& b, const Tensor& product) const {
    std::vector<AX_S32> q_shape;
    std::vector<AX_S32> b_shape;
    std::vector<AX_S32> p_shape;
    auto qb = to_sdk(q, q_shape);
    auto bb = to_sdk(b, b_shape);
    auto pb = to_sdk(product, p_shape);
    if (!qb || !bb || !pb) {
        return std::unexpected(!qb ? qb.error() : !bb ? bb.error() : pb.error());
    }
    AX_IVE_MAU_MATMUL_INPUT_T in{*qb, *bb};
    AX_IVE_MAU_MATMUL_OUTPUT_T out{};
    out.stMulRes = *pb;
    return check_status("AX_IVE_NPU_MatMul", AX_IVE_NPU_MatMul(state_->handle, &in, &out, AX_IVE_ENGINE_NPU, AX_TRUE));
}

// --- Results ------------------------------------------------------------------------------

std::expected<std::vector<CclRegion>, std::string> ccl_regions(const Image& labels, CclConnectivity connectivity) {
    if (labels.type() != ImageType::u32c1) {
        return std::unexpected(std::string{"CCL labels must be a U32C1 image"});
    }
    const std::uint32_t w = labels.width();
    const std::uint32_t h = labels.height();
    // One pass over the (usually uncached) label memory; the rest runs on a copy.
    std::vector<std::uint32_t> copy(std::size_t{w} * h);
    {
        const auto bytes = labels.bytes();
        std::vector<std::byte> row(std::size_t{w} * 4U);
        for (std::uint32_t y = 0; y < h; ++y) {
            std::ranges::copy(bytes.subspan(std::size_t{y} * labels.stride() * 4U, row.size()), row.begin());
            for (std::uint32_t x = 0; x < w; ++x) {
                std::array<std::byte, 4> raw{};
                std::ranges::copy(std::span{row}.subspan(std::size_t{x} * 4U, 4), raw.begin());
                copy[std::size_t{y} * w + x] = std::bit_cast<std::uint32_t>(raw);
            }
        }
    }
    const auto label_at = [&](std::uint32_t x, std::uint32_t y) { return copy[std::size_t{y} * w + x]; };

    // Union-find over hardware labels; a label joins every other label it touches.
    std::vector<std::uint32_t> parent;
    const auto find = [&](std::uint32_t a) {
        while (parent[a] != a) {
            parent[a] = parent[parent[a]];
            a         = parent[a];
        }
        return a;
    };
    const auto join = [&](std::uint32_t a, std::uint32_t b) {
        a = find(a);
        b = find(b);
        if (a != b) {
            parent[std::max(a, b)] = std::min(a, b);
        }
    };
    for (std::uint32_t y = 0; y < h; ++y) {
        for (std::uint32_t x = 0; x < w; ++x) {
            const std::uint32_t a = label_at(x, y);
            if (a == 0) {
                continue;
            }
            if (a > AX_IVE_MAX_REGION_NUM) {
                return std::unexpected(std::format("CCL label {} at ({}, {}) exceeds the SDK's {}", a, x, y,
                                                   AX_IVE_MAX_REGION_NUM));
            }
            while (parent.size() <= a) {
                parent.push_back(static_cast<std::uint32_t>(parent.size()));
            }
            // Already visited neighbours: left, and above (plus the diagonals for 8-connectivity).
            const auto touch = [&](std::uint32_t nx, std::uint32_t ny) {
                if (const std::uint32_t b = label_at(nx, ny); b != 0 && b != a) {
                    join(a, b);
                }
            };
            if (x > 0) {
                touch(x - 1, y);
            }
            if (y > 0) {
                touch(x, y - 1);
                if (connectivity == CclConnectivity::eight) {
                    if (x > 0) {
                        touch(x - 1, y - 1);
                    }
                    if (x + 1 < w) {
                        touch(x + 1, y - 1);
                    }
                }
            }
        }
    }

    // Measure each component in raster order of its first pixel.
    constexpr std::uint32_t none = std::numeric_limits<std::uint32_t>::max();
    std::vector<std::uint32_t> slot(parent.size(), none);
    std::vector<CclRegion> out;
    for (std::uint32_t y = 0; y < h; ++y) {
        for (std::uint32_t x = 0; x < w; ++x) {
            const std::uint32_t a = label_at(x, y);
            if (a == 0) {
                continue;
            }
            const std::uint32_t root = find(a);
            if (slot[root] == none) {
                slot[root] = static_cast<std::uint32_t>(out.size());
                out.push_back({.area   = 0,
                               .left   = static_cast<std::uint16_t>(x),
                               .right  = static_cast<std::uint16_t>(x),
                               .top    = static_cast<std::uint16_t>(y),
                               .bottom = static_cast<std::uint16_t>(y)});
            }
            CclRegion& r = out[slot[root]];
            r.area += 1;
            r.left   = std::min(r.left, static_cast<std::uint16_t>(x));
            r.right  = std::max(r.right, static_cast<std::uint16_t>(x));
            r.bottom = static_cast<std::uint16_t>(y);
        }
    }
    return out;
}

} // namespace axera::ive
