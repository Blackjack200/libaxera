#pragma once

#include <axera/engine/engine.hpp>
#include <axera/frame/frame.hpp>
#include <axera/sys/cmm.hpp>
#include <axera/sys/sys.hpp>
#include <axera/sys/timeout.hpp>

#include <array>
#include <bitset>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace axera::ive {

/// Element types of IVE images (`AX_IVE_IMAGE_TYPE_E`).
enum class ImageType : std::uint8_t {
    u8c1, s8c1, yuv420sp, yuv422sp, yuv420p, yuv422p, s8c2_package, s8c2_planar,
    s16c1, u16c1, u8c3_package, u8c3_planar, s32c1, u32c1, s64c1, u64c1,
};

/// A 2-D IVE image in physical memory (`AX_IVE_IMAGE_T`). Keeps its memory
/// alive; tasks that use it keep it alive until they finish.
///
/// Rows are always `pitch_of(type, width)` elements apart. The IVE engine
/// walks rows `width` elements long rounded up to 16 bytes, whatever stride
/// it is given, while the SDK refuses strides that are not multiples of 16
/// elements (measured on AX650 for every operator: U8 views at width 128
/// with strides 144 and 192 were read and written at 128; U16 at width 100
/// declared with stride 112 was walked at 104, and 104 was refused). So the
/// stride is not a choice, and some widths of wider types have no layout at
/// all. Memory laid out otherwise (e.g. a frame with a wider stride) must be
/// copied, or processed by the frame-based operators, which honour it.
class Image {
public:
    /// A fresh uncached image. Refused when `pitch_of` has no pitch for it.
    [[nodiscard]] static std::expected<Image, std::string>
        allocate(const Sys& sys, ImageType type, std::uint32_t width, std::uint32_t height);

    /// An image at the start of existing memory, laid out at the engine's
    /// pitch. `nullopt` for a zero dimension, no pitch, or a buffer too small.
    template <Caching C>
    [[nodiscard]] static std::optional<Image>
        view(const CmmBuffer<C>& buffer, ImageType type, std::uint32_t width, std::uint32_t height);

    /// Elements from one row to the next: `width` rounded up to 16. `nullopt`
    /// for a zero width, or when the engine would walk the rows at another
    /// pitch: `width` elements rounded up to 16 bytes must be exactly that
    /// (always for 8-bit types; U16 needs a width in (16k - 8, 16k], U32 in
    /// (16k - 4, 16k], 3-byte `u8c3_package` a multiple of 16).
    [[nodiscard]] static std::optional<std::uint32_t> pitch_of(ImageType type, std::uint32_t width) noexcept;

    [[nodiscard]] ImageType type() const noexcept { return type_; }
    [[nodiscard]] std::uint32_t width() const noexcept { return width_; }
    [[nodiscard]] std::uint32_t height() const noexcept { return height_; }
    [[nodiscard]] std::uint32_t stride() const noexcept { return stride_; }
    /// CPU view of all planes, back to back.
    [[nodiscard]] std::span<std::byte> bytes() const noexcept { return bytes_; }
    [[nodiscard]] PhysAddr phys() const noexcept { return phys_; }
    [[nodiscard]] const std::shared_ptr<const void>& keepalive() const noexcept { return owner_; }

private:
    Image(ImageType type, std::uint32_t w, std::uint32_t h, std::uint32_t stride, PhysAddr phys,
          std::span<std::byte> bytes, std::shared_ptr<const void> owner) noexcept
        : type_{type}, width_{w}, height_{h}, stride_{stride}, phys_{phys}, bytes_{bytes}, owner_{std::move(owner)} {}

    ImageType type_;
    std::uint32_t width_;
    std::uint32_t height_;
    std::uint32_t stride_;
    PhysAddr phys_;
    std::span<std::byte> bytes_;
    std::shared_ptr<const void> owner_;
};

extern template std::optional<Image>
    Image::view(const CmmBuffer<Caching::uncached>&, ImageType, std::uint32_t, std::uint32_t);
extern template std::optional<Image>
    Image::view(const CmmBuffer<Caching::cached>&, ImageType, std::uint32_t, std::uint32_t);

/// Raw memory an operator reads or fills (`AX_IVE_MEM_INFO_T`): histograms,
/// CCL blobs, GMM models.
class Memory {
public:
    template <Caching C>
    [[nodiscard]] static Memory of(const CmmBuffer<C>& buffer) {
        CmmBuffer<C> handle = buffer; // copies alias the memory; this one hands out a writable view
        return Memory{handle.phys(), handle.bytes(), std::make_shared<const CmmBuffer<C>>(handle)};
    }

    [[nodiscard]] PhysAddr phys() const noexcept { return phys_; }
    [[nodiscard]] std::span<std::byte> bytes() const noexcept { return bytes_; }
    [[nodiscard]] const std::shared_ptr<const void>& keepalive() const noexcept { return owner_; }

private:
    Memory(PhysAddr phys, std::span<std::byte> bytes, std::shared_ptr<const void> owner) noexcept
        : phys_{phys}, bytes_{bytes}, owner_{std::move(owner)} {}

    PhysAddr phys_;
    std::span<std::byte> bytes_;
    std::shared_ptr<const void> owner_;
};

/// A byte matrix for DMA (`AX_IVE_DATA_T`): `width x height` bytes, rows
/// `stride` bytes apart.
class Data {
public:
    template <Caching C>
    [[nodiscard]] static std::optional<Data>
        of(const CmmBuffer<C>& buffer, std::uint32_t width, std::uint32_t height, std::uint32_t stride) {
        if (width == 0 || height == 0 || stride < width || std::uint64_t{stride} * height > buffer.size()) {
            return std::nullopt;
        }
        return Data{Memory::of(buffer), width, height, stride};
    }

    [[nodiscard]] const Memory& memory() const noexcept { return memory_; }
    [[nodiscard]] std::uint32_t width() const noexcept { return width_; }
    [[nodiscard]] std::uint32_t height() const noexcept { return height_; }
    [[nodiscard]] std::uint32_t stride() const noexcept { return stride_; }

private:
    Data(Memory memory, std::uint32_t w, std::uint32_t h, std::uint32_t stride) noexcept
        : memory_{std::move(memory)}, width_{w}, height_{h}, stride_{stride} {}

    Memory memory_;
    std::uint32_t width_;
    std::uint32_t height_;
    std::uint32_t stride_;
};

/// What a DMA does (`AX_IVE_DMA_CTRL_T`).
class Dma {
public:
    /// Copy, starting at (`x`, `y`) of the source.
    [[nodiscard]] static constexpr Dma copy(std::uint16_t x = 0, std::uint16_t y = 0) noexcept {
        Dma d{Mode::copy};
        d.x_ = x;
        d.y_ = y;
        return d;
    }
    /// Copy the first `element` bytes of every `segment`-byte run, of every
    /// `rows`-th row. `nullopt` unless 0 < element < segment.
    [[nodiscard]] static constexpr std::optional<Dma>
        interval(std::uint8_t segment, std::uint8_t element, std::uint8_t rows) noexcept {
        if (element == 0 || element >= segment) {
            return std::nullopt;
        }
        Dma d{Mode::interval};
        d.segment_ = segment;
        d.element_ = element;
        d.rows_    = rows;
        return d;
    }
    /// Fill the destination with a repeating 3-byte or 8-byte pattern.
    [[nodiscard]] static constexpr Dma fill3(std::uint32_t value) noexcept {
        Dma d{Mode::fill3};
        d.value_ = value & 0xFF'FFFFU;
        return d;
    }
    [[nodiscard]] static constexpr Dma fill8(std::uint64_t value) noexcept {
        Dma d{Mode::fill8};
        d.value_ = value;
        return d;
    }

    enum class Mode : std::uint8_t { copy, interval, fill3, fill8 };
    [[nodiscard]] constexpr Mode mode() const noexcept { return mode_; }
    [[nodiscard]] constexpr std::uint64_t value() const noexcept { return value_; }
    [[nodiscard]] constexpr std::uint8_t segment() const noexcept { return segment_; }
    [[nodiscard]] constexpr std::uint8_t element() const noexcept { return element_; }
    [[nodiscard]] constexpr std::uint8_t rows() const noexcept { return rows_; }
    [[nodiscard]] constexpr std::uint16_t x() const noexcept { return x_; }
    [[nodiscard]] constexpr std::uint16_t y() const noexcept { return y_; }

private:
    explicit constexpr Dma(Mode mode) noexcept : mode_{mode} {}

    Mode mode_;
    std::uint64_t value_  = 0;
    std::uint8_t segment_ = 0;
    std::uint8_t element_ = 0;
    std::uint8_t rows_    = 0;
    std::uint16_t x_      = 0;
    std::uint16_t y_      = 0;
};

enum class SubMode : std::uint8_t { absolute, shift };
enum class CclConnectivity : std::uint8_t { four, eight };
enum class IntegOutput : std::uint8_t { combined, sum, squared_sum };

/// A 5x5 structuring element, row-major: a set bit is a cell of the element,
/// for both erode and dilate (the SDK encodes the two oppositely; the
/// wrapper translates).
using BinaryMask = std::bitset<25>;

/// A 5x5 real kernel, row-major; the SDK's S6Q10 fixed point ([-64, 64),
/// 1/1024 steps) is applied at the call.
using Kernel = std::array<double, 25>;

enum class ThreshMode : std::uint8_t {
    binary, trunc, to_min, min_mid_max, ori_mid_max, min_mid_ori, min_ori_max, ori_mid_ori,
};

/// `AX_IVE_THRESH_CTRL_T`: `high` and `mid` only matter for the three-level modes.
struct Thresh {
    ThreshMode mode;
    std::uint8_t low;
    std::uint8_t high = 255;
    std::uint8_t min  = 0;
    std::uint8_t mid  = 128;
    std::uint8_t max  = 255;
};

enum class Narrowing : std::uint8_t { s16_to_s8, s16_to_u8_abs, s16_to_u8_bias, u16_to_u8 };

/// `AX_IVE_16BIT_TO_8BIT_CTRL_T`; `gain` is real, S1Q14 applied at the call.
struct Narrow {
    Narrowing mode;
    double gain;
    std::int16_t bias;
};

/// GMM background model parameters (`AX_IVE_GMM_CTRL_T`), real-valued; the
/// fixed-point encodings are applied at the call.
struct GmmParams {
    double initial_variance;
    double min_variance;
    double initial_weight; // [0, 1]
    double learn_rate;     // [0, 1]
    double background_ratio;
    double variance_threshold;
    std::uint8_t threshold;
};

struct Gmm2Params {
    double initial_variance;
    double min_variance;
    double max_variance;
    double learn_rate;
    double background_ratio;
    double variance_threshold;
    double variance_threshold_check;
    double ct;
    std::uint8_t threshold;
};

/// Hardware for the geometric operators (`AX_IVE_ENGINE_E`).
enum class Engine : std::uint8_t { ive, tdp, vgp, vpp, gdc, dsp, npu, cpu, mau };

enum class Align : std::uint8_t { stretch, start, center, end };

/// `AX_IVE_CROP_RESIZE_CTRL_T`.
struct CropResizeStyle {
    Align horizontal = Align::stretch;
    Align vertical   = Align::stretch;
    Rgb border{};
};

/// A box on a source image (`AX_IVE_RECT_U16_T`).
struct Box {
    std::uint16_t x;
    std::uint16_t y;
    std::uint16_t width;
    std::uint16_t height;
};

/// A connected component found by CCL (`AX_IVE_REGION_T`).
struct CclRegion {
    std::uint32_t area;
    std::uint16_t left;
    std::uint16_t right;
    std::uint16_t top;
    std::uint16_t bottom;
};

enum class MatrixType : std::uint8_t {
    unknown, uint8, uint16, float32, sint16, sint8, sint32, uint32, float64, float16, uint64, sint64, bfloat16,
};

/// A matrix for matrix multiplication (`AX_IVE_MAU_BLOB_T`).
struct Tensor {
    Memory memory;
    std::vector<std::int32_t> shape;
    MatrixType type;
};

enum class Order : std::uint8_t { ascending, descending };

/// Whether the full product matrix is written, besides the top-N.
enum class Products : std::uint8_t { discard, keep };

/// `AX_IVE_MAU_MATMUL_CTRL_T`.
struct MauMatMul {
    std::int32_t ddr_read_bandwidth_limit = 0;
    Products products                     = Products::keep; // bEnableMulRes
    std::optional<std::int32_t> top_n     = std::nullopt;   // bEnableTopNRes + s32TopN
    Order order = Order::descending;
};

enum class Progress : std::uint8_t { running, finished };

class Ive;

/// A queued asynchronous operator (submitted with `bInstant = AX_FALSE`).
/// Keeps every image and buffer it touches alive until it is dropped; drop
/// it only after it has finished.
class Task {
public:
    /// Block until the operator finishes or `timeout` passes (`AX_IVE_Query`).
    [[nodiscard]] std::expected<Progress, std::string> wait(Timeout timeout) const;
    [[nodiscard]] std::expected<Progress, std::string> poll() const;

private:
    friend class Ive;
    Task(std::shared_ptr<const void> ive, std::int32_t handle, std::vector<std::shared_ptr<const void>> keep) noexcept
        : ive_{std::move(ive)}, handle_{handle}, keep_{std::move(keep)} {}

    std::shared_ptr<const void> ive_;
    std::int32_t handle_;
    std::vector<std::shared_ptr<const void>> keep_;
};

/// Matrix multiplication on the NPU (`AX_IVE_NPU_CreateMatMulHandle*` /
/// `DestroyMatMulHandle`), with operator models from `model_dir`.
class NpuMatMul {
public:
    [[nodiscard]] static std::expected<NpuMatMul, std::string> create(
        const Ive& ive, const Npu& npu, const std::string& model_dir, MatrixType type, std::int32_t k,
        std::optional<NpuSet> affinity = std::nullopt);

    [[nodiscard]] std::expected<void, std::string> run(const Tensor& q, const Tensor& b, const Tensor& product) const;

private:
    struct State;
    explicit NpuMatMul(std::shared_ptr<const State> state) noexcept : state_{std::move(state)} {}
    std::shared_ptr<const State> state_;
};

/// The IVE module (`AX_IVE_Init` / `Exit`). A shared handle.
class Ive {
public:
    [[nodiscard]] static std::expected<Ive, std::string> acquire(const Sys& sys);

    [[nodiscard]] const Sys& sys() const noexcept { return sys_; }

    // Asynchronous operators on the IVE engine.
    [[nodiscard]] std::expected<Task, std::string> dma(const Data& src, const Data& dst, const Dma& how) const;
    /// dst = x * a + y * b, with x, y in [0, 1] (U1Q7).
    [[nodiscard]] std::expected<Task, std::string>
        add(const Image& a, const Image& b, const Image& dst, double x, double y) const;
    [[nodiscard]] std::expected<Task, std::string> sub(const Image& a, const Image& b, const Image& dst, SubMode mode) const;
    [[nodiscard]] std::expected<Task, std::string> bit_and(const Image& a, const Image& b, const Image& dst) const;
    [[nodiscard]] std::expected<Task, std::string> bit_or(const Image& a, const Image& b, const Image& dst) const;
    [[nodiscard]] std::expected<Task, std::string> bit_xor(const Image& a, const Image& b, const Image& dst) const;
    /// Per-pixel squared error into a U16C1 `dst`: `gain * (a - b)^2`,
    /// saturating. `gain` in [0, 8192), in steps of 1/8 (measured on AX650:
    /// the SDK's "U1Q15 coefficient" c yields (a - b)^2 * c / 8).
    [[nodiscard]] std::expected<Task, std::string>
        mse(const Image& a, const Image& b, const Image& dst, double gain) const;
    /// Canny, first stage: non-maximum suppression and double threshold on the
    /// `magnitude_angle` outputs (U8C1 angle, U16C1 magnitude; the header's
    /// "two U8C1 sources" is wrong, measured on AX650). `dst` (U8C1) is the
    /// map `canny_edge` expects: edge pixels 2, flat pixels 1 (as measured).
    [[nodiscard]] std::expected<Task, std::string> canny_hysteresis(
        const Image& angle, const Image& magnitude, const Image& dst, std::uint16_t low, std::uint16_t high) const;
    /// Canny, second stage: edges of a `canny_hysteresis` result, as 128 on 0.
    [[nodiscard]] std::expected<Task, std::string> canny_edge(const Image& src, const Image& dst, std::uint8_t threshold) const;
    /// Connected components: hardware labels into `labels` (U32C1), the SDK's
    /// region table into `blob`. Read the components with `ccl_regions`.
    [[nodiscard]] std::expected<Task, std::string>
        ccl(const Image& src, const Image& labels, const Memory& blob, CclConnectivity connectivity) const;
    [[nodiscard]] std::expected<Task, std::string> erode(const Image& src, const Image& dst, const BinaryMask& mask) const;
    [[nodiscard]] std::expected<Task, std::string> dilate(const Image& src, const Image& dst, const BinaryMask& mask) const;
    [[nodiscard]] std::expected<Task, std::string> filter(const Image& src, const Image& dst, const Kernel& kernel) const;
    /// 256-bin histogram of u32 counts into `histogram`.
    [[nodiscard]] std::expected<Task, std::string> histogram(const Image& src, const Memory& histogram) const;
    /// Equalization table into `dst`: 256 u32 entries, level v mapping to
    /// `min(255, cdf(v) * coefficient)` (measured on AX650); for a full
    /// stretch pass 255 / pixel count. `coefficient` in [0, 1) (U0Q20).
    [[nodiscard]] std::expected<Task, std::string>
        equalize_histogram(const Image& src, const Memory& dst, double coefficient) const;
    [[nodiscard]] std::expected<Task, std::string> integral(const Image& src, const Image& dst, IntegOutput output) const;
    /// Magnitude |gx| + |gy| (U16C1) and angle (U8C1) of signed gradients held
    /// in U16C1 images (as `sobel` writes them). The angle output is required:
    /// without it the SDK answers NULL_PTR (measured on AX650).
    [[nodiscard]] std::expected<Task, std::string>
        magnitude_angle(const Image& gx, const Image& gy, const Image& magnitude, const Image& angle) const;
    [[nodiscard]] std::expected<Task, std::string> sobel(const Image& src, const Image& dst, const Kernel& kernel) const;
    [[nodiscard]] std::expected<Task, std::string> gmm(const Image& src, const Image& foreground,
                                                       const Image& background, const Memory& model,
                                                       const GmmParams& params) const;
    [[nodiscard]] std::expected<Task, std::string> gmm2(const Image& src, const Image& foreground,
                                                        const Image& background, const Memory& model,
                                                        const Gmm2Params& params) const;
    [[nodiscard]] std::expected<Task, std::string> threshold(const Image& src, const Image& dst, const Thresh& how) const;
    [[nodiscard]] std::expected<Task, std::string> narrow(const Image& src, const Image& dst, const Narrow& how) const;

    // Synchronous geometric operators on a chosen engine, on frames.
    /// One output per box. On `Engine::ive` the frames must be YUV400, NV12,
    /// NV16 or RGB888 (the IVE engine takes IVE image types; the wrapper maps).
    [[nodiscard]] std::expected<void, std::string>
        crop(const Frame& src, std::span<const Box> boxes, std::span<Frame> dsts, Engine engine) const;
    [[nodiscard]] std::expected<void, std::string> crop_resize(
        const Frame& src, std::span<const Box> boxes, std::span<Frame> dsts, const CropResizeStyle& style,
        Engine engine) const;
    /// As `crop_resize`, handing the SDK luma and chroma as two images
    /// (`AX_IVE_CropResizeForSplitYUV`), so the planes of NV12/NV21 frames
    /// may live in separate buffers.
    [[nodiscard]] std::expected<void, std::string> crop_resize_split(
        const Frame& src, std::span<const Box> boxes, std::span<Frame> dsts, const CropResizeStyle& style,
        Engine engine) const;
    [[nodiscard]] std::expected<void, std::string> csc(const Frame& src, Frame& dst, Engine engine) const;
    /// Crop `src_boxes`, resize into `dst_boxes` of `canvas`.
    [[nodiscard]] std::expected<void, std::string> crop_resize_onto(
        const Frame& src, Frame& canvas, std::span<const Box> src_boxes, std::span<const Box> dst_boxes,
        Engine engine) const;
    /// As `crop_resize_onto`, with NV12/NV21 planes handed over as two images.
    [[nodiscard]] std::expected<void, std::string> crop_resize_onto_split(
        const Frame& src, Frame& canvas, std::span<const Box> src_boxes, std::span<const Box> dst_boxes,
        Engine engine) const;

    /// Matrix multiplication on the MAU: `product[b][q] = B[b] . Q[q]`, and
    /// per query the top N as (u32 index into B, f32 score) pairs. The MAU
    /// needs the NPU runtime (without it: "get attr error", INVALID_GRPID,
    /// measured on AX650), hence `npu`.
    [[nodiscard]] std::expected<void, std::string> mau_matmul(
        const Npu& npu, const Tensor& q, const Tensor& b, const std::optional<Tensor>& product,
        const std::optional<Tensor>& top_n, const MauMatMul& how) const;

private:
    friend class NpuMatMul;
    friend class Task;
    Ive(const Sys& sys, std::shared_ptr<const void> use) noexcept : sys_{sys}, use_{std::move(use)} {}

    Sys sys_;
    std::shared_ptr<const void> use_;
};

/// The connected components of a finished `Ive::ccl`, measured from its label
/// image; `connectivity` must be the one the labels were made with.
///
/// The IVE engine leaves components split: it does not join the labels of
/// runs that begin left of the run they touch above (measured on AX650: a
/// disc gets 5 labels with 8-connectivity and 18 with 4, each flagged
/// "labeled failed" in the blob). The blob is unreliable anyway: its count
/// and trailing slots are junk, and a region's bottom reads 1024 too high
/// whenever its top row is odd. So this joins every pair of touching labels and
/// measures each component from the labels themselves; components come in
/// raster order of their first pixel. Reads the labels through their CPU
/// mapping; invalidate cached memory first.
[[nodiscard]] std::expected<std::vector<CclRegion>, std::string>
    ccl_regions(const Image& labels, CclConnectivity connectivity);

} // namespace axera::ive
