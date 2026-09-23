#pragma once

#include <axera/sys/cmm.hpp>
#include <axera/sys/sys.hpp>

#include <cstddef>
#include <cstdint>
#include <expected>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace axera {

/// How the NPU cores are partitioned into virtual NPUs (`AX_ENGINE_NPU_MODE_T`).
enum class VirtualNpu : std::uint8_t {
    disabled,
    standard,
    big_little,
    little_big,
};

/// Which (virtual) NPU cores a model may run on (`AX_ENGINE_NPU_SET_T`), a
/// bit mask.
enum class NpuSet : std::uint32_t {};

/// The core configuration a model was compiled for (`AX_ENGINE_MODEL_TYPE_T`).
enum class ModelType : std::uint8_t { type0, type1, type2 };

enum class TensorLayout : std::uint8_t { unknown, nhwc, nchw };
enum class TensorMemory : std::uint8_t { physical, virtual_, ocm };
enum class ColorSpace : std::uint8_t {
    featuremap, raw8, raw10, raw12, raw14, raw16, nv12, nv21, rgb, bgr, rgba, gray, yuv444,
};
enum class DataType : std::uint8_t {
    unknown, uint8, uint16, float32, sint16, sint8, sint32, uint32, float64, bfloat16,
    uint10_packed, uint12_packed, uint14_packed, uint16_packed,
};

/// One model input or output, as the model describes it.
struct TensorInfo {
    std::string name;
    std::vector<std::int32_t> shape;
    TensorLayout layout;
    TensorMemory memory;
    DataType data_type;
    std::optional<ColorSpace> color_space;
    std::uint32_t size_bytes;
    /// Number of values of the quantized part (e.g. 4096 for U4Q12); 0 if
    /// not quantized.
    std::uint32_t quantization_value;
    /// Elements per step in each dimension, when the model imposes strides.
    std::optional<std::vector<std::int32_t>> strides;
};

enum class BatchSize : std::uint8_t {
    fixed,   // exactly `max_batch`
    dynamic, // any batch up to `max_batch`
};

struct IoInfo {
    std::vector<TensorInfo> inputs;
    std::vector<TensorInfo> outputs;
    std::uint32_t max_batch; // 0: unlimited
    BatchSize batch;
};

/// A tensor's memory for one run: a view of a CMM buffer, borrowed for the
/// duration of the (synchronous) run. The run keeps cached buffers coherent:
/// it flushes cached inputs and outputs before and invalidates cached outputs
/// after, so CPU writes to an output buffer between runs cannot land on top
/// of the NPU's result.
class TensorView {
public:
    template <Caching C>
    [[nodiscard]] static TensorView of(CmmBuffer<C>& buffer) noexcept {
        return TensorView{buffer.phys(), buffer.bytes(), C};
    }

    /// As `of`, with byte strides per dimension (one per shape dimension).
    template <Caching C>
    [[nodiscard]] static TensorView strided(CmmBuffer<C>& buffer, std::vector<std::int32_t> strides) {
        TensorView view{buffer.phys(), buffer.bytes(), C};
        view.strides_ = std::move(strides);
        return view;
    }

    [[nodiscard]] PhysAddr phys() const noexcept { return phys_; }
    [[nodiscard]] std::span<std::byte> bytes() const noexcept { return bytes_; }
    [[nodiscard]] Caching caching() const noexcept { return caching_; }
    [[nodiscard]] const std::optional<std::vector<std::int32_t>>& strides() const noexcept { return strides_; }

private:
    TensorView(PhysAddr phys, std::span<std::byte> bytes, Caching caching) noexcept
        : phys_{phys}, bytes_{bytes}, caching_{caching} {}

    PhysAddr phys_;
    std::span<std::byte> bytes_;
    Caching caching_;
    std::optional<std::vector<std::int32_t>> strides_;
};

enum class ParallelRun : std::uint8_t { off, on };

struct RunOptions {
    /// Images per run; every buffer must then hold that many tensors back to
    /// back (the NPU honours the batch even on a fixed-batch model, measured).
    /// nullopt: the runtime detects it; buffers are checked for one image.
    std::optional<std::uint32_t> batch     = std::nullopt;
    ParallelRun parallel                   = ParallelRun::off;
    std::optional<std::uint32_t> wbt_index = std::nullopt; // weight table to use
};

/// Proof that the NPU runtime is initialized (`AX_ENGINE_Init`), in one
/// virtual-NPU mode for the whole process.
class Npu {
public:
    /// Joins the live runtime if its mode is `mode`; a different mode while
    /// it is live is an error (the SDK has one mode per init).
    [[nodiscard]] static std::expected<Npu, std::string> acquire(const Sys& sys, VirtualNpu mode);

    Npu(const Npu&)            = default;
    Npu& operator=(const Npu&) = default;
    ~Npu()                     = default;

    [[nodiscard]] VirtualNpu mode() const noexcept { return mode_; }

    /// `AX_ENGINE_GetVNPUAttr`: the mode the runtime reports.
    [[nodiscard]] std::expected<VirtualNpu, std::string> reported_mode() const;

    [[nodiscard]] std::string version() const;

    /// The core configuration a serialized model targets.
    [[nodiscard]] std::expected<ModelType, std::string> model_type(std::span<const std::byte> model) const;

    /// `AX_ENGINE_NPUReset`: resets the NPU hardware under every model.
    void reset_hardware() const noexcept;

    [[nodiscard]] const Sys& sys() const noexcept { return sys_; }

private:
    Npu(const Sys& sys, std::shared_ptr<const void> use, VirtualNpu mode) noexcept
        : sys_{sys}, use_{std::move(use)}, mode_{mode} {}

    Sys sys_;
    std::shared_ptr<const void> use_;
    VirtualNpu mode_;
};

struct ModelOptions {
    std::optional<NpuSet> affinity = std::nullopt;
    std::string name               = {}; // shown in NPU diagnostics
};

class ModelContext;

/// A loaded model (`AX_ENGINE_CreateHandleV2` / `DestroyHandle`). Keeps its
/// own copy of the serialized model. A shared handle.
class Model {
public:
    [[nodiscard]] static std::expected<Model, std::string>
        load(const Npu& npu, std::span<const std::byte> model, const ModelOptions& options = {});

    Model(const Model&)            = default;
    Model& operator=(const Model&) = default;
    ~Model()                       = default;

    [[nodiscard]] const IoInfo& io() const noexcept;

    /// IO descriptions of the model's IO groups (`AX_ENGINE_GetGroupIOInfo`),
    /// for `ModelContext::run_group`.
    [[nodiscard]] std::span<const IoInfo> groups() const noexcept;

    [[nodiscard]] ModelType type() const noexcept;
    [[nodiscard]] std::string tools_version() const;

    [[nodiscard]] std::expected<NpuSet, std::string> affinity() const;
    [[nodiscard]] std::expected<void, std::string> set_affinity(NpuSet cores) const;

    /// CMM the model occupies.
    [[nodiscard]] std::expected<std::uint32_t, std::string> cmm_usage() const;

    /// An execution context (`AX_ENGINE_CreateContextV2`). Contexts run
    /// independently; each is used by one thread at a time.
    [[nodiscard]] std::expected<ModelContext, std::string> create_context() const;

private:
    friend class ModelContext;
    struct State;

    explicit Model(std::shared_ptr<const State> state) noexcept : state_{std::move(state)} {}

    std::shared_ptr<const State> state_;
};

class ModelContext {
public:
    ModelContext(const ModelContext&)            = default;
    ModelContext& operator=(const ModelContext&) = default;
    ~ModelContext()                              = default;

    /// One inference (`AX_ENGINE_RunSyncV2`). Buffer counts must match the
    /// model's IO and each buffer must hold its tensor.
    [[nodiscard]] std::expected<void, std::string> run(
        std::span<const TensorView> inputs, std::span<const TensorView> outputs,
        const RunOptions& options = {}) const;

    /// As `run`, for IO group `group` (`AX_ENGINE_RunGroupIOSync`). Only for
    /// models with more than one IO group: for a single-group model the SDK
    /// call crashes (measured), so it is refused; `run` executes that group.
    [[nodiscard]] std::expected<void, std::string> run_group(
        std::size_t group, std::span<const TensorView> inputs, std::span<const TensorView> outputs,
        const RunOptions& options = {}) const;

    [[nodiscard]] const Model& model() const noexcept { return model_; }

private:
    friend class Model;
    struct State;

    ModelContext(Model model, std::shared_ptr<const State> state) noexcept
        : model_{std::move(model)}, state_{std::move(state)} {}

    Model model_;
    std::shared_ptr<const State> state_;
};

} // namespace axera
