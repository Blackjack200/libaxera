#include <axera/engine/engine.hpp>
#include <axera/sys/cmm.hpp>
#include <axera/sys/interop.hpp>
#include <axera/sys/module_init.hpp>
#include <axera/sys/status.hpp>
#include <axera/sys/sys.hpp>

#include <cstddef>
#include <cstdint>
#include <expected>
#include <format>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <ax_engine_api.h>
#include <ax_sys_api.h>

namespace axera {

namespace {

static_assert(static_cast<int>(VirtualNpu::little_big) == AX_ENGINE_VIRTUAL_NPU_LITTLE_BIG);
static_assert(static_cast<int>(ModelType::type2) == AX_ENGINE_MODEL_TYPE2);
static_assert(static_cast<int>(TensorLayout::nchw) == AX_ENGINE_TENSOR_LAYOUT_NCHW);
static_assert(static_cast<int>(TensorMemory::ocm) == AX_ENGINE_MT_OCM);

/// The NPU runtime is initialized once per process in one mode.
struct NpuRegistry {
    ModuleRegistry module;
    std::optional<VirtualNpu> mode; // of the live init
};

NpuRegistry& npu_registry() noexcept {
    static NpuRegistry instance;
    return instance;
}

[[nodiscard]] std::expected<ModelType, std::string> model_type_from(AX_ENGINE_MODEL_TYPE_T type) {
    switch (type) {
    case AX_ENGINE_MODEL_TYPE0: return ModelType::type0;
    case AX_ENGINE_MODEL_TYPE1: return ModelType::type1;
    case AX_ENGINE_MODEL_TYPE2: return ModelType::type2;
    case AX_ENGINE_MODEL_TYPE_BUTT: break;
    }
    return std::unexpected(std::format("unknown model type {}", static_cast<int>(type)));
}

[[nodiscard]] std::optional<DataType> data_type_from(AX_ENGINE_DATA_TYPE_T t) noexcept {
    switch (t) {
    case AX_ENGINE_DT_UNKNOWN: return DataType::unknown;
    case AX_ENGINE_DT_UINT8: return DataType::uint8;
    case AX_ENGINE_DT_UINT16: return DataType::uint16;
    case AX_ENGINE_DT_FLOAT32: return DataType::float32;
    case AX_ENGINE_DT_SINT16: return DataType::sint16;
    case AX_ENGINE_DT_SINT8: return DataType::sint8;
    case AX_ENGINE_DT_SINT32: return DataType::sint32;
    case AX_ENGINE_DT_UINT32: return DataType::uint32;
    case AX_ENGINE_DT_FLOAT64: return DataType::float64;
    case AX_ENGINE_DT_BFLOAT16: return DataType::bfloat16;
    case AX_ENGINE_DT_UINT10_PACKED: return DataType::uint10_packed;
    case AX_ENGINE_DT_UINT12_PACKED: return DataType::uint12_packed;
    case AX_ENGINE_DT_UINT14_PACKED: return DataType::uint14_packed;
    case AX_ENGINE_DT_UINT16_PACKED: return DataType::uint16_packed;
    }
    return std::nullopt;
}

[[nodiscard]] std::optional<ColorSpace> color_space_from(AX_ENGINE_COLOR_SPACE_T c) noexcept {
    switch (c) {
    case AX_ENGINE_CS_FEATUREMAP: return ColorSpace::featuremap;
    case AX_ENGINE_CS_RAW8: return ColorSpace::raw8;
    case AX_ENGINE_CS_RAW10: return ColorSpace::raw10;
    case AX_ENGINE_CS_RAW12: return ColorSpace::raw12;
    case AX_ENGINE_CS_RAW14: return ColorSpace::raw14;
    case AX_ENGINE_CS_RAW16: return ColorSpace::raw16;
    case AX_ENGINE_CS_NV12: return ColorSpace::nv12;
    case AX_ENGINE_CS_NV21: return ColorSpace::nv21;
    case AX_ENGINE_CS_RGB: return ColorSpace::rgb;
    case AX_ENGINE_CS_BGR: return ColorSpace::bgr;
    case AX_ENGINE_CS_RGBA: return ColorSpace::rgba;
    case AX_ENGINE_CS_GRAY: return ColorSpace::gray;
    case AX_ENGINE_CS_YUV444: return ColorSpace::yuv444;
    }
    return std::nullopt;
}

/// The SDK hands out C arrays with a count; this is the one place that turns
/// them into spans.
template <typename T>
[[nodiscard]] std::span<const T> sdk_array(const T* first, std::size_t count) noexcept {
    if (first == nullptr) {
        return {};
    }
#if defined(__clang__)
#pragma clang unsafe_buffer_usage begin
#endif
    return {first, count};
#if defined(__clang__)
#pragma clang unsafe_buffer_usage end
#endif
}

[[nodiscard]] std::expected<TensorInfo, std::string> tensor_from(const AX_ENGINE_IOMETA_T& meta) {
    const auto data_type = data_type_from(meta.eDataType);
    if (!data_type) {
        return std::unexpected(std::format("tensor with unknown data type {}", static_cast<int>(meta.eDataType)));
    }
    if (meta.eLayout < AX_ENGINE_TENSOR_LAYOUT_UNKNOWN || meta.eLayout > AX_ENGINE_TENSOR_LAYOUT_NCHW ||
        meta.eMemoryType < AX_ENGINE_MT_PHYSICAL || meta.eMemoryType > AX_ENGINE_MT_OCM) {
        return std::unexpected(std::string{"tensor with unknown layout or memory type"});
    }
    if (meta.nShapeSize != 0 && meta.pShape == nullptr) {
        return std::unexpected(std::string{"tensor has dimensions but no shape"});
    }
    const auto shape = sdk_array(meta.pShape, meta.nShapeSize);
    TensorInfo info{
        .name               = meta.pName != nullptr ? std::string{meta.pName} : std::string{},
        .shape              = {shape.begin(), shape.end()},
        .layout             = static_cast<TensorLayout>(meta.eLayout),
        .memory             = static_cast<TensorMemory>(meta.eMemoryType),
        .data_type          = *data_type,
        .color_space        = std::nullopt,
        .size_bytes         = meta.nSize,
        .quantization_value = meta.nQuantizationValue,
        .strides            = std::nullopt,
    };
    if (meta.pExtraMeta != nullptr) {
        info.color_space = color_space_from(meta.pExtraMeta->eColorSpace);
    }
    if (meta.pStride != nullptr) {
        const auto strides = sdk_array(meta.pStride, meta.nShapeSize);
        info.strides.emplace(strides.begin(), strides.end());
    }
    return info;
}

[[nodiscard]] std::expected<IoInfo, std::string> io_from(const AX_ENGINE_IO_INFO_T& io) {
    if ((io.nInputSize != 0 && io.pInputs == nullptr) || (io.nOutputSize != 0 && io.pOutputs == nullptr)) {
        return std::unexpected(std::string{"IO metadata has a count but no tensor array"});
    }
    IoInfo info{
        .inputs    = {},
        .outputs   = {},
        .max_batch = io.nMaxBatchSize,
        .batch     = io.bDynamicBatchSize == AX_TRUE ? BatchSize::dynamic : BatchSize::fixed,
    };
    for (const AX_ENGINE_IOMETA_T& m : sdk_array(io.pInputs, io.nInputSize)) {
        auto t = tensor_from(m);
        if (!t) {
            return std::unexpected(std::format("input '{}': {}", m.pName != nullptr ? m.pName : "", t.error()));
        }
        info.inputs.push_back(*std::move(t));
    }
    for (const AX_ENGINE_IOMETA_T& m : sdk_array(io.pOutputs, io.nOutputSize)) {
        auto t = tensor_from(m);
        if (!t) {
            return std::unexpected(std::format("output '{}': {}", m.pName != nullptr ? m.pName : "", t.error()));
        }
        info.outputs.push_back(*std::move(t));
    }
    return info;
}

} // namespace

// --- Npu -----------------------------------------------------------------------

std::expected<Npu, std::string> Npu::acquire(const Sys& sys, VirtualNpu mode) {
    NpuRegistry& reg = npu_registry();
    // The module lock orders this against a concurrent last release; the mode
    // check is taken under the same lock via the init callback.
    auto use = acquire_module(
        reg.module, sys, "AX_ENGINE_Init",
        [&reg, mode]() -> std::int32_t {
            AX_ENGINE_NPU_ATTR_T attr{};
            attr.eHardMode = static_cast<AX_ENGINE_NPU_MODE_T>(mode);
            const AX_S32 status = AX_ENGINE_Init(&attr);
            if (status == 0) {
                reg.mode = mode;
            }
            return status;
        },
        +[]() -> std::int32_t { return AX_ENGINE_Deinit(); }, "AX_ENGINE_Deinit");
    if (!use) {
        return std::unexpected(std::move(use).error());
    }
    {
        const std::scoped_lock lock{reg.module.mutex};
        if (reg.mode != mode) {
            return std::unexpected(std::format(
                "NPU runtime already initialized in virtual-NPU mode {}, requested {}",
                static_cast<int>(reg.mode.value_or(mode)), static_cast<int>(mode)));
        }
    }
    return Npu{sys, *std::move(use), mode};
}

std::expected<VirtualNpu, std::string> Npu::reported_mode() const {
    AX_ENGINE_NPU_ATTR_T attr{};
    if (auto ok = check_status("AX_ENGINE_GetVNPUAttr", AX_ENGINE_GetVNPUAttr(&attr)); !ok) {
        return std::unexpected(std::move(ok).error());
    }
    if (attr.eHardMode < AX_ENGINE_VIRTUAL_NPU_DISABLE || attr.eHardMode >= AX_ENGINE_VIRTUAL_NPU_BUTT) {
        return std::unexpected(std::format("unknown virtual-NPU mode {}", static_cast<int>(attr.eHardMode)));
    }
    return static_cast<VirtualNpu>(attr.eHardMode);
}

std::string Npu::version() const {
    const AX_CHAR* v = AX_ENGINE_GetVersion();
    return v != nullptr ? std::string{v} : std::string{};
}

std::expected<ModelType, std::string> Npu::model_type(std::span<const std::byte> model) const {
    if (model.empty() || model.size() > std::numeric_limits<AX_U32>::max()) {
        return std::unexpected(std::format("model of {} B cannot be inspected", model.size()));
    }
    AX_ENGINE_MODEL_TYPE_T type{};
    if (auto ok = check_status(
            "AX_ENGINE_GetModelType",
            AX_ENGINE_GetModelType(model.data(), static_cast<AX_U32>(model.size()), &type));
        !ok) {
        return std::unexpected(std::move(ok).error());
    }
    return model_type_from(type);
}

void Npu::reset_hardware() const noexcept { AX_ENGINE_NPUReset(); }

// --- Model ---------------------------------------------------------------------

struct Model::State {
    State(const Npu& npu, std::vector<std::byte> data) : npu{npu}, data{std::move(data)} {}
    State(const State&)            = delete;
    State& operator=(const State&) = delete;

    ~State() {
        if (handle != nullptr) {
            if (const AX_S32 status = AX_ENGINE_DestroyHandle(handle); status != 0) {
                report_teardown_failure("AX_ENGINE_DestroyHandle", status);
            }
        }
    }

    Npu npu;                      // runtime outlives the handle
    std::vector<std::byte> data;  // serialized model, alive as long as the handle
    std::vector<AX_S8> name;      // passed to the SDK by pointer; lives with the handle
    AX_ENGINE_HANDLE handle = nullptr;
    IoInfo io;
    std::vector<IoInfo> groups;
    ModelType type = ModelType::type0;
};

std::expected<Model, std::string>
    Model::load(const Npu& npu, std::span<const std::byte> model, const ModelOptions& options) {
    if (model.empty() || model.size() > std::numeric_limits<AX_U32>::max()) {
        return std::unexpected(std::format("model of {} B cannot be loaded", model.size()));
    }
    auto state = std::make_shared<State>(npu, std::vector<std::byte>(model.begin(), model.end()));

    AX_ENGINE_HANDLE_EXTRA_T extra{};
    extra.nNpuSet = options.affinity ? std::to_underlying(*options.affinity) : 0U;
    if (!options.name.empty()) {
        state->name.assign(options.name.size() + 1, 0);
        if (!to_sdk_name(options.name, state->name)) {
            return std::unexpected(std::format("model name '{}' contains a NUL", options.name));
        }
        extra.pName = state->name.data();
    }

    if (auto ok = check_status(
            "AX_ENGINE_CreateHandleV2",
            AX_ENGINE_CreateHandleV2(
                &state->handle, state->data.data(), static_cast<AX_U32>(state->data.size()), &extra));
        !ok) {
        return std::unexpected(std::move(ok).error());
    }
    if (state->handle == nullptr) {
        return std::unexpected(std::string{"AX_ENGINE_CreateHandleV2 returned no handle"});
    }

    AX_ENGINE_IO_INFO_T* io = nullptr;
    if (auto ok = check_status("AX_ENGINE_GetIOInfo", AX_ENGINE_GetIOInfo(state->handle, &io)); !ok) {
        return std::unexpected(std::move(ok).error());
    }
    if (io == nullptr) {
        return std::unexpected(std::string{"AX_ENGINE_GetIOInfo returned no IO metadata"});
    }
    auto parsed = io_from(*io);
    if (!parsed) {
        return std::unexpected(std::move(parsed).error());
    }
    state->io = *std::move(parsed);

    AX_U32 group_count = 0;
    if (auto ok = check_status("AX_ENGINE_GetGroupIOInfoCount", AX_ENGINE_GetGroupIOInfoCount(state->handle, &group_count));
        !ok) {
        return std::unexpected(std::move(ok).error());
    }
    for (AX_U32 g = 0; g < group_count; ++g) {
        AX_ENGINE_IO_INFO_T* group = nullptr;
        if (auto ok = check_status("AX_ENGINE_GetGroupIOInfo", AX_ENGINE_GetGroupIOInfo(state->handle, g, &group)); !ok) {
            return std::unexpected(std::move(ok).error());
        }
        if (group == nullptr) {
            return std::unexpected(std::format("AX_ENGINE_GetGroupIOInfo returned no IO metadata for group {}", g));
        }
        auto info = io_from(*group);
        if (!info) {
            return std::unexpected(std::format("IO group {}: {}", g, info.error()));
        }
        state->groups.push_back(*std::move(info));
    }

    AX_ENGINE_MODEL_TYPE_T type{};
    if (auto ok = check_status("AX_ENGINE_GetHandleModelType", AX_ENGINE_GetHandleModelType(state->handle, &type)); !ok) {
        return std::unexpected(std::move(ok).error());
    }
    auto model_type = model_type_from(type);
    if (!model_type) {
        return std::unexpected(std::move(model_type).error());
    }
    state->type = *model_type;
    return Model{std::move(state)};
}

const IoInfo& Model::io() const noexcept { return state_->io; }
std::span<const IoInfo> Model::groups() const noexcept { return state_->groups; }
ModelType Model::type() const noexcept { return state_->type; }

std::string Model::tools_version() const {
    const AX_CHAR* v = AX_ENGINE_GetModelToolsVersion(state_->handle);
    return v != nullptr ? std::string{v} : std::string{};
}

std::expected<NpuSet, std::string> Model::affinity() const {
    AX_ENGINE_NPU_SET_T set = 0;
    return check_status("AX_ENGINE_GetAffinity", AX_ENGINE_GetAffinity(state_->handle, &set)).transform([&set] {
        return NpuSet{set};
    });
}

std::expected<void, std::string> Model::set_affinity(NpuSet cores) const {
    return check_status("AX_ENGINE_SetAffinity", AX_ENGINE_SetAffinity(state_->handle, std::to_underlying(cores)));
}

std::expected<std::uint32_t, std::string> Model::cmm_usage() const {
    AX_ENGINE_CMM_INFO info{};
    return check_status("AX_ENGINE_GetCMMUsage", AX_ENGINE_GetCMMUsage(state_->handle, &info)).transform([&info] {
        return info.nCMMSize;
    });
}

// --- ModelContext ----------------------------------------------------------------

struct ModelContext::State {
    AX_ENGINE_CONTEXT_T context = nullptr; // freed with the model handle; the SDK has no destroy
};

std::expected<ModelContext, std::string> Model::create_context() const {
    AX_ENGINE_CONTEXT_T context = nullptr;
    if (auto ok = check_status("AX_ENGINE_CreateContextV2", AX_ENGINE_CreateContextV2(state_->handle, &context)); !ok) {
        return std::unexpected(std::move(ok).error());
    }
    if (context == nullptr) {
        return std::unexpected(std::string{"AX_ENGINE_CreateContextV2 returned no context"});
    }
    return ModelContext{*this, std::make_shared<const ModelContext::State>(ModelContext::State{context})};
}

namespace {

/// Everything one run hands the SDK, alive for the duration of the call.
struct RunIo {
    std::vector<AX_ENGINE_IO_BUFFER_T> inputs;
    std::vector<AX_ENGINE_IO_BUFFER_T> outputs;
    std::vector<std::vector<AX_S32>> strides;
    AX_ENGINE_IO_SETTING_T setting{};
    AX_ENGINE_IO_T io{};
};

[[nodiscard]] std::optional<std::uint32_t> element_bytes(DataType type) noexcept {
    switch (type) {
    case DataType::uint8:
    case DataType::sint8: return 1;
    case DataType::uint16:
    case DataType::sint16:
    case DataType::bfloat16:
    case DataType::uint10_packed:
    case DataType::uint12_packed:
    case DataType::uint14_packed:
    case DataType::uint16_packed: return 2;
    case DataType::float32:
    case DataType::sint32:
    case DataType::uint32: return 4;
    case DataType::float64: return 8;
    case DataType::unknown: return std::nullopt;
    }
    return std::nullopt;
}

[[nodiscard]] std::expected<void, std::string> check_strides(
    std::string_view what, const TensorInfo& tensor, const TensorView& view, std::uint32_t images) {
    const auto& strides = *view.strides();
    if (strides.empty() || strides.size() != tensor.shape.size()) {
        return std::unexpected(std::format(
            "{} '{}': {} strides for a {}-d tensor", what, tensor.name, strides.size(), tensor.shape.size()));
    }
    const auto item_bytes = element_bytes(tensor.data_type);
    if (!item_bytes) {
        return std::unexpected(std::format("{} '{}': custom strides need a known data type", what, tensor.name));
    }
    const std::uint64_t capacity = view.bytes().size() / images;
    std::uint64_t required       = *item_bytes;
    for (std::size_t dimension = 0; dimension < strides.size(); ++dimension) {
        const std::int32_t count  = tensor.shape[dimension];
        const std::int32_t stride = strides[dimension];
        if (count <= 0 || stride < 0) {
            return std::unexpected(std::format(
                "{} '{}': dimension {} has size {} and stride {}", what, tensor.name, dimension, count, stride));
        }
        const std::uint32_t elements = static_cast<std::uint32_t>(count - 1);
        const std::uint32_t step     = static_cast<std::uint32_t>(stride);
        if (required > capacity || (step != 0 && elements > (capacity - required) / step)) {
            return std::unexpected(std::format("{} '{}': strides exceed the buffer", what, tensor.name));
        }
        required += std::uint64_t{elements} * step;
    }
    return {};
}

/// `images` is the batch the run asks for: the NPU reads and writes that many
/// tensors back to back (measured: batch 2 on a fixed-batch-1 model is
/// accepted and writes two outputs), so every buffer must hold that many.
[[nodiscard]] std::expected<void, std::string> fill(
    std::string_view what, std::span<const TensorView> views, std::span<const TensorInfo> tensors,
    std::uint32_t images, std::vector<AX_ENGINE_IO_BUFFER_T>& out, std::vector<std::vector<AX_S32>>& strides) {
    if (views.size() != tensors.size()) {
        return std::unexpected(std::format("{} {} buffers for {} tensors", views.size(), what, tensors.size()));
    }
    out.resize(views.size());
    for (std::size_t i = 0; i < views.size(); ++i) {
        const TensorView& v       = views[i];
        const TensorInfo& t       = tensors[i];
        const std::uint64_t needs = std::uint64_t{t.size_bytes} * images;
        if (v.bytes().size() < needs || v.bytes().size() > std::numeric_limits<AX_U32>::max()) {
            return std::unexpected(std::format("{} '{}': buffer of {} B, {} × tensor needs {} B", what, t.name,
                                               v.bytes().size(), images, needs));
        }
        AX_ENGINE_IO_BUFFER_T& b = out[i];
        b.phyAddr  = std::to_underlying(v.phys());
        b.pVirAddr = v.bytes().data();
        b.nSize    = static_cast<AX_U32>(v.bytes().size());
        if (v.strides()) {
            if (auto ok = check_strides(what, t, v, images); !ok) {
                return ok;
            }
            strides.emplace_back(v.strides()->begin(), v.strides()->end());
            b.pStride     = strides.back().data();
            b.nStrideSize = static_cast<AX_U8>(strides.back().size());
        }
    }
    return {};
}

template <typename Invoke>
[[nodiscard]] std::expected<void, std::string> run_with(
    const IoInfo& info, std::span<const TensorView> inputs, std::span<const TensorView> outputs,
    const RunOptions& options, Invoke&& invoke) {
    if (options.batch && *options.batch == 0) {
        return std::unexpected(std::string{"batch 0; leave it unset to let the runtime detect it"});
    }
    if (options.batch && info.batch == BatchSize::dynamic && info.max_batch != 0 && *options.batch > info.max_batch) {
        return std::unexpected(std::format("batch {} beyond the model's {}", *options.batch, info.max_batch));
    }
    const std::uint32_t images = options.batch.value_or(1);

    RunIo run;
    // Reserve so the stride vectors never move while buffers point at them.
    run.strides.reserve(inputs.size() + outputs.size());
    if (auto ok = fill("input", inputs, info.inputs, images, run.inputs, run.strides); !ok) {
        return ok;
    }
    if (auto ok = fill("output", outputs, info.outputs, images, run.outputs, run.strides); !ok) {
        return ok;
    }
    run.io.pInputs      = run.inputs.data();
    run.io.nInputSize   = static_cast<AX_U32>(run.inputs.size());
    run.io.pOutputs     = run.outputs.data();
    run.io.nOutputSize  = static_cast<AX_U32>(run.outputs.size());
    run.io.nBatchSize   = options.batch.value_or(0);
    run.io.nParallelRun = options.parallel == ParallelRun::on ? 1U : 0U;
    if (options.wbt_index) {
        run.setting.nWbtIndex = *options.wbt_index;
        run.io.pIoSetting     = &run.setting;
    }

    return std::forward<Invoke>(invoke)(&run.io);
}

} // namespace

std::expected<void, std::string> ModelContext::run(
    std::span<const TensorView> inputs, std::span<const TensorView> outputs, const RunOptions& options) const {
    return run_with(model_.io(), inputs, outputs, options, [this](AX_ENGINE_IO_T* io) {
        return check_status("AX_ENGINE_RunSyncV2", AX_ENGINE_RunSyncV2(model_.state_->handle, state_->context, io));
    });
}

std::expected<void, std::string> ModelContext::run_group(
    std::size_t group, std::span<const TensorView> inputs, std::span<const TensorView> outputs,
    const RunOptions& options) const {
    if (group >= model_.groups().size()) {
        return std::unexpected(std::format("IO group {} of {}", group, model_.groups().size()));
    }
    // A model with only its default group has no group tables in the runtime:
    // AX_ENGINE_RunGroupIOSync dereferences NULL for it (measured on AX650,
    // runtime 2.12.0s). That one group is exactly what `run` executes.
    if (model_.groups().size() == 1) {
        return std::unexpected(std::string{"model has a single IO group; use run()"});
    }
    return run_with(model_.groups()[group], inputs, outputs, options, [this, group](AX_ENGINE_IO_T* io) {
        return check_status(
            "AX_ENGINE_RunGroupIOSync",
            AX_ENGINE_RunGroupIOSync(model_.state_->handle, state_->context, static_cast<AX_U32>(group), io));
    });
}

} // namespace axera
