#include <axera/frame/sdk.hpp>
#include <axera/pool/pool.hpp>
#include <axera/sys/interop.hpp>
#include <axera/sys/module.hpp>
#include <axera/sys/module_init.hpp>
#include <axera/sys/status.hpp>
#include <axera/sys/sys.hpp>
#include <axera/sys/timeout.hpp>
#include <axera/vin/sdk.hpp>
#include <axera/vin/types.hpp>
#include <axera/vin/vin.hpp>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <format>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <ax_pool_type.h>
#include <ax_vin_api.h>
#include <ax_vin_error_code.h>

namespace axera::vin {

namespace {

[[nodiscard]] constexpr AX_BOOL ax_bool(bool b) noexcept { return b ? AX_TRUE : AX_FALSE; }

template <class T, std::size_t N>
[[nodiscard]] constexpr std::span<T, N> view(T (&array)[N]) noexcept {
    return std::span<T, N>{array};
}

/// Timeouts and empty queues are normal outcomes of a bounded wait.
[[nodiscard]] bool empty_or_timeout(AX_S32 status) noexcept {
    const auto error = static_cast<std::uint32_t>(status) & 0xFFU;
    return error == AX_ERR_TIMED_OUT || error == AX_ERR_QUEUE_EMPTY || error == AX_ERR_BUF_EMPTY;
}

[[nodiscard]] bool full_or_timeout(AX_S32 status) noexcept {
    const auto error = static_cast<std::uint32_t>(status) & 0xFFU;
    return error == AX_ERR_TIMED_OUT || error == AX_ERR_QUEUE_FULL || error == AX_ERR_BUF_FULL;
}

template <class T>
[[nodiscard]] std::expected<T, std::string> fail(std::string message) {
    return std::unexpected(std::move(message));
}

[[nodiscard]] std::expected<void, std::string> check(std::string_view call, AX_S32 status) {
    return check_status(call, status);
}

/// Read an SDK struct with `get`, then parse it.
template <class Sdk, class Get>
[[nodiscard]] auto read_parsed(std::string_view call, Get&& get)
    -> decltype(sdk::from_sdk(std::declval<const Sdk&>())) {
    Sdk raw{};
    if (auto ok = check_status(call, std::forward<Get>(get)(raw)); !ok) {
        return std::unexpected(std::move(ok).error());
    }
    return sdk::from_sdk(raw);
}

template <class E, class S>
[[nodiscard]] std::expected<E, std::string> parse_enum(std::string_view what, S value, std::initializer_list<E> all) {
    for (const E e : all) {
        if (static_cast<long long>(std::to_underlying(e)) == static_cast<long long>(value)) {
            return e;
        }
    }
    return fail<E>(std::format("{}: unknown value {}", what, static_cast<long long>(value)));
}

[[nodiscard]] Status status_from(const AX_VIN_DEV_STATUS_T& s) noexcept {
    return Status{.enabled       = s.bEnable == AX_TRUE,
                  .interrupts    = s.nIntCnt,
                  .sequence      = s.nFrameSeqNum,
                  .frame_rate    = s.fFrameRate,
                  .lost_frames   = s.nLostFrameCnt,
                  .pool_failures = s.nVbFailCnt,
                  .block_id      = s.nBlkId};
}

[[nodiscard]] Status status_from(const AX_VIN_PIPE_STATUS_T& s) noexcept {
    return Status{s.bEnable == AX_TRUE, s.nIntCnt, s.nFrameSeqNum, s.fFrameRate, s.nLostFrameCnt, s.nVbFailCnt, s.nBlkId};
}

[[nodiscard]] Status status_from(const AX_VIN_CHN_STATUS_T& s) noexcept {
    return Status{s.bEnable == AX_TRUE, s.nIntCnt, s.nFrameSeqNum, s.fFrameRate, s.nLostFrameCnt, s.nVbFailCnt, s.nBlkId};
}

[[nodiscard]] std::expected<Wait, std::string> wait_result(std::string_view call, AX_S32 status) {
    if (status == 0) {
        return Wait::fired;
    }
    if ((static_cast<std::uint32_t>(status) & 0xFFU) == AX_ERR_TIMED_OUT) {
        return Wait::timed_out;
    }
    return fail<Wait>(call_failed(call, status));
}

// --- Switches ------------------------------------------------------------------------

/// Undoes one SDK switch on destruction.
class Switch {
public:
    Switch(std::shared_ptr<const void> keep, std::move_only_function<AX_S32()> off, std::string_view off_name) noexcept
        : keep_{std::move(keep)}, off_{std::move(off)}, off_name_{off_name} {}
    Switch(const Switch&)            = delete;
    Switch& operator=(const Switch&) = delete;
    ~Switch() {
        if (const AX_S32 s = off_(); s != 0) {
            report_teardown_failure(off_name_, s);
        }
    }

private:
    std::shared_ptr<const void> keep_;
    std::move_only_function<AX_S32()> off_;
    std::string_view off_name_;
};

} // namespace

class ActiveAccess {
public:
    /// Run `on`; on success the returned token runs `off` with its last copy.
    static std::expected<Active, std::string> switch_on(std::shared_ptr<const void> keep, std::string_view on_name,
                                                        AX_S32 on_status, std::move_only_function<AX_S32()> off,
                                                        std::string_view off_name) {
        if (auto ok = check_status(on_name, on_status); !ok) {
            return std::unexpected(std::move(ok).error());
        }
        return Active{std::make_shared<const Switch>(std::move(keep), std::move(off), off_name)};
    }
};

namespace {

// --- Lent frames --------------------------------------------------------------------

/// Returns one lent `AX_IMG_INFO_T` to its queue.
class Lease {
public:
    using Release = AX_S32 (*)(const AX_IMG_INFO_T&, std::uint8_t, std::uint8_t, std::uint8_t);

    Lease(std::shared_ptr<const void> keep, const AX_IMG_INFO_T& info, std::move_only_function<AX_S32(AX_IMG_INFO_T&)> release,
          std::string_view release_name) noexcept
        : keep_{std::move(keep)}, info_{info}, release_{std::move(release)}, release_name_{release_name} {}
    Lease(const Lease&)            = delete;
    Lease& operator=(const Lease&) = delete;
    ~Lease() {
        if (const AX_S32 s = release_(info_); s != 0) {
            report_teardown_failure(release_name_, s);
        }
    }

private:
    std::shared_ptr<const void> keep_;
    AX_IMG_INFO_T info_;
    std::move_only_function<AX_S32(AX_IMG_INFO_T&)> release_;
    std::string_view release_name_;
};

/// Turn the result of an `AX_VIN_Get*Frame` into a lent `IspImage`.
[[nodiscard]] std::expected<std::optional<IspImage>, std::string>
    lend(const Sys& sys, std::shared_ptr<const void> keep, std::string_view get_name, AX_S32 status,
         const AX_IMG_INFO_T& info, std::move_only_function<AX_S32(AX_IMG_INFO_T&)> release,
         std::string_view release_name) {
    if (status != 0 && empty_or_timeout(status)) {
        return std::nullopt;
    }
    if (auto ok = check_status(get_name, status); !ok) {
        return std::unexpected(std::move(ok).error());
    }
    auto owner = std::make_shared<const Lease>(std::move(keep), info, std::move(release), release_name);
    auto image = sdk::adopt(sys, info, std::move(owner));
    if (!image) {
        return std::unexpected(std::format("{}: {}", get_name, image.error()));
    }
    return std::move(*image);
}

[[nodiscard]] std::expected<Delivery, std::string> delivery(std::string_view call, AX_S32 status) {
    if (status == 0) {
        return Delivery::accepted;
    }
    if (full_or_timeout(status)) {
        return Delivery::queue_full;
    }
    return std::unexpected(call_failed(call, status));
}

ModuleRegistry registry;

} // namespace

// --- Module ----------------------------------------------------------------------------

class VinAccess {
public:
    static const std::shared_ptr<const void>& use(const Vin& vin) noexcept { return vin.use_; }
};

std::expected<Vin, std::string> Vin::acquire(const Sys& sys) {
    auto use = acquire_module(
        registry, sys, "AX_VIN_Init", [] { return AX_VIN_Init(); }, +[]() -> std::int32_t { return AX_VIN_Deinit(); },
        "AX_VIN_Deinit");
    if (!use) {
        return std::unexpected(std::move(use).error());
    }
    return Vin{sys, std::move(*use)};
}

std::expected<void, std::string> Vin::set_pools(std::span<const VinPool> pools) const {
    if (pools.size() > AX_MAX_COMM_POOLS) {
        return std::unexpected(std::format("AX_VIN_SetPoolAttr: {} pools (at most {})", pools.size(), AX_MAX_COMM_POOLS));
    }
    auto plan = std::make_unique<AX_POOL_FLOORPLAN_T>();
    for (std::size_t i = 0; i < pools.size(); ++i) {
        const VinPool& p      = pools[i];
        AX_POOL_CONFIG_T& c   = view(plan->CommPool)[i];
        c.MetaSize            = p.shape.meta_size;
        c.BlkSize             = p.shape.block_size;
        c.BlkCnt              = p.shape.block_count;
        c.IsMergeMode         = AX_FALSE;
        c.CacheMode           = p.caching == Caching::cached ? POOL_CACHE_MODE_CACHED : POOL_CACHE_MODE_NONCACHE;
        const std::string part = p.shape.partition ? p.shape.partition->name() : std::string{"anonymous"};
        if (!to_sdk_name(part, std::span{c.PartitionName}) || !to_sdk_name(p.name, std::span{c.PoolName})) {
            return std::unexpected(std::format("AX_VIN_SetPoolAttr: pool {} name '{}' / partition '{}' too long", i,
                                               p.name, part));
        }
    }
    return check("AX_VIN_SetPoolAttr", AX_VIN_SetPoolAttr(plan.get()));
}

std::expected<StitchGroup, std::string> Vin::stitch(StitchGroupId id, const StitchConfig& config) const {
    if (config.pipes.size() > AX_VIN_STITCH_MAX_PIPE_NUM) {
        return std::unexpected(std::format("AX_VIN_SetStitchGrpAttr: {} pipes (at most {})", config.pipes.size(),
                                           AX_VIN_STITCH_MAX_PIPE_NUM));
    }
    const AX_VIN_STITCH_GRP_ATTR_T on = sdk::to_sdk(config, true);
    const std::uint8_t grp            = id.value();
    auto active                       = ActiveAccess::switch_on(
        use_, "AX_VIN_SetStitchGrpAttr", AX_VIN_SetStitchGrpAttr(grp, &on),
        [grp, off = sdk::to_sdk(config, false)]() mutable { return AX_VIN_SetStitchGrpAttr(grp, &off); },
        "AX_VIN_SetStitchGrpAttr");
    if (!active) {
        return std::unexpected(std::move(active).error());
    }
    return StitchGroup{id, std::move(*active)};
}

std::expected<std::optional<StitchConfig>, std::string> Vin::stitch_config(StitchGroupId id) const {
    AX_VIN_STITCH_GRP_ATTR_T attr{};
    if (auto ok = check("AX_VIN_GetStitchGrpAttr", AX_VIN_GetStitchGrpAttr(id.value(), &attr)); !ok) {
        return std::unexpected(std::move(ok).error());
    }
    return sdk::from_sdk(attr);
}

// --- Device ------------------------------------------------------------------------------

struct Device::State {
    State(Vin vin, DeviceId id) noexcept : vin{std::move(vin)}, id{id} {}
    State(const State&)            = delete;
    State& operator=(const State&) = delete;
    ~State() {
        if (const AX_S32 s = AX_VIN_DestroyDev(id.value()); s != 0) {
            report_teardown_failure("AX_VIN_DestroyDev", s);
        }
    }

    Vin vin;
    DeviceId id;
};

class DeviceAccess {
public:
    static std::shared_ptr<const void> keep(const Device& d) noexcept { return d.state_; }
    static const Sys& sys(const Device& d) noexcept { return d.state_->vin.sys(); }
};

namespace {

[[nodiscard]] std::expected<void, std::string> validate(const DeviceConfig& config) {
    if (config.regions.size() != frames_of(config.hdr_mode)) {
        return std::unexpected(std::format("device config: {} regions for {} exposures", config.regions.size(),
                                           frames_of(config.hdr_mode)));
    }
    return {};
}

} // namespace

std::expected<Device, std::string> Device::create(const Vin& vin, DeviceId id, const DeviceConfig& config) {
    if (auto ok = validate(config); !ok) {
        return std::unexpected(std::format("AX_VIN_CreateDev: {}", ok.error()));
    }
    const AX_VIN_DEV_ATTR_T attr = sdk::to_sdk(config);
    if (auto ok = check("AX_VIN_CreateDev", AX_VIN_CreateDev(id.value(), &attr)); !ok) {
        return std::unexpected(std::move(ok).error());
    }
    return Device{std::make_shared<const State>(vin, id)};
}

DeviceId Device::id() const noexcept { return state_->id; }

std::expected<void, std::string> Device::configure(const DeviceConfig& config) const {
    if (auto ok = validate(config); !ok) {
        return std::unexpected(std::format("AX_VIN_SetDevAttr: {}", ok.error()));
    }
    const AX_VIN_DEV_ATTR_T attr = sdk::to_sdk(config);
    return check("AX_VIN_SetDevAttr", AX_VIN_SetDevAttr(id().value(), &attr));
}

std::expected<DeviceConfig, std::string> Device::config() const {
    return read_parsed<AX_VIN_DEV_ATTR_T>("AX_VIN_GetDevAttr",
                                          [&](AX_VIN_DEV_ATTR_T& a) { return AX_VIN_GetDevAttr(id().value(), &a); });
}

std::expected<void, std::string> Device::bind_receiver(std::uint8_t receiver) const {
    return check("AX_VIN_SetDevBindMipi", AX_VIN_SetDevBindMipi(id().value(), receiver));
}

std::expected<std::uint8_t, std::string> Device::bound_receiver() const {
    AX_U8 rx = 0;
    if (auto ok = check("AX_VIN_GetDevBindMipi", AX_VIN_GetDevBindMipi(id().value(), &rx)); !ok) {
        return std::unexpected(std::move(ok).error());
    }
    return rx;
}

std::expected<void, std::string> Device::bind_pipes(std::span<const PipeBinding> pipes) const {
    if (pipes.empty() || pipes.size() > AX_VIN_MAX_PIPE_NUM) {
        return std::unexpected(std::format("AX_VIN_SetDevBindPipe: {} pipes (1..{})", pipes.size(), AX_VIN_MAX_PIPE_NUM));
    }
    AX_VIN_DEV_BIND_PIPE_T bind{};
    bind.nNum = static_cast<AX_U32>(pipes.size());
    for (std::size_t i = 0; i < pipes.size(); ++i) {
        view(bind.nPipeId)[i] = pipes[i].pipe.value();
        view(bind.nHDRSel)[i] = static_cast<AX_U32>(pipes[i].exposures.to_ulong());
    }
    return check("AX_VIN_SetDevBindPipe", AX_VIN_SetDevBindPipe(id().value(), &bind));
}

std::expected<std::vector<PipeBinding>, std::string> Device::bound_pipes() const {
    AX_VIN_DEV_BIND_PIPE_T bind{};
    if (auto ok = check("AX_VIN_GetDevBindPipe", AX_VIN_GetDevBindPipe(id().value(), &bind)); !ok) {
        return std::unexpected(std::move(ok).error());
    }
    if (bind.nNum > AX_VIN_MAX_PIPE_NUM) {
        return fail<std::vector<PipeBinding>>(std::format("AX_VIN_GetDevBindPipe: {} pipes", bind.nNum));
    }
    std::vector<PipeBinding> out;
    for (std::size_t i = 0; i < bind.nNum; ++i) {
        const auto pipe = PipeId::of(view(bind.nPipeId)[i]);
        if (!pipe) {
            return fail<std::vector<PipeBinding>>(std::format("AX_VIN_GetDevBindPipe: pipe {}", view(bind.nPipeId)[i]));
        }
        out.push_back(PipeBinding{.pipe = *pipe, .exposures = std::bitset<4>{view(bind.nHDRSel)[i] & 0xFU}});
    }
    return out;
}

std::expected<void, std::string> Device::set_dump(DumpQueue queue, std::optional<std::uint32_t> depth) const {
    const AX_VIN_DUMP_ATTR_T d{ax_bool(depth.has_value()), depth.value_or(0)};
    return check("AX_VIN_SetDevDumpAttr",
                 AX_VIN_SetDevDumpAttr(id().value(), static_cast<AX_VIN_DUMP_QUEUE_TYPE_E>(queue), &d));
}

std::expected<std::optional<std::uint32_t>, std::string> Device::dump(DumpQueue queue) const {
    AX_VIN_DUMP_ATTR_T d{};
    if (auto ok = check("AX_VIN_GetDevDumpAttr",
                        AX_VIN_GetDevDumpAttr(id().value(), static_cast<AX_VIN_DUMP_QUEUE_TYPE_E>(queue), &d));
        !ok) {
        return std::unexpected(std::move(ok).error());
    }
    return d.bEnable == AX_TRUE ? std::optional{d.nDepth} : std::nullopt;
}

std::expected<void, std::string> Device::set_private_data(const std::optional<PrivateData>& data) const {
    AX_VIN_PRIVATE_DATA_ATTR_T a{};
    a.bEnable = ax_bool(data.has_value());
    if (data) {
        a.ePrivDataMode = static_cast<AX_PRIVATE_DATA_MODE_E>(data->position);
        for (std::size_t i = 0; i < data->regions.size(); ++i) {
            view(a.tPrivDataRoiRgn)[i] = sdk::to_sdk(data->regions.at(i));
        }
    }
    return check("AX_VIN_SetDevPrivateDataAttr", AX_VIN_SetDevPrivateDataAttr(id().value(), &a));
}

std::expected<std::optional<PrivateData>, std::string> Device::private_data() const {
    AX_VIN_PRIVATE_DATA_ATTR_T a{};
    if (auto ok = check("AX_VIN_GetDevPrivateDataAttr", AX_VIN_GetDevPrivateDataAttr(id().value(), &a)); !ok) {
        return std::unexpected(std::move(ok).error());
    }
    if (a.bEnable != AX_TRUE) {
        return std::nullopt;
    }
    auto position = parse_enum("private data position", a.ePrivDataMode,
                               {PrivateDataPosition::bottom, PrivateDataPosition::top});
    if (!position) {
        return std::unexpected(std::move(position).error());
    }
    PrivateData d{.position = *position, .regions = {}};
    for (std::size_t i = 0; i < d.regions.size(); ++i) {
        d.regions.at(i) = sdk::from_sdk(view(a.tPrivDataRoiRgn)[i]);
    }
    return d;
}

std::expected<void, std::string> Device::set_region_interrupts(RegionInterrupts regions) const {
    AX_FRAME_INTERRUPT_ATTR_T a{};
    for (std::size_t i = 0; i < regions.size(); ++i) {
        view(a.bImgRgnIntEn)[i] = ax_bool(regions.test(i));
    }
    return check("AX_VIN_SetDevFrameInterruptAttr", AX_VIN_SetDevFrameInterruptAttr(id().value(), &a));
}

std::expected<RegionInterrupts, std::string> Device::region_interrupts() const {
    AX_FRAME_INTERRUPT_ATTR_T a{};
    if (auto ok = check("AX_VIN_GetDevFrameInterruptAttr", AX_VIN_GetDevFrameInterruptAttr(id().value(), &a)); !ok) {
        return std::unexpected(std::move(ok).error());
    }
    RegionInterrupts r;
    for (std::size_t i = 0; i < r.size(); ++i) {
        r.set(i, view(a.bImgRgnIntEn)[i] == AX_TRUE);
    }
    return r;
}

std::expected<Active, std::string> Device::enable() const {
    const std::uint8_t dev = id().value();
    return ActiveAccess::switch_on(state_, "AX_VIN_EnableDev", AX_VIN_EnableDev(dev),
                                   [dev] { return AX_VIN_DisableDev(dev); }, "AX_VIN_DisableDev");
}

std::expected<std::optional<IspImage>, std::string> Device::frame(HdrFrame exposure, Timeout timeout) const {
    const std::uint8_t dev = id().value();
    const auto e           = static_cast<AX_SNS_HDR_FRAME_E>(exposure);
    AX_IMG_INFO_T info{};
    const AX_S32 status = AX_VIN_GetDevFrame(dev, e, &info, timeout.sdk_milliseconds());
    return lend(state_->vin.sys(), state_, "AX_VIN_GetDevFrame", status, info,
                [dev, e](AX_IMG_INFO_T& i) { return AX_VIN_ReleaseDevFrame(dev, e, &i); }, "AX_VIN_ReleaseDevFrame");
}

std::expected<std::optional<IspImage>, std::string> Device::frame_ext(HdrFrame exposure, Timeout timeout) const {
    const std::uint8_t dev = id().value();
    const auto e           = static_cast<AX_SNS_HDR_FRAME_E>(exposure);
    AX_IMG_INFO_T info{};
    const AX_S32 status = AX_VIN_GetDevFrameExt(dev, e, &info, timeout.sdk_milliseconds());
    return lend(state_->vin.sys(), state_, "AX_VIN_GetDevFrameExt", status, info,
                [dev, e](AX_IMG_INFO_T& i) { return AX_VIN_ReleaseDevFrameExt(dev, e, &i); },
                "AX_VIN_ReleaseDevFrameExt");
}

std::expected<std::optional<IspImage>, std::string> Device::cached_frame(HdrFrame exposure, std::uint64_t sequence) const {
    const std::uint8_t dev = id().value();
    const auto e           = static_cast<AX_SNS_HDR_FRAME_E>(exposure);
    AX_IMG_INFO_T info{};
    const AX_S32 status = AX_VIN_FindCachedDevFrame(dev, e, sequence, &info);
    const auto error    = static_cast<std::uint32_t>(status) & 0xFFU;
    if (status != 0 && (error == AX_ERR_UNEXIST || error == AX_ERR_QUEUE_EMPTY)) {
        return std::nullopt;
    }
    return lend(state_->vin.sys(), state_, "AX_VIN_FindCachedDevFrame", status, info,
                [dev, e](AX_IMG_INFO_T& i) { return AX_VIN_ReleaseCachedDevFrame(dev, e, &i); },
                "AX_VIN_ReleaseCachedDevFrame");
}

std::expected<std::optional<IspImage>, std::string> Device::non_image_data(HdrFrame exposure, Timeout timeout) const {
    const std::uint8_t dev = id().value();
    const auto e           = static_cast<AX_SNS_HDR_FRAME_E>(exposure);
    AX_IMG_INFO_T info{};
    const AX_S32 status = AX_VIN_GetNonImageData(dev, e, &info, timeout.sdk_milliseconds());
    return lend(state_->vin.sys(), state_, "AX_VIN_GetNonImageData", status, info,
                [dev, e](AX_IMG_INFO_T& i) { return AX_VIN_ReleaseNonImageData(dev, e, &i); },
                "AX_VIN_ReleaseNonImageData");
}

std::expected<Status, std::string> Device::status() const {
    AX_VIN_DEV_STATUS_T s{};
    if (auto ok = check("AX_VIN_QueryDevStatus", AX_VIN_QueryDevStatus(id().value(), &s)); !ok) {
        return std::unexpected(std::move(ok).error());
    }
    return status_from(s);
}

std::expected<void, std::string> Device::trigger(std::uint32_t frames) const {
    const AX_VIN_DEV_TRIGGER_INFO_T info{frames};
    return check("AX_VIN_TriggerDev", AX_VIN_TriggerDev(id().value(), &info));
}

std::expected<Wait, std::string> Device::wait_irq(HdrFrame exposure, DeviceIrq irq, Timeout timeout) const {
    return wait_result("AX_VIN_GetDevIrqTimeOut",
                       AX_VIN_GetDevIrqTimeOut(id().value(), static_cast<AX_SNS_HDR_FRAME_E>(exposure),
                                               static_cast<AX_VIN_DEV_IRQ_TYPE_E>(irq), timeout.sdk_milliseconds()));
}

std::expected<void, std::string> Device::set_power_sync(const PowerSync& sync) const {
    const AX_VIN_POWER_SYNC_ATTR_T a = sdk::to_sdk(sync);
    return check("AX_VIN_SetSyncPowerAttr", AX_VIN_SetSyncPowerAttr(id().value(), &a));
}

std::expected<PowerSync, std::string> Device::power_sync() const {
    return read_parsed<AX_VIN_POWER_SYNC_ATTR_T>(
        "AX_VIN_GetSyncPowerAttr", [&](AX_VIN_POWER_SYNC_ATTR_T& a) { return AX_VIN_GetSyncPowerAttr(id().value(), &a); });
}

std::expected<void, std::string> Device::set_vsync(const SyncSignal& signal) const {
    const AX_VIN_SYNC_SIGNAL_ATTR_T a = sdk::to_sdk(signal);
    return check("AX_VIN_SetVSyncAttr", AX_VIN_SetVSyncAttr(id().value(), &a));
}

std::expected<SyncSignal, std::string> Device::vsync() const {
    return read_parsed<AX_VIN_SYNC_SIGNAL_ATTR_T>(
        "AX_VIN_GetVSyncAttr", [&](AX_VIN_SYNC_SIGNAL_ATTR_T& a) { return AX_VIN_GetVSyncAttr(id().value(), &a); });
}

std::expected<Active, std::string> Device::enable_vsync() const {
    const std::uint8_t dev = id().value();
    return ActiveAccess::switch_on(state_, "AX_VIN_EnableVSync", AX_VIN_EnableVSync(dev),
                                   [dev] { return AX_VIN_DisableVSync(dev); }, "AX_VIN_DisableVSync");
}

std::expected<void, std::string> Device::set_hsync(const SyncSignal& signal) const {
    const AX_VIN_SYNC_SIGNAL_ATTR_T a = sdk::to_sdk(signal);
    return check("AX_VIN_SetHSyncAttr", AX_VIN_SetHSyncAttr(id().value(), &a));
}

std::expected<SyncSignal, std::string> Device::hsync() const {
    return read_parsed<AX_VIN_SYNC_SIGNAL_ATTR_T>(
        "AX_VIN_GetHSyncAttr", [&](AX_VIN_SYNC_SIGNAL_ATTR_T& a) { return AX_VIN_GetHSyncAttr(id().value(), &a); });
}

std::expected<Active, std::string> Device::enable_hsync() const {
    const std::uint8_t dev = id().value();
    return ActiveAccess::switch_on(state_, "AX_VIN_EnableHSync", AX_VIN_EnableHSync(dev),
                                   [dev] { return AX_VIN_DisableHSync(dev); }, "AX_VIN_DisableHSync");
}

std::expected<void, std::string> Device::set_light_sync(const LightSync& sync) const {
    const AX_VIN_LIGHT_SYNC_INFO_T a = sdk::to_sdk(sync);
    return check("AX_VIN_SetLightSyncInfo", AX_VIN_SetLightSyncInfo(id().value(), &a));
}

std::expected<LightSync, std::string> Device::light_sync() const {
    return read_parsed<AX_VIN_LIGHT_SYNC_INFO_T>(
        "AX_VIN_GetLightSyncInfo", [&](AX_VIN_LIGHT_SYNC_INFO_T& a) { return AX_VIN_GetLightSyncInfo(id().value(), &a); });
}

std::expected<void, std::string> Device::set_strobe(std::uint8_t strobe, const StrobeTiming& timing) const {
    const AX_VIN_STROBE_LIGHT_TIMING_ATTR_T a = sdk::to_sdk(timing);
    return check("AX_VIN_SetStrobeTimingAttr", AX_VIN_SetStrobeTimingAttr(id().value(), strobe, &a));
}

std::expected<StrobeTiming, std::string> Device::strobe(std::uint8_t strobe) const {
    return read_parsed<AX_VIN_STROBE_LIGHT_TIMING_ATTR_T>(
        "AX_VIN_GetStrobeTimingAttr",
        [&](AX_VIN_STROBE_LIGHT_TIMING_ATTR_T& a) { return AX_VIN_GetStrobeTimingAttr(id().value(), strobe, &a); });
}

std::expected<Active, std::string> Device::enable_strobe(std::uint8_t strobe) const {
    const std::uint8_t dev = id().value();
    return ActiveAccess::switch_on(state_, "AX_VIN_EnableStrobe", AX_VIN_EnableStrobe(dev, strobe),
                                   [dev, strobe] { return AX_VIN_DisableStrobe(dev, strobe); }, "AX_VIN_DisableStrobe");
}

std::expected<void, std::string> Device::set_flash(std::uint8_t flash, const FlashTiming& timing) const {
    const AX_VIN_FLASH_LIGHT_TIMING_ATTR_T a = sdk::to_sdk(timing);
    return check("AX_VIN_SetFlashTimingAttr", AX_VIN_SetFlashTimingAttr(id().value(), flash, &a));
}

std::expected<FlashTiming, std::string> Device::flash(std::uint8_t flash) const {
    return read_parsed<AX_VIN_FLASH_LIGHT_TIMING_ATTR_T>(
        "AX_VIN_GetFlashTimingAttr",
        [&](AX_VIN_FLASH_LIGHT_TIMING_ATTR_T& a) { return AX_VIN_GetFlashTimingAttr(id().value(), flash, &a); });
}

std::expected<void, std::string> Device::trigger_flash(std::uint8_t flash, const FlashTrigger& trigger) const {
    const AX_VIN_FLASH_TRIGGER_DATA_T d = sdk::to_sdk(trigger);
    return check("AX_VIN_TriggerFlash", AX_VIN_TriggerFlash(id().value(), flash, &d));
}

// --- Pipe --------------------------------------------------------------------------------

struct Pipe::State {
    State(Vin vin, PipeId id) noexcept : vin{std::move(vin)}, id{id} {}
    State(const State&)            = delete;
    State& operator=(const State&) = delete;
    ~State() {
        if (const AX_S32 s = AX_VIN_DestroyPipe(id.value()); s != 0) {
            report_teardown_failure("AX_VIN_DestroyPipe", s);
        }
    }

    Vin vin;
    PipeId id;
};

class PipeAccess {
public:
    static std::shared_ptr<const void> keep(const Pipe& p) noexcept { return p.state_; }
};

std::expected<Pipe, std::string> Pipe::create(const Vin& vin, PipeId id, const PipeConfig& config) {
    const AX_VIN_PIPE_ATTR_T attr = sdk::to_sdk(config);
    if (auto ok = check("AX_VIN_CreatePipe", AX_VIN_CreatePipe(id.value(), &attr)); !ok) {
        return std::unexpected(std::move(ok).error());
    }
    return Pipe{std::make_shared<const State>(vin, id)};
}

PipeId Pipe::id() const noexcept { return state_->id; }
const Vin& Pipe::vin() const noexcept { return state_->vin; }

std::expected<void, std::string> Pipe::configure(const PipeConfig& config) const {
    const AX_VIN_PIPE_ATTR_T attr = sdk::to_sdk(config);
    return check("AX_VIN_SetPipeAttr", AX_VIN_SetPipeAttr(id().value(), &attr));
}

std::expected<PipeConfig, std::string> Pipe::config() const {
    return read_parsed<AX_VIN_PIPE_ATTR_T>("AX_VIN_GetPipeAttr",
                                           [&](AX_VIN_PIPE_ATTR_T& a) { return AX_VIN_GetPipeAttr(id().value(), &a); });
}

std::expected<void, std::string> Pipe::set_low_delay(std::optional<std::uint8_t> slices) const {
    AX_VIN_LOW_DELAY_ATTR_T a{ax_bool(slices.has_value()), slices.value_or(0)};
    return check("AX_VIN_SetPipeLowDelayAttr", AX_VIN_SetPipeLowDelayAttr(id().value(), &a));
}

std::expected<std::optional<std::uint8_t>, std::string> Pipe::low_delay() const {
    AX_VIN_LOW_DELAY_ATTR_T a{};
    if (auto ok = check("AX_VIN_GetPipeLowDelayAttr", AX_VIN_GetPipeLowDelayAttr(id().value(), &a)); !ok) {
        return std::unexpected(std::move(ok).error());
    }
    return a.bEnable == AX_TRUE ? std::optional{a.nSliceNum} : std::nullopt;
}

std::expected<void, std::string> Pipe::set_mirror(Mirror mirror) const {
    return check("AX_VIN_SetPipeMirror", AX_VIN_SetPipeMirror(id().value(), ax_bool(mirror == Mirror::on)));
}

std::expected<Mirror, std::string> Pipe::mirror() const {
    AX_BOOL m = AX_FALSE;
    if (auto ok = check("AX_VIN_GetPipeMirror", AX_VIN_GetPipeMirror(id().value(), &m)); !ok) {
        return std::unexpected(std::move(ok).error());
    }
    return m == AX_TRUE ? Mirror::on : Mirror::off;
}

std::expected<void, std::string> Pipe::set_frame_source(SourceStage stage, FrameSource source) const {
    return check("AX_VIN_SetPipeFrameSource",
                 AX_VIN_SetPipeFrameSource(id().value(), static_cast<AX_VIN_FRAME_SOURCE_ID_E>(stage),
                                           static_cast<AX_VIN_FRAME_SOURCE_TYPE_E>(source)));
}

std::expected<FrameSource, std::string> Pipe::frame_source(SourceStage stage) const {
    AX_VIN_FRAME_SOURCE_TYPE_E t{};
    if (auto ok = check("AX_VIN_GetPipeFrameSource",
                        AX_VIN_GetPipeFrameSource(id().value(), static_cast<AX_VIN_FRAME_SOURCE_ID_E>(stage), &t));
        !ok) {
        return std::unexpected(std::move(ok).error());
    }
    return parse_enum("frame source", t, {FrameSource::device, FrameSource::user});
}

std::expected<void, std::string> Pipe::set_source_depth(SourceStage stage, std::uint32_t depth) const {
    return check("AX_VIN_SetPipeSourceDepth",
                 AX_VIN_SetPipeSourceDepth(id().value(), static_cast<AX_VIN_FRAME_SOURCE_ID_E>(stage), depth));
}

std::expected<std::uint32_t, std::string> Pipe::source_depth(SourceStage stage) const {
    AX_U32 depth = 0;
    if (auto ok = check("AX_VIN_GetPipeSourceDepth",
                        AX_VIN_GetPipeSourceDepth(id().value(), static_cast<AX_VIN_FRAME_SOURCE_ID_E>(stage), &depth));
        !ok) {
        return std::unexpected(std::move(ok).error());
    }
    return depth;
}

std::expected<void, std::string>
    Pipe::set_dump(DumpNode node, DumpQueue queue, std::optional<std::uint32_t> depth) const {
    const AX_VIN_DUMP_ATTR_T d{ax_bool(depth.has_value()), depth.value_or(0)};
    return check("AX_VIN_SetPipeDumpAttr",
                 AX_VIN_SetPipeDumpAttr(id().value(), static_cast<AX_VIN_PIPE_DUMP_NODE_E>(node),
                                        static_cast<AX_VIN_DUMP_QUEUE_TYPE_E>(queue), &d));
}

std::expected<std::optional<std::uint32_t>, std::string> Pipe::dump(DumpNode node, DumpQueue queue) const {
    AX_VIN_DUMP_ATTR_T d{};
    if (auto ok = check("AX_VIN_GetPipeDumpAttr",
                        AX_VIN_GetPipeDumpAttr(id().value(), static_cast<AX_VIN_PIPE_DUMP_NODE_E>(node),
                                               static_cast<AX_VIN_DUMP_QUEUE_TYPE_E>(queue), &d));
        !ok) {
        return std::unexpected(std::move(ok).error());
    }
    return d.bEnable == AX_TRUE ? std::optional{d.nDepth} : std::nullopt;
}

std::expected<void, std::string> Pipe::set_schedule(const Schedule& schedule) const {
    const AX_VIN_SCHED_ATTR_T a{static_cast<AX_VIN_SCHED_POLICY_E>(schedule.policy), schedule.priority};
    return check("AX_VIN_SetPipeSchedAttr", AX_VIN_SetPipeSchedAttr(id().value(), &a));
}

std::expected<Schedule, std::string> Pipe::schedule() const {
    AX_VIN_SCHED_ATTR_T a{};
    if (auto ok = check("AX_VIN_GetPipeSchedAttr", AX_VIN_GetPipeSchedAttr(id().value(), &a)); !ok) {
        return std::unexpected(std::move(ok).error());
    }
    auto policy = parse_enum("sched policy", a.ePolicy, {SchedPolicy::fifo, SchedPolicy::balance});
    if (!policy) {
        return std::unexpected(std::move(policy).error());
    }
    return Schedule{.policy = *policy, .priority = a.nPriority};
}

std::expected<std::optional<IspImage>, std::string>
    Pipe::raw_frame(DumpNode node, HdrFrame exposure, Timeout timeout) const {
    const std::uint8_t pipe = id().value();
    const auto n            = static_cast<AX_VIN_PIPE_DUMP_NODE_E>(node);
    const auto e            = static_cast<AX_SNS_HDR_FRAME_E>(exposure);
    AX_IMG_INFO_T info{};
    const AX_S32 status = AX_VIN_GetRawFrame(pipe, n, e, &info, timeout.sdk_milliseconds());
    return lend(vin().sys(), state_, "AX_VIN_GetRawFrame", status, info,
                [pipe, n, e](AX_IMG_INFO_T& i) { return AX_VIN_ReleaseRawFrame(pipe, n, e, &i); },
                "AX_VIN_ReleaseRawFrame");
}

std::expected<Delivery, std::string>
    Pipe::send_raw(SourceStage stage, std::span<const IspImage> exposures, Timeout timeout) const {
    if (exposures.empty() || exposures.size() > AX_HDR_CHN_NUM) {
        return std::unexpected(std::format("AX_VIN_SendRawFrame: {} exposures (1..{})", exposures.size(), AX_HDR_CHN_NUM));
    }
    std::array<AX_IMG_INFO_T, AX_HDR_CHN_NUM> infos{};
    std::array<const AX_IMG_INFO_T*, AX_HDR_CHN_NUM> ptrs{};
    for (std::size_t i = 0; i < exposures.size(); ++i) {
        infos.at(i) = sdk::to_sdk(exposures[i]);
        ptrs.at(i)  = &infos.at(i);
    }
    return delivery("AX_VIN_SendRawFrame",
                    AX_VIN_SendRawFrame(id().value(), static_cast<AX_VIN_FRAME_SOURCE_ID_E>(stage),
                                        static_cast<AX_S8>(exposures.size()), ptrs.data(), timeout.sdk_milliseconds()));
}

std::expected<Delivery, std::string> Pipe::send_yuv(const Frame& frame, Timeout timeout) const {
    const AX_VIDEO_FRAME_T f = axera::sdk::to_sdk(frame);
    return delivery("AX_VIN_SendYuvFrame", AX_VIN_SendYuvFrame(id().value(), &f, timeout.sdk_milliseconds()));
}

std::expected<Status, std::string> Pipe::status() const {
    AX_VIN_PIPE_STATUS_T s{};
    if (auto ok = check("AX_VIN_QueryPipeStatus", AX_VIN_QueryPipeStatus(id().value(), &s)); !ok) {
        return std::unexpected(std::move(ok).error());
    }
    return status_from(s);
}

std::expected<void, std::string> Pipe::set_ext_raw_dump(const std::optional<ExtRawDump>& dump) const {
    AX_VIN_EXT_RAW_DUMP_ATTR_T a{};
    a.bEnable = ax_bool(dump.has_value());
    if (dump) {
        a.nDepth      = dump->depth;
        a.eScaleRatio = static_cast<AX_VIN_DOWN_SCALE_RATIO_E>(dump->scale);
        a.tCropRect   = sdk::to_sdk(dump->crop);
    }
    return check("AX_VIN_SetExtRawDumpAttr", AX_VIN_SetExtRawDumpAttr(id().value(), &a));
}

std::expected<std::optional<ExtRawDump>, std::string> Pipe::ext_raw_dump() const {
    AX_VIN_EXT_RAW_DUMP_ATTR_T a{};
    if (auto ok = check("AX_VIN_GetExtRawDumpAttr", AX_VIN_GetExtRawDumpAttr(id().value(), &a)); !ok) {
        return std::unexpected(std::move(ok).error());
    }
    if (a.bEnable != AX_TRUE) {
        return std::nullopt;
    }
    auto scale = parse_enum("ext raw scale", a.eScaleRatio,
                            {DownScale::x2, DownScale::x4, DownScale::x8, DownScale::x16, DownScale::x32, DownScale::x64});
    if (!scale) {
        return std::unexpected(std::move(scale).error());
    }
    return ExtRawDump{.depth = a.nDepth, .scale = *scale, .crop = sdk::from_sdk(a.tCropRect)};
}

std::expected<std::optional<IspImage>, std::string> Pipe::ext_raw_frame(HdrFrame exposure, Timeout timeout) const {
    const std::uint8_t pipe = id().value();
    const auto e            = static_cast<AX_SNS_HDR_FRAME_E>(exposure);
    AX_IMG_INFO_T info{};
    const AX_S32 status = AX_VIN_GetExtRawFrame(pipe, e, &info, timeout.sdk_milliseconds());
    return lend(vin().sys(), state_, "AX_VIN_GetExtRawFrame", status, info,
                [pipe, e](AX_IMG_INFO_T& i) { return AX_VIN_ReleaseExtRawFrame(pipe, e, &i); },
                "AX_VIN_ReleaseExtRawFrame");
}

std::expected<Active, std::string> Pipe::append_pool(DumpNode node, std::uint32_t blocks) const {
    const std::uint8_t pipe = id().value();
    const auto n            = static_cast<AX_VIN_PIPE_DUMP_NODE_E>(node);
    return ActiveAccess::switch_on(state_, "AX_VIN_AppendPool", AX_VIN_AppendPool(pipe, n, blocks),
                                   [pipe, n, blocks] { return AX_VIN_RemovePool(pipe, n, blocks); }, "AX_VIN_RemovePool");
}

std::expected<Active, std::string> Pipe::start() const {
    const std::uint8_t pipe = id().value();
    return ActiveAccess::switch_on(state_, "AX_VIN_StartPipe", AX_VIN_StartPipe(pipe),
                                   [pipe] { return AX_VIN_StopPipe(pipe); }, "AX_VIN_StopPipe");
}

Channel Pipe::channel(ChannelId id) const noexcept { return Channel{*this, id}; }

// --- Channel -------------------------------------------------------------------------------

namespace {

[[nodiscard]] AX_VIN_CHN_ID_E chn(ChannelId id) noexcept { return static_cast<AX_VIN_CHN_ID_E>(id); }

} // namespace

ModuleChannel Channel::endpoint() const noexcept {
    return ModuleChannel{.module = Module::vin, .group = pipe_.id().value(), .channel = std::to_underlying(id_)};
}

std::expected<void, std::string> Channel::configure(const ChannelConfig& config) const {
    AX_VIN_CHN_ATTR_T a = sdk::to_sdk(config);
    return check("AX_VIN_SetChnAttr", AX_VIN_SetChnAttr(pipe_.id().value(), chn(id_), &a));
}

std::expected<ChannelConfig, std::string> Channel::config() const {
    return read_parsed<AX_VIN_CHN_ATTR_T>(
        "AX_VIN_GetChnAttr", [&](AX_VIN_CHN_ATTR_T& a) { return AX_VIN_GetChnAttr(pipe_.id().value(), chn(id_), &a); });
}

std::expected<Active, std::string> Channel::enable() const {
    const std::uint8_t pipe = pipe_.id().value();
    const AX_VIN_CHN_ID_E c = chn(id_);
    return ActiveAccess::switch_on(PipeAccess::keep(pipe_), "AX_VIN_EnableChn", AX_VIN_EnableChn(pipe, c),
                                   [pipe, c] { return AX_VIN_DisableChn(pipe, c); }, "AX_VIN_DisableChn");
}

std::expected<std::optional<IspImage>, std::string> Channel::frame(Timeout timeout) const {
    const std::uint8_t pipe = pipe_.id().value();
    const AX_VIN_CHN_ID_E c = chn(id_);
    AX_IMG_INFO_T info{};
    const AX_S32 status = AX_VIN_GetYuvFrame(pipe, c, &info, timeout.sdk_milliseconds());
    return lend(pipe_.vin().sys(), PipeAccess::keep(pipe_), "AX_VIN_GetYuvFrame", status, info,
                [pipe, c](AX_IMG_INFO_T& i) { return AX_VIN_ReleaseYuvFrame(pipe, c, &i); }, "AX_VIN_ReleaseYuvFrame");
}

std::expected<void, std::string> Channel::set_flip(Flip flip) const {
    return check("AX_VIN_SetChnFlip", AX_VIN_SetChnFlip(pipe_.id().value(), chn(id_), ax_bool(flip == Flip::on)));
}

std::expected<Flip, std::string> Channel::flip() const {
    AX_BOOL f = AX_FALSE;
    if (auto ok = check("AX_VIN_GetChnFlip", AX_VIN_GetChnFlip(pipe_.id().value(), chn(id_), &f)); !ok) {
        return std::unexpected(std::move(ok).error());
    }
    return f == AX_TRUE ? Flip::on : Flip::off;
}

std::expected<void, std::string> Channel::set_day_night(DayNight mode) const {
    return check("AX_VIN_SetChnDayNightMode",
                 AX_VIN_SetChnDayNightMode(pipe_.id().value(), chn(id_), static_cast<AX_DAYNIGHT_MODE_E>(mode)));
}

std::expected<DayNight, std::string> Channel::day_night() const {
    AX_DAYNIGHT_MODE_E m{};
    if (auto ok = check("AX_VIN_GetChnDayNightMode", AX_VIN_GetChnDayNightMode(pipe_.id().value(), chn(id_), &m)); !ok) {
        return std::unexpected(std::move(ok).error());
    }
    return parse_enum("day/night", m, {DayNight::day, DayNight::night});
}

std::expected<void, std::string> Channel::discard(std::uint32_t frames) const {
    return check("AX_VIN_SetDiscardYuvFrameNumbers", AX_VIN_SetDiscardYuvFrameNumbers(pipe_.id().value(), chn(id_), frames));
}

std::expected<Status, std::string> Channel::status() const {
    AX_VIN_CHN_STATUS_T s{};
    if (auto ok = check("AX_VIN_QueryChnStatus", AX_VIN_QueryChnStatus(pipe_.id().value(), chn(id_), &s)); !ok) {
        return std::unexpected(std::move(ok).error());
    }
    return status_from(s);
}

std::expected<Wait, std::string> Channel::wait_irq(std::uint8_t irq, Timeout timeout) const {
    return wait_result("AX_VIN_GetChnIRQTimeOut",
                       AX_VIN_GetChnIRQTimeOut(pipe_.id().value(), chn(id_), irq, timeout.sdk_milliseconds()));
}

std::expected<void, std::string> Channel::set_frame_mode(FrameMode mode) const {
    return check("AX_VIN_SetChnFrameMode",
                 AX_VIN_SetChnFrameMode(pipe_.id().value(), chn(id_), static_cast<AX_VIN_FRAME_MODE_E>(mode)));
}

std::expected<FrameMode, std::string> Channel::frame_mode() const {
    AX_VIN_FRAME_MODE_E m{};
    if (auto ok = check("AX_VIN_GetChnFrameMode", AX_VIN_GetChnFrameMode(pipe_.id().value(), chn(id_), &m)); !ok) {
        return std::unexpected(std::move(ok).error());
    }
    return parse_enum("frame mode", m, {FrameMode::off, FrameMode::ring});
}

std::expected<void, std::string> Channel::set_rotation(Rotation rotation) const {
    return check("AX_VIN_SetChnRotation",
                 AX_VIN_SetChnRotation(pipe_.id().value(), chn(id_), static_cast<AX_VIN_ROTATION_E>(rotation)));
}

std::expected<Rotation, std::string> Channel::rotation() const {
    AX_VIN_ROTATION_E r{};
    if (auto ok = check("AX_VIN_GetChnRotation", AX_VIN_GetChnRotation(pipe_.id().value(), chn(id_), &r)); !ok) {
        return std::unexpected(std::move(ok).error());
    }
    return parse_enum("rotation", r, {Rotation::deg0, Rotation::deg90, Rotation::deg180, Rotation::deg270});
}

std::expected<void, std::string> Channel::set_crop(const std::optional<Crop>& crop) const {
    AX_VIN_CROP_INFO_T c{};
    c.bEnable = ax_bool(crop.has_value());
    if (crop) {
        c.eCoordMode = static_cast<AX_VIN_COORD_E>(crop->coordinates);
        c.tCropRect  = sdk::to_sdk(crop->rect);
    }
    return check("AX_VIN_SetChnCrop", AX_VIN_SetChnCrop(pipe_.id().value(), chn(id_), &c));
}

std::expected<std::optional<Crop>, std::string> Channel::crop() const {
    AX_VIN_CROP_INFO_T c{};
    if (auto ok = check("AX_VIN_GetChnCrop", AX_VIN_GetChnCrop(pipe_.id().value(), chn(id_), &c)); !ok) {
        return std::unexpected(std::move(ok).error());
    }
    if (c.bEnable != AX_TRUE) {
        return std::nullopt;
    }
    auto coords = parse_enum("crop coordinates", c.eCoordMode, {Coordinates::absolute, Coordinates::ratio});
    if (!coords) {
        return std::unexpected(std::move(coords).error());
    }
    return Crop{.coordinates = *coords, .rect = sdk::from_sdk(c.tCropRect)};
}

// --- Interop --------------------------------------------------------------------------------

namespace sdk {

std::expected<Active, std::string>
    switch_on(std::shared_ptr<const void> keep, std::string_view on_name, std::int32_t on_status,
              std::move_only_function<std::int32_t()> off, std::string_view off_name) {
    return ActiveAccess::switch_on(std::move(keep), on_name, on_status, std::move(off), off_name);
}

std::shared_ptr<const void> keepalive(const Vin& vin) noexcept { return VinAccess::use(vin); }
std::shared_ptr<const void> keepalive(const Pipe& pipe) noexcept { return PipeAccess::keep(pipe); }

} // namespace sdk

} // namespace axera::vin
