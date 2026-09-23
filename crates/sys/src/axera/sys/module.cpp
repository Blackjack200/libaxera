#include <axera/sys/interop.hpp>
#include <axera/sys/module.hpp>
#include <axera/sys/status.hpp>
#include <axera/sys/sys.hpp>

#include <cstdint>
#include <expected>
#include <format>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <ax_sys_api.h>

namespace axera {

namespace {

struct ModuleEntry {
    Module module;
    AX_MOD_ID_E sdk;
    std::string_view name;
};

constexpr ModuleEntry kModules[] = {
    {Module::isp, AX_ID_ISP, "ISP"},
    {Module::ce, AX_ID_CE, "CE"},
    {Module::vo, AX_ID_VO, "VO"},
    {Module::vdsp, AX_ID_VDSP, "VDSP"},
    {Module::efuse, AX_ID_EFUSE, "EFUSE"},
    {Module::npu, AX_ID_NPU, "NPU"},
    {Module::venc, AX_ID_VENC, "VENC"},
    {Module::vdec, AX_ID_VDEC, "VDEC"},
    {Module::jenc, AX_ID_JENC, "JENC"},
    {Module::jdec, AX_ID_JDEC, "JDEC"},
    {Module::sys, AX_ID_SYS, "SYS"},
    {Module::aenc, AX_ID_AENC, "AENC"},
    {Module::ivps, AX_ID_IVPS, "IVPS"},
    {Module::mipi, AX_ID_MIPI, "MIPI"},
    {Module::adec, AX_ID_ADEC, "ADEC"},
    {Module::dma, AX_ID_DMA, "DMA"},
    {Module::vin, AX_ID_VIN, "VIN"},
    {Module::user, AX_ID_USER, "USER"},
    {Module::ives, AX_ID_IVES, "IVES"},
    {Module::skel, AX_ID_SKEL, "SKEL"},
    {Module::ive, AX_ID_IVE, "IVE"},
    {Module::avs, AX_ID_AVS, "AVS"},
    {Module::avscali, AX_ID_AVSCALI, "AVSCALI"},
    {Module::three_a, AX_ID_3A, "3A"},
    {Module::audio, AX_ID_AUDIO, "AUDIO"},
    {Module::pyralite, AX_ID_PYRALITE, "PYRALITE"},
    {Module::sif, AX_ID_SIF, "SIF"},
    {Module::ai, AX_ID_AI, "AI"},
    {Module::ao, AX_ID_AO, "AO"},
    {Module::sensor, AX_ID_SENSOR, "SENSOR"},
    {Module::nt, AX_ID_NT, "NT"},
    {Module::tdp, AX_ID_TDP, "TDP"},
    {Module::vpp, AX_ID_VPP, "VPP"},
    {Module::vgp, AX_ID_VGP, "VGP"},
    {Module::gdc, AX_ID_GDC, "GDC"},
    {Module::base, AX_ID_BASE, "BASE"},
    {Module::engine, AX_ID_ENGINE, "ENGINE"},
    {Module::gdc_lite, AX_ID_GDC_LITE, "GDC_LITE"},
    {Module::algo, AX_ID_ALGO, "ALGO"},
};

// The table is indexed by the enumerator; keep the two in lockstep.
static_assert(std::size(kModules) == static_cast<std::size_t>(Module::algo) + 1);

[[nodiscard]] constexpr const ModuleEntry& entry(Module module) noexcept {
    return std::span{kModules}[static_cast<std::size_t>(module)];
}

[[nodiscard]] constexpr bool table_is_ordered() noexcept {
    std::size_t i = 0;
    for (const ModuleEntry& e : kModules) {
        if (static_cast<std::size_t>(e.module) != i++) {
            return false;
        }
    }
    return true;
}
static_assert(table_is_ordered());

[[nodiscard]] AX_MOD_INFO_T to_sdk(ModuleChannel channel) noexcept {
    return {
        .enModId  = entry(channel.module).sdk,
        .s32GrpId = channel.group,
        .s32ChnId = channel.channel,
    };
}

[[nodiscard]] std::expected<ModuleChannel, std::string> from_sdk(const AX_MOD_INFO_T& info) {
    for (const ModuleEntry& e : kModules) {
        if (e.sdk != info.enModId) {
            continue;
        }
        if (info.s32GrpId < 0 || info.s32GrpId > UINT16_MAX || info.s32ChnId < 0 ||
            info.s32ChnId > UINT16_MAX) {
            break;
        }
        return ModuleChannel{
            .module  = e.module,
            .group   = static_cast<std::uint16_t>(info.s32GrpId),
            .channel = static_cast<std::uint16_t>(info.s32ChnId),
        };
    }
    return std::unexpected(std::format(
        "SDK reported an unrepresentable module channel (mod {}, grp {}, chn {})",
        static_cast<int>(info.enModId), info.s32GrpId, info.s32ChnId));
}

using Edge = std::pair<ModuleChannel, ModuleChannel>;

} // namespace

std::string_view to_string(Module module) noexcept { return entry(module).name; }

std::string to_string(ModuleChannel channel) {
    return std::format("{}({},{})", to_string(channel.module), channel.group, channel.channel);
}

// --- Partitions --------------------------------------------------------------

std::expected<Partition, std::string> partition_of(const Sys& sys, ModuleChannel channel) {
    const AX_MOD_INFO_T info = to_sdk(channel);
    AX_S8 name[AX_MAX_PARTITION_NAME_LEN]{};
    if (auto ok = check_status("AX_SYS_MemGetConfig", AX_SYS_MemGetConfig(&info, name)); !ok) {
        return std::unexpected(std::move(ok).error());
    }
    const std::string reported = from_sdk_name(name);
    return sys.partition_named(reported).and_then(
        [&](std::optional<Partition> found) -> std::expected<Partition, std::string> {
            if (!found) {
                return std::unexpected(std::format(
                    "AX_SYS_MemGetConfig: {} reports unknown partition '{}'", to_string(channel),
                    reported));
            }
            return std::move(*found);
        });
}

std::expected<void, std::string>
    assign_partition(const Sys& /*sys*/, ModuleChannel channel, const Partition& partition) {
    const AX_MOD_INFO_T info = to_sdk(channel);
    AX_S8 name[AX_MAX_PARTITION_NAME_LEN]{};
    if (!to_sdk_name(partition.name(), name)) {
        return std::unexpected(std::format("partition name too long: '{}'", partition.name()));
    }
    return check_status("AX_SYS_MemSetConfig", AX_SYS_MemSetConfig(&info, name));
}

// --- Links -------------------------------------------------------------------

namespace {

/// Bindings held by this process. An entry whose handle has expired is a
/// binding whose owner is being torn down right now; see `Binding` below.
struct LinkRegistry {
    std::mutex mutex;
    std::map<Edge, std::weak_ptr<const void>> live;
};

LinkRegistry& link_registry() noexcept {
    static LinkRegistry instance;
    return instance;
}

} // namespace

struct Link::Binding {
    Binding(const Sys& sys, Edge edge) noexcept : sys{sys}, edge{edge} {}
    Binding(const Binding&)            = delete;
    Binding& operator=(const Binding&) = delete;

    // Creation and teardown share the registry lock. If `create` re-bound
    // this edge while we were waiting for it (our handle had already
    // expired), the entry now names the new owner, who relies on the SDK
    // binding still being in place: leave it.
    ~Binding() {
        LinkRegistry& reg = link_registry();
        const std::scoped_lock lock{reg.mutex};
        const auto it = reg.live.find(edge);
        if (it != reg.live.end() && !it->second.expired()) {
            return;
        }
        if (it != reg.live.end()) {
            reg.live.erase(it);
        }
        const AX_MOD_INFO_T src = to_sdk(edge.first);
        const AX_MOD_INFO_T dst = to_sdk(edge.second);
        if (const AX_S32 status = AX_SYS_UnLink(&src, &dst); status != 0) {
            report_teardown_failure("AX_SYS_UnLink", status);
        }
    }

    Sys sys; // SYS outlives every binding
    Edge edge;
};

Link::Link(std::shared_ptr<const Binding> binding) noexcept : binding_{std::move(binding)} {}

ModuleChannel Link::source() const noexcept { return binding_->edge.first; }
ModuleChannel Link::sink() const noexcept { return binding_->edge.second; }

std::expected<Link, std::string> Link::create(const Sys& sys, ModuleChannel source, ModuleChannel sink) {
    const Edge edge{source, sink};
    LinkRegistry& reg = link_registry();
    const std::scoped_lock lock{reg.mutex};

    const auto it           = reg.live.find(edge);
    const bool ours_pending = it != reg.live.end();
    if (ours_pending) {
        if (auto live = std::static_pointer_cast<const Binding>(it->second.lock())) {
            return Link{std::move(live)};
        }
    } else {
        // Not ours: it must not exist yet, or our teardown would remove
        // someone else's binding.
        auto sinks = link_sinks(sys, source);
        if (!sinks) {
            return std::unexpected(std::move(sinks).error());
        }
        if (std::ranges::find(*sinks, sink) != sinks->end()) {
            return std::unexpected(std::format(
                "{} -> {} is already linked outside libaxera", to_string(source), to_string(sink)));
        }
    }

    const AX_MOD_INFO_T src = to_sdk(source);
    const AX_MOD_INFO_T dst = to_sdk(sink);
    if (const AX_S32 status = AX_SYS_Link(&src, &dst); status != 0) {
        return std::unexpected(std::format(
            "{} ({} -> {})", call_failed("AX_SYS_Link", status), to_string(source), to_string(sink)));
    }

    auto binding       = std::make_shared<const Binding>(sys, edge);
    reg.live[edge]     = binding;
    return Link{std::move(binding)};
}

std::expected<std::optional<ModuleChannel>, std::string> link_source(const Sys& /*sys*/, ModuleChannel sink) {
    const AX_MOD_INFO_T dst = to_sdk(sink);
    AX_MOD_INFO_T src{};
    const AX_S32 status = AX_SYS_GetLinkByDest(&dst, &src);
    if (status == AX_ERR_LINK_UNEXIST) {
        return std::nullopt;
    }
    if (auto ok = check_status("AX_SYS_GetLinkByDest", status); !ok) {
        return std::unexpected(std::move(ok).error());
    }
    return from_sdk(src);
}

std::expected<std::vector<ModuleChannel>, std::string> link_sinks(const Sys& /*sys*/, ModuleChannel source) {
    const AX_MOD_INFO_T src = to_sdk(source);
    AX_LINK_DEST_T dests{};
    const AX_S32 status = AX_SYS_GetLinkBySrc(&src, &dests);
    if (status == AX_ERR_LINK_UNEXIST) {
        return std::vector<ModuleChannel>{};
    }
    if (auto ok = check_status("AX_SYS_GetLinkBySrc", status); !ok) {
        return std::unexpected(std::move(ok).error());
    }

    const std::span<const AX_MOD_INFO_T> all{dests.astDestMod};
    if (dests.u32DestNum > all.size()) {
        return std::unexpected(std::format(
            "AX_SYS_GetLinkBySrc: count {} exceeds capacity {}", dests.u32DestNum, all.size()));
    }
    std::vector<ModuleChannel> sinks;
    sinks.reserve(dests.u32DestNum);
    for (const AX_MOD_INFO_T& d : all.first(dests.u32DestNum)) {
        auto channel = from_sdk(d);
        if (!channel) {
            return std::unexpected(std::move(channel).error());
        }
        sinks.push_back(*channel);
    }
    return sinks;
}

} // namespace axera
