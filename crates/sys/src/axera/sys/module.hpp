#pragma once

#include <axera/sys/sys.hpp>

#include <compare>
#include <cstdint>
#include <expected>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace axera {

/// SDK hardware/software modules (`AX_MOD_ID_E`).
enum class Module : std::uint8_t {
    isp,
    ce,
    vo,
    vdsp,
    efuse,
    npu,
    venc,
    vdec,
    jenc,
    jdec,
    sys,
    aenc,
    ivps,
    mipi,
    adec,
    dma,
    vin,
    user,
    ives,
    skel,
    ive,
    avs,
    avscali,
    three_a,
    audio,
    pyralite,
    sif,
    ai,
    ao,
    sensor,
    nt,
    tdp,
    vpp,
    vgp,
    gdc,
    base,
    engine,
    gdc_lite,
    algo,
};

[[nodiscard]] std::string_view to_string(Module module) noexcept;

/// One group/channel of a module (`AX_MOD_INFO_T`). A plain address, not
/// evidence that the channel exists: the module crates hand out typed
/// channels that own their lifetime and convert to this.
struct ModuleChannel {
    Module module;
    std::uint16_t group;
    std::uint16_t channel;

    friend constexpr auto operator<=>(const ModuleChannel&, const ModuleChannel&) = default;
};

[[nodiscard]] std::string to_string(ModuleChannel channel);

/// CMM partition the channel allocates from (`AX_SYS_MemGetConfig`).
[[nodiscard]] std::expected<Partition, std::string> partition_of(const Sys& sys, ModuleChannel channel);

/// Make the channel allocate from `partition` (`AX_SYS_MemSetConfig`).
[[nodiscard]] std::expected<void, std::string>
    assign_partition(const Sys& sys, ModuleChannel channel, const Partition& partition);

/// A data-flow binding `source -> sink` (`AX_SYS_Link` / `AX_SYS_UnLink`).
///
/// A shared handle: the binding exists while any copy does. The SDK treats a
/// repeated `AX_SYS_Link` of the same pair as success and a single
/// `AX_SYS_UnLink` removes it (measured on AX650), so two independent owners
/// of one binding would tear it down under each other. `create` therefore
/// returns the live handle when this process already holds the binding, and
/// refuses a binding that exists but was not made through `Link`.
///
/// The SDK allows one source per sink and a bounded fan-out per source;
/// violations come back as errors from `create`.
class Link {
public:
    [[nodiscard]] static std::expected<Link, std::string>
        create(const Sys& sys, ModuleChannel source, ModuleChannel sink);

    Link(const Link&)            = default;
    Link& operator=(const Link&) = default;
    ~Link()                      = default;

    [[nodiscard]] ModuleChannel source() const noexcept;
    [[nodiscard]] ModuleChannel sink() const noexcept;

    friend bool operator==(const Link&, const Link&) = default;

private:
    struct Binding;

    explicit Link(std::shared_ptr<const Binding> binding) noexcept;

    std::shared_ptr<const Binding> binding_;
};

/// The source bound to `sink`, if any (`AX_SYS_GetLinkByDest`).
[[nodiscard]] std::expected<std::optional<ModuleChannel>, std::string>
    link_source(const Sys& sys, ModuleChannel sink);

/// Every sink bound to `source` (`AX_SYS_GetLinkBySrc`).
[[nodiscard]] std::expected<std::vector<ModuleChannel>, std::string>
    link_sinks(const Sys& sys, ModuleChannel source);

} // namespace axera
