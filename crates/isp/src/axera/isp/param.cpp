// Shared-field access of parameter blocks, against the vendor structs.

#include <axera/isp/param.hpp>
#include <axera/isp/sdk.hpp>

#include <cstddef>
#include <cstdint>
#include <span>
#include <type_traits>
#include <utility>

namespace axera::isp {

namespace {

/// Member pointers of the shared fields, per module (none by default).
template <Module M>
struct Shared {};

#define AXERA_ISP_ENABLE(module, member)                                                                            \
    template <>                                                                                                     \
    struct Shared<Module::module> {                                                                                 \
        static constexpr auto enable = &sdk::sdk_type_t<Module::module>::member;                                    \
    }
#define AXERA_ISP_ENABLE_AUTO(module, member)                                                                       \
    template <>                                                                                                     \
    struct Shared<Module::module> {                                                                                 \
        static constexpr auto enable    = &sdk::sdk_type_t<Module::module>::member;                                 \
        static constexpr auto auto_mode = &sdk::sdk_type_t<Module::module>::nAutoMode;                              \
    }
#define AXERA_ISP_AUTO(module)                                                                                      \
    template <>                                                                                                     \
    struct Shared<Module::module> {                                                                                 \
        static constexpr auto auto_mode = &sdk::sdk_type_t<Module::module>::nAutoMode;                              \
    }
#define AXERA_ISP_SEQUENCE(module)                                                                                  \
    template <>                                                                                                     \
    struct Shared<Module::module> {                                                                                 \
        static constexpr auto sequence = &sdk::sdk_type_t<Module::module>::nSeqNum;                                 \
    }

AXERA_ISP_ENABLE_AUTO(dpc, nDpcEnable);
AXERA_ISP_ENABLE_AUTO(blc, nBlcEnable);
AXERA_ISP_ENABLE(gbl, nGblEnable);
AXERA_ISP_ENABLE_AUTO(fpn, nFpnEnable);
AXERA_ISP_AUTO(dark_shading);
AXERA_ISP_ENABLE_AUTO(hdr, nEnable);
AXERA_ISP_ENABLE_AUTO(ainr, nEnable);
AXERA_ISP_ENABLE_AUTO(aice, nEnable);
AXERA_ISP_ENABLE_AUTO(raw3dnr, nRaw3dnrEn);
AXERA_ISP_ENABLE(depwl, nUserModeEn);
AXERA_ISP_ENABLE_AUTO(lsc, nLscEn);
AXERA_ISP_ENABLE(wb_gain, nWbcEn);
AXERA_ISP_ENABLE_AUTO(rltm, nRltmEn);
AXERA_ISP_ENABLE_AUTO(depurple, nEnable);
AXERA_ISP_ENABLE_AUTO(demosaic, nDemosaicEn);
AXERA_ISP_ENABLE_AUTO(gic, nGicEnable);
AXERA_ISP_ENABLE_AUTO(cc, nCcEn);
AXERA_ISP_ENABLE_AUTO(lut3d, n3DlutEn);
AXERA_ISP_ENABLE_AUTO(gamma, nGammaEn);
AXERA_ISP_ENABLE_AUTO(dehaze, nDehazeEn);
AXERA_ISP_ENABLE_AUTO(ca, nCppEn);
AXERA_ISP_ENABLE_AUTO(sharpen, nShpEn);
AXERA_ISP_ENABLE_AUTO(ynr, nYnrEn);
AXERA_ISP_AUTO(aynr);
AXERA_ISP_ENABLE(ycrt, nYcrtEn);
AXERA_ISP_ENABLE_AUTO(cnr, nCnrEn);
AXERA_ISP_AUTO(acnr);
AXERA_ISP_ENABLE_AUTO(ccmp, nChromaCompEn);
AXERA_ISP_ENABLE_AUTO(scm, nScmEn);
AXERA_ISP_ENABLE(ycproc, nYCprocEn);
AXERA_ISP_AUTO(mde);
AXERA_ISP_ENABLE(ldc, nLdcEnable);
AXERA_ISP_ENABLE(dis, bDisEnable);
AXERA_ISP_AUTO(me);
AXERA_ISP_AUTO(scene);
AXERA_ISP_ENABLE(awb0_stat_config, nEnable);
AXERA_ISP_ENABLE(awb1_stat_config, nEnable);
AXERA_ISP_ENABLE(af0_stat_config, nAfEnable);
AXERA_ISP_ENABLE(af1_stat_config, nAfEnable);
AXERA_ISP_ENABLE(ae, nEnable);
AXERA_ISP_ENABLE(awb, nEnable);
AXERA_ISP_SEQUENCE(ae_statistics);
AXERA_ISP_SEQUENCE(awb0_statistics);
AXERA_ISP_SEQUENCE(awb1_statistics);
AXERA_ISP_SEQUENCE(af0_statistics);
AXERA_ISP_SEQUENCE(af1_statistics);
AXERA_ISP_SEQUENCE(dehaze_statistics);

#undef AXERA_ISP_ENABLE
#undef AXERA_ISP_ENABLE_AUTO
#undef AXERA_ISP_AUTO
#undef AXERA_ISP_SEQUENCE

template <Module M>
concept HasEnable = requires { Shared<M>::enable; };
template <Module M>
concept HasAutoMode = requires { Shared<M>::auto_mode; };
template <Module M>
concept HasSequence = requires { Shared<M>::sequence; };

// The public traits table and the vendor structs must agree.
template <std::size_t... I>
consteval bool traits_match(std::index_sequence<I...>) {
    return ((traits(static_cast<Module>(I)).has_enable == HasEnable<static_cast<Module>(I)> &&
             traits(static_cast<Module>(I)).has_tuning_mode == HasAutoMode<static_cast<Module>(I)> &&
             traits(static_cast<Module>(I)).has_sequence == HasSequence<static_cast<Module>(I)>) &&
            ...);
}
static_assert(traits_match(std::make_index_sequence<module_count>{}));

/// Call `f(std::integral_constant<Module, m>{})`.
template <class R, class F, std::size_t... I>
R dispatch_impl(Module m, F&& f, std::index_sequence<I...>) {
    R result{};
    (void)((static_cast<std::size_t>(m) == I
                ? (result = f(std::integral_constant<Module, static_cast<Module>(I)>{}), true)
                : false) ||
           ...);
    return result;
}

template <class R, class F>
R dispatch(Module m, F&& f) {
    return dispatch_impl<R>(m, std::forward<F>(f), std::make_index_sequence<module_count>{});
}

template <Module M>
[[nodiscard]] sdk::sdk_type_t<M>& object(std::span<std::byte> bytes) noexcept {
    return *static_cast<sdk::sdk_type_t<M>*>(static_cast<void*>(bytes.data()));
}

template <Module M>
[[nodiscard]] const sdk::sdk_type_t<M>& object(std::span<const std::byte> bytes) noexcept {
    return *static_cast<const sdk::sdk_type_t<M>*>(static_cast<const void*>(bytes.data()));
}

} // namespace

namespace detail {

std::size_t size_of(Module m) noexcept {
    return dispatch<std::size_t>(m, []<Module M>(std::integral_constant<Module, M>) {
        return sizeof(sdk::sdk_type_t<M>);
    });
}

bool enabled(Module m, std::span<const std::byte> bytes) noexcept {
    return dispatch<bool>(m, [bytes]<Module M>(std::integral_constant<Module, M>) {
        if constexpr (HasEnable<M>) {
            return object<M>(bytes).*Shared<M>::enable != 0;
        } else {
            return false;
        }
    });
}

void set_enabled(Module m, std::span<std::byte> bytes, bool on) noexcept {
    (void)dispatch<bool>(m, [bytes, on]<Module M>(std::integral_constant<Module, M>) {
        if constexpr (HasEnable<M>) {
            auto& field = object<M>(bytes).*Shared<M>::enable;
            field       = static_cast<std::remove_reference_t<decltype(field)>>(on ? 1 : 0);
        }
        return true;
    });
}

TuningMode tuning_mode(Module m, std::span<const std::byte> bytes) noexcept {
    return dispatch<TuningMode>(m, [bytes]<Module M>(std::integral_constant<Module, M>) {
        if constexpr (HasAutoMode<M>) {
            return object<M>(bytes).*Shared<M>::auto_mode != 0 ? TuningMode::automatic : TuningMode::manual;
        } else {
            return TuningMode::manual;
        }
    });
}

void set_tuning_mode(Module m, std::span<std::byte> bytes, TuningMode mode) noexcept {
    (void)dispatch<bool>(m, [bytes, mode]<Module M>(std::integral_constant<Module, M>) {
        if constexpr (HasAutoMode<M>) {
            object<M>(bytes).*Shared<M>::auto_mode = static_cast<AX_U8>(std::to_underlying(mode));
        }
        return true;
    });
}

std::uint64_t sequence(Module m, std::span<const std::byte> bytes) noexcept {
    return dispatch<std::uint64_t>(m, [bytes]<Module M>(std::integral_constant<Module, M>) -> std::uint64_t {
        if constexpr (HasSequence<M>) {
            return object<M>(bytes).*Shared<M>::sequence;
        } else {
            return 0;
        }
    });
}

} // namespace detail

} // namespace axera::isp
