#include <axera/sys/status.hpp>

#include <cstdint>
#include <expected>
#include <format>
#include <string>
#include <string_view>

#include <ax_global_type.h>
#include <ax_sys_log.h>

namespace axera {

namespace {

[[nodiscard]] constexpr std::string_view module_name(std::uint32_t id) noexcept {
    switch (id) {
    case AX_ID_ISP: return "AX_ID_ISP";
    case AX_ID_CE: return "AX_ID_CE";
    case AX_ID_VO: return "AX_ID_VO";
    case AX_ID_VDSP: return "AX_ID_VDSP";
    case AX_ID_EFUSE: return "AX_ID_EFUSE";
    case AX_ID_NPU: return "AX_ID_NPU";
    case AX_ID_VENC: return "AX_ID_VENC";
    case AX_ID_VDEC: return "AX_ID_VDEC";
    case AX_ID_JENC: return "AX_ID_JENC";
    case AX_ID_JDEC: return "AX_ID_JDEC";
    case AX_ID_SYS: return "AX_ID_SYS";
    case AX_ID_AENC: return "AX_ID_AENC";
    case AX_ID_IVPS: return "AX_ID_IVPS";
    case AX_ID_MIPI: return "AX_ID_MIPI";
    case AX_ID_ADEC: return "AX_ID_ADEC";
    case AX_ID_DMA: return "AX_ID_DMA";
    case AX_ID_VIN: return "AX_ID_VIN";
    case AX_ID_USER: return "AX_ID_USER";
    case AX_ID_IVES: return "AX_ID_IVES";
    case AX_ID_SKEL: return "AX_ID_SKEL";
    case AX_ID_IVE: return "AX_ID_IVE";
    case AX_ID_AVS: return "AX_ID_AVS";
    case AX_ID_AVSCALI: return "AX_ID_AVSCALI";
    case AX_ID_3A: return "AX_ID_3A";
    case AX_ID_AUDIO: return "AX_ID_AUDIO";
    case AX_ID_PYRALITE: return "AX_ID_PYRALITE";
    case AX_ID_SIF: return "AX_ID_SIF";
    case AX_ID_AI: return "AX_ID_AI";
    case AX_ID_AO: return "AX_ID_AO";
    case AX_ID_SENSOR: return "AX_ID_SENSOR";
    case AX_ID_NT: return "AX_ID_NT";
    case AX_ID_TDP: return "AX_ID_TDP";
    case AX_ID_VPP: return "AX_ID_VPP";
    case AX_ID_VGP: return "AX_ID_VGP";
    case AX_ID_GDC: return "AX_ID_GDC";
    case AX_ID_BASE: return "AX_ID_BASE";
    case AX_ID_ENGINE: return "AX_ID_ENGINE";
    case AX_ID_GDC_LITE: return "AX_ID_GDC_LITE";
    case AX_ID_ALGO: return "AX_ID_ALGO";
    default: return "AX_ID_?";
    }
}

[[nodiscard]] constexpr std::string_view error_name(std::uint32_t id) noexcept {
    switch (id) {
    case AX_ERR_INVALID_MODID: return "AX_ERR_INVALID_MODID";
    case AX_ERR_INVALID_DEVID: return "AX_ERR_INVALID_DEVID";
    case AX_ERR_INVALID_GRPID: return "AX_ERR_INVALID_GRPID";
    case AX_ERR_INVALID_CHNID: return "AX_ERR_INVALID_CHNID";
    case AX_ERR_INVALID_PIPEID: return "AX_ERR_INVALID_PIPEID";
    case AX_ERR_INVALID_STITCHGRPID: return "AX_ERR_INVALID_STITCHGRPID";
    case AX_ERR_ILLEGAL_PARAM: return "AX_ERR_ILLEGAL_PARAM";
    case AX_ERR_NULL_PTR: return "AX_ERR_NULL_PTR";
    case AX_ERR_BAD_ADDR: return "AX_ERR_BAD_ADDR";
    case AX_ERR_SYS_NOTREADY: return "AX_ERR_SYS_NOTREADY";
    case AX_ERR_BUSY: return "AX_ERR_BUSY";
    case AX_ERR_NOT_INIT: return "AX_ERR_NOT_INIT";
    case AX_ERR_NOT_CONFIG: return "AX_ERR_NOT_CONFIG";
    case AX_ERR_NOT_SUPPORT: return "AX_ERR_NOT_SUPPORT";
    case AX_ERR_NOT_PERM: return "AX_ERR_NOT_PERM";
    case AX_ERR_EXIST: return "AX_ERR_EXIST";
    case AX_ERR_UNEXIST: return "AX_ERR_UNEXIST";
    case AX_ERR_NOMEM: return "AX_ERR_NOMEM";
    case AX_ERR_NOBUF: return "AX_ERR_NOBUF";
    case AX_ERR_NOT_MATCH: return "AX_ERR_NOT_MATCH";
    case AX_ERR_BUF_EMPTY: return "AX_ERR_BUF_EMPTY";
    case AX_ERR_BUF_FULL: return "AX_ERR_BUF_FULL";
    case AX_ERR_QUEUE_EMPTY: return "AX_ERR_QUEUE_EMPTY";
    case AX_ERR_QUEUE_FULL: return "AX_ERR_QUEUE_FULL";
    case AX_ERR_TIMED_OUT: return "AX_ERR_TIMED_OUT";
    case AX_ERR_FLOW_END: return "AX_ERR_FLOW_END";
    case AX_ERR_UNKNOWN: return "AX_ERR_UNKNOWN";
    case AX_ERR_OS_FAIL: return "AX_ERR_OS_FAIL";
    default: return "module-private error";
    }
}

/// The status word split into its fields; every name is a literal, so this
/// never allocates.
struct Decoded {
    std::uint32_t word;
    std::string_view module;
    std::uint32_t sub;
    std::string_view error;
};

[[nodiscard]] constexpr Decoded decode(std::int32_t status) noexcept {
    const auto word = static_cast<std::uint32_t>(status);
    return {
        .word   = word,
        .module = module_name((word >> 16U) & 0xFFU),
        .sub    = (word >> 8U) & 0xFFU,
        .error  = error_name(word & 0xFFU),
    };
}

} // namespace

std::string describe_status(std::int32_t status) {
    const Decoded d = decode(status);
    return std::format("{}/0x{:02X} {} (0x{:08X})", d.module, d.sub, d.error, d.word);
}

std::string call_failed(std::string_view call, std::int32_t status) {
    return std::format("{}: {}", call, describe_status(status));
}

std::expected<void, std::string> check_status(std::string_view call, std::int32_t status) {
    if (status != 0) {
        return std::unexpected(call_failed(call, status));
    }
    return {};
}

void report_teardown_failure(std::string_view call, std::int32_t status) noexcept {
    const Decoded d = decode(status);
    AX_SYS_LogPrint_Ex(
        SYS_LOG_ERROR, "libaxera", 0, "%.*s: %.*s/0x%02X %.*s (0x%08X)\n",
        static_cast<int>(call.size()), call.data(), static_cast<int>(d.module.size()),
        d.module.data(), d.sub, static_cast<int>(d.error.size()), d.error.data(), d.word);
}

} // namespace axera
