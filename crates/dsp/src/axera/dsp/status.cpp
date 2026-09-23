#include <axera/dsp/status.hpp>

#include <cstdint>
#include <expected>
#include <format>
#include <string>
#include <string_view>

#include <ax_dsp_api.h>
#include <ax_dsp_cv_api.h>

namespace axera::dsp {

namespace {

[[nodiscard]] std::string_view dsp_name(std::uint32_t status) noexcept {
    switch (status) {
    case AX_DSP_OPEN_FAIL: return "AX_DSP_OPEN_FAIL";
    case AX_DSP_MAP_FAIL: return "AX_DSP_MAP_FAIL";
    case AX_DSP_PARA_FAIL: return "AX_DSP_PARA_FAIL";
    case AX_DSP_READ_FAIL: return "AX_DSP_READ_FAIL";
    case AX_DSP_WRITE_FAIL: return "AX_DSP_WRITE_FAIL";
    case AX_DSP_SEND_CMD_FAIL: return "AX_DSP_SEND_CMD_FAIL";
    case AX_DSP_QUERY_TIMEOUT_FAIL: return "AX_DSP_QUERY_TIMEOUT_FAIL";
    case AX_DSP_POWERON_FAIL: return "AX_DSP_POWERON_FAIL";
    case AX_DSP_BUSY: return "AX_DSP_BUSY";
    case AX_DSP_MAILBOX_TIMEOUT_FAIL: return "AX_DSP_MAILBOX_TIMEOUT_FAIL";
    case AX_DSP_MAILBOX_RW_FAIL: return "AX_DSP_MAILBOX_RW_FAIL";
    default: return {};
    }
}

[[nodiscard]] std::string_view cv_name(std::int32_t status) noexcept {
    switch (status) {
    case AX_DSP_CV_ERR_NODSPID: return "AX_DSP_CV_ERR_NODSPID";
    case AX_DSP_CV_ERR_NOTREADY: return "AX_DSP_CV_ERR_NOTREADY";
    case AX_DSP_CV_ERR_NOMEM: return "AX_DSP_CV_ERR_NOMEM";
    case AX_DSP_CV_ERR_PROC: return "AX_DSP_CV_ERR_PROC";
    case AX_DSP_CV_ERR_QUERY: return "AX_DSP_CV_ERR_QUERY";
    case AX_DSP_CV_ERR_MEMOP: return "AX_DSP_CV_ERR_MEMOP";
    case AX_DSP_CV_ERR_OPER: return "AX_DSP_CV_ERR_OPER";
    case AX_DSP_CV_ERR_UNSUPPORT: return "AX_DSP_CV_ERR_UNSUPPORT";
    default: return {};
    }
}

} // namespace

std::string describe_dsp_status(std::int32_t status) {
    const auto code = static_cast<std::uint32_t>(status);
    const std::string_view name = dsp_name(code);
    return name.empty() ? std::format("DSP status {:#010x}", code) : std::format("{} ({:#010x})", name, code);
}

std::string describe_cv_status(std::int32_t status) {
    const std::string_view name = cv_name(status);
    return name.empty() ? std::format("DSP CV status {}", status) : std::format("{} ({})", name, status);
}

std::expected<void, std::string> check_dsp(std::string_view call, std::int32_t status) {
    if (status == 0) {
        return {};
    }
    return std::unexpected(std::format("{}: {}", call, describe_dsp_status(status)));
}

std::expected<void, std::string> check_cv(std::string_view call, std::int32_t status) {
    if (status == 0) {
        return {};
    }
    return std::unexpected(std::format("{}: {}", call, describe_cv_status(status)));
}

} // namespace axera::dsp
