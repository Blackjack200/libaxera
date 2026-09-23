#pragma once

// DSP status codes follow neither `AX_DEF_ERR` layout: `ax_dsp_api.h` has
// its own 0x8004xxxx list and `ax_dsp_cv_api.h` returns small negative
// numbers. These render them by name.

#include <cstdint>
#include <expected>
#include <string>
#include <string_view>

namespace axera::dsp {

/// `"AX_DSP_BUSY (0x80040009)"`; unknown codes as hex.
[[nodiscard]] std::string describe_dsp_status(std::int32_t status);

/// `"AX_DSP_CV_ERR_QUERY (-996)"`; unknown codes in decimal.
[[nodiscard]] std::string describe_cv_status(std::int32_t status);

[[nodiscard]] std::expected<void, std::string> check_dsp(std::string_view call, std::int32_t status);
[[nodiscard]] std::expected<void, std::string> check_cv(std::string_view call, std::int32_t status);

} // namespace axera::dsp
