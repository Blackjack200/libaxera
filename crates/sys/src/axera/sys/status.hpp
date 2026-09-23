#pragma once

#include <cstdint>
#include <expected>
#include <string>
#include <string_view>

namespace axera {

/// Render an SDK status code (`AX_S32`) for humans:
/// `AX_ID_SYS/0x01 AX_ERR_NOMEM (0x800B0118)`.
///
/// The SDK packs `0x80 | module | sub-module | error` into one word; this is the
/// only place that unpacks it.
[[nodiscard]] std::string describe_status(std::int32_t status);

/// `"<call>: <describe_status(status)>"`, the context line every failing SDK
/// call is reported with.
[[nodiscard]] std::string call_failed(std::string_view call, std::int32_t status);

/// `{}` for status 0, otherwise `unexpected(call_failed(call, status))`.
[[nodiscard]] std::expected<void, std::string> check_status(std::string_view call, std::int32_t status);

/// Report a failed release call (`Destroy*`, `Release*`, `MemFree`, ...) from a
/// destructor, where there is no caller to return it to. Goes through the SDK
/// log, so it follows `Sys::set_log_target`.
void report_teardown_failure(std::string_view call, std::int32_t status) noexcept;

} // namespace axera
