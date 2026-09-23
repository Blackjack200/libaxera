#pragma once

// Helpers for sibling crates that translate between SDK structs and libaxera
// types. Nothing here names an SDK type: `AX_S8` is `signed char`.

#include <span>
#include <string>
#include <string_view>

namespace axera {

/// Read a NUL-padded fixed-size SDK name field, which need not be
/// NUL-terminated when full.
[[nodiscard]] std::string from_sdk_name(std::span<const signed char> field);

/// Write `name` into a fixed-size SDK name field, NUL-padding the rest. `false`
/// (field left untouched) when `name` plus its terminator does not fit, or
/// contains a NUL.
[[nodiscard]] bool to_sdk_name(std::string_view name, std::span<signed char> field) noexcept;

} // namespace axera
