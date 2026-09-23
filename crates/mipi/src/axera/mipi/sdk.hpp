#pragma once

// SDK interop for `RxConfig`. Includes vendor headers.

#include <axera/mipi/mipi.hpp>

#include <expected>
#include <string>

#include <ax_mipi_rx_api.h>

namespace axera::mipi::sdk {

[[nodiscard]] AX_MIPI_RX_DEV_T to_sdk(const RxConfig& config) noexcept;

/// Fails on input modes, PHYs or lane maps the SDK has no meaning for.
[[nodiscard]] std::expected<RxConfig, std::string> from_sdk(const AX_MIPI_RX_DEV_T& dev);

} // namespace axera::mipi::sdk
