#pragma once

// SDK interop for sibling crates that talk to modules in AX_VIDEO_FRAME_T.
// Includes vendor headers; user code includes `frame.hpp` instead.

#include <axera/frame/format.hpp>
#include <axera/frame/frame.hpp>
#include <axera/sys/sys.hpp>

#include <expected>
#include <memory>
#include <optional>
#include <string>

#include <ax_global_type.h>

namespace axera::sdk {

[[nodiscard]] AX_IMG_FORMAT_E to_sdk(PixelFormat format) noexcept;
[[nodiscard]] std::optional<PixelFormat> from_sdk(AX_IMG_FORMAT_E format) noexcept;

/// The SDK description of `frame`, as consumers take it.
[[nodiscard]] AX_VIDEO_FRAME_T to_sdk(const Frame& frame) noexcept;
[[nodiscard]] AX_VIDEO_FRAME_INFO_T to_sdk_info(const Frame& frame) noexcept;

/// A frame a module handed out. `owner` returns it to the module (e.g.
/// `AX_IVPS_ReleaseChnFrame`) when the last copy of the frame is gone.
[[nodiscard]] std::expected<Frame, std::string>
    adopt(const Sys& sys, const AX_VIDEO_FRAME_T& frame, std::shared_ptr<const void> owner);

[[nodiscard]] std::expected<Frame, std::string>
    adopt(const Sys& sys, const AX_VIDEO_FRAME_INFO_T& frame, std::shared_ptr<const void> owner);

} // namespace axera::sdk
