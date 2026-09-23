#pragma once

// SDK interop for the VIN value types, for sibling crates (ISP) and tests.
// Includes vendor headers; user code includes `vin.hpp` instead.
//
// `to_sdk` is total. `from_sdk` parses: it fails on enumerator values the
// SDK does not define, so a typed value always means something.

#include <axera/sys/sys.hpp>
#include <axera/vin/types.hpp>
#include <axera/vin/vin.hpp>

#include <cstdint>
#include <expected>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <string_view>

#include <ax_vin_api.h>

namespace axera::vin::sdk {

[[nodiscard]] AX_VIN_DEV_ATTR_T to_sdk(const DeviceConfig& config) noexcept;
[[nodiscard]] std::expected<DeviceConfig, std::string> from_sdk(const AX_VIN_DEV_ATTR_T& attr);

[[nodiscard]] AX_VIN_PIPE_ATTR_T to_sdk(const PipeConfig& config) noexcept;
[[nodiscard]] std::expected<PipeConfig, std::string> from_sdk(const AX_VIN_PIPE_ATTR_T& attr);

[[nodiscard]] AX_VIN_CHN_ATTR_T to_sdk(const ChannelConfig& config) noexcept;
[[nodiscard]] std::expected<ChannelConfig, std::string> from_sdk(const AX_VIN_CHN_ATTR_T& attr);

[[nodiscard]] AX_VIN_POWER_SYNC_ATTR_T to_sdk(const PowerSync& sync) noexcept;
[[nodiscard]] std::expected<PowerSync, std::string> from_sdk(const AX_VIN_POWER_SYNC_ATTR_T& attr);

[[nodiscard]] AX_VIN_SYNC_SIGNAL_ATTR_T to_sdk(const SyncSignal& signal) noexcept;
[[nodiscard]] std::expected<SyncSignal, std::string> from_sdk(const AX_VIN_SYNC_SIGNAL_ATTR_T& attr);

[[nodiscard]] AX_VIN_LIGHT_SYNC_INFO_T to_sdk(const LightSync& sync) noexcept;
[[nodiscard]] std::expected<LightSync, std::string> from_sdk(const AX_VIN_LIGHT_SYNC_INFO_T& info);

[[nodiscard]] AX_VIN_STROBE_LIGHT_TIMING_ATTR_T to_sdk(const StrobeTiming& timing) noexcept;
[[nodiscard]] std::expected<StrobeTiming, std::string> from_sdk(const AX_VIN_STROBE_LIGHT_TIMING_ATTR_T& attr);

[[nodiscard]] AX_VIN_FLASH_LIGHT_TIMING_ATTR_T to_sdk(const FlashTiming& timing) noexcept;
[[nodiscard]] std::expected<FlashTiming, std::string> from_sdk(const AX_VIN_FLASH_LIGHT_TIMING_ATTR_T& attr);

[[nodiscard]] AX_VIN_FLASH_TRIGGER_DATA_T to_sdk(const FlashTrigger& trigger) noexcept;
[[nodiscard]] std::expected<FlashTrigger, std::string> from_sdk(const AX_VIN_FLASH_TRIGGER_DATA_T& data);

/// `enabled` becomes `bStitchEn`.
[[nodiscard]] AX_VIN_STITCH_GRP_ATTR_T to_sdk(const StitchConfig& config, bool enabled) noexcept;
/// `nullopt` when `bStitchEn` is 0.
[[nodiscard]] std::expected<std::optional<StitchConfig>, std::string> from_sdk(const AX_VIN_STITCH_GRP_ATTR_T& attr);

[[nodiscard]] AX_ISP_FRAME_T to_sdk(const IspFrameInfo& info) noexcept;
[[nodiscard]] std::expected<IspFrameInfo, std::string> from_sdk(const AX_ISP_FRAME_T& frame);

[[nodiscard]] AX_IMG_INFO_T to_sdk(const IspImage& image) noexcept;

/// A frame a module lent out; `owner` returns it when the last copy of the
/// frame is gone.
[[nodiscard]] std::expected<IspImage, std::string>
    adopt(const Sys& sys, const AX_IMG_INFO_T& image, std::shared_ptr<const void> owner);

[[nodiscard]] AX_FRAME_COMPRESS_INFO_T to_sdk(Compression compression) noexcept;
[[nodiscard]] std::expected<Compression, std::string> from_sdk(const AX_FRAME_COMPRESS_INFO_T& info);

[[nodiscard]] AX_WIN_AREA_T to_sdk(const Window& window) noexcept;
[[nodiscard]] Window from_sdk(const AX_WIN_AREA_T& area) noexcept;

/// Parse an SDK enumerator into its typed counterpart; `nullopt` for values
/// the SDK does not define.
[[nodiscard]] std::optional<HdrMode> hdr_mode_from_sdk(AX_SNS_HDR_MODE_E mode) noexcept;
[[nodiscard]] std::optional<Bayer> bayer_from_sdk(AX_BAYER_PATTERN_E bayer) noexcept;
[[nodiscard]] std::optional<RawType> raw_type_from_sdk(AX_RAW_TYPE_E raw) noexcept;
[[nodiscard]] std::optional<SensorOutputMode> output_mode_from_sdk(AX_SNS_OUTPUT_MODE_E mode) noexcept;

/// The SDK status for a pipe/device id handed in by value.
[[nodiscard]] std::uint8_t to_sdk(PipeId id) noexcept;

/// The token for a switch that `on_name` just attempted with result
/// `on_status`: an error when it failed, otherwise an `Active` that runs
/// `off` with its last copy (reported as `off_name`, which must be a
/// literal) while keeping `keep` alive.
[[nodiscard]] std::expected<Active, std::string>
    switch_on(std::shared_ptr<const void> keep, std::string_view on_name, std::int32_t on_status,
              std::move_only_function<std::int32_t()> off, std::string_view off_name);

/// Keeps the VIN module initialized; for crates whose SDK calls need it.
[[nodiscard]] std::shared_ptr<const void> keepalive(const Vin& vin) noexcept;
[[nodiscard]] std::shared_ptr<const void> keepalive(const Pipe& pipe) noexcept;

} // namespace axera::vin::sdk
