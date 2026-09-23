#pragma once

// Video input: devices, ISP pipes and their output channels
// (`ax_vin_api.h`, libax_proton).
//
// Ownership follows the SDK's object graph: a `Device` or `Pipe` exists
// (CreateDev/CreatePipe) while any handle to it does; everything that
// switches hardware on — enabling a device, starting a pipe, enabling a
// channel or a sync output — returns an `Active` token that switches it off
// again. Frames lent by the capture queues are `IspImage`s whose `Frame`
// returns the buffer (`AX_VIN_Release*`) with its last copy.
//
// Measured on AX650C (MSP V3.6.2), which has no camera front end:
// `AX_VIN_Init` succeeds, `AX_VIN_Deinit` then always reports
// AX_ERR_VIN_FAILED (0x80110180), and every device/pipe/channel operation
// that passes argument validation returns AX_ERR_NOT_SUPPORT.
// `AX_VIN_SetLowMemMode`/`GetLowMemMode` are declared but not exported by
// libax_proton and are not wrapped.

#include <axera/frame/frame.hpp>
#include <axera/pool/pool.hpp>
#include <axera/sys/module.hpp>
#include <axera/sys/sys.hpp>
#include <axera/sys/timeout.hpp>
#include <axera/vin/types.hpp>

#include <cstdint>
#include <expected>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace axera::vin {

/// A hardware state that stays on while any copy of this handle lives
/// (enabled device, started pipe, enabled channel, sync output, ...).
class Active {
public:
    Active(const Active&)            = default;
    Active& operator=(const Active&) = default;
    ~Active()                        = default;

private:
    friend class ActiveAccess;

    explicit Active(std::shared_ptr<const void> state) noexcept : state_{std::move(state)} {}

    std::shared_ptr<const void> state_;
};

/// One pool of VIN's private floorplan (`AX_VIN_SetPoolAttr`). `name` (at
/// most 31 bytes) shows up in `/proc/ax_proc/pool`.
struct VinPool {
    PoolSpec shape;
    Caching caching;
    std::string name;
};

class StitchGroup;

/// The VIN module (`AX_VIN_Init` / `AX_VIN_Deinit`). A shared handle; every
/// device and pipe keeps it alive.
class Vin {
public:
    [[nodiscard]] static std::expected<Vin, std::string> acquire(const Sys& sys);

    Vin(const Vin&)            = default;
    Vin& operator=(const Vin&) = default;
    ~Vin()                     = default;

    [[nodiscard]] const Sys& sys() const noexcept { return sys_; }

    /// Replace VIN's private pool floorplan (up to 64 pools; an empty span
    /// clears it).
    [[nodiscard]] std::expected<void, std::string> set_pools(std::span<const VinPool> pools) const;

    /// Enable stitch group `id` with `config`; disabled (`bStitchEn` = 0)
    /// with the last copy of the handle.
    [[nodiscard]] std::expected<StitchGroup, std::string> stitch(StitchGroupId id, const StitchConfig& config) const;

    /// The group's configuration, `nullopt` while it is disabled.
    [[nodiscard]] std::expected<std::optional<StitchConfig>, std::string> stitch_config(StitchGroupId id) const;

private:
    friend class VinAccess;

    Vin(const Sys& sys, std::shared_ptr<const void> use) noexcept : sys_{sys}, use_{std::move(use)} {}

    Sys sys_;
    std::shared_ptr<const void> use_;
};

/// An enabled stitch group.
class StitchGroup {
public:
    StitchGroup(const StitchGroup&)            = default;
    StitchGroup& operator=(const StitchGroup&) = default;
    ~StitchGroup()                             = default;

    [[nodiscard]] StitchGroupId id() const noexcept { return id_; }

private:
    friend class Vin;

    StitchGroup(StitchGroupId id, Active active) noexcept : id_{id}, active_{std::move(active)} {}

    StitchGroupId id_;
    Active active_;
};

/// A capture device (`AX_VIN_CreateDev` / `DestroyDev`). A shared handle.
class Device {
public:
    /// Fails when `config.regions` does not hold one region per exposure.
    [[nodiscard]] static std::expected<Device, std::string>
        create(const Vin& vin, DeviceId id, const DeviceConfig& config);

    Device(const Device&)            = default;
    Device& operator=(const Device&) = default;
    ~Device()                        = default;

    [[nodiscard]] DeviceId id() const noexcept;

    [[nodiscard]] std::expected<void, std::string> configure(const DeviceConfig& config) const;
    [[nodiscard]] std::expected<DeviceConfig, std::string> config() const;

    /// The MIPI receiver feeding the device.
    [[nodiscard]] std::expected<void, std::string> bind_receiver(std::uint8_t receiver) const;
    [[nodiscard]] std::expected<std::uint8_t, std::string> bound_receiver() const;

    /// The pipes fed by the device (1..16).
    [[nodiscard]] std::expected<void, std::string> bind_pipes(std::span<const PipeBinding> pipes) const;
    [[nodiscard]] std::expected<std::vector<PipeBinding>, std::string> bound_pipes() const;

    /// Keep a queue of `depth` frames of kind `queue`, or none.
    [[nodiscard]] std::expected<void, std::string> set_dump(DumpQueue queue, std::optional<std::uint32_t> depth) const;
    [[nodiscard]] std::expected<std::optional<std::uint32_t>, std::string> dump(DumpQueue queue) const;

    [[nodiscard]] std::expected<void, std::string> set_private_data(const std::optional<PrivateData>& data) const;
    [[nodiscard]] std::expected<std::optional<PrivateData>, std::string> private_data() const;

    [[nodiscard]] std::expected<void, std::string> set_region_interrupts(RegionInterrupts regions) const;
    [[nodiscard]] std::expected<RegionInterrupts, std::string> region_interrupts() const;

    /// Start capturing (`AX_VIN_EnableDev`); `AX_VIN_DisableDev` with the
    /// last copy of the token.
    [[nodiscard]] std::expected<Active, std::string> enable() const;

    /// The next frame of `exposure` from the device queue (needs
    /// `set_dump(DumpQueue::device, n)`), `nullopt` on timeout.
    [[nodiscard]] std::expected<std::optional<IspImage>, std::string> frame(HdrFrame exposure, Timeout timeout) const;
    /// As `frame`, from the ext queue (`AX_VIN_GetDevFrameExt`).
    [[nodiscard]] std::expected<std::optional<IspImage>, std::string>
        frame_ext(HdrFrame exposure, Timeout timeout) const;
    /// The cached frame with sequence number `sequence` (find queue),
    /// `nullopt` when it is not cached.
    [[nodiscard]] std::expected<std::optional<IspImage>, std::string>
        cached_frame(HdrFrame exposure, std::uint64_t sequence) const;
    /// Embedded non-image data of the next frame.
    [[nodiscard]] std::expected<std::optional<IspImage>, std::string>
        non_image_data(HdrFrame exposure, Timeout timeout) const;

    [[nodiscard]] std::expected<Status, std::string> status() const;

    /// Capture `frames` frames in on-demand trigger mode.
    [[nodiscard]] std::expected<void, std::string> trigger(std::uint32_t frames) const;

    [[nodiscard]] std::expected<Wait, std::string> wait_irq(HdrFrame exposure, DeviceIrq irq, Timeout timeout) const;

    // Flash/strobe/sync control (FTC).
    [[nodiscard]] std::expected<void, std::string> set_power_sync(const PowerSync& sync) const;
    [[nodiscard]] std::expected<PowerSync, std::string> power_sync() const;
    [[nodiscard]] std::expected<void, std::string> set_vsync(const SyncSignal& signal) const;
    [[nodiscard]] std::expected<SyncSignal, std::string> vsync() const;
    [[nodiscard]] std::expected<Active, std::string> enable_vsync() const;
    [[nodiscard]] std::expected<void, std::string> set_hsync(const SyncSignal& signal) const;
    [[nodiscard]] std::expected<SyncSignal, std::string> hsync() const;
    [[nodiscard]] std::expected<Active, std::string> enable_hsync() const;
    [[nodiscard]] std::expected<void, std::string> set_light_sync(const LightSync& sync) const;
    [[nodiscard]] std::expected<LightSync, std::string> light_sync() const;

    /// Strobe outputs 0..8, flash outputs 0..9.
    [[nodiscard]] std::expected<void, std::string> set_strobe(std::uint8_t strobe, const StrobeTiming& timing) const;
    [[nodiscard]] std::expected<StrobeTiming, std::string> strobe(std::uint8_t strobe) const;
    [[nodiscard]] std::expected<Active, std::string> enable_strobe(std::uint8_t strobe) const;
    [[nodiscard]] std::expected<void, std::string> set_flash(std::uint8_t flash, const FlashTiming& timing) const;
    [[nodiscard]] std::expected<FlashTiming, std::string> flash(std::uint8_t flash) const;
    [[nodiscard]] std::expected<void, std::string> trigger_flash(std::uint8_t flash, const FlashTrigger& trigger) const;

private:
    friend class DeviceAccess;
    struct State;

    explicit Device(std::shared_ptr<const State> state) noexcept : state_{std::move(state)} {}

    std::shared_ptr<const State> state_;
};

class Channel;

/// An ISP pipe (`AX_VIN_CreatePipe` / `DestroyPipe`). A shared handle.
class Pipe {
public:
    [[nodiscard]] static std::expected<Pipe, std::string> create(const Vin& vin, PipeId id, const PipeConfig& config);

    Pipe(const Pipe&)            = default;
    Pipe& operator=(const Pipe&) = default;
    ~Pipe()                      = default;

    [[nodiscard]] PipeId id() const noexcept;
    [[nodiscard]] const Vin& vin() const noexcept;

    [[nodiscard]] std::expected<void, std::string> configure(const PipeConfig& config) const;
    [[nodiscard]] std::expected<PipeConfig, std::string> config() const;

    /// Slice-based low-delay output with `slices` slices, or off.
    [[nodiscard]] std::expected<void, std::string> set_low_delay(std::optional<std::uint8_t> slices) const;
    [[nodiscard]] std::expected<std::optional<std::uint8_t>, std::string> low_delay() const;

    [[nodiscard]] std::expected<void, std::string> set_mirror(Mirror mirror) const;
    [[nodiscard]] std::expected<Mirror, std::string> mirror() const;

    [[nodiscard]] std::expected<void, std::string> set_frame_source(SourceStage stage, FrameSource source) const;
    [[nodiscard]] std::expected<FrameSource, std::string> frame_source(SourceStage stage) const;

    [[nodiscard]] std::expected<void, std::string> set_source_depth(SourceStage stage, std::uint32_t depth) const;
    [[nodiscard]] std::expected<std::uint32_t, std::string> source_depth(SourceStage stage) const;

    [[nodiscard]] std::expected<void, std::string>
        set_dump(DumpNode node, DumpQueue queue, std::optional<std::uint32_t> depth) const;
    [[nodiscard]] std::expected<std::optional<std::uint32_t>, std::string> dump(DumpNode node, DumpQueue queue) const;

    [[nodiscard]] std::expected<void, std::string> set_schedule(const Schedule& schedule) const;
    [[nodiscard]] std::expected<Schedule, std::string> schedule() const;

    /// The next frame kept at `node` (needs `set_dump(node, ...)`).
    [[nodiscard]] std::expected<std::optional<IspImage>, std::string>
        raw_frame(DumpNode node, HdrFrame exposure, Timeout timeout) const;

    /// Feed one frame per exposure (1..4) into `stage`, which must take
    /// frames from `FrameSource::user`.
    [[nodiscard]] std::expected<Delivery, std::string>
        send_raw(SourceStage stage, std::span<const IspImage> exposures, Timeout timeout) const;

    /// Feed a YUV frame (sub-YUV pipes).
    [[nodiscard]] std::expected<Delivery, std::string> send_yuv(const Frame& frame, Timeout timeout) const;

    [[nodiscard]] std::expected<Status, std::string> status() const;

    [[nodiscard]] std::expected<void, std::string> set_ext_raw_dump(const std::optional<ExtRawDump>& dump) const;
    [[nodiscard]] std::expected<std::optional<ExtRawDump>, std::string> ext_raw_dump() const;
    [[nodiscard]] std::expected<std::optional<IspImage>, std::string>
        ext_raw_frame(HdrFrame exposure, Timeout timeout) const;

    /// Grow the dump pool of `node` by `blocks` (`AX_VIN_AppendPool`);
    /// shrunk back (`AX_VIN_RemovePool`) with the last copy of the token.
    [[nodiscard]] std::expected<Active, std::string> append_pool(DumpNode node, std::uint32_t blocks) const;

    /// `AX_VIN_StartPipe`; `AX_VIN_StopPipe` with the last copy.
    [[nodiscard]] std::expected<Active, std::string> start() const;

    /// Output `id` of this pipe. No SDK call.
    [[nodiscard]] Channel channel(ChannelId id) const noexcept;

private:
    friend class PipeAccess;
    struct State;

    explicit Pipe(std::shared_ptr<const State> state) noexcept : state_{std::move(state)} {}

    std::shared_ptr<const State> state_;
};

/// One output of a pipe. A value naming (pipe, channel); keeps the pipe
/// alive.
class Channel {
public:
    [[nodiscard]] const Pipe& pipe() const noexcept { return pipe_; }
    [[nodiscard]] ChannelId id() const noexcept { return id_; }

    /// Link endpoint (`AX_ID_VIN`, pipe, channel) for `axera::Link`.
    [[nodiscard]] ModuleChannel endpoint() const noexcept;

    [[nodiscard]] std::expected<void, std::string> configure(const ChannelConfig& config) const;
    [[nodiscard]] std::expected<ChannelConfig, std::string> config() const;

    /// `AX_VIN_EnableChn`; `AX_VIN_DisableChn` with the last copy.
    [[nodiscard]] std::expected<Active, std::string> enable() const;

    /// The next YUV frame, `nullopt` on timeout.
    [[nodiscard]] std::expected<std::optional<IspImage>, std::string> frame(Timeout timeout) const;

    [[nodiscard]] std::expected<void, std::string> set_flip(Flip flip) const;
    [[nodiscard]] std::expected<Flip, std::string> flip() const;
    [[nodiscard]] std::expected<void, std::string> set_day_night(DayNight mode) const;
    [[nodiscard]] std::expected<DayNight, std::string> day_night() const;
    /// Drop the next `frames` frames.
    [[nodiscard]] std::expected<void, std::string> discard(std::uint32_t frames) const;
    [[nodiscard]] std::expected<Status, std::string> status() const;
    [[nodiscard]] std::expected<Wait, std::string> wait_irq(std::uint8_t irq, Timeout timeout) const;
    [[nodiscard]] std::expected<void, std::string> set_frame_mode(FrameMode mode) const;
    [[nodiscard]] std::expected<FrameMode, std::string> frame_mode() const;
    [[nodiscard]] std::expected<void, std::string> set_rotation(Rotation rotation) const;
    [[nodiscard]] std::expected<Rotation, std::string> rotation() const;
    [[nodiscard]] std::expected<void, std::string> set_crop(const std::optional<Crop>& crop) const;
    [[nodiscard]] std::expected<std::optional<Crop>, std::string> crop() const;

private:
    friend class Pipe;

    Channel(Pipe pipe, ChannelId id) noexcept : pipe_{std::move(pipe)}, id_{id} {}

    Pipe pipe_;
    ChannelId id_;
};

} // namespace axera::vin
