#pragma once

#include <axera/frame/format.hpp>
#include <axera/frame/frame.hpp>
#include <axera/ivps/ivps.hpp>
#include <axera/ivps/types.hpp>
#include <axera/pool/pool.hpp>
#include <axera/sys/module.hpp>
#include <axera/sys/timeout.hpp>

#include <cstddef>
#include <cstdint>
#include <expected>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace axera::ivps {

/// Hardware a pipeline filter runs on (`AX_IVPS_ENGINE_E`). `subsidiary`
/// joins the previous filter's work queue.
enum class FilterEngine : std::uint8_t { subsidiary, tdp, gdc, vpp, vgp, ive, vo, dsp };

/// Engines that can draw regions in place, on the frame they receive.
enum class InPlaceEngine : std::uint8_t { tdp, vpp, vgp };

enum class ScaleMode : std::uint8_t { normal, up, down };

/// Frame-rate conversion (`AX_FRAME_RATE_CTRL_T`), frames per second.
struct FrameRate {
    float source;
    float target;

    friend constexpr bool operator==(FrameRate, FrameRate) = default;
};

/// What a filter produces.
struct FilterOutput {
    std::uint32_t width;
    std::uint32_t height;
    std::uint32_t stride; // pixels
    PixelFormat format;
    Compression compression = Compression::none();
};

enum class VdspCore : std::uint8_t { core0, core1, balanced };

/// Geometric correction applied by a GDC filter: at most one of LDC or LDC
/// from intrinsics (no user mesh; see types.hpp).
class Correction {
public:
    [[nodiscard]] static Correction none() { return Correction{}; }
    [[nodiscard]] static Correction ldc(const LdcAttr& attr) {
        Correction c;
        c.ldc_ = attr;
        return c;
    }
    [[nodiscard]] static Correction ldc_v2(const LdcV2Attr& attr) {
        Correction c;
        c.ldc_v2_ = attr;
        return c;
    }

    [[nodiscard]] const std::optional<LdcAttr>& ldc() const noexcept { return ldc_; }
    [[nodiscard]] const std::optional<LdcV2Attr>& ldc_v2() const noexcept { return ldc_v2_; }

private:
    Correction() = default;

    std::optional<LdcAttr> ldc_;
    std::optional<LdcV2Attr> ldc_v2_;
};

enum class DspRotation : std::uint8_t { software, hardware };

/// GDC-specific filter settings (`AX_IVPS_GDC_CFG_T`). The SDK combines a
/// perspective transform only with no correction or with LDC.
struct GdcTransform {
    Rotation rotation         = Rotation::none;
    Flip flip                 = Flip::none;
    DspRotation dsp_rotation  = DspRotation::software;
    VdspCore vdsp             = VdspCore::core0;
    Correction correction     = Correction::none();
    std::optional<PerspectiveMatrix> perspective = std::nullopt;
};

/// One pipeline stage (`AX_IVPS_FILTER_T`). Built by engine; refined by the
/// `with_*` functions, which return a modified copy.
class Filter {
public:
    /// TDP: scale/crop/format, and optionally flip and rotate.
    [[nodiscard]] static Filter tdp(const FilterOutput& out, Flip flip = Flip::none, Rotation rotation = Rotation::none);
    [[nodiscard]] static Filter gdc(const FilterOutput& out, const GdcTransform& transform);
    /// Engines without engine-specific settings (VPP, VGP, IVE, VO, DSP, subsidiary).
    [[nodiscard]] static Filter on(FilterEngine engine, const FilterOutput& out);
    /// Draws the regions attached to it onto the frame it receives, without
    /// copying; cannot scale, flip or rotate. `frame` describes the frames it
    /// receives: the SDK rejects an in-place filter without that geometry
    /// (ILLEGAL_PARAM, measured on AX650).
    [[nodiscard]] static Filter in_place(InPlaceEngine engine, const FilterOutput& frame);

    [[nodiscard]] Filter with_crop(Rect crop) const;
    [[nodiscard]] Filter with_frame_rate(FrameRate rate) const;
    [[nodiscard]] Filter with_aspect(const AspectRatio& aspect) const;
    [[nodiscard]] Filter with_scale_mode(ScaleMode mode) const;

    [[nodiscard]] FilterEngine engine() const noexcept { return engine_; }
    [[nodiscard]] const FilterOutput& output() const noexcept { return output_; }
    enum class Placement : std::uint8_t { copy, in_place };
    [[nodiscard]] Placement placement() const noexcept { return placement_; }
    [[nodiscard]] const std::optional<Rect>& crop() const noexcept { return crop_; }
    [[nodiscard]] const std::optional<FrameRate>& frame_rate() const noexcept { return frame_rate_; }
    [[nodiscard]] const AspectRatio& aspect() const noexcept { return aspect_; }
    [[nodiscard]] ScaleMode scale_mode() const noexcept { return scale_mode_; }
    [[nodiscard]] Flip flip() const noexcept { return flip_; }
    [[nodiscard]] Rotation rotation() const noexcept { return rotation_; }
    [[nodiscard]] const std::optional<GdcTransform>& gdc_transform() const noexcept { return gdc_; }

private:
    Filter(FilterEngine engine, const FilterOutput& output, Placement placement)
        : engine_{engine}, output_{output}, placement_{placement} {}

    FilterEngine engine_;
    FilterOutput output_;
    Placement placement_;
    std::optional<Rect> crop_;
    std::optional<FrameRate> frame_rate_;
    AspectRatio aspect_  = AspectRatio::stretch();
    ScaleMode scale_mode_ = ScaleMode::normal;
    Flip flip_            = Flip::none;         // TDP
    Rotation rotation_    = Rotation::none;     // TDP
    std::optional<GdcTransform> gdc_;           // GDC
};

/// Up to two filters in sequence.
struct Pipe {
    std::optional<Filter> first  = std::nullopt;
    std::optional<Filter> second = std::nullopt;
};

/// Where a group or channel takes its output frames from
/// (`AX_IVPS_POOL_ATTR_T`). The pools are kept alive by the group.
///
/// Common pools must exist for a channel to draw from them: without them
/// the channel starts but never yields a frame (`BUF_EMPTY`, measured on
/// AX650), so `common` takes the proof that they are configured.
class PoolSource {
public:
    template <Caching C>
    [[nodiscard]] static PoolSource common(const CommonPools<C>& pools) {
        return PoolSource{Kind::common, 0, 0, std::make_shared<const CommonPools<C>>(pools)};
    }
    [[nodiscard]] static PoolSource private_frames(std::uint8_t count) noexcept {
        return PoolSource{Kind::private_pool, count, 0, nullptr};
    }
    template <Caching C>
    [[nodiscard]] static PoolSource user(const UserPool<C>& pool) {
        return PoolSource{Kind::user, 0, pool.sdk_id(), std::make_shared<const UserPool<C>>(pool)};
    }

    enum class Kind : std::uint8_t { common, private_pool, user };
    [[nodiscard]] Kind kind() const noexcept { return kind_; }
    [[nodiscard]] std::uint8_t frame_count() const noexcept { return frames_; }
    [[nodiscard]] std::uint32_t pool_id() const noexcept { return pool_id_; }

private:
    PoolSource(Kind kind, std::uint8_t frames, std::uint32_t pool_id, std::shared_ptr<const void> pool) noexcept
        : kind_{kind}, frames_{frames}, pool_id_{pool_id}, pool_{std::move(pool)} {}

    Kind kind_;
    std::uint8_t frames_;
    std::uint32_t pool_id_;
    std::shared_ptr<const void> pool_;
};

/// One output channel of a group.
struct OutputChannel {
    Pipe pipe;
    /// Frames kept for `Channel::receive`; 0 when the channel only feeds a
    /// link. The SDK allows 0..4.
    std::uint8_t fifo_depth;
    PoolSource pool;
};

/// Everything a group is created with. 1..5 outputs.
struct GroupConfig {
    Pipe input;
    std::vector<OutputChannel> outputs;
    PoolSource pool; // for the group's own filters
    std::uint8_t input_fifo_depth  = 2;
    std::uint16_t debug_fifo_depth = 0; // frames kept for `Group::debug_frame`
    /// Keep this many input frames for `Group::backup` (`AX_IVPS_EnableBackupFrame`).
    /// Must be set before the group starts, hence here; the SDK samples
    /// state a minimum of 4 behind TDP and 3 behind other engines.
    std::optional<std::uint8_t> backup_depth = std::nullopt;
};

/// A group-level crop (`AX_IVPS_CROP_INFO_T`); ratio coordinates are in
/// thousandths ([0, 999] for x/y, [1, 1000] for width/height).
struct GroupCrop {
    Rect rect;
    Coordinates coordinates = Coordinates::absolute;
};

/// Output settings of a channel filter (`AX_IVPS_CHN_ATTR_T`).
struct ChannelOutput {
    std::uint32_t width;
    std::uint32_t height;
    std::uint32_t stride;
    PixelFormat format;
    std::optional<FrameRate> frame_rate = std::nullopt;
    AspectRatio aspect      = AspectRatio::stretch();
    std::uint8_t fifo_depth = 0;
};

/// Frame pattern for user frame-rate control: a cycle of at most 70 slots,
/// each keeping or dropping the frame that falls on it.
enum class FrameSlot : std::uint8_t { drop, keep };
inline constexpr std::size_t max_frame_pattern = 70;

enum class Slot : std::uint8_t { first, second };

class Group;
class Channel;
class Region;

/// A filter of a group or channel, as regions attach to it.
class FilterRef {
public:
    [[nodiscard]] std::int32_t sdk_group() const noexcept { return group_; }
    [[nodiscard]] std::int32_t sdk_filter() const noexcept { return filter_; }

private:
    friend class Group;
    friend class Channel;
    friend class Region;

    FilterRef(std::shared_ptr<const void> group, std::int32_t group_id, std::int32_t filter) noexcept
        : keep_{std::move(group)}, group_{group_id}, filter_{filter} {}

    std::shared_ptr<const void> keep_;
    std::int32_t group_;
    std::int32_t filter_;
};

/// While alive, the channel is disabled (`AX_IVPS_DisableChn`); enabled
/// again on destruction.
class ChannelPause {
public:
    ChannelPause(const ChannelPause&)            = default;
    ChannelPause& operator=(const ChannelPause&) = default;
    ~ChannelPause()                              = default;

private:
    friend class Channel;
    explicit ChannelPause(std::shared_ptr<const void> state) noexcept : state_{std::move(state)} {}
    std::shared_ptr<const void> state_;
};

/// The kept input frames of a group created with `backup_depth`.
///
/// Unverified: frames fed with `Group::send` do not come back through
/// `receive` on AX650, and no SDK sample calls `AX_IVPS_GetGrpFrame`; the
/// feature appears meant for linked (e.g. VIN-fed) input.
class Backup {
public:
    Backup(const Backup&)            = default;
    Backup& operator=(const Backup&) = default;
    ~Backup()                        = default;

    /// A kept input frame (`AX_IVPS_GetGrpFrame`), returned to the group
    /// with the frame's last copy; `nullopt` on timeout.
    [[nodiscard]] std::expected<std::optional<Frame>, std::string> receive(Timeout timeout) const;

private:
    friend class Group;
    explicit Backup(std::shared_ptr<const void> state) noexcept : state_{std::move(state)} {}
    std::shared_ptr<const void> state_;
};

/// One output channel of a running group; only obtainable for channels the
/// group has.
class Channel {
public:
    [[nodiscard]] std::size_t index() const noexcept { return index_; }
    [[nodiscard]] ModuleChannel endpoint() const noexcept;
    [[nodiscard]] FilterRef filter(Slot slot) const noexcept;

    /// A processed frame (`AX_IVPS_GetChnFrame`), returned to the channel
    /// with the frame's last copy; `nullopt` on timeout.
    [[nodiscard]] std::expected<std::optional<Frame>, std::string> receive(Timeout timeout) const;

    [[nodiscard]] std::expected<ChannelPause, std::string> pause() const;

    [[nodiscard]] std::expected<void, std::string> set_output(Slot slot, const ChannelOutput& output) const;
    [[nodiscard]] std::expected<ChannelOutput, std::string> output(Slot slot) const;

    [[nodiscard]] std::expected<void, std::string> set_ldc(Slot slot, const LdcAttr& ldc) const;
    [[nodiscard]] std::expected<LdcAttr, std::string> ldc(Slot slot) const;

    /// `nullopt` turns user frame-rate control off. At most `max_frame_pattern` slots.
    [[nodiscard]] std::expected<void, std::string>
        set_frame_pattern(std::optional<std::span<const FrameSlot>> pattern) const;

private:
    friend class Group;
    Channel(std::shared_ptr<const void> group, std::int32_t group_id, std::size_t index) noexcept
        : group_{std::move(group)}, group_id_{group_id}, index_{index} {}

    std::shared_ptr<const void> group_;
    std::int32_t group_id_;
    std::size_t index_;
};

/// A running IVPS group (`AX_IVPS_CreateGrp` / `CreateGrpEx` + `SetPipelineAttr` + pool
/// attributes + `EnableChn` + `StartGrp`, in one step; torn down in reverse).
/// A shared handle.
class Group {
public:
    [[nodiscard]] static std::expected<Group, std::string> create(const Ivps& ivps, const GroupConfig& config);
    [[nodiscard]] static std::expected<Group, std::string>
        create_at(const Ivps& ivps, std::int32_t id, const GroupConfig& config);

    Group(const Group&)            = default;
    Group& operator=(const Group&) = default;
    ~Group()                       = default;

    [[nodiscard]] std::int32_t sdk_id() const noexcept { return id_; }

    /// The group's input, as a link sink.
    [[nodiscard]] ModuleChannel endpoint() const noexcept;

    [[nodiscard]] std::size_t channel_count() const noexcept { return channels_; }
    [[nodiscard]] std::optional<Channel> channel(std::size_t index) const noexcept;

    [[nodiscard]] FilterRef filter(Slot slot) const noexcept;

    /// Feed a frame (`AX_IVPS_SendFrame`); a full input queue after `timeout`
    /// is `Delivery::queue_full`.
    [[nodiscard]] std::expected<Delivery, std::string> send(const Frame& frame, Timeout timeout) const;

    // No `set_pipeline`: `AX_IVPS_SetPipelineAttr` on a started group returns
    // success and changes nothing (measured on AX650). The pipeline is fixed
    // at `create`; retune a running channel with `Channel::set_output`.

    [[nodiscard]] std::expected<void, std::string> set_crop(std::optional<GroupCrop> crop) const;
    [[nodiscard]] std::expected<std::optional<GroupCrop>, std::string> crop() const;

    [[nodiscard]] std::expected<void, std::string> set_ldc(Slot slot, const LdcAttr& ldc) const;
    [[nodiscard]] std::expected<LdcAttr, std::string> ldc(Slot slot) const;

    [[nodiscard]] std::expected<void, std::string>
        set_frame_pattern(std::optional<std::span<const FrameSlot>> pattern) const;

    /// The kept input frames; only for groups created with `backup_depth`.
    [[nodiscard]] std::optional<Backup> backup() const;

    /// A frame from the debug fifo (`AX_IVPS_GetDebugFifoFrame`); needs
    /// `debug_fifo_depth > 0`. `nullopt` when it is empty.
    [[nodiscard]] std::expected<std::optional<Frame>, std::string> debug_frame() const;

    [[nodiscard]] std::expected<void, std::string> reset() const;

private:
    friend class Channel;
    friend class Backup;
    struct State;
    [[nodiscard]] static std::expected<Group, std::string>
        create_impl(const Ivps& ivps, std::optional<std::int32_t> id, const GroupConfig& config);

    Group(std::shared_ptr<const State> state, std::int32_t id, std::size_t channels) noexcept
        : state_{std::move(state)}, id_{id}, channels_{channels} {}

    std::shared_ptr<const State> state_;
    std::int32_t id_;
    std::size_t channels_;
};

/// How a region's shapes are rendered (`AX_IVPS_RGN_CHN_ATTR_T`).
struct RegionLayer {
    enum class Canvas : std::uint8_t { single, double_buffered };
    std::int32_t z_index;
    Canvas canvas       = Canvas::double_buffered;
    std::uint16_t alpha = 255; // (0, 255]
    PixelFormat format  = PixelFormat::argb8888;
    std::optional<BitmapColors> bitmap = std::nullopt;
    std::optional<ColorKey> color_key  = std::nullopt;
};

/// One thing a region draws (`AX_IVPS_RGN_DISP_T`).
class RegionShape {
public:
    [[nodiscard]] static RegionShape line(Point from, Point to, std::uint32_t width, Rgb color, std::uint8_t alpha);
    /// A TDP filter strokes the outline even for `Fill::solid` (measured on AX650).
    [[nodiscard]] static RegionShape rect(Rect rect, std::uint32_t line_width, Rgb color, std::uint8_t alpha,
                                          Fill fill = Fill::outline, std::optional<Corners> corners = std::nullopt);
    /// A convex polygon: exactly 4 points outlined, 4 to 10 filled (the SDK
    /// refuses longer outlines, measured on AX650); `nullopt` otherwise.
    [[nodiscard]] static std::optional<RegionShape> polygon(
        std::span<const Point> points, std::uint32_t line_width, Rgb color, std::uint8_t alpha, Fill fill = Fill::outline);
    [[nodiscard]] static RegionShape mosaic(const Mosaic& area);
    [[nodiscard]] static RegionShape osd(const OsdBitmap& bitmap);

    /// The same shape, kept but not drawn.
    [[nodiscard]] RegionShape hidden() const;

    enum class Kind : std::uint8_t { line, rect, polygon, mosaic, osd };
    [[nodiscard]] Kind kind() const noexcept { return kind_; }

private:
    friend class Region;
    explicit RegionShape(Kind kind) : kind_{kind} {}

    Kind kind_;
    bool shown_ = true;
    std::vector<Point> points_;
    Rect rect_{};
    std::uint32_t width_ = 1;
    Rgb color_{};
    std::uint8_t alpha_ = 255;
    Fill fill_          = Fill::outline;
    std::optional<Corners> corners_;
    MosaicBlock block_ = MosaicBlock::px16;
    std::optional<OsdBitmap> osd_;
};

/// While alive, the region is drawn by the filter it is attached to
/// (`AX_IVPS_RGN_AttachToFilter` / `DetachFromFilter`).
class RegionAttachment {
public:
    RegionAttachment(const RegionAttachment&)            = default;
    RegionAttachment& operator=(const RegionAttachment&) = default;
    ~RegionAttachment()                                  = default;

private:
    friend class Region;
    explicit RegionAttachment(std::shared_ptr<const void> state) noexcept : state_{std::move(state)} {}
    std::shared_ptr<const void> state_;
};

/// A set of overlay shapes (`AX_IVPS_RGN_Create` / `Destroy`). A shared handle.
class Region {
public:
    [[nodiscard]] static std::expected<Region, std::string> create(const Ivps& ivps);

    Region(const Region&)            = default;
    Region& operator=(const Region&) = default;
    ~Region()                        = default;

    [[nodiscard]] std::expected<RegionAttachment, std::string> attach(const FilterRef& filter) const;

    /// Replace what the region draws (`AX_IVPS_RGN_Update`); at most 32 shapes.
    [[nodiscard]] std::expected<void, std::string>
        update(const RegionLayer& layer, std::span<const RegionShape> shapes) const;

private:
    struct State;
    explicit Region(std::shared_ptr<const State> state) noexcept : state_{std::move(state)} {}
    std::shared_ptr<const State> state_;
};

} // namespace axera::ivps
