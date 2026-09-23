#pragma once

#include <axera/frame/format.hpp>
#include <axera/frame/frame.hpp>
#include <axera/ivps/ivps.hpp>
#include <axera/ivps/types.hpp>

#include <cstdint>
#include <expected>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace axera::ivps {

enum class FisheyeMount : std::uint8_t { desktop, ceiling, wall };
enum class FisheyeView : std::uint8_t { panorama, normal, bypass };

/// One corrected view of a fisheye image (`AX_IVPS_FISHEYE_RGN_ATTR_T`).
struct FisheyeRegion {
    FisheyeView view;
    std::uint16_t inner_radius;
    std::uint16_t outer_radius;
    std::uint16_t pan;      // polar coordinates
    std::uint16_t tilt;
    std::uint16_t center_x; // planar coordinates
    std::uint16_t center_y;
    std::uint16_t horizontal_zoom;
    std::uint16_t vertical_zoom;
    Rect output;
};

enum class FisheyeCoordinates : std::uint8_t { polar, planar };

/// Fisheye correction (`AX_IVPS_FISHEYE_ATTR_T`). 1..9 regions.
struct FisheyeAttr {
    std::optional<Rgb> background  = std::nullopt;
    std::int16_t horizontal_offset = 0; // [-511, 511]
    std::int16_t vertical_offset   = 0;
    std::uint8_t trapezoid         = 0;  // [0, 32]
    std::int16_t fan_strength      = 0;  // [-760, 760]
    FisheyeMount mount             = FisheyeMount::ceiling;
    FisheyeCoordinates coordinates = FisheyeCoordinates::polar;
    std::vector<FisheyeRegion> regions       = {};
    std::optional<std::uint8_t> update_only = std::nullopt; // update just this region
};

/// What a GDC work item computes (`AX_IVPS_GDC_ATTR_T`). The output is NV12
/// or NV21 only.
class GdcAttr {
public:
    [[nodiscard]] static GdcAttr bypass(std::uint16_t src_width, std::uint16_t src_height, const ImageLayout& dst);
    [[nodiscard]] static GdcAttr fisheye(std::uint16_t src_width, std::uint16_t src_height, const ImageLayout& dst,
                                         FisheyeAttr attr);

    [[nodiscard]] std::uint16_t src_width() const noexcept { return src_width_; }
    [[nodiscard]] std::uint16_t src_height() const noexcept { return src_height_; }
    [[nodiscard]] const ImageLayout& dst() const noexcept { return dst_; }
    [[nodiscard]] const std::optional<FisheyeAttr>& fisheye() const noexcept { return fisheye_; }

private:
    GdcAttr(std::uint16_t w, std::uint16_t h, const ImageLayout& dst) : src_width_{w}, src_height_{h}, dst_{dst} {}

    std::uint16_t src_width_;
    std::uint16_t src_height_;
    ImageLayout dst_;
    std::optional<FisheyeAttr> fisheye_;
};

/// A configured GDC job (`AX_IVPS_GdcWorkCreate` + `GdcWorkAttrSet`, one
/// step; `GdcWorkDestroy` with the last handle).
class GdcWork {
public:
    [[nodiscard]] static std::expected<GdcWork, std::string> create(const Ivps& ivps, const GdcAttr& attr);

    GdcWork(const GdcWork&)            = default;
    GdcWork& operator=(const GdcWork&) = default;
    ~GdcWork()                         = default;

    [[nodiscard]] std::expected<void, std::string> reconfigure(const GdcAttr& attr) const;
    [[nodiscard]] std::expected<void, std::string> run(const Frame& src, Frame& dst) const;

private:
    struct State;
    explicit GdcWork(std::shared_ptr<const State> state) noexcept : state_{std::move(state)} {}
    std::shared_ptr<const State> state_;
};

/// A sub-pixel coordinate.
struct PointF {
    float x;
    float y;
};

/// Where an output point of fisheye region `region` comes from in the
/// fisheye image, and back (`AX_IVPS_FisheyePointQueryDst2Src` / `Src2Dst`).
[[nodiscard]] std::expected<PointF, std::string> fisheye_source_of(
    PointF output, std::uint16_t input_width, std::uint16_t input_height, std::uint8_t region, const FisheyeAttr& attr);
[[nodiscard]] std::expected<PointF, std::string> fisheye_output_of(
    PointF source, std::uint16_t input_width, std::uint16_t input_height, std::uint8_t region, const FisheyeAttr& attr);

/// Horizontal lens distortion correction (`AX_IVPS_LDCH_ATTR_T`).
struct LdchAttr {
    std::int16_t horizontal_offset; // [-1023, 1023]
    std::int16_t vertical_offset;
    std::uint16_t radius;
    std::uint16_t src_width;
    std::uint16_t src_height;
    std::uint16_t offset_left;
    std::uint16_t offset_right;
    std::uint16_t dst_width;
    std::uint16_t dst_height;
};

/// Where an output point comes from under LDCH (`AX_IVPS_LDCH_PointQueryDst2Src`).
[[nodiscard]] std::expected<PointF, std::string> ldch_source_of(PointF output, const LdchAttr& attr);

} // namespace axera::ivps
