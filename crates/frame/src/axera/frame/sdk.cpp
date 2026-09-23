#include <axera/frame/format.hpp>
#include <axera/frame/frame.hpp>
#include <axera/frame/sdk.hpp>
#include <axera/sys/sys.hpp>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <format>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <utility>

#include <ax_global_type.h>

namespace axera {

namespace {

// PixelFormat enumerators carry the SDK codes.
#define AXERA_SAME_FORMAT(ours, theirs) \
    static_assert(static_cast<int>(PixelFormat::ours) == static_cast<int>(theirs))
AXERA_SAME_FORMAT(yuv400, AX_FORMAT_YUV400);
AXERA_SAME_FORMAT(yuv420_planar, AX_FORMAT_YUV420_PLANAR);
AXERA_SAME_FORMAT(yuv420_planar_vu, AX_FORMAT_YUV420_PLANAR_VU);
AXERA_SAME_FORMAT(yuv420_semiplanar, AX_FORMAT_YUV420_SEMIPLANAR);
AXERA_SAME_FORMAT(yuv420_semiplanar_vu, AX_FORMAT_YUV420_SEMIPLANAR_VU);
AXERA_SAME_FORMAT(yuv422_planar, AX_FORMAT_YUV422_PLANAR);
AXERA_SAME_FORMAT(yuv422_planar_vu, AX_FORMAT_YUV422_PLANAR_VU);
AXERA_SAME_FORMAT(yuv422_semiplanar, AX_FORMAT_YUV422_SEMIPLANAR);
AXERA_SAME_FORMAT(yuv422_semiplanar_vu, AX_FORMAT_YUV422_SEMIPLANAR_VU);
AXERA_SAME_FORMAT(yuv422_interleaved_yuvy, AX_FORMAT_YUV422_INTERLEAVED_YUVY);
AXERA_SAME_FORMAT(yuv422_interleaved_yuyv, AX_FORMAT_YUV422_INTERLEAVED_YUYV);
AXERA_SAME_FORMAT(yuv422_interleaved_uyvy, AX_FORMAT_YUV422_INTERLEAVED_UYVY);
AXERA_SAME_FORMAT(yuv422_interleaved_vyuy, AX_FORMAT_YUV422_INTERLEAVED_VYUY);
AXERA_SAME_FORMAT(yuv422_interleaved_yvyu, AX_FORMAT_YUV422_INTERLEAVED_YVYU);
AXERA_SAME_FORMAT(yuv444_planar, AX_FORMAT_YUV444_PLANAR);
AXERA_SAME_FORMAT(yuv444_planar_vu, AX_FORMAT_YUV444_PLANAR_VU);
AXERA_SAME_FORMAT(yuv444_semiplanar, AX_FORMAT_YUV444_SEMIPLANAR);
AXERA_SAME_FORMAT(yuv444_semiplanar_vu, AX_FORMAT_YUV444_SEMIPLANAR_VU);
AXERA_SAME_FORMAT(yuv444_packed, AX_FORMAT_YUV444_PACKED);
AXERA_SAME_FORMAT(yuv400_10bit, AX_FORMAT_YUV400_10BIT);
AXERA_SAME_FORMAT(yuv420_planar_10bit_uv_packed_4y5b, AX_FORMAT_YUV420_PLANAR_10BIT_UV_PACKED_4Y5B);
AXERA_SAME_FORMAT(yuv420_planar_10bit_i010, AX_FORMAT_YUV420_PLANAR_10BIT_I010);
AXERA_SAME_FORMAT(yuv420_semiplanar_10bit_p101010, AX_FORMAT_YUV420_SEMIPLANAR_10BIT_P101010);
AXERA_SAME_FORMAT(yuv420_semiplanar_10bit_p010, AX_FORMAT_YUV420_SEMIPLANAR_10BIT_P010);
AXERA_SAME_FORMAT(yuv420_semiplanar_10bit_p016, AX_FORMAT_YUV420_SEMIPLANAR_10BIT_P016);
AXERA_SAME_FORMAT(yuv420_semiplanar_10bit_i016, AX_FORMAT_YUV420_SEMIPLANAR_10BIT_I016);
AXERA_SAME_FORMAT(yuv420_semiplanar_10bit_12p16b, AX_FORMAT_YUV420_SEMIPLANAR_10BIT_12P16B);
AXERA_SAME_FORMAT(yuv444_packed_10bit_p010, AX_FORMAT_YUV444_PACKED_10BIT_P010);
AXERA_SAME_FORMAT(yuv444_packed_10bit_p101010, AX_FORMAT_YUV444_PACKED_10BIT_P101010);
AXERA_SAME_FORMAT(yuv422_semiplanar_10bit_p101010, AX_FORMAT_YUV422_SEMIPLANAR_10BIT_P101010);
AXERA_SAME_FORMAT(yuv422_semiplanar_10bit_p010, AX_FORMAT_YUV422_SEMIPLANAR_10BIT_P010);
AXERA_SAME_FORMAT(bayer_raw_8bpp, AX_FORMAT_BAYER_RAW_8BPP);
AXERA_SAME_FORMAT(bayer_raw_10bpp, AX_FORMAT_BAYER_RAW_10BPP);
AXERA_SAME_FORMAT(bayer_raw_12bpp, AX_FORMAT_BAYER_RAW_12BPP);
AXERA_SAME_FORMAT(bayer_raw_14bpp, AX_FORMAT_BAYER_RAW_14BPP);
AXERA_SAME_FORMAT(bayer_raw_16bpp, AX_FORMAT_BAYER_RAW_16BPP);
AXERA_SAME_FORMAT(bayer_raw_10bpp_packed, AX_FORMAT_BAYER_RAW_10BPP_PACKED);
AXERA_SAME_FORMAT(bayer_raw_12bpp_packed, AX_FORMAT_BAYER_RAW_12BPP_PACKED);
AXERA_SAME_FORMAT(bayer_raw_14bpp_packed, AX_FORMAT_BAYER_RAW_14BPP_PACKED);
AXERA_SAME_FORMAT(rgb565, AX_FORMAT_RGB565);
AXERA_SAME_FORMAT(rgb888, AX_FORMAT_RGB888);
AXERA_SAME_FORMAT(krgb444, AX_FORMAT_KRGB444);
AXERA_SAME_FORMAT(krgb555, AX_FORMAT_KRGB555);
AXERA_SAME_FORMAT(krgb888, AX_FORMAT_KRGB888);
AXERA_SAME_FORMAT(bgr888, AX_FORMAT_BGR888);
AXERA_SAME_FORMAT(bgr565, AX_FORMAT_BGR565);
AXERA_SAME_FORMAT(argb4444, AX_FORMAT_ARGB4444);
AXERA_SAME_FORMAT(argb1555, AX_FORMAT_ARGB1555);
AXERA_SAME_FORMAT(argb8888, AX_FORMAT_ARGB8888);
AXERA_SAME_FORMAT(argb8565, AX_FORMAT_ARGB8565);
AXERA_SAME_FORMAT(rgba8888, AX_FORMAT_RGBA8888);
AXERA_SAME_FORMAT(rgba5551, AX_FORMAT_RGBA5551);
AXERA_SAME_FORMAT(rgba4444, AX_FORMAT_RGBA4444);
AXERA_SAME_FORMAT(rgba5658, AX_FORMAT_RGBA5658);
AXERA_SAME_FORMAT(abgr4444, AX_FORMAT_ABGR4444);
AXERA_SAME_FORMAT(abgr1555, AX_FORMAT_ABGR1555);
AXERA_SAME_FORMAT(abgr8888, AX_FORMAT_ABGR8888);
AXERA_SAME_FORMAT(abgr8565, AX_FORMAT_ABGR8565);
AXERA_SAME_FORMAT(bgra8888, AX_FORMAT_BGRA8888);
AXERA_SAME_FORMAT(bgra5551, AX_FORMAT_BGRA5551);
AXERA_SAME_FORMAT(bgra4444, AX_FORMAT_BGRA4444);
AXERA_SAME_FORMAT(bgra5658, AX_FORMAT_BGRA5658);
AXERA_SAME_FORMAT(bitmap, AX_FORMAT_BITMAP);
#undef AXERA_SAME_FORMAT

static_assert(static_cast<int>(DynamicRange::xdr) == AX_DYNAMIC_RANGE_XDR);
static_assert(static_cast<int>(ColorGamut::user) == AX_COLOR_GAMUT_USER);
static_assert(static_cast<int>(Compression::Mode::lossy) == AX_COMPRESS_MODE_LOSSY);

[[nodiscard]] std::uint64_t to_sdk_pts(PtsClock::time_point t) noexcept {
    const auto us = t.time_since_epoch().count();
    return us < 0 ? 0U : static_cast<std::uint64_t>(us);
}

// `u32PicStride` is the row pitch in BYTES (measured on AX650: an RGB888
// frame with pixel stride 640 was written at a 640-byte pitch by TDP, VPP
// and VGP; IVPS channels report 3 * width for RGB888). libaxera keeps strides
// in pixels, so they convert here and only here. For 8-bit planes the two
// coincide, which is why NV12 never showed the difference.
[[nodiscard]] AX_U32 stride_to_sdk(std::uint32_t pixels, const PlaneFormat& plane) noexcept {
    return static_cast<AX_U32>((std::uint64_t{pixels} * plane.bits_per_pixel + 7U) / 8U);
}

[[nodiscard]] std::uint32_t stride_from_sdk(AX_U32 bytes, const PlaneFormat& plane) noexcept {
    return static_cast<std::uint32_t>(std::uint64_t{bytes} * 8U / plane.bits_per_pixel);
}

} // namespace

class FrameSdkAccess {
public:
    static AX_VIDEO_FRAME_T to_sdk(const Frame& frame) noexcept {
        AX_VIDEO_FRAME_T out{};
        out.u32Width      = frame.width_;
        out.u32Height     = frame.height_;
        out.enImgFormat   = sdk::to_sdk(frame.format_);
        out.enVscanFormat = AX_VSCAN_FORMAT_RASTER;
        out.stCompressInfo.enCompressMode =
            static_cast<AX_COMPRESS_MODE_E>(frame.meta_.compression.mode());
        out.stCompressInfo.u32CompressLevel = frame.meta_.compression.level();
        out.stDynamicRange = static_cast<AX_DYNAMIC_RANGE_E>(frame.meta_.dynamic_range);
        out.stColorGamut   = static_cast<AX_COLOR_GAMUT_E>(frame.meta_.color_gamut);

        // Virtual addresses only when the frame sits in a CPU mapping.
        const std::optional<std::uintptr_t> vir_base = [&]() -> std::optional<std::uintptr_t> {
            if (frame.uncached_) {
                return reinterpret_cast<std::uintptr_t>(frame.uncached_->bytes().data());
            }
            if (frame.cached_) {
                return reinterpret_cast<std::uintptr_t>(frame.cached_->bytes().data());
            }
            return std::nullopt;
        }();
        const std::uint64_t phys_base = frame.uncached_ ? std::to_underlying(frame.uncached_->phys())
                                        : frame.cached_ ? std::to_underlying(frame.cached_->phys())
                                                        : 0U;

        const std::span strides{out.u32PicStride};
        const std::span phys{out.u64PhyAddr};
        const std::span vir{out.u64VirAddr};
        const auto table = planes_of(frame.format_);
        for (std::size_t i = 0; i < frame.plane_count_; ++i) {
            const FramePlane& p = std::span{frame.planes_}[i];
            // Undocumented storage was adopted with the SDK's own stride; hand it back as is.
            strides[i] = table ? stride_to_sdk(p.stride, (*table)[i]) : p.stride;
            phys[i]             = std::to_underlying(p.phys);
            if (vir_base) {
                vir[i] = *vir_base + (std::to_underlying(p.phys) - phys_base);
            }
        }
        const Frame::SdkExtras& x = frame.sdk_;
        std::ranges::copy(x.ext_stride, std::span{out.u32ExtStride}.begin());
        std::ranges::copy(x.ext_phys, std::span{out.u64ExtPhyAddr}.begin());
        std::ranges::copy(x.header_size, std::span{out.u32HeaderSize}.begin());
        std::ranges::copy(x.block_ids, std::span{out.u32BlkId}.begin());

        if (frame.meta_.crop) {
            out.s16CropX      = frame.meta_.crop->x;
            out.s16CropY      = frame.meta_.crop->y;
            out.s16CropWidth  = static_cast<AX_S16>(frame.meta_.crop->width);
            out.s16CropHeight = static_cast<AX_S16>(frame.meta_.crop->height);
        }
        out.u32TimeRef     = x.time_ref;
        out.u64PTS         = to_sdk_pts(frame.meta_.pts);
        out.u64SeqNum      = frame.meta_.sequence;
        out.u64UserData    = frame.meta_.user_data;
        out.u64PrivateData = x.private_data;
        out.u32FrameFlag   = x.frame_flag;
        out.u32FrameSize   = x.frame_size;
        return out;
    }

    static AX_VIDEO_FRAME_INFO_T to_sdk_info(const Frame& frame) noexcept {
        AX_VIDEO_FRAME_INFO_T info{};
        info.stVFrame     = to_sdk(frame);
        info.enModId      = static_cast<AX_MOD_ID_E>(frame.sdk_.module);
        info.bEndOfStream = frame.sdk_.end_of_stream ? AX_TRUE : AX_FALSE;
        return info;
    }

    static std::expected<Frame, std::string> adopt(
        const Sys& sys, const AX_VIDEO_FRAME_T& in, std::int32_t module, bool end_of_stream,
        std::shared_ptr<const void> owner) {
        // Parse once at the boundary; past here the frame is typed.
        const auto format = sdk::from_sdk(in.enImgFormat);
        if (!format) {
            return std::unexpected(
                std::format("SDK frame in unknown format {}", static_cast<int>(in.enImgFormat)));
        }
        if (in.stDynamicRange < AX_DYNAMIC_RANGE_SDR8 || in.stDynamicRange >= AX_DYNAMIC_RANGE_BUTT ||
            in.stColorGamut < AX_COLOR_GAMUT_BT601 || in.stColorGamut >= AX_COLOR_GAMUT_BUTT) {
            return std::unexpected(std::string{"SDK frame with out-of-range range/gamut"});
        }
        const std::optional<Compression> compression = [&]() -> std::optional<Compression> {
            switch (in.stCompressInfo.enCompressMode) {
            case AX_COMPRESS_MODE_NONE: return Compression::none();
            case AX_COMPRESS_MODE_LOSSLESS: return Compression::lossless();
            case AX_COMPRESS_MODE_LOSSY: return Compression::lossy(in.stCompressInfo.u32CompressLevel);
            case AX_COMPRESS_MODE_BUTT: return std::nullopt;
            }
            return std::nullopt;
        }();
        if (!compression) {
            return std::unexpected(std::string{"SDK frame with out-of-range compression"});
        }

        Frame frame{sys, std::move(owner)};
        frame.format_ = *format;
        frame.width_  = in.u32Width;
        frame.height_ = in.u32Height;

        const std::span strides{in.u32PicStride};
        const std::span phys{in.u64PhyAddr};
        const auto table = planes_of(*format);
        if (table) {
            frame.plane_count_ = static_cast<std::uint8_t>(table->size());
        } else {
            // Undocumented storage: trust the planes the SDK filled in.
            frame.plane_count_ = static_cast<std::uint8_t>(std::ranges::count_if(phys, [](AX_U64 a) { return a != 0; }));
        }
        for (std::size_t i = 0; i < frame.plane_count_; ++i) {
            FramePlane plane{.phys = PhysAddr{phys[i]}, .stride = strides[i], .rows = in.u32Height, .bytes = 0};
            if (table) {
                const PlaneFormat& p = (*table)[i];
                plane.stride = plane.stride == 0 ? stride_from_sdk(strides[0], (*table)[0]) >> p.horizontal_shift
                                                 : stride_from_sdk(plane.stride, p);
                plane.rows  = (in.u32Height + (1U << p.vertical_shift) - 1U) >> p.vertical_shift;
                plane.bytes = static_cast<std::uint32_t>(
                    (std::uint64_t{plane.stride} * plane.rows * p.bits_per_pixel + 7U) / 8U);
            }
            std::span{frame.planes_}[i] = plane;
        }

        FrameMeta meta{
            .pts           = PtsClock::time_point{PtsClock::duration{static_cast<PtsClock::rep>(in.u64PTS)}},
            .sequence      = in.u64SeqNum,
            .user_data     = in.u64UserData,
            .crop          = std::nullopt,
            .dynamic_range = static_cast<DynamicRange>(in.stDynamicRange),
            .color_gamut   = static_cast<ColorGamut>(in.stColorGamut),
            .compression   = *compression,
        };
        if (in.s16CropWidth > 0 && in.s16CropHeight > 0) {
            meta.crop = Rect{
                .x      = in.s16CropX,
                .y      = in.s16CropY,
                .width  = static_cast<std::uint16_t>(in.s16CropWidth),
                .height = static_cast<std::uint16_t>(in.s16CropHeight),
            };
        }
        frame.meta_ = meta;

        Frame::SdkExtras& x = frame.sdk_;
        std::ranges::copy(in.u32ExtStride, x.ext_stride.begin());
        std::ranges::copy(in.u64ExtPhyAddr, x.ext_phys.begin());
        std::ranges::copy(in.u32HeaderSize, x.header_size.begin());
        std::ranges::copy(in.u32BlkId, x.block_ids.begin());
        x.time_ref      = in.u32TimeRef;
        x.private_data  = in.u64PrivateData;
        x.frame_flag    = in.u32FrameFlag;
        x.frame_size    = in.u32FrameSize;
        x.module        = module;
        x.end_of_stream = end_of_stream;
        return frame;
    }
};

namespace sdk {

AX_IMG_FORMAT_E to_sdk(PixelFormat format) noexcept {
    return static_cast<AX_IMG_FORMAT_E>(std::to_underlying(format));
}

std::optional<PixelFormat> from_sdk(AX_IMG_FORMAT_E format) noexcept {
    if (format < 0 || format > 0xFF) {
        return std::nullopt;
    }
    const auto candidate = static_cast<PixelFormat>(format);
    // Every PixelFormat has a name; a code that is not an enumerator does not.
    if (axera::to_string(candidate) == "?") {
        return std::nullopt;
    }
    return candidate;
}

AX_VIDEO_FRAME_T to_sdk(const Frame& frame) noexcept { return FrameSdkAccess::to_sdk(frame); }

AX_VIDEO_FRAME_INFO_T to_sdk_info(const Frame& frame) noexcept { return FrameSdkAccess::to_sdk_info(frame); }

std::expected<Frame, std::string>
    adopt(const Sys& sys, const AX_VIDEO_FRAME_T& frame, std::shared_ptr<const void> owner) {
    return FrameSdkAccess::adopt(sys, frame, 0, false, std::move(owner));
}

std::expected<Frame, std::string>
    adopt(const Sys& sys, const AX_VIDEO_FRAME_INFO_T& frame, std::shared_ptr<const void> owner) {
    return FrameSdkAccess::adopt(
        sys, frame.stVFrame, frame.enModId, frame.bEndOfStream == AX_TRUE, std::move(owner));
}

} // namespace sdk

} // namespace axera
