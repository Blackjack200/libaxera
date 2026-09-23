#include <axera/frame/format.hpp>
#include <axera/frame/frame.hpp>
#include <axera/pool/pool.hpp>
#include <axera/sys/cmm.hpp>
#include <axera/sys/sys.hpp>

#include <cstddef>
#include <cstdint>
#include <expected>
#include <format>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace axera {

template <Caching C>
std::expected<Frame, std::string> Frame::laid_out(
    const Sys& sys, const CmmBuffer<C>& memory, std::uint32_t block_id, const ImageLayout& layout,
    const FrameMeta& meta) {
    if (layout.total_bytes() > memory.size()) {
        return std::unexpected(std::format(
            "{} {}x{} (stride {}) needs {} B, the memory holds {} B", to_string(layout.format()),
            layout.width(), layout.height(), layout.stride(), layout.total_bytes(), memory.size()));
    }

    // The buffer handle owns the memory (and, for a block, the block).
    Frame frame{sys, nullptr};
    frame.format_      = layout.format();
    frame.width_       = layout.width();
    frame.height_      = layout.height();
    frame.plane_count_ = static_cast<std::uint8_t>(layout.planes().size());
    for (std::size_t i = 0; i < layout.planes().size(); ++i) {
        const PlaneLayout& p = layout.planes()[i];
        std::span{frame.planes_}[i] = FramePlane{
            .phys   = PhysAddr{std::to_underlying(memory.phys()) + p.offset},
            .stride = p.stride,
            .rows   = p.rows,
            .bytes  = p.bytes,
        };
    }
    frame.meta_                = meta;
    frame.sdk_.block_ids[0]    = block_id;
    frame.sdk_.frame_size      = layout.total_bytes();
    if constexpr (C == Caching::cached) {
        frame.cached_ = memory;
    } else {
        frame.uncached_ = memory;
    }
    return frame;
}

template <Caching C>
std::expected<Frame, std::string>
    Frame::in_block(const Sys& sys, const Block<C>& block, const ImageLayout& layout, const FrameMeta& meta) {
    return laid_out(sys, block.data(), block.sdk_handle(), layout, meta);
}

template <Caching C>
std::expected<Frame, std::string> Frame::in_buffer(
    const Sys& sys, const CmmBuffer<C>& buffer, const ImageLayout& layout, const FrameMeta& meta) {
    return laid_out(sys, buffer, 0, layout, meta);
}

namespace {

template <typename Pool, Caching C>
std::expected<std::optional<Frame>, std::string> frame_from(
    const Sys& sys, std::expected<std::optional<Block<C>>, std::string> block, const ImageLayout& layout,
    const FrameMeta& meta) {
    if (!block) {
        return std::unexpected(std::move(block).error());
    }
    if (!block->has_value()) {
        return std::nullopt;
    }
    return Frame::in_block(sys, **block, layout, meta).transform([](Frame f) {
        return std::optional{std::move(f)};
    });
}

} // namespace

template <Caching C>
std::expected<std::optional<Frame>, std::string>
    Frame::allocate(const Sys& sys, const UserPool<C>& pool, const ImageLayout& layout, const FrameMeta& meta) {
    if (layout.total_bytes() > pool.spec().block_size) {
        return std::unexpected(std::format(
            "{} B frame does not fit the pool's {} B blocks", layout.total_bytes(), pool.spec().block_size));
    }
    return frame_from<UserPool<C>, C>(sys, pool.acquire(), layout, meta);
}

template <Caching C>
std::expected<std::optional<Frame>, std::string> Frame::allocate(
    const Sys& sys, const CommonPools<C>& pools, const ImageLayout& layout, const FrameMeta& meta) {
    return frame_from<CommonPools<C>, C>(sys, pools.acquire(layout.total_bytes()), layout, meta);
}

template <Caching V>
std::expected<std::vector<CmmBuffer<V>>, std::string> Frame::map_planes() const {
    // A view of the frame's own buffer with caching V: that buffer itself, or
    // one remapping of it. Frames lent by modules have no buffer; their
    // planes are mapped one by one, each mapping keeping the frame alive.
    std::optional<CmmBuffer<V>> base;
    if constexpr (V == Caching::cached) {
        base = cached_;
    } else {
        base = uncached_;
    }
    if (!base && (uncached_ || cached_)) {
        auto remapped = uncached_ ? uncached_->template map<V>() : cached_->template map<V>();
        if (!remapped) {
            return std::unexpected(std::move(remapped).error());
        }
        base = *std::move(remapped);
    }

    std::vector<CmmBuffer<V>> views;
    views.reserve(plane_count_);
    for (const FramePlane& plane : planes()) {
        if (plane.bytes == 0) {
            return std::unexpected(std::format(
                "{} frame: plane size unknown; the SDK does not document this format's storage",
                to_string(format_)));
        }
        if (base) {
            const std::size_t offset = std::to_underlying(plane.phys) - std::to_underlying(base->phys());
            auto view = base->slice(offset, plane.bytes);
            if (!view) {
                return std::unexpected(std::string{"frame plane lies outside its buffer"});
            }
            views.push_back(*std::move(view));
            continue;
        }
        auto mapped = CmmBuffer<V>::map_unchecked(sys_, plane.phys, plane.bytes, owner_);
        if (!mapped) {
            return std::unexpected(std::move(mapped).error());
        }
        views.push_back(*std::move(mapped));
    }
    return views;
}

template std::expected<Frame, std::string>
    Frame::in_block(const Sys&, const Block<Caching::uncached>&, const ImageLayout&, const FrameMeta&);
template std::expected<Frame, std::string>
    Frame::in_block(const Sys&, const Block<Caching::cached>&, const ImageLayout&, const FrameMeta&);
template std::expected<Frame, std::string>
    Frame::in_buffer(const Sys&, const CmmBuffer<Caching::uncached>&, const ImageLayout&, const FrameMeta&);
template std::expected<Frame, std::string>
    Frame::in_buffer(const Sys&, const CmmBuffer<Caching::cached>&, const ImageLayout&, const FrameMeta&);
template std::expected<std::optional<Frame>, std::string>
    Frame::allocate(const Sys&, const UserPool<Caching::uncached>&, const ImageLayout&, const FrameMeta&);
template std::expected<std::optional<Frame>, std::string>
    Frame::allocate(const Sys&, const UserPool<Caching::cached>&, const ImageLayout&, const FrameMeta&);
template std::expected<std::optional<Frame>, std::string>
    Frame::allocate(const Sys&, const CommonPools<Caching::uncached>&, const ImageLayout&, const FrameMeta&);
template std::expected<std::optional<Frame>, std::string>
    Frame::allocate(const Sys&, const CommonPools<Caching::cached>&, const ImageLayout&, const FrameMeta&);
template std::expected<std::vector<UncachedBuffer>, std::string> Frame::map_planes<Caching::uncached>() const;
template std::expected<std::vector<CachedBuffer>, std::string> Frame::map_planes<Caching::cached>() const;

} // namespace axera
