#pragma once

#include <axera/sys/cmm.hpp>
#include <axera/sys/sys.hpp>

#include <cstdint>
#include <expected>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>

namespace axera {

/// Shape of one pool (`AX_POOL_CONFIG_T`).
///
/// The SDK accepts 1..1024 blocks per pool and a non-zero block size
/// (measured on AX650; the header's "(0,256]" is stale) and rejects the rest
/// at creation, which surfaces as an error from `create`.
struct PoolSpec {
    std::uint32_t block_size;
    std::uint32_t block_count;
    std::uint32_t meta_size = 0;                      // per block; 0 = no metadata
    std::optional<Partition> partition = std::nullopt; // SDK default when absent
};

template <Caching C>
class UserPool;
template <Caching C>
class CommonPools;

/// One pool block, held.
///
/// A shared handle: copies share one SDK reference, released
/// (`AX_POOL_ReleaseBlock`) with the last copy; the block keeps its pool (and
/// SYS) alive, so a pool is never destroyed under an outstanding block.
///
/// The block's memory is a `CmmBuffer<C>`, so slicing, remapping and cache
/// maintenance are the CMM ones.
template <Caching C>
class Block {
public:
    Block(const Block&)            = default;
    Block& operator=(const Block&) = default;
    ~Block()                       = default;

    /// The payload.
    [[nodiscard]] CmmBuffer<C> data() const { return data_; }

    /// Per-block metadata, when the pool was created with `meta_size > 0`.
    [[nodiscard]] std::optional<CmmBuffer<C>> meta() const { return meta_; }

    /// The SDK block id (`AX_BLK`), for SDK structs that carry one. Valid
    /// while this block is held.
    [[nodiscard]] std::uint32_t sdk_handle() const noexcept { return handle_; }

    friend bool operator==(const Block& a, const Block& b) noexcept { return a.handle_ == b.handle_; }

private:
    friend class UserPool<C>;
    friend class CommonPools<C>;

    /// Wraps a block the caller has just taken one SDK reference on.
    [[nodiscard]] static std::expected<Block, std::string> adopt(
        std::shared_ptr<const void> pool, std::uint32_t handle, std::uint32_t meta_size);

    Block(std::uint32_t handle, CmmBuffer<C> data, std::optional<CmmBuffer<C>> meta) noexcept
        : handle_{handle}, data_{std::move(data)}, meta_{std::move(meta)} {}

    std::uint32_t handle_;
    CmmBuffer<C> data_;
    std::optional<CmmBuffer<C>> meta_;
};

/// A private pool of equal blocks (`AX_POOL_CreatePool` / `DestroyPool`).
/// Independent of `CommonPools`: no `AX_POOL_Init` is needed.
///
/// A shared handle; the pool is destroyed after the last handle and the last
/// block from it are gone.
template <Caching C>
class UserPool {
public:
    /// `name` (at most 31 bytes) shows up in `/proc/ax_proc/pool`.
    [[nodiscard]] static std::expected<UserPool, std::string>
        create(const Sys& sys, const PoolSpec& spec, std::string_view name);

    UserPool(const UserPool&)            = default;
    UserPool& operator=(const UserPool&) = default;
    ~UserPool()                          = default;

    /// A free block, or `nullopt` when every block is held.
    [[nodiscard]] std::expected<std::optional<Block<C>>, std::string> acquire() const;

    [[nodiscard]] const PoolSpec& spec() const noexcept;

    /// The SDK pool id (`AX_POOL`), for SDK structs that carry one.
    [[nodiscard]] std::uint32_t sdk_id() const noexcept;

private:
    struct State;

    explicit UserPool(std::shared_ptr<const State> state) noexcept;

    std::shared_ptr<const State> state_;
};

/// The common pools modules draw frames from (`AX_POOL_SetConfig` +
/// `AX_POOL_Init`, one step; `AX_POOL_Exit` after the last handle and block).
///
/// At most one floorplan is live per process: the SDK rejects reconfiguring
/// an initialized pool set. Every common pool has caching `C`, because
/// `acquire` picks the pool by size and the block type must not depend on
/// which one it lands in.
template <Caching C>
class CommonPools {
public:
    /// Up to 64 pools.
    [[nodiscard]] static std::expected<CommonPools, std::string>
        create(const Sys& sys, std::span<const PoolSpec> pools);

    CommonPools(const CommonPools&)            = default;
    CommonPools& operator=(const CommonPools&) = default;
    ~CommonPools()                             = default;

    /// A free block of at least `min_size` bytes from the best-fitting pool,
    /// or `nullopt` when none is free or large enough.
    [[nodiscard]] std::expected<std::optional<Block<C>>, std::string>
        acquire(std::uint32_t min_size) const;

    /// As `acquire`, restricted to pools in `partition`.
    [[nodiscard]] std::expected<std::optional<Block<C>>, std::string>
        acquire(std::uint32_t min_size, const Partition& partition) const;

    [[nodiscard]] std::span<const PoolSpec> specs() const noexcept;

private:
    struct State;

    explicit CommonPools(std::shared_ptr<const State> state) noexcept;

    [[nodiscard]] std::expected<std::optional<Block<C>>, std::string>
        acquire_from(std::uint32_t min_size, std::optional<std::string_view> partition) const;

    std::shared_ptr<const State> state_;
};

using UncachedBlock = Block<Caching::uncached>;
using CachedBlock   = Block<Caching::cached>;

extern template class Block<Caching::uncached>;
extern template class Block<Caching::cached>;
extern template class UserPool<Caching::uncached>;
extern template class UserPool<Caching::cached>;
extern template class CommonPools<Caching::uncached>;
extern template class CommonPools<Caching::cached>;

} // namespace axera
