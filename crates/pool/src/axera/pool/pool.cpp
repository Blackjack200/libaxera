#include <axera/pool/pool.hpp>
#include <axera/sys/cmm.hpp>
#include <axera/sys/interop.hpp>
#include <axera/sys/status.hpp>
#include <axera/sys/sys.hpp>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <format>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <ax_sys_api.h>

namespace axera {

namespace {

/// The one place a pool virtual address becomes a sized view; the SDK's
/// contract (a held block of `size` bytes) is the bound.
[[nodiscard]] std::span<std::byte> adopt_bytes(AX_VOID* vir, std::uint32_t size) noexcept {
#if defined(__clang__)
#pragma clang unsafe_buffer_usage begin
#endif
    return {static_cast<std::byte*>(vir), size};
#if defined(__clang__)
#pragma clang unsafe_buffer_usage end
#endif
}

[[nodiscard]] std::string describe(const PoolSpec& spec) {
    return std::format(
        "{} x {} B, meta {} B, partition '{}'", spec.block_count, spec.block_size, spec.meta_size,
        spec.partition ? spec.partition->name() : std::string{"<default>"});
}

[[nodiscard]] std::expected<AX_POOL_CONFIG_T, std::string>
    to_sdk(const PoolSpec& spec, Caching caching, std::string_view name) {
    AX_POOL_CONFIG_T config{};
    config.MetaSize    = spec.meta_size;
    config.BlkSize     = spec.block_size;
    config.BlkCnt      = spec.block_count;
    config.IsMergeMode = AX_FALSE;
    config.CacheMode = caching == Caching::cached ? POOL_CACHE_MODE_CACHED : POOL_CACHE_MODE_NONCACHE;
    if (spec.partition && !to_sdk_name(spec.partition->name(), config.PartitionName)) {
        return std::unexpected(std::format("partition name too long: '{}'", spec.partition->name()));
    }
    if (!to_sdk_name(name, config.PoolName)) {
        return std::unexpected(std::format(
            "pool name '{}' longer than {} bytes", name, std::size(config.PoolName) - 1));
    }
    return config;
}

/// One SDK reference on a block. Released after every `Block` copy (and every
/// buffer derived from its memory) is gone; keeps the pool alive until then.
class BlockRef {
public:
    BlockRef(std::shared_ptr<const void> pool, AX_BLK handle) noexcept
        : pool_{std::move(pool)}, handle_{handle} {}

    BlockRef(const BlockRef&)            = delete;
    BlockRef& operator=(const BlockRef&) = delete;

    ~BlockRef() {
        if (const AX_S32 status = AX_POOL_ReleaseBlock(handle_); status != 0) {
            report_teardown_failure("AX_POOL_ReleaseBlock", status);
        }
    }

private:
    std::shared_ptr<const void> pool_;
    AX_BLK handle_;
};

} // namespace

// --- Block -------------------------------------------------------------------

template <Caching C>
std::expected<Block<C>, std::string>
    Block<C>::adopt(std::shared_ptr<const void> pool, std::uint32_t handle, std::uint32_t meta_size) {
    // From here on the reference is released on every path.
    auto ref = std::make_shared<const BlockRef>(std::move(pool), handle);

    const AX_U64 size = AX_POOL_Handle2BlkSize(handle);
    AX_VOID* vir      = AX_POOL_GetBlockVirAddr(handle);
    if (vir == nullptr || size == 0 || size > std::numeric_limits<std::uint32_t>::max()) {
        return std::unexpected(std::format(
            "block 0x{:X}: no usable mapping (vir {}, size {})", handle, vir != nullptr, size));
    }
    auto data = CmmBuffer<C>::from_mapping_unchecked(
        PhysAddr{AX_POOL_Handle2PhysAddr(handle)},
        adopt_bytes(vir, static_cast<std::uint32_t>(size)), ref);

    std::optional<CmmBuffer<C>> meta;
    if (meta_size > 0) {
        AX_VOID* meta_vir = AX_POOL_GetMetaVirAddr(handle);
        if (meta_vir == nullptr) {
            return std::unexpected(std::format("block 0x{:X}: metadata is not mapped", handle));
        }
        meta = CmmBuffer<C>::from_mapping_unchecked(
            PhysAddr{AX_POOL_Handle2MetaPhysAddr(handle)}, adopt_bytes(meta_vir, meta_size), ref);
    }
    return Block{handle, std::move(data), std::move(meta)};
}

// --- UserPool ----------------------------------------------------------------

template <Caching C>
struct UserPool<C>::State {
    State(const Sys& sys, PoolSpec spec, AX_POOL id) noexcept
        : sys{sys}, spec{std::move(spec)}, id{id} {}
    State(const State&)            = delete;
    State& operator=(const State&) = delete;

    ~State() {
        if (const AX_S32 status = AX_POOL_DestroyPool(id); status != 0) {
            report_teardown_failure("AX_POOL_DestroyPool", status);
        }
    }

    Sys sys; // SYS outlives the pool
    PoolSpec spec;
    AX_POOL id;
};

template <Caching C>
UserPool<C>::UserPool(std::shared_ptr<const State> state) noexcept : state_{std::move(state)} {}

template <Caching C>
std::expected<UserPool<C>, std::string>
    UserPool<C>::create(const Sys& sys, const PoolSpec& spec, std::string_view name) {
    auto config = to_sdk(spec, C, name);
    if (!config) {
        return std::unexpected(std::move(config).error());
    }
    const AX_POOL id = AX_POOL_CreatePool(&*config);
    if (id == AX_INVALID_POOLID) {
        // The SDK reports no reason; the spec is the context.
        return std::unexpected(
            std::format("AX_POOL_CreatePool rejected '{}': {}", name, describe(spec)));
    }
    return UserPool{std::make_shared<const State>(sys, spec, id)};
}

template <Caching C>
std::expected<std::optional<Block<C>>, std::string> UserPool<C>::acquire() const {
    // A user pool hands out whole blocks; asking for less than the block size
    // is no different, and asking for 0 gets nothing (measured on AX650).
    const AX_BLK handle = AX_POOL_GetBlock(state_->id, state_->spec.block_size, nullptr);
    if (handle == AX_INVALID_BLOCKID) {
        return std::nullopt;
    }
    return Block<C>::adopt(state_, handle, state_->spec.meta_size)
        .transform([](Block<C> block) { return std::optional{std::move(block)}; });
}

template <Caching C>
const PoolSpec& UserPool<C>::spec() const noexcept {
    return state_->spec;
}

template <Caching C>
std::uint32_t UserPool<C>::sdk_id() const noexcept {
    return state_->id;
}

// --- CommonPools -------------------------------------------------------------

namespace {

/// The process's common-pool set. `initialized` with an expired `live` is a
/// set whose last handle is being torn down right now, waiting on `mutex`.
struct CommonRegistry {
    std::mutex mutex;
    std::weak_ptr<const void> live;
    bool initialized = false; // by libaxera; SDK state set up elsewhere is not ours
};

CommonRegistry& common_registry() noexcept {
    static CommonRegistry instance;
    return instance;
}

} // namespace

template <Caching C>
struct CommonPools<C>::State {
    State(const Sys& sys, std::vector<PoolSpec> specs) noexcept
        : sys{sys}, specs{std::move(specs)} {}
    State(const State&)            = delete;
    State& operator=(const State&) = delete;

    // Same lock as `create`. If a new set was initialized while we waited
    // (our handle had already expired), it owns the SDK state now: leave it.
    ~State() {
        CommonRegistry& reg = common_registry();
        const std::scoped_lock lock{reg.mutex};
        if (!reg.live.expired()) {
            return;
        }
        reg.initialized = false;
        if (const AX_S32 status = AX_POOL_Exit(); status != 0) {
            report_teardown_failure("AX_POOL_Exit", status);
        }
    }

    /// Metadata size of the pool a block of `block_size` came from. Blocks
    /// only reveal their size, so pools sharing a block size are served the
    /// smallest of their metadata sizes.
    [[nodiscard]] std::uint32_t meta_size_for(std::uint64_t block_size) const noexcept {
        std::optional<std::uint32_t> meta;
        for (const PoolSpec& spec : specs) {
            if (spec.block_size == block_size) {
                meta = std::min(meta.value_or(spec.meta_size), spec.meta_size);
            }
        }
        return meta.value_or(0);
    }

    Sys sys; // SYS outlives the pools
    std::vector<PoolSpec> specs;
};

template <Caching C>
CommonPools<C>::CommonPools(std::shared_ptr<const State> state) noexcept : state_{std::move(state)} {}

template <Caching C>
std::expected<CommonPools<C>, std::string>
    CommonPools<C>::create(const Sys& sys, std::span<const PoolSpec> pools) {
    AX_POOL_FLOORPLAN_T floorplan{};
    const std::span<AX_POOL_CONFIG_T> slots{floorplan.CommPool};
    if (pools.empty() || pools.size() > slots.size()) {
        return std::unexpected(
            std::format("common pools: need 1..{} pools, got {}", slots.size(), pools.size()));
    }
    for (std::size_t i = 0; i < pools.size(); ++i) {
        auto config = to_sdk(pools[i], C, "");
        if (!config) {
            return std::unexpected(std::format("common pool {}: {}", i, config.error()));
        }
        slots[i] = *config;
    }

    CommonRegistry& reg = common_registry();
    const std::scoped_lock lock{reg.mutex};
    if (!reg.live.expired()) {
        return std::unexpected(std::string{
            "common pools are already configured in this process; share that CommonPools"});
    }
    if (reg.initialized) {
        // Our previous set's teardown is waiting on this lock and will now
        // leave the SDK state alone; retire it here instead.
        if (const AX_S32 status = AX_POOL_Exit(); status != 0) {
            return std::unexpected(call_failed("AX_POOL_Exit (previous common pools)", status));
        }
        reg.initialized = false;
    }
    if (const AX_S32 status = AX_POOL_SetConfig(&floorplan); status == AX_ERR_POOL_NOT_PERM) {
        return std::unexpected(std::string{
            "AX_POOL_SetConfig: common pools were initialized outside libaxera"});
    } else if (auto ok = check_status("AX_POOL_SetConfig", status); !ok) {
        return std::unexpected(std::move(ok).error());
    }
    if (auto ok = check_status("AX_POOL_Init", AX_POOL_Init()); !ok) {
        return std::unexpected(std::move(ok).error());
    }

    auto state = std::make_shared<const State>(sys, std::vector<PoolSpec>(pools.begin(), pools.end()));
    reg.live        = state;
    reg.initialized = true;
    return CommonPools{std::move(state)};
}

template <Caching C>
std::expected<std::optional<Block<C>>, std::string>
    CommonPools<C>::acquire_from(std::uint32_t min_size, std::optional<std::string_view> partition) const {
    AX_S8 name[AX_MAX_PARTITION_NAME_LEN]{};
    if (partition && !to_sdk_name(*partition, name)) {
        return std::unexpected(std::format("partition name too long: '{}'", *partition));
    }
    const AX_BLK handle =
        AX_POOL_GetBlock(AX_INVALID_POOLID, min_size, partition ? name : nullptr);
    if (handle == AX_INVALID_BLOCKID) {
        return std::nullopt;
    }
    return Block<C>::adopt(state_, handle, state_->meta_size_for(AX_POOL_Handle2BlkSize(handle)))
        .transform([](Block<C> block) { return std::optional{std::move(block)}; });
}

template <Caching C>
std::expected<std::optional<Block<C>>, std::string> CommonPools<C>::acquire(std::uint32_t min_size) const {
    return acquire_from(min_size, std::nullopt);
}

template <Caching C>
std::expected<std::optional<Block<C>>, std::string>
    CommonPools<C>::acquire(std::uint32_t min_size, const Partition& partition) const {
    return acquire_from(min_size, partition.name());
}

template <Caching C>
std::span<const PoolSpec> CommonPools<C>::specs() const noexcept {
    return state_->specs;
}

template class Block<Caching::uncached>;
template class Block<Caching::cached>;
template class UserPool<Caching::uncached>;
template class UserPool<Caching::cached>;
template class CommonPools<Caching::uncached>;
template class CommonPools<Caching::cached>;

} // namespace axera
