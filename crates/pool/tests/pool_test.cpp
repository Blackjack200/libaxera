#include <axera/pool/pool.hpp>
#include <axera/sys/cmm.hpp>
#include <axera/sys/sys.hpp>

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <optional>
#include <sstream>
#include <string>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

namespace {

using axera::CachedBlock;
using axera::Caching;
using axera::CommonPools;
using axera::PoolSpec;
using axera::Sys;
using axera::UncachedBlock;
using axera::UserPool;

static_assert(!std::is_default_constructible_v<UncachedBlock>);
static_assert(!std::is_default_constructible_v<UserPool<Caching::cached>>);
static_assert(!std::is_default_constructible_v<CommonPools<Caching::uncached>>);

constexpr std::uint32_t kKiB = 1U << 10U;
constexpr std::uint32_t kMiB = 1U << 20U;

/// One row of /proc/ax_proc/pool's "ALL POOL INFO" table.
struct PoolRow {
    std::uint32_t id;
    bool common;
    bool cached;
    std::string partition;
    std::uint64_t block_size;
    std::uint32_t block_count;
    std::uint32_t free_count;
};

std::optional<PoolRow> proc_pool(std::uint32_t id) {
    std::ifstream proc{"/proc/ax_proc/pool"};
    bool in_table = false;
    for (std::string line; std::getline(proc, line);) {
        if (line.starts_with("PoolId")) {
            in_table = true;
            continue;
        }
        if (!in_table || line.starts_with("--")) {
            in_table = in_table && !line.starts_with("--");
            continue;
        }
        std::istringstream fields{line};
        PoolRow row{};
        int common = 0;
        int cached = 0;
        std::string phys;
        std::uint64_t meta = 0;
        if (fields >> row.id >> common >> cached >> row.partition >> phys >> meta >> row.block_size >>
                row.block_count >> row.free_count &&
            row.id == id) {
            row.common = common != 0;
            row.cached = cached != 0;
            return row;
        }
    }
    return std::nullopt;
}

std::uint32_t free_blocks(std::uint32_t pool_id) {
    const auto row = proc_pool(pool_id);
    return row ? row->free_count : 0U;
}

bool all_equal(std::span<const std::byte> bytes, std::byte value) {
    return std::ranges::all_of(bytes, [value](std::byte b) { return b == value; });
}

class Pool : public ::testing::Test {
protected:
    void SetUp() override {
        auto sys = Sys::acquire();
        ASSERT_TRUE(sys) << sys.error();
        sys_.emplace(*sys);
    }

    template <Caching C>
    UserPool<C> make_pool(PoolSpec spec, std::string_view name) {
        auto pool = UserPool<C>::create(*sys_, spec, name);
        EXPECT_TRUE(pool) << pool.error();
        return *pool;
    }

    std::optional<Sys> sys_;
};

// --- User pools --------------------------------------------------------------

TEST_F(Pool, UserPoolAppearsInTheKernelTableWhileHeld) {
    std::uint32_t id = 0;
    {
        const auto pool = make_pool<Caching::uncached>({.block_size = kMiB, .block_count = 2}, "t_pool");
        id              = pool.sdk_id();
        const auto row  = proc_pool(id);
        ASSERT_TRUE(row);
        EXPECT_FALSE(row->common);
        EXPECT_FALSE(row->cached);
        EXPECT_EQ(row->block_size, kMiB);
        EXPECT_EQ(row->block_count, 2U);
        EXPECT_EQ(row->free_count, 2U);
    }
    EXPECT_FALSE(proc_pool(id)) << "pool not destroyed with its last handle";
}

TEST_F(Pool, CachingIsTheTypeParameter) {
    const auto pool = make_pool<Caching::cached>({.block_size = 64 * kKiB, .block_count = 1}, "t_cached");
    const auto row  = proc_pool(pool.sdk_id());
    ASSERT_TRUE(row);
    EXPECT_TRUE(row->cached);
}

TEST_F(Pool, AcquireUntilExhausted) {
    const auto pool = make_pool<Caching::uncached>({.block_size = kMiB, .block_count = 2}, "t_exhaust");
    auto a          = pool.acquire();
    auto b          = pool.acquire();
    ASSERT_TRUE(a && b);
    ASSERT_TRUE(a->has_value() && b->has_value());
    EXPECT_NE((*a)->sdk_handle(), (*b)->sdk_handle());
    EXPECT_NE((*a)->data().phys(), (*b)->data().phys());
    EXPECT_EQ((*a)->data().size(), kMiB);
    EXPECT_EQ(free_blocks(pool.sdk_id()), 0U);

    const auto none = pool.acquire();
    ASSERT_TRUE(none) << none.error();
    EXPECT_FALSE(none->has_value()) << "exhaustion is absence, not an error";

    b = std::nullopt;
    EXPECT_EQ(free_blocks(pool.sdk_id()), 1U);
    const auto again = pool.acquire();
    ASSERT_TRUE(again && again->has_value());
}

TEST_F(Pool, BlocksAreDistinctWritableMemory) {
    const auto pool = make_pool<Caching::uncached>({.block_size = 256 * kKiB, .block_count = 2}, "t_rw");
    auto a          = pool.acquire();
    auto b          = pool.acquire();
    ASSERT_TRUE(a && b && a->has_value() && b->has_value());
    auto da = (*a)->data();
    auto db = (*b)->data();
    std::ranges::fill(da.bytes(), std::byte{0xA1});
    std::ranges::fill(db.bytes(), std::byte{0xB2});
    EXPECT_TRUE(all_equal(std::as_const(da).bytes(), std::byte{0xA1}));
    EXPECT_TRUE(all_equal(std::as_const(db).bytes(), std::byte{0xB2}));
}

TEST_F(Pool, CopiesShareOneReference) {
    const auto pool = make_pool<Caching::uncached>({.block_size = 64 * kKiB, .block_count = 2}, "t_copy");
    std::optional<UncachedBlock> copy;
    {
        const auto block = pool.acquire();
        ASSERT_TRUE(block && block->has_value());
        copy.emplace(**block);
        EXPECT_EQ(*copy, **block);
        EXPECT_EQ(free_blocks(pool.sdk_id()), 1U);
    }
    EXPECT_EQ(free_blocks(pool.sdk_id()), 1U) << "released while a copy is held";
    copy.reset();
    EXPECT_EQ(free_blocks(pool.sdk_id()), 2U);
}

TEST_F(Pool, BlockKeepsItsPoolAlive) {
    std::optional<UncachedBlock> block;
    std::uint32_t id = 0;
    {
        const auto pool = make_pool<Caching::uncached>({.block_size = 64 * kKiB, .block_count = 1}, "t_owner");
        id              = pool.sdk_id();
        auto acquired   = pool.acquire();
        ASSERT_TRUE(acquired && acquired->has_value());
        block.emplace(**acquired);
    }
    // The SDK would refuse DestroyPool (BUSY) here; the block holds the pool.
    ASSERT_TRUE(proc_pool(id));
    {
        auto data = block->data();
        std::ranges::fill(data.bytes(), std::byte{0x3C});
    }
    block.reset();
    EXPECT_FALSE(proc_pool(id)) << "pool not destroyed after its last block";
}

TEST_F(Pool, DataBufferKeepsTheBlockHeld) {
    const auto pool = make_pool<Caching::uncached>({.block_size = 64 * kKiB, .block_count = 1}, "t_data");
    std::optional<axera::UncachedBuffer> data;
    {
        const auto block = pool.acquire();
        ASSERT_TRUE(block && block->has_value());
        data = (*block)->data().slice(128, 256);
        ASSERT_TRUE(data);
    }
    EXPECT_EQ(free_blocks(pool.sdk_id()), 0U) << "block released under a live buffer";
    data.reset();
    EXPECT_EQ(free_blocks(pool.sdk_id()), 1U);
}

TEST_F(Pool, MetadataIsSeparateWritableMemory) {
    const auto with = make_pool<Caching::uncached>(
        {.block_size = 64 * kKiB, .block_count = 2, .meta_size = 4 * kKiB}, "t_meta");
    const auto block = with.acquire();
    ASSERT_TRUE(block && block->has_value());
    auto meta = (*block)->meta();
    ASSERT_TRUE(meta);
    EXPECT_EQ(meta->size(), 4 * kKiB);
    EXPECT_NE(meta->phys(), (*block)->data().phys());
    auto data = (*block)->data();
    std::ranges::fill(data.bytes(), std::byte{0x11});
    std::ranges::fill(meta->bytes(), std::byte{0x22});
    EXPECT_TRUE(all_equal(std::as_const(data).bytes(), std::byte{0x11}));
    EXPECT_TRUE(all_equal(std::as_const(*meta).bytes(), std::byte{0x22}));

    const auto without = make_pool<Caching::uncached>({.block_size = 64 * kKiB, .block_count = 1}, "t_nometa");
    const auto plain   = without.acquire();
    ASSERT_TRUE(plain && plain->has_value());
    EXPECT_FALSE((*plain)->meta());
}

TEST_F(Pool, CachedBlockFlushReachesAnUncachedView) {
    const auto pool  = make_pool<Caching::cached>({.block_size = kMiB, .block_count = 1}, "t_flush");
    const auto block = pool.acquire();
    ASSERT_TRUE(block && block->has_value());
    auto cpu = (*block)->data();
    auto dma = cpu.map<Caching::uncached>();
    ASSERT_TRUE(dma) << dma.error();
    std::ranges::fill(dma->bytes(), std::byte{0x00});

    std::ranges::fill(cpu.bytes(), std::byte{0xC7});
    ASSERT_TRUE(cpu.flush());
    EXPECT_TRUE(all_equal(std::as_const(*dma).bytes(), std::byte{0xC7}));

    std::ranges::fill(dma->bytes(), std::byte{0xD8});
    ASSERT_TRUE(cpu.invalidate());
    EXPECT_TRUE(all_equal(std::as_const(cpu).bytes(), std::byte{0xD8}));
}

TEST_F(Pool, PartitionIsHonoured) {
    const auto partitions = sys_->partitions();
    ASSERT_TRUE(partitions && !partitions->empty());
    const auto pool = make_pool<Caching::uncached>(
        {.block_size = 64 * kKiB, .block_count = 1, .partition = partitions->front()}, "t_part");
    const auto row = proc_pool(pool.sdk_id());
    ASSERT_TRUE(row);
    EXPECT_EQ(row->partition, partitions->front().name());
}

TEST_F(Pool, SdkLimitsAreErrors) {
    for (const PoolSpec& bad : {
             PoolSpec{.block_size = 4096, .block_count = 0},
             PoolSpec{.block_size = 4096, .block_count = 1025},
             PoolSpec{.block_size = 0, .block_count = 1},
         }) {
        const auto pool = UserPool<Caching::uncached>::create(*sys_, bad, "t_bad");
        ASSERT_FALSE(pool);
        EXPECT_NE(pool.error().find("AX_POOL_CreatePool rejected"), std::string::npos) << pool.error();
    }
    const auto most = UserPool<Caching::uncached>::create(*sys_, {.block_size = 4096, .block_count = 1024}, "t_max");
    EXPECT_TRUE(most) << most.error();
}

TEST_F(Pool, OverlongNameIsAnError) {
    const auto pool = UserPool<Caching::uncached>::create(
        *sys_, {.block_size = 4096, .block_count = 1}, std::string(40, 'n'));
    ASSERT_FALSE(pool);
    EXPECT_NE(pool.error().find("longer than"), std::string::npos) << pool.error();
}

TEST_F(Pool, ConcurrentAcquireAndRelease) {
    const auto pool = make_pool<Caching::uncached>({.block_size = 64 * kKiB, .block_count = 4}, "t_threads");
    constexpr int kThreads    = 8;
    constexpr int kIterations = 500;
    std::atomic<int> errors{0};
    std::atomic<int> held{0};

    std::vector<std::jthread> threads;
    threads.reserve(kThreads);
    for (int t = 0; t < kThreads; ++t) {
        threads.emplace_back([&] {
            for (int i = 0; i < kIterations; ++i) {
                auto block = pool.acquire();
                if (!block) {
                    errors.fetch_add(1);
                } else if (block->has_value()) {
                    held.fetch_add(1);
                    auto data = (*block)->data();
                    data.bytes().front() = std::byte{1};
                }
            }
        });
    }
    threads.clear();
    EXPECT_EQ(errors.load(), 0);
    EXPECT_GT(held.load(), 0);
    EXPECT_EQ(free_blocks(pool.sdk_id()), 4U) << "a block leaked";
}

// --- Common pools ------------------------------------------------------------

constexpr std::array kFloorplan{
    PoolSpec{.block_size = kMiB, .block_count = 2, .meta_size = 4 * kKiB},
    PoolSpec{.block_size = 3 * kMiB, .block_count = 1},
};

TEST_F(Pool, CommonPoolsPickTheBestFit) {
    const auto common = CommonPools<Caching::uncached>::create(*sys_, kFloorplan);
    ASSERT_TRUE(common) << common.error();
    EXPECT_EQ(common->specs().size(), 2U);

    const auto small = common->acquire(512 * kKiB);
    ASSERT_TRUE(small && small->has_value());
    EXPECT_EQ((*small)->data().size(), kMiB);
    ASSERT_TRUE((*small)->meta());
    EXPECT_EQ((*small)->meta()->size(), 4 * kKiB);

    const auto large = common->acquire(2 * kMiB);
    ASSERT_TRUE(large && large->has_value());
    EXPECT_EQ((*large)->data().size(), 3 * kMiB);
    EXPECT_FALSE((*large)->meta());

    const auto too_big = common->acquire(4 * kMiB);
    ASSERT_TRUE(too_big) << too_big.error();
    EXPECT_FALSE(too_big->has_value());

    const auto partitions = sys_->partitions();
    ASSERT_TRUE(partitions && !partitions->empty());
    const auto in_partition = common->acquire(512 * kKiB, partitions->front());
    ASSERT_TRUE(in_partition && in_partition->has_value());
}

TEST_F(Pool, ExhaustedBestFitSpillsToTheNextLargerPool) {
    const std::array floorplan{
        PoolSpec{.block_size = 64 * kKiB, .block_count = 1},
        PoolSpec{.block_size = kMiB, .block_count = 1},
    };
    const auto common = CommonPools<Caching::cached>::create(*sys_, floorplan);
    ASSERT_TRUE(common) << common.error();
    ASSERT_EQ(common->specs().size(), 2U);
    EXPECT_EQ(common->specs()[1].block_size, kMiB);

    const auto a = common->acquire(1000);
    ASSERT_TRUE(a && a->has_value());
    EXPECT_EQ((*a)->data().size(), 64 * kKiB) << "best fit first";
    const auto b = common->acquire(1000);
    ASSERT_TRUE(b && b->has_value()) << "the larger pool still has a block";
    EXPECT_EQ((*b)->data().size(), kMiB);
    const auto c = common->acquire(1000);
    ASSERT_TRUE(c) << c.error();
    EXPECT_FALSE(c->has_value()) << "every block is out";
}

TEST_F(Pool, SpecReadsBackAsCreated) {
    const PoolSpec spec{.block_size = 96 * kKiB, .block_count = 3, .meta_size = 256};
    const auto pool = UserPool<Caching::uncached>::create(*sys_, spec, "t_spec");
    ASSERT_TRUE(pool) << pool.error();
    EXPECT_EQ(pool->spec().block_size, spec.block_size);
    EXPECT_EQ(pool->spec().block_count, spec.block_count);
    EXPECT_EQ(pool->spec().meta_size, spec.meta_size);
    EXPECT_FALSE(pool->spec().partition.has_value());
    const auto block = pool->acquire();
    ASSERT_TRUE(block && block->has_value());
    EXPECT_EQ((*block)->data().size(), spec.block_size);
    EXPECT_EQ((*block)->meta()->size(), spec.meta_size);
}

TEST_F(Pool, OneCommonFloorplanPerProcess) {
    const auto first = CommonPools<Caching::uncached>::create(*sys_, kFloorplan);
    ASSERT_TRUE(first) << first.error();
    const auto second = CommonPools<Caching::cached>::create(*sys_, kFloorplan);
    ASSERT_FALSE(second);
    EXPECT_NE(second.error().find("already configured"), std::string::npos) << second.error();
}

TEST_F(Pool, CommonBlocksKeepTheFloorplanAlive) {
    std::optional<UncachedBlock> block;
    {
        const auto common = CommonPools<Caching::uncached>::create(*sys_, kFloorplan);
        ASSERT_TRUE(common) << common.error();
        auto acquired = common->acquire(kMiB);
        ASSERT_TRUE(acquired && acquired->has_value());
        block.emplace(**acquired);
    }
    // POOL_Exit would fail (BUSY) with a block out; the block holds the set.
    EXPECT_FALSE(CommonPools<Caching::uncached>::create(*sys_, kFloorplan));
    {
        auto data = block->data();
        std::ranges::fill(data.bytes(), std::byte{0x5E});
    }
    block.reset();

    // Exited: a different floorplan can now be configured.
    constexpr std::array kOther{PoolSpec{.block_size = 2 * kMiB, .block_count = 1}};
    const auto next = CommonPools<Caching::cached>::create(*sys_, kOther);
    ASSERT_TRUE(next) << next.error();
    const auto fresh = next->acquire(4096);
    ASSERT_TRUE(fresh && fresh->has_value());
    EXPECT_EQ((*fresh)->data().size(), 2 * kMiB);
}

TEST_F(Pool, FloorplanSizeIsChecked) {
    EXPECT_FALSE(CommonPools<Caching::uncached>::create(*sys_, {}));
    const std::vector<PoolSpec> too_many(65, PoolSpec{.block_size = 4096, .block_count = 1});
    const auto rejected = CommonPools<Caching::uncached>::create(*sys_, too_many);
    ASSERT_FALSE(rejected);
    EXPECT_NE(rejected.error().find("1..64"), std::string::npos) << rejected.error();
}

TEST_F(Pool, CommonPoolsCanBeRecreatedRepeatedly) {
    for (int round = 0; round < 5; ++round) {
        const auto common = CommonPools<Caching::uncached>::create(*sys_, kFloorplan);
        ASSERT_TRUE(common) << "round " << round << ": " << common.error();
        const auto block = common->acquire(kMiB);
        ASSERT_TRUE(block && block->has_value()) << "round " << round;
    }
}

} // namespace
