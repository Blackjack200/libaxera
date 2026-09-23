#include <axera/sys/cmm.hpp>
#include <axera/sys/status.hpp>
#include <axera/sys/sys.hpp>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <optional>
#include <string>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

namespace {

using namespace std::chrono_literals;
using axera::PtsClock;
using axera::Sys;

// --- Compile-time shape ------------------------------------------------------

static_assert(!std::is_default_constructible_v<Sys>, "a Sys only comes from acquire()");
static_assert(std::is_copy_constructible_v<Sys>);
static_assert(std::is_same_v<PtsClock::duration, std::chrono::microseconds>);

// The SyncPTS window is a type: offsets of 1 ms or more have no PtsNudge.
static_assert(axera::PtsNudge::of(999us).has_value());
static_assert(axera::PtsNudge::of(-999us).has_value());
static_assert(!axera::PtsNudge::of(1ms).has_value());
static_assert(!axera::PtsNudge::of(-1ms).has_value());
static_assert(!axera::PtsNudge::of(10s).has_value());
static_assert(!std::is_default_constructible_v<axera::PtsNudge>);

// Partitions only come from the SDK's layout; user code cannot invent one.
static_assert(!std::is_default_constructible_v<axera::Partition>);
static_assert(!std::is_constructible_v<axera::Partition, std::string, axera::PhysAddr, std::uint64_t>);

// --- Lifetime ----------------------------------------------------------------

TEST(Sys, AcquireSucceeds) {
    const auto sys = Sys::acquire();
    ASSERT_TRUE(sys) << sys.error();
    EXPECT_TRUE(sys->pts());
}

TEST(Sys, ChipIsAKnownVariantAndStable) {
    const auto sys = Sys::acquire();
    ASSERT_TRUE(sys) << sys.error();
    const auto chip = sys->chip();
    ASSERT_TRUE(chip) << chip.error();
    EXPECT_GE(std::to_underlying(*chip), std::to_underlying(axera::Chip::ax650a));
    EXPECT_LE(std::to_underlying(*chip), std::to_underlying(axera::Chip::ax750));
    EXPECT_EQ(sys->chip(), chip);
}

TEST(Sys, NestedAcquireSharesOneInit) {
    const auto outer = Sys::acquire();
    ASSERT_TRUE(outer) << outer.error();
    {
        const auto inner = Sys::acquire();
        ASSERT_TRUE(inner) << inner.error();
        EXPECT_TRUE(inner->pts());
    }
    // Dropping the inner handle must not deinit SYS under the outer one.
    EXPECT_TRUE(outer->pts());
}

TEST(Sys, CopiesOutliveTheOriginal) {
    std::optional<Sys> copy;
    {
        const auto sys = Sys::acquire();
        ASSERT_TRUE(sys) << sys.error();
        copy.emplace(*sys);
    }
    EXPECT_TRUE(copy->pts());
}

TEST(Sys, ReinitAfterFullRelease) {
    for (int round = 0; round < 5; ++round) {
        const auto sys = Sys::acquire();
        ASSERT_TRUE(sys) << "round " << round << ": " << sys.error();
        EXPECT_TRUE(sys->pts()) << "round " << round;
    }
}

TEST(Sys, ConcurrentAcquireRelease) {
    constexpr int kThreads    = 8;
    constexpr int kIterations = 200;
    std::atomic<int> failures{0};

    std::vector<std::jthread> threads;
    threads.reserve(kThreads);
    for (int t = 0; t < kThreads; ++t) {
        threads.emplace_back([&failures] {
            for (int i = 0; i < kIterations; ++i) {
                const auto sys = Sys::acquire();
                // A handle that was handed out must be backed by a live SYS
                // even while other threads release theirs.
                if (!sys || !sys->pts()) {
                    failures.fetch_add(1, std::memory_order_relaxed);
                }
            }
        });
    }
    threads.clear();
    EXPECT_EQ(failures.load(), 0);
}

// --- PTS ---------------------------------------------------------------------

class SysPts : public ::testing::Test {
protected:
    void SetUp() override {
        auto sys = Sys::acquire();
        ASSERT_TRUE(sys) << sys.error();
        sys_.emplace(*sys);
        const auto now = sys_->pts();
        ASSERT_TRUE(now) << now.error();
        saved_    = *now;
        saved_at_ = std::chrono::steady_clock::now();
    }

    // Put the board's PTS back on the timeline it had before the test.
    void TearDown() override {
        if (!sys_) {
            return;
        }
        const auto elapsed = std::chrono::duration_cast<PtsClock::duration>(
            std::chrono::steady_clock::now() - saved_at_);
        EXPECT_TRUE(sys_->init_pts_base(saved_ + elapsed));
    }

    std::optional<Sys> sys_;
    PtsClock::time_point saved_{};
    std::chrono::steady_clock::time_point saved_at_{};
};

TEST_F(SysPts, IsMonotonicAndTracksWallTime) {
    const auto t0 = sys_->pts();
    std::this_thread::sleep_for(50ms);
    const auto t1 = sys_->pts();
    ASSERT_TRUE(t0 && t1);
    const auto delta = *t1 - *t0;
    EXPECT_GE(delta, 45ms);
    EXPECT_LE(delta, 150ms);
}

TEST_F(SysPts, InitBaseResetsTheTimeline) {
    const PtsClock::time_point base{1'000'000us};
    ASSERT_TRUE(sys_->init_pts_base(base));
    const auto now = sys_->pts();
    ASSERT_TRUE(now) << now.error();
    EXPECT_GE(*now, base);
    EXPECT_LT(*now - base, 100ms);
}

TEST_F(SysPts, NudgesInsideTheWindowAreAccepted) {
    for (const auto offset : {0us, 1us, -1us, 500us, -500us, 900us, -900us}) {
        const auto nudge = axera::PtsNudge::of(offset);
        ASSERT_TRUE(nudge) << offset.count();
        const auto ok = sys_->nudge_pts(*nudge);
        EXPECT_TRUE(ok) << offset.count() << "us: " << ok.error();
    }
}

TEST_F(SysPts, BaseBeforeEpochIsRejectedWithoutReachingTheSdk) {
    const auto result = sys_->init_pts_base(PtsClock::time_point{-1us});
    ASSERT_FALSE(result);
    EXPECT_NE(result.error().find("before the base"), std::string::npos) << result.error();
}

// --- Log ---------------------------------------------------------------------

TEST(SysLog, EveryLevelAndTargetIsAccepted) {
    const auto sys = Sys::acquire();
    ASSERT_TRUE(sys) << sys.error();
    for (const auto level :
         {axera::LogLevel::emergency, axera::LogLevel::alert, axera::LogLevel::critical,
          axera::LogLevel::error, axera::LogLevel::warn, axera::LogLevel::notice,
          axera::LogLevel::info, axera::LogLevel::debug}) {
        const auto ok = sys->set_log_level(level);
        EXPECT_TRUE(ok) << ok.error();
    }
    for (const auto target :
         {axera::LogTarget::discard, axera::LogTarget::syslog, axera::LogTarget::standard_error}) {
        const auto ok = sys->set_log_target(target);
        EXPECT_TRUE(ok) << ok.error();
    }
    // Leave the defaults the SDK boots with.
    EXPECT_TRUE(sys->set_log_level(axera::LogLevel::error));
}

// --- Partitions --------------------------------------------------------------

TEST(SysPartitions, DescribeTheCmmLayout) {
    const auto sys = Sys::acquire();
    ASSERT_TRUE(sys) << sys.error();
    const auto partitions = sys->partitions();
    ASSERT_TRUE(partitions) << partitions.error();
    ASSERT_FALSE(partitions->empty());
    for (const axera::Partition& p : *partitions) {
        EXPECT_FALSE(p.name().empty());
        EXPECT_GT(p.size_bytes(), 0U) << p.name();
        EXPECT_EQ(p.size_bytes() % 1024U, 0U) << p.name();
        EXPECT_NE(std::to_underlying(p.base()), 0U) << p.name();
    }
}

TEST(SysPartitions, LookupByName) {
    const auto sys = Sys::acquire();
    ASSERT_TRUE(sys) << sys.error();
    const auto partitions = sys->partitions();
    ASSERT_TRUE(partitions && !partitions->empty());

    const auto found = sys->partition_named(partitions->front().name());
    ASSERT_TRUE(found) << found.error();
    ASSERT_TRUE(found->has_value());
    EXPECT_EQ(**found, partitions->front());

    const auto missing = sys->partition_named("no-such-partition");
    ASSERT_TRUE(missing) << missing.error();
    EXPECT_FALSE(missing->has_value());
}

// --- CMM status ----------------------------------------------------------------

TEST(SysCmmStatus, IsConsistentWithThePartitionLayout) {
    const auto sys = Sys::acquire();
    ASSERT_TRUE(sys) << sys.error();
    const auto status     = sys->cmm_status();
    const auto partitions = sys->partitions();
    ASSERT_TRUE(status) << status.error();
    ASSERT_TRUE(partitions) << partitions.error();

    std::uint64_t layout = 0;
    for (const axera::Partition& p : *partitions) {
        layout += p.size_bytes();
    }
    EXPECT_EQ(status->total_bytes, layout);
    EXPECT_LE(status->remaining_bytes, status->total_bytes);
}

TEST(SysCmmStatus, TracksAnAllocationToTheByte) {
    const auto sys = Sys::acquire();
    ASSERT_TRUE(sys) << sys.error();
    constexpr std::uint32_t kSize = 8U << 20U;

    // The status is global: other processes allocating concurrently shift it.
    // A measurement counts only in a quiet window (the same status before and
    // after), and in such a window the allocation must show up to the byte.
    int quiet_windows = 0;
    for (int attempt = 0; attempt < 50 && quiet_windows == 0; ++attempt) {
        const auto before = sys->cmm_status();
        ASSERT_TRUE(before) << before.error();
        std::optional<axera::CmmStatus> during;
        {
            const auto buf = axera::UncachedBuffer::allocate(*sys, kSize, "t_status");
            ASSERT_TRUE(buf) << buf.error();
            const auto status = sys->cmm_status();
            ASSERT_TRUE(status) << status.error();
            during = *status;
        }
        const auto after = sys->cmm_status();
        ASSERT_TRUE(after) << after.error();
        if (after->remaining_bytes != before->remaining_bytes || after->block_count != before->block_count) {
            continue; // someone else allocated or freed meanwhile
        }
        if (before->remaining_bytes - during->remaining_bytes == kSize
            && during->block_count == before->block_count + 1) {
            ++quiet_windows;
        }
    }
    EXPECT_EQ(quiet_windows, 1) << "never saw an 8 MiB allocation reflected exactly in a quiet window";
}

// --- locate --------------------------------------------------------------------

TEST(SysLocate, FindsCachingAndExtentAnywhereInAnAllocation) {
    const auto sys = Sys::acquire();
    ASSERT_TRUE(sys) << sys.error();
    constexpr std::uint32_t kSize = 1U << 20U;
    const auto plain = axera::UncachedBuffer::allocate(*sys, kSize, "t_locate_u");
    const auto fast  = axera::CachedBuffer::allocate(*sys, kSize, "t_locate_c");
    ASSERT_TRUE(plain && fast);

    const auto at_start = sys->locate(plain->phys());
    ASSERT_TRUE(at_start) << at_start.error();
    ASSERT_TRUE(at_start->has_value());
    EXPECT_EQ((*at_start)->caching, axera::Caching::uncached);
    EXPECT_EQ((*at_start)->bytes_to_end, kSize);

    const auto inside = sys->locate(axera::PhysAddr{std::to_underlying(fast->phys()) + 0x1EF});
    ASSERT_TRUE(inside) << inside.error();
    ASSERT_TRUE(inside->has_value());
    EXPECT_EQ((*inside)->caching, axera::Caching::cached);
    EXPECT_EQ((*inside)->bytes_to_end, kSize - 0x1EF);
}

TEST(SysLocate, AddressesOutsideCmmAreAbsent) {
    const auto sys = Sys::acquire();
    ASSERT_TRUE(sys) << sys.error();
    const auto nowhere = sys->locate(axera::PhysAddr{0x1000});
    ASSERT_TRUE(nowhere) << nowhere.error();
    EXPECT_FALSE(nowhere->has_value());
}

// --- Status decoding -----------------------------------------------------------

TEST(Status, DecodesModuleSubModuleAndError) {
    // AX_ERR_POOL_NOMEM = AX_DEF_ERR(AX_ID_SYS, 0x01, AX_ERR_NOMEM)
    EXPECT_EQ(
        axera::describe_status(static_cast<std::int32_t>(0x800B0118U)),
        "AX_ID_SYS/0x01 AX_ERR_NOMEM (0x800B0118)");
    // AX_ERR_LINK_TABLE_FULL: module-private error id 0x80
    EXPECT_EQ(
        axera::describe_status(static_cast<std::int32_t>(0x800B0380U)),
        "AX_ID_SYS/0x03 module-private error (0x800B0380)");
    EXPECT_EQ(
        axera::describe_status(static_cast<std::int32_t>(0x80070027U)),
        "AX_ID_VENC/0x00 AX_ERR_TIMED_OUT (0x80070027)");
}

TEST(Status, CallFailedPrefixesTheCall) {
    EXPECT_EQ(
        axera::call_failed("AX_SYS_Init", static_cast<std::int32_t>(0x800B0010U)),
        "AX_SYS_Init: AX_ID_SYS/0x00 AX_ERR_SYS_NOTREADY (0x800B0010)");
}

} // namespace
