#include <axera/sys/cmm.hpp>
#include <axera/sys/sys.hpp>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <limits>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

namespace {

using axera::CachedBuffer;
using axera::Caching;
using axera::Sys;
using axera::UncachedBuffer;

// --- Compile-time shape ------------------------------------------------------

template <typename B>
concept Flushable = requires(const B b) {
    b.flush();
    b.invalidate();
};
static_assert(Flushable<CachedBuffer>);
static_assert(!Flushable<UncachedBuffer>, "cache maintenance on uncached memory is a type error");

static_assert(!std::is_default_constructible_v<UncachedBuffer>);
static_assert(!std::is_default_constructible_v<CachedBuffer>);

// --- Helpers -----------------------------------------------------------------

constexpr std::uint32_t kMiB = 1U << 20U;

/// Blocks carrying `label` in the kernel's CMM accounting.
std::size_t cmm_blocks_labelled(std::string_view label) {
    std::ifstream info{"/proc/ax_proc/mem_cmm_info"};
    std::size_t count = 0;
    for (std::string line; std::getline(info, line);) {
        if (line.find(label) != std::string::npos) {
            ++count;
        }
    }
    return count;
}

bool all_equal(std::span<const std::byte> bytes, std::byte value) {
    return std::ranges::all_of(bytes, [value](std::byte b) { return b == value; });
}

class Cmm : public ::testing::Test {
protected:
    void SetUp() override {
        auto sys = Sys::acquire();
        ASSERT_TRUE(sys) << sys.error();
        sys_.emplace(*sys);
    }

    std::optional<Sys> sys_;
};

// --- Allocation --------------------------------------------------------------

TEST_F(Cmm, UncachedAllocationHasTheRequestedShape) {
    const auto buf = UncachedBuffer::allocate(*sys_, 3 * kMiB, "t_shape_u");
    ASSERT_TRUE(buf) << buf.error();
    EXPECT_EQ(buf->size(), 3 * kMiB);
    EXPECT_EQ(buf->bytes().size(), 3 * kMiB);
    EXPECT_NE(std::to_underlying(buf->phys()), 0U);
    EXPECT_EQ(std::to_underlying(buf->phys()) % 4096U, 0U);
}

TEST_F(Cmm, CachedAllocationHasTheRequestedShape) {
    const auto buf = CachedBuffer::allocate(*sys_, kMiB, "t_shape_c");
    ASSERT_TRUE(buf) << buf.error();
    EXPECT_EQ(buf->size(), kMiB);
    EXPECT_EQ(std::to_underlying(buf->phys()) % 4096U, 0U);
}

TEST_F(Cmm, EveryAllocationIsCmmAligned) {
    // Odd page counts held simultaneously, so blocks can't line up by luck.
    std::vector<UncachedBuffer> held;
    for (std::uint32_t pages = 1; pages < 48; pages += 2) {
        auto buf = UncachedBuffer::allocate(*sys_, pages * 4096U + 123U, "t_align");
        ASSERT_TRUE(buf) << buf.error();
        EXPECT_EQ(std::to_underlying(buf->phys()) % axera::cmm_alignment, 0U) << pages;
        held.push_back(*buf);
    }
}

static_assert(!axera::CmmAlignment::of(0));
static_assert(!axera::CmmAlignment::of(2048), "below what plain allocation already gives");
static_assert(!axera::CmmAlignment::of(3 * 4096), "not a power of two");
static_assert(!axera::CmmAlignment::of(8U << 20U), "beyond the measured range");
static_assert(axera::CmmAlignment::of(4096)->bytes() == 4096);
static_assert(axera::CmmAlignment::of(4U << 20U)->bytes() == 4U << 20U);

TEST_F(Cmm, AlignedAllocationHonoursEveryRepresentableAlignment) {
    // Held simultaneously with a misaligning filler between them, so each
    // block's alignment is the SDK's doing, not the allocator's luck.
    std::vector<UncachedBuffer> held;
    std::vector<CachedBuffer> held_cached;
    for (std::uint32_t align = 4096; align <= axera::CmmAlignment::max; align <<= 1U) {
        const auto alignment = axera::CmmAlignment::of(align);
        ASSERT_TRUE(alignment);
        auto filler = UncachedBuffer::allocate(*sys_, 4096, "t_aligned_fill");
        ASSERT_TRUE(filler) << filler.error();
        held.push_back(*filler);

        auto buf = UncachedBuffer::allocate(*sys_, 4096 + 17, *alignment, "t_aligned");
        ASSERT_TRUE(buf) << buf.error();
        EXPECT_EQ(std::to_underlying(buf->phys()) % align, 0U) << align;
        EXPECT_EQ(buf->size(), 4096U + 17U);
        held.push_back(*buf);

        auto cached = CachedBuffer::allocate(*sys_, 8192, *alignment, "t_aligned_c");
        ASSERT_TRUE(cached) << cached.error();
        EXPECT_EQ(std::to_underlying(cached->phys()) % align, 0U) << align;
        held_cached.push_back(*cached);
    }
    EXPECT_EQ(cmm_blocks_labelled("t_aligned_c"), held_cached.size());
}

TEST_F(Cmm, AlignedAllocationIsFreedWithItsLastHandle) {
    {
        auto buf = CachedBuffer::allocate(*sys_, kMiB, *axera::CmmAlignment::of(kMiB), "t_aligned_free");
        ASSERT_TRUE(buf) << buf.error();
        std::ranges::fill(buf->bytes(), std::byte{0x5A});
        ASSERT_TRUE(buf->flush());
        EXPECT_EQ(cmm_blocks_labelled("t_aligned_free"), 1U);
    }
    EXPECT_EQ(cmm_blocks_labelled("t_aligned_free"), 0U);
}

TEST_F(Cmm, ExhaustionIsAnErrorNamingTheCall) {
    // Larger than the whole CMM partition.
    const auto buf = UncachedBuffer::allocate(*sys_, 0xFFFF'F000U, "t_huge");
    ASSERT_FALSE(buf);
    EXPECT_NE(buf.error().find("AX_SYS_MemAlloc"), std::string::npos) << buf.error();
    EXPECT_NE(buf.error().find("t_huge"), std::string::npos) << buf.error();
    EXPECT_EQ(cmm_blocks_labelled("t_huge"), 0U);
}

TEST_F(Cmm, CpuWritesAreVisibleThroughTheSameMapping) {
    auto buf = CachedBuffer::allocate(*sys_, kMiB, "t_rw");
    ASSERT_TRUE(buf) << buf.error();
    std::ranges::fill(buf->bytes(), std::byte{0x5A});
    EXPECT_TRUE(all_equal(std::as_const(*buf).bytes(), std::byte{0x5A}));
}

// --- Cache coherence across mappings (sample_cmm test_005/006/013) -----------

TEST_F(Cmm, FlushPublishesCachedWritesToUncachedView) {
    auto dma = UncachedBuffer::allocate(*sys_, 4 * kMiB, "t_flush");
    ASSERT_TRUE(dma) << dma.error();
    std::ranges::fill(dma->bytes(), std::byte{0xFD});

    auto cpu = dma->map<Caching::cached>();
    ASSERT_TRUE(cpu) << cpu.error();
    EXPECT_EQ(cpu->phys(), dma->phys());
    EXPECT_EQ(cpu->size(), dma->size());

    std::ranges::fill(cpu->bytes(), std::byte{0xFE});
    const auto flushed = cpu->flush();
    ASSERT_TRUE(flushed) << flushed.error();
    EXPECT_TRUE(all_equal(std::as_const(*dma).bytes(), std::byte{0xFE}));
}

TEST_F(Cmm, InvalidateRevealsDeviceSideWrites) {
    auto cpu = CachedBuffer::allocate(*sys_, 4 * kMiB, "t_inval");
    ASSERT_TRUE(cpu) << cpu.error();
    std::ranges::fill(cpu->bytes(), std::byte{0x11});
    ASSERT_TRUE(cpu->flush());

    // Pull the lines into the cache, then change memory behind its back.
    ASSERT_TRUE(all_equal(std::as_const(*cpu).bytes(), std::byte{0x11}));
    auto dma = cpu->map<Caching::uncached>();
    ASSERT_TRUE(dma) << dma.error();
    std::ranges::fill(dma->bytes(), std::byte{0x22});

    const auto invalidated = cpu->invalidate();
    ASSERT_TRUE(invalidated) << invalidated.error();
    EXPECT_TRUE(all_equal(std::as_const(*cpu).bytes(), std::byte{0x22}));
}

// --- Slices ------------------------------------------------------------------

TEST_F(Cmm, SliceDescribesTheSameMemoryAtAnOffset) {
    const auto buf = UncachedBuffer::allocate(*sys_, kMiB, "t_slice");
    ASSERT_TRUE(buf) << buf.error();
    const auto part = buf->slice(0x1EF, 1000);
    ASSERT_TRUE(part);
    EXPECT_EQ(std::to_underlying(part->phys()), std::to_underlying(buf->phys()) + 0x1EF);
    EXPECT_EQ(part->size(), 1000U);
    EXPECT_EQ(part->bytes().data(), buf->bytes().subspan(0x1EF).data());

    const auto whole = buf->slice(0, kMiB);
    ASSERT_TRUE(whole);
    EXPECT_EQ(whole->phys(), buf->phys());
    const auto nested = part->slice(10, 20);
    ASSERT_TRUE(nested);
    EXPECT_EQ(std::to_underlying(nested->phys()), std::to_underlying(buf->phys()) + 0x1EF + 10);
}

TEST_F(Cmm, OutOfRangeOrEmptySlicesAreAbsent) {
    const auto buf = UncachedBuffer::allocate(*sys_, kMiB, "t_slice_oob");
    ASSERT_TRUE(buf) << buf.error();
    EXPECT_FALSE(buf->slice(0, 0));
    EXPECT_FALSE(buf->slice(kMiB, 1));
    EXPECT_FALSE(buf->slice(kMiB + 1, 1));
    EXPECT_FALSE(buf->slice(kMiB - 1, 2));
    EXPECT_FALSE(buf->slice(1, std::numeric_limits<std::size_t>::max())); // offset + length overflows
    EXPECT_FALSE(buf->slice(std::numeric_limits<std::size_t>::max(), 1));
    EXPECT_TRUE(buf->slice(kMiB - 1, 1));
}

TEST_F(Cmm, SliceFlushPublishesItsRange) {
    auto dma = UncachedBuffer::allocate(*sys_, 4 * kMiB, "t_slice_flush");
    ASSERT_TRUE(dma) << dma.error();
    std::ranges::fill(dma->bytes(), std::byte{0x00});
    auto cpu = dma->map<Caching::cached>();
    ASSERT_TRUE(cpu) << cpu.error();

    // An unaligned range, as in sample_cmm test_009..013.
    constexpr std::size_t kOffset = kMiB + 100;
    constexpr std::size_t kLength = kMiB / 2 + 7;
    auto range = cpu->slice(kOffset, kLength);
    ASSERT_TRUE(range);
    std::ranges::fill(range->bytes(), std::byte{0x77});
    const auto flushed = range->flush();
    ASSERT_TRUE(flushed) << flushed.error();
    EXPECT_TRUE(all_equal(std::as_const(*dma).bytes().subspan(kOffset, kLength), std::byte{0x77}));
}

TEST_F(Cmm, SliceInvalidateRevealsItsRange) {
    auto cpu = CachedBuffer::allocate(*sys_, 2 * kMiB, "t_slice_inval");
    ASSERT_TRUE(cpu) << cpu.error();
    std::ranges::fill(cpu->bytes(), std::byte{0x10});
    ASSERT_TRUE(cpu->flush());
    ASSERT_TRUE(all_equal(std::as_const(*cpu).bytes(), std::byte{0x10}));

    auto dma = cpu->map<Caching::uncached>();
    ASSERT_TRUE(dma) << dma.error();
    std::ranges::fill(dma->bytes(), std::byte{0x20});
    const auto range = cpu->slice(4096 + 64, 8192);
    ASSERT_TRUE(range);
    ASSERT_TRUE(range->invalidate());
    EXPECT_TRUE(all_equal(std::as_const(*range).bytes(), std::byte{0x20}));
}

TEST_F(Cmm, UnalignedSliceCanBeMapped) {
    auto buf = UncachedBuffer::allocate(*sys_, kMiB, "t_slice_map");
    ASSERT_TRUE(buf) << buf.error();
    for (std::size_t i = 0; i < buf->size(); ++i) {
        buf->bytes()[i] = static_cast<std::byte>(i * 7U);
    }
    const auto part = buf->slice(100, 4096);
    ASSERT_TRUE(part);
    const auto view = part->map<Caching::uncached>();
    ASSERT_TRUE(view) << view.error();
    EXPECT_EQ(view->phys(), part->phys());
    EXPECT_TRUE(std::ranges::equal(std::as_const(*view).bytes(), std::as_const(*part).bytes()));
}

TEST_F(Cmm, SliceKeepsTheAllocationAlive) {
    std::optional<UncachedBuffer> part;
    {
        const auto buf = UncachedBuffer::allocate(*sys_, kMiB, "t_slice_owner");
        ASSERT_TRUE(buf) << buf.error();
        part = buf->slice(4096, 4096);
        ASSERT_TRUE(part);
    }
    EXPECT_EQ(cmm_blocks_labelled("t_slice_owner"), 1U);
    std::ranges::fill(part->bytes(), std::byte{0x42});
    part.reset();
    EXPECT_EQ(cmm_blocks_labelled("t_slice_owner"), 0U);
}

// --- Ownership ---------------------------------------------------------------

TEST_F(Cmm, AllocationIsFreedWithItsLastHandle) {
    {
        const auto buf = UncachedBuffer::allocate(*sys_, kMiB, "t_free1");
        ASSERT_TRUE(buf) << buf.error();
        EXPECT_EQ(cmm_blocks_labelled("t_free1"), 1U);
    }
    EXPECT_EQ(cmm_blocks_labelled("t_free1"), 0U);
}

TEST_F(Cmm, CopiesShareMemoryAndLifetime) {
    std::optional<UncachedBuffer> copy;
    {
        auto buf = UncachedBuffer::allocate(*sys_, kMiB, "t_copy");
        ASSERT_TRUE(buf) << buf.error();
        copy.emplace(*buf);
        EXPECT_EQ(copy->phys(), buf->phys());
        std::ranges::fill(buf->bytes(), std::byte{0x33});
    }
    // The original is gone; the copy still owns the block.
    EXPECT_EQ(cmm_blocks_labelled("t_copy"), 1U);
    EXPECT_TRUE(all_equal(std::as_const(*copy).bytes(), std::byte{0x33}));
    copy.reset();
    EXPECT_EQ(cmm_blocks_labelled("t_copy"), 0U);
}

TEST_F(Cmm, ViewKeepsTheAllocationAlive) {
    std::optional<CachedBuffer> view;
    {
        auto buf = UncachedBuffer::allocate(*sys_, kMiB, "t_view");
        ASSERT_TRUE(buf) << buf.error();
        auto mapped = buf->map<Caching::cached>();
        ASSERT_TRUE(mapped) << mapped.error();
        view.emplace(*mapped);
    }
    // Only the view is left, and it is still backed by the allocation.
    EXPECT_EQ(cmm_blocks_labelled("t_view"), 1U);
    std::ranges::fill(view->bytes(), std::byte{0x44});
    ASSERT_TRUE(view->flush());
    EXPECT_TRUE(all_equal(std::as_const(*view).bytes(), std::byte{0x44}));
    view.reset();
    EXPECT_EQ(cmm_blocks_labelled("t_view"), 0U);
}

TEST_F(Cmm, ViewsOfViewsChainOwnership) {
    std::optional<UncachedBuffer> leaf;
    {
        auto root = CachedBuffer::allocate(*sys_, kMiB, "t_chain");
        ASSERT_TRUE(root) << root.error();
        auto mid = root->map<Caching::uncached>();
        ASSERT_TRUE(mid) << mid.error();
        auto last = mid->map<Caching::uncached>();
        ASSERT_TRUE(last) << last.error();
        leaf.emplace(*last);
    }
    EXPECT_EQ(cmm_blocks_labelled("t_chain"), 1U);
    std::ranges::fill(leaf->bytes(), std::byte{0x55});
    leaf.reset();
    EXPECT_EQ(cmm_blocks_labelled("t_chain"), 0U);
}

TEST(CmmStandalone, BufferKeepsSysAliveAfterEveryHandleIsDropped) {
    std::optional<UncachedBuffer> buf;
    {
        const auto sys = Sys::acquire();
        ASSERT_TRUE(sys) << sys.error();
        auto allocated = UncachedBuffer::allocate(*sys, kMiB, "t_sys_owner");
        ASSERT_TRUE(allocated) << allocated.error();
        buf.emplace(*allocated);
    }
    // No Sys handle is left in user code; the buffer's own keeps SYS up.
    std::ranges::fill(buf->bytes(), std::byte{0x66});
    EXPECT_TRUE(all_equal(std::as_const(*buf).bytes(), std::byte{0x66}));
    EXPECT_EQ(cmm_blocks_labelled("t_sys_owner"), 1U);
    buf.reset();
    EXPECT_EQ(cmm_blocks_labelled("t_sys_owner"), 0U);
}

TEST_F(Cmm, RepeatedAllocationDoesNotLeak) {
    for (int i = 0; i < 200; ++i) {
        auto buf = CachedBuffer::allocate(*sys_, 256U << 10U, "t_churn");
        ASSERT_TRUE(buf) << "iteration " << i << ": " << buf.error();
        auto view = buf->map<Caching::uncached>();
        ASSERT_TRUE(view) << "iteration " << i << ": " << view.error();
    }
    EXPECT_EQ(cmm_blocks_labelled("t_churn"), 0U);
}

} // namespace
