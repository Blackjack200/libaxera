#include <axera/dma/dma.hpp>
#include <axera/sys/cmm.hpp>
#include <axera/sys/sys.hpp>
#include <axera/sys/timeout.hpp>

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <random>
#include <span>
#include <string>
#include <vector>

#include <gtest/gtest.h>

namespace {

using axera::CachedBuffer;
using axera::Caching;
using axera::CmmBuffer;
using axera::Sys;
using axera::Timeout;
using axera::UncachedBuffer;
namespace dma = axera::dma;

constexpr std::byte kGuard{0xAA};

class Dma : public ::testing::Test {
protected:
    void SetUp() override {
        auto sys = Sys::acquire();
        ASSERT_TRUE(sys) << sys.error();
        sys_.emplace(*sys);
    }

    template <Caching C = Caching::uncached>
    CmmBuffer<C> buffer(std::uint32_t size, std::byte fill = kGuard) {
        auto b = CmmBuffer<C>::allocate(*sys_, size, "am_dma");
        EXPECT_TRUE(b) << b.error();
        std::ranges::fill(b->bytes(), fill);
        return *b;
    }

    /// Bytes 0..n-1 of a fixed pseudo-random sequence.
    static void randomize(std::span<std::byte> bytes, std::uint32_t seed) {
        std::mt19937 rng{seed};
        for (std::byte& b : bytes) {
            b = static_cast<std::byte>(rng() & 0xFFU);
        }
    }

    static dma::Region region(const UncachedBuffer& b, std::size_t offset, std::size_t length) {
        auto r = dma::Region::of(b).slice(offset, length);
        EXPECT_TRUE(r);
        return *r;
    }

    static void finish(const std::expected<dma::Job, std::string>& job) {
        ASSERT_TRUE(job) << job.error();
        const auto done = job->wait(*Timeout::after(std::chrono::seconds{5}));
        ASSERT_TRUE(done) << done.error();
        ASSERT_EQ(*done, dma::Progress::finished) << "DMA batch did not finish within 5 s";
    }

    static std::uint32_t u32_at(std::span<const std::byte> bytes, std::size_t offset) {
        std::array<std::byte, 4> raw{};
        std::ranges::copy(bytes.subspan(offset, 4), raw.begin());
        return std::bit_cast<std::uint32_t>(raw);
    }

    /// CPU reference of a box copy.
    static void box_reference(std::span<const std::byte> src, std::span<std::byte> dst, const dma::Extent& e,
                              const dma::Pitch& sp, const dma::Pitch& dp) {
        for (std::uint32_t b = 0; b < e.blocks(); ++b) {
            for (std::uint32_t p = 0; p < e.planes(); ++p) {
                for (std::uint32_t r = 0; r < e.rows(); ++r) {
                    const std::size_t so = std::size_t{b} * sp.block + std::size_t{p} * sp.plane + std::size_t{r} * sp.row;
                    const std::size_t d0 = std::size_t{b} * dp.block + std::size_t{p} * dp.plane + std::size_t{r} * dp.row;
                    std::ranges::copy(src.subspan(so, e.width()), dst.subspan(d0).begin());
                }
            }
        }
    }

    std::optional<Sys> sys_;
};

// --- Descriptions (no transfer) ---------------------------------------------------------

TEST_F(Dma, ExtentRejectsZeroAndOversizedCounts) {
    EXPECT_FALSE(dma::Extent::of(0, 1));
    EXPECT_FALSE(dma::Extent::of(1, 0));
    EXPECT_FALSE(dma::Extent::of(1, 1, 0));
    EXPECT_FALSE(dma::Extent::of(1, 1, 1, 0));
    EXPECT_FALSE(dma::Extent::of(1, dma::Extent::max_count + 1));
    ASSERT_TRUE(dma::Extent::of(8, dma::Extent::max_count, 2, 3));
    EXPECT_EQ(dma::Extent::of(8, 4, 2, 3)->bytes(), 192U);
}

TEST_F(Dma, BoxCopyRejectsOverlapAndOverflow) {
    UncachedBuffer src = buffer(4096);
    UncachedBuffer dst = buffer(4096);
    const auto e             = *dma::Extent::of(8, 3);
    // Rows closer than their width.
    EXPECT_FALSE(dma::BoxCopy::of(e, dma::Region::of(src), {4}, dma::Region::of(dst), {8}));
    EXPECT_FALSE(dma::BoxCopy::of(e, dma::Region::of(src), {8}, dma::Region::of(dst), {7}));
    // Planes closer than the rows they contain.
    const auto e3 = *dma::Extent::of(8, 3, 2);
    EXPECT_FALSE(dma::BoxCopy::of(e3, dma::Region::of(src), {16, 32}, dma::Region::of(dst), {8, 24}));
    EXPECT_TRUE(dma::BoxCopy::of(e3, dma::Region::of(src), {16, 40}, dma::Region::of(dst), {8, 24}));
    // Box running past the region: 3 rows of 8 at pitch 16 end at byte 40.
    EXPECT_TRUE(dma::BoxCopy::of(e, region(src, 0, 40), {16}, dma::Region::of(dst), {8}));
    EXPECT_FALSE(dma::BoxCopy::of(e, region(src, 0, 39), {16}, dma::Region::of(dst), {8}));
}

TEST_F(Dma, BoxCopyDropsDimensionsOfOne) {
    UncachedBuffer src = buffer(4096);
    UncachedBuffer dst = buffer(4096);
    const auto s             = dma::Region::of(src);
    const auto d             = dma::Region::of(dst);
    // Unused pitches may be anything.
    EXPECT_EQ(dma::BoxCopy::of(*dma::Extent::of(8, 1, 1, 1), s, {0}, d, {0})->dimensions(), 0U);
    EXPECT_EQ(dma::BoxCopy::of(*dma::Extent::of(8, 3), s, {16}, d, {8})->dimensions(), 1U);
    EXPECT_EQ(dma::BoxCopy::of(*dma::Extent::of(8, 1, 3), s, {0, 16}, d, {0, 8})->dimensions(), 1U);
    EXPECT_EQ(dma::BoxCopy::of(*dma::Extent::of(8, 2, 1, 2), s, {16, 0, 64}, d, {8, 0, 16})->dimensions(), 2U);
    EXPECT_EQ(dma::BoxCopy::of(*dma::Extent::of(8, 2, 2, 2), s, {16, 64, 256}, d, {8, 16, 32})->dimensions(), 3U);
}

TEST_F(Dma, XorValidatesSourcesAndSize) {
    UncachedBuffer mem = buffer(64 * 1024);
    std::vector<dma::Region> sources;
    for (std::size_t i = 0; i < 17; ++i) {
        sources.push_back(region(mem, i * 1024, 1024));
    }
    const dma::Region dst = region(mem, 17 * 1024, 1024);
    EXPECT_FALSE(dma::Xor::of(dst, std::span{sources}.first(1)));
    EXPECT_TRUE(dma::Xor::of(dst, std::span{sources}.first(2)));
    EXPECT_TRUE(dma::Xor::of(dst, std::span{sources}.first(16)));
    EXPECT_FALSE(dma::Xor::of(dst, std::span{sources}.first(17)));
    EXPECT_FALSE(dma::Xor::of(region(mem, 17 * 1024, 12), std::span{sources}.first(2)));   // not whole 8-byte words
    EXPECT_FALSE(dma::Xor::of(region(mem, 17 * 1024, 2048), std::span{sources}.first(2))); // sources too small
}

TEST_F(Dma, CopyRejectsSmallerDestination) {
    UncachedBuffer mem = buffer(4096);
    EXPECT_FALSE(dma::Copy::of(region(mem, 0, 64), region(mem, 1024, 63)));
    EXPECT_TRUE(dma::Copy::of(region(mem, 0, 64), region(mem, 1024, 64)));
}

// --- Blocking transfers -----------------------------------------------------------------

TEST_F(Dma, CopyIsByteExactAtAnyAlignment) {
    UncachedBuffer src = buffer(8192);
    randomize(src.bytes(), 1);
    for (const auto [dst_off, src_off, n] : {std::array<std::size_t, 3>{5, 3, 11}, {1, 2, 1}, {7, 0, 3}, {3, 5, 4097}}) {
        UncachedBuffer dst = buffer(8192);
        ASSERT_TRUE(dma::copy(*dma::Copy::of(region(src, src_off, n), region(dst, dst_off, n))));
        const auto out = std::span<const std::byte>{dst.bytes()};
        EXPECT_TRUE(std::ranges::equal(out.subspan(dst_off, n), src.bytes().subspan(src_off, n)))
            << "dst+" << dst_off << " <- src+" << src_off << " x" << n;
        EXPECT_TRUE(std::ranges::all_of(out.first(dst_off), [](std::byte b) { return b == kGuard; }));
        EXPECT_TRUE(std::ranges::all_of(out.subspan(dst_off + n), [](std::byte b) { return b == kGuard; }));
    }
}

TEST_F(Dma, CopyOneMebibyte) {
    UncachedBuffer src = buffer(1U << 20);
    UncachedBuffer dst = buffer(1U << 20, std::byte{0});
    randomize(src.bytes(), 2);
    ASSERT_TRUE(dma::copy(*dma::Copy::of(dma::Region::of(src), dma::Region::of(dst))));
    EXPECT_TRUE(std::ranges::equal(dst.bytes(), src.bytes()));
}

TEST_F(Dma, FillWritesExactlyTheRegion) {
    UncachedBuffer mem = buffer(8192);
    for (const auto [off, n] : {std::array<std::size_t, 2>{0, 16}, {8, 4096}}) {
        std::ranges::fill(mem.bytes(), kGuard);
        const auto ok = dma::fill(region(mem, off, n), 0x5C);
        ASSERT_TRUE(ok) << ok.error();
        const auto out = std::span<const std::byte>{mem.bytes()};
        EXPECT_TRUE(std::ranges::all_of(out.subspan(off, n), [](std::byte b) { return b == std::byte{0x5C}; }));
        EXPECT_TRUE(std::ranges::all_of(out.first(off), [](std::byte b) { return b == kGuard; }));
        EXPECT_TRUE(std::ranges::all_of(out.subspan(off + n), [](std::byte b) { return b == kGuard; }));
    }
}

TEST_F(Dma, FillRejectsPartialWords) {
    UncachedBuffer mem = buffer(64);
    EXPECT_FALSE(dma::fill(region(mem, 0, 12), 0x5C));
    EXPECT_TRUE(std::ranges::all_of(mem.bytes(), [](std::byte b) { return b == kGuard; }));
}

TEST_F(Dma, ChecksumIsTheSumOfLittleEndianWords) {
    UncachedBuffer mem = buffer(1U << 16);
    randomize(mem.bytes(), 3);
    for (const auto [off, n] : {std::array<std::size_t, 2>{0, 8}, {0, 64}, {4, 16}, {0, 4096}, {0, 1U << 16}}) {
        std::uint32_t expect = 0;
        for (std::size_t i = 0; i < n; i += 4) {
            expect += u32_at(mem.bytes(), off + i);
        }
        const auto sum = dma::checksum(region(mem, off, n));
        ASSERT_TRUE(sum) << sum.error();
        EXPECT_EQ(*sum, expect) << "offset " << off << " size " << n;
    }
    EXPECT_FALSE(dma::checksum(region(mem, 0, 12)));
    EXPECT_FALSE(dma::checksum(region(mem, 2, 16)));
}

struct BoxCase {
    std::uint32_t width, rows, planes, blocks;
    dma::Pitch src, dst;
};

// Shapes of the kinds measured to complete on AX650 (every dimension > 1 or
// dropped, pitch >= span).
constexpr std::array kBoxes{
    BoxCase{8, 3, 1, 1, {16}, {12}},
    BoxCase{8, 4, 1, 1, {11}, {8}},
    BoxCase{6, 2, 3, 1, {16, 64}, {10, 40}},
    BoxCase{5, 2, 2, 2, {16, 64, 256}, {8, 24, 64}},
    BoxCase{8, 1, 3, 1, {0, 16}, {0, 12}},       // dropped rows: issued as 2-D over planes
    BoxCase{8, 2, 1, 3, {16, 0, 64}, {8, 0, 24}}, // dropped planes: issued as 3-D
    BoxCase{24, 1, 1, 1, {0}, {0}},             // issued as a 1-D run
};

TEST_F(Dma, BoxCopiesMatchTheCpu) {
    UncachedBuffer src = buffer(4096);
    randomize(src.bytes(), 4);
    for (const BoxCase& c : kBoxes) {
        UncachedBuffer dst = buffer(4096);
        std::vector<std::byte> expect(4096, kGuard);
        const auto e   = *dma::Extent::of(c.width, c.rows, c.planes, c.blocks);
        const auto box = dma::BoxCopy::of(e, dma::Region::of(src), c.src, dma::Region::of(dst), c.dst);
        ASSERT_TRUE(box);
        box_reference(src.bytes(), expect, e, c.src, c.dst);
        const auto ok = dma::copy(*box);
        ASSERT_TRUE(ok) << ok.error();
        EXPECT_TRUE(std::ranges::equal(dst.bytes(), expect))
            << c.width << "x" << c.rows << "x" << c.planes << "x" << c.blocks;
    }
}

TEST_F(Dma, CachedMemoryNeedsNoManualMaintenance) {
    CachedBuffer src = buffer<Caching::cached>(1U << 16);
    CachedBuffer dst = buffer<Caching::cached>(1U << 16, std::byte{0}); // dirty lines over dst
    randomize(src.bytes(), 5);                                                 // dirty lines over src
    // Pull dst into the cache so a missing invalidate would show stale zeros.
    EXPECT_TRUE(std::ranges::all_of(dst.bytes(), [](std::byte b) { return b == std::byte{0}; }));
    ASSERT_TRUE(dma::copy(*dma::Copy::of(dma::Region::of(src), dma::Region::of(dst))));
    EXPECT_TRUE(std::ranges::equal(dst.bytes(), src.bytes()));
}

// --- DMADIM channel ---------------------------------------------------------------------

TEST_F(Dma, DimChannelCopiesABatch) {
    const auto channel = dma::DimChannel::open();
    ASSERT_TRUE(channel) << channel.error();
    UncachedBuffer src = buffer(64 * 64);
    UncachedBuffer dst = buffer(64 * 64);
    randomize(src.bytes(), 6);
    std::vector<dma::Copy> copies;
    for (std::size_t i = 0; i < 64; ++i) {
        // Scatter: block i goes to slot 63 - i.
        copies.push_back(*dma::Copy::of(region(src, i * 64, 64), region(dst, (63 - i) * 64, 64)));
    }
    finish(channel->submit(copies));
    for (std::size_t i = 0; i < 64; ++i) {
        EXPECT_TRUE(std::ranges::equal(dst.bytes().subspan((63 - i) * 64, 64), src.bytes().subspan(i * 64, 64)))
            << "block " << i;
    }
}

TEST_F(Dma, DimChannelSwapsBytes) {
    const auto channel = dma::DimChannel::open();
    ASSERT_TRUE(channel) << channel.error();
    UncachedBuffer src = buffer(64);
    for (std::size_t i = 0; i < 64; ++i) {
        src.bytes()[i] = static_cast<std::byte>(i);
    }
    for (const auto [swap, word] : {std::pair{dma::Swap::bytes_in_u32, 4U}, std::pair{dma::Swap::bytes_in_u16, 2U}}) {
        UncachedBuffer dst = buffer(64);
        const std::array copies{*dma::Copy::of(region(src, 0, 32), region(dst, 0, 32))};
        finish(channel->submit(copies, swap));
        for (std::size_t i = 0; i < 32; ++i) {
            const std::size_t from = (i / word) * word + (word - 1 - i % word);
            EXPECT_EQ(dst.bytes()[i], static_cast<std::byte>(from)) << "word " << word << " byte " << i;
        }
        EXPECT_EQ(dst.bytes()[32], kGuard);
    }
    // A run that is not whole words never reaches the engine.
    UncachedBuffer dst = buffer(64);
    const std::array odd{*dma::Copy::of(region(src, 0, 30), region(dst, 0, 30))};
    EXPECT_FALSE(channel->submit(odd, dma::Swap::bytes_in_u32));
}

TEST_F(Dma, DimChannelFillsWithA64BitPattern) {
    const auto channel = dma::DimChannel::open();
    ASSERT_TRUE(channel) << channel.error();
    UncachedBuffer mem = buffer(64);
    const std::array fills{dma::Fill64{region(mem, 0, 40), 0x1122334455667788ULL}};
    finish(channel->submit(fills));
    constexpr std::array<std::uint8_t, 8> le{0x88, 0x77, 0x66, 0x55, 0x44, 0x33, 0x22, 0x11};
    for (std::size_t i = 0; i < 64; ++i) {
        EXPECT_EQ(mem.bytes()[i], i < 40 ? static_cast<std::byte>(std::span{le}[i % 8]) : kGuard) << i;
    }
}

TEST_F(Dma, DimChannelMixesBoxDimensionalities) {
    const auto channel = dma::DimChannel::open();
    ASSERT_TRUE(channel) << channel.error();
    UncachedBuffer src = buffer(4096);
    randomize(src.bytes(), 7);
    std::vector<UncachedBuffer> dsts;
    std::vector<dma::BoxCopy> boxes;
    std::vector<std::vector<std::byte>> expect;
    for (const BoxCase& c : kBoxes) {
        dsts.push_back(buffer(4096));
        const auto e = *dma::Extent::of(c.width, c.rows, c.planes, c.blocks);
        boxes.push_back(*dma::BoxCopy::of(e, dma::Region::of(src), c.src, dma::Region::of(dsts.back()), c.dst));
        expect.emplace_back(4096, kGuard);
        box_reference(src.bytes(), expect.back(), e, c.src, c.dst);
    }
    finish(channel->submit(boxes));
    for (std::size_t i = 0; i < boxes.size(); ++i) {
        EXPECT_TRUE(std::ranges::equal(dsts[i].bytes(), expect[i])) << "box " << i;
    }
}

TEST_F(Dma, DimChannelSwapsBytesInBoxesOfEveryDimensionality) {
    // Widths are whole words; every other shape rule as in kBoxes.
    constexpr std::array cases{
        BoxCase{8, 3, 1, 1, {16}, {12}},                 // 2-D
        BoxCase{8, 2, 3, 1, {16, 64}, {12, 40}},         // 3-D
        BoxCase{8, 2, 2, 2, {16, 64, 256}, {8, 24, 64}}, // 4-D
        BoxCase{12, 1, 3, 1, {0, 16}, {0, 12}},          // rows dropped: 2-D over planes
    };
    const auto channel = dma::DimChannel::open();
    ASSERT_TRUE(channel) << channel.error();
    UncachedBuffer src = buffer(4096);
    randomize(src.bytes(), 12);
    for (const auto [swap, word] : {std::pair{dma::Swap::bytes_in_u32, 4U}, std::pair{dma::Swap::bytes_in_u16, 2U}}) {
        for (const BoxCase& c : cases) {
            UncachedBuffer dst = buffer(4096);
            const auto e       = *dma::Extent::of(c.width, c.rows, c.planes, c.blocks);
            const std::array boxes{*dma::BoxCopy::of(e, dma::Region::of(src), c.src, dma::Region::of(dst), c.dst)};
            // Reference: the plain box copy with every word of every row reversed.
            std::vector<std::byte> swapped_src(src.bytes().begin(), src.bytes().end());
            for (std::uint32_t b = 0; b < e.blocks(); ++b) {
                for (std::uint32_t p = 0; p < e.planes(); ++p) {
                    for (std::uint32_t r = 0; r < e.rows(); ++r) {
                        const std::size_t row = std::size_t{b} * c.src.block + std::size_t{p} * c.src.plane
                                                + std::size_t{r} * c.src.row;
                        for (std::size_t w = 0; w < e.width(); w += word) {
                            std::ranges::reverse(std::span{swapped_src}.subspan(row + w, word));
                        }
                    }
                }
            }
            std::vector<std::byte> expect(4096, kGuard);
            box_reference(swapped_src, expect, e, c.src, c.dst);
            finish(channel->submit(boxes, swap));
            EXPECT_TRUE(std::ranges::equal(dst.bytes(), expect))
                << word << "-byte swap, " << c.width << "x" << c.rows << "x" << c.planes << "x" << c.blocks;
        }
    }
    // Rows that are not whole words never reach the engine.
    UncachedBuffer dst = buffer(4096);
    const std::array ragged{
        *dma::BoxCopy::of(*dma::Extent::of(6, 2), dma::Region::of(src), {16}, dma::Region::of(dst), {8})};
    EXPECT_FALSE(channel->submit(ragged, dma::Swap::bytes_in_u32));
}

TEST_F(Dma, DimChannelTakesLargeBatches) {
    const auto channel = dma::DimChannel::open();
    ASSERT_TRUE(channel) << channel.error();
    for (const std::size_t count : {std::size_t{128}, std::size_t{256}, std::size_t{1024}}) {
        UncachedBuffer src = buffer(static_cast<std::uint32_t>(count * 16));
        UncachedBuffer dst = buffer(static_cast<std::uint32_t>(count * 16));
        randomize(src.bytes(), static_cast<std::uint32_t>(count));
        std::vector<dma::Copy> copies;
        for (std::size_t i = 0; i < count; ++i) {
            // Reverse the order of 16-byte slots.
            copies.push_back(*dma::Copy::of(region(src, i * 16, 16), region(dst, (count - 1 - i) * 16, 16)));
        }
        finish(channel->submit(copies));
        for (std::size_t i = 0; i < count; ++i) {
            ASSERT_TRUE(std::ranges::equal(dst.bytes().subspan((count - 1 - i) * 16, 16), src.bytes().subspan(i * 16, 16)))
                << count << " descriptors, slot " << i;
        }
    }
}

TEST_F(Dma, DimChannelTakesALargeBatchOfBoxes) {
    const auto channel = dma::DimChannel::open();
    ASSERT_TRUE(channel) << channel.error();
    constexpr std::size_t count = 200;
    UncachedBuffer src          = buffer(count * 64);
    UncachedBuffer dst          = buffer(count * 64);
    randomize(src.bytes(), 21);
    // Each box: 4 rows of 8 bytes out of a 16-byte-pitch 64-byte cell, packed densely.
    std::vector<dma::BoxCopy> boxes;
    for (std::size_t i = 0; i < count; ++i) {
        boxes.push_back(*dma::BoxCopy::of(*dma::Extent::of(8, 4), region(src, i * 64, 64), {16},
                                          region(dst, i * 32, 32), {8}));
    }
    finish(channel->submit(boxes));
    for (std::size_t i = 0; i < count; ++i) {
        for (std::size_t r = 0; r < 4; ++r) {
            ASSERT_TRUE(std::ranges::equal(dst.bytes().subspan((i * 32) + (r * 8), 8),
                                           src.bytes().subspan((i * 64) + (r * 16), 8)))
                << "box " << i << " row " << r;
        }
    }
    EXPECT_TRUE(std::ranges::all_of(dst.bytes().subspan(count * 32), [](std::byte b) { return b == kGuard; }));
}

TEST_F(Dma, XorChannelTakesLargeBatches) {
    const auto channel = dma::XorChannel::open();
    ASSERT_TRUE(channel) << channel.error();
    constexpr std::size_t count = 256;
    UncachedBuffer mem          = buffer(count * 8, std::byte{0});
    std::vector<dma::Fill32> fills;
    for (std::size_t i = 0; i < count; ++i) {
        fills.push_back({region(mem, i * 8, 8), static_cast<std::uint32_t>(i) * 0x01010101U});
    }
    finish(channel->submit(fills));
    for (std::size_t i = 0; i < count; ++i) {
        ASSERT_EQ(u32_at(mem.bytes(), i * 8), static_cast<std::uint32_t>(i) * 0x01010101U) << i;
        ASSERT_EQ(u32_at(mem.bytes(), (i * 8) + 4), static_cast<std::uint32_t>(i) * 0x01010101U) << i;
    }
}

TEST_F(Dma, EmptyBatchIsRejected) {
    const auto dim = dma::DimChannel::open();
    ASSERT_TRUE(dim) << dim.error();
    EXPECT_FALSE(dim->submit(std::span<const dma::Copy>{}));
    const auto xor_channel = dma::XorChannel::open();
    ASSERT_TRUE(xor_channel) << xor_channel.error();
    EXPECT_FALSE(xor_channel->submit(std::span<const dma::Xor>{}));
}

// --- DMAXOR channel ---------------------------------------------------------------------

TEST_F(Dma, XorFillIsByteGranular) {
    const auto channel = dma::XorChannel::open();
    ASSERT_TRUE(channel) << channel.error();
    UncachedBuffer mem = buffer(1U << 16);
    const std::array small{dma::Fill32{region(mem, 1, 7), 0xA1B2C3D4}};
    finish(channel->submit(small));
    constexpr std::array<std::uint8_t, 4> le{0xD4, 0xC3, 0xB2, 0xA1};
    for (std::size_t i = 0; i < 16; ++i) {
        EXPECT_EQ(mem.bytes()[i], i >= 1 && i < 8 ? static_cast<std::byte>(std::span{le}[(i - 1) % 4]) : kGuard) << i;
    }
    const std::array whole{dma::Fill32{dma::Region::of(mem), 0x01020304}};
    finish(channel->submit(whole));
    for (std::size_t i = 0; i < mem.size(); ++i) {
        ASSERT_EQ(mem.bytes()[i], static_cast<std::byte>(4 - i % 4)) << i;
    }
}

TEST_F(Dma, XorMatchesTheCpu) {
    const auto channel = dma::XorChannel::open();
    ASSERT_TRUE(channel) << channel.error();
    UncachedBuffer mem = buffer(17 * 4096);
    randomize(mem.bytes(), 8);
    std::vector<dma::Region> sources;
    for (std::size_t i = 0; i < 16; ++i) {
        sources.push_back(region(mem, i * 4096, 4096));
    }
    for (const std::size_t count : {2U, 3U, 16U}) {
        for (const auto [dst_off, n] : {std::array<std::size_t, 2>{0, 4096}, {1, 4088}, {0, 8}}) {
            UncachedBuffer out = buffer(8192);
            const std::array xors{*dma::Xor::of(region(out, dst_off, n), std::span{sources}.first(count))};
            finish(channel->submit(xors));
            for (std::size_t i = 0; i < n; ++i) {
                std::byte expect{0};
                for (std::size_t k = 0; k < count; ++k) {
                    expect ^= mem.bytes()[k * 4096 + i];
                }
                ASSERT_EQ(out.bytes()[dst_off + i], expect) << count << " sources, byte " << i;
            }
            EXPECT_EQ(out.bytes()[dst_off + n], kGuard);
            if (dst_off > 0) {
                EXPECT_EQ(out.bytes()[dst_off - 1], kGuard);
            }
        }
    }
}

TEST_F(Dma, XorOnCachedMemory) {
    const auto channel = dma::XorChannel::open();
    ASSERT_TRUE(channel) << channel.error();
    CachedBuffer a   = buffer<Caching::cached>(4096);
    CachedBuffer b   = buffer<Caching::cached>(4096);
    CachedBuffer out = buffer<Caching::cached>(4096, std::byte{0});
    randomize(a.bytes(), 9);
    randomize(b.bytes(), 10);
    EXPECT_EQ(out.bytes()[0], std::byte{0}); // cache it
    const std::array sources{dma::Region::of(a), dma::Region::of(b)};
    const std::array xors{*dma::Xor::of(dma::Region::of(out), sources)};
    finish(channel->submit(xors));
    for (std::size_t i = 0; i < 4096; ++i) {
        ASSERT_EQ(out.bytes()[i], a.bytes()[i] ^ b.bytes()[i]) << i;
    }
}

TEST_F(Dma, ManyJobsInFlightOnOneChannel) {
    const auto channel = dma::XorChannel::open();
    ASSERT_TRUE(channel) << channel.error();
    UncachedBuffer mem = buffer(8 * 4096);
    std::vector<dma::Job> jobs;
    for (std::uint32_t i = 0; i < 8; ++i) {
        const std::array fills{dma::Fill32{region(mem, i * 4096, 4096), 0x01010101U * i}};
        auto job = channel->submit(fills);
        ASSERT_TRUE(job) << job.error();
        jobs.push_back(*job);
    }
    for (const dma::Job& job : jobs) {
        const auto done = job.wait(Timeout::forever());
        ASSERT_TRUE(done) << done.error();
        EXPECT_EQ(*done, dma::Progress::finished);
        // Waiting again on a finished job is just a check.
        EXPECT_EQ(*job.poll(), dma::Progress::finished);
    }
    for (std::size_t i = 0; i < mem.size(); ++i) {
        ASSERT_EQ(mem.bytes()[i], static_cast<std::byte>(i / 4096)) << i;
    }
}

TEST_F(Dma, DroppedJobAndChannelStillComplete) {
    UncachedBuffer mem = buffer(32U << 20, std::byte{0});
    {
        const auto channel = dma::XorChannel::open();
        ASSERT_TRUE(channel) << channel.error();
        const std::array fills{dma::Fill32{dma::Region::of(mem), 0x5A5A5A5A}};
        ASSERT_TRUE(channel->submit(fills)); // job dropped at once
    } // last owner: blocks until the fill is done, then closes
    for (std::size_t i = 0; i < mem.size(); i += 4096) {
        ASSERT_EQ(mem.bytes()[i], std::byte{0x5A}) << i;
    }
    EXPECT_EQ(mem.bytes()[mem.size() - 1], std::byte{0x5A});
}

TEST_F(Dma, BigFillIsObservedRunningThenFinished) {
    const auto channel = dma::XorChannel::open();
    ASSERT_TRUE(channel) << channel.error();
    UncachedBuffer mem = buffer(32U << 20, std::byte{0});
    const std::array fills{dma::Fill32{dma::Region::of(mem), 0x11223344}};
    const auto job = channel->submit(fills);
    ASSERT_TRUE(job) << job.error();
    const auto early = job->poll();
    ASSERT_TRUE(early) << early.error();
    const auto done = job->wait(*Timeout::after(std::chrono::seconds{5}));
    ASSERT_TRUE(done) << done.error();
    EXPECT_EQ(*done, dma::Progress::finished);
    EXPECT_EQ(u32_at(mem.bytes(), mem.size() - 4), 0x11223344U);
}

} // namespace
