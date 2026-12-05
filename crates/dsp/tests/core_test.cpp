#include <axera/dsp/core.hpp>
#include <axera/dsp/status.hpp>
#include <axera/sys/cmm.hpp>
#include <axera/sys/sys.hpp>

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <optional>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

namespace {

using axera::PhysAddr;
using axera::Sys;
using axera::UncachedBuffer;
namespace dsp = axera::dsp;

const std::filesystem::path kSram  = "/opt/data/dsp/sram.bin";
const std::filesystem::path kItcm  = "/opt/data/dsp/itcm.bin";
const std::filesystem::path kNoisy = "/opt/data/dsp/noisyImage_YUV_512x512_8b.yuv";

constexpr std::uint32_t kSide = 512;

bool firmware_present() { return std::filesystem::exists(kSram) && std::filesystem::exists(kItcm); }

dsp::Firmware firmware() { return dsp::Firmware::standard(kSram, kItcm); }

std::uint8_t at(const UncachedBuffer& b, std::size_t i) { return std::to_integer<std::uint8_t>(b.bytes()[i]); }

/// `AX_DSP_CMD_TEST_GAUSSIBLUR` of the firmware: 512x512 bytes `src` -> `dst`.
dsp::Message gaussian(const UncachedBuffer& src, const UncachedBuffer& dst) {
    const auto s = dsp::address_words(src.phys());
    const auto d = dsp::address_words(dst.phys());
    return {.command = dsp::Command::test_gaussian_blur, .body = {s[0], s[1], d[0], d[1], kSide * kSide, 0}};
}

class Core : public ::testing::Test {
protected:
    void SetUp() override {
        if (!firmware_present()) {
            GTEST_SKIP() << "no DSP firmware at " << kSram << " / " << kItcm;
        }
        auto sys = Sys::acquire();
        ASSERT_TRUE(sys) << sys.error();
        sys_.emplace(*sys);
    }

    UncachedBuffer buffer(std::uint32_t size) {
        auto b = UncachedBuffer::allocate(*sys_, size, "dm_dsp_core_test");
        EXPECT_TRUE(b) << b.error();
        std::ranges::fill(b->bytes(), std::byte{0});
        return *b;
    }

    dsp::Core boot(dsp::CoreId id = dsp::CoreId::dsp0) {
        auto core = dsp::Core::boot(*sys_, id, firmware());
        EXPECT_TRUE(core) << core.error();
        return *core;
    }

    /// The vendor's test image, or nullopt when the board lacks it.
    std::optional<UncachedBuffer> noisy_image() {
        std::ifstream in{kNoisy, std::ios::binary};
        if (!in) {
            return std::nullopt;
        }
        UncachedBuffer b = buffer(kSide * kSide);
        std::vector<char> raw(kSide * kSide);
        in.read(raw.data(), static_cast<std::streamsize>(raw.size()));
        if (in.gcount() != static_cast<std::streamsize>(raw.size())) {
            return std::nullopt;
        }
        std::ranges::transform(raw, b.bytes().begin(), [](char c) { return std::bit_cast<std::byte>(c); });
        return b;
    }

    /// Check a blur of `src` in `dst`: the vendor's checksum, and bit-exact
    /// equality with a 5x5 binomial filter away from the border.
    static void expect_blurred(const UncachedBuffer& src, const UncachedBuffer& dst) {
        std::int32_t sum = 0;
        for (std::size_t w = 0; w < kSide * kSide / 4; ++w) {
            std::array<std::byte, 4> word{};
            std::ranges::copy(dst.bytes().subspan(4 * w, 4), word.begin());
            sum = static_cast<std::int32_t>(static_cast<std::uint32_t>(sum) + std::bit_cast<std::uint32_t>(word));
        }
        EXPECT_EQ(static_cast<std::uint32_t>(sum), 0xbf1920d6U) << "vendor checksum (sample_dsp_gaussi.c)";

        constexpr std::array<int, 5> w{1, 4, 6, 4, 1};
        int mismatches = 0;
        for (std::uint32_t y = 2; y < kSide - 2; ++y) {
            for (std::uint32_t x = 2; x < kSide - 2; ++x) {
                int acc = 0;
                for (int i = -2; i <= 2; ++i) {
                    for (int j = -2; j <= 2; ++j) {
                        acc += w.at(static_cast<std::size_t>(i + 2)) * w.at(static_cast<std::size_t>(j + 2)) *
                               at(src, (y + static_cast<std::uint32_t>(i)) * kSide + x + static_cast<std::uint32_t>(j));
                    }
                }
                if ((acc + 128) / 256 != at(dst, std::size_t{y} * kSide + x)) {
                    ++mismatches;
                }
            }
        }
        EXPECT_EQ(mismatches, 0) << "differs from a rounded 5x5 binomial filter";
    }

    std::optional<Sys> sys_;
};

TEST(Firmware, RejectsEmptyAndRepeatedRegions) {
    EXPECT_FALSE(dsp::Firmware::of({}));
    EXPECT_FALSE(dsp::Firmware::of({{dsp::Region::sram, "a"}, {dsp::Region::sram, "b"}}));
    EXPECT_FALSE(dsp::Firmware::of({{static_cast<dsp::Region>(255), "a"}}));
    EXPECT_FALSE(dsp::Firmware::of({{dsp::Region::sram, ""}}));
    const auto fw = dsp::Firmware::of({{dsp::Region::itcm, "i"}, {dsp::Region::dtcm, "d"}, {dsp::Region::sram, "s"}});
    ASSERT_TRUE(fw);
    EXPECT_EQ(fw->segments().size(), 3U);
}

TEST(Firmware, StandardIsSramThenItcm) {
    const dsp::Firmware fw = dsp::Firmware::standard("s.bin", "i.bin");
    ASSERT_EQ(fw.segments().size(), 2U);
    EXPECT_EQ(fw.segments()[0], (dsp::FirmwareSegment{dsp::Region::sram, "s.bin"}));
    EXPECT_EQ(fw.segments()[1], (dsp::FirmwareSegment{dsp::Region::itcm, "i.bin"}));
}

TEST(Message, AddressWordsAreLowThenHigh) {
    EXPECT_EQ(dsp::address_words(PhysAddr{0x1'2345'6789ULL}), (std::array<std::uint32_t, 2>{0x2345'6789U, 0x1U}));
    EXPECT_EQ(std::to_underlying(dsp::user_command(7)), 0x1007U);
}

TEST(Status, NamesDspAndCvCodes) {
    EXPECT_EQ(dsp::describe_dsp_status(static_cast<std::int32_t>(0x80040009U)), "AX_DSP_BUSY (0x80040009)");
    EXPECT_EQ(dsp::describe_cv_status(-996), "AX_DSP_CV_ERR_QUERY (-996)");
    EXPECT_EQ(dsp::describe_cv_status(-1), "DSP CV status -1");
    EXPECT_TRUE(dsp::check_dsp("x", 0));
    EXPECT_FALSE(dsp::check_cv("x", -1000));
}

TEST_F(Core, MissingFirmwareFileFailsCleanly) {
    const auto bad = dsp::Firmware::of({{dsp::Region::sram, "/nonexistent/sram.bin"}, {dsp::Region::itcm, kItcm}});
    ASSERT_TRUE(bad);
    const auto core = dsp::Core::boot(*sys_, dsp::CoreId::dsp0, *bad);
    ASSERT_FALSE(core);
    EXPECT_NE(core.error().find("/nonexistent/sram.bin"), std::string::npos) << core.error();

    // The failed boot powered the core off again: a proper boot works.
    const dsp::Core good = boot();
    const auto job = good.submit({.command = dsp::Command::test_copy}, dsp::Priority::p1);
    ASSERT_TRUE(job && *job);
    const auto reply = (*job)->wait();
    ASSERT_TRUE(reply) << reply.error();
    EXPECT_EQ(reply->command, dsp::Command::test_copy);
}

TEST_F(Core, OneBootPerCorePerProcess) {
    {
        const dsp::Core first = boot();
        const auto second     = dsp::Core::boot(*sys_, dsp::CoreId::dsp0, firmware());
        ASSERT_FALSE(second);
        EXPECT_NE(second.error().find("already running"), std::string::npos) << second.error();
        const dsp::Core copy = first;
        EXPECT_EQ(copy, first);
        EXPECT_EQ(copy.id(), dsp::CoreId::dsp0);
    }
    // Released: the core can be booted again, and takes commands.
    const dsp::Core again = boot();
    const auto job        = again.submit({.command = dsp::Command::test_copy}, dsp::Priority::p0);
    ASSERT_TRUE(job && *job);
    EXPECT_TRUE((*job)->wait());
}

TEST_F(Core, RepliesEchoTheCommand) {
    const dsp::Core core = boot();
    for (const dsp::Command c : {dsp::Command::test_copy, dsp::user_command(5), dsp::Command{0x777}}) {
        const auto job = core.submit({.command = c, .body = {1, 2, 3, 4, 5, 6}}, dsp::Priority::p1);
        ASSERT_TRUE(job) << job.error();
        ASSERT_TRUE(*job);
        const auto reply = (*job)->wait();
        ASSERT_TRUE(reply) << reply.error();
        EXPECT_EQ(reply->command, c);
    }
}

TEST_F(Core, GaussianBlurMatchesVendorChecksumAndCpuReference) {
    const auto src = noisy_image();
    if (!src) {
        GTEST_SKIP() << "no " << kNoisy;
    }
    const UncachedBuffer dst = buffer(kSide * kSide);
    const dsp::Core core     = boot();
    const auto job           = core.submit(gaussian(*src, dst), dsp::Priority::p1);
    ASSERT_TRUE(job && *job);
    const auto reply = (*job)->wait();
    ASSERT_TRUE(reply) << reply.error();
    expect_blurred(*src, dst);
}

TEST_F(Core, PollThenWaitSeeOneReply) {
    const auto src = noisy_image();
    if (!src) {
        GTEST_SKIP() << "no " << kNoisy;
    }
    const UncachedBuffer dst = buffer(kSide * kSide);
    const dsp::Core core     = boot();
    const auto job           = core.submit(gaussian(*src, dst), dsp::Priority::p2);
    ASSERT_TRUE(job && *job);
    int pending = 0;
    std::optional<dsp::Message> polled;
    while (!polled) {
        const auto p = (*job)->poll();
        ASSERT_TRUE(p) << p.error();
        polled = *p;
        pending += polled ? 0 : 1;
        ASSERT_LT(pending, 1'000'000) << "never finished";
    }
    // A blur takes ~1.3 ms; the first non-blocking query sees it running.
    EXPECT_GT(pending, 0);
    const dsp::Job copy = **job;
    const auto waited   = copy.wait();
    ASSERT_TRUE(waited) << waited.error();
    EXPECT_EQ(*waited, *polled);
    EXPECT_EQ(*(*job)->poll(), polled);
    expect_blurred(*src, dst);
}

TEST_F(Core, EachPriorityQueuesThirtyTwoCommands) {
    const dsp::Core core = boot();
    std::vector<dsp::Job> held;
    for (int n = 0; n < 32; ++n) {
        const auto job = core.submit({.command = dsp::Command::test_copy}, dsp::Priority::p2);
        ASSERT_TRUE(job) << job.error();
        ASSERT_TRUE(*job) << "queue full after " << n;
        held.push_back(**job);
    }
    const auto full = core.submit({.command = dsp::Command::test_copy}, dsp::Priority::p2);
    ASSERT_TRUE(full) << full.error();
    EXPECT_FALSE(*full) << "33rd command accepted";

    const auto other = core.submit({.command = dsp::Command::test_copy}, dsp::Priority::p3);
    ASSERT_TRUE(other && *other) << "priority queues are independent";
    EXPECT_TRUE((*other)->wait());

    // Collect in reverse order: replies are per job, not FIFO.
    for (auto it = held.rbegin(); it != held.rend(); ++it) {
        const auto reply = it->wait();
        ASSERT_TRUE(reply) << reply.error();
    }
    const auto after = core.submit({.command = dsp::Command::test_copy}, dsp::Priority::p2);
    ASSERT_TRUE(after && *after);
    EXPECT_TRUE((*after)->wait());
}

TEST_F(Core, DroppedJobsGiveBackTheirSlots) {
    const dsp::Core core = boot();
    for (int round = 0; round < 3; ++round) {
        std::vector<dsp::Job> held;
        for (int n = 0; n < 32; ++n) {
            const auto job = core.submit({.command = dsp::Command::test_copy}, dsp::Priority::p0);
            ASSERT_TRUE(job && *job) << "round " << round << ", command " << n;
            held.push_back(**job);
        }
    } // uncollected: each job's destructor collects it
}

TEST_F(Core, JobKeepsItsCoreRunning) {
    const auto src = noisy_image();
    if (!src) {
        GTEST_SKIP() << "no " << kNoisy;
    }
    const UncachedBuffer dst = buffer(kSide * kSide);
    std::optional<dsp::Job> job;
    {
        const dsp::Core core = boot();
        const auto submitted = core.submit(gaussian(*src, dst), dsp::Priority::p1);
        ASSERT_TRUE(submitted && *submitted);
        job = **submitted;
    }
    EXPECT_EQ(job->core().id(), dsp::CoreId::dsp0);
    const auto reply = job->wait();
    ASSERT_TRUE(reply) << reply.error();
    expect_blurred(*src, dst);
    job.reset();
    const dsp::Core rebooted = boot(); // the last handle shut the core down
    EXPECT_EQ(rebooted.id(), dsp::CoreId::dsp0);
}

TEST_F(Core, BothCoresWorkConcurrently) {
    const auto src = noisy_image();
    if (!src) {
        GTEST_SKIP() << "no " << kNoisy;
    }
    const dsp::Core c0 = boot(dsp::CoreId::dsp0);
    const dsp::Core c1 = boot(dsp::CoreId::dsp1);
    const std::array<UncachedBuffer, 2> dst{buffer(kSide * kSide), buffer(kSide * kSide)};
    std::array<bool, 2> ok{};
    const auto run = [&](const dsp::Core& core, std::size_t k) {
        for (int n = 0; n < 20; ++n) {
            const auto job = core.submit(gaussian(*src, dst.at(k)), dsp::Priority::p1);
            if (!job || !*job || !(*job)->wait()) {
                return;
            }
        }
        ok.at(k) = true;
    };
    std::thread t0{run, std::cref(c0), 0};
    std::thread t1{run, std::cref(c1), 1};
    t0.join();
    t1.join();
    EXPECT_TRUE(ok[0]);
    EXPECT_TRUE(ok[1]);
    expect_blurred(*src, dst[0]);
    expect_blurred(*src, dst[1]);
}

TEST_F(Core, CommandsCompleteInSubmissionOrderWhateverThePriority) {
    // 8 blurs (~1.3 ms each) at one priority, then 8 at another: the second
    // batch never overtakes the first, whichever priority either has.
    const auto src = noisy_image();
    if (!src) {
        GTEST_SKIP() << "no " << kNoisy;
    }
    const dsp::Core core = boot();
    std::vector<UncachedBuffer> dsts;
    for (int i = 0; i < 16; ++i) {
        dsts.push_back(buffer(kSide * kSide));
    }
    for (const auto [first, second] : {std::pair{dsp::Priority::p3, dsp::Priority::p0},
                                       std::pair{dsp::Priority::p0, dsp::Priority::p3}}) {
        std::vector<dsp::Job> jobs;
        for (std::size_t i = 0; i < 16; ++i) {
            const auto j = core.submit(gaussian(*src, dsts[i]), i < 8 ? first : second);
            ASSERT_TRUE(j && *j);
            jobs.push_back(**j);
        }
        std::vector<std::size_t> order;
        std::vector<bool> done(jobs.size(), false);
        while (order.size() < jobs.size()) {
            for (std::size_t k = 0; k < jobs.size(); ++k) {
                if (!done[k]) {
                    const auto p = jobs[k].poll();
                    ASSERT_TRUE(p) << p.error();
                    if (p->has_value()) {
                        done[k] = true;
                        order.push_back(k);
                    }
                }
            }
        }
        for (std::size_t k = 0; k < order.size(); ++k) {
            EXPECT_EQ(order[k], k) << "priorities " << int{std::to_underlying(first)} << " then "
                                   << int{std::to_underlying(second)};
        }
    }
}

TEST_F(Core, CompressionCanBeConfiguredAndCleared) {
    const dsp::Core core = boot(dsp::CoreId::dsp1);
    const dsp::FbcdcParams params{.zero_bits_count           = 0,
                                  .compression_level         = 4,
                                  .pixel_format              = 3,
                                  .tile_width                = 128,
                                  .layer                     = 0,
                                  .layer_start_high          = 0,
                                  .layer_start_low           = 0,
                                  .layer_end_high            = 0,
                                  .layer_end_low             = 0,
                                  .subimage_subtiles_per_row = 0,
                                  .subtiles_per_row          = 0,
                                  .subimage_subtile_start_x  = 0,
                                  .tile_rows                 = 0};
    EXPECT_TRUE(core.configure_compression(params, params));
    EXPECT_TRUE(core.configure_compression(params, std::nullopt));
    EXPECT_TRUE(core.configure_compression(std::nullopt, std::nullopt));
    // Still takes commands afterwards.
    const auto job = core.submit({.command = dsp::Command::test_copy}, dsp::Priority::p1);
    ASSERT_TRUE(job && *job);
    EXPECT_TRUE((*job)->wait());
}

} // namespace
