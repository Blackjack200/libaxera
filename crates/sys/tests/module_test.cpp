#include <axera/sys/module.hpp>
#include <axera/sys/sys.hpp>

#include <algorithm>
#include <atomic>
#include <optional>
#include <string>
#include <thread>
#include <type_traits>
#include <vector>

#include <gtest/gtest.h>

namespace {

using axera::Link;
using axera::Module;
using axera::ModuleChannel;
using axera::Sys;

static_assert(!std::is_default_constructible_v<Link>, "a Link only comes from create()");

constexpr ModuleChannel kVin{.module = Module::vin, .group = 0, .channel = 0};
constexpr ModuleChannel kIvps0{.module = Module::ivps, .group = 0, .channel = 0};
constexpr ModuleChannel kIvps1{.module = Module::ivps, .group = 1, .channel = 0};
constexpr ModuleChannel kVenc{.module = Module::venc, .group = 0, .channel = 0};

class Modules : public ::testing::Test {
protected:
    void SetUp() override {
        auto sys = Sys::acquire();
        ASSERT_TRUE(sys) << sys.error();
        sys_.emplace(*sys);
        ASSERT_TRUE(unlinked()) << "link table not clean before the test";
    }

    void TearDown() override { EXPECT_TRUE(unlinked()) << "test left a binding behind"; }

    [[nodiscard]] bool unlinked() const {
        for (const ModuleChannel source : {kVin, kVenc}) {
            const auto sinks = axera::link_sinks(*sys_, source);
            if (!sinks || !sinks->empty()) {
                return false;
            }
        }
        return true;
    }

    [[nodiscard]] bool linked(ModuleChannel source, ModuleChannel sink) const {
        const auto sinks = axera::link_sinks(*sys_, source);
        return sinks && std::ranges::find(*sinks, sink) != sinks->end();
    }

    std::optional<Sys> sys_;
};

// --- Names -------------------------------------------------------------------

TEST(ModuleNames, ReadLikeTheSdkLinkTable) {
    EXPECT_EQ(axera::to_string(Module::vin), "VIN");
    EXPECT_EQ(axera::to_string(Module::three_a), "3A");
    EXPECT_EQ(axera::to_string(kIvps1), "IVPS(1,0)");
}

// --- Partitions --------------------------------------------------------------

TEST_F(Modules, EveryChannelStartsInADefaultPartition) {
    const auto partitions = sys_->partitions();
    ASSERT_TRUE(partitions && !partitions->empty());
    for (const ModuleChannel channel :
         {kVenc, ModuleChannel{.module = Module::venc, .group = 5, .channel = 7}}) {
        const auto partition = axera::partition_of(*sys_, channel);
        ASSERT_TRUE(partition) << partition.error();
        EXPECT_NE(std::ranges::find(*partitions, *partition), partitions->end());
    }
}

TEST_F(Modules, AssignedPartitionReadsBack) {
    const auto partitions = sys_->partitions();
    ASSERT_TRUE(partitions && !partitions->empty());
    for (const axera::Partition& p : *partitions) {
        const auto assigned = axera::assign_partition(*sys_, kVenc, p);
        ASSERT_TRUE(assigned) << assigned.error();
        const auto read = axera::partition_of(*sys_, kVenc);
        ASSERT_TRUE(read) << read.error();
        EXPECT_EQ(*read, p);
    }
}

// --- Links -------------------------------------------------------------------

TEST_F(Modules, LinkExistsExactlyWhileHeld) {
    {
        const auto link = Link::create(*sys_, kVin, kIvps0);
        ASSERT_TRUE(link) << link.error();
        EXPECT_EQ(link->source(), kVin);
        EXPECT_EQ(link->sink(), kIvps0);
        EXPECT_TRUE(linked(kVin, kIvps0));

        const auto source = axera::link_source(*sys_, kIvps0);
        ASSERT_TRUE(source) << source.error();
        EXPECT_EQ(*source, kVin);
    }
    EXPECT_FALSE(linked(kVin, kIvps0));
    const auto source = axera::link_source(*sys_, kIvps0);
    ASSERT_TRUE(source) << source.error();
    EXPECT_FALSE(source->has_value());
}

TEST_F(Modules, CopiesShareOneBinding) {
    std::optional<Link> copy;
    {
        const auto link = Link::create(*sys_, kVin, kIvps0);
        ASSERT_TRUE(link) << link.error();
        copy.emplace(*link);
    }
    EXPECT_TRUE(linked(kVin, kIvps0));
    copy.reset();
    EXPECT_FALSE(linked(kVin, kIvps0));
}

TEST_F(Modules, RecreatingAHeldBindingReturnsTheSameHandle) {
    auto first = Link::create(*sys_, kVin, kIvps0);
    ASSERT_TRUE(first) << first.error();
    {
        // The SDK would accept the duplicate and one UnLink would then
        // remove the binding under the other owner.
        const auto second = Link::create(*sys_, kVin, kIvps0);
        ASSERT_TRUE(second) << second.error();
        EXPECT_EQ(*second, *first);
    }
    EXPECT_TRUE(linked(kVin, kIvps0)) << "dropping the duplicate unlinked the original";
    first = std::unexpected(std::string{"released"});
    EXPECT_FALSE(linked(kVin, kIvps0));
}

TEST_F(Modules, OneSourcePerSink) {
    const auto first = Link::create(*sys_, kVin, kIvps0);
    ASSERT_TRUE(first) << first.error();
    const auto second = Link::create(*sys_, kVenc, kIvps0);
    ASSERT_FALSE(second);
    EXPECT_NE(second.error().find("AX_SYS_Link"), std::string::npos) << second.error();
    EXPECT_NE(second.error().find("VENC(0,0) -> IVPS(0,0)"), std::string::npos) << second.error();
}

TEST_F(Modules, FanOutToSeveralSinks) {
    const auto a = Link::create(*sys_, kVin, kIvps0);
    const auto b = Link::create(*sys_, kVin, kIvps1);
    ASSERT_TRUE(a && b);
    const auto sinks = axera::link_sinks(*sys_, kVin);
    ASSERT_TRUE(sinks) << sinks.error();
    EXPECT_EQ(sinks->size(), 2U);
    EXPECT_NE(std::ranges::find(*sinks, kIvps0), sinks->end());
    EXPECT_NE(std::ranges::find(*sinks, kIvps1), sinks->end());
}

TEST_F(Modules, ConcurrentCreateAndDropOfOneBinding) {
    constexpr int kThreads    = 8;
    constexpr int kIterations = 300;
    std::atomic<int> failures{0};

    std::vector<std::jthread> threads;
    threads.reserve(kThreads);
    for (int t = 0; t < kThreads; ++t) {
        threads.emplace_back([this, &failures] {
            for (int i = 0; i < kIterations; ++i) {
                const auto link = Link::create(*sys_, kVin, kIvps0);
                // While any thread holds a handle, the binding must be in
                // place, even as other threads drop theirs.
                if (!link || !linked(kVin, kIvps0)) {
                    failures.fetch_add(1, std::memory_order_relaxed);
                }
            }
        });
    }
    threads.clear();
    EXPECT_EQ(failures.load(), 0);
}

} // namespace
