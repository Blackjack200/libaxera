// Host-independent value types shared by every crate: SDK name fields and
// the SDK's timeout encoding.

#include <axera/sys/interop.hpp>
#include <axera/sys/timeout.hpp>

#include <array>
#include <chrono>
#include <cstdint>
#include <limits>
#include <string>
#include <string_view>
#include <type_traits>

#include <gtest/gtest.h>

namespace {

using namespace std::chrono_literals;
using axera::Timeout;

// --- Timeout: the SDK's -1 / 0 / n ms encoding, with nothing else negative -------------

static_assert(Timeout::forever().sdk_milliseconds() == -1);
static_assert(Timeout::poll().sdk_milliseconds() == 0);
static_assert(Timeout::after(1ms)->sdk_milliseconds() == 1);
static_assert(Timeout::after(2s)->sdk_milliseconds() == 2000);
static_assert(!Timeout::after(0ms), "zero is poll(), not an `after`");
static_assert(!Timeout::after(-5ms));
static_assert(Timeout::after(std::chrono::milliseconds{std::numeric_limits<std::int32_t>::max()}).has_value());
static_assert(!Timeout::after(std::chrono::milliseconds{std::int64_t{std::numeric_limits<std::int32_t>::max()} + 1}));
static_assert(!Timeout::after(std::chrono::hours{24 * 365 * 100}), "beyond the SDK's AX_S32 range");
static_assert(Timeout::forever() != Timeout::poll());
static_assert(!std::is_default_constructible_v<Timeout>);

// --- SDK name fields --------------------------------------------------------------------

std::array<signed char, 8> field_of(std::string_view bytes) {
    std::array<signed char, 8> field{};
    for (std::size_t i = 0; i < bytes.size() && i < field.size(); ++i) {
        field.at(i) = static_cast<signed char>(bytes[i]);
    }
    return field;
}

TEST(SdkName, ReadsUpToTheFirstNul) {
    EXPECT_EQ(axera::from_sdk_name(field_of(std::string_view{"abc\0xyz", 7})), "abc");
    EXPECT_EQ(axera::from_sdk_name(field_of("")), "");
}

TEST(SdkName, AFullFieldNeedsNoTerminator) {
    EXPECT_EQ(axera::from_sdk_name(field_of("12345678")), "12345678");
}

TEST(SdkName, WritesAndPadsWithNul) {
    auto field = field_of("XXXXXXXX");
    ASSERT_TRUE(axera::to_sdk_name("cmm", field));
    EXPECT_EQ(axera::from_sdk_name(field), "cmm");
    for (std::size_t i = 3; i < field.size(); ++i) {
        EXPECT_EQ(field.at(i), 0) << "byte " << i << " must be padding";
    }
}

TEST(SdkName, WhatDoesNotFitLeavesTheFieldUntouched) {
    auto field = field_of("keepme");
    // Seven characters plus the terminator fill 8 bytes exactly; eight do not fit.
    EXPECT_TRUE(axera::to_sdk_name("seven77", field));
    EXPECT_EQ(axera::from_sdk_name(field), "seven77");
    field = field_of("keepme");
    EXPECT_FALSE(axera::to_sdk_name("eight888", field));
    EXPECT_EQ(axera::from_sdk_name(field), "keepme");
    EXPECT_FALSE(axera::to_sdk_name(std::string_view{"a\0b", 3}, field)) << "an embedded NUL would truncate";
    EXPECT_EQ(axera::from_sdk_name(field), "keepme");
}

TEST(SdkName, NonAsciiBytesSurviveTheRoundTrip) {
    std::array<signed char, 8> field{};
    const std::string name = "\xE4\xB8\xAD"; // one UTF-8 character, three bytes
    ASSERT_TRUE(axera::to_sdk_name(name, field));
    EXPECT_EQ(axera::from_sdk_name(field), name);
}

} // namespace
