#pragma once

#include <chrono>
#include <cstdint>
#include <limits>
#include <optional>

namespace axera {

/// How long a blocking SDK call may wait. The SDK encodes this as an
/// `AX_S32` milliseconds value where -1 means "forever" and 0 "don't wait";
/// here those are named, and nothing else can be negative.
class Timeout {
public:
    [[nodiscard]] static constexpr Timeout forever() noexcept { return Timeout{-1}; }
    [[nodiscard]] static constexpr Timeout poll() noexcept { return Timeout{0}; }

    /// `nullopt` unless `0 < wait <= INT32_MAX ms` (use `poll()` for zero).
    [[nodiscard]] static constexpr std::optional<Timeout> after(std::chrono::milliseconds wait) noexcept {
        if (wait.count() <= 0 || wait.count() > std::numeric_limits<std::int32_t>::max()) {
            return std::nullopt;
        }
        return Timeout{static_cast<std::int32_t>(wait.count())};
    }

    /// The SDK's encoding.
    [[nodiscard]] constexpr std::int32_t sdk_milliseconds() const noexcept { return ms_; }

    friend constexpr bool operator==(Timeout, Timeout) noexcept = default;

private:
    explicit constexpr Timeout(std::int32_t ms) noexcept : ms_{ms} {}

    std::int32_t ms_;
};

/// Outcome of handing a frame to a bounded SDK queue: the SDK reports a full
/// queue after the timeout as an error code; it is a normal outcome here.
enum class Delivery : std::uint8_t {
    accepted,
    queue_full,
};

} // namespace axera
