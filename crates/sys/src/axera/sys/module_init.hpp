#pragma once

// Process-wide Init/Deinit bookkeeping for SDK modules (AX_IVPS_Init,
// AX_IVE_Init, ...), for sibling crates. Same discipline as `Sys`: Init on
// 0 -> 1, Deinit on 1 -> 0, both under one lock, so a release racing an
// acquire can never deinit a module that was just handed out.

#include <axera/sys/status.hpp>
#include <axera/sys/sys.hpp>

#include <concepts>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <utility>

namespace axera {

/// One per SDK module, with static storage duration.
struct ModuleRegistry {
    std::mutex mutex;
    std::size_t users = 0;
};

/// Deinit function of a module. Modules whose exit returns nothing are
/// wrapped in a lambda returning 0.
using ModuleDeinit = std::int32_t (*)();

namespace detail {

class ModuleUse {
public:
    ModuleUse(ModuleRegistry& registry, const Sys& sys, ModuleDeinit deinit, std::string_view deinit_name) noexcept
        : registry_{registry}, sys_{sys}, deinit_{deinit}, deinit_name_{deinit_name} {}

    ModuleUse(const ModuleUse&)            = delete;
    ModuleUse& operator=(const ModuleUse&) = delete;

    ~ModuleUse() {
        const std::scoped_lock lock{registry_.mutex};
        if (--registry_.users == 0) {
            if (const std::int32_t status = deinit_(); status != 0) {
                report_teardown_failure(deinit_name_, status);
            }
        }
    }

private:
    ModuleRegistry& registry_;
    Sys sys_; // SYS outlives every module
    ModuleDeinit deinit_;
    std::string_view deinit_name_;
};

} // namespace detail

/// A reference on the module: `init()` runs if this is the first. The
/// returned token deinitializes the module with the last reference.
template <std::invocable Init>
    requires std::same_as<std::invoke_result_t<Init>, std::int32_t>
[[nodiscard]] std::expected<std::shared_ptr<const void>, std::string> acquire_module(
    ModuleRegistry& registry, const Sys& sys, std::string_view init_name, Init&& init,
    ModuleDeinit deinit, std::string_view deinit_name) {
    const std::scoped_lock lock{registry.mutex};
    if (registry.users == 0) {
        if (auto ok = check_status(init_name, std::forward<Init>(init)()); !ok) {
            return std::unexpected(std::move(ok).error());
        }
    }
    ++registry.users;
    return std::make_shared<const detail::ModuleUse>(registry, sys, deinit, deinit_name);
}

} // namespace axera
