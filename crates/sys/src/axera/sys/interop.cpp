#include <axera/sys/interop.hpp>

#include <algorithm>
#include <cstddef>
#include <span>
#include <string>
#include <string_view>

namespace axera {

std::string from_sdk_name(std::span<const signed char> field) {
    const auto end = std::ranges::find(field, static_cast<signed char>(0));
    std::string name;
    name.reserve(static_cast<std::size_t>(end - field.begin()));
    for (auto it = field.begin(); it != end; ++it) {
        name.push_back(static_cast<char>(*it));
    }
    return name;
}

bool to_sdk_name(std::string_view name, std::span<signed char> field) noexcept {
    if (name.size() >= field.size() || name.find('\0') != std::string_view::npos) {
        return false;
    }
    std::ranges::fill(field, static_cast<signed char>(0));
    std::ranges::transform(
        name, field.begin(), [](char c) { return static_cast<signed char>(c); });
    return true;
}

} // namespace axera
