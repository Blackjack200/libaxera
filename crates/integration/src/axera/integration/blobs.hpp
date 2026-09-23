#pragma once

// Connected components of an IVE binary image, found on the CPU, with the
// labels IVE's CCL gave their pixels. The ground truth IVE's CCL output is
// held to: on AX650 its blob records misreport `u16Bottom` (+1024 when the
// region's top row is odd) and it sometimes splits one 8-connected
// component into several labels.

#include <axera/ive/ive.hpp>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <numeric>
#include <set>
#include <span>
#include <vector>

namespace axera::integration {

struct Component {
    std::uint32_t area;
    std::uint32_t left;
    std::uint32_t right;
    std::uint32_t top;
    std::uint32_t bottom;
    std::set<std::uint32_t> ive_labels; // the CCL labels of its pixels
};

class UnionFind {
public:
    explicit UnionFind(std::size_t n) : parent_(n) { std::iota(parent_.begin(), parent_.end(), std::size_t{0}); }

    std::size_t find(std::size_t x) {
        while (parent_[x] != x) {
            parent_[x] = parent_[parent_[x]];
            x          = parent_[x];
        }
        return x;
    }
    void join(std::size_t a, std::size_t b) { parent_[find(a)] = find(b); }

private:
    std::vector<std::size_t> parent_;
};

[[nodiscard]] inline std::uint32_t u32_at(std::span<const std::byte> bytes, std::size_t offset) {
    std::array<std::byte, 4> raw{};
    std::ranges::copy(bytes.subspan(offset, 4), raw.begin());
    return std::bit_cast<std::uint32_t>(raw);
}

/// 8-connected components of the non-zero pixels of U8C1 `binary`, largest
/// first, each with the U32C1 `labels` CCL wrote over its pixels.
[[nodiscard]] inline std::vector<Component> components(const ive::Image& binary, const ive::Image& labels) {
    const std::uint32_t w = binary.width();
    const std::uint32_t h = binary.height();
    const auto on = [&](std::uint32_t x, std::uint32_t y) {
        return binary.bytes()[std::size_t{y} * binary.stride() + x] != std::byte{0};
    };
    UnionFind sets(std::size_t{w} * h);
    for (std::uint32_t y = 0; y < h; ++y) {
        for (std::uint32_t x = 0; x < w; ++x) {
            if (!on(x, y)) {
                continue;
            }
            const std::size_t i = std::size_t{y} * w + x;
            if (x > 0 && on(x - 1, y)) {
                sets.join(i, i - 1);
            }
            if (y > 0) {
                if (on(x, y - 1)) {
                    sets.join(i, i - w);
                }
                if (x > 0 && on(x - 1, y - 1)) {
                    sets.join(i, i - w - 1);
                }
                if (x + 1 < w && on(x + 1, y - 1)) {
                    sets.join(i, i - w + 1);
                }
            }
        }
    }
    std::map<std::size_t, Component> by_root;
    for (std::uint32_t y = 0; y < h; ++y) {
        for (std::uint32_t x = 0; x < w; ++x) {
            if (!on(x, y)) {
                continue;
            }
            auto [it, fresh] = by_root.try_emplace(sets.find(std::size_t{y} * w + x), Component{0, x, x, y, y, {}});
            Component& c = it->second;
            ++c.area;
            c.left   = std::min(c.left, x);
            c.right  = std::max(c.right, x);
            c.top    = std::min(c.top, y);
            c.bottom = std::max(c.bottom, y);
            c.ive_labels.insert(u32_at(labels.bytes(), (std::size_t{y} * labels.stride() + x) * 4));
        }
    }
    std::vector<Component> out;
    out.reserve(by_root.size());
    for (auto& [root, c] : by_root) {
        out.push_back(std::move(c));
    }
    std::ranges::sort(out, std::greater{}, &Component::area);
    return out;
}

/// Whether `c` is box `b` of the source scaled by `scale`, within `slack` pixels.
[[nodiscard]] inline bool matches(const Component& c, std::uint32_t bx, std::uint32_t by, std::uint32_t bw,
                                  std::uint32_t bh, double scale, double slack = 2.0) noexcept {
    const auto near = [slack](std::uint32_t got, double want) { return std::abs(got - want) <= slack; };
    return near(c.left, bx * scale) && near(c.top, by * scale) && near(c.right, (bx + bw) * scale - 1.0) &&
           near(c.bottom, (by + bh) * scale - 1.0);
}

} // namespace axera::integration
