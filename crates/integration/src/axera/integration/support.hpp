#pragma once

// Plumbing shared by the integration examples and tests: command lines,
// files, the kernel's /proc accounting, timing.

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <filesystem>
#include <format>
#include <fstream>
#include <iterator>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include <fcntl.h>
#include <unistd.h>

namespace axera::integration {

/// `argv[1..argc)` as views. The one place the C command line becomes a range.
[[nodiscard]] inline std::vector<std::string_view> arguments(int argc, char** argv) {
    std::vector<std::string_view> args;
#if defined(__clang__)
#pragma clang unsafe_buffer_usage begin
#endif
    const std::span<char*> raw{argv, static_cast<std::size_t>(argc)};
#if defined(__clang__)
#pragma clang unsafe_buffer_usage end
#endif
    for (const char* arg : raw.subspan(std::min<std::size_t>(1, raw.size()))) {
        args.emplace_back(arg);
    }
    return args;
}

/// A decimal count of at most 9 digits.
[[nodiscard]] inline std::optional<std::uint32_t> parse_count(std::string_view text) noexcept {
    if (text.empty() || text.size() > 9) {
        return std::nullopt;
    }
    std::uint32_t value = 0;
    for (const char c : text) {
        if (c < '0' || c > '9') {
            return std::nullopt;
        }
        value = value * 10 + static_cast<std::uint32_t>(c - '0');
    }
    return value;
}

[[nodiscard]] inline std::expected<std::vector<std::byte>, std::string> read_file(const std::filesystem::path& path) {
    std::ifstream in{path, std::ios::binary};
    if (!in) {
        return std::unexpected(std::format("cannot open {}", path.string()));
    }
    std::vector<char> chars{std::istreambuf_iterator<char>{in}, {}};
    std::vector<std::byte> bytes(chars.size());
    std::ranges::transform(chars, bytes.begin(), [](char c) { return static_cast<std::byte>(c); });
    return bytes;
}

/// Appends byte ranges to a file.
class Sink {
public:
    [[nodiscard]] static std::expected<Sink, std::string> create(const std::filesystem::path& path) {
        std::ofstream out{path, std::ios::binary | std::ios::trunc};
        if (!out) {
            return std::unexpected(std::format("cannot create {}", path.string()));
        }
        return Sink{std::move(out), path};
    }

    void write(std::span<const std::byte> bytes) {
        out_.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
        written_ += bytes.size();
    }

    [[nodiscard]] std::size_t written() const noexcept { return written_; }
    [[nodiscard]] const std::filesystem::path& path() const noexcept { return path_; }

private:
    Sink(std::ofstream out, std::filesystem::path path) : out_{std::move(out)}, path_{std::move(path)} {}

    std::ofstream out_;
    std::filesystem::path path_;
    std::size_t written_ = 0;
};

/// The whole text of a /proc file, read front to back without ever seeking:
/// several of the SDK's /proc/ax_proc entries have no llseek handler, and a
/// seek on them oopses the kernel (measured on AX650).
[[nodiscard]] inline std::string read_proc(const char* path) {
    std::string text;
    const int fd = ::open(path, O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
        return text;
    }
    std::array<char, 4096> chunk{};
    for (;;) {
        const ssize_t n = ::read(fd, chunk.data(), chunk.size());
        if (n <= 0) {
            break;
        }
        text.append(std::string_view{chunk.data(), static_cast<std::size_t>(n)});
    }
    ::close(fd);
    return text;
}

/// Lines of `text` containing `needle`.
[[nodiscard]] inline std::size_t lines_containing(std::string_view text, std::string_view needle) {
    std::size_t count = 0;
    std::size_t start = 0;
    while (start < text.size()) {
        std::size_t end = text.find('\n', start);
        if (end == std::string_view::npos) {
            end = text.size();
        }
        if (text.substr(start, end - start).find(needle) != std::string_view::npos) {
            ++count;
        }
        start = end + 1;
    }
    return count;
}

/// CMM blocks whose label contains `label` (`/proc/ax_proc/mem_cmm_info`).
[[nodiscard]] inline std::size_t cmm_blocks_labelled(std::string_view label) {
    return lines_containing(read_proc("/proc/ax_proc/mem_cmm_info"), label);
}

/// Wall time of a code region.
class Stopwatch {
public:
    Stopwatch() : start_{std::chrono::steady_clock::now()} {}

    [[nodiscard]] double elapsed_ms() const {
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start_).count();
    }

private:
    std::chrono::steady_clock::time_point start_;
};

/// Running mean of millisecond samples.
class Latency {
public:
    void add(double ms) noexcept {
        total_ += ms;
        max_ = std::max(max_, ms);
        ++count_;
    }
    [[nodiscard]] double mean() const noexcept { return count_ == 0 ? 0.0 : total_ / static_cast<double>(count_); }
    [[nodiscard]] double max() const noexcept { return max_; }

private:
    double total_ = 0.0;
    double max_   = 0.0;
    std::size_t count_ = 0;
};

} // namespace axera::integration
