// Vector search by matrix multiplication, as feature matching uses it: a
// database B of +/-1 vectors, queries that are noisy copies of known rows,
// and the best-scoring rows found
//   - on the MAU (s16, K = 512), which also ranks the top 5 per query, and
//   - on the NPU with the operator models shipped on the board
//     (/opt/data/ive/matmul/matmul_models, s8, K = 256), when present.
//
//   axera_ive_matmul

#include <axera/engine/engine.hpp>
#include <axera/ive/ive.hpp>
#include <axera/sys/cmm.hpp>
#include <axera/sys/sys.hpp>

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <expected>
#include <filesystem>
#include <format>
#include <iostream>
#include <random>
#include <span>
#include <string>
#include <vector>

namespace {

namespace ive = axera::ive;
using axera::UncachedBuffer;

template <typename T>
void put(std::span<std::byte> bytes, std::size_t index, T value) {
    std::ranges::copy(std::bit_cast<std::array<std::byte, sizeof(T)>>(value),
                      bytes.subspan(index * sizeof(T), sizeof(T)).begin());
}

template <typename T>
T get(std::span<const std::byte> bytes, std::size_t index) {
    std::array<std::byte, sizeof(T)> raw{};
    std::ranges::copy(bytes.subspan(index * sizeof(T), sizeof(T)), raw.begin());
    return std::bit_cast<T>(raw);
}

double since(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

/// Rows of +/-1; query q is database row `planted[q]` (or a random row) with
/// up to 16 signs flipped.
template <typename T>
void fill(std::span<std::byte> db, std::span<std::byte> queries, std::size_t rows, std::size_t k,
          std::span<const std::uint32_t> planted, std::size_t query_count, std::mt19937& rng) {
    std::bernoulli_distribution coin{0.5};
    for (std::size_t i = 0; i < rows * k; ++i) {
        put<T>(db, i, coin(rng) ? T{1} : T{-1});
    }
    std::uniform_int_distribution<std::size_t> any_row{0, rows - 1};
    std::uniform_int_distribution<std::size_t> any_col{0, k - 1};
    for (std::size_t q = 0; q < query_count; ++q) {
        const std::size_t row = q < planted.size() ? planted[q] : any_row(rng);
        for (std::size_t c = 0; c < k; ++c) {
            put<T>(queries, q * k + c, get<T>(db, row * k + c));
        }
        for (int f = 0; f < 16; ++f) {
            const std::size_t c = any_col(rng);
            put<T>(queries, q * k + c, static_cast<T>(-get<T>(queries, q * k + c)));
        }
    }
}

std::expected<std::string, std::string> mau(const axera::Sys& sys, const ive::Ive& engine, const axera::Npu& npu) {
    constexpr std::size_t kQ = 8, kB = 1000, kK = 512, kTop = 5;
    constexpr std::array<std::uint32_t, 3> planted{17, 423, 999};
    auto qb = UncachedBuffer::allocate(sys, kQ * kK * 2, "ex_ive_mau_q");
    auto bb = UncachedBuffer::allocate(sys, kB * kK * 2, "ex_ive_mau_b");
    auto pb = UncachedBuffer::allocate(sys, kB * kQ * 4, "ex_ive_mau_p");
    auto tb = UncachedBuffer::allocate(sys, kQ * kTop * 8, "ex_ive_mau_t");
    if (!qb || !bb || !pb || !tb) {
        return std::unexpected("MAU buffers: allocation failed");
    }
    std::mt19937 rng{11};
    fill<std::int16_t>(bb->bytes(), qb->bytes(), kB, kK, planted, kQ, rng);
    const ive::Tensor q{ive::Memory::of(*qb), {kQ, kK}, ive::MatrixType::sint16};
    const ive::Tensor b{ive::Memory::of(*bb), {kB, kK}, ive::MatrixType::sint16};
    const ive::Tensor p{ive::Memory::of(*pb), {kB, kQ}, ive::MatrixType::float32};
    const ive::Tensor t{ive::Memory::of(*tb), {kQ, kTop}, ive::MatrixType::sint64};
    const auto t0 = std::chrono::steady_clock::now();
    if (auto ok = engine.mau_matmul(npu, q, b, p, t, {.top_n = static_cast<std::int32_t>(kTop)}); !ok) {
        return std::unexpected(ok.error());
    }
    std::string report = std::format("MAU s16 {}x{} . {}x{}: {:.2f} ms\n", kQ, kK, kB, kK, since(t0));
    for (std::size_t qi = 0; qi < planted.size(); ++qi) {
        report += std::format("  query {} (copy of row {:3}): top", qi, planted.at(qi));
        for (std::size_t n = 0; n < kTop; ++n) {
            const auto bytes = std::as_const(*tb).bytes();
            report += std::format(" {}:{:.0f}", get<std::uint32_t>(bytes, (qi * kTop + n) * 2),
                                  get<float>(bytes, (qi * kTop + n) * 2 + 1));
        }
        report += '\n';
        const auto best = get<std::uint32_t>(std::as_const(*tb).bytes(), qi * kTop * 2);
        const float score = get<float>(std::as_const(*tb).bytes(), qi * kTop * 2 + 1);
        const float product = get<float>(std::as_const(*pb).bytes(), std::size_t{best} * kQ + qi);
        // At most 16 signs differ from the planted row: its score is at least K - 32.
        if (best != planted.at(qi) || score != product || score < static_cast<float>(kK - 2 * 16)) {
            return std::unexpected(report + std::format("query {} did not find row {}", qi, planted.at(qi)));
        }
    }
    return report;
}

std::expected<std::string, std::string> npu_search(const axera::Sys& sys, const ive::Ive& engine,
                                                   const axera::Npu& npu, const std::string& dir) {
    // The sample's shapes for the shipped models.
    constexpr std::size_t kQ = 256, kB = 10000, kK = 256;
    constexpr std::array<std::uint32_t, 3> planted{5, 5000, 9999};
    const auto mm = ive::NpuMatMul::create(engine, npu, dir, ive::MatrixType::sint8, static_cast<std::int32_t>(kK));
    if (!mm) {
        return std::unexpected(mm.error());
    }
    auto qb = UncachedBuffer::allocate(sys, kQ * kK, "ex_ive_npu_q");
    auto bb = UncachedBuffer::allocate(sys, kB * kK, "ex_ive_npu_b");
    auto pb = UncachedBuffer::allocate(sys, static_cast<std::uint32_t>(kQ * kB * 4), "ex_ive_npu_p");
    if (!qb || !bb || !pb) {
        return std::unexpected("NPU buffers: allocation failed");
    }
    std::mt19937 rng{12};
    fill<std::int8_t>(bb->bytes(), qb->bytes(), kB, kK, planted, kQ, rng);
    const ive::Tensor q{ive::Memory::of(*qb), {kQ, kK}, ive::MatrixType::sint8};
    const ive::Tensor b{ive::Memory::of(*bb), {kB, kK}, ive::MatrixType::sint8};
    const ive::Tensor p{ive::Memory::of(*pb), {kQ, kB}, ive::MatrixType::float32};
    const auto t0 = std::chrono::steady_clock::now();
    if (auto ok = mm->run(q, b, p); !ok) {
        return std::unexpected(ok.error());
    }
    std::string report = std::format("NPU s8 {}x{} . {}x{}: {:.2f} ms\n", kQ, kK, kB, kK, since(t0));
    for (std::size_t qi = 0; qi < planted.size(); ++qi) {
        std::size_t best = 0;
        for (std::size_t bi = 1; bi < kB; ++bi) {
            if (get<float>(std::as_const(*pb).bytes(), qi * kB + bi) > get<float>(std::as_const(*pb).bytes(), qi * kB + best)) {
                best = bi;
            }
        }
        const float score = get<float>(std::as_const(*pb).bytes(), qi * kB + best);
        report += std::format("  query {} (copy of row {:4}): best row {} score {:.0f}\n", qi, planted.at(qi), best, score);
        if (best != planted.at(qi) || score < static_cast<float>(kK - 2 * 16)) {
            return std::unexpected(report + std::format("query {} did not find row {}", qi, planted.at(qi)));
        }
    }
    return report;
}

std::expected<std::string, std::string> run() {
    const auto sys = axera::Sys::acquire();
    if (!sys) {
        return std::unexpected(sys.error());
    }
    const auto engine = ive::Ive::acquire(*sys);
    if (!engine) {
        return std::unexpected(engine.error());
    }
    // Both the MAU and the NPU operators need the NPU runtime.
    const auto npu = axera::Npu::acquire(*sys, axera::VirtualNpu::disabled);
    if (!npu) {
        return std::unexpected(npu.error());
    }
    auto report = mau(*sys, *engine, *npu);
    if (!report) {
        return report;
    }
    const std::string dir = "/opt/data/ive/matmul/matmul_models/";
    if (!std::filesystem::is_directory(dir)) {
        return *report + std::format("NPU: skipped, {} is not on this board\n", dir);
    }
    const auto npu_report = npu_search(*sys, *engine, *npu, dir);
    if (!npu_report) {
        return std::unexpected(*report + npu_report.error());
    }
    return *report + *npu_report;
}

} // namespace

int main() {
    const auto result = run();
    if (!result) {
        std::cerr << result.error() << '\n';
        return EXIT_FAILURE;
    }
    std::cout << *result;
    return EXIT_SUCCESS;
}
