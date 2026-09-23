// Decode one JPEG file to NV12 with the hardware decoder, and optionally
// write the picture as raw NV12.
//
//   axera_vdec_decode_jpeg <in.jpg> [out.nv12]

#include <axera/frame/frame.hpp>
#include <axera/sys/cmm.hpp>
#include <axera/sys/sys.hpp>
#include <axera/vdec/types.hpp>
#include <axera/vdec/vdec.hpp>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <expected>
#include <format>
#include <fstream>
#include <iostream>
#include <iterator>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace {

namespace vdec = axera::vdec;

std::expected<std::string, std::string> run(std::string_view in_path, std::optional<std::string_view> out_path) {
    std::ifstream in{std::string{in_path}, std::ios::binary};
    if (!in) {
        return std::unexpected(std::format("cannot read {}", in_path));
    }
    const std::vector<char> file{std::istreambuf_iterator<char>{in}, std::istreambuf_iterator<char>{}};
    if (file.empty()) {
        return std::unexpected(std::format("{} is empty", in_path));
    }

    const auto sys = axera::Sys::acquire();
    if (!sys) {
        return std::unexpected(sys.error());
    }
    const auto decoder = vdec::Vdec::acquire(*sys);
    if (!decoder) {
        return std::unexpected(decoder.error());
    }
    // The decoder reads the JPEG by physical address: stage it in CMM,
    // exactly the image's bytes.
    auto jpeg = axera::CachedBuffer::allocate(*sys, static_cast<std::uint32_t>(file.size()), "example_decode_jpeg");
    if (!jpeg) {
        return std::unexpected(jpeg.error());
    }
    std::ranges::transform(file, jpeg->bytes().begin(), [](char c) { return static_cast<std::byte>(c); });
    if (auto ok = jpeg->flush(); !ok) {
        return std::unexpected(ok.error());
    }
    const auto size = vdec::jpeg_size(std::as_const(*jpeg).bytes());
    if (!size) {
        return std::unexpected(std::format("{} is not a baseline or progressive JPEG", in_path));
    }
    const auto out = axera::CachedBuffer::allocate(*sys, vdec::jpeg_output_bytes(*size), "example_decode_jpeg_out");
    if (!out) {
        return std::unexpected(out.error());
    }
    const auto picture = decoder->decode_jpeg(*jpeg, *out);
    if (!picture) {
        return std::unexpected(picture.error());
    }

    // The decoder wrote the pixels; the frame's planes are views of `out`.
    auto planes = picture->map_planes<axera::Caching::cached>();
    if (!planes) {
        return std::unexpected(planes.error());
    }
    double sum = 0;
    std::optional<std::ofstream> dump;
    if (out_path) {
        dump.emplace(std::string{*out_path}, std::ios::binary);
    }
    for (std::size_t i = 0; i < planes->size(); ++i) {
        if (auto ok = (*planes)[i].invalidate(); !ok) {
            return std::unexpected(ok.error());
        }
        const auto bytes        = std::as_const((*planes)[i]).bytes();
        const std::size_t pitch = picture->planes()[i].stride;
        const std::size_t rows  = i == 0 ? picture->height() : picture->height() / 2;
        for (std::size_t r = 0; r < rows; ++r) {
            const auto row = bytes.subspan(r * pitch, picture->width());
            if (dump) {
                dump->write(reinterpret_cast<const char*>(row.data()), static_cast<std::streamsize>(row.size()));
            }
            if (i == 0) {
                for (const std::byte b : row) {
                    sum += std::to_integer<int>(b);
                }
            }
        }
    }
    std::string report = std::format("{}: {}x{} JPEG, {} B -> NV12 (stride {}), mean luma {:.1f}\n", in_path,
                                     size->width, size->height, file.size(), picture->planes()[0].stride,
                                     sum / (static_cast<double>(picture->width()) * picture->height()));
    if (out_path) {
        report += std::format("raw NV12 written to {}\n", *out_path);
    }
    return report;
}

/// The one place `argv` becomes a sized view.
std::span<char* const> arguments(int argc, char** argv) noexcept {
#pragma clang unsafe_buffer_usage begin
    return {argv, static_cast<std::size_t>(argc)};
#pragma clang unsafe_buffer_usage end
}

} // namespace

int main(int argc, char** argv) {
    const auto args = arguments(argc, argv);
    if (args.size() < 2) {
        std::cerr << "usage: axera_vdec_decode_jpeg <in.jpg> [out.nv12]\n";
        return EXIT_FAILURE;
    }
    const auto result = run(args[1], args.size() > 2 ? std::optional<std::string_view>{args[2]} : std::nullopt);
    if (!result) {
        std::cerr << result.error() << '\n';
        return EXIT_FAILURE;
    }
    std::cout << *result;
    return EXIT_SUCCESS;
}
