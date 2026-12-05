// IVPS feeding the NPU: the tensor IVPS writes in place must be what the
// model would get from a CPU-prepared input, and zero-copy must equal copying.

#include <axera/engine/engine.hpp>
#include <axera/frame/format.hpp>
#include <axera/frame/frame.hpp>
#include <axera/integration/npu.hpp>
#include <axera/integration/scene.hpp>
#include <axera/integration/support.hpp>
#include <axera/ivps/ivps.hpp>
#include <axera/sys/cmm.hpp>
#include <axera/sys/sys.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <optional>
#include <string>
#include <vector>

#include <gtest/gtest.h>

namespace {

namespace ai   = axera::integration;
namespace ivps = axera::ivps;

constexpr ai::Size kCamera{1280, 720};

std::string model_path() {
    const char* env = std::getenv("AXERA_TEST_MODEL");
    return env != nullptr ? std::string{env} : std::string{"/root/talos/models/compiled.axmodel"};
}

/// YCbCr -> RGB with BT.601 coefficients, full (JPEG) or limited (studio) range.
enum class Range : std::uint8_t { full, limited };

std::array<double, 3> to_rgb(double y, double cb, double cr, Range range) {
    const double u = cb - 128.0;
    const double v = cr - 128.0;
    if (range == Range::full) {
        return {y + 1.402 * v, y - 0.344136 * u - 0.714136 * v, y + 1.772 * u};
    }
    const double l = 1.164 * (y - 16.0);
    return {l + 1.596 * v, l - 0.392 * u - 0.813 * v, l + 2.017 * u};
}

class Npu : public ::testing::Test {
protected:
    void SetUp() override {
        if (!std::filesystem::exists(model_path())) {
            GTEST_SKIP() << "no model at " << model_path();
        }
        auto sys = axera::Sys::acquire();
        ASSERT_TRUE(sys) << sys.error();
        sys_.emplace(*sys);
        auto ivp = ivps::Ivps::acquire(*sys_);
        ASSERT_TRUE(ivp) << ivp.error();
        ivps_.emplace(*ivp);
        auto npu = axera::Npu::acquire(*sys_, axera::VirtualNpu::disabled);
        ASSERT_TRUE(npu) << npu.error();
        const auto bytes = ai::read_file(model_path());
        ASSERT_TRUE(bytes) << bytes.error();
        auto model = axera::Model::load(*npu, *bytes, {.name = "e2e_npu_test"});
        ASSERT_TRUE(model) << model.error();
        model_.emplace(*model);
        ASSERT_EQ(model_->io().inputs.size(), 1U);
        auto input = ai::ModelInput::of(model_->io().inputs[0]);
        ASSERT_TRUE(input) << input.error();
        input_.emplace(*input);
        auto context = model_->create_context();
        ASSERT_TRUE(context) << context.error();
        context_.emplace(*context);
    }

    /// IVPS resize + csc of scene frame `k` straight into `tensor`'s memory.
    void prepare(axera::UncachedBuffer& tensor, std::uint32_t k) {
        const auto layout = axera::ImageLayout::with_stride(input_->format(), input_->size().width, input_->size().height,
                                                            input_->size().width);
        ASSERT_TRUE(layout);
        ASSERT_EQ(layout->total_bytes(), input_->bytes());
        auto target = axera::Frame::in_buffer(*sys_, tensor, *layout);
        ASSERT_TRUE(target) << target.error();
        const auto camera = ai::painted(*sys_, ai::Scene::waves(kCamera), k, kCamera, "e2e_npu_camera");
        ASSERT_TRUE(camera) << camera.error();
        if (input_->format() == axera::PixelFormat::yuv420_semiplanar) {
            ASSERT_TRUE(ivps_->tdp().crop_resize(*camera, *target, ivps::AspectRatio::stretch()));
            return;
        }
        auto resized = ai::nv12_frame(*sys_, input_->size(), "e2e_npu_resized");
        ASSERT_TRUE(resized) << resized.error();
        const auto scaled = ivps_->tdp().crop_resize(*camera, *resized, ivps::AspectRatio::stretch());
        ASSERT_TRUE(scaled) << scaled.error();
        const auto converted = ivps_->tdp().csc(*resized, *target);
        ASSERT_TRUE(converted) << converted.error();
    }

    /// Output 0 of a run on `input`.
    template <axera::Caching C>
    std::vector<double> infer(axera::CmmBuffer<C>& input) {
        std::vector<axera::CachedBuffer> outputs;
        std::vector<axera::TensorView> views;
        for (const auto& t : model_->io().outputs) {
            auto b = axera::CachedBuffer::allocate(*sys_, t.size_bytes, "e2e_npu_output");
            EXPECT_TRUE(b) << b.error();
            if (!b) {
                return {};
            }
            outputs.push_back(*b);
        }
        for (auto& b : outputs) {
            views.push_back(axera::TensorView::of(b));
        }
        const std::vector<axera::TensorView> in{axera::TensorView::of(input)};
        const auto ran = context_->run(in, views);
        EXPECT_TRUE(ran) << ran.error();
        EXPECT_TRUE(outputs[0].invalidate()); // drop stale lines before the CPU reads the NPU's result
        const auto values = ai::elements(model_->io().outputs[0], std::as_const(outputs[0]).bytes());
        EXPECT_TRUE(values) << values.error();
        return values ? *values : std::vector<double>{};
    }

    std::optional<axera::Sys> sys_;
    std::optional<ivps::Ivps> ivps_;
    std::optional<axera::Model> model_;
    std::optional<ai::ModelInput> input_;
    std::optional<axera::ModelContext> context_;
};

TEST_F(Npu, ZeroCopyInputEqualsACopiedInput) {
    auto tensor = axera::UncachedBuffer::allocate(*sys_, input_->bytes(), "e2e_npu_input");
    ASSERT_TRUE(tensor) << tensor.error();
    prepare(*tensor, 3);
    const std::vector<double> in_place = infer(*tensor);

    auto copy = axera::CachedBuffer::allocate(*sys_, input_->bytes(), "e2e_npu_input_copy");
    ASSERT_TRUE(copy) << copy.error();
    std::ranges::copy(std::as_const(*tensor).bytes(), copy->bytes().begin());
    ASSERT_TRUE(copy->flush()); // cached: write the copy back before the NPU reads it
    const std::vector<double> copied = infer(*copy);
    ASSERT_FALSE(in_place.empty());
    EXPECT_EQ(in_place, copied) << "the NPU saw different inputs";
    EXPECT_EQ(infer(*tensor), in_place) << "inference is deterministic";
}

TEST_F(Npu, IvpsPreparedInputAgreesWithTheCpuPreparedOne) {
    if (input_->format() != axera::PixelFormat::rgb888 && input_->format() != axera::PixelFormat::bgr888) {
        GTEST_SKIP() << "the CPU reference covers packed RGB models";
    }
    auto tensor = axera::UncachedBuffer::allocate(*sys_, input_->bytes(), "e2e_npu_input");
    ASSERT_TRUE(tensor) << tensor.error();
    constexpr std::uint32_t k = 5;
    prepare(*tensor, k);

    // The scene, evaluated at the model's pixel centres and converted on the CPU.
    const ai::Scene scene = ai::Scene::waves(kCamera);
    const std::uint32_t w = input_->size().width;
    const std::uint32_t h = input_->size().height;
    const auto ivps_bytes = std::as_const(*tensor).bytes();
    // mad[range][order]: order 0 = bytes R,G,B; 1 = B,G,R.
    std::array<std::array<double, 2>, 2> mad{};
    // cpu_inputs[range]: the CPU-prepared tensor for each range.
    std::array<std::vector<std::byte>, 2> cpu_inputs{std::vector<std::byte>(input_->bytes()),
                                                     std::vector<std::byte>(input_->bytes())};
    for (std::uint32_t r = 0; r < h; ++r) {
        const double sy = ai::to_source(r, h, kCamera.height);
        for (std::uint32_t c = 0; c < w; ++c) {
            const double sx   = ai::to_source(c, w, kCamera.width);
            const double y    = std::round(scene.luma(sx, sy, k));
            const std::size_t px = (std::size_t{r} * w + c) * 3;
            for (const Range range : {Range::full, Range::limited}) {
                const auto rgb = to_rgb(y, ai::Scene::cb(sx, sy), ai::Scene::cr(sx, sy), range);
                const auto ri  = static_cast<std::size_t>(range);
                for (std::size_t ch = 0; ch < 3; ++ch) {
                    const double want = std::clamp(std::round(rgb[ch]), 0.0, 255.0);
                    mad[ri][0] += std::abs(std::to_integer<int>(ivps_bytes[px + ch]) - want);
                    mad[ri][1] += std::abs(std::to_integer<int>(ivps_bytes[px + 2 - ch]) - want);
                    // The CPU input in the byte order the model's format holds.
                    const std::size_t at = input_->format() == axera::PixelFormat::rgb888 ? px + 2 - ch : px + ch;
                    cpu_inputs[ri][at]   = ai::to_sample(rgb[ch]);
                }
            }
        }
    }
    const double n = 3.0 * w * h;
    for (auto& per_range : mad) {
        for (double& m : per_range) {
            m /= n;
        }
    }
    std::cout << "TDP csc vs CPU BT.601: full range MAD R,G,B-order " << mad[0][0] << " B,G,R-order " << mad[0][1]
              << "; limited range R,G,B-order " << mad[1][0] << " B,G,R-order " << mad[1][1] << '\n';
    // The SDK names packed formats by register order: rgb888 holds B, G, R.
    const bool bgr_bytes = input_->format() == axera::PixelFormat::rgb888;
    const std::size_t order = bgr_bytes ? 1 : 0;
    const std::size_t best_range = mad[0][order] <= mad[1][order] ? 0 : 1;
    EXPECT_LT(mad[best_range][order], 4.0) << "IVPS output differs from the scene in the expected byte order";
    EXPECT_GT(mad[best_range][1 - order], mad[best_range][order] + 2.0) << "the opposite byte order fits as well";

    // The model's verdicts on both inputs.
    const std::vector<double> from_ivps = infer(*tensor);
    auto cpu = axera::CachedBuffer::allocate(*sys_, input_->bytes(), "e2e_npu_cpu_input");
    ASSERT_TRUE(cpu) << cpu.error();
    std::ranges::copy(cpu_inputs[best_range], cpu->bytes().begin());
    ASSERT_TRUE(cpu->flush());
    const std::vector<double> from_cpu = infer(*cpu);
    ASSERT_EQ(from_ivps.size(), from_cpu.size());
    const double similarity = ai::cosine(from_ivps, from_cpu);
    std::cout << "NPU output cosine similarity, IVPS-prepared vs CPU-prepared input: " << similarity << '\n';
    EXPECT_GT(similarity, 0.99);
}

// --- ModelInput::of, no model or board needed ---------------------------------------------------

axera::TensorInfo tensor(std::vector<std::int32_t> shape, axera::TensorLayout layout, axera::DataType data_type,
                         std::optional<axera::ColorSpace> color_space, std::uint32_t size_bytes) {
    return {.name               = "t",
            .shape              = std::move(shape),
            .layout             = layout,
            .memory             = axera::TensorMemory::physical,
            .data_type          = data_type,
            .color_space        = color_space,
            .size_bytes         = size_bytes,
            .quantization_value = 0,
            .strides            = std::nullopt};
}

TEST(ModelInputOf, AcceptsAWellFormedRgbTensor) {
    const auto in = ai::ModelInput::of(
        tensor({1, 480, 640, 3}, axera::TensorLayout::nhwc, axera::DataType::uint8, axera::ColorSpace::rgb, 640 * 480 * 3));
    ASSERT_TRUE(in) << in.error();
    EXPECT_EQ(in->size(), (ai::Size{640, 480}));
    EXPECT_EQ(in->format(), axera::PixelFormat::bgr888); // rgb color space -> bgr888 bytes, see the byte-order note
    EXPECT_EQ(in->bytes(), 640U * 480U * 3U);
}

TEST(ModelInputOf, RejectsNchwLayout) {
    EXPECT_FALSE(ai::ModelInput::of(
        tensor({1, 3, 480, 640}, axera::TensorLayout::nchw, axera::DataType::uint8, axera::ColorSpace::rgb, 640 * 480 * 3)));
}

TEST(ModelInputOf, RejectsANonImageRank) {
    EXPECT_FALSE(ai::ModelInput::of(
        tensor({1, 100}, axera::TensorLayout::nhwc, axera::DataType::uint8, std::nullopt, 100)));
}

TEST(ModelInputOf, RejectsAFloatTensor) {
    EXPECT_FALSE(ai::ModelInput::of(tensor({1, 480, 640, 3}, axera::TensorLayout::nhwc, axera::DataType::float32,
                                          axera::ColorSpace::rgb, 640 * 480 * 3 * 4)));
}

TEST(ModelInputOf, RejectsAMismatchedByteCount) {
    // One byte short of 640x480x3.
    EXPECT_FALSE(ai::ModelInput::of(tensor({1, 480, 640, 3}, axera::TensorLayout::nhwc, axera::DataType::uint8,
                                          axera::ColorSpace::rgb, 640 * 480 * 3 - 1)));
}

TEST(ModelInputOf, RejectsAColorSpaceWithNoIvpsFormat) {
    EXPECT_FALSE(ai::ModelInput::of(
        tensor({1, 480, 640, 4}, axera::TensorLayout::nhwc, axera::DataType::uint8, axera::ColorSpace::rgba, 640 * 480 * 4)));
}

TEST(ModelInputOf, Nv12AcceptsBothThePictureAndThePlanarShape) {
    // [1, H, W, 3]: an H-row picture.
    const auto picture = ai::ModelInput::of(
        tensor({1, 480, 640, 3}, axera::TensorLayout::nhwc, axera::DataType::uint8, axera::ColorSpace::nv12, 640 * 480 * 3 / 2));
    ASSERT_TRUE(picture) << picture.error();
    EXPECT_EQ(picture->size(), (ai::Size{640, 480}));

    // [1, 3H/2, W, 1]: the planes stacked into the row dimension.
    const auto planar = ai::ModelInput::of(tensor({1, 720, 640, 1}, axera::TensorLayout::nhwc, axera::DataType::uint8,
                                                  axera::ColorSpace::nv12, 640 * 720));
    ASSERT_TRUE(planar) << planar.error();
    EXPECT_EQ(planar->size(), (ai::Size{640, 480}));
    EXPECT_EQ(planar->bytes(), picture->bytes());
}

} // namespace
