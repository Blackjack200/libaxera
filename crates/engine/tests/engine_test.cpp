#include <axera/engine/engine.hpp>
#include <axera/sys/cmm.hpp>
#include <axera/sys/sys.hpp>

#include <algorithm>
#include <charconv>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <format>
#include <fstream>
#include <future>
#include <iostream>
#include <iterator>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

namespace {

using axera::Caching;
using axera::Model;
using axera::Npu;
using axera::Sys;
using axera::TensorView;
using axera::VirtualNpu;

std::string model_path() {
    const char* env = std::getenv("AXERA_TEST_MODEL");
    return env != nullptr ? std::string{env} : std::string{"/root/talos/models/compiled.axmodel"};
}

std::optional<std::vector<std::byte>> read_model() {
    std::ifstream in{model_path(), std::ios::binary};
    if (!in) {
        return std::nullopt;
    }
    std::vector<char> chars{std::istreambuf_iterator<char>{in}, {}};
    std::vector<std::byte> bytes(chars.size());
    std::ranges::transform(chars, bytes.begin(), [](char c) { return static_cast<std::byte>(c); });
    return bytes;
}

class Engine : public ::testing::Test {
protected:
    void SetUp() override {
        auto sys = Sys::acquire();
        ASSERT_TRUE(sys) << sys.error();
        auto npu = Npu::acquire(*sys, VirtualNpu::disabled);
        ASSERT_TRUE(npu) << npu.error();
        sys_.emplace(*sys);
        npu_.emplace(*npu);
    }

    std::optional<Model> load(std::string name = "libaxera_test") {
        const auto data = read_model();
        if (!data) {
            return std::nullopt;
        }
        auto model = Model::load(*npu_, *data, {.affinity = std::nullopt, .name = std::move(name)});
        EXPECT_TRUE(model) << model.error();
        return model ? std::optional{*model} : std::nullopt;
    }

    /// One uncached CMM buffer per tensor, sized as the model asks.
    std::vector<axera::UncachedBuffer> buffers_for(const std::vector<axera::TensorInfo>& tensors) {
        std::vector<axera::UncachedBuffer> out;
        for (const auto& t : tensors) {
            auto b = axera::UncachedBuffer::allocate(*sys_, t.size_bytes, "t_npu_io");
            EXPECT_TRUE(b) << b.error();
            if (b) {
                std::ranges::fill(b->bytes(), std::byte{0});
                out.push_back(*b);
            }
        }
        return out;
    }

    std::optional<Sys> sys_;
    std::optional<Npu> npu_;
};

TEST_F(Engine, RuntimeReportsItsModeAndVersion) {
    const auto mode = npu_->reported_mode();
    ASSERT_TRUE(mode) << mode.error();
    EXPECT_EQ(*mode, VirtualNpu::disabled);
    EXPECT_FALSE(npu_->version().empty());
}

TEST_F(Engine, ASecondModeWhileLiveIsAnError) {
    const auto other = Npu::acquire(*sys_, VirtualNpu::standard);
    ASSERT_FALSE(other);
    EXPECT_NE(other.error().find("already initialized"), std::string::npos) << other.error();
    const auto same = Npu::acquire(*sys_, VirtualNpu::disabled);
    EXPECT_TRUE(same) << same.error();
}

TEST_F(Engine, GarbageIsNotAModel) {
    const std::vector<std::byte> garbage(4096, std::byte{0x5A});
    EXPECT_FALSE(Model::load(*npu_, garbage));
    EXPECT_FALSE(Model::load(*npu_, {}));
}

TEST_F(Engine, ModelDescribesItsIo) {
    const auto model = load();
    if (!model) {
        GTEST_SKIP() << "no model at " << model_path();
    }
    const auto& io = model->io();
    ASSERT_FALSE(io.inputs.empty());
    ASSERT_FALSE(io.outputs.empty());
    for (const auto& t : io.inputs) {
        EXPECT_GT(t.size_bytes, 0U) << t.name;
        EXPECT_FALSE(t.shape.empty()) << t.name;
    }
    const auto data = read_model();
    const auto type = npu_->model_type(*data);
    ASSERT_TRUE(type) << type.error();
    EXPECT_EQ(*type, model->type());
    const auto cmm = model->cmm_usage();
    ASSERT_TRUE(cmm) << cmm.error();
    EXPECT_GT(*cmm, 0U);
    const auto affinity = model->affinity();
    EXPECT_TRUE(affinity) << affinity.error();
    EXPECT_FALSE(model->tools_version().empty());
}

TEST_F(Engine, RunsAnInference) {
    const auto model = load();
    if (!model) {
        GTEST_SKIP() << "no model at " << model_path();
    }
    auto context = model->create_context();
    ASSERT_TRUE(context) << context.error();
    auto inputs  = buffers_for(model->io().inputs);
    auto outputs = buffers_for(model->io().outputs);
    std::vector<TensorView> in_views;
    std::vector<TensorView> out_views;
    for (auto& b : inputs) {
        in_views.push_back(TensorView::of(b));
    }
    for (auto& b : outputs) {
        std::ranges::fill(b.bytes(), std::byte{0xEE});
        out_views.push_back(TensorView::of(b));
    }
    for (int i = 0; i < 3; ++i) {
        const auto ran = context->run(in_views, out_views);
        ASSERT_TRUE(ran) << ran.error();
    }
    // The run wrote the outputs.
    const bool written = std::ranges::any_of(outputs, [](const axera::UncachedBuffer& b) {
        return std::ranges::any_of(b.bytes(), [](std::byte x) { return x != std::byte{0xEE}; });
    });
    EXPECT_TRUE(written);
}

TEST_F(Engine, IoIsCheckedBeforeTheRun) {
    const auto model = load();
    if (!model) {
        GTEST_SKIP() << "no model at " << model_path();
    }
    auto context = model->create_context();
    ASSERT_TRUE(context) << context.error();
    auto outputs = buffers_for(model->io().outputs);
    std::vector<TensorView> out_views;
    for (auto& b : outputs) {
        out_views.push_back(TensorView::of(b));
    }
    const auto no_inputs = context->run({}, out_views);
    ASSERT_FALSE(no_inputs);
    EXPECT_NE(no_inputs.error().find("input"), std::string::npos) << no_inputs.error();

    auto tiny = axera::UncachedBuffer::allocate(*sys_, 16, "t_npu_tiny");
    ASSERT_TRUE(tiny);
    std::vector<TensorView> tiny_inputs(model->io().inputs.size(), TensorView::of(*tiny));
    const auto too_small = context->run(tiny_inputs, out_views);
    ASSERT_FALSE(too_small);
    EXPECT_NE(too_small.error().find("needs"), std::string::npos) << too_small.error();
}

TEST_F(Engine, ContextsRunIndependently) {
    const auto model = load();
    if (!model) {
        GTEST_SKIP() << "no model at " << model_path();
    }
    auto a = model->create_context();
    auto b = model->create_context();
    ASSERT_TRUE(a && b);
    auto inputs  = buffers_for(model->io().inputs);
    auto outputs = buffers_for(model->io().outputs);
    std::vector<TensorView> in_views;
    std::vector<TensorView> out_views;
    for (auto& x : inputs) {
        in_views.push_back(TensorView::of(x));
    }
    for (auto& x : outputs) {
        out_views.push_back(TensorView::of(x));
    }
    EXPECT_TRUE(a->run(in_views, out_views));
    EXPECT_TRUE(b->run(in_views, out_views));
}

// --- Beyond a single run ------------------------------------------------------------------

/// Buffers and views for one context's IO.
struct Io {
    std::vector<axera::UncachedBuffer> inputs;
    std::vector<axera::UncachedBuffer> outputs;
    std::vector<TensorView> in_views;
    std::vector<TensorView> out_views;
};

class EngineIo : public Engine {
protected:
    Io io_for(const Model& model, std::uint8_t seed) {
        Io io{buffers_for(model.io().inputs), buffers_for(model.io().outputs), {}, {}};
        for (auto& b : io.inputs) {
            std::uint8_t v = seed;
            std::ranges::generate(b.bytes(), [&v] { return std::byte{v += 37}; });
            io.in_views.push_back(TensorView::of(b));
        }
        for (auto& b : io.outputs) {
            io.out_views.push_back(TensorView::of(b));
        }
        return io;
    }

    static std::vector<std::vector<std::byte>> snapshot(const Io& io) {
        std::vector<std::vector<std::byte>> out;
        for (const auto& b : io.outputs) {
            out.emplace_back(b.bytes().begin(), b.bytes().end());
        }
        return out;
    }

    struct Blocks {
        std::size_t count;
        std::uint64_t bytes;
    };

    /// CMM blocks whose kernel label contains `model_name`. The runtime labels
    /// a model's allocations with its name (e.g. "m" and "npu_m_m"), so this
    /// counts one model's memory whatever other processes allocate meanwhile.
    static Blocks named_blocks(std::string_view model_name) {
        std::ifstream info{"/proc/ax_proc/mem_cmm_info"};
        Blocks blocks{0, 0};
        for (std::string line; std::getline(info, line);) {
            const std::size_t name_at = line.find("name=\"");
            const std::size_t len_at  = line.find("length=");
            if (line.find("|-Block:") == std::string::npos || name_at == std::string::npos
                || len_at == std::string::npos || line.find(model_name, name_at) == std::string::npos) {
                continue;
            }
            const std::string_view digits = std::string_view{line}.substr(len_at + 7);
            std::uint64_t kib             = 0;
            if (std::from_chars(std::to_address(digits.begin()), std::to_address(digits.end()), kib).ec != std::errc{}) {
                continue;
            }
            ++blocks.count;
            blocks.bytes += kib << 10U;
        }
        return blocks;
    }
};

TEST_F(EngineIo, OutputsAreDeterministicAndFollowTheInput) {
    const auto model = load();
    if (!model) {
        GTEST_SKIP() << "no model at " << model_path();
    }
    const auto context = model->create_context();
    ASSERT_TRUE(context) << context.error();
    Io io = io_for(*model, 1);
    ASSERT_TRUE(context->run(io.in_views, io.out_views));
    const auto first = snapshot(io);
    for (auto& b : io.outputs) {
        std::ranges::fill(b.bytes(), std::byte{0});
    }
    ASSERT_TRUE(context->run(io.in_views, io.out_views));
    EXPECT_EQ(snapshot(io), first) << "same input, same output";

    Io other = io_for(*model, 99);
    ASSERT_TRUE(context->run(other.in_views, other.out_views));
    EXPECT_NE(snapshot(other), first) << "a different input must change the output";
}

TEST_F(EngineIo, ContextsInTwoThreadsAgreeWithASerialRun) {
    const auto model = load();
    if (!model) {
        GTEST_SKIP() << "no model at " << model_path();
    }
    const auto reference_context = model->create_context();
    ASSERT_TRUE(reference_context);
    Io reference = io_for(*model, 5);
    ASSERT_TRUE(reference_context->run(reference.in_views, reference.out_views));
    const auto expected = snapshot(reference);

    constexpr int runs = 25;
    auto worker = [&](std::uint8_t seed) -> std::string {
        const auto context = model->create_context();
        if (!context) {
            return context.error();
        }
        Io io = io_for(*model, seed);
        for (int i = 0; i < runs; ++i) {
            for (auto& b : io.outputs) {
                std::ranges::fill(b.bytes(), std::byte{0xCD});
            }
            if (auto ran = context->run(io.in_views, io.out_views); !ran) {
                return ran.error();
            }
            if (snapshot(io) != expected) {
                return std::format("run {} differs from the serial reference", i);
            }
        }
        return {};
    };
    auto a = std::async(std::launch::async, worker, std::uint8_t{5});
    auto b = std::async(std::launch::async, worker, std::uint8_t{5});
    EXPECT_EQ(a.get(), "");
    EXPECT_EQ(b.get(), "");
}

TEST_F(EngineIo, CachedBuffersWithCallerMaintenanceWorkToo) {
    const auto model = load();
    if (!model) {
        GTEST_SKIP() << "no model at " << model_path();
    }
    const auto context = model->create_context();
    ASSERT_TRUE(context);
    Io uncached = io_for(*model, 3);
    ASSERT_TRUE(context->run(uncached.in_views, uncached.out_views));

    // As the SDK samples do: flush inputs before the run, invalidate outputs after.
    std::vector<axera::CachedBuffer> inputs;
    std::vector<axera::CachedBuffer> outputs;
    std::vector<TensorView> in_views;
    std::vector<TensorView> out_views;
    for (std::size_t i = 0; i < model->io().inputs.size(); ++i) {
        auto b = axera::CachedBuffer::allocate(*sys_, model->io().inputs[i].size_bytes, "t_npu_io");
        ASSERT_TRUE(b) << b.error();
        std::ranges::copy(uncached.inputs[i].bytes(), b->bytes().begin());
        ASSERT_TRUE(b->flush());
        inputs.push_back(*b);
    }
    for (const auto& t : model->io().outputs) {
        auto b = axera::CachedBuffer::allocate(*sys_, t.size_bytes, "t_npu_io");
        ASSERT_TRUE(b) << b.error();
        outputs.push_back(*b);
    }
    for (auto& b : inputs) {
        in_views.push_back(TensorView::of(b));
    }
    for (auto& b : outputs) {
        out_views.push_back(TensorView::of(b));
    }
    ASSERT_TRUE(context->run(in_views, out_views));
    for (std::size_t i = 0; i < outputs.size(); ++i) {
        ASSERT_TRUE(outputs[i].invalidate());
        EXPECT_TRUE(std::ranges::equal(outputs[i].bytes(), uncached.outputs[i].bytes())) << "output " << i;
    }
}

TEST_F(EngineIo, GroupsDescribeTheModelAndSingleGroupRunsAreRefused) {
    const auto model = load();
    if (!model) {
        GTEST_SKIP() << "no model at " << model_path();
    }
    const auto groups = model->groups();
    ASSERT_FALSE(groups.empty()) << "every model has at least its default IO group";
    EXPECT_EQ(groups[0].inputs.size(), model->io().inputs.size());
    EXPECT_EQ(groups[0].outputs.size(), model->io().outputs.size());

    const auto context = model->create_context();
    ASSERT_TRUE(context);
    Io io = io_for(*model, 11);
    if (groups.size() == 1) {
        // The SDK crashes on this call for single-group models; it must not be reached.
        const auto refused = context->run_group(0, io.in_views, io.out_views);
        ASSERT_FALSE(refused);
        EXPECT_NE(refused.error().find("run()"), std::string::npos) << refused.error();
    }
    const auto missing = context->run_group(groups.size(), io.in_views, io.out_views);
    ASSERT_FALSE(missing) << "a group the model does not have is an error";
    EXPECT_TRUE(context->run(io.in_views, io.out_views)) << "the context is still usable";
}

TEST_F(EngineIo, IoCountsAndSizesAreChecked) {
    const auto model = load();
    if (!model) {
        GTEST_SKIP() << "no model at " << model_path();
    }
    const auto context = model->create_context();
    ASSERT_TRUE(context);
    Io io = io_for(*model, 2);

    std::vector<TensorView> extra = io.in_views;
    extra.push_back(io.in_views.front());
    EXPECT_FALSE(context->run(extra, io.out_views)) << "one input too many";
    EXPECT_FALSE(context->run(io.in_views, {})) << "no outputs";

    auto small = axera::UncachedBuffer::allocate(*sys_, model->io().outputs.front().size_bytes - 64, "t_npu_small");
    ASSERT_TRUE(small) << small.error();
    std::vector<TensorView> short_outputs = io.out_views;
    short_outputs.front()                 = TensorView::of(*small);
    const auto ran                        = context->run(io.in_views, short_outputs);
    ASSERT_FALSE(ran) << "an output buffer 64 bytes short must be refused before the NPU writes past it";
    EXPECT_NE(ran.error().find("needs"), std::string::npos) << ran.error();

    const auto& shape = model->io().inputs.front().shape;
    ASSERT_TRUE(std::ranges::any_of(shape, [](std::int32_t size) { return size > 1; }));
    std::vector<TensorView> strided_inputs = io.in_views;
    strided_inputs.front() = TensorView::strided(io.inputs.front(), std::vector<std::int32_t>(shape.size(), INT32_MAX));
    const auto outside = context->run(strided_inputs, io.out_views);
    ASSERT_FALSE(outside);
    EXPECT_NE(outside.error().find("strides"), std::string::npos) << outside.error();

    std::vector<std::int32_t> negative(shape.size(), 0);
    negative.front() = -1;
    strided_inputs.front() = TensorView::strided(io.inputs.front(), std::move(negative));
    const auto before = context->run(strided_inputs, io.out_views);
    ASSERT_FALSE(before);
    EXPECT_NE(before.error().find("stride"), std::string::npos) << before.error();
}

TEST_F(EngineIo, ContiguousCustomStridesPreserveInference) {
    const auto model = load();
    if (!model) {
        GTEST_SKIP() << "no model at " << model_path();
    }
    const auto& tensor = model->io().inputs.front();
    if (tensor.data_type != axera::DataType::uint8) {
        GTEST_SKIP() << "the model input is not uint8";
    }
    std::vector<std::int32_t> strides(tensor.shape.size());
    std::uint64_t bytes = 1;
    for (std::size_t dimension = strides.size(); dimension-- > 0;) {
        if (tensor.shape[dimension] <= 0 || bytes > INT32_MAX) {
            GTEST_SKIP() << "the model has no representable contiguous stride";
        }
        strides[dimension] = static_cast<std::int32_t>(bytes);
        bytes *= static_cast<std::uint32_t>(tensor.shape[dimension]);
    }
    if (bytes != tensor.size_bytes) {
        GTEST_SKIP() << "the input has a non-contiguous model layout";
    }

    const auto context = model->create_context();
    ASSERT_TRUE(context) << context.error();
    Io io = io_for(*model, 7);
    ASSERT_TRUE(context->run(io.in_views, io.out_views));
    std::vector<std::vector<std::byte>> expected;
    for (const auto& output : io.outputs) {
        expected.emplace_back(output.bytes().begin(), output.bytes().end());
    }
    io.in_views.front() = TensorView::strided(io.inputs.front(), std::move(strides));
    const auto ran = context->run(io.in_views, io.out_views);
    ASSERT_TRUE(ran) << ran.error();
    for (std::size_t index = 0; index < io.outputs.size(); ++index) {
        EXPECT_TRUE(std::ranges::equal(expected[index], io.outputs[index].bytes())) << index;
    }
}

TEST_F(EngineIo, BatchOptionIsHonouredForAFixedBatchModel) {
    const auto model = load();
    if (!model) {
        GTEST_SKIP() << "no model at " << model_path();
    }
    if (model->io().batch != axera::BatchSize::fixed || model->io().max_batch != 1) {
        GTEST_SKIP() << "model is not fixed batch 1";
    }
    const auto context = model->create_context();
    ASSERT_TRUE(context);
    Io io = io_for(*model, 4);
    const auto one = context->run(io.in_views, io.out_views, {.batch = 1});
    EXPECT_TRUE(one) << one.error();

    // Buffers big enough for two images, the second half of each output guarded:
    // does batch 2 make the NPU touch it?
    std::vector<axera::UncachedBuffer> ins;
    std::vector<axera::UncachedBuffer> outs;
    std::vector<TensorView> in_views;
    std::vector<TensorView> out_views;
    for (std::size_t i = 0; i < model->io().inputs.size(); ++i) {
        auto b = axera::UncachedBuffer::allocate(*sys_, 2 * model->io().inputs[i].size_bytes, "t_npu_b2");
        ASSERT_TRUE(b) << b.error();
        std::ranges::copy(io.inputs[i].bytes(), b->bytes().begin());
        std::ranges::copy(io.inputs[i].bytes(), b->bytes().begin() + io.inputs[i].bytes().size());
        ins.push_back(*b);
        in_views.push_back(TensorView::of(ins.back()));
    }
    for (const auto& t : model->io().outputs) {
        auto b = axera::UncachedBuffer::allocate(*sys_, 2 * t.size_bytes, "t_npu_b2");
        ASSERT_TRUE(b) << b.error();
        std::ranges::fill(b->bytes(), std::byte{0xC3});
        outs.push_back(*b);
        out_views.push_back(TensorView::of(outs.back()));
    }
    // The NPU honours batch 2 even here and writes two outputs, so buffers
    // sized for one image must be refused before it runs.
    const auto overrun = context->run(io.in_views, io.out_views, {.batch = 2});
    ASSERT_FALSE(overrun) << "batch 2 into one-image buffers would let the NPU write past them";
    EXPECT_NE(overrun.error().find("2 ×"), std::string::npos) << overrun.error();
    EXPECT_FALSE(context->run(io.in_views, io.out_views, {.batch = 0}));

    const auto two = context->run(in_views, out_views, {.batch = 2});
    ASSERT_TRUE(two) << two.error();
    for (std::size_t i = 0; i < outs.size(); ++i) {
        const auto all    = outs[i].bytes();
        const auto first  = all.first(all.size() / 2);
        const auto second = all.subspan(all.size() / 2);
        EXPECT_TRUE(std::ranges::equal(first, io.outputs[i].bytes())) << "image 0 of output " << i;
        EXPECT_TRUE(std::ranges::equal(second, io.outputs[i].bytes()))
            << "image 1 of output " << i << " (same input, so the same result)";
    }
}

TEST_F(EngineIo, AffinityReadsBackWhatWasSet) {
    const auto model = load();
    if (!model) {
        GTEST_SKIP() << "no model at " << model_path();
    }
    const auto current = model->affinity();
    ASSERT_TRUE(current) << current.error();
    const auto set = model->set_affinity(*current);
    ASSERT_TRUE(set) << set.error();
    const auto again = model->affinity();
    ASSERT_TRUE(again) << again.error();
    EXPECT_EQ(*again, *current);
}

TEST_F(EngineIo, ModelCmmIsAccountedAndReturned) {
    constexpr std::string_view name = "t_npu_acct";
    {
        const auto model = load(std::string{name});
        if (!model) {
            GTEST_SKIP() << "no model at " << model_path();
        }
        const auto used = model->cmm_usage();
        ASSERT_TRUE(used) << used.error();
        const Blocks held = named_blocks(name);
        EXPECT_GT(held.count, 0U) << "the model's CMM is labelled with its name";
        EXPECT_GE(held.bytes + (64U << 10U), *used)
            << "cmm_usage (" << *used << " B) must be backed by the model's own blocks (" << held.bytes << " B)";
        const auto context = model->create_context();
        ASSERT_TRUE(context) << context.error();
    }
    EXPECT_EQ(named_blocks(name).count, 0U) << "unloading must free every block the model held";
}

TEST_F(EngineIo, RepeatedLoadRunUnloadDoesNotLeak) {
    constexpr std::string_view name = "t_npu_cycle";
    if (!load(std::string{name})) {
        GTEST_SKIP() << "no model at " << model_path();
    }
    ASSERT_EQ(named_blocks(name).count, 0U);
    for (int cycle = 0; cycle < 5; ++cycle) {
        const auto model = load(std::string{name});
        ASSERT_TRUE(model);
        const auto context = model->create_context();
        ASSERT_TRUE(context) << context.error();
        Io io = io_for(*model, static_cast<std::uint8_t>(cycle));
        ASSERT_TRUE(context->run(io.in_views, io.out_views)) << "cycle " << cycle;
        EXPECT_GT(named_blocks(name).count, 0U) << "cycle " << cycle;
    }
    EXPECT_EQ(named_blocks(name).count, 0U);
}

TEST_F(EngineIo, ModelTypeOfGarbageIsAnError) {
    const std::vector<std::byte> garbage(1024, std::byte{0x11});
    EXPECT_FALSE(npu_->model_type(garbage));
    EXPECT_FALSE(npu_->model_type({}));
}

} // namespace
