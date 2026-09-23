#include <axera/dma/dma.hpp>
#include <axera/sys/cmm.hpp>
#include <axera/sys/status.hpp>
#include <axera/sys/timeout.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <format>
#include <iterator>
#include <list>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include <ax_dmadim_api.h>
#include <ax_dmaxor_api.h>

namespace axera::dma {

namespace {

static_assert(AX_DMADIM_1D == 0 && AX_DMADIM_2D == 1 && AX_DMADIM_3D == 2 && AX_DMADIM_4D == 3,
              "box dimensionality maps onto the transfer mode by addition");
static_assert(static_cast<int>(Swap::none) == AX_DMADIM_ENDIAN_DEF);
static_assert(static_cast<int>(Swap::bytes_in_u32) == AX_DMADIM_ENDIAN_32);
static_assert(static_cast<int>(Swap::bytes_in_u16) == AX_DMADIM_ENDIAN_16);
static_assert(Xor::max_sources == std::extent_v<decltype(AX_DMAXOR_DESC_XOR_T::u64PhySrcBuf)>);

[[nodiscard]] AX_U64 bus(PhysAddr addr) noexcept { return std::to_underlying(addr); }

[[nodiscard]] AX_DMADIM_XFER_MODE_E box_mode(std::size_t dimensions) noexcept {
    return static_cast<AX_DMADIM_XFER_MODE_E>(AX_DMADIM_1D + static_cast<int>(dimensions));
}

/// Bytes per word `swap` reverses; every run must be a multiple of it.
[[nodiscard]] std::uint32_t swap_word(Swap swap) noexcept {
    switch (swap) {
    case Swap::none: return 1;
    case Swap::bytes_in_u32: return 4;
    case Swap::bytes_in_u16: return 2;
    }
    return 1;
}

} // namespace

// --- Regions ---------------------------------------------------------------------------

/// Cache maintenance around a transfer; nothing to do for uncached memory.
struct RegionCache {
    [[nodiscard]] static std::expected<void, std::string> flush(const Region& region) {
        if (const auto* cached = std::get_if<CachedBuffer>(&region.memory_)) {
            return cached->flush();
        }
        return {};
    }

    [[nodiscard]] static std::expected<void, std::string> invalidate(const Region& region) {
        if (const auto* cached = std::get_if<CachedBuffer>(&region.memory_)) {
            return cached->invalidate();
        }
        return {};
    }
};

namespace {

[[nodiscard]] std::expected<void, std::string> flush_all(std::span<const Region> regions) {
    for (const Region& region : regions) {
        if (auto ok = RegionCache::flush(region); !ok) {
            return ok;
        }
    }
    return {};
}

[[nodiscard]] std::expected<void, std::string> invalidate_all(std::span<const Region> regions) {
    for (const Region& region : regions) {
        if (auto ok = RegionCache::invalidate(region); !ok) {
            return ok;
        }
    }
    return {};
}

/// Run a blocking SDK transfer reading `reads` and writing `writes`, with the
/// cache maintenance of both.
template <typename Transfer>
[[nodiscard]] std::expected<void, std::string>
    blocking(std::span<const Region> reads, std::span<const Region> writes, Transfer&& transfer) {
    if (auto ok = flush_all(reads); !ok) {
        return ok;
    }
    if (auto ok = flush_all(writes); !ok) {
        return ok;
    }
    if (auto ok = std::forward<Transfer>(transfer)(); !ok) {
        return ok;
    }
    return invalidate_all(writes);
}

} // namespace

PhysAddr Region::phys() const noexcept {
    return std::visit([](const auto& buffer) { return buffer.phys(); }, memory_);
}

std::uint32_t Region::size() const noexcept {
    // CmmBuffer sizes fit in 32 bits (allocation takes a u32).
    return std::visit([](const auto& buffer) { return static_cast<std::uint32_t>(buffer.size()); }, memory_);
}

std::optional<Region> Region::slice(std::size_t offset, std::size_t length) const {
    return std::visit(
        [&](const auto& buffer) -> std::optional<Region> {
            return buffer.slice(offset, length).transform([](const auto& part) { return Region::of(part); });
        },
        memory_);
}

// --- Transfer descriptions --------------------------------------------------------------

std::optional<Copy> Copy::of(const Region& source, const Region& destination) {
    if (destination.size() < source.size()) {
        return std::nullopt;
    }
    return Copy{source, destination};
}

struct BoxAccess {
    [[nodiscard]] static std::span<const BoxCopy::Dimension> dimensions(const BoxCopy& box) noexcept {
        return std::span{box.dimensions_}.first(box.dimension_count_);
    }
};

std::optional<BoxCopy> BoxCopy::of(const Extent& extent, const Region& source, const Pitch& source_pitch,
                                   const Region& destination, const Pitch& destination_pitch) {
    // Each dimension of more than one element must step past everything
    // inside it (no two elements of the box share a byte), and the box must
    // end inside its region.
    const auto lays_out = [&extent](const Pitch& pitch, const Region& region) {
        std::uint64_t span = extent.width();
        for (const auto [count, stride] : {std::pair{extent.rows(), pitch.row}, std::pair{extent.planes(), pitch.plane},
                                           std::pair{extent.blocks(), pitch.block}}) {
            if (count > 1) {
                if (stride < span) {
                    return false;
                }
                span += std::uint64_t{count - 1} * stride;
            }
        }
        return span <= region.size();
    };
    if (!lays_out(source_pitch, source) || !lays_out(destination_pitch, destination)) {
        return std::nullopt;
    }

    std::array<Dimension, 3> dimensions{};
    std::size_t count = 0;
    for (const Dimension& d : {Dimension{extent.rows(), source_pitch.row, destination_pitch.row},
                               Dimension{extent.planes(), source_pitch.plane, destination_pitch.plane},
                               Dimension{extent.blocks(), source_pitch.block, destination_pitch.block}}) {
        if (d.count > 1) {
            std::span{dimensions}[count++] = d;
        }
    }
    return BoxCopy{extent, source, destination, dimensions, count};
}

std::optional<Xor> Xor::of(const Region& destination, std::span<const Region> sources) {
    if (sources.size() < min_sources || sources.size() > max_sources || destination.size() == 0
        || destination.size() % granule != 0
        || std::ranges::any_of(sources, [&](const Region& s) { return s.size() < destination.size(); })) {
        return std::nullopt;
    }
    return Xor{destination, std::vector<Region>(sources.begin(), sources.end())};
}

namespace {

[[nodiscard]] AX_DMADIM_DESC_T to_sdk(const Copy& copy) noexcept {
    return {bus(copy.source().phys()), bus(copy.destination().phys()), copy.source().size()};
}

/// The engine's description of a box of at least one dimension.
[[nodiscard]] AX_DMADIM_DESC_XD_T to_sdk_xd(const BoxCopy& box) noexcept {
    AX_DMADIM_DESC_XD_T desc{};
    desc.tSrcInfo.u64PhyAddr = bus(box.source().phys());
    desc.tDstInfo.u64PhyAddr = bus(box.destination().phys());
    desc.tSrcInfo.u32Imgw    = box.extent().width();
    desc.tDstInfo.u32Imgw    = box.extent().width();
    const std::span tiles{desc.u16Ntiles};
    const std::span src_stride{desc.tSrcInfo.u32Stride};
    const std::span dst_stride{desc.tDstInfo.u32Stride};
    std::ranges::fill(tiles, AX_U16{1});
    std::size_t i = 0;
    for (const auto& d : BoxAccess::dimensions(box)) {
        tiles[i]      = static_cast<AX_U16>(d.count); // <= Extent::max_count
        src_stride[i] = d.source_stride;
        dst_stride[i] = d.destination_stride;
        ++i;
    }
    return desc;
}

/// A box without dimensions is one run of `width` bytes.
[[nodiscard]] AX_DMADIM_DESC_T to_sdk_run(const BoxCopy& box) noexcept {
    return {bus(box.source().phys()), bus(box.destination().phys()), box.extent().width()};
}

} // namespace

// --- Blocking transfers -----------------------------------------------------------------

std::expected<void, std::string> copy(const Copy& copy) {
    const std::array reads{copy.source()};
    const std::array writes{copy.destination()};
    return blocking(reads, writes, [&] {
        return check_status("AX_DMA_MemCopy", AX_DMA_MemCopy(bus(copy.destination().phys()),
                                                             bus(copy.source().phys()), copy.source().size()));
    });
}

std::expected<void, std::string> copy(const BoxCopy& box) {
    const std::array reads{box.source()};
    const std::array writes{box.destination()};
    return blocking(reads, writes, [&] {
        if (box.dimensions() == 0) {
            const AX_DMADIM_DESC_T run = to_sdk_run(box);
            return check_status("AX_DMA_MemCopy", AX_DMA_MemCopy(run.u64PhyDst, run.u64PhySrc, run.u32Size));
        }
        return check_status("AX_DMA_MemCopyXD", AX_DMA_MemCopyXD(to_sdk_xd(box), box_mode(box.dimensions())));
    });
}

std::expected<void, std::string> fill(const Region& destination, std::uint8_t value) {
    const std::array writes{destination};
    return blocking({}, writes, [&] {
        return check_status("AX_DMA_MemSet", AX_DMA_MemSet(bus(destination.phys()), value, destination.size()));
    });
}

std::expected<std::uint32_t, std::string> checksum(const Region& region) {
    const std::array reads{region};
    AX_U32 sum = 0;
    return blocking(reads, {}, [&] {
               return check_status("AX_DMA_CheckSum", AX_DMA_CheckSum(&sum, bus(region.phys()), region.size()));
           })
        .transform([&] { return std::uint32_t{sum}; });
}

// --- Channels ---------------------------------------------------------------------------

namespace detail {

enum class Engine : std::uint8_t { dim, xor_engine };

struct JobState {
    std::size_t outstanding = 0; // batches started and not yet called back
    bool sealed   = false;       // every batch has been handed to the engine
    bool finished = false;
    std::optional<std::string> error = std::nullopt;
    std::vector<Region> touched;  // alive until finished
    std::vector<Region> written;  // invalidated when finished
};

using Descriptors = std::variant<std::vector<AX_DMADIM_DESC_T>, std::vector<AX_DMADIM_DESC_XD_T>,
                                 std::vector<AX_DMAXOR_DESC_MEM_T>, std::vector<AX_DMAXOR_DESC_XOR_T>>;

/// One SDK message. Lives in its channel's in-flight list, at a stable
/// address the completion callback is given, until that callback.
struct Submission {
    struct ChannelCore* core;
    std::shared_ptr<JobState> job;
    Descriptors descriptors;     // the SDK may read these until completion
    std::int32_t mode;           // AX_DMADIM_XFER_MODE_E or AX_DMA_XFER_MODE_E
    AX_DMADIM_ENDIAN_E endian;
    std::list<Submission>::iterator self{};
};

struct ChannelCore {
    ChannelCore(Engine engine, std::int32_t handle) noexcept : engine{engine}, handle{handle} {}

    ChannelCore(const ChannelCore&)            = delete;
    ChannelCore& operator=(const ChannelCore&) = delete;

    // Never close under a transfer: the memory it writes is only kept alive
    // until its callback, and closing a busy channel is unmeasured ground.
    ~ChannelCore() {
        std::unique_lock lock{mutex};
        progress.wait(lock, [this] { return in_flight.empty(); });
        lock.unlock();
        switch (engine) {
        case Engine::dim:
            if (const std::int32_t status = AX_DMADIM_Close(handle); status != 0) {
                report_teardown_failure("AX_DMADIM_Close", status);
            }
            break;
        case Engine::xor_engine:
            if (const std::int32_t status = AX_DMAXOR_Close(handle); status != 0) {
                report_teardown_failure("AX_DMAXOR_Close", status);
            }
            break;
        }
    }

    const Engine engine;
    const std::int32_t handle;
    std::mutex mutex;
    std::condition_variable progress;
    std::list<Submission> in_flight;
};

} // namespace detail

namespace {

using detail::ChannelCore;
using detail::Descriptors;
using detail::Engine;
using detail::JobState;
using detail::Submission;

/// With the channel lock held: the job has nothing left to wait for.
void settle(JobState& job) {
    if (auto ok = invalidate_all(job.written); !ok && !job.error) {
        job.error = std::move(ok).error();
    }
    job.finished = true;
    job.touched.clear();
    job.written.clear();
}

/// Completion of one SDK message, on the SDK's callback thread. The status
/// the SDK passes carries nothing (all fields zero on AX650, measured).
void complete(void* arg) noexcept {
    auto& submission  = *static_cast<Submission*>(arg);
    ChannelCore& core = *submission.core;
    const std::scoped_lock lock{core.mutex};
    const std::shared_ptr<JobState> job = submission.job;
    core.in_flight.erase(submission.self); // `submission` is gone from here on
    --job->outstanding;
    if (job->sealed && job->outstanding == 0) {
        settle(*job);
    }
    core.progress.notify_all();
}

void on_dim_done(AX_DMADIM_XFER_STAT_T* /*status*/, AX_VOID* arg) { complete(arg); }
void on_xor_done(AX_DMAXOR_XFER_STAT_T* /*status*/, AX_VOID* arg) { complete(arg); }

[[nodiscard]] std::uint32_t descriptor_count(const Descriptors& descriptors) noexcept {
    return std::visit([](const auto& v) { return static_cast<std::uint32_t>(v.size()); }, descriptors);
}

[[nodiscard]] AX_VOID* descriptor_data(Descriptors& descriptors) noexcept {
    return std::visit([](auto& v) -> AX_VOID* { return v.data(); }, descriptors);
}

/// `AX_*_Cfg` + `AX_*_Start` of one message; the callback fires once it has
/// been transferred.
[[nodiscard]] std::expected<void, std::string> start_one(ChannelCore& core, Submission& submission) {
    const std::uint32_t count = descriptor_count(submission.descriptors);
    switch (core.engine) {
    case Engine::dim: {
        AX_DMADIM_MSG_T msg{};
        msg.u32DescNum  = count;
        msg.eEndian     = submission.endian;
        msg.pDescBuf    = descriptor_data(submission.descriptors);
        msg.pfnCallBack = on_dim_done;
        msg.pCbArg      = &submission;
        msg.eDmaMode    = static_cast<AX_DMADIM_XFER_MODE_E>(submission.mode);
        const AX_S32 id = AX_DMADIM_Cfg(core.handle, &msg);
        if (id < 1) {
            return std::unexpected(call_failed("AX_DMADIM_Cfg", id));
        }
        return check_status("AX_DMADIM_Start", AX_DMADIM_Start(core.handle, id));
    }
    case Engine::xor_engine: {
        AX_DMAXOR_MSG_T msg{};
        msg.u32DescNum  = count;
        msg.pDescBuf    = descriptor_data(submission.descriptors);
        msg.pfnCallBack = on_xor_done;
        msg.pCbArg      = &submission;
        msg.eDmaMode    = static_cast<AX_DMA_XFER_MODE_E>(submission.mode);
        const AX_S32 id = AX_DMAXOR_Cfg(core.handle, &msg);
        if (id < 1) {
            return std::unexpected(call_failed("AX_DMAXOR_Cfg", id));
        }
        return check_status("AX_DMAXOR_Start", AX_DMAXOR_Start(core.handle, id));
    }
    }
    return std::unexpected(std::string{"unknown DMA engine"});
}

struct Batch {
    Descriptors descriptors;
    std::int32_t mode;
    AX_DMADIM_ENDIAN_E endian = AX_DMADIM_ENDIAN_DEF;
};

/// Hand `batches` to the engine as one job touching `touched` and writing
/// `written`.
[[nodiscard]] std::expected<std::shared_ptr<JobState>, std::string> start(
    const std::shared_ptr<ChannelCore>& core, std::vector<Batch> batches, std::vector<Region> touched,
    std::vector<Region> written) {
    if (batches.empty()) {
        return std::unexpected(std::string{"empty DMA batch"});
    }
    if (auto ok = flush_all(touched); !ok) {
        return std::unexpected(std::move(ok).error());
    }
    auto job     = std::make_shared<JobState>();
    job->touched = std::move(touched);
    job->written = std::move(written);

    std::optional<std::string> failure;
    for (Batch& batch : batches) {
        Submission* submission = nullptr;
        {
            const std::scoped_lock lock{core->mutex};
            core->in_flight.push_back(
                Submission{core.get(), job, std::move(batch.descriptors), batch.mode, batch.endian});
            submission       = &core->in_flight.back();
            submission->self = std::prev(core->in_flight.end());
            ++job->outstanding;
        }
        // Not under the lock: the callback takes it.
        if (auto ok = start_one(*core, *submission); !ok) {
            const std::scoped_lock lock{core->mutex};
            core->in_flight.erase(submission->self); // rejected: no callback will come
            --job->outstanding;
            failure = std::move(ok).error();
            break;
        }
    }

    const std::scoped_lock lock{core->mutex};
    job->sealed = true;
    if (failure) {
        // Batches already started stay tracked by the channel (with their
        // memory) until they complete; the caller gets no job for them.
        job->error = failure;
    }
    if (job->outstanding == 0) {
        settle(*job);
    }
    core->progress.notify_all();
    if (failure) {
        return std::unexpected(std::move(*failure));
    }
    return job;
}

} // namespace

std::expected<Progress, std::string> Job::wait(Timeout timeout) const {
    std::unique_lock lock{channel_->mutex};
    const auto finished = [this] { return state_->finished; };
    const std::int32_t ms = timeout.sdk_milliseconds();
    if (ms < 0) {
        channel_->progress.wait(lock, finished);
    } else if (ms > 0) {
        channel_->progress.wait_for(lock, std::chrono::milliseconds{ms}, finished);
    }
    if (!state_->finished) {
        return Progress::running;
    }
    if (state_->error) {
        return std::unexpected(*state_->error);
    }
    return Progress::finished;
}

// --- DMADIM -----------------------------------------------------------------------------

std::expected<DimChannel, std::string> DimChannel::open() {
    const AX_S32 handle = AX_DMADIM_Open(AX_FALSE); // completion by callback
    if (handle < 0) {
        return std::unexpected(call_failed("AX_DMADIM_Open", handle));
    }
    return DimChannel{std::make_shared<ChannelCore>(Engine::dim, handle)};
}

namespace {

[[nodiscard]] AX_DMADIM_ENDIAN_E to_sdk(Swap swap) noexcept { return static_cast<AX_DMADIM_ENDIAN_E>(swap); }

} // namespace

std::expected<Job, std::string> DimChannel::submit(std::span<const Copy> copies, Swap swap) const {
    const std::uint32_t word = swap_word(swap);
    std::vector<AX_DMADIM_DESC_T> descriptors;
    std::vector<Region> touched;
    std::vector<Region> written;
    for (const Copy& c : copies) {
        if (c.source().size() % word != 0) {
            return std::unexpected(std::format("{}-byte copy cannot be swapped in {}-byte words", c.source().size(), word));
        }
        descriptors.push_back(to_sdk(c));
        touched.push_back(c.source());
        touched.push_back(c.destination());
        written.push_back(c.destination());
    }
    std::vector<Batch> batches;
    if (!descriptors.empty()) {
        batches.push_back(Batch{std::move(descriptors), AX_DMADIM_1D, to_sdk(swap)});
    }
    return start(core_, std::move(batches), std::move(touched), std::move(written))
        .transform([this](std::shared_ptr<JobState> job) { return Job{core_, std::move(job)}; });
}

std::expected<Job, std::string> DimChannel::submit(std::span<const BoxCopy> boxes, Swap swap) const {
    const std::uint32_t word = swap_word(swap);
    std::vector<AX_DMADIM_DESC_T> runs;
    std::array<std::vector<AX_DMADIM_DESC_XD_T>, 3> by_dimensions; // 2-D, 3-D, 4-D
    std::vector<Region> touched;
    std::vector<Region> written;
    for (const BoxCopy& box : boxes) {
        if (box.extent().width() % word != 0) {
            return std::unexpected(
                std::format("{}-byte rows cannot be swapped in {}-byte words", box.extent().width(), word));
        }
        if (box.dimensions() == 0) {
            runs.push_back(to_sdk_run(box));
        } else {
            std::span{by_dimensions}[box.dimensions() - 1].push_back(to_sdk_xd(box));
        }
        touched.push_back(box.source());
        touched.push_back(box.destination());
        written.push_back(box.destination());
    }
    std::vector<Batch> batches;
    if (!runs.empty()) {
        batches.push_back(Batch{std::move(runs), AX_DMADIM_1D, to_sdk(swap)});
    }
    std::size_t dimensions = 1;
    for (auto& group : by_dimensions) {
        if (!group.empty()) {
            batches.push_back(Batch{std::move(group), box_mode(dimensions), to_sdk(swap)});
        }
        ++dimensions;
    }
    return start(core_, std::move(batches), std::move(touched), std::move(written))
        .transform([this](std::shared_ptr<JobState> job) { return Job{core_, std::move(job)}; });
}

std::expected<Job, std::string> DimChannel::submit(std::span<const Fill64> fills) const {
    std::vector<AX_DMADIM_DESC_T> descriptors;
    std::vector<Region> written;
    for (const Fill64& f : fills) {
        // MEMORY_INIT takes the pattern in the source address field.
        descriptors.push_back({f.pattern, bus(f.destination.phys()), f.destination.size()});
        written.push_back(f.destination);
    }
    std::vector<Batch> batches;
    if (!descriptors.empty()) {
        batches.push_back(Batch{std::move(descriptors), AX_DMADIM_MEMORY_INIT});
    }
    std::vector<Region> touched = written;
    return start(core_, std::move(batches), std::move(touched), std::move(written))
        .transform([this](std::shared_ptr<JobState> job) { return Job{core_, std::move(job)}; });
}

// --- DMAXOR -----------------------------------------------------------------------------

std::expected<XorChannel, std::string> XorChannel::open() {
    const AX_S32 handle = AX_DMAXOR_Open(AX_FALSE); // completion by callback
    if (handle < 0) {
        return std::unexpected(call_failed("AX_DMAXOR_Open", handle));
    }
    return XorChannel{std::make_shared<ChannelCore>(Engine::xor_engine, handle)};
}

std::expected<Job, std::string> XorChannel::submit(std::span<const Fill32> fills) const {
    std::vector<AX_DMAXOR_DESC_MEM_T> descriptors;
    std::vector<Region> written;
    for (const Fill32& f : fills) {
        descriptors.push_back({f.pattern, f.destination.size(), bus(f.destination.phys())});
        written.push_back(f.destination);
    }
    std::vector<Batch> batches;
    if (!descriptors.empty()) {
        batches.push_back(Batch{std::move(descriptors), AX_DMAXOR_MEMORY_INIT});
    }
    std::vector<Region> touched = written;
    return start(core_, std::move(batches), std::move(touched), std::move(written))
        .transform([this](std::shared_ptr<JobState> job) { return Job{core_, std::move(job)}; });
}

std::expected<Job, std::string> XorChannel::submit(std::span<const Xor> xors) const {
    std::vector<AX_DMAXOR_DESC_XOR_T> descriptors;
    std::vector<Region> touched;
    std::vector<Region> written;
    for (const Xor& x : xors) {
        AX_DMAXOR_DESC_XOR_T desc{};
        const std::span sources{desc.u64PhySrcBuf};
        std::size_t i = 0;
        for (const Region& source : x.sources()) {
            sources[i++] = bus(source.phys());
            touched.push_back(source);
        }
        desc.u64PhyDst = bus(x.destination().phys());
        desc.u32Size   = x.destination().size();
        desc.u8SrcCnt  = static_cast<AX_U8>(x.sources().size()); // <= Xor::max_sources
        descriptors.push_back(desc);
        touched.push_back(x.destination());
        written.push_back(x.destination());
    }
    std::vector<Batch> batches;
    if (!descriptors.empty()) {
        batches.push_back(Batch{std::move(descriptors), AX_DMAXOR_XOR_WB});
    }
    return start(core_, std::move(batches), std::move(touched), std::move(written))
        .transform([this](std::shared_ptr<JobState> job) { return Job{core_, std::move(job)}; });
}

} // namespace axera::dma
