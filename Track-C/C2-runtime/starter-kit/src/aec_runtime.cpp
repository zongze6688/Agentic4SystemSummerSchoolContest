#include "aec_runtime.h"
#include "aec_device_abi.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <functional>
#include <memory>
#include <mutex>
#include <unordered_set>
#include <vector>

struct aecStreamOpaque {
    uint64_t id = 0;
    bool live = true;
    aecError_t pending_error = AEC_SUCCESS;
    std::vector<std::function<aecError_t()>> queue;
};

struct aecEventOpaque {
    bool live = true;
    bool recorded = false;
    bool completed = false;
    uint64_t generation = 0;
    uint64_t cycle = 0;
    aecStream_t stream = nullptr;
};

namespace {

thread_local aecError_t last_error = AEC_SUCCESS;
std::atomic<uint64_t> next_sequence{1};
std::atomic<uint64_t> next_stream_id{1};
std::mutex registry_mutex;

struct RegisteredRange {
    uintptr_t base = 0;
    size_t bytes = 0;
};

std::unordered_set<aecStream_t> live_streams;
std::unordered_set<aecEvent_t> live_events;
std::vector<RegisteredRange> registrations;

aecError_t finish(aecError_t error) {
    if (error != AEC_SUCCESS) last_error = error;
    return error;
}

aecError_t from_device(aecDeviceStatus status) {
    switch (status) {
    case AEC_DEVICE_SUCCESS: return AEC_SUCCESS;
    case AEC_DEVICE_INVALID_ARGUMENT: return AEC_ERROR_INVALID_ARGUMENT;
    case AEC_DEVICE_OUT_OF_MEMORY: return AEC_ERROR_OUT_OF_MEMORY;
    case AEC_DEVICE_INVALID_ADDRESS: return AEC_ERROR_INVALID_ADDRESS;
    case AEC_DEVICE_UNSUPPORTED: return AEC_ERROR_NOT_SUPPORTED;
    case AEC_DEVICE_ISA_TRAP: return AEC_ERROR_ISA_TRAP;
    case AEC_DEVICE_INJECTED_FAULT: return AEC_ERROR_DEVICE;
    case AEC_DEVICE_INTERNAL: return AEC_ERROR_INTERNAL;
    }
    return AEC_ERROR_DEVICE;
}

bool valid_stream(aecStream_t stream) {
    std::lock_guard<std::mutex> lock(registry_mutex);
    return stream != nullptr && live_streams.count(stream) != 0 && stream->live;
}

bool valid_event(aecEvent_t event) {
    std::lock_guard<std::mutex> lock(registry_mutex);
    return event != nullptr && live_events.count(event) != 0 && event->live;
}

bool checked_host_range(uintptr_t base, size_t bytes, uintptr_t *end) {
    if (base == 0 || bytes == 0) return false;
    uintptr_t limit = base + bytes;
    if (limit < base) return false;
    if (end) *end = limit;
    return true;
}

bool is_registered(const void *ptr, size_t bytes) {
    uintptr_t base = reinterpret_cast<uintptr_t>(ptr);
    uintptr_t end = 0;
    if (!checked_host_range(base, bytes, &end)) return false;
    std::lock_guard<std::mutex> lock(registry_mutex);
    for (const auto &range : registrations) {
        uintptr_t range_end = range.base + range.bytes;
        if (base >= range.base && end <= range_end) return true;
    }
    return false;
}

uint32_t dma_flags(const void *ptr, size_t bytes) {
    return is_registered(ptr, bytes)
               ? (AEC_DEVICE_FLAG_REGISTERED | AEC_DEVICE_FLAG_ZERO_COPY)
               : AEC_DEVICE_FLAG_NONE;
}

uint8_t choose_channel(aecStream_t stream, aecCopyDirection direction) {
    if (stream != nullptr) return static_cast<uint8_t>(stream->id % 2);
    return direction == AEC_COPY_DEVICE_TO_HOST ? 1 : 0;
}

aecError_t submit(aecDeviceCommand &cmd) {
    cmd.abi_version = AEC_DEVICE_ABI_VERSION;
    cmd.sequence = next_sequence.fetch_add(1);
    aecDeviceCompletion completion{};
    return from_device(aecDeviceSubmit(&cmd, &completion));
}

aecError_t make_dma(aecDevicePtr device_ptr, void *host_ptr, size_t bytes,
                    aecCopyDirection direction, aecStream_t stream,
                    aecDeviceCommand *cmd) {
    if (host_ptr == nullptr || bytes == 0 || cmd == nullptr) {
        return AEC_ERROR_INVALID_ARGUMENT;
    }
    if (direction != AEC_COPY_HOST_TO_DEVICE && direction != AEC_COPY_DEVICE_TO_HOST) {
        return AEC_ERROR_INVALID_ARGUMENT;
    }
    *cmd = {};
    cmd->opcode = direction == AEC_COPY_HOST_TO_DEVICE ? AEC_DEVICE_OP_H2D
                                                       : AEC_DEVICE_OP_D2H;
    cmd->flags = static_cast<uint16_t>(dma_flags(host_ptr, bytes));
    cmd->stream_id = stream ? stream->id : 0;
    cmd->host_address = reinterpret_cast<uint64_t>(host_ptr);
    cmd->bytes = bytes;
    cmd->chunk_bytes = bytes >= 65536 ? 65536u : 4096u;
    cmd->queue_depth = 1;
    cmd->channel = choose_channel(stream, direction);
    if (direction == AEC_COPY_HOST_TO_DEVICE) {
        cmd->dst = device_ptr;
    } else {
        cmd->src = device_ptr;
    }
    return AEC_SUCCESS;
}

void put_u32(uint8_t *dst, uint32_t value) { std::memcpy(dst, &value, sizeof(value)); }
void put_u64(uint8_t *dst, uint64_t value) { std::memcpy(dst, &value, sizeof(value)); }
void put_f32(uint8_t *dst, float value) { std::memcpy(dst, &value, sizeof(value)); }

aecError_t fill_launch(aecKernelId kernel, aecDim3 grid, aecDim3 block,
                       const uint8_t *params, size_t param_bytes,
                       uint32_t dtype, uint32_t variant, aecStream_t stream,
                       aecDeviceCommand *cmd) {
    if (grid.x == 0 || grid.y == 0 || grid.z == 0 ||
        block.x == 0 || block.y == 0 || block.z == 0) {
        return AEC_ERROR_INVALID_ARGUMENT;
    }
    uint64_t block_volume = uint64_t(block.x) * block.y * block.z;
    if (block_volume == 0 || block_volume > 1024 || params == nullptr ||
        param_bytes == 0 || param_bytes > AEC_DEVICE_MAX_PARAM_BYTES ||
        cmd == nullptr) {
        return AEC_ERROR_INVALID_ARGUMENT;
    }

    aecDeviceKernelInfo info{};
    aecDeviceStatus resolved = aecDeviceResolveKernel(
        static_cast<uint32_t>(kernel), dtype, variant, &info);
    if (resolved != AEC_DEVICE_SUCCESS) return from_device(resolved);
    if (param_bytes != info.parameter_bytes) return AEC_ERROR_INVALID_ARGUMENT;

    *cmd = {};
    cmd->opcode = AEC_DEVICE_OP_ISA_LAUNCH;
    cmd->stream_id = stream ? stream->id : 0;
    cmd->kernel_handle = info.handle;
    cmd->isa_version = info.isa_version;
    cmd->entry_pc = info.entry_pc;
    cmd->grid = {grid.x, grid.y, grid.z};
    cmd->block = {block.x, block.y, block.z};
    cmd->parameter_bytes = info.parameter_bytes;
    std::memcpy(cmd->parameters, params, param_bytes);
    return AEC_SUCCESS;
}

aecError_t enqueue_or_run(aecStream_t stream, std::function<aecError_t()> work) {
    if (stream == nullptr) return finish(work());
    if (!valid_stream(stream)) return finish(AEC_ERROR_INVALID_HANDLE);
    stream->queue.push_back(std::move(work));
    return AEC_SUCCESS;
}

aecError_t drain_stream(aecStream_t stream) {
    if (!valid_stream(stream)) return finish(AEC_ERROR_INVALID_HANDLE);
    while (!stream->queue.empty()) {
        auto work = std::move(stream->queue.front());
        stream->queue.erase(stream->queue.begin());
        aecError_t error = work();
        if (error != AEC_SUCCESS && stream->pending_error == AEC_SUCCESS) {
            stream->pending_error = error;
        }
    }
    aecError_t pending = stream->pending_error;
    stream->pending_error = AEC_SUCCESS;
    return finish(pending);
}

uint32_t dtype_size_bytes(aecDataType dtype) {
    switch (dtype) {
    case AEC_DTYPE_FP4_E2M1:
    case AEC_DTYPE_INT4: return 0;
    case AEC_DTYPE_FP8_E4M3:
    case AEC_DTYPE_FP8_E5M2:
    case AEC_DTYPE_INT8: return 1;
    case AEC_DTYPE_FP16:
    case AEC_DTYPE_BF16: return 2;
    case AEC_DTYPE_FP32:
    case AEC_DTYPE_INT32: return 4;
    case AEC_DTYPE_FP64: return 8;
    }
    return 0;
}

aecError_t launch_gemm(aecDevicePtr a, aecDevicePtr b, aecDevicePtr c,
                       uint32_t m, uint32_t n, uint32_t k, uint32_t dtype,
                       aecStream_t stream) {
    if (m == 0 || n == 0 || k == 0) return finish(AEC_ERROR_INVALID_ARGUMENT);
    uint8_t params[40]{};
    put_u64(params + 0, a);
    put_u64(params + 8, b);
    put_u64(params + 16, c);
    put_u32(params + 24, m);
    put_u32(params + 28, n);
    put_u32(params + 32, k);
    put_u32(params + 36, dtype);

    uint32_t variant = 2;
    aecKernelId semantic = AEC_KERNEL_GEMM_TILED;
    if (((m | n | k) % 8) == 0) {
        variant = 3;
        semantic = AEC_KERNEL_GEMM_VECTORIZED;
    }
    aecDeviceCommand cmd{};
    aecError_t error = fill_launch(semantic, {std::max(1u, (n + 15) / 16),
                                             std::max(1u, (m + 15) / 16), 1},
                                   {16, 16, 1}, params, sizeof(params),
                                   dtype, variant, stream, &cmd);
    if (error != AEC_SUCCESS) return finish(error);
    return enqueue_or_run(stream, [cmd]() mutable { return submit(cmd); });
}

aecError_t launch_vector_kernel(aecKernelId kernel, const uint8_t *params,
                                size_t param_bytes, uint64_t count,
                                aecStream_t stream) {
    if (count == 0) return finish(AEC_ERROR_INVALID_ARGUMENT);
    aecDeviceCommand cmd{};
    aecError_t error = fill_launch(kernel, {static_cast<uint32_t>((count + 255) / 256), 1, 1},
                                   {256, 1, 1}, params, param_bytes,
                                   AEC_DTYPE_FP32, 0, stream, &cmd);
    if (error != AEC_SUCCESS) return finish(error);
    return enqueue_or_run(stream, [cmd]() mutable { return submit(cmd); });
}

} // namespace

extern "C" {

aecError_t aecDeviceCount(int *count) {
    if (count == nullptr) return finish(AEC_ERROR_INVALID_ARGUMENT);
    aecDeviceCaps caps{};
    aecError_t error = from_device(aecDeviceGetCaps(&caps));
    if (error != AEC_SUCCESS) return finish(error);
    *count = static_cast<int>(caps.device_count);
    return AEC_SUCCESS;
}

aecError_t aecDeviceInfo(int device, aecDeviceInfoData *info) {
    if (device != 0 || info == nullptr) return finish(AEC_ERROR_INVALID_ARGUMENT);
    aecDeviceCaps caps{};
    aecError_t error = from_device(aecDeviceGetCaps(&caps));
    if (error != AEC_SUCCESS) return finish(error);
    *info = {};
    info->abi_version = AEC_RUNTIME_ABI_VERSION;
    std::strncpy(info->name, "AEC Deterministic Virtual Device", sizeof(info->name) - 1);
    info->memory_bytes = caps.memory_bytes;
    info->dma_channels = caps.dma_channels;
    info->max_threads_per_block = caps.max_threads_per_block;
    info->isa_version = caps.isa_version;
    info->isa_profile = caps.isa_profile;
    info->max_parameter_bytes = caps.max_parameter_bytes;
    return AEC_SUCCESS;
}

aecError_t aecGetLastError(void) {
    const aecError_t value = last_error;
    last_error = AEC_SUCCESS;
    return value;
}

aecError_t aecPeekAtLastError(void) { return last_error; }

const char *aecGetErrorName(aecError_t error) {
    switch (error) {
    case AEC_SUCCESS: return "AEC_SUCCESS";
    case AEC_ERROR_INVALID_ARGUMENT: return "AEC_ERROR_INVALID_ARGUMENT";
    case AEC_ERROR_OUT_OF_MEMORY: return "AEC_ERROR_OUT_OF_MEMORY";
    case AEC_ERROR_INVALID_HANDLE: return "AEC_ERROR_INVALID_HANDLE";
    case AEC_ERROR_INVALID_ADDRESS: return "AEC_ERROR_INVALID_ADDRESS";
    case AEC_ERROR_NOT_READY: return "AEC_ERROR_NOT_READY";
    case AEC_ERROR_NOT_SUPPORTED: return "AEC_ERROR_NOT_SUPPORTED";
    case AEC_ERROR_DEVICE: return "AEC_ERROR_DEVICE";
    case AEC_ERROR_INTERNAL: return "AEC_ERROR_INTERNAL";
    case AEC_ERROR_ISA_TRAP: return "AEC_ERROR_ISA_TRAP";
    default: return "AEC_ERROR_UNKNOWN";
    }
}

aecError_t aecAlloc(aecDevicePtr *out_ptr, size_t bytes) {
    if (out_ptr == nullptr || bytes == 0) return finish(AEC_ERROR_INVALID_ARGUMENT);
    return finish(from_device(aecDeviceAlloc(bytes, 64, out_ptr)));
}

aecError_t aecFree(aecDevicePtr ptr) {
    if (ptr == 0) return finish(AEC_ERROR_INVALID_ADDRESS);
    return finish(from_device(aecDeviceFree(ptr)));
}

aecError_t aecCopyH2D(aecDevicePtr dst, const void *src, size_t bytes) {
    aecDeviceCommand cmd{};
    aecError_t error = make_dma(dst, const_cast<void *>(src), bytes,
                                AEC_COPY_HOST_TO_DEVICE, nullptr, &cmd);
    if (error != AEC_SUCCESS) return finish(error);
    return finish(submit(cmd));
}

aecError_t aecCopyD2H(void *dst, aecDevicePtr src, size_t bytes) {
    aecDeviceCommand cmd{};
    aecError_t error = make_dma(src, dst, bytes, AEC_COPY_DEVICE_TO_HOST,
                                nullptr, &cmd);
    if (error != AEC_SUCCESS) return finish(error);
    return finish(submit(cmd));
}

aecError_t aecCopyAsync(aecDevicePtr device_ptr, void *host_ptr, size_t bytes,
                        aecCopyDirection direction, aecStream_t stream) {
    if (!valid_stream(stream)) return finish(AEC_ERROR_INVALID_HANDLE);
    aecDeviceCommand cmd{};
    aecError_t error = make_dma(device_ptr, host_ptr, bytes, direction, stream, &cmd);
    if (error != AEC_SUCCESS) return finish(error);
    stream->queue.push_back([cmd]() mutable { return submit(cmd); });
    return AEC_SUCCESS;
}

aecError_t aecStreamCreate(aecStream_t *stream) {
    if (stream == nullptr) return finish(AEC_ERROR_INVALID_ARGUMENT);
    auto *created = new aecStreamOpaque();
    created->id = next_stream_id.fetch_add(1);
    {
        std::lock_guard<std::mutex> lock(registry_mutex);
        live_streams.insert(created);
    }
    *stream = created;
    return AEC_SUCCESS;
}

aecError_t aecStreamDestroy(aecStream_t stream) {
    if (!valid_stream(stream)) return finish(AEC_ERROR_INVALID_HANDLE);
    drain_stream(stream);
    {
        std::lock_guard<std::mutex> lock(registry_mutex);
        stream->live = false;
        live_streams.erase(stream);
    }
    delete stream;
    return AEC_SUCCESS;
}

aecError_t aecStreamSync(aecStream_t stream) { return drain_stream(stream); }

aecError_t aecEventCreate(aecEvent_t *event) {
    if (event == nullptr) return finish(AEC_ERROR_INVALID_ARGUMENT);
    auto *created = new aecEventOpaque();
    {
        std::lock_guard<std::mutex> lock(registry_mutex);
        live_events.insert(created);
    }
    *event = created;
    return AEC_SUCCESS;
}

aecError_t aecEventDestroy(aecEvent_t event) {
    if (!valid_event(event)) return finish(AEC_ERROR_INVALID_HANDLE);
    if (event->recorded && !event->completed && event->stream != nullptr) {
        drain_stream(event->stream);
    }
    {
        std::lock_guard<std::mutex> lock(registry_mutex);
        event->live = false;
        live_events.erase(event);
    }
    delete event;
    return AEC_SUCCESS;
}

aecError_t aecEventRecord(aecEvent_t event, aecStream_t stream) {
    if (!valid_event(event)) return finish(AEC_ERROR_INVALID_HANDLE);
    if (stream != nullptr && !valid_stream(stream)) return finish(AEC_ERROR_INVALID_HANDLE);
    event->recorded = true;
    event->completed = false;
    event->generation++;
    event->stream = stream;
    uint64_t generation = event->generation;
    if (stream == nullptr) {
        aecDeviceStats stats{};
        aecDeviceGetStats(&stats);
        event->cycle = stats.total_virtual_cycles;
        event->completed = true;
        return AEC_SUCCESS;
    }
    stream->queue.push_back([event, generation]() {
        aecDeviceStats stats{};
        aecDeviceGetStats(&stats);
        if (event->generation == generation && event->live) {
            event->cycle = stats.total_virtual_cycles;
            event->completed = true;
        }
        return AEC_SUCCESS;
    });
    return AEC_SUCCESS;
}

aecError_t aecEventSynchronize(aecEvent_t event) {
    if (!valid_event(event)) return finish(AEC_ERROR_INVALID_HANDLE);
    if (!event->recorded) return finish(AEC_ERROR_INVALID_ARGUMENT);
    if (!event->completed && event->stream != nullptr) {
        aecError_t error = drain_stream(event->stream);
        if (error != AEC_SUCCESS) return error;
    }
    return event->completed ? AEC_SUCCESS : finish(AEC_ERROR_NOT_READY);
}

aecError_t aecEventQuery(aecEvent_t event) {
    if (!valid_event(event)) return finish(AEC_ERROR_INVALID_HANDLE);
    if (!event->recorded) return finish(AEC_ERROR_INVALID_ARGUMENT);
    return event->completed ? AEC_SUCCESS : AEC_ERROR_NOT_READY;
}

aecError_t aecEventElapsedCycles(aecEvent_t start, aecEvent_t end,
                                 uint64_t *cycles) {
    if (cycles == nullptr || !valid_event(start) || !valid_event(end)) {
        return finish(AEC_ERROR_INVALID_ARGUMENT);
    }
    if (!start->recorded || !end->recorded || !start->completed || !end->completed ||
        end->cycle < start->cycle) {
        return finish(AEC_ERROR_INVALID_ARGUMENT);
    }
    *cycles = end->cycle - start->cycle;
    return AEC_SUCCESS;
}

aecError_t aecHostRegister(void *ptr, size_t bytes) {
    uintptr_t base = reinterpret_cast<uintptr_t>(ptr);
    uintptr_t end = 0;
    if (!checked_host_range(base, bytes, &end)) return finish(AEC_ERROR_INVALID_ARGUMENT);
    std::lock_guard<std::mutex> lock(registry_mutex);
    for (const auto &range : registrations) {
        uintptr_t range_end = range.base + range.bytes;
        if (!(end <= range.base || base >= range_end)) {
            return finish(AEC_ERROR_INVALID_ARGUMENT);
        }
    }
    registrations.push_back({base, bytes});
    return AEC_SUCCESS;
}

aecError_t aecHostUnregister(void *ptr) {
    uintptr_t base = reinterpret_cast<uintptr_t>(ptr);
    std::lock_guard<std::mutex> lock(registry_mutex);
    auto it = std::find_if(registrations.begin(), registrations.end(),
                           [base](const RegisteredRange &range) {
                               return range.base == base;
                           });
    if (it == registrations.end()) return finish(AEC_ERROR_INVALID_ARGUMENT);
    registrations.erase(it);
    return AEC_SUCCESS;
}

aecError_t aecGetRuntimeStats(aecRuntimeStats *stats) {
    if (stats == nullptr) return finish(AEC_ERROR_INVALID_ARGUMENT);
    aecDeviceStats device_stats{};
    aecError_t error = from_device(aecDeviceGetStats(&device_stats));
    if (error != AEC_SUCCESS) return finish(error);
    static_assert(sizeof(*stats) == sizeof(device_stats));
    std::memcpy(stats, &device_stats, sizeof(*stats));
    stats->abi_version = AEC_RUNTIME_ABI_VERSION;
    return AEC_SUCCESS;
}

aecError_t aecResetRuntimeStats(void) {
    return finish(from_device(aecDeviceResetStats()));
}

aecError_t aecLaunch(aecKernelId kernel, aecDim3 grid, aecDim3 block,
                     const void *args, size_t args_size, aecStream_t stream) {
    if (args == nullptr) return finish(AEC_ERROR_INVALID_ARGUMENT);
    uint32_t dtype = AEC_DTYPE_FP32;
    uint32_t variant = 0;
    size_t expected = 0;
    switch (kernel) {
    case AEC_KERNEL_VECTOR_ADD_F32: expected = 32; break;
    case AEC_KERNEL_AXPY_F32: expected = 28; break;
    case AEC_KERNEL_DOT_F32: expected = 32; break;
    case AEC_KERNEL_NRM2_F32: expected = 24; break;
    default: return finish(AEC_ERROR_NOT_SUPPORTED);
    }
    if (args_size != expected) return finish(AEC_ERROR_INVALID_ARGUMENT);
    uint8_t params[AEC_DEVICE_MAX_PARAM_BYTES]{};
    std::memcpy(params, args, args_size);
    aecDeviceCommand cmd{};
    aecError_t error = fill_launch(kernel, grid, block, params, args_size,
                                   dtype, variant, stream, &cmd);
    if (error != AEC_SUCCESS) return finish(error);
    return enqueue_or_run(stream, [cmd]() mutable { return submit(cmd); });
}

aecError_t aecMatmulF4(aecDevicePtr a, aecDevicePtr b, aecDevicePtr c,
                       uint32_t m, uint32_t n, uint32_t k,
                       aecStream_t stream) {
    return launch_gemm(a, b, c, m, n, k, AEC_DTYPE_FP4_E2M1, stream);
}

aecError_t aecMatmulF8(aecDevicePtr a, aecDevicePtr b, aecDevicePtr c,
                       uint32_t m, uint32_t n, uint32_t k,
                       aecFp8Format format, aecStream_t stream) {
    uint32_t dtype = format == AEC_FP8_E5M2 ? AEC_DTYPE_FP8_E5M2 : AEC_DTYPE_FP8_E4M3;
    return launch_gemm(a, b, c, m, n, k, dtype, stream);
}

aecError_t aecMatmulF16(aecDevicePtr a, aecDevicePtr b, aecDevicePtr c,
                        uint32_t m, uint32_t n, uint32_t k,
                        aecStream_t stream) {
    return launch_gemm(a, b, c, m, n, k, AEC_DTYPE_FP16, stream);
}

aecError_t aecMatmulBF16(aecDevicePtr a, aecDevicePtr b, aecDevicePtr c,
                         uint32_t m, uint32_t n, uint32_t k,
                         aecStream_t stream) {
    return launch_gemm(a, b, c, m, n, k, AEC_DTYPE_BF16, stream);
}

aecError_t aecMatmulF32(aecDevicePtr a, aecDevicePtr b, aecDevicePtr c,
                        uint32_t m, uint32_t n, uint32_t k,
                        aecStream_t stream) {
    return launch_gemm(a, b, c, m, n, k, AEC_DTYPE_FP32, stream);
}

aecError_t aecMatmulF64(aecDevicePtr a, aecDevicePtr b, aecDevicePtr c,
                        uint32_t m, uint32_t n, uint32_t k,
                        aecStream_t stream) {
    return launch_gemm(a, b, c, m, n, k, AEC_DTYPE_FP64, stream);
}

aecError_t aecMatmulI4(aecDevicePtr a, aecDevicePtr b, aecDevicePtr c,
                       uint32_t m, uint32_t n, uint32_t k,
                       aecStream_t stream) {
    return launch_gemm(a, b, c, m, n, k, AEC_DTYPE_INT4, stream);
}

aecError_t aecMatmulI8(aecDevicePtr a, aecDevicePtr b, aecDevicePtr c,
                       uint32_t m, uint32_t n, uint32_t k,
                       aecStream_t stream) {
    return launch_gemm(a, b, c, m, n, k, AEC_DTYPE_INT8, stream);
}

aecError_t aecMatmulI32(aecDevicePtr a, aecDevicePtr b, aecDevicePtr c,
                        uint32_t m, uint32_t n, uint32_t k,
                        aecStream_t stream) {
    return launch_gemm(a, b, c, m, n, k, AEC_DTYPE_INT32, stream);
}

aecError_t aecAxpy(aecDevicePtr x, aecDevicePtr y, uint64_t count, float alpha,
                   aecStream_t stream) {
    uint8_t params[28]{};
    put_u64(params + 0, x);
    put_u64(params + 8, y);
    put_u64(params + 16, count);
    put_f32(params + 24, alpha);
    return launch_vector_kernel(AEC_KERNEL_AXPY_F32, params, sizeof(params), count, stream);
}

aecError_t aecDot(aecDevicePtr x, aecDevicePtr y, aecDevicePtr result,
                  uint64_t count, aecStream_t stream) {
    uint8_t params[32]{};
    put_u64(params + 0, x);
    put_u64(params + 8, y);
    put_u64(params + 16, result);
    put_u64(params + 24, count);
    return launch_vector_kernel(AEC_KERNEL_DOT_F32, params, sizeof(params), count, stream);
}

aecError_t aecNrm2(aecDevicePtr x, aecDevicePtr result, uint64_t count,
                   aecStream_t stream) {
    uint8_t params[24]{};
    put_u64(params + 0, x);
    put_u64(params + 8, result);
    put_u64(params + 16, count);
    return launch_vector_kernel(AEC_KERNEL_NRM2_F32, params, sizeof(params), count, stream);
}

} // extern "C"
