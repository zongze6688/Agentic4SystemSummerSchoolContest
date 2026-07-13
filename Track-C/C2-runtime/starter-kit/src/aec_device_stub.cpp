#include "aec_device_abi.h"
#include "aec_runtime.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

namespace {

constexpr uint64_t kMemoryBytes = AEC_DEVICE_MEMORY_BYTES;
std::vector<uint8_t> gmem(kMemoryBytes);

struct Block {
    uint64_t off;
    uint64_t size;
    bool free;
};

std::vector<Block> blocks{{64, kMemoryBytes - 64, true}};
aecDeviceStats stats{};
aecDeviceFault fault = AEC_DEVICE_FAULT_NONE;

uint64_t align_up(uint64_t value, uint64_t alignment) {
    return (value + alignment - 1) & ~(alignment - 1);
}

bool span(uint64_t ptr, uint64_t bytes) {
    if (ptr == 0 || bytes == 0 || ptr + bytes < ptr) return false;
    for (const auto &b : blocks) {
        if (!b.free && ptr >= b.off && ptr + bytes <= b.off + b.size) return true;
    }
    return false;
}

aecDeviceKernelHandle handle_for(uint32_t semantic, uint32_t dtype, uint32_t variant) {
    return (uint64_t(semantic) << 32) | (uint64_t(dtype) << 16) | variant | 0xAEC0000000000000ull;
}

uint64_t hash_for(uint32_t semantic, uint32_t dtype, uint32_t variant) {
    uint64_t h = 1469598103934665603ull;
    for (uint64_t v : {uint64_t(semantic), uint64_t(dtype), uint64_t(variant)}) {
        h ^= v;
        h *= 1099511628211ull;
    }
    return h ? h : 1;
}

uint32_t param_bytes(uint32_t semantic) {
    if (semantic == AEC_KERNEL_VECTOR_ADD_F32) return 32;
    if (semantic == AEC_KERNEL_AXPY_F32) return 28;
    if (semantic == AEC_KERNEL_DOT_F32) return 32;
    if (semantic == AEC_KERNEL_NRM2_F32) return 24;
    return 40;
}

uint64_t rd64(const uint8_t *p) {
    uint64_t v;
    std::memcpy(&v, p, 8);
    return v;
}

uint32_t rd32(const uint8_t *p) {
    uint32_t v;
    std::memcpy(&v, p, 4);
    return v;
}

float rdf32(const uint8_t *p) {
    float v;
    std::memcpy(&v, p, 4);
    return v;
}

void wr32(uint8_t *p, uint32_t v) { std::memcpy(p, &v, 4); }
void wrf32(uint8_t *p, float v) { std::memcpy(p, &v, 4); }
void wrf64(uint8_t *p, double v) { std::memcpy(p, &v, 8); }

float f32(float v) {
    volatile float x = v;
    return x;
}

float decode_mini(uint32_t code, int eb, int mb, int bias, bool finite) {
    int sign_shift = eb + mb;
    bool neg = ((code >> sign_shift) & 1) != 0;
    uint32_t emask = (1u << eb) - 1;
    uint32_t mmask = (1u << mb) - 1;
    uint32_t e = (code >> mb) & emask;
    uint32_t m = code & mmask;
    float r;
    if (e == 0) {
        r = m == 0 ? 0.0f : std::ldexp(float(m) / float(1u << mb), 1 - bias);
    } else if (!finite && e == emask) {
        r = m == 0 ? std::numeric_limits<float>::infinity()
                   : std::numeric_limits<float>::quiet_NaN();
    } else if (finite && eb == 4 && e == emask && m == mmask) {
        r = std::numeric_limits<float>::quiet_NaN();
    } else {
        r = std::ldexp(1.0f + float(m) / float(1u << mb), int(e) - bias);
    }
    return neg ? -r : r;
}

uint32_t encode_mini(float value, int eb, int mb, int bias, bool finite) {
    int sign_shift = eb + mb;
    if (std::isnan(value)) {
        if (finite && eb == 4) return 0x7F;
        return (((1u << eb) - 1) << mb) | (1u << (mb - 1));
    }
    if (std::isinf(value)) {
        uint32_t sign = value < 0 ? (1u << sign_shift) : 0;
        uint32_t emask = (1u << eb) - 1;
        if (!finite) return sign | (emask << mb);
        uint32_t mant = (1u << mb) - 1;
        if (eb == 4) mant -= 1;
        return sign | (emask << mb) | mant;
    }
    uint32_t best = 0;
    float best_dist = std::numeric_limits<float>::infinity();
    for (uint32_t code = 0; code < (1u << (sign_shift + 1)); ++code) {
        float cand = decode_mini(code, eb, mb, bias, finite);
        if (!std::isfinite(cand)) continue;
        float dist = std::fabs(cand - value);
        if (dist < best_dist || (dist == best_dist && (code % 2 == 0) && (best % 2 == 1))) {
            best = code;
            best_dist = dist;
        }
    }
    return best;
}

uint16_t f32_to_f16(float f) {
    uint32_t x;
    std::memcpy(&x, &f, 4);
    uint32_t sign = (x >> 16) & 0x8000;
    int exp = int((x >> 23) & 0xff) - 127 + 15;
    uint32_t mant = x & 0x7fffff;
    if (exp <= 0) return sign;
    if (exp >= 31) return sign | 0x7c00 | (mant ? 0x200 : 0);
    mant += 0x1000;
    if (mant & 0x800000) {
        mant = 0;
        exp++;
    }
    if (exp >= 31) return sign | 0x7c00;
    return uint16_t(sign | (uint32_t(exp) << 10) | (mant >> 13));
}

float f16_to_f32(uint16_t h) {
    uint32_t sign = (uint32_t(h & 0x8000)) << 16;
    uint32_t exp = (h >> 10) & 0x1f;
    uint32_t mant = h & 0x3ff;
    uint32_t out;
    if (exp == 0) {
        if (mant == 0) out = sign;
        else {
            exp = 1;
            while ((mant & 0x400) == 0) {
                mant <<= 1;
                exp--;
            }
            mant &= 0x3ff;
            out = sign | ((exp + 127 - 15) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        out = sign | 0x7f800000 | (mant << 13);
    } else {
        out = sign | ((exp + 127 - 15) << 23) | (mant << 13);
    }
    float f;
    std::memcpy(&f, &out, 4);
    return f;
}

uint32_t dtype_storage(uint32_t dtype, uint64_t count) {
    if (dtype == AEC_DTYPE_FP4_E2M1 || dtype == AEC_DTYPE_INT4) return uint32_t((count + 1) / 2);
    if (dtype == AEC_DTYPE_FP8_E4M3 || dtype == AEC_DTYPE_FP8_E5M2 || dtype == AEC_DTYPE_INT8) return uint32_t(count);
    if (dtype == AEC_DTYPE_FP16 || dtype == AEC_DTYPE_BF16) return uint32_t(count * 2);
    if (dtype == AEC_DTYPE_FP64) return uint32_t(count * 8);
    return uint32_t(count * 4);
}

float load_float(uint64_t base, uint64_t idx, uint32_t dtype) {
    if (dtype == AEC_DTYPE_FP4_E2M1) return decode_mini((gmem[base + idx / 2] >> (4 * (idx % 2))) & 0xf, 2, 1, 1, true);
    if (dtype == AEC_DTYPE_FP8_E4M3) return decode_mini(gmem[base + idx], 4, 3, 7, true);
    if (dtype == AEC_DTYPE_FP8_E5M2) return decode_mini(gmem[base + idx], 5, 2, 15, false);
    if (dtype == AEC_DTYPE_FP16) {
        uint16_t h;
        std::memcpy(&h, &gmem[base + idx * 2], 2);
        return f16_to_f32(h);
    }
    if (dtype == AEC_DTYPE_BF16) {
        uint16_t h;
        std::memcpy(&h, &gmem[base + idx * 2], 2);
        uint32_t bits = uint32_t(h) << 16;
        float f;
        std::memcpy(&f, &bits, 4);
        return f;
    }
    if (dtype == AEC_DTYPE_FP64) {
        double d;
        std::memcpy(&d, &gmem[base + idx * 8], 8);
        return float(d);
    }
    return rdf32(&gmem[base + idx * 4]);
}

void store_float(uint64_t base, uint64_t idx, uint32_t dtype, double value) {
    if (dtype == AEC_DTYPE_FP4_E2M1) {
        uint8_t code = uint8_t(encode_mini(float(value), 2, 1, 1, true));
        uint8_t &byte = gmem[base + idx / 2];
        if (idx % 2 == 0) byte = (byte & 0xf0) | code;
        else byte = (byte & 0x0f) | (code << 4);
    } else if (dtype == AEC_DTYPE_FP8_E4M3) {
        gmem[base + idx] = uint8_t(encode_mini(float(value), 4, 3, 7, true));
    } else if (dtype == AEC_DTYPE_FP8_E5M2) {
        gmem[base + idx] = uint8_t(encode_mini(float(value), 5, 2, 15, false));
    } else if (dtype == AEC_DTYPE_FP16) {
        uint16_t h = f32_to_f16(float(value));
        std::memcpy(&gmem[base + idx * 2], &h, 2);
    } else if (dtype == AEC_DTYPE_BF16) {
        float f = float(value);
        uint32_t bits;
        std::memcpy(&bits, &f, 4);
        uint16_t out = (bits & 0x7fffffff) > 0x7f800000 ? uint16_t((bits >> 16) | 0x40)
                                                        : uint16_t((bits + 0x7fff + ((bits >> 16) & 1)) >> 16);
        std::memcpy(&gmem[base + idx * 2], &out, 2);
    } else if (dtype == AEC_DTYPE_FP64) {
        wrf64(&gmem[base + idx * 8], value);
    } else {
        wrf32(&gmem[base + idx * 4], float(value));
    }
}

int32_t load_int(uint64_t base, uint64_t idx, uint32_t dtype) {
    if (dtype == AEC_DTYPE_INT4) {
        int32_t v = (gmem[base + idx / 2] >> (4 * (idx % 2))) & 0xf;
        return v >= 8 ? v - 16 : v;
    }
    if (dtype == AEC_DTYPE_INT8) {
        int8_t v;
        std::memcpy(&v, &gmem[base + idx], 1);
        return v;
    }
    int32_t v;
    std::memcpy(&v, &gmem[base + idx * 4], 4);
    return v;
}

aecDeviceStatus maybe_fault(uint16_t opcode) {
    bool hit = fault == AEC_DEVICE_FAULT_NEXT_COMMAND ||
               ((opcode == AEC_DEVICE_OP_H2D || opcode == AEC_DEVICE_OP_D2H) && fault == AEC_DEVICE_FAULT_NEXT_DMA) ||
               (opcode == AEC_DEVICE_OP_ISA_LAUNCH && fault == AEC_DEVICE_FAULT_NEXT_KERNEL);
    if (hit) {
        fault = AEC_DEVICE_FAULT_NONE;
        return AEC_DEVICE_INJECTED_FAULT;
    }
    return AEC_DEVICE_SUCCESS;
}

aecDeviceStatus run_kernel(const aecDeviceCommand *c) {
    uint32_t semantic = uint32_t((c->kernel_handle >> 32) & 0xffff);
    uint32_t dtype = uint32_t((c->kernel_handle >> 16) & 0xffff);
    const uint8_t *p = c->parameters;
    if (semantic == AEC_KERNEL_VECTOR_ADD_F32) {
        uint64_t a = rd64(p), b = rd64(p + 8), out = rd64(p + 16), count = rd64(p + 24);
        if (!span(a, count * 4) || !span(b, count * 4) || !span(out, count * 4)) return AEC_DEVICE_ISA_TRAP;
        for (uint64_t i = 0; i < count; ++i) wrf32(&gmem[out + i * 4], rdf32(&gmem[a + i * 4]) + rdf32(&gmem[b + i * 4]));
    } else if (semantic == AEC_KERNEL_AXPY_F32) {
        uint64_t x = rd64(p), y = rd64(p + 8), count = rd64(p + 16);
        float alpha = rdf32(p + 24);
        if (!span(x, count * 4) || !span(y, count * 4)) return AEC_DEVICE_ISA_TRAP;
        for (uint64_t i = 0; i < count; ++i) wrf32(&gmem[y + i * 4], f32(alpha * rdf32(&gmem[x + i * 4]) + rdf32(&gmem[y + i * 4])));
    } else if (semantic == AEC_KERNEL_DOT_F32) {
        uint64_t x = rd64(p), y = rd64(p + 8), out = rd64(p + 16), count = rd64(p + 24);
        if (!span(x, count * 4) || !span(y, count * 4) || !span(out, 4)) return AEC_DEVICE_ISA_TRAP;
        float sum = 0.0f;
        for (uint64_t i = 0; i < count; ++i) sum = f32(sum + f32(rdf32(&gmem[x + i * 4]) * rdf32(&gmem[y + i * 4])));
        wrf32(&gmem[out], sum);
    } else if (semantic == AEC_KERNEL_NRM2_F32) {
        uint64_t x = rd64(p), out = rd64(p + 8), count = rd64(p + 16);
        if (!span(x, count * 4) || !span(out, 4)) return AEC_DEVICE_ISA_TRAP;
        float sum = 0.0f;
        for (uint64_t i = 0; i < count; ++i) {
            float v = rdf32(&gmem[x + i * 4]);
            sum = f32(sum + f32(v * v));
        }
        wrf32(&gmem[out], f32(std::sqrt(sum)));
    } else {
        uint64_t a = rd64(p), b = rd64(p + 8), out = rd64(p + 16);
        uint32_t m = rd32(p + 24), n = rd32(p + 28), k = rd32(p + 32);
        dtype = rd32(p + 36);
        if (!span(a, dtype_storage(dtype, uint64_t(m) * k)) ||
            !span(b, dtype_storage(dtype, uint64_t(k) * n)) ||
            !span(out, dtype == AEC_DTYPE_INT4 || dtype == AEC_DTYPE_INT8 || dtype == AEC_DTYPE_INT32
                           ? uint64_t(m) * n * 4
                           : dtype_storage(dtype, uint64_t(m) * n))) {
            return AEC_DEVICE_ISA_TRAP;
        }
        for (uint32_t r = 0; r < m; ++r) {
            for (uint32_t col = 0; col < n; ++col) {
                if (dtype == AEC_DTYPE_INT4 || dtype == AEC_DTYPE_INT8 || dtype == AEC_DTYPE_INT32) {
                    int64_t sum = 0;
                    for (uint32_t inner = 0; inner < k; ++inner) sum += int64_t(load_int(a, uint64_t(r) * k + inner, dtype)) * load_int(b, uint64_t(inner) * n + col, dtype);
                    sum = std::max<int64_t>(INT32_MIN, std::min<int64_t>(INT32_MAX, sum));
                    wr32(&gmem[out + (uint64_t(r) * n + col) * 4], uint32_t(int32_t(sum)));
                } else if (dtype == AEC_DTYPE_FP64) {
                    double sum = 0.0;
                    for (uint32_t inner = 0; inner < k; ++inner) sum += double(load_float(a, uint64_t(r) * k + inner, dtype)) * double(load_float(b, uint64_t(inner) * n + col, dtype));
                    store_float(out, uint64_t(r) * n + col, dtype, sum);
                } else {
                    float sum = 0.0f;
                    for (uint32_t inner = 0; inner < k; ++inner) sum = f32(sum + f32(load_float(a, uint64_t(r) * k + inner, dtype) * load_float(b, uint64_t(inner) * n + col, dtype)));
                    store_float(out, uint64_t(r) * n + col, dtype, sum);
                }
            }
        }
    }
    return AEC_DEVICE_SUCCESS;
}

} // namespace

extern "C" {

aecDeviceStatus aecDeviceGetCaps(aecDeviceCaps *caps) {
    if (!caps) return AEC_DEVICE_INVALID_ARGUMENT;
    *caps = {AEC_DEVICE_ABI_VERSION, 1, kMemoryBytes, 2, 8, 64, 2, 1, AEC_DEVICE_MAX_PARAM_BYTES, 1024};
    return AEC_DEVICE_SUCCESS;
}

aecDeviceStatus aecDeviceReset(void) {
    std::fill(gmem.begin(), gmem.end(), 0);
    blocks = {{64, kMemoryBytes - 64, true}};
    stats = {};
    stats.abi_version = AEC_DEVICE_ABI_VERSION;
    fault = AEC_DEVICE_FAULT_NONE;
    return AEC_DEVICE_SUCCESS;
}

aecDeviceStatus aecDeviceAlloc(uint64_t bytes, uint64_t alignment, aecDevicePtr *out_ptr) {
    if (!out_ptr || bytes == 0) return AEC_DEVICE_INVALID_ARGUMENT;
    for (size_t i = 0; i < blocks.size(); ++i) {
        auto &b = blocks[i];
        if (!b.free) continue;
        uint64_t aligned = align_up(b.off, std::max<uint64_t>(alignment, 1));
        uint64_t pad = aligned - b.off;
        if (pad + bytes > b.size) continue;
        uint64_t tail = b.size - pad - bytes;
        std::vector<Block> repl;
        if (pad) repl.push_back({b.off, pad, true});
        repl.push_back({aligned, bytes, false});
        if (tail) repl.push_back({aligned + bytes, tail, true});
        blocks.erase(blocks.begin() + i);
        blocks.insert(blocks.begin() + i, repl.begin(), repl.end());
        *out_ptr = aligned;
        return AEC_DEVICE_SUCCESS;
    }
    return AEC_DEVICE_OUT_OF_MEMORY;
}

aecDeviceStatus aecDeviceFree(aecDevicePtr ptr) {
    for (auto &b : blocks) {
        if (b.off == ptr && !b.free) {
            b.free = true;
            std::sort(blocks.begin(), blocks.end(), [](const Block &a, const Block &b) { return a.off < b.off; });
            std::vector<Block> merged;
            for (auto x : blocks) {
                if (!merged.empty() && merged.back().free && x.free && merged.back().off + merged.back().size == x.off) merged.back().size += x.size;
                else merged.push_back(x);
            }
            blocks = merged;
            return AEC_DEVICE_SUCCESS;
        }
    }
    return AEC_DEVICE_INVALID_ADDRESS;
}

aecDeviceStatus aecDeviceResolveKernel(uint32_t semantic_kernel_id, uint32_t dtype, uint32_t variant, aecDeviceKernelInfo *info) {
    if (!info) return AEC_DEVICE_INVALID_ARGUMENT;
    if (semantic_kernel_id == 1 && (dtype != AEC_DTYPE_FP32 || variant != 0)) return AEC_DEVICE_UNSUPPORTED;
    if (semantic_kernel_id >= 10 && semantic_kernel_id <= 12 && (variant == 0 || dtype < 1 || dtype > 10)) return AEC_DEVICE_UNSUPPORTED;
    *info = {};
    info->abi_version = AEC_DEVICE_ABI_VERSION;
    info->isa_version = 2;
    info->handle = handle_for(semantic_kernel_id, dtype, variant);
    info->image_id = (semantic_kernel_id << 16) | (dtype << 8) | variant;
    info->parameter_bytes = param_bytes(semantic_kernel_id);
    info->instruction_hash = hash_for(semantic_kernel_id, dtype, variant);
    return AEC_DEVICE_SUCCESS;
}

aecDeviceStatus aecDeviceEvaluateKernel(uint32_t semantic_kernel_id, uint32_t dtype, uint32_t variant, uint32_t m, uint32_t n, uint32_t k, uint32_t alignment, uint64_t workspace_bytes, aecDeviceCompletion *completion) {
    aecDeviceKernelInfo info{};
    auto s = aecDeviceResolveKernel(semantic_kernel_id, dtype, variant, &info);
    if (s != AEC_DEVICE_SUCCESS) return s;
    if (variant == 3 && ((m % 8) || (n % 8) || (k % 8) || alignment < 16 || workspace_bytes < 8192)) return AEC_DEVICE_INVALID_ARGUMENT;
    if (variant == 2 && workspace_bytes < 4096) return AEC_DEVICE_INVALID_ARGUMENT;
    if (completion) {
        *completion = {};
        completion->abi_version = AEC_DEVICE_ABI_VERSION;
        completion->status = AEC_DEVICE_SUCCESS;
        completion->virtual_cycles = std::max<uint64_t>(1, uint64_t(m) * n * k / (variant == 3 ? 64 : variant == 2 ? 24 : 8) + 100);
        completion->instructions_retired = completion->virtual_cycles / 4 + 1;
        completion->trace_digest = hash_for(semantic_kernel_id, dtype, variant);
    }
    return AEC_DEVICE_SUCCESS;
}

aecDeviceStatus aecDeviceSubmit(const aecDeviceCommand *command, aecDeviceCompletion *completion) {
    if (!command || command->abi_version != AEC_DEVICE_ABI_VERSION) return AEC_DEVICE_INVALID_ARGUMENT;
    aecDeviceStatus status = maybe_fault(static_cast<uint16_t>(command->opcode));
    uint64_t cycles = 0, retired = 0, bytes = 0;
    if (status == AEC_DEVICE_SUCCESS) {
        if (command->opcode == AEC_DEVICE_OP_H2D) {
            if (!span(command->dst, command->bytes)) status = AEC_DEVICE_INVALID_ADDRESS;
            else {
                std::memcpy(&gmem[command->dst], reinterpret_cast<const void *>(command->host_address), command->bytes);
                bytes = command->bytes;
            }
        } else if (command->opcode == AEC_DEVICE_OP_D2H) {
            if (!span(command->src, command->bytes)) status = AEC_DEVICE_INVALID_ADDRESS;
            else {
                std::memcpy(reinterpret_cast<void *>(command->host_address), &gmem[command->src], command->bytes);
                bytes = command->bytes;
            }
        } else if (command->opcode == AEC_DEVICE_OP_ISA_LAUNCH) {
            status = run_kernel(command);
            retired = status == AEC_DEVICE_SUCCESS ? 64 : 0;
        } else {
            status = AEC_DEVICE_INVALID_ARGUMENT;
        }
    }
    cycles = command->opcode == AEC_DEVICE_OP_ISA_LAUNCH ? 500 : 100 + command->bytes / ((command->flags & AEC_DEVICE_FLAG_ZERO_COPY) ? 64 : 32);
    if (status == AEC_DEVICE_SUCCESS) {
        stats.submitted_commands++;
        if (command->opcode == AEC_DEVICE_OP_H2D || command->opcode == AEC_DEVICE_OP_D2H) {
            stats.dma_commands++;
            stats.channel_commands[std::min<int>(command->channel, 1)]++;
            if (command->flags & AEC_DEVICE_FLAG_ZERO_COPY) stats.zero_copy_commands++;
        }
        if (command->opcode == AEC_DEVICE_OP_ISA_LAUNCH) {
            stats.kernel_commands++;
            stats.isa_launches++;
            stats.instructions_retired += retired;
            stats.last_kernel_handle = command->kernel_handle;
            stats.last_trace_digest = hash_for(uint32_t((command->kernel_handle >> 32) & 0xffff), uint32_t((command->kernel_handle >> 16) & 0xffff), uint32_t(command->kernel_handle & 0xffff));
        }
        stats.last_virtual_cycles = cycles;
        stats.total_virtual_cycles += cycles;
    } else if (status == AEC_DEVICE_ISA_TRAP) {
        stats.isa_traps++;
    }
    if (completion) {
        *completion = {};
        completion->abi_version = AEC_DEVICE_ABI_VERSION;
        completion->status = status;
        completion->sequence = command->sequence;
        completion->virtual_cycles = cycles;
        completion->bytes_completed = bytes;
        completion->instructions_retired = retired;
        completion->trace_digest = stats.last_trace_digest;
    }
    return status;
}

aecDeviceStatus aecDeviceGetStats(aecDeviceStats *out) {
    if (!out) return AEC_DEVICE_INVALID_ARGUMENT;
    *out = stats;
    out->abi_version = AEC_DEVICE_ABI_VERSION;
    return AEC_DEVICE_SUCCESS;
}

aecDeviceStatus aecDeviceResetStats(void) {
    stats = {};
    stats.abi_version = AEC_DEVICE_ABI_VERSION;
    return AEC_DEVICE_SUCCESS;
}

aecDeviceStatus aecDeviceInjectFault(aecDeviceFault f) {
    fault = f;
    return AEC_DEVICE_SUCCESS;
}

} // extern "C"
