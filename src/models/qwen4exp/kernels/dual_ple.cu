// src/models/qwen4exp/kernels/dual_ple.cu - Dual-PLE loader, SwiGLU-4096 kernels, and W_v cosine gate.
#include "basalt/models/qwen4exp/kernels/dual_ple.hpp"

#include "basalt/kernels/bf16_bits.hpp"
#include "basalt/kernels/bf16_gemv.hpp"
#include "basalt/log.hpp"

#include <cuda_runtime.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace basalt::kernels {
namespace {

inline float f32_from_f16_host(uint16_t h) {
    const uint32_t s = (uint32_t) (h & 0x8000u) << 16;
    const uint32_t e = (h >> 10) & 0x1fu;
    const uint32_t m = h & 0x3ffu;
    uint32_t bits = 0;
    if (e == 0) {
        if (m == 0) {
            bits = s;
        } else {
            uint32_t mm = m;
            uint32_t ee = 127 - 14;
            while ((mm & 0x400u) == 0) {
                mm <<= 1;
                --ee;
            }
            mm &= 0x3ffu;
            bits = s | (ee << 23) | (mm << 13);
        }
    } else if (e == 31) {
        bits = s | 0x7f800000u | (m << 13);
    } else {
        bits = s | ((e + (127 - 15)) << 23) | (m << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

inline void dequant_q8_0_row(const uint8_t* row, float* out, int hd) {
    const int n_blocks = hd / 32;
    for (int b = 0; b < n_blocks; ++b) {
        const uint8_t* blk = row + b * 34;
        const uint16_t sc16 = (uint16_t) blk[0] | ((uint16_t) blk[1] << 8);
        const float d = f32_from_f16_host(sc16);
        const int8_t* qs = (const int8_t*) (blk + 2);
        float* dst = out + b * 32;
        for (int i = 0; i < 32; ++i) {
            dst[i] = d * (float) qs[i];
        }
    }
}

__global__ void dual_ple_rmsnorm_kernel(const float* __restrict__ z, float* __restrict__ z_norm, int T, int dim) {
    const int t = blockIdx.x;
    if (t >= T) return;
    const float* x = z + (size_t) t * dim;
    float* y = z_norm + (size_t) t * dim;
    __shared__ float s_sum[256];
    float acc = 0.0f;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        const float v = x[i];
        acc += v * v;
    }
    s_sum[threadIdx.x] = acc;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) s_sum[threadIdx.x] += s_sum[threadIdx.x + s];
        __syncthreads();
    }
    const float inv_rms = rsqrtf(s_sum[0] / (float) dim + 1e-6f);
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        y[i] = x[i] * inv_rms;
    }
}

__global__ void dual_ple_swiglu_act_kernel(const float* __restrict__ gate, const float* __restrict__ b_gate,
                                           const float* __restrict__ up, const float* __restrict__ b_up,
                                           float* __restrict__ h, int T, int hidden) {
    const size_t idx = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    const size_t total = (size_t) T * hidden;
    if (idx >= total) return;
    const int col = (int) (idx % (size_t) hidden);
    const float g = gate[idx] + b_gate[col];
    const float u = up[idx] + b_up[col];
    const float sig = 1.0f / (1.0f + expf(-g));
    h[idx] = (g * sig) * u;
}

__global__ void dual_ple_add_bias_skip_kernel(const float* __restrict__ skip, const float* __restrict__ b_skip,
                                              const float* __restrict__ down, float* __restrict__ out,
                                              int T, int dim) {
    const size_t idx = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    const size_t total = (size_t) T * dim;
    if (idx >= total) return;
    const int col = (int) (idx % (size_t) dim);
    out[idx] = skip[idx] + b_skip[col] + down[idx];
}

__global__ void dual_ple_wv_cos_gate_kernel(float* __restrict__ val_4, const float* __restrict__ val_38,
                                            int T, int dim, float alpha_v, float cos_min, bool wv_cos_gate, bool diag) {
    const int t = blockIdx.x;
    if (t >= T) return;
    float* v4 = val_4 + (size_t) t * dim;
    const float* v38 = val_38 + (size_t) t * dim;

    __shared__ float s_dot[256];
    __shared__ float s_n4[256];
    __shared__ float s_n38[256];
    float d_acc = 0.0f, n4_acc = 0.0f, n38_acc = 0.0f;
    if (wv_cos_gate) {
        for (int i = threadIdx.x; i < dim; i += blockDim.x) {
            const float a = v4[i];
            const float b = v38[i];
            d_acc += a * b;
            n4_acc += a * a;
            n38_acc += b * b;
        }
    }
    s_dot[threadIdx.x] = d_acc;
    s_n4[threadIdx.x] = n4_acc;
    s_n38[threadIdx.x] = n38_acc;
    __syncthreads();
    if (wv_cos_gate) {
        for (int s = blockDim.x / 2; s > 0; s >>= 1) {
            if (threadIdx.x < s) {
                s_dot[threadIdx.x] += s_dot[threadIdx.x + s];
                s_n4[threadIdx.x] += s_n4[threadIdx.x + s];
                s_n38[threadIdx.x] += s_n38[threadIdx.x + s];
            }
            __syncthreads();
        }
    }
    float a_eff = alpha_v;
    if (wv_cos_gate) {
        const float denom = sqrtf(fmaxf(s_n4[0], 1e-12f)) * sqrtf(fmaxf(s_n38[0], 1e-12f));
        const float cos_v = s_dot[0] / fmaxf(denom, 1e-12f);
        const float inv = 1.0f / fmaxf(1e-6f, 1.0f - cos_min);
        const float u = fminf(1.0f, fmaxf(0.0f, (cos_v - cos_min) * inv));
        a_eff = alpha_v * u;
        if (diag && threadIdx.x == 0) {
            printf("DUAL_PLE_COS t=%d cos=%.6f a_eff=%.6f n4=%.4f n38=%.4f\n",
                   t, cos_v, a_eff, sqrtf(fmaxf(s_n4[0], 0.0f)), sqrtf(fmaxf(s_n38[0], 0.0f)));
        }
    }
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        v4[i] += a_eff * (v38[i] - v4[i]);
    }
}

__global__ void dual_ple_f32_to_bf16_kernel(const float* __restrict__ src, uint16_t* __restrict__ dst, size_t n) {
    const size_t idx = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) dst[idx] = bf16_from_f32(src[idx]);
}

bool upload_f32_as_bf16(const float* src, size_t count, uint16_t*& dev_ptr, std::string& err) {
    std::vector<uint16_t> bf16(count);
    for (size_t i = 0; i < count; ++i) bf16[i] = bf16_from_f32(src[i]);
    if (cudaMalloc((void**) &dev_ptr, count * sizeof(uint16_t)) != cudaSuccess ||
        cudaMemcpy(dev_ptr, bf16.data(), count * sizeof(uint16_t), cudaMemcpyHostToDevice) != cudaSuccess) {
        err = "dual_ple: out of device memory for BF16 aligner matrix";
        return false;
    }
    return true;
}

bool upload_f32(const float* src, size_t count, float*& dev_ptr, std::string& err) {
    if (cudaMalloc((void**) &dev_ptr, count * sizeof(float)) != cudaSuccess ||
        cudaMemcpy(dev_ptr, src, count * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) {
        err = "dual_ple: out of device memory for FP32 aligner vector";
        return false;
    }
    return true;
}

}  // namespace

bool dual_ple_load(const core::FileRange& table_range, const core::FileRange& aligner_range,
                   const core::Json& meta, DualPleState& out, std::string& err) {
    dual_ple_free(out);
    if (table_range.empty() || aligner_range.empty()) return true;

    const char* dis_env = std::getenv("DUAL_PLE_DISABLE");
    if (dis_env != nullptr && std::atoi(dis_env) != 0) {
        out.disabled = true;
        basalt::log::info("basalt dual_ple", "disabled by DUAL_PLE_DISABLE=1 (running stock PLE)");
        return true;
    }

    const core::Json* dp = meta.get("dual_ple");
    if (dp == nullptr || !dp->is_object()) {
        err = "dual_ple: pack has sections but lacks meta.dual_ple";
        return false;
    }
    auto get_f = [&](const char* k, float def) -> float {
        const core::Json* v = dp->get(k);
        return (v != nullptr && v->is_number()) ? (float) v->num() : def;
    };
    out.alpha_v = get_f("alpha_v", 0.75f);
    out.cos_min = get_f("cos_min", 0.35f);
    if (const core::Json* wg = dp->get("wv_cos_gate"); wg != nullptr && wg->type == core::Json::Type::Bool) {
        out.wv_cos_gate = wg->b;
    }
    if (const char* av_env = std::getenv("DUAL_PLE_ALPHA_V")) out.alpha_v = std::strtof(av_env, nullptr);
    if (const char* cm_env = std::getenv("DUAL_PLE_COS_MIN")) out.cos_min = std::strtof(cm_env, nullptr);
    if (const char* cg_env = std::getenv("DUAL_PLE_WV_COS_GATE")) out.wv_cos_gate = (std::atoi(cg_env) != 0);

    const core::Json* mult = dp->get("mult");
    const core::Json* offs = dp->get("offsets");
    const core::Json* vszs = dp->get("vocab_sizes");
    if (!mult || !offs || !vszs || mult->items.size() < NGRAM_SIZE ||
        offs->items.size() != PLE_N_HEADS || vszs->items.size() != PLE_N_HEADS) {
        err = "dual_ple: meta.dual_ple lacks valid hash constants";
        return false;
    }
    for (int i = 0; i < NGRAM_SIZE; ++i) out.consts.mult[i] = mult->items[(size_t) i].u;
    for (int h = 0; h < PLE_N_HEADS; ++h) {
        out.consts.offset[h] = offs->items[(size_t) h].u;
        out.consts.vocab[h] = vszs->items[(size_t) h].u;
    }
    if (const core::Json* eos = dp->get("eos_token_id"); eos != nullptr && eos->type == core::Json::Type::Int) {
        out.consts.eos = (int32_t) eos->i64();
    }

    out.n_rows = dp->get("n_rows") ? dp->get("n_rows")->u : 320001536ULL;
    out.row_bytes = dp->get("row_bytes") ? (uint32_t) dp->get("row_bytes")->u : 136u;
    out.head_dim = dp->get("head_dim") ? (int) dp->get("head_dim")->u : 128;
    out.fmt = dp->get("fmt") ? (int) dp->get("fmt")->u : 2;
    if (table_range.bytes < out.n_rows * (uint64_t) out.row_bytes) {
        err = "dual_ple: dual_ple/table section is smaller than n_rows * row_bytes";
        return false;
    }

    // 1. Load aligner (`DPS2` binary OR `safetensors` with W_skip, b_skip, W_gate, b_gate, W_up, b_up, W_down)
    std::vector<uint8_t> al_buf;
    if (!core::read_range(aligner_range, al_buf, err)) return false;
    const size_t expected_al = 16ULL + (2048ULL * 2048 + 2048 + 4096ULL * 2048 + 4096 + 4096ULL * 2048 + 4096 + 2048ULL * 4096) * 4ULL;
    uint32_t hdr[4] = {};
    if (al_buf.size() >= 16) {
        std::memcpy(hdr, al_buf.data(), 16);
    }
    const bool is_dps2 = (al_buf.size() == expected_al &&
                          hdr[0] == DualPleState::kDps2Magic && hdr[1] == 2048 && hdr[2] == 4096 && hdr[3] == 2048);
    if (is_dps2) {
        const float* fp = (const float*) (al_buf.data() + 16);
        auto next_f = [&](size_t n) -> const float* { const float* p = fp; fp += n; return p; };
        if (!upload_f32_as_bf16(next_f(2048ULL * 2048), 2048ULL * 2048, out.w_skip_bf16, err) ||
            !upload_f32(next_f(2048ULL), 2048ULL, out.b_skip, err) ||
            !upload_f32_as_bf16(next_f(4096ULL * 2048), 4096ULL * 2048, out.w_gate_bf16, err) ||
            !upload_f32(next_f(4096ULL), 4096ULL, out.b_gate, err) ||
            !upload_f32_as_bf16(next_f(4096ULL * 2048), 4096ULL * 2048, out.w_up_bf16, err) ||
            !upload_f32(next_f(4096ULL), 4096ULL, out.b_up, err) ||
            !upload_f32_as_bf16(next_f(2048ULL * 4096), 2048ULL * 4096, out.w_down_bf16, err)) {
            dual_ple_free(out);
            return false;
        }
    } else {
        uint64_t st_hlen = 0;
        if (al_buf.size() < 16) {
            err = "dual_ple: dual_ple/aligner buffer too small";
            return false;
        }
        std::memcpy(&st_hlen, al_buf.data(), sizeof(uint64_t));
        if (st_hlen == 0 || st_hlen > (16ULL << 20) || 8ULL + st_hlen > al_buf.size() || al_buf[8] != '{') {
            err = "dual_ple: invalid DPS2/safetensors header in dual_ple/aligner";
            return false;
        }
        core::Json st_root;
        if (!core::parse_json(reinterpret_cast<const char*>(al_buf.data() + 8), (size_t) st_hlen, st_root, err) ||
            !st_root.is_object()) {
            err = "dual_ple: failed to parse safetensors header: " + err;
            return false;
        }
        const size_t data_base = 8ULL + (size_t) st_hlen;
        auto load_st = [&](const char* tname, size_t count, bool as_bf16, uint16_t*& bf16_dst, float*& f32_dst) -> bool {
            const core::Json* tj = st_root.get(tname);
            const core::Json* dt = tj ? tj->get("dtype") : nullptr;
            const core::Json* offs = tj ? tj->get("data_offsets") : nullptr;
            if (!tj || !dt || dt->type != core::Json::Type::String || !offs || offs->items.size() != 2) {
                err = std::string("dual_ple: missing/invalid safetensors entry for ") + tname;
                return false;
            }
            const size_t off0 = (size_t) offs->items[0].u;
            const size_t off1 = (size_t) offs->items[1].u;
            const bool is_f32 = (dt->s == "F32");
            const bool is_bf16 = (dt->s == "BF16");
            const size_t elem_sz = is_f32 ? 4 : (is_bf16 ? 2 : 0);
            if (elem_sz == 0 || off1 <= off0 || (off1 - off0) != count * elem_sz || data_base + off1 > al_buf.size()) {
                err = std::string("dual_ple: bad dtype/size for safetensors ") + tname;
                return false;
            }
            const uint8_t* ptr = al_buf.data() + data_base + off0;
            if (is_f32) {
                const float* fptr = reinterpret_cast<const float*>(ptr);
                return as_bf16 ? upload_f32_as_bf16(fptr, count, bf16_dst, err)
                               : upload_f32(fptr, count, f32_dst, err);
            }
            if (as_bf16) {
                if (cudaMalloc((void**) &bf16_dst, count * sizeof(uint16_t)) != cudaSuccess ||
                    cudaMemcpy(bf16_dst, ptr, count * sizeof(uint16_t), cudaMemcpyHostToDevice) != cudaSuccess) {
                    err = "dual_ple: out of device memory for BF16 aligner matrix";
                    return false;
                }
                return true;
            }
            std::vector<float> tmp_f32(count);
            const uint16_t* u16 = reinterpret_cast<const uint16_t*>(ptr);
            for (size_t i = 0; i < count; ++i) {
                uint32_t u = ((uint32_t) u16[i]) << 16;
                std::memcpy(&tmp_f32[i], &u, sizeof(float));
            }
            return upload_f32(tmp_f32.data(), count, f32_dst, err);
        };
        float* dummy_f = nullptr;
        uint16_t* dummy_b = nullptr;
        if (!load_st("W_skip", 2048ULL * 2048, true,  out.w_skip_bf16, dummy_f) ||
            !load_st("b_skip", 2048ULL,        false, dummy_b,         out.b_skip) ||
            !load_st("W_gate", 4096ULL * 2048, true,  out.w_gate_bf16, dummy_f) ||
            !load_st("b_gate", 4096ULL,        false, dummy_b,         out.b_gate) ||
            !load_st("W_up",   4096ULL * 2048, true,  out.w_up_bf16,   dummy_f) ||
            !load_st("b_up",   4096ULL,        false, dummy_b,         out.b_up) ||
            !load_st("W_down", 2048ULL * 4096, true,  out.w_down_bf16, dummy_f)) {
            dual_ple_free(out);
            return false;
        }
    }

    // 2. Open `dual_ple/table` with lazy mmap (MADV_RANDOM)
    out.table_fd = ::open(table_range.path.c_str(), O_RDONLY);
    if (out.table_fd < 0) {
        dual_ple_free(out);
        err = "dual_ple: failed to open table file";
        return false;
    }
    struct stat st {};
    if (::fstat(out.table_fd, &st) != 0 || (uint64_t) st.st_size < table_range.offset + table_range.bytes) {
        dual_ple_free(out);
        err = "dual_ple: table file fstat/bounds check failed";
        return false;
    }
    void* mp = ::mmap(nullptr, (size_t) table_range.bytes, PROT_READ, MAP_SHARED, out.table_fd, (off_t) table_range.offset);
    if (mp != MAP_FAILED) {
        ::madvise(mp, (size_t) table_range.bytes, MADV_RANDOM);
        out.mmap_base = static_cast<const uint8_t*>(mp);
        out.mmap_size = (size_t) table_range.bytes;
    }
    out.table_offset = table_range.offset;
    out.table_bytes = table_range.bytes;

    basalt::log::info("basalt dual_ple",
                      "loaded Dual-PLE (Q8_0 %.2f GiB %s, SwiGLU-4096 BF16 ~56 MiB, alpha_v=%.2f, cos_min=%.2f, wv_cos_gate=%d)",
                      (double) out.table_bytes / (1024.0 * 1024.0 * 1024.0),
                      out.mmap_base ? "mmap" : "pread",
                      out.alpha_v, out.cos_min, (int) out.wv_cos_gate);
    return true;
}

void dual_ple_free(DualPleState& s) {
    if (s.w_skip_bf16) cudaFree(s.w_skip_bf16);
    if (s.w_gate_bf16) cudaFree(s.w_gate_bf16);
    if (s.w_up_bf16) cudaFree(s.w_up_bf16);
    if (s.w_down_bf16) cudaFree(s.w_down_bf16);
    if (s.b_skip) cudaFree(s.b_skip);
    if (s.b_gate) cudaFree(s.b_gate);
    if (s.b_up) cudaFree(s.b_up);
    if (s.mmap_base != nullptr && s.mmap_base != MAP_FAILED) {
        ::munmap(const_cast<uint8_t*>(s.mmap_base), s.mmap_size);
    }
    if (s.table_fd >= 0) ::close(s.table_fd);
    s = DualPleState{};
}

uint64_t dual_ple_decode_scratch_bytes() {
    // d_zn[2048] + d_skip[2048] + d_gate[4096] + d_up[4096] + d_h[4096] + d_down[2048] + d_aligned[2048] + d_val38[2048]
    return (2048ULL * 4 + 4096ULL * 3 + 2048ULL) * sizeof(float);
}

uint64_t dual_ple_batch_scratch_bytes(int T) {
    const size_t n = (size_t) std::max(T, 1);
    const size_t f32_elems = n * (2048ULL * 4 + 4096ULL * 3 + 2048ULL);
    const size_t bf16_elems = n * 4096ULL;
    return f32_elems * sizeof(float) + bf16_elems * sizeof(uint16_t) + 1024ULL;
}

bool dual_ple_gather_host(const DualPleState& s, const int32_t* tokens, const int32_t* prev2,
                          int T, float* host_buf, std::string& err) {
    if (!s.enabled() || T < 1) return true;
    if (T <= 8 && std::getenv("DUAL_PLE_COS_DIAG") != nullptr && std::atoi(std::getenv("DUAL_PLE_COS_DIAG")) != 0) {
        std::fprintf(stderr, "DUAL_PLE_VERIFY T=%d toks=[", T);
        for (int i = 0; i < T; ++i) std::fprintf(stderr, "%d%s", tokens[i], i + 1 < T ? "," : "]\n");
    }
    constexpr int n_prev = NGRAM_SIZE - 1;
    std::vector<int32_t> prev((size_t) T * n_prev);
    for (int i = 0; i < T; ++i) {
        for (int j = 0; j < n_prev; ++j) {
            const int p_idx = i - (n_prev - j);
            prev[(size_t) i * n_prev + j] = (p_idx < 0) ? prev2[n_prev + p_idx] : tokens[p_idx];
        }
    }
    std::vector<uint32_t> rows((size_t) T * PLE_N_HEADS);
    ngram_rows(tokens, prev.data(), T, s.consts, rows.data());
    uint8_t row_buf[256];
    for (int t = 0; t < T; ++t) {
        for (int h = 0; h < PLE_N_HEADS; ++h) {
            const uint32_t r = rows[(size_t) t * PLE_N_HEADS + h];
            float* dst = host_buf + ((size_t) t * PLE_N_HEADS + h) * s.head_dim;
            if ((uint64_t) r >= s.n_rows) {
                std::memset(dst, 0, (size_t) s.head_dim * sizeof(float));
                continue;
            }
            const uint8_t* src_ptr = nullptr;
            if (s.mmap_base != nullptr) {
                src_ptr = s.mmap_base + (size_t) r * s.row_bytes;
            } else {
                const ssize_t rd = ::pread(s.table_fd, row_buf, s.row_bytes, (off_t) (s.table_offset + (uint64_t) r * s.row_bytes));
                if (rd != (ssize_t) s.row_bytes) {
                    err = "dual_ple: pread short read on table";
                    return false;
                }
                src_ptr = row_buf;
            }
            dequant_q8_0_row(src_ptr, dst, s.head_dim);
        }
    }
    return true;
}

bool dual_ple_gather_to_device(const DualPleState& s, const int32_t* tokens, const int32_t* prev2,
                               int T, float* host_buf, float* dev_emb, void* stream, std::string& err) {
    if (!s.enabled() || T < 1) return true;
    if (!dual_ple_gather_host(s, tokens, prev2, T, host_buf, err)) return false;
    if (cudaMemcpyAsync(dev_emb, host_buf, (size_t) T * DualPleState::kDim * sizeof(float),
                        cudaMemcpyHostToDevice, (cudaStream_t) stream) != cudaSuccess) {
        err = "dual_ple: cudaMemcpyAsync failed for dev_emb";
        return false;
    }
    return true;
}

void dual_ple_apply_multi(const DualPleState& s, const uint16_t* value_bf16, const float* dev_emb,
                          float* d_val_4, int T, void* scratch, void* stream) {
    if (!s.enabled() || T < 1 || dev_emb == nullptr || d_val_4 == nullptr || scratch == nullptr) return;
    cudaStream_t st = (cudaStream_t) stream;
    uint8_t* raw = (uint8_t*) scratch;
    auto take_f = [&](size_t elems) -> float* {
        float* ptr = (float*) raw;
        raw += ((elems * sizeof(float) + 255) & ~(size_t) 255);
        return ptr;
    };
    float* d_zn = take_f((size_t) T * 2048);
    float* d_skip = take_f((size_t) T * 2048);
    float* d_gate = take_f((size_t) T * 4096);
    float* d_up = take_f((size_t) T * 4096);
    float* d_h = take_f((size_t) T * 4096);
    float* d_down = take_f((size_t) T * 2048);
    float* d_aligned = take_f((size_t) T * 2048);
    float* d_val38 = take_f((size_t) T * 2048);

    const size_t n2k = (size_t) T * 2048;
    const size_t n4k = (size_t) T * 4096;
    bf16_gemv_fp32_mmvf_multi(dev_emb, 2048, s.w_skip_bf16, d_skip, 2048, 2048, 2048, T, stream);
    dual_ple_rmsnorm_kernel<<<T, 256, 0, st>>>(dev_emb, d_zn, T, 2048);
    bf16_gemv_fp32_mmvf_multi(d_zn, 2048, s.w_gate_bf16, d_gate, 4096, 2048, 4096, T, stream);
    bf16_gemv_fp32_mmvf_multi(d_zn, 2048, s.w_up_bf16, d_up, 4096, 2048, 4096, T, stream);
    dual_ple_swiglu_act_kernel<<<(unsigned) ((n4k + 255) / 256), 256, 0, st>>>(d_gate, s.b_gate, d_up, s.b_up, d_h, T, 4096);
    bf16_gemv_fp32_mmvf_multi(d_h, 4096, s.w_down_bf16, d_down, 2048, 4096, 2048, T, stream);
    dual_ple_add_bias_skip_kernel<<<(unsigned) ((n2k + 255) / 256), 256, 0, st>>>(d_skip, s.b_skip, d_down, d_aligned, T, 2048);
    bf16_gemv_fp32_mmvf_multi(d_aligned, 2048, value_bf16, d_val38, 2048, 2048, 2048, T, stream);
    const bool diag = (std::getenv("DUAL_PLE_COS_DIAG") != nullptr && std::atoi(std::getenv("DUAL_PLE_COS_DIAG")) != 0);
    dual_ple_wv_cos_gate_kernel<<<T, 256, 0, st>>>(d_val_4, d_val38, T, 2048, s.alpha_v, s.cos_min, s.wv_cos_gate, diag);
}

void dual_ple_apply_decode(const DualPleState& s, const uint16_t* value_bf16, const float* dev_emb,
                           float* d_value_4, void* scratch, void* stream) {
    if (!s.enabled() || dev_emb == nullptr || d_value_4 == nullptr || scratch == nullptr) return;
    cudaStream_t st = (cudaStream_t) stream;
    float* p = (float*) scratch;
    float* d_zn = p; p += 2048;
    float* d_skip = p; p += 2048;
    float* d_gate = p; p += 4096;
    float* d_up = p; p += 4096;
    float* d_h = p; p += 4096;
    float* d_down = p; p += 2048;
    float* d_aligned = p; p += 2048;
    float* d_val38 = p;

    bf16_gemv_fp32_mmvf(dev_emb, s.w_skip_bf16, d_skip, 2048, 2048, stream);
    dual_ple_rmsnorm_kernel<<<1, 256, 0, st>>>(dev_emb, d_zn, 1, 2048);
    bf16_gemv_fp32_mmvf(d_zn, s.w_gate_bf16, d_gate, 2048, 4096, stream);
    bf16_gemv_fp32_mmvf(d_zn, s.w_up_bf16, d_up, 2048, 4096, stream);
    dual_ple_swiglu_act_kernel<<<4096 / 256, 256, 0, st>>>(d_gate, s.b_gate, d_up, s.b_up, d_h, 1, 4096);
    bf16_gemv_fp32_mmvf(d_h, s.w_down_bf16, d_down, 4096, 2048, stream);
    dual_ple_add_bias_skip_kernel<<<2048 / 256, 256, 0, st>>>(d_skip, s.b_skip, d_down, d_aligned, 1, 2048);
    bf16_gemv_fp32_mmvf(d_aligned, value_bf16, d_val38, 2048, 2048, stream);
    const bool diag = (std::getenv("DUAL_PLE_COS_DIAG") != nullptr && std::atoi(std::getenv("DUAL_PLE_COS_DIAG")) != 0);
    dual_ple_wv_cos_gate_kernel<<<1, 256, 0, st>>>(d_value_4, d_val38, 1, 2048, s.alpha_v, s.cos_min, s.wv_cos_gate, diag);
}

void dual_ple_apply_batch(const DualPleState& s, basalt::prefill::Gemm& gemm, const uint16_t* value_bf16,
                          const float* dev_emb, float* d_val_4, int T, void* scratch, void* stream) {
    if (!s.enabled() || T < 1 || dev_emb == nullptr || d_val_4 == nullptr || scratch == nullptr) return;
    cudaStream_t st = (cudaStream_t) stream;
    uint8_t* raw = (uint8_t*) scratch;
    auto take_f = [&](size_t elems) -> float* {
        float* ptr = (float*) raw;
        raw += ((elems * sizeof(float) + 255) & ~(size_t) 255);
        return ptr;
    };
    float* d_zn = take_f((size_t) T * 2048);
    float* d_skip = take_f((size_t) T * 2048);
    float* d_gate = take_f((size_t) T * 4096);
    float* d_up = take_f((size_t) T * 4096);
    float* d_h = take_f((size_t) T * 4096);
    float* d_down = take_f((size_t) T * 2048);
    float* d_aligned = take_f((size_t) T * 2048);
    float* d_val38 = take_f((size_t) T * 2048);
    uint16_t* d_bf16 = (uint16_t*) raw;

    const size_t n2k = (size_t) T * 2048;
    const size_t n4k = (size_t) T * 4096;
    dual_ple_f32_to_bf16_kernel<<<(unsigned) ((n2k + 255) / 256), 256, 0, st>>>(dev_emb, d_bf16, n2k);
    gemm.bf16(d_bf16, s.w_skip_bf16, d_skip, T, 2048, 2048);

    dual_ple_rmsnorm_kernel<<<T, 256, 0, st>>>(dev_emb, d_zn, T, 2048);
    dual_ple_f32_to_bf16_kernel<<<(unsigned) ((n2k + 255) / 256), 256, 0, st>>>(d_zn, d_bf16, n2k);
    gemm.bf16(d_bf16, s.w_gate_bf16, d_gate, T, 4096, 2048);
    gemm.bf16(d_bf16, s.w_up_bf16, d_up, T, 4096, 2048);

    dual_ple_swiglu_act_kernel<<<(unsigned) ((n4k + 255) / 256), 256, 0, st>>>(d_gate, s.b_gate, d_up, s.b_up, d_h, T, 4096);
    dual_ple_f32_to_bf16_kernel<<<(unsigned) ((n4k + 255) / 256), 256, 0, st>>>(d_h, d_bf16, n4k);
    gemm.bf16(d_bf16, s.w_down_bf16, d_down, T, 2048, 4096);

    dual_ple_add_bias_skip_kernel<<<(unsigned) ((n2k + 255) / 256), 256, 0, st>>>(d_skip, s.b_skip, d_down, d_aligned, T, 2048);
    dual_ple_f32_to_bf16_kernel<<<(unsigned) ((n2k + 255) / 256), 256, 0, st>>>(d_aligned, d_bf16, n2k);
    gemm.bf16(d_bf16, value_bf16, d_val38, T, 2048, 2048);

    const bool diag = (std::getenv("DUAL_PLE_COS_DIAG") != nullptr && std::atoi(std::getenv("DUAL_PLE_COS_DIAG")) != 0);
    dual_ple_wv_cos_gate_kernel<<<T, 256, 0, st>>>(d_val_4, d_val38, T, 2048, s.alpha_v, s.cos_min, s.wv_cos_gate, diag);
}

}  // namespace basalt::kernels
