// include/basalt/models/qwen4exp/kernels/dual_ple.hpp - Dual-PLE Qwen3.8 Q8_0 table + SwiGLU-4096 aligner + W_v cos gate.
#pragma once

#include "basalt/core/model_file.hpp"
#include "basalt/models/qwen4exp/kernels/ngram.hpp"
#include "basalt/models/qwen4exp/prefill/gemm.hpp"

#include <cstdint>
#include <string>

namespace basalt::kernels {

struct DualPleState {
    static constexpr int kDim = 2048;
    static constexpr int kHidden = 4096;
    static constexpr uint32_t kDps2Magic = 0x32535044u;

    // Device weights (BF16 matrices + FP32 biases)
    uint16_t* w_skip_bf16 = nullptr;   // [2048, 2048]
    uint16_t* w_gate_bf16 = nullptr;   // [4096, 2048]
    uint16_t* w_up_bf16 = nullptr;     // [4096, 2048]
    uint16_t* w_down_bf16 = nullptr;   // [2048, 4096]
    float* b_skip = nullptr;           // [2048]
    float* b_gate = nullptr;           // [4096]
    float* b_up = nullptr;             // [4096]

    // Host mmap / pread table for `dual_ple/table` (Q8_0, 136 B/row)
    int table_fd = -1;
    uint64_t table_offset = 0;
    uint64_t table_bytes = 0;
    uint64_t n_rows = 0;
    uint32_t row_bytes = 136;
    int head_dim = 128;
    int fmt = 2; // Q8_0
    const uint8_t* mmap_base = nullptr;
    size_t mmap_size = 0;
    PleConsts consts{};

    // Runtime blending parameters
    float alpha_v = 0.75f;
    float cos_min = 0.35f;
    bool wv_cos_gate = true;
    bool disabled = false;

    bool enabled() const {
        return !disabled && w_skip_bf16 != nullptr && alpha_v != 0.0f && table_fd >= 0;
    }
};

/// Loads `dual_ple/table` (mmap MADV_RANDOM) and `dual_ple/aligner` (DPS2 -> BF16 weights + FP32 biases on GPU).
/// Applies `DUAL_PLE_DISABLE`, `DUAL_PLE_ALPHA_V`, `DUAL_PLE_COS_MIN` environment overrides.
bool dual_ple_load(const core::FileRange& table_range, const core::FileRange& aligner_range,
                   const core::Json& meta, DualPleState& out, std::string& err);

void dual_ple_free(DualPleState& s);

/// Device scratch bytes needed by `dual_ple_apply_decode` (single-token decode).
uint64_t dual_ple_decode_scratch_bytes();

/// Device scratch bytes needed by `dual_ple_apply_batch` for `T` tokens.
uint64_t dual_ple_batch_scratch_bytes(int T);

/// Host-side gather (outside CUDA graph capture): hashes tokens, reads Q8_0 rows via mmap/pread,
/// dequantizes into `host_buf` (`T * 2048` floats).
bool dual_ple_gather_host(const DualPleState& s, const int32_t* tokens, const int32_t* prev2,
                          int T, float* host_buf, std::string& err);

/// Host-side gather + async H2D copy into `dev_emb`.
bool dual_ple_gather_to_device(const DualPleState& s, const int32_t* tokens, const int32_t* prev2,
                               int T, float* host_buf, float* dev_emb, void* stream, std::string& err);

/// Multi-token decode/verify path (capture-safe, uses `bf16_gemv_fp32_mmvf_multi` for T = 1..8).
void dual_ple_apply_multi(const DualPleState& s, const uint16_t* value_bf16, const float* dev_emb,
                          float* d_val_4, int T, void* scratch, void* stream);

/// Single-token decode path (capture-safe): runs SwiGLU-4096 on `dev_emb` [2048], projects via `value_bf16`
/// to `val_38`, and blends into `d_value_4` [2048] in-place with `dual_ple_wv_cos_gate_kernel`.
void dual_ple_apply_decode(const DualPleState& s, const uint16_t* value_bf16, const float* dev_emb,
                           float* d_value_4, void* scratch, void* stream);

/// Batch prefill path: runs SwiGLU-4096 via `gemm.bf16`, projects via `value_bf16` to `val_38`,
/// and blends into `d_val_4` [T, 2048] in-place.
void dual_ple_apply_batch(const DualPleState& s, basalt::prefill::Gemm& gemm, const uint16_t* value_bf16,
                          const float* dev_emb, float* d_val_4, int T, void* scratch, void* stream);

}  // namespace basalt::kernels
