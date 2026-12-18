/******************************************************************************
 * Copyright (c) 2026.
 *
 * Fused-search binding derived from the FlashAttention / Block-Sparse-Attention
 * forward interface. The reference source remains untouched.
 ******************************************************************************/

#include <cmath>
#include <torch/python.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cutlass/numeric_types.h>

#include "flash.h"
#include "hardware_info.h"

#define CHECK_CUDA(x) TORCH_CHECK((x).is_cuda(), #x " must be a CUDA tensor")
#define CHECK_CONTIGUOUS(x) TORCH_CHECK((x).is_contiguous(), #x " must be contiguous")

namespace FLASH_NAMESPACE {

void sparse_varlen_fused_search_fwd_impl(
        const at::Tensor &q,
        const at::Tensor &k,
        const at::Tensor &v,
        const at::Tensor &cu_seqlens_q,
        const at::Tensor &cu_seqlens_k,
        int64_t max_seqlen_q,
        const at::Tensor &block_indices,
        int64_t num_k_blocks,
        int64_t text_block_start,
        double text_amp,
        at::Tensor &out,
        at::Tensor &lse,
        at::Tensor &block_weight,
        bool is_causal,
        bool use_old_lse_softmax) {
    at::cuda::CUDAGuard device_guard{q.device()};

    CHECK_CUDA(q); CHECK_CUDA(k); CHECK_CUDA(v);
    CHECK_CUDA(cu_seqlens_q); CHECK_CUDA(cu_seqlens_k);
    CHECK_CUDA(block_indices); CHECK_CUDA(out); CHECK_CUDA(lse);
    CHECK_CUDA(block_weight);
    TORCH_CHECK(
        q.device() == k.device() && q.device() == v.device()
            && q.device() == cu_seqlens_q.device()
            && q.device() == cu_seqlens_k.device()
            && q.device() == block_indices.device()
            && q.device() == out.device() && q.device() == lse.device()
            && q.device() == block_weight.device(),
        "all tensors must be on the same CUDA device");
    CHECK_CONTIGUOUS(q); CHECK_CONTIGUOUS(k); CHECK_CONTIGUOUS(v);
    CHECK_CONTIGUOUS(cu_seqlens_q); CHECK_CONTIGUOUS(cu_seqlens_k);
    CHECK_CONTIGUOUS(block_indices); CHECK_CONTIGUOUS(out);
    CHECK_CONTIGUOUS(lse); CHECK_CONTIGUOUS(block_weight);

    TORCH_CHECK(q.scalar_type() == at::kBFloat16, "q/k/v must be bfloat16");
    TORCH_CHECK(k.scalar_type() == q.scalar_type() && v.scalar_type() == q.scalar_type(),
                "q, k, and v must have the same dtype");
    TORCH_CHECK(out.scalar_type() == q.scalar_type(), "out must match q dtype");
    TORCH_CHECK(lse.scalar_type() == at::kFloat, "lse must be float32");
    TORCH_CHECK(
        block_weight.scalar_type() == at::kBFloat16
            || block_weight.scalar_type() == at::kHalf,
        "block_weight must be bfloat16 or float16");
    TORCH_CHECK(cu_seqlens_q.scalar_type() == at::kInt,
                "cu_seqlens_q must be int32");
    TORCH_CHECK(cu_seqlens_k.scalar_type() == at::kInt,
                "cu_seqlens_k must be int32");
    TORCH_CHECK(block_indices.scalar_type() == at::kInt,
                "block_indices must be int32");

    TORCH_CHECK(q.dim() == 3 && k.dim() == 3 && v.dim() == 3,
                "q, k, and v must have shape [total_tokens, heads, 128]");
    const int64_t total_q = q.size(0);
    const int64_t total_k = k.size(0);
    const int64_t heads = q.size(1);
    constexpr int kHeadDim = 128;
    TORCH_CHECK(q.size(2) == kHeadDim, "only head dimension 128 is supported");
    TORCH_CHECK(k.sizes() == at::IntArrayRef({total_k, heads, kHeadDim}),
                "k must have shape [total_k, heads, 128]");
    TORCH_CHECK(v.sizes() == k.sizes(), "v must have the same shape as k");
    TORCH_CHECK(out.sizes() == q.sizes(), "out must have the same shape as q");

    TORCH_CHECK(cu_seqlens_q.dim() == 1 && cu_seqlens_k.dim() == 1,
                "cu_seqlens tensors must be one-dimensional");
    const int64_t batch = cu_seqlens_q.numel() - 1;
    TORCH_CHECK(batch > 0 && cu_seqlens_k.numel() == batch + 1,
                "cu_seqlens_q and cu_seqlens_k must both have batch + 1 entries");
    TORCH_CHECK(block_indices.dim() == 4,
                "block_indices must have shape [B, H, Q_blocks, max_selected]");
    TORCH_CHECK(block_indices.size(0) == batch && block_indices.size(1) == heads,
                "block_indices batch/head dimensions do not match q");
    const int64_t num_m_blocks = block_indices.size(2);
    const int64_t max_selected_blocks = block_indices.size(3);
    TORCH_CHECK(max_seqlen_q > 0 && (max_seqlen_q + 127) / 128 == num_m_blocks,
                "block_indices Q_blocks must equal ceil(max_seqlen_q / 128)");
    TORCH_CHECK(num_k_blocks > 0, "num_k_blocks must be positive");
    TORCH_CHECK(lse.sizes() == at::IntArrayRef({heads, total_q}),
                "lse must have shape [heads, total_q]");
    TORCH_CHECK(
        block_weight.sizes()
            == at::IntArrayRef({batch, heads, num_m_blocks, num_k_blocks, 128}),
        "block_weight must have shape [B, H, Q_blocks, K_blocks, 128]");

    auto [cc_major, cc_minor] = get_compute_capability(get_current_device());
    TORCH_CHECK(cc_major == 8,
                "this optimized kernel currently supports Ampere (SM80-SM89) only");

    Flash_fwd_params params{};
    params.is_bf16 = true;
    params.q_ptr = q.data_ptr(); params.k_ptr = k.data_ptr();
    params.v_ptr = v.data_ptr(); params.o_ptr = out.data_ptr();
    params.q_row_stride = q.stride(0); params.k_row_stride = k.stride(0);
    params.v_row_stride = v.stride(0); params.o_row_stride = out.stride(0);
    params.q_head_stride = q.stride(1); params.k_head_stride = k.stride(1);
    params.v_head_stride = v.stride(1); params.o_head_stride = out.stride(1);
    params.cu_seqlens_q = static_cast<int *>(cu_seqlens_q.data_ptr());
    params.cu_seqlens_k = static_cast<int *>(cu_seqlens_k.data_ptr());
    params.is_seqlens_k_cumulative = true;
    params.softmax_lse_ptr = lse.data_ptr();
    params.b = static_cast<int>(batch); params.h = static_cast<int>(heads);
    params.h_k = static_cast<int>(heads); params.h_h_k_ratio = 1;
    params.seqlen_q = static_cast<int>(max_seqlen_q);
    params.seqlen_k = static_cast<int>(num_k_blocks * 128);
    params.seqlen_q_rounded = static_cast<int>(num_m_blocks * 128);
    params.seqlen_k_rounded = static_cast<int>(num_k_blocks * 128);
    params.d = kHeadDim; params.d_rounded = kHeadDim;
    params.total_q = static_cast<int>(total_q);
    params.scale_softmax = 1.f / std::sqrt(float(kHeadDim));
    params.scale_softmax_log2 = params.scale_softmax * float(M_LOG2E);
    params.p_dropout = 1.f; params.rp_dropout = 1.f;
    params.window_size_left = -1; params.window_size_right = is_causal ? 0 : -1;
    params.is_causal = is_causal; params.is_exact_streaming = false;
    params.blockmask = static_cast<int *>(block_indices.data_ptr());
    params.m_block_dim = 128; params.n_block_dim = 128;
    params.num_blocksparse_heads = static_cast<int>(heads);
    params.max_selected_blocks = static_cast<int>(max_selected_blocks);
    params.num_m_blocks = static_cast<int>(num_m_blocks);
    params.num_k_blocks = static_cast<int>(num_k_blocks);
    params.block_weight_ptr = block_weight.data_ptr();
    params.block_weight_is_bf16 = block_weight.scalar_type() == at::kBFloat16;
    params.text_block_start = static_cast<int>(text_block_start);
    params.text_amp = static_cast<float>(text_amp);

    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    if (is_causal && use_old_lse_softmax) {
        run_mha_fwd_block_<cutlass::bfloat16_t, kHeadDim, true, true>(params, stream);
    } else if (is_causal) {
        run_mha_fwd_block_<cutlass::bfloat16_t, kHeadDim, true, false>(params, stream);
    } else if (use_old_lse_softmax) {
        run_mha_fwd_block_<cutlass::bfloat16_t, kHeadDim, false, true>(params, stream);
    } else {
        run_mha_fwd_block_<cutlass::bfloat16_t, kHeadDim, false, false>(params, stream);
    }
}

#define GSRS_FWD_ARGS                                                          \
        const at::Tensor &q, const at::Tensor &k, const at::Tensor &v,         \
        const at::Tensor &cu_seqlens_q, const at::Tensor &cu_seqlens_k,        \
        int64_t max_seqlen_q, const at::Tensor &block_indices,                 \
        int64_t num_k_blocks, int64_t text_block_start, double text_amp,       \
        at::Tensor &out, at::Tensor &lse, at::Tensor &block_weight,            \
        bool is_causal

#define GSRS_FWD_CALL                                                          \
        q, k, v, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, block_indices,      \
        num_k_blocks, text_block_start, text_amp, out, lse, block_weight,      \
        is_causal

void sparse_varlen_fused_search_fwd_fast(GSRS_FWD_ARGS) {
    sparse_varlen_fused_search_fwd_impl(GSRS_FWD_CALL, true);
}

void sparse_varlen_fused_search_fwd_online(GSRS_FWD_ARGS) {
    sparse_varlen_fused_search_fwd_impl(GSRS_FWD_CALL, false);
}

#undef GSRS_FWD_CALL
#undef GSRS_FWD_ARGS

}  // namespace FLASH_NAMESPACE

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.doc() = "GSRS fused block-sparse varlen FlashAttention search (Ampere)";
    m.def("fwd", &FLASH_NAMESPACE::sparse_varlen_fused_search_fwd_fast,
          "Fast old-LSE-domain fused sparse attention and search");
    m.def("fwd_fast", &FLASH_NAMESPACE::sparse_varlen_fused_search_fwd_fast,
          "Fast old-LSE-domain fused sparse attention and search");
    m.def("fwd_online", &FLASH_NAMESPACE::sparse_varlen_fused_search_fwd_online,
          "Numerically stable online-softmax fused sparse attention and search");
}
