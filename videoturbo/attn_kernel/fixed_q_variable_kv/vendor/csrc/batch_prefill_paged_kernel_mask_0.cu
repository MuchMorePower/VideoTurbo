#include <fixedq_flashinfer/attention/prefill.cuh>
#include "batch_prefill_config.inc"

namespace fixedq_flashinfer {

constexpr auto use_custom_mask = MaskMode::kNone == MaskMode::kCustom;


template cudaError_t BatchPrefillWithPagedKVCacheDispatched<
    /*CTA_TILE_Q=*/16, 128, 128, PosEncodingMode::kNone, false, MaskMode::kNone,
    DefaultAttention<use_custom_mask, false, false, false>, PagedParams>(PagedParams params, nv_bfloat16* tmp_v, float* tmp_s, bool enable_pdl, cudaStream_t stream);

template cudaError_t BatchPrefillWithPagedKVCacheDispatched<
    /*CTA_TILE_Q=*/64, 128, 128, PosEncodingMode::kNone, false, MaskMode::kNone,
    DefaultAttention<use_custom_mask, false, false, false>, PagedParams>(PagedParams params, nv_bfloat16* tmp_v, float* tmp_s, bool enable_pdl, cudaStream_t stream);

template cudaError_t BatchPrefillWithPagedKVCacheDispatched<
    /*CTA_TILE_Q=*/128, 128, 128, PosEncodingMode::kNone, false, MaskMode::kNone,
    DefaultAttention<use_custom_mask, false, false, false>, PagedParams>(PagedParams params, nv_bfloat16* tmp_v, float* tmp_s, bool enable_pdl, cudaStream_t stream);


};  // namespace fixedq_flashinfer