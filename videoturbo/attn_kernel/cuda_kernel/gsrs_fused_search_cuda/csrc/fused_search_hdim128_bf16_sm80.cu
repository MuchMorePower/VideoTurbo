#include "namespace_config.h"
#include "flash_fwd_launch_template.h"

namespace FLASH_NAMESPACE {

template<>
void run_mha_fwd_block_<cutlass::bfloat16_t, 128, false, true>(
        Flash_fwd_params &params, cudaStream_t stream) {
    run_mha_fwd_block_hdim128<cutlass::bfloat16_t, false, true>(params, stream);
}

template<>
void run_mha_fwd_block_<cutlass::bfloat16_t, 128, true, true>(
        Flash_fwd_params &params, cudaStream_t stream) {
    run_mha_fwd_block_hdim128<cutlass::bfloat16_t, true, true>(params, stream);
}

template<>
void run_mha_fwd_block_<cutlass::bfloat16_t, 128, false, false>(
        Flash_fwd_params &params, cudaStream_t stream) {
    run_mha_fwd_block_hdim128<cutlass::bfloat16_t, false, false>(params, stream);
}

template<>
void run_mha_fwd_block_<cutlass::bfloat16_t, 128, true, false>(
        Flash_fwd_params &params, cudaStream_t stream) {
    run_mha_fwd_block_hdim128<cutlass::bfloat16_t, true, false>(params, stream);
}

}  // namespace FLASH_NAMESPACE
