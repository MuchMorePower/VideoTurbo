#pragma once
#include <cuda_runtime.h>
#include <cstdint>
namespace videoturbo_gsrs_lse_free {
struct Params {
    const void *q, *k, *v;
    void *out, *logs;
    float *lse;
    const int *cuq, *cuk, *indices;
    int batch, heads, total_q, max_q, nq, nk, selected, text_start;
    float bias;
};
void launch(Params const &, cudaStream_t, bool causal, int dtype, int tile_m);
}
