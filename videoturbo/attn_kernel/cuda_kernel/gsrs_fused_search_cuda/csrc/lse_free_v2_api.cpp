#include <torch/python.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <limits>
#include "lse_free_params.h"
namespace videoturbo_gsrs_lse_free_v2 { void launch(videoturbo_gsrs_lse_free::Params const &,cudaStream_t,bool,int,int); }

void forward(const at::Tensor &q,const at::Tensor &k,const at::Tensor &v,
             const at::Tensor &cuq,const at::Tensor &cuk,int64_t max_q,
             const at::Tensor &idx,int64_t nk,int64_t text_start,double bias,
             at::Tensor out,at::Tensor lse,at::Tensor logs,bool causal,int64_t bm) {
    TORCH_CHECK(q.is_cuda(),"Q must be CUDA");
    c10::cuda::CUDAGuard guard(q.device());
    for(const auto &t:{q,k,v,cuq,cuk,idx,out,lse,logs}) {
        TORCH_CHECK(t.is_cuda() && t.device()==q.device(),"all tensors must be on the same CUDA device");
        TORCH_CHECK(t.is_contiguous(),"all tensors must be contiguous");
    }
    TORCH_CHECK(q.dim()==3 && q.size(2)==128 && q.size(1)>0,"Q must be [UQ,H,128], H>0");
    int64_t h=q.size(1), uq=q.size(0);
    TORCH_CHECK(k.dim()==3 && k.size(1)==h && k.size(2)==128 && v.sizes()==k.sizes(),"K/V must be [UK,H,128]");
    TORCH_CHECK(q.scalar_type()==at::kBFloat16 && k.scalar_type()==at::kBFloat16 && v.scalar_type()==at::kBFloat16,"Q/K/V must be BF16");
    TORCH_CHECK(out.sizes()==q.sizes() && out.scalar_type()==at::kBFloat16,"out must match Q");
    TORCH_CHECK(lse.sizes()==at::IntArrayRef({h,uq}) && lse.scalar_type()==at::kFloat,"LSE must be FP32 [H,UQ]");
    TORCH_CHECK(cuq.dim()==1 && cuk.dim()==1 && cuq.numel()>=2 && cuk.numel()==cuq.numel(),"CU lengths must be [B+1]");
    TORCH_CHECK(cuq.scalar_type()==at::kInt && cuk.scalar_type()==at::kInt && idx.scalar_type()==at::kInt,"CU lengths and indices must be int32");
    int64_t b=cuq.numel()-1, nq=(max_q+127)/128;
    TORCH_CHECK(max_q>0 && nk>0,"max_q and num_k_blocks must be positive");
    TORCH_CHECK(idx.dim()==4 && idx.size(0)==b && idx.size(1)==h && idx.size(2)==nq,"indices must be [B,H,ceil(max_q/128),selected]");
    TORCH_CHECK(logs.sizes()==at::IntArrayRef({b,h,nq,nk,128}),"Block_Logsum_Out must be [B,H,Qblocks,Kblocks,128]");
    auto dt=logs.scalar_type();
    TORCH_CHECK(dt==at::kFloat || dt==at::kHalf || dt==at::kBFloat16,"logsum dtype must be fp32, fp16 or bf16");
    TORCH_CHECK(bm==64 || bm==128,"tile_m must be 64 or 128 (logical block remains 128)");
    for(int64_t x:{b,h,uq,k.size(0),max_q,nk*128,idx.size(3)})
        TORCH_CHECK(x<=std::numeric_limits<int>::max(),"dimensions exceed int32 range");
    TORCH_CHECK(text_start>=std::numeric_limits<int>::min() && text_start<=std::numeric_limits<int>::max(),"text_block_start exceeds int32 range");
    TORCH_CHECK(std::isfinite(bias),"text_amp must be finite");
    cudaDeviceProp prop;
    C10_CUDA_CHECK(cudaGetDeviceProperties(&prop,q.get_device()));
    TORCH_CHECK(prop.major==8 && prop.minor==0,"this extension is tuned and built for SM80 (A800/A100)");
    videoturbo_gsrs_lse_free::Params p{};
    p.q=q.data_ptr(); p.k=k.data_ptr(); p.v=v.data_ptr(); p.out=out.data_ptr();
    p.lse=lse.data_ptr<float>(); p.logs=logs.data_ptr();
    p.cuq=cuq.data_ptr<int>(); p.cuk=cuk.data_ptr<int>(); p.indices=idx.data_ptr<int>();
    p.batch=b; p.heads=h; p.total_q=uq; p.max_q=max_q; p.nq=nq; p.nk=nk;
    p.selected=idx.size(3); p.text_start=text_start; p.bias=bias;
    videoturbo_gsrs_lse_free_v2::launch(p,c10::cuda::getCurrentCUDAStream().stream(),causal,
                            dt==at::kFloat ? 0:dt==at::kHalf ? 1:2,bm);
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME,m) {
    m.def("fwd",&forward,"Stable tile-local fused attention and block logsum (SM80)");
}

