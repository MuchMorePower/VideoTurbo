// CuTe MMA/copy layout and pipeline adapted from FlashAttention (Tri Dao,
// copyright 2023-2024) and Block-Sparse-Attention (Junxian Guo).
// Independent stable tile-local GSRS implementation; old kernels untouched.
#include "lse_free_params.h"
#include "namespace_config.h"
#include <c10/cuda/CUDAException.h>
#include "kernel_traits.h"
#include "softmax.h"

namespace videoturbo_gsrs_lse_free_v2 {
using videoturbo_gsrs_lse_free::Params;
using namespace cute;
namespace fa = FLASH_NAMESPACE;

template<class Copy, class Src, class Dst, class Coord, class Pred>
__device__ __forceinline__ void load_kv(Copy c, Src const &src, Dst &dst,
                                      Coord const &xy, Pred const &pred, int rows) {
    if(rows>=128) fa::copy<true,true>(c,src,dst,xy,pred);
    else fa::copy<false,true,true>(c,src,dst,xy,pred,rows);
}

template<int BM, bool Causal, typename LogT>
__global__ __launch_bounds__(128) void kernel(Params p) {
    using Traits = Flash_fwd_kernel_traits<128, BM, 128, 4, true, false, cutlass::bfloat16_t>;
    using E = typename Traits::Element;
    extern __shared__ char storage[];
    int tid = threadIdx.x, b = blockIdx.y, h = blockIdx.z;
    int qm = blockIdx.x * BM, logical_m = qm / 128;
    int qs = p.cuq[b], ks = p.cuk[b];
    int qlen = p.cuq[b+1] - qs, klen = p.cuk[b+1] - ks;
    if (qm >= qlen) return;
    constexpr float scale = 0.08838834764831845f;
    constexpr float scale2 = scale * 1.4426950408889634f;
    int64_t stride = int64_t(p.heads) * 128;
    auto qbase = static_cast<E const *>(p.q) + int64_t(qs + qm)*stride + h*128;
    auto kbase = static_cast<E const *>(p.k) + int64_t(ks)*stride + h*128;
    auto vbase = static_cast<E const *>(p.v) + int64_t(ks)*stride + h*128;
    auto gQ = make_tensor(make_gmem_ptr(qbase), Shape<Int<BM>,_128>{}, make_stride(stride,_1{}));
    auto sQ = make_tensor(make_smem_ptr(reinterpret_cast<E *>(storage)), typename Traits::SmemLayoutQ{});
    auto sK = make_tensor(sQ.data()+size(sQ), typename Traits::SmemLayoutKV{});
    auto sV = make_tensor(sK.data()+size(sK), typename Traits::SmemLayoutKV{});
    auto sVt = make_tensor(sV.data(), typename Traits::SmemLayoutVtransposed{});
    auto sVtn = make_tensor(sV.data(), typename Traits::SmemLayoutVtransposedNoSwizzle{});
    typename Traits::GmemTiledCopyQKV gc;
    auto gt = gc.get_thread_slice(tid);
    auto tqg = gt.partition_S(gQ);
    auto tqs = gt.partition_D(sQ);
    auto tks = gt.partition_D(sK), tvs = gt.partition_D(sV);
    auto cq = make_identity_tensor(Shape<Int<BM>,_128>{});
    auto ck = make_identity_tensor(Shape<_128,_128>{});
    auto tqc = gt.partition_S(cq);
    auto tkc = gt.partition_S(ck);
    auto qp = make_tensor<bool>(make_shape(size<2>(tqs)));
    auto kp = make_tensor<bool>(make_shape(size<2>(tks)));
    fa::copy<false,true,true>(gc,tqg,tqs,tqc,qp,qlen-qm);
    typename Traits::TiledMma mma;
    auto mt = mma.get_thread_slice(tid);
    auto rq = mt.partition_fragment_A(sQ);
    auto rk = mt.partition_fragment_B(sK);
    auto rv = mt.partition_fragment_B(sVtn);
    auto oc = partition_fragment_C(mma,Shape<Int<BM>,_128>{});
    clear(oc);
    auto orc = make_tensor(oc.data(),fa::convert_layout_acc_rowcol(oc.layout()));
    auto qc = make_tiled_copy_A(typename Traits::SmemCopyAtom{},mma);
    auto kc = make_tiled_copy_B(typename Traits::SmemCopyAtom{},mma);
    auto vc = make_tiled_copy_B(typename Traits::SmemCopyAtomTransposed{},mma);
    auto qt=qc.get_thread_slice(tid);
    auto kt=kc.get_thread_slice(tid);
    auto vt=vc.get_thread_slice(tid);
    auto sq=qt.partition_S(sQ);
    auto sk=kt.partition_S(sK);
    auto sv=vt.partition_S(sVt);
    auto maxima=make_tensor<float>(Shape<Int<2*size<1>(oc)>>{});
    auto sums=make_fragment_like(maxima);
    fill(maxima,-INFINITY); clear(sums);
    auto coords=mt.partition_C(cq);
    auto rc=make_tensor(coords.data(),fa::convert_layout_acc_rowcol(coords.layout()));
    const int *idx=p.indices+((int64_t(b)*p.heads+h)*p.nq+logical_m)*p.selected;
    // Arbitrary order and -1 holes are supported. Duplicate valid indices are
    // a caller error (they double-count attention and overwrite one log entry).
    int pos=0, kb=-1;
    for (;pos<p.selected;++pos) {
        int x=idx[pos];
        if (x>=0 && x<p.nk && x*128<klen && (!Causal || x*128<qm+BM+klen-qlen)) {kb=x;break;}
    }
    if (kb>=0) {
        auto gK=make_tensor(make_gmem_ptr(kbase+int64_t(kb)*128*stride),Shape<_128,_128>{},make_stride(stride,_1{}));
        auto tkg=gt.partition_S(gK);
        load_kv(gc,tkg,tks,tkc,kp,klen-kb*128);
    }
    cp_async_fence();
    // Q is invariant across the selected key blocks. Keep its MMA fragment
    // live for the whole loop instead of issuing repeated shared Q loads.
    fa::cp_async_wait<0>(); __syncthreads();
    auto qr=qt.retile_D(rq);
    cute::copy(qc,sq,qr);
    while(kb>=0) {
        fa::cp_async_wait<0>(); __syncthreads();
        auto gV=make_tensor(make_gmem_ptr(vbase+int64_t(kb)*128*stride),Shape<_128,_128>{},make_stride(stride,_1{}));
        auto tvg=gt.partition_S(gV);
        load_kv(gc,tvg,tvs,tkc,kp,klen-kb*128);
        cp_async_fence();
        auto sc=partition_fragment_C(mma,Shape<Int<BM>,_128>{});
        auto sr=make_tensor(sc.data(),fa::convert_layout_acc_rowcol(sc.layout()));
        // Initialize the QK accumulator directly with mask and raw bias.
        float bias=kb>=p.text_start ? p.bias : 0.f;
        if(qm+BM<=qlen && (kb+1)*128<=klen && (!Causal || (kb+1)*128<=qm+klen-qlen+1)) {
            fill(sc,bias);
        } else {
            #pragma unroll
            for(int i=0;i<size<0>(sr);++i) {
                #pragma unroll
                for(int j=0;j<size<1>(sr);++j) {
                    int r=qm+get<0>(rc(i,j)), c=kb*128+get<1>(rc(i,j));
                    bool valid=r<qlen && c<klen && (!Causal || c<=r+klen-qlen);
                    sr(i,j)=valid ? bias : -INFINITY;
                }
            }
        }
        fa::gemm<true>(sc,rq,rk,sq,sk,mma,qc,kc,qt,kt);
        fa::cp_async_wait<0>(); __syncthreads();
        int next=-1;
        for(++pos;pos<p.selected;++pos) {
            int x=idx[pos];
            if(x>=0 && x<p.nk && x*128<klen && (!Causal || x*128<qm+BM+klen-qlen)) {next=x;break;}
        }
        if(next>=0) {
            auto gK=make_tensor(make_gmem_ptr(kbase+int64_t(next)*128*stride),Shape<_128,_128>{},make_stride(stride,_1{}));
            auto tkg=gt.partition_S(gK);
            load_kv(gc,tkg,tks,tkc,kp,klen-next*128);
            cp_async_fence();
        }
        auto local_max=make_fragment_like(maxima), local_sum=make_fragment_like(maxima);
        auto beta=make_fragment_like(maxima);
        fa::reduce_max(sr,local_max);
        #pragma unroll
        for(int i=0;i<size(maxima);++i) {
            float m=maxima(i), t=local_max(i);
            // Two direct exponents avoid abs and the extra ordering selects.
            // Empty rows retain explicit guards: no -inf - -inf is exponentiated.
            float new_max=fmaxf(m,t);
            float a=m!=-INFINITY ? exp2f((m-new_max)*scale2):0.f;
            beta(i)=t!=-INFINITY ? exp2f((t-new_max)*scale2):0.f;
            maxima(i)=fmaxf(m,t); sums(i)*=a;
            #pragma unroll
            for(int j=0;j<size<1>(orc);++j) orc(i,j)*=a;
            float anchor=t==-INFINITY ? 0.f:t;
            #pragma unroll
            for(int j=0;j<size<1>(sr);++j) sr(i,j)=exp2f((sr(i,j)-anchor)*scale2);
        }
        fa::reduce_sum(sr,local_sum);
        #pragma unroll
        for(int i=0;i<size(maxima);++i) {
            sums(i)+=local_sum(i)*beta(i);
            #pragma unroll
            for(int j=0;j<size<1>(sr);++j) sr(i,j)*=beta(i);
        }
        auto rp=fa::convert_type<E>(sr);
        auto pr=make_tensor(rp.data(),fa::convert_layout_rowcol_Aregs<typename Traits::TiledMma>(rp.layout()));
        fa::gemm_A_in_regs(oc,pr,rv,sv,mma,vc,vt);
        if(tid%4==0) {
            #pragma unroll
            for(int i=0;i<size(maxima);++i) {
                int row=qm+get<0>(rc(i,0));
                int64_t off=(((int64_t(b)*p.heads+h)*p.nq+logical_m)*p.nk+kb)*128+row%128;
                static_cast<LogT *>(p.logs)[off]=LogT(local_sum(i)>0 ? local_max(i)*scale+__logf(local_sum(i)):-INFINITY);
            }
        }
        kb=next;
    }
    #pragma unroll
    for(int i=0;i<size(maxima);++i) {
        int row=qm+get<0>(rc(i,0));
        if(tid%4==0 && row<qlen)
            p.lse[int64_t(h)*p.total_q+qs+row]=sums(i)>0 ? maxima(i)*scale+__logf(sums(i)):-INFINITY;
        float inv=sums(i)>0 ? 1.f/sums(i):0.f;
        #pragma unroll
        for(int j=0;j<size<1>(orc);++j) orc(i,j)*=inv;
    }
    auto ro=fa::convert_type<E>(oc);
    auto so=make_tensor(sQ.data(),typename Traits::SmemLayoutO{});
    auto scopy=make_tiled_copy_C(typename Traits::SmemCopyAtomO{},mma);
    auto st=scopy.get_thread_slice(tid);
    auto src=st.retile_S(ro);
    auto dst=st.partition_D(so);
    // Q shared memory is now dead; also synchronize the empty-attention path.
    fa::cp_async_wait<0>(); __syncthreads();
    cute::copy(scopy,src,dst); __syncthreads();
    auto go=make_tensor(make_gmem_ptr(static_cast<E *>(p.out)+int64_t(qs+qm)*stride+h*128),Shape<Int<BM>,_128>{},make_stride(stride,_1{}));
    typename Traits::GmemTiledCopyO ocopy;
    auto ot=ocopy.get_thread_slice(tid);
    auto os=ot.partition_S(so);
    auto og=ot.partition_D(go);
    auto oxy=ot.partition_D(cq);
    auto tmp=make_tensor<E>(shape(og));
    auto op=make_tensor<bool>(make_shape(size<2>(og)));
    cute::copy(ocopy,os,tmp);
    fa::copy<false,true,false,false>(ocopy,tmp,og,oxy,op,qlen-qm);
}

template<int BM, bool Causal, typename T>
void dispatch(Params const &p,cudaStream_t stream) {
    constexpr int smem=(BM+256)*128*2;
    auto fn=kernel<BM,Causal,T>;
    C10_CUDA_CHECK(cudaFuncSetAttribute(fn,cudaFuncAttributeMaxDynamicSharedMemorySize,smem));
    fn<<<dim3((p.max_q+BM-1)/BM,p.batch,p.heads),128,smem,stream>>>(p);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}
template<int BM, bool Causal>
void dtype_dispatch(Params const &p,cudaStream_t s,int dt) {
    if(dt==0) dispatch<BM,Causal,float>(p,s);
    else if(dt==1) dispatch<BM,Causal,cutlass::half_t>(p,s);
    else dispatch<BM,Causal,cutlass::bfloat16_t>(p,s);
}
void launch(Params const &p,cudaStream_t s,bool causal,int dt,int bm) {
    if(bm==64) {
        if(causal) dtype_dispatch<64,true>(p,s,dt); else dtype_dispatch<64,false>(p,s,dt);
    } else {
        if(causal) dtype_dispatch<128,true>(p,s,dt); else dtype_dispatch<128,false>(p,s,dt);
    }
}
}

