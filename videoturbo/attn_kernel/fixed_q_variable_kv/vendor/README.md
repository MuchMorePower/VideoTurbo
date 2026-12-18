# Local FlashInfer-derived wide-index kernel

Source: installed FlashInfer 0.6.3. Apache-2.0; original copyright notices and
LICENSE are preserved. UPSTREAM.json records original header hashes.

This is a source dependency of the experiment, not a backup of the installation.
The installed package and VideoTurbo patch are not modified.

Local changes:
- Namespace/include path renamed to fixedq_flashinfer, isolated JIT module names.
- page.cuh: paged_kv_t::TokenIndexType is independent of IdType.
- attention/prefill.cuh: absolute CSR offsets use IdType; for page_size=1
  the 32-bit fastdiv path is replaced by direct wide token-index addressing.
- csrc/: concrete BF16/head_dim128 noncausal configuration and kernel
  instantiations generated from upstream, then copied here. No upstream CUDA
  source generation is needed at runtime. FP16 uses the same local configuration.
- csrc/batch_prefill.cu: token-index pointer cast uses TokenIndexType; guards
  enforce supported page size/mask and metadata element widths.
- Only paged_run and plan are exported. Other copied header functionality is
  not exposed or claimed to support this experiment's mixed-index ABI.

Modes:
- int32: IdType=int32, token index=int32. Comparison control only.
- int64: IdType=int64, token index=int64.
- mixed: IdType=int64, token index=int32. Recommended for current shapes.
  Scheduler/Q/last-page metadata also use int64; this is not a distinct
  int32-scheduler implementation.

Compilation still uses installed FlashInfer JIT build utilities and TVM FFI,
plus CUDA/CUTLASS build dependencies. Attention kernel sources come from here.
Run artifacts and generated mode-specific files go under results/build.
Per-request lengths and total flattened Q length are restricted to signed
int32, while total expanded KV-index offsets use int64. High-level plan enforces
the token-ID range for mixed mode. Low-level plan_csr assumes valid token IDs.
