"""Compile/load the selected backend and compare sparse attention with FP32."""

import argparse
import math

import torch


def check(name, actual, expected, tolerance):
    error = (actual.float() - expected).abs().max().item()
    print(f"{name}: max absolute error {error:.6g}", flush=True)
    torch.testing.assert_close(
        actual.float(), expected, atol=tolerance, rtol=0, check_dtype=False
    )


def check_parkpp(q, k, v, mask, expected, backend):
    from videoturbo.attn_kernel.fixed_q_variable_kv import FixedQueryVariableKVAttentionPlan
    from videoturbo.attn_kernel.fixed_q_variable_kv.flashinfer import resolve_host_compiler

    print(f"PARK++ host compiler: {resolve_host_compiler()}", flush=True)
    plan = FixedQueryVariableKVAttentionPlan(
        backend="flashinfer",
        dtype=q.dtype,
        plan_backend=backend,
    )
    sizes = torch.tensor([[128, 128]], dtype=torch.int32, device=q.device)
    plan.plan(mask[0], sizes, q.shape[2], q_tile=128)
    output = plan.run(q[0], k[0], v[0])
    check(f"PARK++ {backend}", output, expected[0], 0.015)


def check_gsrs(q, k, v, mask, expected, scores):
    from videoturbo.attn_kernel.block_sparse_attention_wrapper import SparseVarlenFlashAttn

    cu = torch.tensor([0, q.shape[2]], dtype=torch.int32, device=q.device)
    lse = scores.logsumexp(-1).flatten(0, 1)
    mass = scores.softmax(-1).reshape(1, 1, 2, 128, 2, 128).sum(-1).mean(3)
    backends = ["cuda"]
    if torch.cuda.get_device_capability() == (8, 0):
        backends.append("cuda_lse_free")
    else:
        print("Skipping cuda_lse_free runtime check because it requires SM80")
    for backend in backends:
        op = SparseVarlenFlashAttn(1, 1, 128, search_backend=backend)
        output, actual_lse, actual_mass = op.forward(
            q,
            k,
            v,
            cu,
            cu,
            q.shape[2],
            mask,
            lse_cache=lse.clone(),
            is_search=True,
        )
        print(f"GSRS search: {op.last_search_backend}")
        check(backend, output, expected, 0.015)
        check(f"{backend} LSE", actual_lse, lse, 0.01)
        check(f"{backend} mass", actual_mass, mass, 0.01)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kernel", choices=["gsrs", "parkpp"])
    parser.add_argument(
        "--plan-backend", choices=["optimized", "reference"], default="optimized"
    )
    parser.add_argument("--dtype", choices=["bf16", "fp16"], default="bf16")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("A visible CUDA GPU is required")
    if args.kernel == "gsrs" and args.dtype != "bf16":
        parser.error("GSRS CUDA search requires BF16")

    torch.manual_seed(123)
    dtype = torch.bfloat16 if args.dtype == "bf16" else torch.float16
    q, k, v = torch.randn(3, 1, 1, 256, 128, device="cuda", dtype=dtype)
    mask = torch.tensor([[[[True, False], [True, True]]]], device=q.device)
    token_mask = mask.repeat_interleave(128, -2).repeat_interleave(128, -1)
    scores = q.float() @ k.float().transpose(-1, -2) / math.sqrt(q.shape[-1])
    scores.masked_fill_(~token_mask, -torch.inf)
    expected = scores.softmax(-1) @ v.float()

    if args.kernel == "parkpp":
        check_parkpp(q, k, v, mask, expected, args.plan_backend)
    else:
        check_gsrs(q, k, v, mask, expected, scores)
    torch.cuda.synchronize()
    print(f"{args.kernel} passed on {torch.cuda.get_device_name()}")


if __name__ == "__main__":
    main()
