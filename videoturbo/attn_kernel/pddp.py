"""Independent, tile-aligned PDDP grouping. No model integration.
The explicit GPU path preserves the reference's input-dtype Gram/projection
rounding. Hybrid mode uses centered FP32 matrix-vector products for short nodes. Their segmented radix sort is stable; the original torch argsort is
not required to be stable, so tied tokens need not have identical permutations.
"""

from functools import lru_cache
from importlib import import_module
import torch


@lru_cache(maxsize=32)
def _schedule(n, c):
    ranges = [(0, (n + c - 1) // c)]
    levels = []
    while any(hi - lo > 1 for lo, hi in ranges):
        starts = [lo * c for lo, hi in ranges]
        sizes = [min(hi * c, n) - lo * c for lo, hi in ranges]
        levels.append((starts, sizes, max(sizes)))
        out = []
        for lo, hi in ranges:
            if hi - lo <= 1:
                out.append((lo, hi))
            else:
                mid = lo + (hi - lo) // 2
                out.extend([(lo, mid), (mid, hi)])
        ranges = out
    return levels


_METADATA = {}


def _metadata(n, c, device):
    key = (n, c, device.type, device.index)
    if key not in _METADATA:
        _METADATA[key] = [
            (
                torch.tensor(st, device=device, dtype=torch.int32),
                torch.tensor(sz, device=device, dtype=torch.int32),
                mx,
            )
            for st, sz, mx in _schedule(n, c)
        ]
    return _METADATA[key]


@lru_cache(maxsize=32)
def _execution_metadata(n, c, device, skip_finished):
    levels = []
    for starts, sizes, length in _schedule(n, c):
        active = [
            index for index, size in enumerate(sizes) if not skip_finished or size > c
        ]
        levels.append(
            (
                torch.tensor(
                    [starts[index] for index in active],
                    device=device,
                    dtype=torch.int32,
                ),
                torch.tensor(
                    [sizes[index] for index in active],
                    device=device,
                    dtype=torch.int32,
                ),
                max(sizes[index] for index in active),
                torch.tensor(active, device=device, dtype=torch.int64),
                len(sizes),
            )
        )
    return tuple(levels)


def _make_initials(bh, n, d, c, seed, device, skip_finished):
    generator = torch.Generator(device=device).manual_seed(seed)
    initials = []
    for _, _, _, active, full_nodes in _execution_metadata(n, c, device, skip_finished):
        # Draw the original full shape before selecting active nodes.
        # Removing finished nodes must not change other nodes' random vectors.
        initial = torch.randn(
            bh * full_nodes,
            d,
            device=device,
            generator=generator,
        )
        if active.numel() != full_nodes:
            initial = (
                initial.view(bh, full_nodes, d).index_select(1, active).reshape(-1, d)
            )
        initials.append(initial)
    return tuple(initials)


@lru_cache(maxsize=4)
def _cached_initials(bh, n, d, c, seed, device, skip_finished):
    return _make_initials(bh, n, d, c, seed, device, skip_finished)


def clear_pddp_caches():
    """Release cached GPU metadata and deterministic initialization vectors."""
    _cached_initials.cache_clear()
    _execution_metadata.cache_clear()
    _METADATA.clear()


def backend_module(name):
    if name not in ("triton", "tilelang"):
        raise ValueError("backend must be triton or tilelang")
    return import_module(f".{name}_kernel.pddp", __package__)


@torch.no_grad()
def pddp_group_perm(
    x,
    C=128,
    pow_iters=4,
    seed=0,
    *,
    backend="triton",
    return_trace=False,
    observer=None,
    skip_finished=True,
    cache_initial=True,
    direction_mode="explicit",
    implicit_max_tokens=256,
):
    """Return int64 [BH,N] permutation. GPU input is contiguous FP16/BF16 [BH,N,D].
    Finite inputs are required. D is 16..256. No key metric or low-rank projection
    is implicitly applied. Pass transformed features explicitly if desired.
    Finished leaves may retain their previous internal order when skipped.
    Hybrid mode uses centered FP32 matrix-vector products for short nodes and
    does not reproduce the explicit path's input-dtype raw-Gram rounding.
    observer(stage, depth, tensors) is for diagnostics and excluded by default.
    """
    if direction_mode not in ("explicit", "hybrid"):
        raise ValueError("direction_mode must be explicit or hybrid")
    if implicit_max_tokens not in (128, 256, 512):
        raise ValueError("implicit_max_tokens must be 128, 256 or 512")
    if (
        x.ndim != 3
        or not x.is_cuda
        or not x.is_contiguous()
        or x.dtype not in (torch.float16, torch.bfloat16)
    ):
        raise ValueError("requires contiguous CUDA FP16/BF16 [BH,N,D]")
    bh, n, d = x.shape
    if min(bh, n) <= 0 or not 16 <= d <= 256:
        raise ValueError("nonempty input and 16<=D<=256 required")
    if not isinstance(C, int) or isinstance(C, bool) or C <= 0:
        raise ValueError("C must be a positive integer")
    if not isinstance(pow_iters, int) or pow_iters < 0:
        raise ValueError("pow_iters must be nonnegative")
    if n >= 2**31:
        raise ValueError("N must fit int32")
    perm = (
        torch.arange(n, device=x.device, dtype=torch.int64).expand(bh, -1).contiguous()
    )
    trace = []
    if n <= C:
        return (perm, trace) if return_trace else perm
    module = backend_module(backend)
    metadata = _execution_metadata(n, C, x.device, skip_finished)
    make_initials = _cached_initials if cache_initial else _make_initials
    initials = make_initials(bh, n, d, C, seed, x.device, skip_finished)

    for depth, (starts, sizes, length, active, full_nodes) in enumerate(metadata):
        if observer:
            observer("start", depth, {})
        xg, ids, sums = module.gather_nodes(x, perm, starts, sizes, length)
        if observer:
            observer("gather", depth, {})

        initial = initials[depth]
        if return_trace and cache_initial:
            # Trace consumers must not be able to mutate the cached vectors.
            initial = initial.clone()
        implicit = (
            direction_mode == "hybrid" and length <= implicit_max_tokens and d <= 128
        )
        if implicit:
            gram = None
            directions, keys = module.implicit_directions_and_keys(
                xg, sums, sizes, initial, pow_iters
            )
            if observer:
                observer("implicit_power_project", depth, {})
        else:
            gram = module.centered_gram(xg, sums, sizes)
            if observer:
                observer("gram", depth, {})
            directions = module.principal_directions(gram, initial, pow_iters)
            if observer:
                observer("power", depth, {})
            keys = module.project_keys(xg, directions, sizes)
            if observer:
                observer("project", depth, {})

        sorted_keys, sorted_ids = module.segmented_sort(keys, ids)
        if observer:
            observer("sort", depth, {})

        preserved = perm.clone() if active.numel() != full_nodes else None
        perm = module.restore_permutation(
            sorted_ids, starts, sizes, bh, n, out=preserved
        )
        if observer:
            observer("restore", depth, {})
        if return_trace:
            trace.append(
                dict(
                    starts=starts,
                    sizes=sizes,
                    active_indices=active,
                    full_nodes=full_nodes,
                    direction_mode="implicit" if implicit else "explicit",
                    xg=xg,
                    ids=ids,
                    sums=sums,
                    gram=gram,
                    initial=initial,
                    directions=directions,
                    keys=keys,
                    sorted_keys=sorted_keys,
                    sorted_ids=sorted_ids,
                    perm=perm,
                )
            )
        del xg, ids, sums, gram, initial, directions, keys, sorted_keys, sorted_ids
    return (perm, trace) if return_trace else perm
