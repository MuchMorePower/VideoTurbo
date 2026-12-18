"""PARK schedule normalization, without model or CUDA dependencies."""

import math


def _schedule(value, name):
    if isinstance(value, str):
        values = value.split()
    else:
        values = list(value)
    if any(str(v).lower() == "all" for v in values):
        if len(values) != 1:
            raise ValueError(f"{name}: all cannot be mixed with explicit steps.")
        return "all"
    steps = [int(v) for v in values]
    if (not steps and name == "search_step") or any(v < 0 for v in steps):
        raise ValueError(f"{name} requires nonnegative step indices or all.")
    return steps


def resolve_park_schedules(
    search_step,
    clustering_step,
    probability,
    num_inference_steps=None,
    warmup_steps=None,
):
    """Expand all after warmup; preserve legacy behavior when neither is all.

    A fully dense trajectory uses the out-of-range index N as a sentinel,
    so processors stay dense for every actual step 0..N-1.
    """
    search = _schedule(search_step, "search_step")
    clustering = _schedule(clustering_step, "clustering_step")
    search_all = search == "all"
    clustering_all = clustering == "all"
    if probability is None:
        probability = 0.8
    probs = (
        [float(probability)]
        if isinstance(probability, (int, float))
        else list(probability)
    )
    if not probs:
        raise ValueError("PARK requires at least one prob_threshold.")
    if search_all or clustering_all:
        if num_inference_steps is None or warmup_steps is None:
            raise ValueError(
                "PARK all schedules require num_inference_steps and warmup_steps."
            )
        count, warmup = int(num_inference_steps), int(warmup_steps)
        if count <= 0 or not 0 <= warmup <= count:
            raise ValueError("PARK requires N>0 and 0<=warmup_steps<=N.")
        active = list(range(warmup, count)) or [count]
        if search_all:
            search = active
            # Existing shell defaults often repeat the same threshold four times.
            if all(float(v) == float(probs[0]) for v in probs):
                probs = [float(probs[0])]
            elif len(probs) != len(active):
                raise ValueError(
                    "search_step=all requires one prob_threshold, repeated equal thresholds, or one value per active step."
                )
        else:
            # In any all mode the temporal warmup takes precedence. Retain
            # threshold associations when explicit search entries are skipped.
            kept = [(i, step) for i, step in enumerate(search) if step >= warmup]
            search = [step for _, step in kept] or [count]
            if len(probs) > 1 and kept:
                probs = [probs[min(i, len(probs) - 1)] for i, _ in kept]
        if clustering_all:
            clustering = active
        else:
            clustering = [step for step in clustering if step >= warmup]
        if any(not math.isfinite(float(v)) or not 0 <= float(v) <= 1 for v in probs):
            raise ValueError("PARK prob_threshold must be finite and between 0 and 1.")
    missing = sorted(set(clustering) - set(search))
    if missing:
        raise ValueError(
            "PARK clustering_step must be a subset of search_step; "
            f"missing={missing}. With clustering_step=all, use search_step=all "
            "or explicitly cover every post-warmup step."
        )
    return search, clustering, probs
