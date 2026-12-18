"""Validated offline PARO profiles; independent of CUDA/attention imports."""

import json
import warnings
from pathlib import Path

PARO_CLASS_NAMES = ("FHW", "FWH", "HWF", "HFW", "WHF", "WFH")

DEFAULT_PARO_PROFILES = {
    (40, 40): "wan_step10_topp095.json",  # Wan2.1 14B: retain existing filename.
    (30, 12): "wan2.1_1.3B_step10_topp095.json",
}


def resolve_paro_profile(path, num_layers, num_heads):
    """Resolve auto by transformer architecture and validate full head coverage.

    Token-grid validation remains in load_paro_layer. Explicit profiles support
    other architectures, but must cover every layer/head in this transformer.
    """
    if path is None or str(path).lower() == "auto":
        name = DEFAULT_PARO_PROFILES.get((num_layers, num_heads))
        if name is None:
            raise ValueError(
                f"No default PARO profile for {num_layers} layers / {num_heads} heads; "
                "provide gsrs_paro_profile explicitly"
            )
        path = Path(__file__).resolve().parents[3] / "configs" / "gsrs_paro" / name
    path = Path(path).resolve()
    profile = json.loads(path.read_text())
    layers = profile.get("layers", {})
    if set(layers) != {str(i) for i in range(num_layers)}:
        raise ValueError(f"PARO profile must cover exactly {num_layers} layers: {path}")
    for layer, row in layers.items():
        if (
            len(row.get("class_ids", [])) != num_heads
            or len(row.get("permutations", [])) != num_heads
        ):
            raise ValueError(
                f"PARO profile layer {layer} needs exactly {num_heads} heads: {path}"
            )
    return str(path)


def load_paro_layer(
    path,
    layer_idx,
    num_heads,
    frames,
    height,
    width,
    block_size=128,
    allow_grid_transfer=False,
):
    profile = json.loads(Path(path).read_text())
    if (
        profile.get("schema_version") != 1
        or profile.get("model") != "wan"
        or profile.get("method") != "paro_selected"
        or profile.get("indexing") != "zero_based"
        or tuple(profile.get("class_names", ())) != PARO_CLASS_NAMES
    ):
        raise ValueError("Unsupported PARO profile schema/class indexing")
    expected_grid = {"frames": frames, "height": height, "width": width}
    source_grid = profile.get("grid")
    if (
        not isinstance(source_grid, dict)
        or set(source_grid) != set(expected_grid)
        or any(type(v) is not int or v <= 0 for v in source_grid.values())
    ):
        raise ValueError("Invalid PARO source grid")
    if source_grid != expected_grid and not allow_grid_transfer:
        raise ValueError(
            f"PARO profile grid {profile.get('grid')} != inference token grid {expected_grid}"
        )
    if (
        profile.get("valid_tokens")
        != source_grid["frames"] * source_grid["height"] * source_grid["width"]
    ):
        raise ValueError("Wan PARO profile must contain image tokens only")
    if profile.get("block_size") != block_size:
        raise ValueError("PARO profile block size does not match GSRS block size")
    row = profile.get("layers", {}).get(str(layer_idx))
    if row is None:
        raise ValueError(f"PARO profile is missing layer {layer_idx}")
    ids, names = row.get("class_ids", []), row.get("permutations", [])
    if len(ids) != num_heads or len(names) != num_heads:
        raise ValueError(
            f"PARO profile layer {layer_idx} needs exactly {num_heads} heads"
        )
    if any(
        type(i) is not int or not 0 <= i < 6 or PARO_CLASS_NAMES[i] != name
        for i, name in zip(ids, names)
    ):
        raise ValueError("Invalid or inconsistent PARO head class IDs")
    if source_grid != expected_grid:
        warnings.warn(
            f"PARO grid transfer: {source_grid} -> {expected_grid}; reuse head rules only, "
            "build permutations on the runtime grid. Recall/density may change.",
            RuntimeWarning,
        )
    return ids
