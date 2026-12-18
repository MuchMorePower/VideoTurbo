"""Single-forward Hunyuan PARO profiles; trailing text is never permuted."""

import json
import warnings
from pathlib import Path

CLASSES = ("FHW", "FWH", "HWF", "HFW", "WHF", "WFH")


def resolve_hunyuan_paro_profile(path, num_layers, num_heads):
    if path is None or str(path).lower() == "auto":
        path = (
            Path(__file__).resolve().parents[3]
            / "configs/gsrs_paro/hunyuan_step10_topp095.json"
        )
    path = Path(path).resolve()
    profile = json.loads(path.read_text())
    layers = profile.get("layers", {})
    if set(layers) != {str(i) for i in range(num_layers)}:
        raise ValueError(f"Hunyuan PARO profile must cover exactly {num_layers} layers")
    if any(len(row.get("class_ids", [])) != num_heads for row in layers.values()):
        raise ValueError(f"Hunyuan PARO profile requires {num_heads} heads per layer")
    return str(path)


def load_hunyuan_paro_layer(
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
        or profile.get("model") != "hunyuan"
        or profile.get("method") != "paro_selected"
        or profile.get("indexing") != "zero_based"
        or tuple(profile.get("class_names", ())) != CLASSES
        or profile.get("text_policy") != "unchanged_suffix"
    ):
        raise ValueError("Unsupported Hunyuan PARO profile schema/text policy")
    expected_grid = {"frames": frames, "height": height, "width": width}
    source_grid = profile.get("grid")
    if (
        not isinstance(source_grid, dict)
        or set(source_grid) != set(expected_grid)
        or any(type(v) is not int or v <= 0 for v in source_grid.values())
    ):
        raise ValueError("Invalid Hunyuan PARO source grid")
    if source_grid != expected_grid and not allow_grid_transfer:
        raise ValueError(
            "Hunyuan PARO profile grid does not match inference token grid"
        )
    if (
        profile.get("image_tokens")
        != source_grid["frames"] * source_grid["height"] * source_grid["width"]
        or profile.get("block_size") != block_size
    ):
        raise ValueError("Hunyuan PARO image tokens/block size mismatch")
    row = profile.get("layers", {}).get(str(layer_idx), {})
    ids, names = row.get("class_ids", []), row.get("permutations", [])
    if len(ids) != num_heads or len(names) != num_heads:
        raise ValueError(f"Hunyuan PARO layer {layer_idx} requires {num_heads} heads")
    if any(
        type(i) is not int or not 0 <= i < 6 or CLASSES[i] != name
        for i, name in zip(ids, names)
    ):
        raise ValueError("Invalid Hunyuan PARO class IDs")
    if source_grid != expected_grid:
        warnings.warn(
            f"Hunyuan PARO grid transfer: {source_grid} -> {expected_grid}; reuse head rules only, "
            "build permutations on the runtime grid. Recall/density may change.",
            RuntimeWarning,
        )
    return ids
