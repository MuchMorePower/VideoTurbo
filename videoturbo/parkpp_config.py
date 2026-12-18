"""Independent PARK++ CLI options; original PARK options remain unchanged."""


def add_parkpp_arguments(parser):
    group = parser.add_argument_group("PARK++")
    group.add_argument("--parkpp_q_tile", type=int, choices=(32, 64, 128), default=128)
    group.add_argument("--parkpp_k_tile", type=int, default=128)
    group.add_argument("--parkpp_max_topk_ratio", type=float, default=1.0)
    group.add_argument(
        "--parkpp_key_algorithm",
        choices=("kmeans", "pddp"),
        default="kmeans",
    )
    group.add_argument(
        "--parkpp_attention_backend",
        choices=("cuda", "flashinfer", "triton", "tilelang", "bsa"),
        default="cuda",
    )
    group.add_argument(
        "--parkpp_plan_backend",
        choices=("reference", "optimized"),
        default="optimized",
    )
    group.add_argument(
        "--parkpp_pddp_backend",
        choices=("triton", "tilelang"),
        default="triton",
    )
    group.add_argument("--parkpp_pddp_iters", type=int, default=4)
    group.add_argument("--parkpp_pddp_seed", type=int, default=0)


def parkpp_config_from_args(args):
    return {
        name: getattr(args, name) for name in vars(args) if name.startswith("parkpp_")
    }


def configure_parkpp_processor(cls, config):
    defaults = {
        "parkpp_q_tile": 128,
        "parkpp_k_tile": 128,
        "parkpp_max_topk_ratio": 1.0,
        "parkpp_key_algorithm": "kmeans",
        "parkpp_attention_backend": "cuda",
        "parkpp_plan_backend": "optimized",
        "parkpp_pddp_backend": "triton",
        "parkpp_pddp_iters": 4,
        "parkpp_pddp_seed": 0,
    }
    config = {} if config is None else config
    unknown = set(config) - defaults.keys()
    if unknown:
        raise ValueError(f"Unknown PARK++ options: {sorted(unknown)}")
    defaults.update(config)
    for name, value in defaults.items():
        setattr(cls, name, value)
    if cls.parkpp_q_tile <= 0 or cls.parkpp_k_tile <= 0:
        raise ValueError("PARK++ tile lengths must be positive")
    n = cls.num_frame * cls.frame_size
    cls.num_q_centroids = (n + cls.parkpp_q_tile - 1) // cls.parkpp_q_tile
    if cls.parkpp_key_algorithm == "pddp":
        cls.num_k_centroids = (n + cls.parkpp_k_tile - 1) // cls.parkpp_k_tile
    print("PARK++ options:", defaults)
