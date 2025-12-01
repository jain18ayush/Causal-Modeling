# generate_type_configs.py
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List


# Variables in WideSCM order
VARS = ["T", "S", "F", "L", "E", "C", "D"]


# Base config shared by all experiments
BASE_CONFIG: Dict = {
    "output_dir": "experiments",
    "scm_seed": 42,

    # Embedding / encoder
    "embedding_model": "sentence-transformers/all-MiniLM-L6-v2",
    "embedding_pooling": "mean",
    "embedding_batch_size": 32,

    # ILCM training
    "ilcm_hidden": 256,
    "ilcm_sigma_x": 0.1,
    "ilcm_epochs": 50,
    "ilcm_lr": 3e-4,
    "ilcm_batch_size": 128,
    "ilcm_device": "cpu",

    # DAG learning
    "dag_lambda1": 0.01,
    "dag_max_outer": 20,
    "dag_max_inner": 5000,
    "dag_lr": 0.05,
    "dag_tol_h": 1e-8,
    "dag_device": "cpu"
}


def make_per_var_counts(active_vars: List[str], count_per_var: int) -> Dict[str, int]:
    """Return per_var_counts with `count_per_var` for active vars, 0 for others."""
    return {v: (count_per_var if v in active_vars else 0) for v in VARS}


def make_config(name: str, active_vars: List[str], count_per_var: int) -> Dict:
    """Build a single ExperimentConfig-compatible dict."""
    cfg = dict(BASE_CONFIG)  # shallow copy
    cfg["name"] = name
    cfg["per_var_counts"] = make_per_var_counts(active_vars, count_per_var)
    # n_pairs_total is omitted on purpose: experiment_runner will use per_var_counts
    return cfg


def write_config(cfg: Dict, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{cfg['name']}.json"
    with path.open("w") as f:
        json.dump(cfg, f, indent=2)
    print(f"[write] {path}")


def generate_prefix_sweep(out_dir: Path, count_per_var: int) -> None:
    """
    Generate configs where we progressively add more intervention types:

    k = 1: T
    k = 2: T,S
    k = 3: T,S,F
    ...
    k = 7: T,S,F,L,E,C,D
    """
    for k in range(1, len(VARS) + 1):
        active = VARS[:k]
        name = f"types_prefix_{k}vars_{count_per_var}"
        cfg = make_config(name, active, count_per_var)
        write_config(cfg, out_dir)


def generate_leave_one_out(out_dir: Path, count_per_var: int) -> None:
    """
    Generate configs where we intervene on all variables except one.

    Example names:
      - types_all_but_T_1000each
      - types_all_but_S_1000each
      ...
    """
    all_vars = VARS[:]
    for v in VARS:
        active = [u for u in all_vars if u != v]
        name = f"types_all_but_{v}_{count_per_var}"
        cfg = make_config(name, active, count_per_var)
        write_config(cfg, out_dir)


def main():
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--out-dir",
        type=str,
        default="configs/types",
        help="Directory to write JSON configs into.",
    )
    parser.add_argument(
        "--count-per-var",
        type=int,
        default=1000,
        help="Number of interventions per active variable.",
    )
    parser.add_argument(
        "--no-prefix",
        action="store_true",
        help="Do not generate prefix-sweep configs.",
    )
    parser.add_argument(
        "--no-leave-one-out",
        action="store_true",
        help="Do not generate leave-one-out configs.",
    )
    args = parser.parse_args()

    out_dir = Path(args.out_dir)

    if not args.no_prefix:
        print("[gen] Prefix sweep over intervention types")
        generate_prefix_sweep(out_dir, args.count_per_var)

    if not args.no_leave_one_out:
        print("[gen] Leave-one-out over intervention types")
        generate_leave_one_out(out_dir, args.count_per_var)


if __name__ == "__main__":
    main()
