# experiment_runner.py
from __future__ import annotations

import json
from dataclasses import dataclass, asdict, field
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import torch
from torch.utils.data import DataLoader

from scm.WideSCM import WideSCM
from embed import TextEmbedder, generate_unique_pairs, embed_scm_pairs
from circuit.dataset import TextPairEmbedDataset
from circuit.model import ILCM
from circuit.train import train_ilcm
from circuit.enco import extract_latents, learn_dag_interventional


# ----------------- Config dataclass -----------------

@dataclass
class ExperimentConfig:
    # High-level
    name: str = "wide_scm_test"
    output_dir: str = "experiments"

    # SCM / data
    scm_seed: Optional[int] = 0
    # Either specify per_var_counts or fall back to n_pairs_total
    per_var_counts: Dict[str, int] = field(default_factory=dict)
    n_pairs_total: Optional[int] = None  # used only if per_var_counts is empty

    # Embedding
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    embedding_pooling: str = "mean"
    embedding_batch_size: int = 32

    # ILCM training
    ilcm_hidden: int = 256
    ilcm_sigma_x: float = 0.1
    ilcm_epochs: int = 50
    ilcm_lr: float = 3e-4
    ilcm_batch_size: int = 128
    ilcm_device: str = "cpu"

    # DAG learning (NOTEARS-style)
    dag_lambda1: float = 1e-2
    dag_max_outer: int = 20
    dag_max_inner: int = 5000
    dag_lr: float = 5e-2
    dag_tol_h: float = 1e-8
    dag_device: str = "cpu"

    # Optional: custom delta ranges per variable (if None -> use defaults in embed.py)
    delta_ranges: Optional[Dict[str, tuple]] = None


# ----------------- Helper functions -----------------

def generate_pairs_for_schedule(
    scm: WideSCM,
    per_var_counts: Dict[str, int],
    delta_ranges: Optional[Dict[str, tuple]] = None,
) -> list:
    """
    Generate (X, X') pairs from SCM according to a per-variable intervention schedule.

    per_var_counts: e.g. {"T": 2000, "S": 1000, "F": 500}
    """
    all_pairs = []
    for var_name, n in per_var_counts.items():
        if n <= 0:
            continue
        print(f"[data] Generating {n} pairs with interventions on {var_name}")
        pairs_v = generate_unique_pairs(
            scm,
            n_samples=n,
            intervention_probs={var_name: 1.0},
            delta_ranges=delta_ranges,
            max_attempts=n * 20,  # generous to avoid duplicate collisions
        )
        all_pairs.extend(pairs_v)

    print(f"[data] Total pairs generated: {len(all_pairs)}")
    return all_pairs


def generate_pairs_default(
    scm: WideSCM,
    n_pairs_total: int,
    delta_ranges: Optional[Dict[str, tuple]] = None,
) -> list:
    """
    Backwards-compatible mode: ignore per-variable schedule and just
    use the default intervention_probs in generate_unique_pairs.
    """
    print(f"[data] Generating {n_pairs_total} pairs with default intervention_probs")
    return generate_unique_pairs(
        scm,
        n_samples=n_pairs_total,
        delta_ranges=delta_ranges,
        max_attempts=n_pairs_total * 20,
    )


def build_dataset_from_pairs(
    scm: WideSCM,
    pairs: list,
    cfg: ExperimentConfig,
):
    """
    Embed text pairs and build a TextPairEmbedDataset + DataLoader
    plus a consistent mapping from SCM variable names -> indices.
    """
    # 1. Embeddings
    embedder = TextEmbedder(
        model_name=cfg.embedding_model,
        pooling=cfg.embedding_pooling,
    )
    X_emb, Xp_emb, intervention_types, metadata = embed_scm_pairs(
        pairs,
        embedder,
        batch_size=cfg.embedding_batch_size,
    )

    # 2. Map SCM variable names -> indices
    causal_info = scm.get_causal_info()
    var_names = causal_info["variable_names"]  # e.g. ["T","S","F","L","E","C","D"]
    var_to_idx = {v: i for i, v in enumerate(var_names)}

    # Use that fixed mapping for labels
    i_idx = np.array([var_to_idx[v] for v in intervention_types], dtype=np.int64)

    dataset = TextPairEmbedDataset(X_emb, Xp_emb, i_idx)
    loader = DataLoader(
        dataset,
        batch_size=cfg.ilcm_batch_size,
        shuffle=True,
        drop_last=False,
    )

    return X_emb, Xp_emb, i_idx, var_names, var_to_idx, loader, metadata


# ----------------- Main runner -----------------

def run_experiment(cfg: ExperimentConfig) -> None:
    # 0. Output directory
    out_dir = Path(cfg.output_dir) / cfg.name
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[setup] Writing outputs to {out_dir}")

    # 1. Instantiate SCM
    scm = WideSCM(seed=cfg.scm_seed)
    print("[setup] SCM: WideSCM")

    # 2. Generate pairs according to schedule
    if cfg.per_var_counts:
        pairs = generate_pairs_for_schedule(
            scm,
            cfg.per_var_counts,
            delta_ranges=cfg.delta_ranges,
        )
    else:
        if cfg.n_pairs_total is None:
            raise ValueError(
                "Either per_var_counts or n_pairs_total must be specified in ExperimentConfig."
            )
        pairs = generate_pairs_default(
            scm,
            cfg.n_pairs_total,
            delta_ranges=cfg.delta_ranges,
        )

    # 3. Embed & build dataset
    X_emb, Xp_emb, i_idx, var_names, var_to_idx, loader, metadata = build_dataset_from_pairs(
        scm,
        pairs,
        cfg,
    )
    d_obs = X_emb.shape[1]
    d_vars = len(var_names)
    print(f"[data] d_obs={d_obs}, d_vars={d_vars}, n_pairs={X_emb.shape[0]}")

    # 4. Train ILCM
    model = ILCM(
        d_obs=d_obs,
        d_vars=d_vars,
        hidden=cfg.ilcm_hidden,
        sigma_x=cfg.ilcm_sigma_x,
    )
    print(f"[train] Training ILCM on device {cfg.ilcm_device}")
    model = train_ilcm(
        model,
        loader,
        epochs=cfg.ilcm_epochs,
        lr=cfg.ilcm_lr,
        device=cfg.ilcm_device,
    )

    # 5. Extract latents and learn DAG
    print("[dag] Extracting latents...")
    Z, I_mask = extract_latents(
        model,
        loader,
        device=cfg.ilcm_device,
        use_eprime=True,
        include_pre=True,
    )
    print("[dag] Learning interventional DAG...")
    W = learn_dag_interventional(
        Z,
        I_mask,
        lambda1=cfg.dag_lambda1,
        max_outer=cfg.dag_max_outer,
        max_inner=cfg.dag_max_inner,
        lr=cfg.dag_lr,
        tol_h=cfg.dag_tol_h,
        verbose=True,
        device=cfg.dag_device,
    )

    # 6. Save everything needed for analysis
    np.save(out_dir / "X_emb.npy", X_emb)
    np.save(out_dir / "Xp_emb.npy", Xp_emb)
    np.save(out_dir / "I_labels.npy", i_idx)
    np.save(out_dir / "W.npy", W)

    with open(out_dir / "var_names.json", "w") as f:
        json.dump(var_names, f, indent=2)

    with open(out_dir / "var_to_idx.json", "w") as f:
        json.dump(var_to_idx, f, indent=2)

    with open(out_dir / "config.json", "w") as f:
        json.dump(asdict(cfg), f, indent=2)

    print("[done] Experiment finished.")


# ----------------- CLI entrypoint -----------------

def load_config(path: str) -> ExperimentConfig:
    """
    Load a JSON config file into ExperimentConfig.
    (You can easily extend this to YAML if you want.)
    """
    with open(path, "r") as f:
        raw = json.load(f)
    return ExperimentConfig(**raw)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        type=str,
        required=False,
        help="Path to JSON config. If omitted, uses a hard-coded default.",
    )
    args = parser.parse_args()

    if args.config:
        cfg = load_config(args.config)
    else:
        # Minimal default for quick testing
        cfg = ExperimentConfig(
            name="debug_small",
            per_var_counts={"T": 200, "S": 200, "F": 200, "L": 200, "E": 200, "C": 200, "D": 200},
            scm_seed=0,
            ilcm_epochs=5,
        )
    run_experiment(cfg)
