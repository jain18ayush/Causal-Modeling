# ilcm.py
import torch
import numpy as np
from torch.utils.data import DataLoader

from circuit.dataset import TextPairEmbedDataset
from circuit.enco import extract_latents, learn_dag_interventional, threshold_graph
from circuit.model import ILCM
from circuit.train import train_ilcm

def train(
    data_size=0,
    val_split=0.2,
    batch_size=256,
    hidden_size=256,
    sigma_x=0.1,
    lambda1=1e-2,
    max_outer=20,
    max_inner=1000,
    threshold_tau=0.001,
    device=None,
    random_seed=42,
):
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if random_seed is not None:
        torch.manual_seed(random_seed)
        np.random.seed(random_seed)

    data_path = f"data/samples/WideSCM/pairs_{data_size}.npz"

    print(f"[INFO] Loading data from: {data_path}")
    data = np.load(data_path, allow_pickle=True)

    # New keys from the generation pipeline
    X  = data["X_emb"]
    Xp = data["X_tilde_emb"]
    intervention_types = data["intervention_types"]

    # Map intervention labels to indices consistent with WideSCM order
    var_order = ['T', 'S', 'F', 'L', 'E', 'C', 'D']
    var_to_idx = {v: i for i, v in enumerate(var_order)}
    I = np.array([var_to_idx[str(t)] for t in intervention_types], dtype=np.int64)

    d_obs = X.shape[1]
    d_vars = len(var_order)  # 7 for WideSCM
    print(f"[INFO] Data shape: X={X.shape}, Xp={Xp.shape}, I={I.shape}")
    
    # Prepare dataset and split
    dataset = TextPairEmbedDataset(X, Xp, I)
    N = len(dataset)
    idx = torch.randperm(N)
    split = int((1 - val_split) * N)
    train_idx, val_idx = idx[:split], idx[split:]

    train_set = torch.utils.data.Subset(dataset, train_idx.tolist())
    val_set = torch.utils.data.Subset(dataset, val_idx.tolist())
    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True)
    val_loader   = DataLoader(val_set, batch_size=batch_size, shuffle=False)
    print(f"[INFO] Training samples: {len(train_set)}, Validation samples: {len(val_set)}")
    print(f"[INFO] Batch size: {batch_size}")

    # Model config
    model = ILCM(
        d_obs=d_obs,
        d_vars=d_vars,
        hidden=hidden_size,
        sigma_x=sigma_x,
    )
    print(f"[INFO] Model created with d_obs={d_obs}, d_vars={d_vars}, hidden_size={hidden_size}, sigma_x={sigma_x}")

    from torch.utils.data import ConcatDataset
    full_loader = DataLoader(
        ConcatDataset([train_set, val_set]),
        batch_size=batch_size,
        shuffle=True,
    )

    print("[INFO] Starting model training...")
    model = train_ilcm(model, full_loader, epochs=20, lr=3e-4, device=device)
    print("[INFO] Training complete.")

    model.to(device).eval()

    print("[INFO] Extracting latents from validation set...")
    Z, I_mask = extract_latents(model, val_loader, device=device, use_eprime=True)
    print(f"[INFO] Latents shape: Z={Z.shape}, I_mask={I_mask.shape}")

    print("[INFO] Learning DAG structure...")
    W = learn_dag_interventional(Z, I_mask, lambda1=lambda1, max_outer=max_outer, max_inner=max_inner)
    print("[INFO] DAG structure learned.")

    A = threshold_graph(W, tau=threshold_tau)

    print("[RESULT] Weighted adjacency matrix W:")
    print(W)

    np.save(f"learned_weight_matrix_{data_size}.npy", W)
    print(f"[INFO] Saved weighted matrix to learned_weight_matrix_{data_size}.npy")

sample_sizes = np.unique(np.round(np.logspace(1, 4, num=4)).astype(int))

for data_size in sample_sizes:
    train(data_size=data_size)