# datasets.py
# Utilities for creating paired (x, x') datasets with atomic interventions.
# Includes a synthetic SCM generator for PoC. Swap this out for your own data.

from dataclasses import dataclass
from typing import List, Tuple, Optional
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader

# -------------------- Config for synthetic data --------------------
@dataclass
class SynthCfg:
    d_vars: int = 5          # number of latent causal variables
    d_obs: int = 16          # dimension of observed x
    n_train: int = 20000
    n_val: int = 2000
    batch: int = 256
    seed: int = 0

# -------------------- Ground-truth DAG helpers --------------------
def parents_list(A: np.ndarray) -> List[List[int]]:
    return [np.where(A[:, i] > 0)[0].tolist() for i in range(A.shape[0])]

def topo_order(A: np.ndarray) -> List[int]:
    indeg = A.sum(0).astype(int)
    Q = [i for i in range(A.shape[0]) if indeg[i] == 0]
    order, A_ = [], A.copy()
    while Q:
        u = Q.pop()
        order.append(u)
        for v in range(A_.shape[1]):
            if A_[u, v] > 0:
                A_[u, v] = 0; indeg[v] -= 1
                if indeg[v] == 0: Q.append(v)
    return order

# -------------------- Synthetic SCM world --------------------
class SyntheticSCM:
    """
    Tiny nonlinear SCM for generating (x, x') pairs with known target i.
    x = W z + eta,    z computed in topo order from eps via tanh mechanisms.
    """
    def __init__(self, A_true: np.ndarray, cfg: SynthCfg):
        self.cfg = cfg
        self.A_true = A_true.astype(np.float32)
        self.parents = parents_list(A_true)
        self.order = topo_order(A_true)
        rng = np.random.RandomState(cfg.seed)
        torch.manual_seed(cfg.seed)
        # fixed linear observation map
        self.W = torch.randn(cfg.d_obs, cfg.d_vars) * 0.8

    def f_i(self, i: int, z: torch.Tensor, eps_i: torch.Tensor) -> torch.Tensor:
        pa = self.parents[i]
        if len(pa) == 0:
            return eps_i  # root
        s = 0.8 * z[:, pa].sum(dim=1)  # sum over parents
        return torch.tanh(s) + 0.5 * eps_i

    def forward_scm_from_eps(self, eps: torch.Tensor) -> torch.Tensor:
        B = eps.size(0)
        z = torch.zeros(B, self.cfg.d_vars)
        for i in self.order:
            z[:, i] = self.f_i(i, z, eps[:, i])
        return z

    def decode_x(self, z: torch.Tensor) -> torch.Tensor:
        eta = 0.1 * torch.randn(z.size(0), self.cfg.d_obs)
        return z @ self.W.T + eta

    def sample_pair(self, n: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Returns X, Xp, targets (i). Shapes: [n, d_obs], [n, d_obs], [n]
        """
        X = []; Xp = []; T = []
        for _ in range(n):
            eps = torch.randn(1, self.cfg.d_vars)
            z = self.forward_scm_from_eps(eps)
            x = self.decode_x(z)
            i = np.random.randint(self.cfg.d_vars)
            eps_cf = eps.clone()
            eps_cf[0, i] = torch.randn(())
            z_cf = self.forward_scm_from_eps(eps_cf)
            xp = self.decode_x(z_cf)
            X.append(x[0].numpy()); Xp.append(xp[0].numpy()); T.append(i)
        return torch.tensor(np.stack(X)), torch.tensor(np.stack(Xp)), torch.tensor(T)

# -------------------- Paired dataset --------------------
class PairDataset(Dataset):
    """
    Generic paired dataset for (x, x', i). For real data, create tensors and pass in.
    """
    def __init__(self, X: torch.Tensor, Xp: torch.Tensor, I: Optional[torch.Tensor] = None):
        assert X.shape == Xp.shape, "X and Xp must have same shape"
        self.X, self.Xp, self.I = X, Xp, I

    def __len__(self): return self.X.size(0)

    def __getitem__(self, idx):
        item = {"x": self.X[idx], "xp": self.Xp[idx]}
        if self.I is not None:
            item["i"] = self.I[idx]
        return item

# -------------------- Factory to create synthetic dataloaders --------------------
def make_synthetic_dataloaders(A_true: np.ndarray, cfg: SynthCfg):
    """
    Returns: train_loader, val_loader, world (SyntheticSCM)
    """
    world = SyntheticSCM(A_true, cfg)
    Xtr, Xtrp, Itr = world.sample_pair(cfg.n_train)
    Xva, Xvap, Iva = world.sample_pair(cfg.n_val)

    train_ds = PairDataset(Xtr, Xtrp, Itr)
    val_ds   = PairDataset(Xva, Xvap, Iva)

    train_loader = DataLoader(train_ds, batch_size=cfg.batch, shuffle=True, drop_last=True)
    val_loader   = DataLoader(val_ds,   batch_size=cfg.batch, shuffle=False)
    return train_loader, val_loader, world
