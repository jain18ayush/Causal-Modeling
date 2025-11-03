# enco.py
import torch
import numpy as np
from torch import nn
from typing import Tuple

@torch.no_grad()
def encode_to_e(model, x):
    """q(e|x): sample mean (deterministic) to reduce encoder noise for structure learning."""
    mu, logv = model.enc(x)
    return mu  # use mean as e

@torch.no_grad()
def e_to_z(model, e):
    """z = s(e) via solution functions (concatenate per-variable transforms)."""
    z, _ = model.s_funcs.z_from_e(e)
    return z

@torch.no_grad()
def extract_latents(model: nn.Module,
                    loader,
                    device: str = "cpu",
                    use_eprime: bool = True,
                    include_pre: bool = True) -> Tuple[np.ndarray, np.ndarray]:
    """
    Returns:
      Z: [N, d] latent samples (z or z')
      I_mask: [N, d] one-hot mask of intervened index for each sample.
              If include_pre=True, pre-samples get all-zero mask.
    """
    model.eval()
    Z_list = []
    M_list = []
    for batch in loader:
        x  = batch["x"].to(device)
        xp = batch["xp"].to(device)
        I  = batch.get("i", None)
        d  = model.d_vars

        # choose which side to use as the sample for regime I
        if use_eprime:
            e_prime = encode_to_e(model, xp)
            z_prime = e_to_z(model, e_prime)
            Z_list.append(z_prime.cpu().numpy())
            if I is not None:
                mask = torch.zeros(x.size(0), d, device=device)
                mask[torch.arange(x.size(0), device=device), I.long().to(device)] = 1.0
                M_list.append(mask.cpu().numpy())
            else:
                # unlabeled: try to use model's q(I|x,x') argmax
                mu_e, _ = model.enc(x)
                mu_ep, _ = model.enc(xp)
                logits_I = model.int_enc(mu_e, mu_ep)
                I_hat = logits_I.argmax(dim=-1)
                mask = torch.zeros(x.size(0), d, device=device)
                mask[torch.arange(x.size(0), device=device), I_hat] = 1.0
                M_list.append(mask.cpu().numpy())

        if include_pre:
            e = encode_to_e(model, x)
            z = e_to_z(model, e)
            Z_list.append(z.cpu().numpy())
            # all-zero mask for observational pre-samples
            M_list.append(np.zeros((x.size(0), d), dtype=np.float32))

    Z = np.concatenate(Z_list, axis=0)
    I_mask = np.concatenate(M_list, axis=0)
    # standardize (per-dim) for stable NOTEARS optimization
    Z = (Z - Z.mean(0, keepdims=True)) / (Z.std(0, keepdims=True) + 1e-8)
    return Z.astype(np.float32), I_mask.astype(np.float32)


# enco.py (continued)
import torch
import torch.optim as optim
import math

def _acyclicity(W: torch.Tensor) -> torch.Tensor:
    """h(W) = tr(exp(W∘W)) - d  (Zheng et al., 2018)"""
    d = W.size(0)
    E = torch.matrix_exp(W * W)
    return torch.trace(E) - d

def learn_dag_interventional(
    Z_np: np.ndarray,
    I_mask_np: np.ndarray,
    lambda1: float = 0,
    max_outer: int = 20,
    max_inner: int = 5000,
    lr: float = 5e-2,
    tol_h: float = 1e-8,
    verbose: bool = True,
    device: str = "cpu",
) -> np.ndarray:
    """
    Z_np:      [N, d] latent samples (post-intervention recommended)
    I_mask_np: [N, d] one-hot of intervened node for each sample; zeros for obs samples

    Returns W: [d, d] weighted adjacency (diagonal=0), DAG (acyclic).
    """
    Z = torch.tensor(Z_np, dtype=torch.float32, device=device)
    M = torch.tensor(I_mask_np, dtype=torch.float32, device=device)  # mask over *targets*
    N, d = Z.shape

    # parameters: W with zero diagonal enforced
    W = torch.zeros(d, d, device=device, requires_grad=True)

    rho, alpha = 1.0, 0.0     # penalty weight and dual variable
    opt = optim.Adam([W], lr=lr)

    for outer in range(max_outer):
        for inner in range(max_inner):
            opt.zero_grad()
            # Prediction X_hat = X W  (no self loops)
            W_eff = W - torch.diag(torch.diag(W))
            X_hat = Z @ W_eff

            # Per-node residuals, masked out when node was intervened
            # Mask M: [N, d] where M[n, j]=1 means "j was intervened" on sample n -> drop loss for j
            resid = Z - X_hat
            per_entry_loss = 0.5 * resid**2
            masked_loss = per_entry_loss * (1.0 - M)  # zero out intervened columns
            loss_fit = masked_loss.sum() / ( (1.0 - M).sum() + 1e-8 )

            # L1 sparsity
            loss_l1 = lambda1 * (W_eff.abs().sum())

            # Acyclicity via augmented Lagrangian
            h = _acyclicity(W_eff)
            loss_aug = loss_fit + loss_l1 + alpha*h + 0.5*rho*(h**2)

            loss_aug.backward()
            opt.step()

            # simple projection of diagonal to zero (numerically)
            with torch.no_grad():
                W.data.fill_diagonal_(0.0)

            if inner % 200 == 0 and verbose:
                print(f"[outer {outer:02d} inner {inner:04d}] fit={loss_fit.item():.4f} l1={loss_l1.item():.4f} h={h.item():.4e}")

            if h.item() < tol_h:
                break

        # dual & penalty updates
        with torch.no_grad():
            h_val = _acyclicity(W - torch.diag(torch.diag(W))).item()
        if verbose:
            print(f"end outer {outer:02d} | h={h_val:.3e} rho={rho:.2e} alpha={alpha:.2e}")
        if h_val < tol_h:
            break
        alpha = alpha + rho * h_val
        rho *= 2.0

    return W.detach().cpu().numpy()

def threshold_graph(W: np.ndarray, tau: float = 0.2) -> np.ndarray:
    """Return binary adjacency by thresholding absolute weights and removing diagonal."""
    Wt = W.copy()
    np.fill_diagonal(Wt, 0.0)
    A = (np.abs(Wt) >= tau).astype(np.float32)
    return A
