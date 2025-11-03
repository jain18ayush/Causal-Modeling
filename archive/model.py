# ilcm_model.py
# ILCM-style causal representation learning:
# - Prior on exogenous noise u ~ N(0, I)
# - Invertible, parent-conditioned mechanisms per variable: u_i = inv_affine(z_i; context_i)
# - ELBO with Monte-Carlo estimate: recon NLL + [-log p(z|ctx)] + log q(z|x)
# - Learn adjacency A with acyclicity (NOTEARS) + small L1 sparsity
# - Compatible with the provided dataloader: {"x": ..., "xp": ..., "i": ...}

from dataclasses import dataclass
from typing import Tuple, Optional, Dict
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# -------------------- Global config --------------------
@dataclass
class Cfg:
    d_vars: int = 5             # number of latent/causal variables (slots)
    d_obs: int = 16             # observed dimension
    lr: float = 2e-3
    max_epochs: int = 30
    sigma_x: float = 0.1        # obs noise std for p(x|z) Gaussian
    beta: float = 1.0           # weight on KL-ish term (nll_z + logq)
    dag_lambda: float = 1e-2    # weight on acyclicity penalty
    mask_l1: float = 1e-4       # L1 on adjacency for sparsity
    scale_cap: float = 3.0      # cap for flow log-scales
    tau_thresh: float = 0.25    # threshold for edge extraction
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    seed: int = 0

# -------------------- Encoder q(z|x) --------------------
class EncoderBase(nn.Module):
    def forward(self, x) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        raise NotImplementedError

class ILCM_MLPEncoder(EncoderBase):
    """Diagonal-Gaussian posterior q(z|x)."""
    def __init__(self, d_in: int, d_latent: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(d_in),
            nn.Linear(d_in, 256), nn.SiLU(),
            nn.Linear(256, 128), nn.SiLU(),
        )
        self.mu = nn.Linear(128, d_latent)
        self.logv = nn.Linear(128, d_latent)

    def forward(self, x):
        h = self.net(x)
        mu, logv = self.mu(h), self.logv(h)  # log variance
        std = (0.5 * logv).exp()
        eps = torch.randn_like(std)
        z = mu + std * eps
        return z, mu, logv

# -------------------- Conditional affine inverse (z -> u) --------------------
class CondAffineInverse(nn.Module):
    """
    u_i = (z_i - t(context)) * exp(-s(context)),  where s is bounded by tanh(scale_cap).
    log|du/dz| = -s(context)
    """
    def __init__(self, d_context: int, scale_cap: float = 3.0):
        super().__init__()
        self.scale_cap = scale_cap
        self.net = nn.Sequential(
            nn.Linear(d_context, 64), nn.SiLU(),
            nn.Linear(64, 64), nn.SiLU(),
            nn.Linear(64, 2)  # (s_raw, t)
        )

    def forward(self, z_i: torch.Tensor, context: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        pars = self.net(context)             # [B, 2]
        s_raw, t = pars[:, :1], pars[:, 1:2]
        s = self.scale_cap * torch.tanh(s_raw)
        u_i = (z_i - t) * torch.exp(-s)
        logabsdet_du_dz = -s                 # scalar per sample/var
        return u_i, logabsdet_du_dz

class MechanismFlows(nn.Module):
    """
    Parent-conditioned invertible mechanisms per variable.
    We compute u and the sum of log|du/dz| given z and adjacency A.
    """
    def __init__(self, d: int, scale_cap: float = 3.0):
        super().__init__()
        self.d = d
        self.layers = nn.ModuleList([CondAffineInverse(d, scale_cap) for _ in range(d)])
        # Learnable adjacency (pre-sigmoid); no self-dependency on the diagonal
        self.mask_logits = nn.Parameter(torch.zeros(d, d))
        with torch.no_grad():
            self.mask_logits.fill_(-2.0)

    def adjacency(self, device):
        A = torch.sigmoid(self.mask_logits)
        A = A * (1 - torch.eye(self.d, device=device))
        return A

    def forward(self, z: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Inputs:
          z: [B, d]
        Returns:
          u: [B, d]          (exogenous noise samples)
          logabsdet: [B, d]  (per-dim log|du/dz|)
          A: [d, d]          (current adjacency)
        """
        B = z.size(0)
        A = self.adjacency(z.device)              # [d, d]
        u_list, logd_list = [], []
        for i, layer in enumerate(self.layers):
            # context_i = sum_j A[i,j] * z_j  (masking out self)
            ctx = z * A[i].unsqueeze(0)          # [B, d]
            u_i, logd = layer(z[:, i:i+1], ctx)  # [B,1], [B,1]
            u_list.append(u_i); logd_list.append(logd)
        u = torch.cat(u_list, dim=-1)             # [B, d]
        logabsdet = torch.cat(logd_list, dim=-1)  # [B, d]
        return u, logabsdet, A

# -------------------- Observation model p(x|z) --------------------
class Decoder(nn.Module):
    """Simple MLP mean head for Gaussian p(x|z) with fixed sigma_x."""
    def __init__(self, d_latent: int, d_out: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_latent, 128), nn.SiLU(),
            nn.Linear(128, 256), nn.SiLU(),
            nn.Linear(256, d_out)
        )
    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.net(z)  # mean of p(x|z)

# -------------------- Loss utilities --------------------
def std_normal_nll(u: torch.Tensor) -> torch.Tensor:
    # per-sample sum over dims
    return 0.5 * (u.pow(2) + math.log(2 * math.pi)).sum(-1)

def diag_gauss_logq(z: torch.Tensor, mu: torch.Tensor, logv: torch.Tensor) -> torch.Tensor:
    # log q(z|x) for diagonal Gaussian; sum over dims
    return -0.5 * (((z - mu).pow(2) / logv.exp()) + logv + math.log(2 * math.pi)).sum(-1)

def notears_acyclicity(A: torch.Tensor) -> torch.Tensor:
    # h(A) = tr(exp(A)) - d  (Zheng et al., 2018)
    d = A.size(0)
    return torch.trace(torch.matrix_exp(A)) - d

# -------------------- Trainer --------------------
class ILCMTrainer:
    """
    ILCM training loop with ELBO:
      L = E_q [ -log p(x|z) ] + beta * E_q [ (-log p(z|ctx)) + log q(z|x) ] + dag_lambda * h(A) + mask_l1 * ||A||_1
    Notes:
      - (-log p(z|ctx)) is computed via u=f^{-1}(z) as std_normal_nll(u) + sum(s) (since log|du/dz| = -s).
      - We treat ("x", "xp") both as independent observations when present.
      - We do NOT use the intervention index "i" in the loss (keeps the method faithfully unsupervised).
    """
    def __init__(self, cfg: Cfg, encoder: EncoderBase, d_obs: Optional[int] = None):
        self.cfg = cfg
        torch.manual_seed(cfg.seed); np.random.seed(cfg.seed)

        self.enc   = encoder.to(cfg.device)
        if d_obs is None: d_obs = cfg.d_obs
        self.dec   = Decoder(cfg.d_vars, d_obs).to(cfg.device)
        self.flows = MechanismFlows(cfg.d_vars, cfg.scale_cap).to(cfg.device)

        params = list(self.enc.parameters()) + list(self.dec.parameters()) + list(self.flows.parameters())
        self.opt = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=1e-4)

    def _batch_elbo_terms(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        # q(z|x)
        z, mu, logv = self.enc(x)                               # [B,d], [B,d], [B,d]
        # p(x|z): Gaussian with fixed sigma_x
        x_mu = self.dec(z)                                      # [B, d_obs]
        recon_nll = 0.5 * ((x - x_mu).pow(2) / (self.cfg.sigma_x ** 2)).sum(-1)
        recon_nll = recon_nll + 0.5 * x.size(1) * math.log(2 * math.pi * (self.cfg.sigma_x ** 2))

        # p(z|ctx): via u = f^{-1}(z; A*z)
        u, logabsdet_du_dz, A = self.flows(z)                   # [B,d], [B,d], [d,d]
        nll_u = std_normal_nll(u)                               # [B]
        # -log p(z|ctx) = -log p(u) - log|du/dz|  (but std_normal_nll is positive NLL, so add +sum(s))
        # recall: log|du/dz| = sum_i (-s_i); so -log|du/dz| = +sum(s_i) = -sum(logabsdet_du_dz)
        nll_z_given_ctx = nll_u + (-logabsdet_du_dz).sum(-1)    # [B]

        # posterior term log q(z|x)
        logq = diag_gauss_logq(z, mu, logv)                     # [B] (negative)
        # Put it as positive contribution: + log q (since ELBO uses +E_q[log q])
        return {
            "recon_nll": recon_nll.mean(),
            "nll_z_ctx": nll_z_given_ctx.mean(),
            "logq":      logq.mean(),
            "A":         A
        }

    def train_epoch(self, loader):
        self.enc.train(); self.dec.train(); self.flows.train()
        total_loss = 0.0
        for batch in loader:
            x  = batch["x"].to(self.cfg.device).float()
            # If xp exists, concatenate as extra samples
            if "xp" in batch:
                xp = batch["xp"].to(self.cfg.device).float()
                x = torch.cat([x, xp], dim=0)

            terms = self._batch_elbo_terms(x)
            A = terms["A"]
            dag_pen = notears_acyclicity(A)
            sparsity = A.abs().sum()

            loss = terms["recon_nll"] + self.cfg.beta * (terms["nll_z_ctx"] - terms["logq"])
            loss = loss + self.cfg.dag_lambda * dag_pen + self.cfg.mask_l1 * sparsity

            self.opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                list(self.enc.parameters()) + list(self.dec.parameters()) + list(self.flows.parameters()),
                1.0
            )
            self.opt.step()

            total_loss += loss.item()

        return total_loss / max(1, len(loader))

    @torch.no_grad()
    def evaluate_edges(self, tau: Optional[float] = None):
        if tau is None: tau = self.cfg.tau_thresh
        A = self.flows.adjacency(self.cfg.device)               # [d,d]
        A_th = (A > tau).float()
        A_th.fill_diagonal_(0.0)
        # Row-normalized soft heatmap for visualization
        A_soft = A * (1 - torch.eye(self.cfg.d_vars, device=self.cfg.device))
        A_soft = A_soft / (A_soft.max(dim=1, keepdim=True).values + 1e-8)
        return A_th, A_soft, A

    @torch.no_grad()
    def project_to_dag(self, A: torch.Tensor):
        # Remove weakest edge on any cycle iteratively (like your helper)
        A = A.clone()
        d = A.size(0)
        def find_cycle(mat):
            visited = [0]*d; stack = [0]*d; parent = [-1]*d
            def dfs(u):
                visited[u]=1; stack[u]=1
                for v in range(d):
                    if mat[u, v] == 0: continue
                    if not visited[v]:
                        parent[v] = u
                        cyc = dfs(v)
                        if cyc: return cyc
                    elif stack[v]:
                        cyc=[u]; x=u
                        while x != v:
                            x = parent[x]; cyc.append(x)
                        cyc.reverse(); return cyc
                stack[u]=0; return None
            for s in range(d):
                if not visited[s]:
                    cyc = dfs(s)
                    if cyc: return cyc
            return None
        while True:
            cyc = find_cycle((A>0).float())
            if cyc is None: break
            weakest = None
            for i in range(len(cyc)):
                u, v = cyc[i], cyc[(i+1)%len(cyc)]
                w = float(A[u,v].item())
                if weakest is None or w < weakest[0]:
                    weakest = (w,u,v)
            _,u,v = weakest
            A[u,v] = 0.0
        return (A>0).float()

    def fit(self, train_loader, val_loader=None, A_true: Optional[np.ndarray] = None):
        for ep in range(self.cfg.max_epochs):
            loss = self.train_epoch(train_loader)

            # Evaluate adjacency from mask only (no heuristic intersections)
            A_bin, A_soft, A_cont = self.evaluate_edges(tau=self.cfg.tau_thresh)

            prec = rec = f1 = None
            if A_true is not None:
                A_np = A_bin.detach().cpu().numpy()
                tp = (A_np * A_true).sum()
                fp = (A_np * (1 - A_true)).sum()
                fn = ((1 - A_np) * A_true).sum()
                prec = tp / (tp + fp + 1e-8)
                rec  = tp / (tp + fn + 1e-8)
                f1   = 2 * prec * rec / (prec + rec + 1e-8)

            pr = f"prec {prec:.3f} rec {rec:.3f} F1 {f1:.3f}" if prec is not None else ""
            print(f"Epoch {ep:02d}  loss {loss:.3f}  {pr}  dag_h {float(notears_acyclicity(A_cont).item()):.4f}  ||A||1 {float(A_cont.abs().sum().item()):.3f}")

        return {"A_bin": A_bin, "A_soft": A_soft, "A_cont": A_cont}
