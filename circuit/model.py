import math 
import torch 
import torch.nn as nn 
import torch.nn.functional as F 


# ---------- small MLP helpers ----------
def mlp(din, dout, hidden=128, depth=2, act=nn.SiLU):
    layers = [nn.Linear(din, hidden), act()]
    for _ in range(depth-1):
        layers += [nn.Linear(hidden, hidden), act()]
    layers += [nn.Linear(hidden, dout)]
    return nn.Sequential(*layers)

# ---------- Encoder q(e|x) and Decoder p(x|e) ----------
class NoiseEncoder(nn.Module):
    def __init__(self, d_obs, d_vars, hidden=128):
        super().__init__()
        self.backbone = mlp(d_obs, 2*d_vars, hidden=hidden)
        self.d_vars = d_vars
    def forward(self, x):
        h = self.backbone(x)
        mu, logvar = h[..., :self.d_vars], h[..., self.d_vars:]
        return mu, logvar.clamp(-8, 8)  # numeric stability
    def sample(self, x):
        mu, logvar = self(x)
        std = (0.5*logvar).exp()
        eps = torch.randn_like(std)
        return mu + eps*std, mu, logvar

class DataDecoder(nn.Module):
    def __init__(self, d_vars, d_obs, hidden=128, sigma=0.1):
        super().__init__()
        self.net = mlp(d_vars, d_obs, hidden=hidden)
        self.log_sigma2 = nn.Parameter(torch.log(torch.tensor(sigma**2)))
    def forward(self, e):
        mu_x = self.net(e)
        return mu_x, self.log_sigma2

def gaussian_log_prob(x, mu, log_sigma2):
    return -0.5*((x-mu)**2/ log_sigma2.exp() + math.log(2*math.pi) + log_sigma2)

# ---------- Intervention encoder q(I | x, x') ----------
class InterventionEncoder(nn.Module):
    def __init__(self, d_vars):
        super().__init__()
        # logits_i = alpha + beta*|Δμ_i| + gamma*Δμ_i^2  (Eq. 2)
        self.alpha = nn.Parameter(torch.zeros(1,d_vars))
        self.beta  = nn.Parameter(torch.ones(1,d_vars))
        self.gamma = nn.Parameter(torch.zeros(1,d_vars))
        self.d_vars = d_vars
    def forward(self, mu_e_x, mu_e_xp):
        d = mu_e_x - mu_e_xp
        logits = self.alpha + self.beta*torch.abs(d) + self.gamma*(d**2)
        # categorical over {0,...,d_vars-1}; atomic single-target assumption
        return logits

# ---------- Conditional 1D affine flows s_i(e_i; e_\i) ----------
class OneDimAffine(nn.Module):
    """ z_i = a(e_-i) * e_i + b(e_-i), with a > 0 """
    def __init__(self, d_vars, hidden=128):
        super().__init__()
        self.s_net = mlp(d_vars-1, 2, hidden=hidden)  # outputs [log_a, b]
    def forward(self, e, i):
        # e: [B, d]; compute on all i in a loop outside for clarity
        B, d = e.shape
        mask = torch.ones(d, dtype=torch.bool, device=e.device)
        mask[i] = False
        ctx = e[:, mask]                       # e\i
        log_a, b = self.s_net(ctx).chunk(2, dim=-1)
        a = F.softplus(log_a) + 1e-3           # ensure invertible in e_i
        z_i = a.squeeze(-1) * e[:, i] + b.squeeze(-1)
        logabsdet = torch.log(a.squeeze(-1))   # |∂z_i/∂e_i|
        return z_i, logabsdet

class SolutionFunctions(nn.Module):
    """ Collection of s_i for all coordinates; also used for e'|e prior term. """
    def __init__(self, d_vars, hidden=128):
        super().__init__()
        self.per_var = nn.ModuleList([OneDimAffine(d_vars, hidden) for _ in range(d_vars)])
    def z_from_e(self, e):
        # Apply each s_i on its own coordinate (triangular-ish, minimal version)
        outs = []; logabs = []
        for i in range(e.shape[1]):
            z_i, loga = self.per_var[i](e, i)
            outs.append(z_i); logabs.append(loga)
        return torch.stack(outs, dim=1), torch.stack(logabs, dim=1)
    # --- replace your current method with this ---
    def log_p_eprime_given_e_I(self, eprime, e, I_idx):
        """
        eprime, e: [B, d]
        I_idx:     [B] LongTensor of target indices
        returns:   [B] tensor of log p(e' | e, I)
        """
        B, d = eprime.shape
        outs = []
        for b in range(B):
            i = int(I_idx[b].item())
            z_i, loga = self.per_var[i](eprime[b:b+1], i)   # shape [1]
            log_base = -0.5*(z_i**2 + math.log(2*math.pi))  # [1]
            outs.append((log_base + loga).view(1))          # [1]
        return torch.cat(outs, dim=0)                        # [B]

# ---------- The ILCM model ----------
class ILCM(nn.Module):
    def __init__(self, d_obs, d_vars, hidden=256, sigma_x=0.1):
        super().__init__()
        self.enc = NoiseEncoder(d_obs, d_vars, hidden)
        self.dec = DataDecoder(d_vars, d_obs, hidden, sigma=sigma_x)
        self.int_enc = InterventionEncoder(d_vars)
        self.s_funcs = SolutionFunctions(d_vars, hidden)
        self.d_vars = d_vars

    def project_pair(self, e, eprime, I):  
        # enforce e'_j = e_j for j != I (projective encoder)
        B, d = e.shape
        eprime_proj = eprime.clone()
        for b in range(B):
            i = I[b].item()
            mask = torch.ones(d, dtype=torch.bool, device=e.device)
            mask[i] = False
            eprime_proj[b, mask] = e[b, mask]
        return eprime_proj

    def forward(self, batch, use_labels_if_available=True):
        x, xp = batch["x"], batch["xp"]                   # [B, d_obs]
        B = x.shape[0]; d = self.d_vars

        # Encode to noise
        e, mu_e, logv_e = self.enc.sample(x)             # q(e|x)
        ep, mu_ep, logv_ep = self.enc.sample(xp)         # q(e'|x')

        # Intervention posterior q(I|x,x')
        logits_I = self.int_enc(mu_e, mu_ep)             # [B, d]
        qI = logits_I.softmax(dim=-1)                    # categorical

        # If labels 'i' are provided, you can train supervised on I (recommended when available)
        if use_labels_if_available and ("i" in batch):
            I = batch["i"].long()                        # [B]
            log_qI = F.log_softmax(logits_I, dim=-1).gather(1, I.view(-1,1)).squeeze(1)
            log_pI = -math.log(d) * torch.ones(B, device=x.device)  # uniform prior
        else:
            # otherwise marginalize over I by summation (exact for small d)
            I = qI.argmax(dim=-1)  # for projection path; loss uses sum over all I below
            log_qI = None
            log_pI = None

        # Project non-intervened coords to be equal (encoder trick)
        ep_proj = self.project_pair(e, ep, I)

        # Recon likelihoods p(x|e), p(x'|e')
        mu_x, log_sig2 = self.dec(e)
        mu_xp, _       = self.dec(ep_proj)
        log_px = gaussian_log_prob(x,  mu_x, log_sig2).sum(dim=1)
        log_pxp= gaussian_log_prob(xp, mu_xp, log_sig2).sum(dim=1)

        # Priors: p(e) standard Normal; p(e'|e,I) via 1D conditional flow on the target dim only
        log_pe = (-0.5*(e**2 + math.log(2*math.pi))).sum(dim=1)

        # if labels: single-target term; else: sum over all targets with q(I|x,x')
        if ("i" in batch) and use_labels_if_available:
            log_pep = self.s_funcs.log_p_eprime_given_e_I(ep_proj, e, I).view(-1)
            # KL terms for encoder q(e|x), q(e'|x')  (reparam trick used already)
            kl_e  = -0.5*(1 + logv_e - mu_e**2 - logv_e.exp()).sum(dim=1)
            kl_ep = -0.5*(1 + logv_ep - mu_ep**2 - logv_ep.exp()).sum(dim=1)
            elbo = (log_pI + log_pe + log_pep + log_px + log_pxp) - (kl_e + kl_ep - log_qI)
            return -elbo.mean(), {"qI_acc": (I==logits_I.argmax(-1)).float().mean().item()}
        else:
            # exact marginalization over I for the causal prior & target terms
            logqI_all = F.log_softmax(logits_I, dim=-1)               # [B,d]
            logpI_all = -math.log(d) * torch.ones_like(logqI_all)     # uniform
            # compute ep projected for each i, and its log p(ep|e,i)
            log_pep_all = []
            for i in range(d):
                Ii = torch.full((B,), i, device=x.device, dtype=torch.long)
                ep_i = self.project_pair(e, ep, Ii)
                log_pep_i = self.s_funcs.log_p_eprime_given_e_I(ep_i, e, i)
                log_pep_all.append(log_pep_i)
            log_pep_all = torch.stack(log_pep_all, dim=1)             # [B,d]

            # KL(q(e|x)||p(e))  and same for e'
            kl_e  = -0.5*(1 + logv_e - mu_e**2 - logv_e.exp()).sum(dim=1)
            kl_ep = -0.5*(1 + logv_ep - mu_ep**2 - logv_ep.exp()).sum(dim=1)

            # Sum over I inside the log-expectation using log-sum-exp with q(I|x,x')
            # E_qI[ log p(I)+log p(ep|e,I) - log qI ]
            log_term = torch.logsumexp(logpI_all + log_pep_all + logqI_all - logqI_all, dim=1)
            elbo = (log_term + log_pe + log_px + log_pxp) - (kl_e + kl_ep)
            return -elbo.mean(), {}
