"""Supply And Demand Loss, arXiv:2611.21596 eqs. 2-10, with a variance/covariance demand."""
import math
import torch
from torch.nn import functional as F

EPS = 1e-6


def moment(x):
    xc = x - x.mean(0)
    return xc, xc.T @ xc / len(x)


def excitation(x, cov, gamma):
    n, d = x.shape
    m = min(d, n-1)
    e = x.square().mean().clamp_min(EPS)
    eye = torch.eye(d, device=x.device, dtype=x.dtype)
    return (torch.logdet(eye + gamma * cov / e) / (m * math.log1p(gamma*d/m))).clamp(0, 1)


def whiten(cov, rho):
    d = cov.size(0)
    ridge = rho * cov.diagonal().mean().clamp_min(EPS)
    return torch.linalg.cholesky(cov + ridge * torch.eye(d, device=cov.device, dtype=cov.dtype))


def sadl(h, z, gamma=10., rho=.01):
    if len(h) != len(z) or len(h) < 2:
        raise ValueError("SADL needs matching non-singleton batches")
    # Double precision for these small matrices, including near rank-deficient probes.
    h, z = h.double(), z.double()
    hc, ch = moment(h)
    zc, cz = moment(z)
    scale = .5
    off = cz - torch.diag(cz.diagonal())
    demand_loss = (scale - (cz.diagonal() + EPS).sqrt()).square().mean()
    demand_loss = demand_loss + .03 * off.square().sum() / z.size(1) + .2*z.mean(0).square().mean()
    zero_loss = (scale - math.sqrt(EPS))**2
    reg = (1 - demand_loss.detach() / zero_loss).clamp(0, 1)
    z, zc, cz = z.detach(), zc.detach(), cz.detach()
    q_exc = excitation(z, cz, gamma)
    q = (q_exc * reg).sqrt()
    k_exc = excitation(h, ch, gamma)
    # L_H^{-1} C_HZ L_Z^{-T} has the same singular values as symmetric whitening.
    tmp = torch.linalg.solve_triangular(whiten(ch, rho), hc.T @ zc / len(h), upper=False)
    k = torch.linalg.solve_triangular(whiten(cz, rho), tmp.T, upper=False)
    m = min(len(h)-1, h.size(1), z.size(1))
    eye = torch.eye(z.size(1), device=z.device, dtype=z.dtype)
    k_tr = (torch.logdet(eye + gamma * (k @ k.T)) / (m * math.log1p(gamma))).clamp(0, 1)
    supply = torch.minimum(k_exc, k_tr)
    penalty = F.relu((q+EPS).log() - (supply+EPS).log()).square()
    stats = dict(supply=supply.detach(), demand=q, k_exc=k_exc.detach(),
                 k_tr=k_tr.detach(), q_reg=reg, q_exc=q_exc, deficit=(q-supply.detach()).relu())
    return demand_loss.float(), penalty.float(), stats


def geometry(x):
    x = x.detach().double()
    _, c = moment(x)
    lam = torch.linalg.eigvalsh(c).clamp_min(0)
    p = lam / lam.sum().clamp_min(1e-30)
    rank = (-torch.special.xlogy(p, p).sum()).exp() if lam.sum() else 0
    return dict(effective_rank=float(rank), variance=c.diagonal().mean().item(),
                variation_fraction=float(c.trace() / x.square().sum().clamp_min(1e-30) * len(x)))
