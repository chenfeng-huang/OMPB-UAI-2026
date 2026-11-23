from __future__ import annotations

import torch


def estimate_tau_from_samples(
    preds: torch.Tensor,
    quantile: float = 0.5,
    min_tau: float = 1e-6,
) -> float:
    """
    Estimate a horizon-aware tau from sampled forecasts.

    We compute pairwise mean-squared distances across forecast dimensions and
    set tau = sqrt(quantile(distance)). This keeps disagreement away from
    immediate saturation across different pred_lens / channel counts.
    """
    k = int(preds.shape[0])
    if k < 2:
        return float(min_tau)
    diffs = preds[:, None, :, :] - preds[None, :, :, :]
    reduce_dims = tuple(range(3, diffs.dim()))
    msd = torch.mean(diffs**2, dim=reduce_dims)  # [K, K, B]
    tri = torch.triu(torch.ones(k, k, device=preds.device, dtype=torch.bool), diagonal=1)
    vals = msd[tri]  # [num_pairs, B]
    if vals.numel() == 0:
        return float(min_tau)
    q = max(0.0, min(1.0, float(quantile)))
    qval = torch.quantile(vals.reshape(-1), q).detach()
    tau = torch.sqrt(torch.clamp(qval, min=float(min_tau) ** 2))
    return float(tau.cpu().item())


def mean_pairwise_disagreement(
    preds: torch.Tensor,
    tau: float,
    normalize: bool = True,
) -> torch.Tensor:
    # preds: [K, batch, pred_len] or [K, batch, pred_len, C]
    # normalize=True: use mean squared distance over forecast elements
    # (pred_len and optional channels) so disagreement scale is horizon-agnostic.
    k = preds.shape[0]
    if k < 2:
        return torch.tensor(0.0, device=preds.device)
    diffs = preds[:, None, :, :] - preds[None, :, :, :]
    # Reduce over forecast dimensions (pred_len and optional channels)
    reduce_dims = tuple(range(3, diffs.dim()))
    sq = diffs**2
    tau2 = float(tau) ** 2
    if normalize:
        dist2 = torch.mean(sq, dim=reduce_dims) / tau2
    else:
        dist2 = torch.sum(sq, dim=reduce_dims) / tau2
    score = torch.clamp(dist2, max=1.0)
    mask = torch.triu(torch.ones(k, k, device=preds.device, dtype=score.dtype), diagonal=1)
    pairwise = score * mask[:, :, None]
    num_pairs = k * (k - 1) / 2.0
    return pairwise.sum() / (num_pairs * preds.shape[1])
