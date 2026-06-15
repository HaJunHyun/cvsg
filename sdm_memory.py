"""
SDM-cVSG memory bank and reward utilities.
"""

import torch
import torch.nn.functional as F
from typing import Optional, List


def l2_normalize(x: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    return x / (x.norm(dim=-1, keepdim=True) + eps)


def smooth_max_similarity(e: torch.Tensor, neighbors: torch.Tensor, tau: float = 0.05) -> torch.Tensor:
    """
    e: [B, D], neighbors: [B, K, D]  -> [B]
    tau * logsumexp((e @ neighbors.T) / tau)
    """
    # sims: [B, K]
    sims = torch.bmm(neighbors, e.unsqueeze(-1)).squeeze(-1)
    return tau * torch.logsumexp(sims / tau, dim=-1)


def duplicate_avoidance_reward(
    e: torch.Tensor, real_neighbors: torch.Tensor, delta: float = 0.85, tau: float = 0.05
) -> torch.Tensor:
    """r_D = -relu(smooth_max(e, N_D, tau) - delta)^2.  e: [B,D], returns [B]."""
    s = smooth_max_similarity(e, real_neighbors, tau)
    return -(F.relu(s - delta) ** 2)


def generated_diversity_reward(
    e: torch.Tensor, gen_neighbors: torch.Tensor, tau: float = 0.05
) -> torch.Tensor:
    """r_G = -smooth_max(e, N_G, tau).  e: [B,D], returns [B]."""
    return -smooth_max_similarity(e, gen_neighbors, tau)


def vendi_score_from_features(features: torch.Tensor, eps: float = 1e-8) -> float:
    """Vendi score from a matrix of L2-normalized features. O(n^3) — subsample before calling for n > 512."""
    n = features.shape[0]
    K = (features.float() @ features.float().T) / n
    try:
        eigvals = torch.linalg.eigvalsh(K)
    except Exception:
        eigvals = torch.linalg.eigvals(K).real
    eigvals = eigvals.clamp(min=0)
    total = eigvals.sum()
    if total < eps:
        return 1.0
    eigvals = eigvals / total
    mask = eigvals > eps
    entropy = -(eigvals[mask] * torch.log(eigvals[mask])).sum()
    return torch.exp(entropy).item()


def pairwise_cosine_stats(features: torch.Tensor) -> dict:
    """Upper-triangle pairwise cosine similarities: mean and p95."""
    n = features.shape[0]
    sims = features.float() @ features.float().T
    idx = torch.triu_indices(n, n, offset=1)
    upper = sims[idx[0], idx[1]]
    return {
        "mean": upper.mean().item(),
        "p95": upper.quantile(0.95).item(),
    }


class RealDatasetMemory:
    """Compressed real-image embedding memory for duplicate-avoidance guidance."""

    def __init__(self, features: torch.Tensor, paths: Optional[List[str]] = None):
        self.features = l2_normalize(features.float().cpu())
        self.paths = paths or []
        self.n = self.features.shape[0]

    @classmethod
    def load(cls, path: str) -> "RealDatasetMemory":
        data = torch.load(path, map_location="cpu", weights_only=False)
        return cls(features=data["memory_features"], paths=data.get("memory_paths", []))

    def query(self, e: torch.Tensor, topk: int) -> torch.Tensor:
        """
        e: [B, D] normalized, any device.
        Returns [B, K, D] on same device as e, detached.
        """
        k = min(topk, self.n)
        mem = self.features.to(e.device)
        sims = e @ mem.T                    # [B, N]
        idx = sims.topk(k, dim=-1).indices  # [B, K]
        return mem[idx].detach()            # [B, K, D]


class GeneratedMemory:
    """FIFO queue of generated image embeddings, accumulated across calls."""

    def __init__(self, max_size: int = 1024):
        self.max_size = max_size
        self._features: List[torch.Tensor] = []

    def add(self, features: torch.Tensor, metadata=None):
        """features: [B, D] float32 normalized (on any device)."""
        for f in features.float().detach().cpu():
            if len(self._features) >= self.max_size:
                self._features.pop(0)
            self._features.append(f)

    def __len__(self) -> int:
        return len(self._features)

    def query(self, e: torch.Tensor, topk: int) -> Optional[torch.Tensor]:
        """
        e: [B, D], any device.
        Returns [B, K, D] on same device or None if empty.
        """
        if not self._features:
            return None
        mem = torch.stack(self._features, dim=0).to(e.device)  # [N, D]
        k = min(topk, mem.shape[0])
        sims = e @ mem.T                    # [B, N]
        idx = sims.topk(k, dim=-1).indices  # [B, K]
        return mem[idx].detach()            # [B, K, D]
