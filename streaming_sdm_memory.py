"""
Streaming real-dataset memory for SDM-cVSG guidance.

StreamingRealDatasetMemory exposes the same .query(e, topk) interface as
_RealDatasetMemory, so the diffusion pipeline can accept either without changes.

Memory layout
-------------
  permanent  : reservoir-sampled embeddings from previous committed batches
  current    : temporary embeddings from the active real mini-batch
  hard       : real examples closest to recently generated images

Query order for M_query^k:
    M_perm^k  ∪  M_hard^k  ∪  E_k

Each part is queried independently (local top-K), then candidates are merged
and the global top-K is selected.  This avoids concatenating huge tensors on
every guided denoising step.
"""

import random
from typing import List, Optional, Tuple

import torch
import torch.nn.functional as F


# ------------------------------------------------------------------ #
#  Standalone helpers                                                  #
# ------------------------------------------------------------------ #

def l2_normalize(x: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    return x / (x.norm(dim=-1, keepdim=True) + eps)


def select_topk_from_candidates(
    e: torch.Tensor,
    candidates: torch.Tensor,
    topk: int,
) -> torch.Tensor:
    """Merge local candidate sets and select global top-K.

    Args:
        e:          [B, D] normalized query embeddings.
        candidates: [B, K_total, D] pre-gathered candidates.
        topk:       number of final neighbors to keep.

    Returns:
        [B, K, D] where K = min(topk, K_total).
    """
    sims = torch.bmm(candidates, e.unsqueeze(-1)).squeeze(-1)   # [B, K_total]
    k    = min(topk, candidates.shape[1])
    idx  = sims.topk(k, dim=-1).indices                          # [B, K]
    idx_exp = idx.unsqueeze(-1).expand(-1, -1, candidates.shape[-1])
    return candidates.gather(dim=1, index=idx_exp).detach()      # [B, K, D]


def max_similarity(e: torch.Tensor, neighbors: torch.Tensor) -> torch.Tensor:
    """Raw top-1 cosine similarity.

    Args:
        e:         [B, D]
        neighbors: [B, K, D]  (sorted descending — index 0 is nearest)

    Returns:
        [B]
    """
    return (e * neighbors[:, 0, :]).sum(dim=-1)


def duplicate_avoidance_reward(
    e: torch.Tensor,
    real_neighbors: torch.Tensor,
    delta: float,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """r_D = -relu(max_sim(e, N_D) - delta)^2. Only fires when sim > delta.

    Returns:
        reward [B], similarity [B]
    """
    s = max_similarity(e, real_neighbors)
    return -(F.relu(s - delta) ** 2), s


def duplicate_avoidance_reward_constant(
    e: torch.Tensor,
    real_neighbors: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """r_D = -max_sim(e, N_D). Always fires — no relu, no delta threshold.

    Use this when delta_D calibration is unavailable or the memory is too
    small to reliably exceed the threshold.

    Returns:
        reward [B], similarity [B]
    """
    s = max_similarity(e, real_neighbors)
    return -s, s


def calibrate_delta_D(
    memory_features: torch.Tensor,
    quantile: float = 0.95,
) -> float:
    """Compute delta_D as the p{quantile} of within-memory nearest-neighbour
    cosine similarities.

    Args:
        memory_features: [N, D] L2-normalised embeddings (CPU tensor).
        quantile:        default 0.95 (same as offline calibration).

    Returns:
        Scalar float suitable for use as delta_D.
    """
    feats = l2_normalize(memory_features.float().cpu())
    sims  = feats @ feats.T                      # [N, N]
    sims.fill_diagonal_(-2.0)                    # exclude self-similarity
    nn_sims = sims.max(dim=-1).values            # [N]
    return float(nn_sims.quantile(quantile).item())


def generated_diversity_reward_smoothmax(
    e: torch.Tensor,
    gen_neighbors: torch.Tensor,
    tau: float = 0.1,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """r_G = -smooth_max_sim(e, N_G, tau) using logsumexp.

    Smoothmax avoids the mode-collapse that raw top-1 causes (all images
    converge to a single antipodal direction).

    Returns:
        reward [B], smooth-max similarity [B]
    """
    sims = torch.bmm(gen_neighbors, e.unsqueeze(-1)).squeeze(-1)  # [B, K]
    s    = tau * torch.logsumexp(sims / tau, dim=-1)              # [B]
    return -s, s


# ------------------------------------------------------------------ #
#  StreamingRealDatasetMemory                                          #
# ------------------------------------------------------------------ #

class StreamingRealDatasetMemory:
    """Streaming real-dataset memory with three stores:

    1. permanent  — reservoir-sampled from all previous committed batches.
    2. current    — temporary embeddings from the active real mini-batch B_k.
    3. hard       — real examples nearest to recently generated images.

    Usage pattern::

        mem = StreamingRealDatasetMemory()

        for real_batch in dataloader:
            features = encode(real_batch)
            mem.start_batch(features)            # make current batch queryable

            for prompt in prompts_for_batch:
                image, ..., gen_mem, _ = pipe(
                    ...,
                    real_memory=mem,
                    generated_memory=gen_mem,
                )
                save(image)

            recent = gen_mem.get_recent_features(n=32)
            mem.commit_batch(recent_generated_features=recent)  # update perm + hard
    """

    def __init__(
        self,
        capacity: int = 4096,
        hard_capacity: int = 1024,
        current_batch_capacity: Optional[int] = None,
        seed: int = 0,
        device_cache: bool = True,
    ):
        self.capacity               = capacity
        self.hard_capacity          = hard_capacity
        self.current_batch_capacity = current_batch_capacity  # None = unlimited
        self.seed                   = seed
        self.seen_count             = 0
        self._use_device_cache      = device_cache

        self.memory_features_cpu:        Optional[torch.Tensor] = None
        self.memory_paths:               List = []

        self.current_batch_features_cpu: Optional[torch.Tensor] = None
        self.current_batch_paths:        List = []

        self.hard_features_cpu:          Optional[torch.Tensor] = None
        self.hard_paths:                 List = []

        self._gpu_cache: dict = {}

        random.seed(seed)

    # ---------------------------------------------------------------- #
    #  Size properties                                                   #
    # ---------------------------------------------------------------- #

    @property
    def permanent_size(self) -> int:
        return 0 if self.memory_features_cpu is None else self.memory_features_cpu.shape[0]

    @property
    def current_batch_size(self) -> int:
        return 0 if self.current_batch_features_cpu is None else self.current_batch_features_cpu.shape[0]

    @property
    def hard_size(self) -> int:
        return 0 if self.hard_features_cpu is None else self.hard_features_cpu.shape[0]

    # ---------------------------------------------------------------- #
    #  Batch lifecycle                                                   #
    # ---------------------------------------------------------------- #

    def start_batch(
        self,
        features: torch.Tensor,
        paths: Optional[List] = None,
    ) -> None:
        """Store normalized current mini-batch as temporary memory.

        Must be called before generating images for this batch.
        Does NOT add features to permanent memory yet.
        """
        feats = l2_normalize(features.detach().float().cpu())

        if self.current_batch_capacity is not None:
            feats = feats[: self.current_batch_capacity]

        self.current_batch_features_cpu = feats
        self.current_batch_paths        = (paths or [])[:feats.shape[0]]
        self.clear_gpu_cache()

    def commit_batch(
        self,
        recent_generated_features: Optional[torch.Tensor] = None,
    ) -> None:
        """Finalize current batch after generation:

        1. Update hard memory using current batch and recent generated features.
        2. Reservoir-sample current batch into permanent memory.
        3. Clear current batch.
        """
        if self.current_batch_features_cpu is None:
            return

        if recent_generated_features is not None and recent_generated_features.numel() > 0:
            self._update_hard_memory(
                self.current_batch_features_cpu,
                recent_generated_features,
            )

        self._reservoir_update(
            self.current_batch_features_cpu,
            self.current_batch_paths,
        )

        self.clear_current_batch()

    def clear_current_batch(self) -> None:
        self.current_batch_features_cpu = None
        self.current_batch_paths        = []
        self.clear_gpu_cache()

    def clear_gpu_cache(self) -> None:
        self._gpu_cache.clear()

    # ---------------------------------------------------------------- #
    #  Query                                                             #
    # ---------------------------------------------------------------- #

    def query(
        self,
        e: torch.Tensor,
        topk: int,
        include_current_batch: bool = True,
        include_hard:          bool = True,
        include_permanent:     bool = True,
    ) -> Optional[torch.Tensor]:
        """Return top-K neighbors from the union of requested memory parts.

        Args:
            e:                    [B, D] normalized query (any device).
            topk:                 number of neighbors to return.
            include_current_batch: include temporary current-batch memory.
            include_hard:          include hard-negative memory.
            include_permanent:     include reservoir-sampled permanent memory.

        Returns:
            [B, K, D] on same device as e, or None if all stores are empty.
        """
        local_candidates = []

        if include_permanent and self.memory_features_cpu is not None:
            cand = self._query_tensor(e, self.memory_features_cpu, topk, "permanent")
            if cand is not None:
                local_candidates.append(cand)

        if include_hard and self.hard_features_cpu is not None:
            cand = self._query_tensor(e, self.hard_features_cpu, topk, "hard")
            if cand is not None:
                local_candidates.append(cand)

        if include_current_batch and self.current_batch_features_cpu is not None:
            cand = self._query_tensor(e, self.current_batch_features_cpu, topk, "current")
            if cand is not None:
                local_candidates.append(cand)

        if not local_candidates:
            return None

        candidates = torch.cat(local_candidates, dim=1)          # [B, K_total, D]
        return select_topk_from_candidates(e, candidates, topk)  # [B, K, D]

    def query_debug_parts(
        self,
        e: torch.Tensor,
        topk: int,
    ) -> dict:
        """Query each part separately and return per-part max similarities.

        Used for detailed debug logging.  Returns a dict with keys:
            neighbors, sim_permanent, sim_current, sim_hard
        """
        result: dict = {
            "neighbors":     None,
            "sim_permanent": None,
            "sim_current":   None,
            "sim_hard":      None,
        }

        def _max_sim_from_tensor(tensor_cpu, name):
            cand = self._query_tensor(e, tensor_cpu, topk, name)
            if cand is None:
                return None, None
            s = (e.detach() * cand[:, 0, :]).sum(dim=-1).mean().item()
            return cand, s

        cand_perm, sim_perm  = _max_sim_from_tensor(self.memory_features_cpu,        "permanent")
        cand_hard, sim_hard  = _max_sim_from_tensor(self.hard_features_cpu,           "hard")
        cand_curr, sim_curr  = _max_sim_from_tensor(self.current_batch_features_cpu,  "current")

        result["sim_permanent"] = sim_perm
        result["sim_current"]   = sim_curr
        result["sim_hard"]      = sim_hard

        local_candidates = [c for c in [cand_perm, cand_hard, cand_curr] if c is not None]
        if local_candidates:
            candidates = torch.cat(local_candidates, dim=1)
            result["neighbors"] = select_topk_from_candidates(e, candidates, topk)

        return result

    # ---------------------------------------------------------------- #
    #  Helpers                                                           #
    # ---------------------------------------------------------------- #

    def get_recent_or_all_features(self) -> Optional[torch.Tensor]:
        """Return current batch features if available, otherwise permanent memory."""
        if self.current_batch_features_cpu is not None:
            return self.current_batch_features_cpu
        return self.memory_features_cpu

    def _get_cached(
        self,
        name: str,
        tensor_cpu: torch.Tensor,
        device: torch.device,
    ) -> torch.Tensor:
        key = (name, str(device))
        if key not in self._gpu_cache:
            self._gpu_cache[key] = tensor_cpu.to(device)
        return self._gpu_cache[key]

    def _query_tensor(
        self,
        e: torch.Tensor,
        tensor_cpu: torch.Tensor,
        topk: int,
        name: str = "memory",
    ) -> Optional[torch.Tensor]:
        """Query a single CPU tensor, using GPU device cache.

        Returns [B, K, D] on e.device, or None if tensor is empty.
        """
        if tensor_cpu is None or tensor_cpu.numel() == 0:
            return None

        if self._use_device_cache:
            mem = self._get_cached(name, tensor_cpu, e.device)
        else:
            mem = tensor_cpu.to(e.device)

        k    = min(topk, mem.shape[0])
        sims = e @ mem.T                     # [B, N]
        idx  = sims.topk(k, dim=-1).indices  # [B, K]
        return mem[idx].detach()             # [B, K, D]

    def _reservoir_update(
        self,
        batch_features: torch.Tensor,
        batch_paths:    Optional[List] = None,
    ) -> None:
        """Reservoir sampling: maintain up to `capacity` embeddings."""
        feats = l2_normalize(batch_features.detach().float().cpu())

        for i in range(feats.shape[0]):
            f    = feats[i]
            path = batch_paths[i] if batch_paths and i < len(batch_paths) else None
            self.seen_count += 1

            if self.memory_features_cpu is None:
                self.memory_features_cpu = f.unsqueeze(0)
                self.memory_paths        = [path]
                continue

            if self.memory_features_cpu.shape[0] < self.capacity:
                self.memory_features_cpu = torch.cat(
                    [self.memory_features_cpu, f.unsqueeze(0)], dim=0
                )
                self.memory_paths.append(path)
            else:
                j = random.randint(0, self.seen_count - 1)
                if j < self.capacity:
                    self.memory_features_cpu[j] = f
                    self.memory_paths[j]        = path

        self.clear_gpu_cache()

    def _update_hard_memory(
        self,
        current_batch_features:    torch.Tensor,
        recent_generated_features: torch.Tensor,
    ) -> None:
        """Store current-batch examples closest to recent generated images."""
        real = l2_normalize(current_batch_features.detach().float().cpu())
        gen  = l2_normalize(recent_generated_features.detach().float().cpu())

        sims       = real @ gen.T                        # [R, G]
        hard_score = sims.max(dim=1).values              # [R]

        L    = min(self.hard_capacity, real.shape[0])
        idx  = hard_score.topk(L).indices
        hard = real[idx]

        if self.hard_features_cpu is None:
            self.hard_features_cpu = hard
        else:
            self.hard_features_cpu = torch.cat([self.hard_features_cpu, hard], dim=0)

        # Trim to hard_capacity, keeping those most similar to generated images.
        if self.hard_features_cpu.shape[0] > self.hard_capacity:
            all_sims  = self.hard_features_cpu @ gen.T  # [H, G]
            all_score = all_sims.max(dim=1).values      # [H]
            keep      = all_score.topk(self.hard_capacity).indices
            self.hard_features_cpu = self.hard_features_cpu[keep]

        self.clear_gpu_cache()

    # ---------------------------------------------------------------- #
    #  Persistence                                                       #
    # ---------------------------------------------------------------- #

    def save(self, path: str) -> None:
        torch.save(
            {
                "memory_features":        self.memory_features_cpu,
                "memory_paths":           self.memory_paths,
                "hard_features":          self.hard_features_cpu,
                "hard_paths":             self.hard_paths,
                "seen_count":             self.seen_count,
                "capacity":               self.capacity,
                "hard_capacity":          self.hard_capacity,
            },
            path,
        )

    @classmethod
    def load(cls, path: str, **kwargs) -> "StreamingRealDatasetMemory":
        data = torch.load(path, map_location="cpu", weights_only=False)
        mem  = cls(
            capacity=data.get("capacity", 4096),
            hard_capacity=data.get("hard_capacity", 1024),
            **kwargs,
        )
        mem.memory_features_cpu = data.get("memory_features")
        mem.memory_paths        = data.get("memory_paths", [])
        mem.hard_features_cpu   = data.get("hard_features")
        mem.hard_paths          = data.get("hard_paths", [])
        mem.seen_count          = data.get("seen_count", 0)
        return mem
