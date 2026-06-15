"""
Unit tests for sdm_memory.py  —  no diffusion model required.
Run with:  python -m pytest tests/test_sdm_memory.py -v
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pytest
import torch
import math

from sdm_memory import (
    l2_normalize,
    smooth_max_similarity,
    duplicate_avoidance_reward,
    generated_diversity_reward,
    RealDatasetMemory,
    GeneratedMemory,
)


# ------------------------------------------------------------------ #
#  helpers                                                             #
# ------------------------------------------------------------------ #

def rand_unit(B: int, D: int = 512) -> torch.Tensor:
    x = torch.randn(B, D)
    return l2_normalize(x)


# ------------------------------------------------------------------ #
#  l2_normalize                                                        #
# ------------------------------------------------------------------ #

def test_l2_normalize_unit_norms():
    x = torch.randn(8, 512)
    nx = l2_normalize(x)
    norms = nx.norm(dim=-1)
    assert torch.allclose(norms, torch.ones(8), atol=1e-5), f"norms not 1: {norms}"


def test_l2_normalize_zero_vector():
    x = torch.zeros(1, 512)
    nx = l2_normalize(x)
    assert torch.isfinite(nx).all()


# ------------------------------------------------------------------ #
#  duplicate_avoidance_reward                                          #
# ------------------------------------------------------------------ #

def test_dup_avoidance_penalizes_near_duplicates():
    D = 512
    # e identical to a real memory vector
    real_vec   = rand_unit(1, D)                   # [1, D]
    real_nbrs  = real_vec.unsqueeze(0)             # [1, 1, D]  (topk=1)

    e_dup  = real_vec.clone()                      # similarity ≈ 1.0 → high penalty
    e_orth = l2_normalize(torch.randn(1, D))       # random → low / zero penalty

    # penalty should be more negative (lower) for the duplicate
    r_dup  = duplicate_avoidance_reward(e_dup,  real_nbrs, delta=0.85, tau=0.05)
    r_orth = duplicate_avoidance_reward(e_orth, real_nbrs, delta=0.85, tau=0.05)

    assert r_dup.item() < r_orth.item(), (
        f"Expected r_dup ({r_dup.item():.4f}) < r_orth ({r_orth.item():.4f})"
    )


def test_dup_avoidance_no_penalty_below_delta():
    D = 512
    # e very different from real memory
    real_nbrs = rand_unit(1, D).unsqueeze(0)  # [1, 1, D]
    e = l2_normalize(-rand_unit(1, D))        # roughly opposite direction
    r = duplicate_avoidance_reward(e, real_nbrs, delta=0.85, tau=0.05)
    assert r.item() <= 0.0
    # below threshold → reward should be exactly 0
    assert abs(r.item()) < 0.1, f"Expected near-zero reward for dissimilar e, got {r.item()}"


# ------------------------------------------------------------------ #
#  generated_diversity_reward                                          #
# ------------------------------------------------------------------ #

def test_gen_diversity_lower_when_similar():
    D = 512
    gen_vec  = rand_unit(1, D)
    gen_nbrs = gen_vec.unsqueeze(0)  # [1, 1, D]

    e_same = gen_vec.clone()
    e_diff = l2_normalize(torch.randn(1, D))

    r_same = generated_diversity_reward(e_same, gen_nbrs, tau=0.05)
    r_diff = generated_diversity_reward(e_diff, gen_nbrs, tau=0.05)

    assert r_same.item() < r_diff.item(), (
        f"Expected r_same ({r_same.item():.4f}) < r_diff ({r_diff.item():.4f})"
    )


# ------------------------------------------------------------------ #
#  RealDatasetMemory                                                   #
# ------------------------------------------------------------------ #

def test_real_memory_query_shape():
    N, D, B, K = 64, 512, 3, 5
    features = rand_unit(N, D)
    mem = RealDatasetMemory(features)
    e   = rand_unit(B, D)
    nbrs = mem.query(e, topk=K)
    assert nbrs.shape == (B, K, D), f"Expected [{B},{K},{D}], got {tuple(nbrs.shape)}"


def test_real_memory_topk_clamp():
    N, D = 4, 512
    mem = RealDatasetMemory(rand_unit(N, D))
    e   = rand_unit(1, D)
    nbrs = mem.query(e, topk=100)   # topk > N
    assert nbrs.shape[1] == N


def test_real_memory_load_save(tmp_path):
    N, D = 32, 512
    features = rand_unit(N, D)
    paths = [f"img_{i}.jpg" for i in range(N)]
    pt_path = str(tmp_path / "memory.pt")
    import torch
    torch.save({
        "memory_features": features,
        "eval_features":   features,
        "memory_paths":    paths,
        "eval_paths":      paths,
        "feature_model":   "test",
        "delta_D":         0.85,
        "metadata":        {},
    }, pt_path)
    mem = RealDatasetMemory.load(pt_path)
    assert mem.n == N
    nbrs = mem.query(rand_unit(1, D), topk=4)
    assert nbrs.shape == (1, 4, D)


# ------------------------------------------------------------------ #
#  GeneratedMemory                                                     #
# ------------------------------------------------------------------ #

def test_generated_memory_empty_returns_none():
    mem = GeneratedMemory(max_size=16)
    assert len(mem) == 0
    result = mem.query(rand_unit(1), topk=4)
    assert result is None


def test_generated_memory_add_and_query():
    mem = GeneratedMemory(max_size=100)
    mem.add(rand_unit(10))
    assert len(mem) == 10
    nbrs = mem.query(rand_unit(2), topk=4)
    assert nbrs is not None
    assert nbrs.shape == (2, 4, 512)


def test_generated_memory_fifo():
    mem = GeneratedMemory(max_size=5)
    for _ in range(8):
        mem.add(rand_unit(1))
    assert len(mem) == 5


# ------------------------------------------------------------------ #
#  Autograd: reward must have finite nonzero gradient w.r.t. e        #
# ------------------------------------------------------------------ #

def test_reward_gradient_flows():
    D = 512
    # e must be close to real_nbrs so relu(smooth_max - delta) > 0 → gradient flows
    real_vec  = rand_unit(1, D)
    real_nbrs = real_vec.unsqueeze(0).detach()  # [1,1,D]

    e = real_vec.clone().requires_grad_(True)   # similarity ≈ 1.0 >> delta=0.5
    r = duplicate_avoidance_reward(e, real_nbrs, delta=0.5, tau=0.05)
    r.mean().backward()
    assert e.grad is not None
    assert torch.isfinite(e.grad).all()
    assert e.grad.norm() > 0, "Expected nonzero gradient"


def test_gen_reward_gradient_flows():
    D = 512
    gen_nbrs = rand_unit(1, D).unsqueeze(0).detach()

    e = rand_unit(1, D).requires_grad_(True)
    r = generated_diversity_reward(e, gen_nbrs, tau=0.05)
    r.mean().backward()
    assert e.grad is not None
    assert torch.isfinite(e.grad).all()
    assert e.grad.norm() > 0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
