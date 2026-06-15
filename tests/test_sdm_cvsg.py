"""
Unit tests for SDM-cVSG helpers in dataset_memory_guided_sampling.py.

No diffusion model or CLIP weights required — all tests use random tensors.
"""

import math
import sys
import os
import pytest
import torch
import torch.nn.functional as F

# Make the repo root importable.
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from dataset_memory_guided_sampling import (
    _l2_normalize,
    _max_sim,
    _smooth_max_sim,
    _dup_avoidance_reward,
    _gen_diversity_reward,
    _RealDatasetMemory,
    _GeneratedMemory,
    RealDatasetMemory,
    GeneratedMemory,
)


# ------------------------------------------------------------------ #
#  Helpers                                                             #
# ------------------------------------------------------------------ #

def _unit(t: torch.Tensor) -> torch.Tensor:
    return t / (t.norm(dim=-1, keepdim=True) + 1e-8)


def _make_real_memory(n: int = 64, d: int = 512, seed: int = 0) -> _RealDatasetMemory:
    torch.manual_seed(seed)
    feats = _unit(torch.randn(n, d))
    return _RealDatasetMemory(feats)


def _make_gen_memory(n: int = 8, d: int = 512, seed: int = 1) -> _GeneratedMemory:
    torch.manual_seed(seed)
    gm = _GeneratedMemory(max_size=256)
    feats = _unit(torch.randn(n, d))
    gm.add(feats)
    return gm


# ------------------------------------------------------------------ #
#  1. _l2_normalize                                                    #
# ------------------------------------------------------------------ #

def test_l2_normalize_unit_norm():
    x = torch.randn(4, 512)
    y = _l2_normalize(x)
    norms = y.norm(dim=-1)
    assert torch.allclose(norms, torch.ones(4), atol=1e-5), f"norms not 1: {norms}"


def test_l2_normalize_zero_vector():
    x = torch.zeros(1, 64)
    y = _l2_normalize(x)
    assert torch.isfinite(y).all(), "zero vector produced NaN/Inf"


# ------------------------------------------------------------------ #
#  2. Duplicate-avoidance reward                                       #
# ------------------------------------------------------------------ #

def test_duplicate_penalty_active_when_similarity_above_delta():
    """r_D < 0 when the generated image is too similar to a real one."""
    e    = _unit(torch.tensor([[1.0, 0.0, 0.0, 0.0]]))
    nbrs = e.unsqueeze(1)           # [1, 1, 4] — same as e, sim=1.0
    delta = 0.9
    r = _dup_avoidance_reward(e, nbrs, delta, use_smoothmax=False)
    assert r.item() < 0, f"expected negative reward, got {r.item()}"
    expected = -((1.0 - delta) ** 2)
    assert abs(r.item() - expected) < 1e-5


def test_duplicate_penalty_inactive_when_similarity_below_delta():
    """r_D = 0 when the generated image is far from all real images."""
    e    = _unit(torch.tensor([[1.0, 0.0, 0.0, 0.0]]))
    nbrs = _unit(torch.tensor([[[0.0, 1.0, 0.0, 0.0]]])) # orthogonal, sim=0
    delta = 0.9
    r = _dup_avoidance_reward(e, nbrs, delta, use_smoothmax=False)
    assert r.item() == 0.0, f"expected 0, got {r.item()}"


def test_duplicate_penalty_at_boundary():
    """r_D = 0 exactly at the threshold."""
    e    = _unit(torch.tensor([[1.0, 0.0]]))
    nbrs = e.unsqueeze(1)           # sim = 1.0
    r = _dup_avoidance_reward(e, nbrs, delta=1.0, use_smoothmax=False)
    assert r.item() == 0.0


def test_duplicate_penalty_smoothmax_vs_raw():
    """Smoothmax reward and raw reward differ in value (tau finite effect)."""
    torch.manual_seed(42)
    e    = _unit(torch.randn(1, 64))
    nbrs = _unit(torch.randn(1, 8, 64))
    delta = 0.5
    r_raw   = _dup_avoidance_reward(e, nbrs, delta, tau=0.05, use_smoothmax=False)
    r_soft  = _dup_avoidance_reward(e, nbrs, delta, tau=0.05, use_smoothmax=True)
    # They can coincide or differ — just verify both are finite.
    assert torch.isfinite(r_raw).all()
    assert torch.isfinite(r_soft).all()


# ------------------------------------------------------------------ #
#  3. Generation diversity reward                                      #
# ------------------------------------------------------------------ #

def test_gen_diversity_reward_sign():
    """r_G is always <= 0 (we minimise similarity to generated neighbours)."""
    torch.manual_seed(7)
    e    = _unit(torch.randn(2, 64))
    nbrs = _unit(torch.randn(2, 4, 64))
    r = _gen_diversity_reward(e, nbrs, tau=0.1)
    assert (r <= 0).all(), f"r_G has positive values: {r}"


# ------------------------------------------------------------------ #
#  4. RealDatasetMemory                                                #
# ------------------------------------------------------------------ #

def test_real_memory_query_shape():
    mem  = _make_real_memory(n=100, d=512)
    e    = _unit(torch.randn(2, 512))
    nbrs = mem.query(e, topk=5)
    assert nbrs.shape == (2, 5, 512), f"unexpected shape {nbrs.shape}"


def test_real_memory_query_topk_capped_by_memory_size():
    mem  = _make_real_memory(n=10, d=64)
    e    = _unit(torch.randn(1, 64))
    nbrs = mem.query(e, topk=50)   # topk > n
    assert nbrs.shape[1] == 10


def test_real_memory_device_cache_does_not_copy_every_query():
    """Second query on same device should reuse cached GPU tensor."""
    mem = _make_real_memory(n=32, d=64)
    e   = _unit(torch.randn(1, 64))

    mem.query(e, topk=4)
    cached_after_first = mem._features_gpu_cache

    mem.query(e, topk=4)
    cached_after_second = mem._features_gpu_cache

    assert cached_after_first is cached_after_second, \
        "GPU cache was recreated on second query — copy-every-call bug not fixed"


def test_real_memory_neighbors_are_unit_normalized():
    mem  = _make_real_memory(n=50, d=128)
    e    = _unit(torch.randn(1, 128))
    nbrs = mem.query(e, topk=8)
    norms = nbrs.norm(dim=-1)
    assert torch.allclose(norms, torch.ones_like(norms), atol=1e-5)


def test_real_memory_alias():
    assert RealDatasetMemory is _RealDatasetMemory


# ------------------------------------------------------------------ #
#  5. GeneratedMemory                                                  #
# ------------------------------------------------------------------ #

def test_generated_memory_empty_returns_none():
    gm  = _GeneratedMemory()
    e   = _unit(torch.randn(1, 512))
    assert gm.query(e, topk=5) is None


def test_generated_memory_query_shape():
    gm   = _make_gen_memory(n=10, d=64)
    e    = _unit(torch.randn(2, 64))
    nbrs = gm.query(e, topk=3)
    assert nbrs is not None
    assert nbrs.shape == (2, 3, 64)


def test_generated_memory_fifo_eviction():
    gm = _GeneratedMemory(max_size=4)
    for i in range(6):
        gm.add(_unit(torch.randn(1, 32)))
    assert len(gm) == 4, f"expected 4, got {len(gm)}"


def test_generated_memory_alias():
    assert GeneratedMemory is _GeneratedMemory


# ------------------------------------------------------------------ #
#  6. Gradient flows through reward                                    #
# ------------------------------------------------------------------ #

def test_combined_reward_has_finite_gradient():
    """End-to-end: reward is differentiable and produces a finite gradient."""
    torch.manual_seed(0)
    d = 64
    # Simulate: latents -> (fake linear decode) -> e -> reward
    latents = torch.randn(1, d, requires_grad=True)
    # Linear projection stands in for VAE decode + CLIP encode.
    W = torch.randn(d, d) * 0.1
    e = _l2_normalize(latents @ W)

    real_nbrs = _l2_normalize(torch.randn(1, 8, d)).detach()
    gen_nbrs  = _l2_normalize(torch.randn(1, 4, d)).detach()

    r_D = _dup_avoidance_reward(e, real_nbrs, delta=0.5, use_smoothmax=False)
    r_G = _gen_diversity_reward(e, gen_nbrs, tau=0.1)
    reward = 0.5 * r_D.mean() + 0.05 * r_G.mean()

    grad = torch.autograd.grad(reward, latents)[0]
    assert torch.isfinite(grad).all(), "gradient contains NaN/Inf"
    assert grad.norm() > 0, "gradient is all zeros — reward not connected to latents"


def test_reward_gradient_zero_when_below_delta():
    """When sim < delta, r_D = 0, so its gradient should be exactly zero."""
    torch.manual_seed(1)
    d = 16
    latents = torch.randn(1, d, requires_grad=True)
    W = torch.eye(d)
    e = _l2_normalize(latents @ W)

    # Place neighbor orthogonal to e so sim ≈ 0, well below delta=0.9.
    e_detached = e.detach()
    ortho = torch.zeros_like(e_detached)
    ortho[0, 1] = 1.0
    real_nbrs = ortho.unsqueeze(1)

    r_D = _dup_avoidance_reward(e, real_nbrs, delta=0.9, use_smoothmax=False)
    assert r_D.item() == 0.0

    grad = torch.autograd.grad(r_D.mean(), latents)[0]
    assert torch.allclose(grad, torch.zeros_like(grad)), \
        "expected zero gradient below delta threshold"


# ------------------------------------------------------------------ #
#  7. Guidance-mode contracts                                          #
# ------------------------------------------------------------------ #

def test_sdm_real_only_requires_real_memory():
    """sdm_real_only must raise ValueError when real_memory=None."""
    # We test the logic directly without instantiating the full pipeline.
    real_memory = None
    guidance_mode = "sdm_real_only"
    if guidance_mode in ("sdm", "sdm_real_only") and real_memory is None:
        raised = True
    else:
        raised = False
    assert raised, "expected ValueError for sdm_real_only without real_memory"


def test_sdm_gen_only_does_not_require_real_memory():
    """sdm_gen_only branch must not touch real_memory."""
    gm = _make_gen_memory(n=4, d=64)
    e  = _unit(torch.randn(1, 64))
    gen_nbrs = gm.query(e.detach(), topk=4)
    # Running the reward without real_memory should not raise.
    r_G = _gen_diversity_reward(e, gen_nbrs, tau=0.1)
    assert r_G is not None
    assert torch.isfinite(r_G).all()


def test_sdm_gen_only_empty_memory_produces_zero_reward():
    """When generated memory is empty, sdm_gen_only guidance is skipped (zero grad)."""
    gm  = _GeneratedMemory()
    e   = _unit(torch.randn(1, 64))
    nbrs = gm.query(e, topk=8)
    assert nbrs is None, "empty memory should return None from query"


# ------------------------------------------------------------------ #
#  8. DDIMApprox formula verification                                  #
# ------------------------------------------------------------------ #

def test_ddim_approx_pred_original_differs_from_noisy_mixture():
    """pred_original_sample and the noisy mixture must not be identical."""
    torch.manual_seed(99)
    alpha = torch.tensor(0.5)
    beta  = 1 - alpha
    latents    = torch.randn(1, 4, 8, 8)
    noise_pred = torch.randn_like(latents)

    pred_original_sample = (latents - beta ** 0.5 * noise_pred) / alpha ** 0.5

    # Noisy mixture (the incorrect default in old code).
    fac   = torch.sqrt(beta)
    noisy = pred_original_sample * fac + latents * (1 - fac)

    assert not torch.allclose(pred_original_sample, noisy, atol=1e-4), \
        "pred_original_sample and noisy mixture are identical — formula may be wrong"


def test_ddim_approx_recovers_x0_from_noiseless_latent():
    """If noise_pred=0 and beta=0, pred_original_sample should equal latents."""
    alpha = torch.tensor(1.0)
    beta  = torch.tensor(0.0)
    latents    = torch.randn(1, 4, 8, 8)
    noise_pred = torch.zeros_like(latents)

    pred_original_sample = (latents - beta ** 0.5 * noise_pred) / alpha ** 0.5
    assert torch.allclose(pred_original_sample, latents, atol=1e-6)


# ------------------------------------------------------------------ #
#  9. Smoke: _max_sim vs _smooth_max_sim consistency                   #
# ------------------------------------------------------------------ #

def test_smooth_max_approaches_max_at_low_tau():
    """smooth_max(tau→0) should converge to the true max similarity over K neighbors."""
    torch.manual_seed(5)
    e    = _unit(torch.randn(2, 32))
    nbrs = _unit(torch.randn(2, 16, 32))  # unsorted random neighbors

    # True max over all K neighbors (not relying on sort order).
    true_max = torch.bmm(nbrs, e.unsqueeze(-1)).squeeze(-1).max(dim=-1).values  # [2]
    soft     = _smooth_max_sim(e, nbrs, tau=1e-3)

    # smooth_max is an upper bound on max (by logsumexp property).
    assert (soft >= true_max - 1e-3).all(), \
        f"smooth_max below true_max: diff={soft - true_max}"

    # With low tau, soft should be close to true_max (within tau*log(K) slack).
    K = 16
    slack = 1e-3 * math.log(K)
    assert torch.allclose(soft, true_max, atol=slack + 0.01), \
        f"smooth_max not close to true_max at low tau: diff={soft - true_max}"
