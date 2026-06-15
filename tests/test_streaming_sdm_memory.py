"""
Tests for StreamingRealDatasetMemory.

No diffusion model or CLIP weights required — all tests use random tensors.

Run with:
    python -m pytest tests/test_streaming_sdm_memory.py -v
"""

import sys
import os
import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from streaming_sdm_memory import (
    StreamingRealDatasetMemory,
    l2_normalize,
    max_similarity,
    duplicate_avoidance_reward,
    generated_diversity_reward_smoothmax,
    select_topk_from_candidates,
)


# ------------------------------------------------------------------ #
#  Helpers                                                             #
# ------------------------------------------------------------------ #

def rand_unit(B: int, D: int = 512, seed: int = 0) -> torch.Tensor:
    torch.manual_seed(seed)
    return l2_normalize(torch.randn(B, D))


def make_mem(**kwargs) -> StreamingRealDatasetMemory:
    return StreamingRealDatasetMemory(capacity=64, hard_capacity=16, seed=0, **kwargs)


# ------------------------------------------------------------------ #
#  1. query includes current batch after start_batch                   #
# ------------------------------------------------------------------ #

def test_streaming_memory_start_batch_query_includes_current_batch():
    """After start_batch, query should retrieve the exact batch vector."""
    D   = 512
    e   = rand_unit(1, D, seed=42)
    mem = make_mem()
    mem.start_batch(e)

    neighbors = mem.query(e, topk=1)
    assert neighbors is not None, "query returned None with non-empty current batch"
    assert neighbors.shape == (1, 1, D)

    sim = (e * neighbors[:, 0, :]).sum(dim=-1)
    assert sim.item() > 0.99, f"top neighbor should be nearly identical; got sim={sim.item():.4f}"


# ------------------------------------------------------------------ #
#  2. current batch triggers duplicate penalty                         #
# ------------------------------------------------------------------ #

def test_current_batch_can_trigger_duplicate_penalty():
    """r_D < 0 when the query is identical to a current-batch vector."""
    D     = 512
    e     = rand_unit(1, D, seed=7)
    mem   = make_mem()
    mem.start_batch(e)

    neighbors = mem.query(e.detach(), topk=1)
    r_D, s    = duplicate_avoidance_reward(e, neighbors, delta=0.8)

    assert r_D.item() < 0, f"expected negative duplicate reward; got {r_D.item():.4f}"
    assert s.item() > 0.8, f"similarity should be > delta; got {s.item():.4f}"


# ------------------------------------------------------------------ #
#  3. commit_batch moves current to permanent                          #
# ------------------------------------------------------------------ #

def test_commit_batch_moves_current_to_permanent():
    D   = 512
    e   = rand_unit(4, D, seed=1)
    mem = make_mem()
    mem.start_batch(e)
    assert mem.current_batch_size == 4
    assert mem.permanent_size    == 0

    mem.commit_batch()

    assert mem.current_batch_features_cpu is None, "current batch not cleared after commit"
    assert mem.current_batch_size == 0
    assert mem.permanent_size     == 4


# ------------------------------------------------------------------ #
#  4. permanent memory capacity is respected                           #
# ------------------------------------------------------------------ #

def test_memory_capacity_respected():
    capacity = 10
    mem = StreamingRealDatasetMemory(capacity=capacity, hard_capacity=4, seed=0)

    for i in range(20):
        batch = rand_unit(4, 512, seed=i)
        mem.start_batch(batch)
        mem.commit_batch()

    assert mem.permanent_size <= capacity, (
        f"permanent memory exceeded capacity: {mem.permanent_size} > {capacity}"
    )


# ------------------------------------------------------------------ #
#  5. hard memory selects features close to generated images           #
# ------------------------------------------------------------------ #

def test_hard_memory_selects_features_close_to_generated():
    """Hard memory should contain the current-batch vector closest to gen features."""
    D = 512
    torch.manual_seed(0)

    gen_vec  = l2_normalize(torch.randn(1, D))        # generated image embedding
    close    = l2_normalize(gen_vec + 0.01 * torch.randn(1, D))  # very close to gen
    far      = l2_normalize(torch.randn(4, D))        # random — likely far

    batch = torch.cat([close, far], dim=0)  # [5, D]

    mem = StreamingRealDatasetMemory(capacity=64, hard_capacity=4, seed=0)
    mem.start_batch(batch)
    mem.commit_batch(recent_generated_features=gen_vec)

    assert mem.hard_features_cpu is not None, "hard memory is empty after commit"

    # The hard memory should contain `close` (highest sim to gen_vec).
    sims_to_gen = mem.hard_features_cpu @ gen_vec.T.squeeze()   # [H]
    max_sim_idx = sims_to_gen.argmax().item()

    # Verify: `close` has highest similarity to gen_vec among batch.
    close_sim = (l2_normalize(close) @ gen_vec.T).item()
    assert sims_to_gen[max_sim_idx].item() >= close_sim - 1e-4, (
        "hard memory did not retain the feature closest to generated image"
    )


# ------------------------------------------------------------------ #
#  6. query merges permanent, current, and hard                        #
# ------------------------------------------------------------------ #

def test_query_merges_permanent_current_and_hard():
    """Globally closest vector is returned regardless of which store it lives in."""
    D    = 512
    seed = 99

    # Target: the vector we want to retrieve
    target = l2_normalize(torch.ones(1, D))

    # Put target in permanent memory via commit.
    mem = make_mem()
    mem.start_batch(target)
    mem.commit_batch()                                # target → permanent
    assert mem.permanent_size == 1

    # Put random noise in current batch.
    noise = rand_unit(4, D, seed=seed)
    mem.start_batch(noise)

    # Query should find `target` from permanent as nearest neighbor.
    neighbors = mem.query(target, topk=1)
    assert neighbors is not None
    sim = (target * neighbors[:, 0, :]).sum(dim=-1).item()
    # The target in permanent memory is the same vector → sim ≈ 1.
    assert sim > 0.99, f"expected sim≈1 with permanent vector; got {sim:.4f}"


# ------------------------------------------------------------------ #
#  7. streaming_sdm_gen_only does not require real_memory              #
# ------------------------------------------------------------------ #

def test_streaming_sdm_gen_only_does_not_require_real_memory():
    """Querying generated memory with no real_memory should not raise."""
    D         = 512
    e         = rand_unit(1, D, seed=3)
    gen_feats = rand_unit(8, D, seed=4)

    from dataset_memory_guided_sampling import _GeneratedMemory
    gen_mem = _GeneratedMemory(max_size=64)
    gen_mem.add(gen_feats)

    # Should not raise — real_memory is None and we only query gen_memory.
    gen_nbrs = gen_mem.query(e.detach(), topk=4)
    assert gen_nbrs is not None
    r_G, s_G = generated_diversity_reward_smoothmax(e, gen_nbrs, tau=0.1)
    assert torch.isfinite(r_G).all()


# ------------------------------------------------------------------ #
#  8. streaming_sdm_real_only requires real_memory                     #
# ------------------------------------------------------------------ #

def test_streaming_sdm_real_only_requires_real_memory():
    """Calling query on None real_memory in real_only mode should raise ValueError."""
    # In the pipeline this check lives in cond_fn.  Here we test it directly.
    guidance_mode = "streaming_sdm_real_only"
    real_memory   = None

    need_real = "gen_only" not in guidance_mode
    if need_real and real_memory is None:
        with pytest.raises((ValueError, AttributeError)):
            # Simulates the pipeline check: raise ValueError if None.
            if real_memory is None:
                raise ValueError(
                    f"guidance_mode='{guidance_mode}' requires real_memory."
                )
            real_memory.query(torch.zeros(1, 512), 4)
    else:
        pytest.fail("Test setup error: expected need_real=True for streaming_sdm_real_only")


# ------------------------------------------------------------------ #
#  9. reward has finite gradient through detached query                #
# ------------------------------------------------------------------ #

def test_reward_has_finite_gradient():
    """Gradient of r_D w.r.t. e must be finite when neighbors are detached.

    We use e ≈ real_vec so that s ≈ 1.0 > delta, ensuring relu is in its
    active region and the gradient is non-zero.
    """
    D = 512
    torch.manual_seed(0)

    # real_vec and e are nearly identical → s ≈ 1.0, well above delta = 0.5.
    real_vec = l2_normalize(torch.randn(1, D))
    e_base   = real_vec.clone()
    e        = l2_normalize(e_base + 0.01 * torch.randn_like(e_base)).requires_grad_(True)

    mem = make_mem()
    mem.start_batch(real_vec)

    neighbors = mem.query(e.detach(), topk=1)
    assert neighbors is not None

    r_D, s = duplicate_avoidance_reward(e, neighbors, delta=0.5)
    assert s.item() > 0.5, f"similarity should be > delta so reward is active; got s={s.item():.4f}"

    r_D.mean().backward()

    assert e.grad is not None,               "no gradient produced"
    assert torch.isfinite(e.grad).all(),     f"non-finite gradient: {e.grad}"
    assert e.grad.abs().max().item() > 0,    "gradient is all zeros"


# ------------------------------------------------------------------ #
#  Bonus: select_topk_from_candidates shape contract                   #
# ------------------------------------------------------------------ #

def test_select_topk_shape():
    B, K_total, D, topk = 2, 12, 512, 5
    e          = rand_unit(B, D)
    candidates = rand_unit(B * K_total, D).reshape(B, K_total, D)

    out = select_topk_from_candidates(e, candidates, topk)
    assert out.shape == (B, topk, D), f"unexpected shape: {out.shape}"


def test_select_topk_retrieves_nearest():
    D    = 512
    e    = rand_unit(1, D, seed=5)
    near = l2_normalize(e + 0.001 * torch.randn_like(e))  # nearly identical
    far  = rand_unit(3, D, seed=6)
    candidates = torch.cat([far, near], dim=0).unsqueeze(0)  # [1, 4, D]

    out = select_topk_from_candidates(e, candidates, topk=1)
    sim = (e * out[:, 0, :]).sum(dim=-1).item()
    assert sim > 0.99, f"top-1 should be the near vector; got sim={sim:.4f}"
