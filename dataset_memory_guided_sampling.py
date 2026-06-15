# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#
# SDM-cVSG extension of criteria_guided_sampling.py
#
# Guidance modes:
#   "none"                         — no criterion guidance
#   "cvsg"                         — original c-VSG (rank-based, real exemplars are ATTRACTIVE)
#   "sdm_real_only"                — duplicate avoidance only (r_D); real memory is REPULSIVE
#   "sdm_gen_only"                 — diversity only (r_G); no real_memory required
#   "sdm"                          — r_D + r_G; real memory is REPULSIVE
#
#   Streaming modes (real_memory must be StreamingRealDatasetMemory):
#   "streaming_sdm_real_only"          — streaming r_D only (threshold-based)
#   "streaming_sdm_gen_only"           — streaming r_G only (no real_memory required)
#   "streaming_sdm"                    — streaming r_D + r_G (threshold-based)
#   "streaming_sdm_real_only_constant" — streaming r_D only, always fires (no delta_D)
#   "streaming_sdm_constant"           — streaming r_D + r_G, r_D always fires
#   "streaming_current_batch_only"     — r_D querying only E_k (ablation)
#   "streaming_permanent_only"         — r_D querying only M_perm (ablation)
#   "streaming_no_hard"                — r_D querying M_perm ∪ E_k, no hard memory (ablation)
#
# NOTE: SDM real memory is the OPPOSITE of c-VSG real exemplars.
#   c-VSG uses real exemplars as an attractive context set (maximise similarity to them).
#   SDM uses real memory as a repulsive near-duplicate store (penalise high similarity).

import inspect
from typing import List, Optional, Union
import numpy as np
import random
import torch
from torch import nn
from torch.nn import functional as F
from torchvision import transforms
from transformers import CLIPImageProcessor, CLIPModel, CLIPTextModel, CLIPTokenizer
from torchvision.transforms import InterpolationMode

from torchmetrics.image import StructuralSimilarityIndexMeasure

from diffusers import (
    AutoencoderKL,
    DDIMScheduler,
    DiffusionPipeline,
    UNet2DConditionModel,
)

import clip

# ------------------------------------------------------------------ #
#  SDM reward helpers                                                  #
# ------------------------------------------------------------------ #

def _l2_normalize(x: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    return x / (x.norm(dim=-1, keepdim=True) + eps)


def _max_sim(e: torch.Tensor, neighbors: torch.Tensor) -> torch.Tensor:
    """Raw top-1 cosine similarity.
    e: [B, D], neighbors: [B, K, D] sorted descending — neighbors[:, 0] is nearest.
    Returns [B].
    """
    return (e * neighbors[:, 0, :]).sum(dim=-1)


def _smooth_max_sim(e: torch.Tensor, neighbors: torch.Tensor, tau: float) -> torch.Tensor:
    """Soft-max (logsumexp) cosine similarity.
    e: [B, D], neighbors: [B, K, D] -> [B].
    """
    sims = torch.bmm(neighbors, e.unsqueeze(-1)).squeeze(-1)  # [B, K]
    return tau * torch.logsumexp(sims / tau, dim=-1)


def _streaming_dup_avoidance_reward(
    e: torch.Tensor,
    real_nbrs: torch.Tensor,
    delta: float,
) -> tuple:
    """Raw-max duplicate avoidance for streaming modes. Returns (reward [B], sim [B])."""
    s = _max_sim(e, real_nbrs)
    return -(F.relu(s - delta) ** 2), s


def _streaming_dup_avoidance_reward_constant(
    e: torch.Tensor,
    real_nbrs: torch.Tensor,
) -> tuple:
    """Constant duplicate avoidance: r_D = -max_sim, no relu/delta. Returns (reward [B], sim [B])."""
    s = _max_sim(e, real_nbrs)
    return -s, s


def _dup_avoidance_reward(
    e: torch.Tensor,
    real_nbrs: torch.Tensor,
    delta: float,
    tau: float = 0.05,
    use_smoothmax: bool = False,
) -> torch.Tensor:
    """r_D = -relu(sim_D(e, N_D) - delta)^2.

    Real memory here is REPULSIVE: we penalise being close to real dataset images.
    This is the OPPOSITE of c-VSG, where real exemplars are an attractive context set.

    delta must be calibrated from the same statistic as sim_D:
      use_smoothmax=False -> calibrate delta from raw top-1 cosine (default)
      use_smoothmax=True  -> calibrate delta from smoothmax top-K cosine
    """
    s = _smooth_max_sim(e, real_nbrs, tau) if use_smoothmax else _max_sim(e, real_nbrs)
    return -(F.relu(s - delta) ** 2)


def _gen_diversity_reward(
    e: torch.Tensor,
    gen_nbrs: torch.Tensor,
    tau: float = 0.1,
) -> torch.Tensor:
    """r_G = -smooth_max_sim(e, N_G). Pushes away from previously generated images.

    r_G always uses smoothmax (controlled by tau). Raw top-1 cosine (tau→0) causes
    mode collapse: all images converge to the same antipodal point.
    tau_G is the stability knob — smaller = sharper repulsion = collapse risk.
    """
    return -_smooth_max_sim(e, gen_nbrs, tau)


# ------------------------------------------------------------------ #
#  Memory classes                                                      #
# ------------------------------------------------------------------ #

class _RealDatasetMemory:
    """Compressed reservoir of real dataset embeddings used for REPULSIVE guidance.

    Features are kept on CPU and moved to the query device once per device (cached).
    """

    def __init__(self, features: torch.Tensor, paths=None):
        self.features_cpu = _l2_normalize(features.float().cpu())
        # Keep legacy attribute name for any code that references .features directly.
        self.features = self.features_cpu
        self.paths = paths or []
        self.n = self.features_cpu.shape[0]
        self._features_gpu_cache: Optional[torch.Tensor] = None
        self._cached_device: Optional[torch.device] = None

    @classmethod
    def load(cls, path: str) -> "_RealDatasetMemory":
        data = torch.load(path, map_location="cpu", weights_only=False)
        return cls(features=data["memory_features"], paths=data.get("memory_paths", []))

    def query(self, e: torch.Tensor, topk: int) -> torch.Tensor:
        """Return top-K nearest real neighbors for each row in e.
        Returns [B, K, D]. Caches GPU copy per device to avoid per-call transfers.
        """
        device = e.device
        if self._cached_device != device:
            # Move to GPU once per device; subsequent queries reuse the cache.
            self._features_gpu_cache = self.features_cpu.to(device)
            self._cached_device = device
        k = min(topk, self.n)
        sims = e @ self._features_gpu_cache.T       # [B, N]
        idx  = sims.topk(k, dim=-1).indices         # [B, K] descending
        return self._features_gpu_cache[idx].detach()  # [B, K, D]


class _GeneratedMemory:
    """FIFO queue of generated image embeddings for diversity-based repulsion."""

    def __init__(self, max_size: int = 1024):
        self.max_size = max_size
        self._features: list = []

    def add(self, features: torch.Tensor):
        for f in features.float().detach().cpu():
            if len(self._features) >= self.max_size:
                self._features.pop(0)
            self._features.append(f)

    def __len__(self):
        return len(self._features)

    def get_recent_features(self, n: int) -> Optional[torch.Tensor]:
        """Return the last n added features as a [min(n,len), D] tensor, or None."""
        if not self._features:
            return None
        recent = self._features[-n:]
        return torch.stack(recent, dim=0)

    def query(self, e: torch.Tensor, topk: int) -> Optional[torch.Tensor]:
        """Return top-K nearest generated neighbors, or None if memory is empty."""
        if not self._features:
            return None
        mem = torch.stack(self._features, dim=0).to(e.device)  # [M, D]
        k   = min(topk, mem.shape[0])
        sims = e @ mem.T                            # [B, M]
        idx  = sims.topk(k, dim=-1).indices        # [B, K]
        return mem[idx].detach()                   # [B, K, D]


# Expose as module-level aliases so callers can import them.
RealDatasetMemory = _RealDatasetMemory
GeneratedMemory   = _GeneratedMemory


seed = 2024
np.random.seed(seed)
random.seed(seed)
torch.manual_seed(seed)
torch.cuda.manual_seed(seed)


def set_requires_grad(model, value):
    for param in model.parameters():
        param.requires_grad = value


class VSGuidedDiffusion(DiffusionPipeline):
    def __init__(
        self,
        vae: AutoencoderKL,
        text_encoder: CLIPTextModel,
        clip_model: CLIPModel,
        tokenizer: CLIPTokenizer,
        unet: UNet2DConditionModel,
        scheduler: Union[DDIMScheduler],
        feature_extractor: CLIPImageProcessor,
    ):
        super().__init__()
        self.register_modules(
            vae=vae,
            text_encoder=text_encoder,
            clip_model=clip_model,
            tokenizer=tokenizer,
            unet=unet,
            scheduler=scheduler,
            feature_extractor=feature_extractor,
        )
        set_requires_grad(self.text_encoder, False)
        set_requires_grad(self.clip_model, False)
        self.normalize = transforms.Normalize(
            mean=feature_extractor.image_mean, std=feature_extractor.image_std
        )

    def enable_attention_slicing(self, slice_size: Optional[Union[str, int]] = "auto"):
        if slice_size == "auto":
            slice_size = self.unet.config.attention_head_dim // 2
        self.unet.set_attention_slice(slice_size)

    def disable_attention_slicing(self):
        self.unet.set_attention_slice(None)

    def add_noise(self, img, noise, up_to_t):
        encoded = self.encode(img)
        latents = self.scheduler.add_noise(encoded, noise, timesteps=up_to_t).to(self.device)
        return latents

    def encode(self, img):
        with torch.no_grad():
            latent = self.vae.encode(
                transforms.ToTensor()(img).unsqueeze(0).to(self.device).type(self.vae.dtype) * 2 - 1
            )
            latent = self.vae.config.scaling_factor * latent.latent_dist.sample()
        return latent

    def process_image(self, sample):
        """Decode a latent sample and preprocess for CLIP."""
        vae_dtype = next(self.vae.parameters()).dtype
        sample = (1 / self.vae.config.scaling_factor * sample).clamp(-4.5, 4.5).to(vae_dtype)
        image  = self.vae.decode(sample).sample.float()  # fp32 for CLIP
        image  = (image / 2 + 0.5).clamp(0, 1)
        torch_preprocess = transforms.Compose([
            transforms.Resize(224, interpolation=InterpolationMode.BICUBIC,
                              max_size=None, antialias='warn'),
            transforms.CenterCrop(size=(224, 224)),
            transforms.Normalize(
                mean=(0.48145466, 0.4578275, 0.40821073),
                std=(0.26862954, 0.26130258, 0.27577711),
            ),
        ])
        return torch_preprocess(image)

    def get_F_M(self, M, F, f):
        F_ = torch.cat((F, f))
        m  = torch.mm(F_, f.T)
        M_ = torch.cat((M, m[:-1].T))
        M_ = torch.cat((M_, m), dim=1)
        return F_, M_

    def get_rank(self, M):
        U, _, VT = torch.linalg.svd(M)
        S = torch.diag(torch.mm(U.T, torch.mm(M, VT.T)))
        S = S / S.sum()
        entropy = -torch.sum(S * torch.log(S))
        return torch.exp(entropy)

    @torch.enable_grad()
    def cond_fn(
        self,
        latents,
        timestep,
        index,
        txt_embd,
        noise_pred_original,
        criteria,
        criteria_guidance_scale,
        num_cutouts,
        prompt,
        clip_for_guidance,
        region,
        F_M,
        F_M_real,
        beta,
        regions_list,
        # --- SDM-cVSG additions ---
        guidance_mode: str = "cvsg",
        real_memory=None,
        generated_memory=None,
        lambda_D: float = 1.0,
        lambda_G: float = 0.05,
        delta_D: float = 0.85,
        tau_D: float = 0.05,
        tau_G: float = 0.1,
        topk_real: int = 32,
        topk_gen: int = 32,
        use_smoothmax: bool = False,
        use_noisy_x0_mixture: bool = False,
        separate_reward_grad_norm: bool = False,
        save_guidance_debug: bool = False,
    ):
        latents = latents.detach().requires_grad_()
        noise_pred = self.unet(
            latents, timestep, encoder_hidden_states=txt_embd, return_dict=False
        )[0]

        alpha_prod_t = self.scheduler.alphas_cumprod[timestep]
        beta_prod_t  = 1 - alpha_prod_t

        # Skip guidance at very high-noise timesteps (decoded image is meaningless).
        if alpha_prod_t.item() < 0.02:
            return torch.zeros_like(latents), F_M, None

        # DDIMApprox: predict the clean image x̂₀,t from the current noisy latent.
        # This matches the c-VSG / DDIMApprox formulation.
        pred_original_sample = (
            latents - beta_prod_t ** 0.5 * noise_pred
        ) / alpha_prod_t ** 0.5

        if use_noisy_x0_mixture:
            # Experimental: blend pred_original_sample back toward the noisy latent.
            # NOT the default; here for ablation only.
            fac    = torch.sqrt(beta_prod_t)
            sample = pred_original_sample * fac + latents * (1 - fac)
        else:
            # Default: evaluate reward on the predicted clean image x̂₀,t.
            sample = pred_original_sample

        image      = self.process_image(sample)
        features_  = clip_for_guidance.encode_image(image).to(torch.float32)
        if not torch.isfinite(features_).all():
            return torch.zeros_like(latents), F_M, None
        # Save raw-feature norm before row-normalisation — used to set SDM gradient scale.
        # This matches the original working implementation where _ln ≈ 32 (batch=1)
        # rather than latents.norm() ≈ 128, preventing gradient explosion.
        _ln_sdm   = features_.detach().float().norm(2)
        features_  = features_ / (features_.norm(2, dim=1, keepdim=True) + 1e-8)

        debug_info = None
        grads      = torch.zeros_like(latents)

        if guidance_mode == "none":
            pass

        elif guidance_mode == "cvsg":
            # Original c-VSG: rank-based guidance using real exemplars as ATTRACTIVE context.
            if F_M is not None:
                _, M_ = self.get_F_M(M=F_M[1], F=F_M[0], f=features_)
                rank_fake = self.get_rank(M_ / M_.shape[0])

                _, M_real_ = self.get_F_M(M=F_M_real[1], F=F_M_real[0], f=features_)
                rank_real  = self.get_rank(M_real_ / M_real_.shape[0])

                rank  = rank_fake - beta * rank_real
                g     = torch.autograd.grad(rank, latents)[0]
                _ln   = latents.detach().float().norm(2)
                g     = (g.float() / (g.float().norm(2).detach() + 1e-6) * _ln).to(latents.dtype)
                grads = g * criteria_guidance_scale

        elif guidance_mode.startswith("sdm"):
            # SDM guidance. Note: real memory is REPULSIVE here (opposite of c-VSG).
            # sdm_gen_only does NOT require real_memory.
            # Accepts parameterized names like "sdm_tauG0p1", "sdm_lG0p02", etc.
            r_D       = None
            r_G       = None
            real_nbrs = None
            gen_nbrs  = None

            # --- r_D: duplicate avoidance (repel from real dataset) ---
            if "gen_only" not in guidance_mode:
                if real_memory is None:
                    raise ValueError(
                        f"guidance_mode='{guidance_mode}' requires real_memory. "
                        f"Use guidance_mode='sdm_gen_only' to run without real_memory."
                    )
                real_nbrs = real_memory.query(features_.detach(), topk_real)
                r_D = _dup_avoidance_reward(
                    features_, real_nbrs, delta_D, tau_D, use_smoothmax
                )

            # --- r_G: diversity (repel from previously generated images) ---
            if guidance_mode != "sdm_real_only" and lambda_G > 0:
                if generated_memory is not None and len(generated_memory) > 0:
                    gen_nbrs = generated_memory.query(features_.detach(), topk_gen)
                    if gen_nbrs is not None:
                        r_G = _gen_diversity_reward(features_, gen_nbrs, tau_G)

            # sdm_gen_only with empty memory: return zero gradient.
            if guidance_mode == "sdm_gen_only" and r_G is None:
                grads = torch.zeros_like(latents)
                if save_guidance_debug:
                    debug_info = {
                        "timestep":     int(timestep.item()),
                        "guidance_mode": guidance_mode,
                        "r_D":          None,
                        "r_G":          None,
                        "total_reward": 0.0,
                        "max_real_sim": None,
                        "max_gen_sim":  None,
                        "grad_norm":    0.0,
                        "topk_real":    topk_real,
                        "topk_gen":     topk_gen,
                        "delta_D":      delta_D,
                        "lambda_D":     lambda_D,
                        "lambda_G":     lambda_G,
                        "note":         "r_G skipped: generated_memory empty",
                    }
            else:
                # Compute gradient(s) and combine.
                # Each reward's gradient is normalised independently then scaled by
                # (lambda * _ln_sdm), matching the original working implementation.
                # lambda is applied OUTSIDE the unit-normalisation so it controls the
                # relative strength of each reward term rather than being cancelled out.
                combined = torch.zeros_like(latents).float()
                if r_D is not None:
                    retain = (r_G is not None)
                    g_D = torch.autograd.grad(
                        r_D.mean(), latents, retain_graph=retain
                    )[0].float()
                    combined = combined + lambda_D * g_D / (g_D.norm(2).detach() + 1e-6) * _ln_sdm
                if r_G is not None:
                    g_G = torch.autograd.grad(r_G.mean(), latents)[0].float()
                    combined = combined + lambda_G * g_G / (g_G.norm(2).detach() + 1e-6) * _ln_sdm
                g = combined

                grads = g.to(latents.dtype) * criteria_guidance_scale

                if save_guidance_debug:
                    with torch.no_grad():
                        max_real_sim = (
                            (features_.detach() * real_nbrs[:, 0, :]).sum(dim=-1).mean().item()
                            if real_nbrs is not None else None
                        )
                        max_gen_sim = (
                            (features_.detach() * gen_nbrs[:, 0, :]).sum(dim=-1).mean().item()
                            if gen_nbrs is not None else None
                        )
                    total_reward = float(
                        (
                            (lambda_D * r_D.mean() if r_D is not None else 0) +
                            (lambda_G * r_G.mean() if r_G is not None else 0)
                        ).item()
                    )
                    debug_info = {
                        "timestep":     int(timestep.item()),
                        "guidance_mode": guidance_mode,
                        "r_D":          float(r_D.mean().item()) if r_D is not None else None,
                        "r_G":          float(r_G.mean().item()) if r_G is not None else None,
                        "total_reward": total_reward,
                        "max_real_sim": max_real_sim,
                        "max_gen_sim":  max_gen_sim,
                        "grad_norm":    float(grads.norm(2).item()),
                        "topk_real":    topk_real,
                        "topk_gen":     topk_gen,
                        "delta_D":      delta_D,
                        "lambda_D":     lambda_D,
                        "lambda_G":     lambda_G,
                    }

        elif guidance_mode.startswith("streaming_"):
            # Streaming SDM guidance.
            # real_memory must be a StreamingRealDatasetMemory (or any object exposing
            # .query(e, topk, include_permanent=, include_current_batch=, include_hard=)).
            # Ablation modes restrict which memory parts are queried:
            #   streaming_current_batch_only  — only E_k
            #   streaming_permanent_only      — only M_perm
            #   streaming_no_hard             — M_perm ∪ E_k, no hard memory
            #   streaming_sdm / streaming_sdm_real_only / streaming_sdm_gen_only — full query
            # Constant modes (no delta_D threshold — r_D always fires):
            #   streaming_sdm_real_only_constant — r_D = -max_sim (always active)
            #   streaming_sdm_constant           — r_D = -max_sim + r_G
            r_D       = None
            r_G       = None
            real_nbrs = None
            gen_nbrs  = None
            s_D       = None
            s_G       = None

            need_real = "gen_only" not in guidance_mode
            need_gen  = "real_only" not in guidance_mode and lambda_G > 0

            # Determine per-part inclusion flags for ablation modes.
            include_permanent     = "current_batch_only" not in guidance_mode
            include_current_batch = "permanent_only"     not in guidance_mode
            include_hard          = (
                "no_hard"            not in guidance_mode
                and "current_batch_only" not in guidance_mode
                and "permanent_only"     not in guidance_mode
            )

            if need_real:
                if real_memory is None:
                    raise ValueError(
                        f"guidance_mode='{guidance_mode}' requires real_memory. "
                        f"Use guidance_mode='streaming_sdm_gen_only' to run without real_memory."
                    )
                # Pass include_* flags; offline _RealDatasetMemory will raise TypeError
                # if ablation flags differ from defaults — by design.
                _query_kw = {}
                if not include_permanent or not include_current_batch or not include_hard:
                    _query_kw = dict(
                        include_permanent=include_permanent,
                        include_current_batch=include_current_batch,
                        include_hard=include_hard,
                    )
                real_nbrs = real_memory.query(features_.detach(), topk_real, **_query_kw)

                if real_nbrs is not None:
                    if "constant" in guidance_mode:
                        r_D, s_D_t = _streaming_dup_avoidance_reward_constant(features_, real_nbrs)
                    else:
                        r_D, s_D_t = _streaming_dup_avoidance_reward(features_, real_nbrs, delta_D)
                    s_D = s_D_t.mean().item()

            if need_gen:
                if generated_memory is not None and len(generated_memory) > 0:
                    gen_nbrs = generated_memory.query(features_.detach(), topk_gen)
                    if gen_nbrs is not None:
                        # Smoothmax for r_G avoids mode collapse from raw top-1 repulsion.
                        r_G_raw = _gen_diversity_reward(features_, gen_nbrs, tau_G)
                        r_G     = r_G_raw
                        with torch.no_grad():
                            sims_g = torch.bmm(gen_nbrs, features_.detach().unsqueeze(-1)).squeeze(-1)
                            s_G    = (tau_G * torch.logsumexp(sims_g / tau_G, dim=-1)).mean().item()

            # Single combined reward → single gradient → scale by features_.norm().
            reward_terms = []
            if r_D is not None:
                reward_terms.append(lambda_D * r_D.mean())
            if r_G is not None:
                reward_terms.append(lambda_G * r_G.mean())

            if not reward_terms:
                grads = torch.zeros_like(latents)
            else:
                reward      = sum(reward_terms)
                # Scale by features_.norm() (≈12) not latents.norm() (≈128) to
                # prevent gradient explosion.  Same fix as SDM separate-grad path.
                _ln_s       = features_.detach().float().norm(2)
                g           = torch.autograd.grad(reward, latents)[0].float()
                g           = g / (g.norm(2).detach() + 1e-6) * _ln_s
                grads       = g.to(latents.dtype) * criteria_guidance_scale

            if save_guidance_debug:
                # Per-part similarities (only if streaming memory exposes the method).
                sim_perm = sim_curr = sim_hard = None
                if hasattr(real_memory, "query_debug_parts") and real_nbrs is not None:
                    parts = real_memory.query_debug_parts(features_.detach(), topk_real)
                    sim_perm = parts["sim_permanent"]
                    sim_curr = parts["sim_current"]
                    sim_hard = parts["sim_hard"]

                perm_sz  = getattr(real_memory, "permanent_size",     None)
                curr_sz  = getattr(real_memory, "current_batch_size", None)
                hard_sz  = getattr(real_memory, "hard_size",          None)

                total_reward = float(sum(t.item() for t in reward_terms)) if reward_terms else 0.0
                debug_info = {
                    "timestep":              int(timestep.item()),
                    "guidance_mode":         guidance_mode,
                    "real_memory_sizes": {
                        "permanent_size":    perm_sz,
                        "current_batch_size": curr_sz,
                        "hard_size":         hard_sz,
                    },
                    "r_D":                   float(r_D.mean().item()) if r_D is not None else None,
                    "r_G":                   float(r_G.mean().item()) if r_G is not None else None,
                    "total_reward":          total_reward,
                    "max_real_sim":          s_D,
                    "max_gen_sim":           s_G,
                    "max_real_sim_permanent": sim_perm,
                    "max_real_sim_current":  sim_curr,
                    "max_real_sim_hard":     sim_hard,
                    "grad_norm":             float(grads.norm(2).item()),
                    "delta_D":               delta_D,
                    "lambda_D":              lambda_D,
                    "lambda_G":              lambda_G,
                    "topk_real":             topk_real,
                    "topk_gen":              topk_gen,
                }

        # c-VSG updates F_M (generated feature matrix) at the final clean step.
        if timestep.item() == 1 and guidance_mode == "cvsg":
            if F_M is None:
                F_M = [features_.detach(), torch.mm(features_, features_.T)]
            else:
                print(self.get_rank(
                    self.get_F_M(M=F_M[1], F=F_M[0], f=features_)[1]
                    / (F_M[0].shape[0] + 1)
                ))
                F_M = self.get_F_M(M=F_M[1], F=F_M[0], f=features_.detach())

        return grads, F_M, debug_info

    @torch.no_grad()
    def __call__(
        self,
        prompt,
        height=512,
        width=512,
        num_inference_steps=50,
        guidance_scale=7.5,
        num_images_per_prompt=1,
        eta=0.0,
        criteria='clip_loss',
        criteria_guidance_scale=0,
        num_cutouts=4,
        generator=None,
        latents=None,
        output_type="pil",
        return_dict=True,
        clip_for_guidance=None,
        guidance_freq=1,
        region='',
        F_M=None,
        F_M_real=None,
        beta=2,
        regions_list=None,
        # --- SDM-cVSG additions ---
        guidance_mode: str = "cvsg",
        real_memory_path: Optional[str] = None,
        real_memory=None,
        generated_memory=None,
        generated_memory_max_size: int = 1024,
        lambda_D: float = 1.0,
        lambda_G: float = 0.05,
        delta_D: Optional[float] = None,
        tau_D: float = 0.05,
        tau_G: float = 0.1,
        topk_real: int = 32,
        topk_gen: int = 32,
        use_smoothmax: bool = False,
        use_noisy_x0_mixture: bool = False,
        separate_reward_grad_norm: bool = False,
        save_guidance_debug: bool = False,
    ):
        if not isinstance(prompt, str):
            raise NotImplementedError
        batch_size = 1
        if height % 8 != 0 or width % 8 != 0:
            raise NotImplementedError
        apply_cfg = guidance_scale > 1.0

        # Load real memory from path if needed (only for modes that require it).
        # *_gen_only modes do NOT require real_memory.
        _needs_real_mem = (
            guidance_mode in ("sdm", "sdm_real_only")
            or (guidance_mode.startswith("streaming_") and "gen_only" not in guidance_mode)
        )
        if _needs_real_mem:
            if real_memory is None and real_memory_path is not None:
                real_memory = _RealDatasetMemory.load(real_memory_path)
            if delta_D is None and real_memory_path is not None:
                mem_data = torch.load(real_memory_path, map_location="cpu", weights_only=False)
                delta_D  = float(mem_data.get("delta_D", 0.85))
        if delta_D is None:
            delta_D = 0.85

        # Create generated memory if not provided.
        # The caller should pass the returned generated_memory back on the next call
        # so that diversity guidance r_G sees all previously generated images.
        if generated_memory is None:
            generated_memory = _GeneratedMemory(max_size=generated_memory_max_size)

        # Text conditioning.
        text_input = self.tokenizer(
            prompt,
            padding="max_length",
            max_length=self.tokenizer.model_max_length,
            truncation=True,
            return_tensors="pt",
        )
        txt_embd = self.text_encoder(text_input.input_ids.to(self.device))[0]
        txt_embd = txt_embd.repeat_interleave(num_images_per_prompt, dim=0)

        if apply_cfg:
            max_length = text_input.input_ids.shape[-1]
            uncond_input = self.tokenizer(
                [""], padding="max_length", max_length=max_length, return_tensors="pt"
            )
            unconditional_embeddings = self.text_encoder(
                uncond_input.input_ids.to(self.device)
            )[0]
            unconditional_embeddings = unconditional_embeddings.repeat_interleave(
                num_images_per_prompt, dim=0
            )
            txt_embd = torch.cat([unconditional_embeddings, txt_embd])

        latents_shape = (
            batch_size * num_images_per_prompt,
            self.unet.config.in_channels,
            height // 8,
            width // 8,
        )
        latents_dtype = txt_embd.dtype

        self.scheduler.set_timesteps(num_inference_steps)

        # Respect caller-supplied latents; only sample random ones if not provided.
        if latents is None:
            latents = torch.randn(
                latents_shape, generator=generator, device=self.device, dtype=latents_dtype
            )
            latents = latents * self.scheduler.init_noise_sigma
        else:
            latents = latents.to(device=self.device, dtype=latents_dtype)

        # Check once whether the scheduler accepts eta.
        accepts_eta = "eta" in inspect.signature(self.scheduler.step).parameters
        step_kwargs = {"eta": eta} if accepts_eta else {}

        debug_log = [] if save_guidance_debug else None

        for i, t in enumerate(self.progress_bar(self.scheduler.timesteps)):
            latent_model_input = torch.cat([latents] * 2) if apply_cfg else latents
            latent_model_input = self.scheduler.scale_model_input(latent_model_input, t)
            noise_pred = self.unet(
                latent_model_input, t, encoder_hidden_states=txt_embd
            ).sample

            if apply_cfg:
                noise_pred_uncond, noise_pred_text = noise_pred.chunk(2)
                noise_pred = noise_pred_uncond + guidance_scale * (
                    noise_pred_text - noise_pred_uncond
                )

            do_guidance = (
                criteria_guidance_scale != 0
                and clip_for_guidance is not None
                and guidance_mode != "none"
                and i % guidance_freq == 0
            )

            if do_guidance:
                txt_embd_for_guidance = txt_embd.chunk(2)[1] if apply_cfg else txt_embd
                grads, F_M, dbg = self.cond_fn(
                    latents,
                    t,
                    i,
                    txt_embd_for_guidance,
                    noise_pred,
                    criteria,
                    criteria_guidance_scale,
                    num_cutouts,
                    prompt,
                    clip_for_guidance,
                    region,
                    F_M,
                    F_M_real,
                    beta,
                    regions_list,
                    guidance_mode=guidance_mode,
                    real_memory=real_memory,
                    generated_memory=generated_memory,
                    lambda_D=lambda_D,
                    lambda_G=lambda_G,
                    delta_D=delta_D,
                    tau_D=tau_D,
                    tau_G=tau_G,
                    topk_real=topk_real,
                    topk_gen=topk_gen,
                    use_smoothmax=use_smoothmax,
                    use_noisy_x0_mixture=use_noisy_x0_mixture,
                    separate_reward_grad_norm=separate_reward_grad_norm,
                    save_guidance_debug=save_guidance_debug,
                )
                latents = latents + grads
                if save_guidance_debug and dbg is not None:
                    debug_log.append(dbg)

            latents = self.scheduler.step(
                noise_pred, t, latents, return_dict=False, **step_kwargs
            )[0]

        # Decode final image.
        vae_dtype = next(self.vae.parameters()).dtype
        latents_final = (1 / self.vae.config.scaling_factor * latents).to(vae_dtype)
        image_tensor  = self.vae.decode(latents_final).sample.float()
        image_tensor  = (image_tensor / 2 + 0.5).clamp(0, 1)

        # Update generated memory with the final denoised image.
        # The caller must pass the returned generated_memory back on the next call.
        if clip_for_guidance is not None and guidance_mode != "none":
            torch_preprocess = transforms.Compose([
                transforms.Resize(224, interpolation=InterpolationMode.BICUBIC,
                                  max_size=None, antialias='warn'),
                transforms.CenterCrop(224),
                transforms.Normalize(
                    mean=(0.48145466, 0.4578275, 0.40821073),
                    std=(0.26862954, 0.26130258, 0.27577711),
                ),
            ])
            img_for_clip = torch_preprocess(image_tensor)
            with torch.no_grad():
                gen_feats = clip_for_guidance.encode_image(img_for_clip).float()
                gen_feats = gen_feats / (gen_feats.norm(dim=-1, keepdim=True) + 1e-8)
            generated_memory.add(gen_feats)

        if output_type == 'torch':
            return image_tensor, F_M, generated_memory, debug_log

        image_np = image_tensor.cpu().permute(0, 2, 3, 1).numpy()
        if output_type == "pil":
            pil_images = self.numpy_to_pil(image_np)
            return pil_images, F_M, generated_memory, debug_log

        if output_type == "numpy":
            return image_np, F_M, generated_memory, debug_log

        if not return_dict:
            return (image_np, None, F_M, generated_memory, debug_log)
