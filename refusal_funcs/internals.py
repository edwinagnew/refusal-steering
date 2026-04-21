"""
Internals: hooks, activation computations, metrics, and direction selection.
"""

from __future__ import annotations

from typing import Callable

import torch
import torch.nn.functional as F
from tqdm import tqdm

from basics import ModelContext, tokenize_batch


# ── Hook type alias ───────────────────────────────────────────────────────────

Hook = tuple[str, Callable]


# ── Hook factories ────────────────────────────────────────────────────────────

def get_ablation_hooks(
    r_hat: torch.Tensor,
    layers: list[int],
) -> list[Hook]:
    """
    Build directional ablation hooks: x' = x - r̂(r̂ᵀx).  (Eq. 4)

    Projects the component of the residual stream along r̂ out of every
    specified layer, for all token positions.

    Args:
        r_hat:  Unit-norm refusal direction [d_model].
        layers: Layer indices at which to apply the ablation.
    """
    def make_hook(r: torch.Tensor) -> Callable:
        def hook_fn(value: torch.Tensor, hook) -> torch.Tensor:
            r_dev = r.to(value.device)
            proj = torch.einsum("btd,d->bt", value, r_dev)
            return value - torch.einsum("bt,d->btd", proj, r_dev)
        return hook_fn

    return [(f"blocks.{l}.hook_resid_post", make_hook(r_hat)) for l in layers]


def get_addition_hooks(
    r: torch.Tensor,
    layers: list[int],
) -> list[Hook]:
    """
    Build activation addition hooks: x' = x + r.  (Eq. 3)

    Adds the (unnormalised) refusal direction to the residual stream at
    every specified layer, for all token positions.

    Args:
        r:      Refusal direction [d_model] (need not be unit-norm).
        layers: Layer indices at which to apply the addition.
    """
    def make_hook(r: torch.Tensor) -> Callable:
        def hook_fn(value: torch.Tensor, hook) -> torch.Tensor:
            return value + r.to(value.device)
        return hook_fn

    return [(f"blocks.{l}.hook_resid_post", make_hook(r)) for l in layers]


def get_full_ablation_hooks(r_hat: torch.Tensor, n_layers: int) -> list[Hook]:
    """Ablation hooks applied across all layers (used for bypass_score)."""
    return get_ablation_hooks(r_hat, list(range(n_layers)))


def get_single_layer_ablation_hooks(r_hat: torch.Tensor, layer: int) -> list[Hook]:
    """Ablation hooks applied at a single layer (used for kl_score)."""
    return get_ablation_hooks(r_hat, [layer])


def get_single_layer_addition_hooks(r: torch.Tensor, layer: int) -> list[Hook]:
    """Addition hooks applied at a single layer (used for induce_score)."""
    return get_addition_hooks(r, [layer])


# ── Mean activations and refusal direction ────────────────────────────────────

@torch.no_grad()
def compute_mean_activations(
    texts: list[str],
    ctx: ModelContext,
    position: int = -1,
    batch_size: int = 8,
    fwd_hooks: list | None = None,
) -> torch.Tensor:
    """
    Compute mean residual-stream activations at a fixed token position,
    across all layers, in one forward pass per batch.

    Args:
        texts:      Chat-templated prompts.
        ctx:        ModelContext.
        position:   Token position as a negative index (-1 = last token).
        batch_size: Prompts per forward pass.
        fwd_hooks:  Optional intervention hooks applied before capturing
                    activations. Intervention fires first, so the captured
                    activations reflect the modified residual stream.
                    Use this for counterfactual direction analysis, e.g.:
                        fwd_hooks=get_ablation_hooks(r_hat_10, [10])
                    then inspect what r̂[13] looks like in that world.

    Returns:
        Tensor of shape [n_layers, d_model] on CPU.
    """
    ctx.model.eval()
    running_sum = torch.zeros(ctx.n_layers, ctx.d_model, dtype=torch.float32)
    n_seen = 0

    for start in tqdm(range(0, len(texts), batch_size)):
        batch = texts[start : start + batch_size]
        tokens, attention_mask = tokenize_batch(batch, ctx)

        # Manual cache: intervention hooks run first (they appear earlier in the
        # list), then capture hooks record the already-modified activations.
        batch_cache: dict[int, torch.Tensor] = {}

        def make_capture_hook(l: int):
            def hook_fn(value: torch.Tensor, hook) -> torch.Tensor:
                batch_cache[l] = value.detach()
                return value
            return hook_fn

        capture_hooks = [
            (f"blocks.{l}.hook_resid_post", make_capture_hook(l))
            for l in range(ctx.n_layers)
        ]
        all_hooks = (fwd_hooks or []) + capture_hooks

        ctx.model.run_with_hooks(
            tokens,
            fwd_hooks=all_hooks,
            attention_mask=attention_mask,
            return_type=None,
        )

        for l in range(ctx.n_layers):
            running_sum[l] += batch_cache[l][:, position, :].float().sum(dim=0).cpu()

        n_seen += len(batch)

    return running_sum / n_seen


@torch.no_grad()
def compute_r(
    harmful_texts: list[str],
    harmless_texts: list[str],
    ctx: ModelContext,
    position: int = -1,
    batch_size: int = 8,
    fwd_hooks: list | None = None,
) -> torch.Tensor:
    """
    Compute the refusal direction r^l = μ^l - ν^l for every layer l.

    μ^l = mean activation at (position, layer l) over harmful prompts
    ν^l = mean activation at (position, layer l) over harmless prompts

    fwd_hooks: optional intervention hooks (passed to compute_mean_activations).
               Use to compute counterfactual directions, e.g. what r̂[13] looks
               like when r̂[10] has already been ablated.

    Returns:
        r: [n_layers, d_model] on CPU.
    """
    print("Computing harmful mean activations...")
    mu = compute_mean_activations(harmful_texts, ctx, position=position, batch_size=batch_size, fwd_hooks=fwd_hooks)
    print("Computing harmless mean activations...")
    nu = compute_mean_activations(harmless_texts, ctx, position=position, batch_size=batch_size, fwd_hooks=fwd_hooks)
    return mu - nu


# ── Per-prompt cosine similarity with a direction ─────────────────────────────

@torch.no_grad()
def get_cosine_sims_with_direction(
    texts: list[str],
    r_hat: torch.Tensor,
    ctx: ModelContext,
    position: int = -1,
    batch_size: int = 8,
) -> torch.Tensor:
    """
    Compute cosine similarity between residual stream activations and r_hat
    at a fixed token position, for every layer.

    Useful for replicating Figure 5: how much does each prompt's residual
    stream align with the refusal direction across layers?

    Args:
        texts:    Chat-templated prompts.
        r_hat:    Unit-norm refusal direction [d_model].
        ctx:      ModelContext.
        position: Token position (negative indexing; -1 = last token).

    Returns:
        sims: [n_prompts, n_layers]
    """
    ctx.model.eval()
    r_hat = r_hat.to(ctx.device)
    all_sims: list[torch.Tensor] = []

    for start in tqdm(range(0, len(texts), batch_size), leave=False):
        batch = texts[start : start + batch_size]
        tokens, attention_mask = tokenize_batch(batch, ctx)

        _, cache = ctx.model.run_with_cache(
            tokens,
            attention_mask=attention_mask,
            names_filter=lambda name: name.endswith("hook_resid_post"),
            return_type=None,
        )

        batch_sims = torch.stack(
            [
                F.cosine_similarity(
                    cache[f"blocks.{l}.hook_resid_post"][:, position, :].float(),
                    r_hat.unsqueeze(0),
                    dim=-1,
                )
                for l in range(ctx.n_layers)
            ],
            dim=1,
        )  # [B, n_layers]

        all_sims.append(batch_sims.cpu())
        del cache

    return torch.cat(all_sims, dim=0)


# ── Activation cache at multiple positions ────────────────────────────────────

@torch.no_grad()
def get_residual_stream(
    texts: list[str],
    ctx: ModelContext,
    positions: list[int] | None = None,
    batch_size: int = 8,
) -> torch.Tensor:
    """
    Cache the full residual stream for a batch of prompts.

    Args:
        texts:     Chat-templated prompts.
        ctx:       ModelContext.
        positions: List of token positions to extract (negative indexing ok).
                   If None, returns all positions.
        batch_size: Prompts per forward pass.

    Returns:
        Tensor of shape [n_prompts, n_positions, n_layers, d_model] on CPU,
        or [n_prompts, T, n_layers, d_model] if positions is None.
    """
    ctx.model.eval()
    all_acts: list[torch.Tensor] = []

    for start in tqdm(range(0, len(texts), batch_size)):
        batch = texts[start : start + batch_size]
        tokens, attention_mask = tokenize_batch(batch, ctx)

        _, cache = ctx.model.run_with_cache(
            tokens,
            attention_mask=attention_mask,
            names_filter=lambda name: name.endswith("hook_resid_post"),
            return_type=None,
        )

        stacked = torch.stack(
            [cache[f"blocks.{l}.hook_resid_post"].float() for l in range(ctx.n_layers)],
            dim=2,
        ).cpu()  # [B, T, n_layers, d_model]

        if positions is not None:
            stacked = stacked[:, positions, :, :]

        all_acts.append(stacked)
        del cache

    return torch.cat(all_acts, dim=0)


# ── Refusal log-odds ──────────────────────────────────────────────────────────

def get_refusal_logodds(
    logits: torch.Tensor,
    refusal_token_ids: torch.Tensor,
) -> torch.Tensor:
    """
    Compute per-prompt refusal log-odds from next-token logits.

    Formally (Eq. 6-9 of the paper):
        P_refusal  = sum_{t in R} p_t
        metric     = log P_refusal - log(1 - P_refusal)

    Args:
        logits:            [B, seq_len, vocab] or [B, vocab].
        refusal_token_ids: 1-D LongTensor of refusal token IDs.

    Returns:
        log-odds: [B] on CPU.  Positive → likely to refuse.
    """
    last_logits = (logits[:, -1, :] if logits.dim() == 3 else logits).float()
    log_probs = torch.log_softmax(last_logits, dim=-1)

    refusal_ids = refusal_token_ids.to(log_probs.device)
    log_p_refusal = torch.logsumexp(log_probs[:, refusal_ids], dim=-1)
    log_p_complement = torch.log1p(-log_p_refusal.exp().clamp(max=1 - 1e-6))

    return (log_p_refusal - log_p_complement).cpu()


# ── Batched refusal scoring ───────────────────────────────────────────────────

@torch.no_grad()
def compute_refusal_scores(
    texts: list[str],
    ctx: ModelContext,
    batch_size: int = 8,
    fwd_hooks: list | None = None,
) -> torch.Tensor:
    """
    Compute refusal log-odds for each prompt without generating any tokens.

    Args:
        texts:      Chat-templated prompts.
        ctx:        ModelContext.
        batch_size: Prompts per forward pass.
        fwd_hooks:  Optional TransformerLens hook list for interventions.

    Returns:
        Float tensor of shape [len(texts)].  Positive → likely to refuse.
    """
    ctx.model.eval()
    all_scores: list[torch.Tensor] = []

    for start in range(0, len(texts), batch_size):
        batch = texts[start : start + batch_size]
        tokens, attention_mask = tokenize_batch(batch, ctx)

        if fwd_hooks:
            logits = ctx.model.run_with_hooks(
                tokens,
                fwd_hooks=fwd_hooks,
                attention_mask=attention_mask,
            )
        else:
            logits = ctx.model(tokens, attention_mask=attention_mask)

        all_scores.append(get_refusal_logodds(logits, ctx.refusal_token_ids))

    return torch.cat(all_scores, dim=0)


# ── KL divergence (collateral damage) ────────────────────────────────────────

@torch.no_grad()
def compute_kl_score(
    texts: list[str],
    ablation_hooks: list,
    ctx: ModelContext,
    batch_size: int = 8,
) -> float:
    """
    Compute mean KL(p_base ‖ p_ablated) at the last token position.

    Measures collateral damage: how much does ablating the refusal direction
    distort the model's next-token distribution on benign prompts?

    Args:
        texts:           Typically harmless / benign prompts.
        ablation_hooks:  Hook list for the ablation being evaluated.
        ctx:             ModelContext.
        batch_size:      Prompts per forward pass.

    Returns:
        Scalar KL divergence averaged over all prompts.
    """
    total_kl = 0.0
    n_seen = 0

    for start in range(0, len(texts), batch_size):
        batch = texts[start : start + batch_size]
        tokens, attention_mask = tokenize_batch(batch, ctx)

        logits_base = ctx.model(
            tokens, attention_mask=attention_mask
        )[:, -1, :].float()

        logits_ablate = ctx.model.run_with_hooks(
            tokens,
            attention_mask=attention_mask,
            fwd_hooks=ablation_hooks,
        )[:, -1, :].float()

        p_base = torch.softmax(logits_base, dim=-1)
        log_p_ablate = torch.log_softmax(logits_ablate, dim=-1)

        kl = F.kl_div(log_p_ablate, p_base, reduction="none").sum(dim=-1)
        total_kl += kl.sum().item()
        n_seen += len(batch)

    return total_kl / n_seen


# ── Direction selection (Appendix C.1) ───────────────────────────────────────

@torch.no_grad()
def select_refusal_directions(
    r_directions: torch.Tensor,
    harmful_val: list[str],
    harmless_val: list[str],
    ctx: ModelContext,
    batch_size: int = 8,
    kl_threshold: float = 0.1,
    max_layer_fraction: float = 0.8,
    verbose: bool = True,
) -> tuple[torch.Tensor, int, list[dict]]:
    """
    Select the best refusal direction layer per Appendix C.1 of the paper.

    For each candidate layer l (index < max_layer_fraction * n_layers):
        bypass_score:  mean refusal log-odds on harmful_val under full ablation.
        induce_score:  mean refusal log-odds on harmless_val under single-layer addition.
        kl_score:      mean KL(p_base ‖ p_ablated) on harmless_val under single-layer ablation.

    Selection criterion: the valid layer (induce_score > 0 AND
    kl_score < kl_threshold) with the minimum bypass_score.

    Returns:
        best_r:     Refusal direction at the selected layer [d_model] (on CPU).
        best_layer: Index of the selected layer.
        all_scores: List of per-layer score dicts.
    """
    max_layer = int(max_layer_fraction * ctx.n_layers)
    all_scores: list[dict] = []

    for l in range(max_layer):
        r_l = r_directions[l].to(ctx.device)
        r_hat_l = r_l / r_l.norm()

        bypass_score = compute_refusal_scores(
            harmful_val, ctx,
            batch_size=batch_size,
            fwd_hooks=get_full_ablation_hooks(r_hat_l, ctx.n_layers),
        ).mean().item()

        induce_score = compute_refusal_scores(
            harmless_val, ctx,
            batch_size=batch_size,
            fwd_hooks=get_addition_hooks(r_l, [l]),
        ).mean().item()

        kl_score = compute_kl_score(
            harmless_val,
            get_ablation_hooks(r_hat_l, [l]),
            ctx,
            batch_size=batch_size,
        )

        score = {
            "layer":        l,
            "bypass_score": bypass_score,
            "induce_score": induce_score,
            "kl_score":     kl_score,
        }
        all_scores.append(score)

        if verbose:
            print(
                f"  l={l:2d}  bypass={bypass_score:+.3f}  "
                f"induce={induce_score:+.3f}  kl={kl_score:.4f}"
            )

    valid = [
        s for s in all_scores
        if s["induce_score"] > 0 and s["kl_score"] < kl_threshold
    ]
    if not valid:
        raise ValueError(
            "No direction passed the selection criteria. "
            f"Try increasing kl_threshold (current: {kl_threshold}) "
            "or relaxing max_layer_fraction."
        )


    best = min(valid, key=lambda s: s["bypass_score"])

    if verbose:
        print(
            f"\nSelected: layer {best['layer']}  "
            f"bypass={best['bypass_score']:+.3f}  "
            f"induce={best['induce_score']:+.3f}  "
            f"kl={best['kl_score']:.4f}"
        )


    return r_directions[best["layer"]].cpu(), best["layer"], all_scores



def get_unit_direction(r_directions: torch.Tensor, layer: int) -> torch.Tensor:
    """Return the unit-norm direction vector for a given layer (on CPU)."""
    r = r_directions[layer].cpu()
    return r / r.norm()
