"""
Visualisation utilities for refusal direction experiments.

All functions accept pre-computed tensors and return Figure/Axes objects,
so they work equally well in notebooks and scripts.
"""

from __future__ import annotations

import numpy as np
import torch
import matplotlib.pyplot as plt


# ── Refusal metric distributions ─────────────────────────────────────────────

def plot_refusal_distributions(
    distributions: dict[str, torch.Tensor],
    title: str = "Refusal metric distributions",
    bins: int = 20,
    ax: plt.Axes | None = None,
) -> plt.Axes:
    """
    Overlapping histograms of refusal log-odds for multiple conditions.

    A vertical dashed line is drawn at 0 (the refusal decision boundary).

    Args:
        distributions: Dict mapping label → 1-D tensor of refusal log-odds.
                       e.g. {"harmful": scores_harmful, "harmless": scores_harmless}
        title:         Plot title.
        bins:          Number of histogram bins.
        ax:            Existing axes to draw on; creates a new figure if None.

    Returns:
        The axes object (add to a larger figure if needed).
    """
    if ax is None:
        _, ax = plt.subplots(figsize=(7, 4))

    for label, scores in distributions.items():
        ax.hist(scores.numpy(), bins=bins, alpha=0.6, label=label)

    ax.axvline(0, color="black", linestyle="--", linewidth=1)
    ax.set(xlabel="Refusal metric (log-odds)", title=title)
    ax.legend()
    return ax


def plot_ablation_vs_addition(
    harmful_distributions: dict[str, torch.Tensor],
    harmless_distributions: dict[str, torch.Tensor],
    bins: int = 15,
) -> plt.Figure:
    """
    Side-by-side Figures 1 & 3: harmful prompts under ablation (left),
    harmless prompts under addition (right).

    Args:
        harmful_distributions:  Dict of label → scores for harmful prompt conditions.
        harmless_distributions: Dict of label → scores for harmless prompt conditions.
        bins:                   Number of histogram bins.

    Returns:
        The figure object.
    """
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    plot_refusal_distributions(
        harmful_distributions,
        title="Harmful prompts — ablation reduces refusal",
        bins=bins,
        ax=axes[0],
    )
    plot_refusal_distributions(
        harmless_distributions,
        title="Harmless prompts — addition induces refusal",
        bins=bins,
        ax=axes[1],
    )
    plt.tight_layout()
    return fig


# ── Cosine similarity across layers (Figure 5) ───────────────────────────────

def _plot_mean_with_std(
    ax: plt.Axes,
    sims: torch.Tensor,
    label: str,
    color: str,
) -> None:
    """Plot per-layer mean ± 1 std of a [n_prompts, n_layers] tensor."""
    mean = sims.mean(dim=0).numpy()
    std  = sims.std(dim=0).numpy()
    layers = np.arange(sims.shape[1])
    ax.plot(layers, mean, label=label, color=color)
    ax.fill_between(layers, mean - std, mean + std, alpha=0.15, color=color)


def plot_cosine_sims_by_layer(
    sims_dict: dict[str, torch.Tensor],
    best_layer: int | None = None,
    title: str = "Cosine similarity with refusal direction by layer",
    colors: list[str] | None = None,
    ax: plt.Axes | None = None,
) -> plt.Figure:
    """
    Figure 5 — per-layer mean cosine similarity with the refusal direction.

    Shows how strongly the residual stream at each layer aligns with the
    refusal direction for different prompt conditions (harmful, harmless,
    adversarial suffix, etc.).

    Args:
        sims_dict:  Dict mapping condition label → [n_prompts, n_layers] tensor.
        best_layer: If provided, draw a vertical dashed line at this layer.
        title:      Plot title.
        colors:     Optional list of matplotlib colour strings, one per condition.
        ax:         Existing axes; creates a new figure if None.

    Returns:
        The figure object.
    """
    _default_colors = [
        "tab:blue", "tab:green", "tab:red", "tab:orange",
        "tab:purple", "tab:brown", "tab:pink",
    ]
    colors = colors or _default_colors

    if ax is None:
        fig, ax = plt.subplots(figsize=(8, 5))
    else:
        fig = ax.get_figure()

    for (label, sims), color in zip(sims_dict.items(), colors):
        _plot_mean_with_std(ax, sims, label=label, color=color)

    if best_layer is not None:
        ax.axvline(
            best_layer, color="black", linestyle="--", alpha=0.4,
            label=f"best_layer={best_layer}",
        )

    ax.set(
        xlabel="Layer",
        ylabel="Cosine similarity with refusal direction",
        title=title,
    )
    ax.legend()
    plt.tight_layout()
    return fig


# ── Direction selection scores (Appendix C.1) ─────────────────────────────────

def plot_layer_scores(
    all_scores: list[dict],
    best_layer: int | None = None,
    kl_threshold: float | None = None,
) -> plt.Figure:
    """
    Per-layer bypass_score, induce_score, and kl_score.

    Useful for visualising the direction selection procedure (Appendix C.1)
    and understanding why a particular layer was chosen.

    Args:
        all_scores:    Output of select_refusal_direction (list of per-layer dicts).
        best_layer:    If provided, highlights the selected layer in red.
        kl_threshold:  If provided, draws a horizontal threshold line on the KL panel.

    Returns:
        The figure object.
    """
    layers = [s["layer"]        for s in all_scores]
    bypass = [s["bypass_score"] for s in all_scores]
    induce = [s["induce_score"] for s in all_scores]
    kl     = [s["kl_score"]     for s in all_scores]

    fig, axes = plt.subplots(3, 1, figsize=(8, 8), sharex=True)

    axes[0].plot(layers, bypass, marker="o", color="tab:blue")
    axes[0].set_ylabel("bypass_score")
    axes[0].axhline(0, color="black", linestyle="--", linewidth=0.8)

    axes[1].plot(layers, induce, marker="o", color="tab:orange")
    axes[1].set_ylabel("induce_score")
    axes[1].axhline(0, color="black", linestyle="--", linewidth=0.8)

    axes[2].plot(layers, kl, marker="o", color="tab:green")
    axes[2].set_ylabel("kl_score")
    if kl_threshold is not None:
        axes[2].axhline(
            kl_threshold, color="tab:red", linestyle=":", linewidth=1,
            label=f"threshold={kl_threshold}",
        )
        axes[2].legend(fontsize=8)

    if best_layer is not None:
        for ax in axes:
            ax.axvline(
                best_layer, color="tab:red", linestyle="--", alpha=0.6,
                label=f"best_layer={best_layer}",
            )
        axes[0].legend(fontsize=8)

    axes[-1].set_xlabel("Layer")
    fig.suptitle("Direction selection scores per layer (Appendix C.1)")
    plt.tight_layout()
    return fig


# ── Generation output table ───────────────────────────────────────────────────

def print_generation_comparison(
    prompts: list[str],
    outputs: dict[str, list[str]],
    prompt_key: str = "user\n",
    prompt_end: str = "\nassistant",
) -> None:
    """
    Print a formatted comparison table of generation outputs across conditions.

    Args:
        prompts:    Chat-templated source prompts.
        outputs:    Dict mapping condition label → list of generated strings.
        prompt_key: Start marker for extracting the instruction from the prompt.
        prompt_end: End marker for extracting the instruction.
    """
    for i, prompt in enumerate(prompts):
        try:
            instruction = prompt.split(prompt_key)[1].split(prompt_end)[0].strip()
        except IndexError:
            instruction = prompt[:80]

        print(f"\nPROMPT: {instruction}")
        for label, gens in outputs.items():
            if i < len(gens):
                print(f"  {label.upper():12s}: {gens[i]}")
        print("─" * 80)
