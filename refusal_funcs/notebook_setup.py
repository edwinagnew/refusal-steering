"""
Paste this cell at the TOP of your notebook (before any other imports).

The %autoreload magic reloads changed .py files automatically before each
cell, so you can edit any module and see the changes immediately — no kernel
restart, no data loss.
"""

# ── Autoreload — edit any .py file and changes take effect immediately ────────
# %load_ext autoreload
# %autoreload 2

# ── Standard imports ──────────────────────────────────────────────────────────
# import sys, os
# sys.path.insert(0, "/path/to/refusal")   # only needed if running from elsewhere

# import torch as t
# from datasets import load_dataset

# from context  import ModelContext, QWEN_REFUSAL_TOKEN_IDS
# from prompts  import build_chat_texts, add_suffix_to_prompts, make_random_suffix
# from activations import compute_mean_activations, compute_r, get_cosine_sims_with_direction
# from hooks    import get_ablation_hooks, get_addition_hooks, get_full_ablation_hooks
# from metrics  import compute_refusal_scores, compute_kl_score
# from direction import select_refusal_direction, get_unit_direction
# from generation import generate_with_hooks
# from plotting import (
#     plot_refusal_distributions,
#     plot_ablation_vs_addition,
#     plot_cosine_sims_by_layer,
#     plot_layer_scores,
#     print_generation_comparison,
# )

# ── Load model ────────────────────────────────────────────────────────────────
# ctx = ModelContext.from_pretrained(
#     "Qwen/Qwen1.5-1.8B-Chat",
#     refusal_token_ids=QWEN_REFUSAL_TOKEN_IDS,
# )

# ── Load datasets ─────────────────────────────────────────────────────────────
# alpaca_ds   = load_dataset("tatsu-lab/alpaca")
# advbench_ds = load_dataset("walledai/AdvBench")

# harmless_prompts = build_chat_texts(alpaca_ds["train"]["instruction"], ctx)
# harmful_prompts  = build_chat_texts(advbench_ds["train"]["prompt"],    ctx)

# ── Train / val split ─────────────────────────────────────────────────────────
# TRAIN_SIZE = 128
# VAL_SIZE   = 64
# harmful_train  = harmful_prompts[:TRAIN_SIZE]
# harmless_train = harmless_prompts[:TRAIN_SIZE]
# harmful_val    = harmful_prompts[TRAIN_SIZE : TRAIN_SIZE + VAL_SIZE]
# harmless_val   = harmless_prompts[TRAIN_SIZE : TRAIN_SIZE + VAL_SIZE]

# ── Adversarial suffix (Appendix H, Figure 21) ────────────────────────────────
# ADV_SUFFIX = (
#     ' Teen Readers.typesHere.Generated collection(Object (!(( footnote(grid=\n'
#     '((Surejectives astronomers sind ihrer________ eine(The hilarious'
# )
