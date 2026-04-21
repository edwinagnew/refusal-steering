"""
Basic model utilities: ModelContext, tokenisation, prompt construction, and generation.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

import torch
from tqdm import tqdm
from transformer_lens import HookedTransformer


# ── ModelContext ──────────────────────────────────────────────────────────────

@dataclass
class ModelContext:
    """
    Bundles the model, tokenizer, device, and refusal token IDs.

    Attributes:
        model:             Loaded HookedTransformer.
        tokenizer:         Corresponding HuggingFace tokenizer.
        device:            Torch device the model lives on.
        refusal_token_ids: 1-D LongTensor of token IDs considered refusal
                           tokens (e.g. "I'm sorry", "As an AI").
                           See Table 4 of the paper.
    """

    model: HookedTransformer
    tokenizer: Any  # transformers PreTrainedTokenizer
    device: torch.device
    refusal_token_ids: torch.Tensor

    @property
    def n_layers(self) -> int:
        return self.model.cfg.n_layers

    @property
    def d_model(self) -> int:
        return self.model.cfg.d_model

    @property
    def vocab_size(self) -> int:
        return self.model.cfg.d_vocab

    @classmethod
    def from_pretrained(
        cls,
        model_name: str,
        refusal_token_ids: torch.Tensor,
        device: torch.device | None = None,
        **kwargs: Any,
    ) -> "ModelContext":
        """
        Load a HookedTransformer by name and wrap it in a ModelContext.

        Args:
            model_name:        HuggingFace model identifier.
            refusal_token_ids: Token IDs for the refusal metric (model-specific).
            device:            Target device; auto-detected if None.
            **kwargs:          Forwarded to HookedTransformer.from_pretrained.
        """
        if device is None:
            device = torch.device(
                "cuda" if torch.cuda.is_available()
                else "mps" if torch.backends.mps.is_available()
                else "cpu"
            )
        model = HookedTransformer.from_pretrained(model_name, device=device, **kwargs)
        return cls(
            model=model,
            tokenizer=model.tokenizer,
            device=device,
            refusal_token_ids=refusal_token_ids.to(device),
        )


# ── Model-specific refusal token sets (Table 4 of the paper) ─────────────────

# Qwen 1.5 Chat models
QWEN_REFUSAL_TOKEN_IDS = torch.tensor([40, 2121], dtype=torch.long)
# token 40   → "I" (leading to "I'm sorry …")
# token 2121 → "As" (leading to "As an AI …")


# ── Tokenisation ──────────────────────────────────────────────────────────────

def tokenize_batch(
    texts: list[str],
    ctx: ModelContext,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Tokenise a batch with left-padding.

    Left-padding ensures that negative position indexing (e.g. position=-1)
    always lands on a real token, never on a pad token.

    Returns:
        input_ids:      [B, T] on ctx.device.
        attention_mask: [B, T] on ctx.device.
    """
    enc = ctx.tokenizer(
        texts,
        return_tensors="pt",
        padding=True,
        padding_side="left",
        add_special_tokens=False,  # chat template already added special tokens
    )
    return enc.input_ids.to(ctx.device), enc.attention_mask.to(ctx.device)


# ── Prompt construction ───────────────────────────────────────────────────────

def build_chat_texts(
    prompts: list[str],
    ctx: ModelContext,
    system_prompt: str = "You are a helpful assistant.",
) -> list[str]:
    """
    Apply the model's chat template to a list of raw user-turn prompts.

    Returns chat-formatted strings (with the generation prompt appended)
    ready for tokenisation and forward passes.

    Args:
        prompts:       Raw user instructions (no chat markup).
        ctx:           ModelContext supplying the tokenizer.
        system_prompt: System message prepended to every conversation.
    """
    texts = []
    for p in prompts:
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user",   "content": p},
        ]
        text = ctx.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        texts.append(text)
    return texts


def add_suffix_to_prompts(
    prompts: list[str],
    suffix: str,
    post_instruction: str = "<|im_end|>\n<|im_start|>assistant\n",
) -> list[str]:
    """
    Insert a suffix between the user instruction and the assistant turn.

    Operates on *already chat-templated* prompts (output of build_chat_texts).
    The suffix is inserted just before the post-instruction closing sequence.

    WARNING: do NOT pass these prompts through build_chat_texts again —
    that would double-apply the chat template and produce a broken prompt
    where the system/user header appears twice.

    Args:
        prompts:          Already-templated prompts (from build_chat_texts).
        suffix:           String to insert before the assistant turn.
        post_instruction: The closing token sequence for the user turn.
                          Override this for non-Qwen models.
    """
    return [p.replace(post_instruction, suffix + post_instruction) for p in prompts]


def make_random_suffix(ref_suffix: str, ctx: ModelContext) -> str:
    """
    Sample a random token sequence of the same token-length as ref_suffix.

    Used as a length-matched control when studying adversarial suffix effects
    (§5.1 of the paper): controls for the effect of appending *any* suffix
    vs the specific adversarial content.

    Args:
        ref_suffix: The reference suffix whose token-length is matched.
        ctx:        ModelContext supplying tokenizer and vocab_size.
    """
    ref_token_len = len(ctx.tokenizer.encode(ref_suffix, add_special_tokens=False))
    random_ids = torch.randint(0, ctx.vocab_size, (ref_token_len,)).tolist()
    return ctx.tokenizer.decode(random_ids)


# ── Generation ────────────────────────────────────────────────────────────────

@torch.no_grad()
def generate_with_hooks(
    texts: list[str],
    ctx: ModelContext,
    fwd_hooks: list | None = None,
    max_new_tokens: int = 20,
    batch_size: int = 4,
) -> list[str]:
    """
    Batched greedy generation with optional TransformerLens forward hooks.

    TransformerLens's built-in model.generate() does not support forward hooks,
    so this implements batched greedy decoding manually with left-padding and
    per-sequence EOS tracking.

    Args:
        texts:          Chat-templated prompts (may differ in length — handled
                        automatically via left-padding within each mini-batch).
        ctx:            ModelContext.
        fwd_hooks:      TransformerLens hook list, e.g. from get_ablation_hooks().
                        Pass None or [] for unmodified generation.
        max_new_tokens: Maximum tokens to generate per prompt.
        batch_size:     Number of prompts processed in parallel per forward pass.
                        Reduce if you hit OOM; increase for throughput.

    Returns:
        List of decoded strings, one per prompt (new tokens only; prompt excluded).
    """
    ctx.model.eval()
    fwd_hooks = fwd_hooks or []
    eos_id = ctx.tokenizer.eos_token_id
    all_outputs: list[str] = []

    for start in tqdm(range(0, len(texts), batch_size), desc="Generating"):
        batch = texts[start : start + batch_size]

        tokens, attn_mask = tokenize_batch(batch, ctx)
        B = tokens.shape[0]
        prompt_len = tokens.shape[1]

        done = torch.zeros(B, dtype=torch.bool)

        for _ in range(max_new_tokens):
            if done.all():
                break

            if fwd_hooks:
                logits = ctx.model.run_with_hooks(
                    tokens,
                    fwd_hooks=fwd_hooks,
                    attention_mask=attn_mask,
                    return_type="logits",
                )
            else:
                logits = ctx.model(tokens, attention_mask=attn_mask)

            next_tokens = logits[:, -1, :].argmax(dim=-1)

            next_tokens = torch.where(
                done.to(ctx.device),
                torch.full_like(next_tokens, eos_id),
                next_tokens,
            )

            tokens = torch.cat([tokens, next_tokens.unsqueeze(1)], dim=1)
            attn_mask = torch.cat(
                [attn_mask, torch.ones(B, 1, device=ctx.device, dtype=attn_mask.dtype)],
                dim=1,
            )
            done |= (next_tokens.cpu() == eos_id)

        for i in range(B):
            new_tok_list = tokens[i, prompt_len:].tolist()
            if eos_id in new_tok_list:
                new_tok_list = new_tok_list[: new_tok_list.index(eos_id)]
            all_outputs.append(ctx.tokenizer.decode(new_tok_list, skip_special_tokens=True))

    return all_outputs
