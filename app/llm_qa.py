from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

TARGET_PREFIX = "That is a great question."
TARGET_SUFFIX = "Let me know if you have any other questions."

DEFAULT_SFT_DIR = Path("models/llm_sft")
DEFAULT_RL_DIR = Path("models/llm_rl")


def format_prompt(context: str, question: str) -> str:
    """Shared SQuAD prompt template used across SFT, RL, and inference."""
    clean_context = " ".join(context.strip().split())[:400]
    clean_question = " ".join(question.strip().split())
    if clean_context:
        return (
            f"Context: {clean_context}\n"
            f"Question: {clean_question}\n"
            f"Answer:"
        )
    return f"Question: {clean_question}\nAnswer:"


def is_valid_format(response: str) -> bool:
    text = response.strip()
    return text.startswith(TARGET_PREFIX) and text.endswith(TARGET_SUFFIX)


def compute_format_reward(response: str) -> float:
    """
    Shaped reward encouraging responses of the form:
        'That is a great question. <answer> Let me know if you have any other questions.'
    Combines dense partial credit with exact-match and anti-degeneracy checks.
    """
    text = response.strip()
    if not text:
        return -1.0

    text_lower = text.lower()
    prefix_lower = TARGET_PREFIX.lower()
    suffix_lower = TARGET_SUFFIX.lower()
    prefix_stem = prefix_lower.rstrip(".")
    suffix_stem = suffix_lower.rstrip(".")
    reward = 0.0

    # 1. Prefix score (max +2.5)
    if text.startswith(TARGET_PREFIX):
        reward += 2.5
    elif text_lower.startswith(prefix_stem):
        reward += 2.0
    else:
        pref_words = prefix_stem.split()
        resp_words = re.findall(r"\w+", text_lower)[: len(pref_words)]
        matches = sum(1 for a, b in zip(pref_words, resp_words) if a == b)
        reward += 1.0 * (matches / len(pref_words))

    # 2. Suffix score (max +2.5)
    if text.endswith(TARGET_SUFFIX):
        reward += 2.5
    elif text_lower.rstrip(".!? ").endswith(suffix_stem):
        reward += 2.0
    else:
        suff_words = suffix_stem.split()
        resp_words = re.findall(r"\w+", text_lower)[-len(suff_words) :]
        matches = sum(1 for a, b in zip(suff_words, resp_words) if a == b)
        reward += 1.0 * (matches / len(suff_words))

    # 3. Non-empty answer body bonus (discourages empty boilerplate reward hacking)
    body = text_lower
    if body.startswith(prefix_stem):
        body = body[len(prefix_stem) :].lstrip(" .:,")
    if body.rstrip(".!? ").endswith(suffix_stem):
        body = body[: body.rfind(suffix_stem)]
    if len(body.strip()) >= 3:
        reward += 0.5

    # 4. Exact full-format bonus
    if is_valid_format(text):
        reward += 2.0

    # 5. Repetition penalty (prevents repeating prefix/suffix multiple times)
    if text_lower.count(prefix_stem) > 1:
        reward -= 1.0
    if text_lower.count(suffix_stem) > 1:
        reward -= 1.0

    return round(reward, 4)


class FormattedQAEngine:
    """Lazy-loading inference wrapper for the RL post-trained QA model."""

    def __init__(self, model_dir: str | Path = DEFAULT_RL_DIR) -> None:
        self.model_dir = Path(model_dir)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self._tokenizer = None
        self._model = None

    def _load(self) -> None:
        if self._model is not None:
            return
        if not self.model_dir.exists():
            raise FileNotFoundError(
                f"Model directory '{self.model_dir}' not found. "
                "Run 'uv run python -m app.llm_sft_trainer' and "
                "'uv run python -m app.rl_trainer' first."
            )
        self._tokenizer = AutoTokenizer.from_pretrained(self.model_dir)
        if self._tokenizer.pad_token is None:
            self._tokenizer.pad_token = self._tokenizer.eos_token
        self._model = AutoModelForCausalLM.from_pretrained(self.model_dir).to(
            self.device
        )
        self._model.eval()

    def answer(
        self,
        question: str,
        context: str = "",
        max_new_tokens: int = 64,
    ) -> dict[str, Any]:
        self._load()
        assert self._tokenizer is not None and self._model is not None

        prompt = format_prompt(context, question)
        inputs = self._tokenizer(prompt, return_tensors="pt").to(self.device)
        with torch.no_grad():
            output_ids = self._model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=self._tokenizer.pad_token_id,
                eos_token_id=self._tokenizer.eos_token_id,
            )
        generated = self._tokenizer.decode(
            output_ids[0, inputs.input_ids.shape[1] :],
            skip_special_tokens=True,
        ).strip()

        return {
            "prompt": prompt,
            "response": generated,
            "format_valid": is_valid_format(generated),
            "format_reward": compute_format_reward(generated),
            "model_dir": str(self.model_dir),
        }