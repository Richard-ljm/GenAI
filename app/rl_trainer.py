from __future__ import annotations

import argparse
import copy
from pathlib import Path

import torch
import torch.nn.functional as F
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

from app.llm_qa import (
    DEFAULT_RL_DIR,
    DEFAULT_SFT_DIR,
    TARGET_PREFIX,
    TARGET_SUFFIX,
    compute_format_reward,
    format_prompt,
    is_valid_format,
)


def load_squad_items(n_train: int = 200, n_eval: int = 5):
    ds = load_dataset("rajpurkar/squad", split=f"train[:{n_train + n_eval}]")
    train_items = [
        (format_prompt(ex["context"], ex["question"]), ex["answers"]["text"][0])
        for ex in ds.select(range(n_train))
    ]
    eval_items = [
        (format_prompt(ex["context"], ex["question"]), ex["answers"]["text"][0])
        for ex in ds.select(range(n_train, n_train + n_eval))
    ]
    return train_items, eval_items


def warmstart_format(
    policy,
    tokenizer,
    train_items: list[tuple[str, str]],
    optimizer,
    device: str,
    n_examples: int = 32,
) -> None:
    """Brief format warm-start so RL rollouts immediately see reward variance."""
    policy.train()
    for prompt, answer in train_items[:n_examples]:
        target = f" {TARGET_PREFIX} {answer.strip()}. {TARGET_SUFFIX}"
        prompt_ids = tokenizer.encode(prompt, add_special_tokens=False)
        target_ids = tokenizer.encode(target, add_special_tokens=False) + [
            tokenizer.eos_token_id
        ]

        full_ids = torch.tensor([prompt_ids + target_ids], dtype=torch.long, device=device)
        labels = torch.tensor(
            [[-100] * len(prompt_ids) + target_ids], dtype=torch.long, device=device
        )

        loss = policy(input_ids=full_ids, labels=labels).loss
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
        optimizer.step()


def build_completion_mask(completion_ids: torch.Tensor, eos_id: int) -> torch.Tensor:
    """Marks tokens up to and including the first EOS token as active (1.0)."""
    is_eos = completion_ids == eos_id
    eos_cumsum = torch.cumsum(is_eos.int(), dim=1)
    mask = (eos_cumsum == 0) | (is_eos & (eos_cumsum == 1))
    return mask.float()


def get_completion_logprobs(
    model,
    full_ids: torch.Tensor,
    full_attn_mask: torch.Tensor,
    prompt_len: int,
) -> torch.Tensor:
    logits = model(input_ids=full_ids, attention_mask=full_attn_mask).logits
    shift_logits = logits[:, prompt_len - 1 : -1, :]
    shift_labels = full_ids[:, prompt_len:]
    log_probs = F.log_softmax(shift_logits, dim=-1)
    return log_probs.gather(-1, shift_labels.unsqueeze(-1)).squeeze(-1)


def evaluate_model(model, tokenizer, eval_items, device: str, max_new_tokens: int, tag: str):
    model.eval()
    rewards = []
    valid_count = 0
    print(f"\n--- {tag} ---")
    for idx, (prompt, gold) in enumerate(eval_items, start=1):
        inp = tokenizer(prompt, return_tensors="pt").to(device)
        with torch.no_grad():
            out = model.generate(
                **inp,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
        gen = tokenizer.decode(out[0, inp.input_ids.shape[1] :], skip_special_tokens=True).strip()
        r = compute_format_reward(gen)
        ok = is_valid_format(gen)
        rewards.append(r)
        valid_count += int(ok)
        print(f"[{idx}] Gold: {gold}")
        print(f"    Pred: {gen}")
        print(f"    Reward: {r:.2f} | Exact Format: {ok}")
    mean_r = sum(rewards) / max(1, len(rewards))
    print(f"[{tag} Summary] Mean Reward: {mean_r:.2f} | Exact Format: {valid_count}/{len(eval_items)}\n")


def train_rl(
    sft_dir: str | Path = DEFAULT_SFT_DIR,
    output_dir: str | Path = DEFAULT_RL_DIR,
    num_steps: int = 80,
    group_size: int = 4,
    max_new_tokens: int = 64,
    lr: float = 1e-5,
    kl_coef: float = 0.05,
    warmstart_examples: int = 32,
    seed: int = 42,
) -> Path:
    torch.manual_seed(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    sft_path = Path(sft_dir)
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    model_source = str(sft_path) if sft_path.exists() else str(sft_dir)
    if not sft_path.exists() and str(sft_dir) == str(DEFAULT_SFT_DIR):
        raise FileNotFoundError(
            f"SFT checkpoint '{sft_path}' not found. "
            "Run 'uv run python -m app.llm_sft_trainer' first, "
            "or pass --sft-dir gpt2 to test from base GPT-2."
        )

    print(f"[RL] Device: {device} | Loading policy from: {model_source}")
    tokenizer = AutoTokenizer.from_pretrained(model_source)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    policy = AutoModelForCausalLM.from_pretrained(model_source).to(device)
    ref_model = copy.deepcopy(policy).eval()
    for p in ref_model.parameters():
        p.requires_grad = False

    train_items, eval_items = load_squad_items(n_train=max(100, num_steps), n_eval=5)

    # Baseline outputs before RL post-training
    evaluate_model(policy, tokenizer, eval_items, device, max_new_tokens, tag="BEFORE RL")

    optimizer = torch.optim.AdamW(policy.parameters(), lr=lr)

    if warmstart_examples > 0:
        print(f"[RL] Running brief format warm-start ({warmstart_examples} examples)...")
        warmstart_format(policy, tokenizer, train_items, optimizer, device, warmstart_examples)

    print(f"[RL] Starting GRPO-style REINFORCE + KL training for {num_steps} steps...")
    for step in range(1, num_steps + 1):
        prompt, _ = train_items[(step - 1) % len(train_items)]
        inputs = tokenizer([prompt] * group_size, return_tensors="pt", padding=True).to(device)
        prompt_len = inputs.input_ids.shape[1]

        policy.eval()
        with torch.no_grad():
            full_ids = policy.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=True,
                temperature=0.85,
                top_p=0.95,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )

        completion_ids = full_ids[:, prompt_len:]
        completions = tokenizer.batch_decode(completion_ids, skip_special_tokens=True)

        rewards = torch.tensor(
            [compute_format_reward(c) for c in completions],
            dtype=torch.float32,
            device=device,
        )
        if rewards.std() > 1e-6:
            advantages = (rewards - rewards.mean()) / (rewards.std() + 1e-8)
        else:
            advantages = rewards - rewards.mean()

        comp_mask = build_completion_mask(completion_ids, tokenizer.eos_token_id)
        full_attn_mask = torch.cat([inputs.attention_mask, comp_mask.long()], dim=1)

        policy.train()
        log_probs = get_completion_logprobs(policy, full_ids, full_attn_mask, prompt_len)
        with torch.no_grad():
            ref_log_probs = get_completion_logprobs(ref_model, full_ids, full_attn_mask, prompt_len)

        log_ratio = torch.clamp(ref_log_probs - log_probs, -10.0, 10.0)
        kl = torch.exp(log_ratio) - log_ratio - 1.0

        denom = comp_mask.sum().clamp(min=1.0)
        pg_loss = -(advantages.unsqueeze(-1) * log_probs * comp_mask).sum()
        kl_loss = (kl * comp_mask).sum()
        loss = (pg_loss + kl_coef * kl_loss) / denom

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
        optimizer.step()

        if step % 10 == 0 or step == num_steps:
            print(
                f"[RL] Step {step:3d}/{num_steps} | "
                f"Mean Reward: {rewards.mean().item():.2f} | "
                f"KL: {(kl_loss / denom).item():.4f} | "
                f"Sample: {completions[0].strip()[:90]!r}"
            )

    policy.save_pretrained(out_path)
    tokenizer.save_pretrained(out_path)
    print(f"[RL] Saved RL post-trained model to {out_path}")

    evaluate_model(policy, tokenizer, eval_items, device, max_new_tokens, tag="AFTER RL")
    return out_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="RL post-training for formatted QA (Module 11).")
    parser.add_argument("--sft-dir", type=str, default=str(DEFAULT_SFT_DIR))
    parser.add_argument("--output-dir", type=str, default=str(DEFAULT_RL_DIR))
    parser.add_argument("--num-steps", type=int, default=80)
    parser.add_argument("--group-size", type=int, default=4)
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--kl-coef", type=float, default=0.05)
    parser.add_argument("--warmstart-examples", type=int, default=32)
    parser.add_argument("--smoke", action="store_true", help="Fast tiny run to verify pipeline.")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    if args.smoke:
        train_rl(
            sft_dir="models/llm_smoke/sft",
            output_dir="models/llm_smoke/rl",
            num_steps=4,
            group_size=2,
            max_new_tokens=32,
            warmstart_examples=4,
        )
    else:
        train_rl(
            sft_dir=args.sft_dir,
            output_dir=args.output_dir,
            num_steps=args.num_steps,
            group_size=args.group_size,
            max_new_tokens=args.max_new_tokens,
            lr=args.lr,
            kl_coef=args.kl_coef,
            warmstart_examples=args.warmstart_examples,
        )