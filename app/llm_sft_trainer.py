from __future__ import annotations

import argparse
from pathlib import Path

import torch
from datasets import load_dataset
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

from app.llm_qa import DEFAULT_SFT_DIR, format_prompt


class SquadSFTDataset(Dataset):
    def __init__(
        self,
        examples: list[tuple[str, str]],
        tokenizer,
        max_length: int = 256,
    ) -> None:
        self.samples: list[tuple[list[int], list[int]]] = []
        for prompt, answer in examples:
            prompt_ids = tokenizer.encode(prompt, add_special_tokens=False)
            answer_ids = tokenizer.encode(" " + answer.strip(), add_special_tokens=False)
            answer_ids = answer_ids + [tokenizer.eos_token_id]

            # Keep the answer intact if truncation is needed
            max_prompt_len = max(16, max_length - len(answer_ids))
            prompt_ids = prompt_ids[:max_prompt_len]

            input_ids = (prompt_ids + answer_ids)[:max_length]
            labels = ([-100] * len(prompt_ids) + answer_ids)[:max_length]
            self.samples.append((input_ids, labels))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[list[int], list[int]]:
        return self.samples[idx]


def make_collate_fn(pad_token_id: int):
    def collate(batch: list[tuple[list[int], list[int]]]):
        max_len = max(len(x[0]) for x in batch)
        input_ids_list = []
        attn_mask_list = []
        labels_list = []
        for ids, lbls in batch:
            pad_len = max_len - len(ids)
            input_ids_list.append(ids + [pad_token_id] * pad_len)
            attn_mask_list.append([1] * len(ids) + [0] * pad_len)
            labels_list.append(lbls + [-100] * pad_len)
        return (
            torch.tensor(input_ids_list, dtype=torch.long),
            torch.tensor(attn_mask_list, dtype=torch.long),
            torch.tensor(labels_list, dtype=torch.long),
        )

    return collate


def train_sft(
    base_model: str = "gpt2",
    output_dir: str | Path = DEFAULT_SFT_DIR,
    train_samples: int = 400,
    epochs: int = 2,
    batch_size: int = 4,
    lr: float = 5e-5,
    seed: int = 42,
) -> Path:
    torch.manual_seed(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    output_path = Path(output_dir)
    

    print(f"[SFT] Device: {device} | Base model: {base_model}")
    tokenizer = AutoTokenizer.from_pretrained(base_model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(base_model).to(device)

    ds = load_dataset("rajpurkar/squad", split=f"train[:{train_samples}]")
    examples = [
        (format_prompt(ex["context"], ex["question"]), ex["answers"]["text"][0])
        for ex in ds
    ]
    dataset = SquadSFTDataset(examples, tokenizer)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=make_collate_fn(tokenizer.pad_token_id),
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    model.train()

    for epoch in range(1, epochs + 1):
        running_loss = 0.0
        for step, (input_ids, attn_mask, labels) in enumerate(loader, start=1):
            input_ids = input_ids.to(device)
            attn_mask = attn_mask.to(device)
            labels = labels.to(device)

            loss = model(
                input_ids=input_ids,
                attention_mask=attn_mask,
                labels=labels,
            ).loss

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            running_loss += loss.item()

            if step % 25 == 0 or step == len(loader):
                avg_loss = running_loss / step
                print(f"[SFT] Epoch {epoch}/{epochs} | Step {step}/{len(loader)} | Loss: {avg_loss:.4f}")
    output_path.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(output_path)
    tokenizer.save_pretrained(output_path)
    print(f"[SFT] Saved fine-tuned model to {output_path}")
    return output_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fine-tune a causal LM on SQuAD (Module 9).")
    parser.add_argument("--base-model", type=str, default="gpt2")
    parser.add_argument("--output-dir", type=str, default=str(DEFAULT_SFT_DIR))
    parser.add_argument("--train-samples", type=int, default=400)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--smoke", action="store_true", help="Fast tiny run to verify pipeline.")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    if args.smoke:
        train_sft(
            base_model=args.base_model,
            output_dir="models/llm_smoke/sft",
            train_samples=16,
            epochs=1,
            batch_size=4,
            lr=args.lr,
        )
    else:
        train_sft(
            base_model=args.base_model,
            output_dir=args.output_dir,
            train_samples=args.train_samples,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
        )