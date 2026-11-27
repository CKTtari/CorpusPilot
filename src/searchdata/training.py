"""Pairwise cross-encoder training from explicitly judged, traceable training pairs."""
from __future__ import annotations

import hashlib
import random
from pathlib import Path

from searchdata.storage import read_jsonl, utc_now, write_json


def validate_pairs(rows: list[dict]) -> tuple[list[dict], list[dict]]:
    groups = {"train": set(), "dev": set()}
    queries = {"train": set(), "dev": set()}
    for row in rows:
        if row.get("split") not in groups:
            raise ValueError("Only separately assigned train/dev pairs may enter training")
        if row.get("label_source") not in {"api_weak", "human_verified", "released_train"}:
            raise ValueError("Unknown/unjudged labels cannot become training negatives")
        if "freshstack" in row.get("label_source", "").lower():
            raise ValueError("Official FreshStack test labels cannot enter training")
        if row["positive"]["doc_id"] == row["negative"]["doc_id"]:
            raise ValueError("Positive and negative must differ")
        quote = row.get("answer_quote", "")
        if not quote or quote not in row["positive"]["text"] or not row.get("negative_reason"):
            raise ValueError("Source quote and explicit negative judgment required")
        # Both positive and negative source families are protected across splits.
        groups[row["split"]].update([row["positive"]["parent_doc_id"], row["negative"]["parent_doc_id"]])
        queries[row["split"]].add(" ".join(row["query"].casefold().split()))
        if row["positive"]["text"] == row["negative"].get("text"):
            raise ValueError("Identical positive/negative text is a conflicting pair")
    if groups["train"] & groups["dev"]:
        raise ValueError("Source family leakage between train and dev")
    if queries['train'] & queries['dev']:
        raise ValueError("Duplicate query leakage between train and dev")
    train = [row for row in rows if row["split"] == "train"]
    dev = [row for row in rows if row["split"] == "dev"]
    if not train:
        raise ValueError("No training pairs")
    return train, dev


def train_reranker(samples: Path, model_path: Path, output: Path, steps: int = 100,
                   seed: int = 42, batch_size: int = 4, max_length: int = 384) -> dict:
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    if steps < 1 or batch_size < 1:
        raise ValueError("Training steps and batch size must be positive")
    if output.exists():
        raise ValueError("Use a new training output directory; existing checkpoints are retained")
    rows = list(read_jsonl(samples))
    train, dev = validate_pairs(rows)
    random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(4)
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(model_path, local_files_only=True)
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5)
    generator = random.Random(seed)
    losses, tokens = [], 0

    def score(batch: list[dict], side: str):
        nonlocal tokens
        encoded = tokenizer([row["query"] for row in batch],
                            [row[side]["title"] + "\n" + row[side]["text"] for row in batch],
                            truncation=True, padding=True, max_length=max_length, return_tensors="pt")
        tokens += int(encoded["attention_mask"].sum())
        return model(**encoded).logits.flatten()

    for step in range(steps):
        batch = generator.choices(train, k=batch_size)
        optimizer.zero_grad()
        loss = torch.nn.functional.softplus(-(score(batch, "positive") - score(batch, "negative"))).mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        losses.append(float(loss.detach()))
        if (step + 1) % 10 == 0:
            print(f"Training step {step + 1}/{steps}, pairwise loss {losses[-1]:.4f}", flush=True)
    output.mkdir(parents=True)
    model.save_pretrained(output, safe_serialization=True)
    tokenizer.save_pretrained(output)
    # CrossEncoder can load the resulting Transformers model without an extra framework.
    signature = hashlib.sha256((samples.read_text(encoding="utf-8") + str(seed) + str(steps)).encode()).hexdigest()
    report = {"created_at": utc_now(), "model_id": "local-pairwise-MiniLM", "revision": signature,
              "initial_model": str(model_path), "training_pairs": len(train), "dev_pairs": len(dev),
              "steps": steps, "seed": seed, "batch_size": batch_size, "max_length": max_length,
              "input_tokens_consumed": tokens, "losses": losses,
              "label_sources": sorted({r["label_source"] for r in train}),
              "scope": "Actual local pairwise training. Loss reduction is not evidence of held-out retrieval improvement.",
              "selection_policy": "Fixed steps, no test labels loaded. Dev pairs retained for separate evaluation."}
    write_json(output / "source.json", report)
    return report
