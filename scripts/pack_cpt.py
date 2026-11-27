"""Pack user-provided JSONL corpora into a traceable CPT recipe."""
import argparse
import hashlib
import json
import random
from pathlib import Path
import numpy as np
from transformers import AutoTokenizer

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def load(path, tokenizer):
    tokens, spans = [], []
    with path.open(encoding="utf8") as stream:
        for index, line in enumerate(stream):
            row = json.loads(line)
            value = row.get("text")
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{path}:{index + 1}: expected nonempty text")
            ids = tokenizer(value, add_special_tokens=False, truncation=False)["input_ids"]
            start = len(tokens)
            tokens.extend(ids)
            tokens.append(tokenizer.eos_token_id)
            spans.append({"source": str(path), "record": index + 1, "id": row.get("id"),
                          "start": start, "end": len(tokens)})
    return np.asarray(tokens, dtype=np.uint32), spans

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--model", type=Path, required=True)
p.add_argument("--train", type=Path, required=True)
p.add_argument("--code-validation", type=Path, required=True)
p.add_argument("--wiki-validation", type=Path, required=True)
p.add_argument("--domain-validation", type=Path)
p.add_argument("--output", type=Path, required=True)
p.add_argument("--length", type=int, default=512)
p.add_argument("--steps", type=int, required=True)
p.add_argument("--seed", type=int, default=42)
a = p.parse_args()
if a.length < 2 or a.steps < 1:
    p.error("length must be >= 2 and steps must be positive")
tok = AutoTokenizer.from_pretrained(a.model, local_files_only=True)
if tok.eos_token_id is None:
    raise ValueError("Tokenizer needs an EOS token")
train, spans = load(a.train, tok)
available = len(train) // a.length
if available < a.steps:
    raise ValueError(f"Need {a.steps} complete blocks, got {available}")
a.output.mkdir(parents=True, exist_ok=False)
indices = random.Random(a.seed).sample(range(available), a.steps)
blocks = np.stack([train[i*a.length:(i+1)*a.length] for i in indices])
with (a.output / "code-train.npy").open("xb") as f:
    np.save(f, blocks.reshape(-1), allow_pickle=False)
with (a.output / "block-sources.jsonl").open("x", encoding="utf8") as f:
    for index, source in enumerate(indices):
        f.write(json.dumps({"block": index, "source": "training_jsonl", "source_block": source}) + "\n")
with (a.output / "document-spans.jsonl").open("x", encoding="utf8") as f:
    for row in spans:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
for name, path in (("code", a.code_validation), ("wiki", a.wiki_validation), ("domain", a.domain_validation)):
    if path:
        values, _ = load(path, tok)
        with (a.output / f"{name}-validation.npy").open("xb") as f:
            np.save(f, values, allow_pickle=False)
manifest = {"steps": a.steps, "sequence_length": a.length, "seed": a.seed,
            "tokenizer_sha256": sha(a.model / "tokenizer.json"),
            "train_source_sha256": sha(a.train),
            "block_sources_sha256": sha(a.output / "block-sources.jsonl"),
            "document_spans_sha256": sha(a.output / "document-spans.jsonl"),
            "train_tokens": a.steps * a.length, "train_records": len(spans)}
(a.output / "summary.json").write_text(json.dumps(manifest, indent=2), encoding="utf8")
print(json.dumps(manifest, indent=2))

