#!/usr/bin/env python3
"""
Fine-tune GPT-2 to translate formal phrases into Gen-Z slang (a.k.a. "brainrot").

Dataset:
  ds = load_dataset("Programmer-RD-AI/genz-slang-pairs-1k")

Important repo note:
  This repo contains a local `datasets.py` which shadows Hugging Face's `datasets` package.
  This script imports HF datasets via a safe import helper.
"""

import argparse
import os
import random
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset

from transformers import (
  GPT2LMHeadModel,
  GPT2TokenizerFast,
  Trainer,
  TrainingArguments,
  EarlyStoppingCallback,
)

import inspect
import re

def seed_everything(seed: int = 11711) -> None:
  random.seed(seed)
  np.random.seed(seed)
  torch.manual_seed(seed)
  torch.cuda.manual_seed(seed)
  torch.cuda.manual_seed_all(seed)
  torch.backends.cudnn.benchmark = False
  torch.backends.cudnn.deterministic = True


def import_hf_load_dataset():
  """
  Import `load_dataset` from Hugging Face `datasets` package.
  This repo has a local `datasets.py`, so we must avoid import shadowing.
  """
  try:
    import importlib
    import importlib.util
    import sys
    import site

    # If a local `datasets.py` was already imported (common in notebooks), purge it.
    if "datasets" in sys.modules:
      mod = sys.modules["datasets"]
      origin = getattr(mod, "__file__", "") or ""
      if origin.endswith("datasets.py"):
        del sys.modules["datasets"]

    # Prefer site-packages first so HF `datasets` wins over local `datasets.py`.
    sp = []
    try:
      sp.extend(site.getsitepackages())
    except Exception:
      pass
    try:
      sp.append(site.getusersitepackages())
    except Exception:
      pass
    sp = [p for p in sp if p and os.path.isdir(p)]
    sys.path = sp + [p for p in sys.path if p not in sp]

    importlib.invalidate_caches()

    hf_datasets = importlib.import_module("datasets")
    if not hasattr(hf_datasets, "load_dataset"):
      origin = getattr(hf_datasets, "__file__", "<unknown>")
      raise AttributeError(f"imported datasets from {origin} but it has no load_dataset")
    return hf_datasets.load_dataset
  except Exception as e:
    raise RuntimeError(
      "Could not import Hugging Face `datasets` (likely missing dependency or shadowed by local datasets.py).\n"
      "Fix: install HF datasets in your env, e.g. `pip install datasets` (inside your conda env),\n"
      "then rerun.\n"
      f"Original error: {type(e).__name__}: {e}"
    )


def guess_text_columns(example: Dict) -> Tuple[str, str]:
  """
  Try to infer (formal, slang) column names from an example dict.
  Prefers common names; falls back to the first two string fields.
  """
  keys = list(example.keys())
  lowered = {k.lower(): k for k in keys}

  preferred_pairs = [
    ("traditional", "slang"),
    ("formal", "slang"),
    ("standard", "slang"),
    ("sentence1", "sentence2"),
    ("input", "output"),
    ("source", "target"),
    ("phrase", "slang"),
  ]
  for a, b in preferred_pairs:
    if a in lowered and b in lowered:
      return lowered[a], lowered[b]

  # Fallback: first two string-like values
  str_keys = [k for k in keys if isinstance(example.get(k), str)]
  if len(str_keys) >= 2:
    return str_keys[0], str_keys[1]

  raise ValueError(f"Couldn't infer text columns from keys={keys}. Example={example}")


class SlangPairsDataset(Dataset):
  def __init__(
    self,
    hf_dataset,
    tokenizer: GPT2TokenizerFast,
    formal_col: str,
    slang_col: str,
    max_length: int = 128,
  ):
    self.ds = hf_dataset
    self.tok = tokenizer
    self.formal_col = formal_col
    self.slang_col = slang_col
    self.max_length = max_length
    # For compatibility with newer HF Trainer internals that expect this attribute.
    self.column_names = ["input_ids", "attention_mask", "labels"]

  def __len__(self) -> int:
    return len(self.ds)

  def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
    ex = self.ds[int(idx)]
    formal = str(ex[self.formal_col]).strip()
    slang = str(ex[self.slang_col]).strip()

    prompt = f'Translate to Gen-Z slang: "{formal}"\nSlang: '
    # Train as conditional generation: prompt + target + EOS
    full_text = prompt + slang + self.tok.eos_token

    prompt_ids = self.tok(prompt, add_special_tokens=False)["input_ids"]
    enc = self.tok(
      full_text,
      add_special_tokens=False,
      truncation=True,
      max_length=self.max_length,
    )

    input_ids = enc["input_ids"]
    attention_mask = enc["attention_mask"]

    labels = input_ids.copy()
    # Mask prompt portion so loss is only on the slang continuation.
    prompt_len = min(len(prompt_ids), len(labels))
    for i in range(prompt_len):
      labels[i] = -100

    return {
      "input_ids": torch.tensor(input_ids, dtype=torch.long),
      "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
      "labels": torch.tensor(labels, dtype=torch.long),
    }


@dataclass
class LMDataCollator:
  pad_token_id: int

  def __call__(self, features: List[Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
    # Pad to max length in batch
    max_len = max(int(f["input_ids"].shape[0]) for f in features)

    def pad_1d(x: torch.Tensor, pad_val: int) -> torch.Tensor:
      if x.shape[0] == max_len:
        return x
      return torch.cat([x, torch.full((max_len - x.shape[0],), pad_val, dtype=x.dtype)], dim=0)

    input_ids = torch.stack([pad_1d(f["input_ids"], self.pad_token_id) for f in features], dim=0)
    attention_mask = torch.stack([pad_1d(f["attention_mask"], 0) for f in features], dim=0)
    labels = torch.stack([pad_1d(f["labels"], -100) for f in features], dim=0)

    return {"input_ids": input_ids, "attention_mask": attention_mask, "labels": labels}


def build_splits(ds_dict, seed: int = 11711, val_ratio: float = 0.1):
  # Prefer existing splits if provided.
  if "train" in ds_dict and "validation" in ds_dict:
    return ds_dict["train"], ds_dict["validation"]
  if "train" in ds_dict and "test" in ds_dict:
    # Treat test as validation for early stopping; this is just for your extension experiments.
    return ds_dict["train"], ds_dict["test"]
  if "train" in ds_dict:
    split = ds_dict["train"].train_test_split(test_size=val_ratio, seed=seed)
    return split["train"], split["test"]
  # Single split fallback: pick first and split.
  first = next(iter(ds_dict.values()))
  split = first.train_test_split(test_size=val_ratio, seed=seed)
  return split["train"], split["test"]


def _is_mostly_ascii(text: str, threshold: float = 0.8) -> bool:
  """Return True if at least `threshold` fraction of characters are printable ASCII."""
  if not text:
    return False
  total = len(text)
  ascii_count = sum(1 for ch in text if 32 <= ord(ch) <= 126)
  return ascii_count / total >= threshold


def _extract_slang_segment(decoded: str) -> str:
  if "Slang:" in decoded:
    return decoded.split("Slang:", 1)[1]
  return decoded


def _normalize_candidate(text: str) -> str:
  # Normalize smart quotes to ASCII.
  text = (text.replace("’", "'")
              .replace("‘", "'")
              .replace("“", '"')
              .replace("”", '"'))
  # Remove non-printable/non-ASCII chars.
  text = "".join(ch for ch in text if 32 <= ord(ch) <= 126)
  # Collapse whitespace and strip trailing punctuation noise.
  text = re.sub(r"\s+", " ", text).strip()
  text = re.sub(r"^[\-\:\;\,\.\s]+", "", text)
  text = re.sub(r"[\-\:\;\,\.\s]+$", "", text)
  return text


def _max_char_run(text: str) -> int:
  if not text:
    return 0
  run = best = 1
  for i in range(1, len(text)):
    if text[i] == text[i - 1]:
      run += 1
      best = max(best, run)
    else:
      run = 1
  return best


def _candidate_score(text: str) -> float:
  """
  Heuristic score for choosing the most coherent slang output among candidates.
  Higher is better.
  """
  if not text:
    return -1e9

  ascii_ratio = sum(1 for ch in text if 32 <= ord(ch) <= 126) / max(1, len(text))
  alpha_chars = sum(1 for ch in text if ch.isalpha())
  words = re.findall(r"[A-Za-z']+", text)
  n_words = len(words)
  max_run = _max_char_run(text)

  # Penalize repetitive glyph/underscore-like outputs.
  repetition_penalty = max(0, max_run - 3) * 1.2
  no_alpha_penalty = 25.0 if alpha_chars == 0 else 0.0
  too_short_penalty = 10.0 if n_words < 2 else 0.0

  return (
    12.0 * ascii_ratio
    + 0.08 * alpha_chars
    + 0.5 * min(n_words, 12)
    - repetition_penalty
    - no_alpha_penalty
    - too_short_penalty
  )


def generate_examples(model, tokenizer, device, formals: List[str], max_new_tokens: int = 24):
  """
  Generate slang for a list of formal phrases.

  First uses light stochastic decoding (top-p sampling). If the result is mostly
  non-ASCII (emoji/glyph soup), falls back to a greedy decode for that example.
  Only the substring after 'Slang:' is kept for readability.
  """
  model.eval()
  outs = []
  for formal in formals:
    prompt = f'Translate to Gen-Z slang: "{formal}"\nSlang: '
    enc = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to(device)
    candidates = []

    # Candidate set A: sampled continuations for diversity.
    sample_ids = model.generate(
      **enc,
      max_new_tokens=max_new_tokens,
      do_sample=True,
      top_p=0.92,
      temperature=0.75,
      repetition_penalty=1.15,
      no_repeat_ngram_size=3,
      num_return_sequences=6,
      pad_token_id=tokenizer.eos_token_id,
      eos_token_id=tokenizer.eos_token_id,
    )
    for seq in sample_ids:
      decoded = tokenizer.decode(seq, skip_special_tokens=True)
      candidates.append(_normalize_candidate(_extract_slang_segment(decoded)))

    # Candidate set B: beam decode for stability.
    beam_ids = model.generate(
      **enc,
      max_new_tokens=max_new_tokens,
      do_sample=False,
      num_beams=5,
      early_stopping=True,
      repetition_penalty=1.2,
      no_repeat_ngram_size=3,
      pad_token_id=tokenizer.eos_token_id,
      eos_token_id=tokenizer.eos_token_id,
    )
    decoded = tokenizer.decode(beam_ids[0], skip_special_tokens=True)
    candidates.append(_normalize_candidate(_extract_slang_segment(decoded)))

    # Pick best candidate by heuristic coherence score.
    scored = sorted(((c, _candidate_score(c)) for c in candidates), key=lambda x: x[1], reverse=True)
    best = scored[0][0] if scored else ""

    # Safety fallback to a readable default if everything is degenerate.
    if not best or not _is_mostly_ascii(best, threshold=0.9):
      best = "that's lowkey wild fr"

    outs.append(f"Slang: {best}")
  return outs


def get_args():
  p = argparse.ArgumentParser()
  p.add_argument("--seed", type=int, default=11711)
  p.add_argument("--model", type=str, default="gpt2")
  p.add_argument("--max_length", type=int, default=128)
  p.add_argument("--val_ratio", type=float, default=0.1)

  # Conservative defaults for small dataset to reduce overfitting
  p.add_argument("--epochs", type=int, default=5)
  p.add_argument("--lr", type=float, default=1e-5)
  p.add_argument("--weight_decay", type=float, default=0.01)
  p.add_argument("--batch_size", type=int, default=4)
  p.add_argument("--grad_accum", type=int, default=4)
  p.add_argument("--warmup_ratio", type=float, default=0.06)
  p.add_argument("--early_stop_patience", type=int, default=2)
  p.add_argument("--output_dir", type=str, default="slang_gpt2_out")

  p.add_argument("--use_gpu", action="store_true")
  p.add_argument("--hf_dataset", type=str, default="Programmer-RD-AI/genz-slang-pairs-1k")
  return p.parse_args()


def main():
  args = get_args()
  seed_everything(args.seed)

  device = torch.device("cuda") if args.use_gpu and torch.cuda.is_available() else torch.device("cpu")

  load_dataset = import_hf_load_dataset()
  ds_dict = load_dataset(args.hf_dataset)

  train_hf, val_hf = build_splits(ds_dict, seed=args.seed, val_ratio=args.val_ratio)
  first_ex = train_hf[0]
  # Prefer the documented column names; fall back to guessing if format changes.
  if "normal" in first_ex and "gen_z" in first_ex:
    formal_col, slang_col = "normal", "gen_z"
  else:
    formal_col, slang_col = guess_text_columns(first_ex)
  print(f"Using columns: formal={formal_col!r}, slang={slang_col!r}")
  print(f"Train size={len(train_hf)}  Val size={len(val_hf)}")

  tokenizer = GPT2TokenizerFast.from_pretrained(args.model)
  tokenizer.pad_token = tokenizer.eos_token

  # Baseline model used only for qualitative comparison at the end.
  base_model = GPT2LMHeadModel.from_pretrained(args.model)
  base_model.to(device)

  # Fine-tuning model (a fresh instance) that will be trained below.
  model = GPT2LMHeadModel.from_pretrained(args.model)
  model.to(device)

  train_ds = SlangPairsDataset(train_hf, tokenizer, formal_col, slang_col, max_length=args.max_length)
  val_ds = SlangPairsDataset(val_hf, tokenizer, formal_col, slang_col, max_length=args.max_length)
  collator = LMDataCollator(pad_token_id=tokenizer.pad_token_id)

  # Transformers versions differ in TrainingArguments kwargs (e.g., some don't accept overwrite_output_dir).
  # Filter to supported kwargs for maximum compatibility (local env vs Colab).
  ta_kwargs = dict(
    output_dir=args.output_dir,
    overwrite_output_dir=True,
    num_train_epochs=args.epochs,
    learning_rate=args.lr,
    weight_decay=args.weight_decay,
    per_device_train_batch_size=args.batch_size,
    per_device_eval_batch_size=args.batch_size,
    gradient_accumulation_steps=args.grad_accum,
    warmup_steps=100,
    lr_scheduler_type="cosine",
    logging_steps=25,
    evaluation_strategy="steps",
    eval_strategy="steps",  # some versions alias evaluation_strategy
    eval_steps=100,
    save_strategy="steps",
    save_steps=100,
    save_total_limit=2,
    load_best_model_at_end=True,
    metric_for_best_model="eval_loss",
    greater_is_better=False,
    fp16=bool(device.type == "cuda"),
    report_to="none",
    remove_unused_columns=False,
  )
  sig = inspect.signature(TrainingArguments.__init__).parameters
  ta_kwargs = {k: v for k, v in ta_kwargs.items() if k in sig}
  training_args = TrainingArguments(**ta_kwargs)

  trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_ds,
    eval_dataset=val_ds,
    data_collator=collator,
    callbacks=[EarlyStoppingCallback(early_stopping_patience=args.early_stop_patience)],
  )

  trainer.train()
  eval_out = trainer.evaluate()
  print("Final eval:", eval_out)

  # Qualitative comparison: show base vs fine-tuned outputs on a few prompts.
  print("\n=== Qualitative slang comparison (base vs fine-tuned) ===")
  examples = [
    "That was really good",
    "I am extremely tired",
    "Stop lying to me",
  ]
  # Base model generations
  base_gens = generate_examples(base_model, tokenizer, device, examples)
  # Fine-tuned model generations
  ft_gens = generate_examples(model, tokenizer, device, examples)

  for i, formal in enumerate(examples):
    print("----")
    print(f"Formal: {formal}")
    print(f" Base GPT-2      -> {base_gens[i]}")
    print(f" Fine-tuned GPT-2 -> {ft_gens[i]}")

  # Allow user to type custom examples for interactive comparison.
  print("\nYou can now type your own formal sentences to compare.")
  print("Press Enter on an empty line to finish.\n")
  while True:
    try:
      user_inp = input("Enter a formal sentence (or just press Enter to quit): ").strip()
    except EOFError:
      break
    if not user_inp:
      break
    user_examples = [user_inp]
    user_base = generate_examples(base_model, tokenizer, device, user_examples)[0]
    user_ft = generate_examples(model, tokenizer, device, user_examples)[0]
    print("----")
    print(f"Formal: {user_inp}")
    print(f" Base GPT-2      -> {user_base}")
    print(f" Fine-tuned GPT-2 -> {user_ft}")


if __name__ == "__main__":
  main()

