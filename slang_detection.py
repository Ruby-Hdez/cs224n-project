#!/usr/bin/env python3
"""
Slang pair verification (detection) using the in-repo GPT-2.

Task:
  Given (formal, candidate_slang), predict whether the candidate slang is a correct
  Gen-Z slang translation of the formal phrase.

Dataset:
  By default uses the paired HF dataset from slang_generation.py:
    load_dataset("Programmer-RD-AI/genz-slang-pairs-1k")

Notes:
  This repo has a local `datasets.py` that shadows Hugging Face's `datasets` package.
  We therefore import HF datasets via a safe import helper (same idea as slang_generation.py).
"""

import argparse
import os
import random
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
from transformers import GPT2Tokenizer

from models.gpt2 import GPT2Model
from optimizer import AdamW
from utils import model_size_to_params

TQDM_DISABLE = False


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
  Import `load_dataset` from Hugging Face `datasets` package, avoiding shadowing
  by this repo's local `datasets.py`.
  """
  try:
    import importlib
    import sys
    import site

    # If a local `datasets.py` was already imported (common in notebooks), purge it.
    if "datasets" in sys.modules:
      mod = sys.modules["datasets"]
      origin = getattr(mod, "__file__", "") or ""
      if origin.endswith("datasets.py"):
        del sys.modules["datasets"]

    # Prefer site-packages first so HF `datasets` wins over local `datasets.py`.
    sp: List[str] = []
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
      "Fix: install HF datasets in your env, e.g. `pip install datasets` (inside your conda env), then rerun.\n"
      f"Original error: {type(e).__name__}: {e}"
    )


def _guess_pair_columns(example: Dict) -> Tuple[str, str]:
  keys = list(example.keys())
  lowered = {k.lower(): k for k in keys}
  # Dataset used in slang_generation.py documents (normal, gen_z)
  if "normal" in lowered and "gen_z" in lowered:
    return lowered["normal"], lowered["gen_z"]
  # Fallbacks
  preferred_pairs = [
    ("formal", "slang"),
    ("traditional", "slang"),
    ("standard", "slang"),
    ("source", "target"),
    ("input", "output"),
    ("sentence1", "sentence2"),
  ]
  for a, b in preferred_pairs:
    if a in lowered and b in lowered:
      return lowered[a], lowered[b]
  # First two string fields
  str_keys = [k for k in keys if isinstance(example.get(k), str)]
  if len(str_keys) >= 2:
    return str_keys[0], str_keys[1]
  raise ValueError(f"Couldn't infer (formal, slang) columns from keys={keys}. Example={example}")


def build_splits(ds_dict, seed: int = 11711, val_ratio: float = 0.1):
  if "train" in ds_dict and "validation" in ds_dict:
    return ds_dict["train"], ds_dict["validation"]
  if "train" in ds_dict and "test" in ds_dict:
    return ds_dict["train"], ds_dict["test"]
  if "train" in ds_dict:
    split = ds_dict["train"].train_test_split(test_size=val_ratio, seed=seed)
    return split["train"], split["test"]
  first = next(iter(ds_dict.values()))
  split = first.train_test_split(test_size=val_ratio, seed=seed)
  return split["train"], split["test"]


def make_examples(
  hf_split,
  formal_col: str,
  slang_col: str,
  seed: int = 11711,
  neg_ratio: float = 1.0,
) -> List[Tuple[str, str, int, str]]:
  """
  Returns list of (formal, candidate_slang, label, example_id).
  label: 1 => correct pair, 0 => incorrect pair
  """
  rng = random.Random(seed)
  n = len(hf_split)
  if n == 0:
    return []

  formals = [str(hf_split[i][formal_col]).strip() for i in range(n)]
  slangs = [str(hf_split[i][slang_col]).strip() for i in range(n)]

  # Build a lookup of known-good slang candidates per formal to avoid sampling "negatives"
  # that are actually valid translations due to duplicates in the dataset.
  formal_to_gold: Dict[str, set] = {}
  for f, s in zip(formals, slangs):
    formal_to_gold.setdefault(f, set()).add(s)

  # Candidate slang pool for negatives (unique strings helps reduce accidental positives).
  slang_pool = list({s for s in slangs if s})
  if not slang_pool:
    slang_pool = slangs[:]  # fallback

  def sample_negative_slang(formal: str, gold_slang: str) -> str:
    gold_set = formal_to_gold.get(formal, set())
    # Try a few random samples to avoid collisions.
    for _ in range(25):
      cand = rng.choice(slang_pool)
      if cand != gold_slang and cand not in gold_set:
        return cand
    # Deterministic fallback: scan for a non-colliding candidate.
    for cand in slang_pool:
      if cand != gold_slang and cand not in gold_set:
        return cand
    # Worst-case fallback: allow a collision (dataset may be degenerate).
    return rng.choice(slang_pool)

  out: List[Tuple[str, str, int, str]] = []
  for i in range(n):
    ex_id_pos = f"pos-{i:05d}"
    out.append((formals[i], slangs[i], 1, ex_id_pos))

  # Add negatives. If neg_ratio=1.0, create one negative per positive.
  num_negs = int(round(n * float(neg_ratio)))
  for j in range(num_negs):
    i = j % n
    ex_id_neg = f"neg-{j:05d}"
    out.append((formals[i], sample_negative_slang(formals[i], slangs[i]), 0, ex_id_neg))

  rng.shuffle(out)
  return out


def _label_token_id(tokenizer: GPT2Tokenizer, label_text: str) -> int:
  """
  GPT-2 BPE typically encodes words with a leading space when they occur after whitespace.
  Since our prompt ends with a space, the next token is usually " yes"/" no" (single token).
  """
  # Prefer the leading-space variant for cloze-style completion.
  candidates = [label_text]
  if not label_text.startswith(" "):
    candidates = [f" {label_text}", label_text]
  for cand in candidates:
    ids = tokenizer.encode(cand, add_special_tokens=False)
    if len(ids) == 1:
      return int(ids[0])
  raise ValueError(f'Label "{label_text}" did not tokenize to a single token. Tried={candidates}.')


def _yes_no_token_ids(tokenizer: GPT2Tokenizer) -> Tuple[int, int]:
  """Return (yes_id, no_id) using the tokenization best suited for next-token prediction."""
  yes_id = _label_token_id(tokenizer, "yes")
  no_id = _label_token_id(tokenizer, "no")
  return yes_id, no_id


class SlangVerificationDataset(Dataset):
  def __init__(self, examples: Sequence[Tuple[str, str, int, str]], tokenizer: GPT2Tokenizer):
    self.examples = list(examples)
    self.tokenizer = tokenizer
    self.yes_id, self.no_id = _yes_no_token_ids(tokenizer)

  def __len__(self) -> int:
    return len(self.examples)

  def __getitem__(self, idx: int):
    return self.examples[int(idx)]

  def collate_fn(self, all_data):
    formals = [x[0] for x in all_data]
    slangs = [x[1] for x in all_data]
    labels01 = [int(x[2]) for x in all_data]
    sent_ids = [x[3] for x in all_data]

    # Cloze prompt where next token should be "yes" or "no"
    prompts = [
      f'Formal: "{f}"\nCandidate slang: "{s}"\nIs the candidate a correct Gen-Z slang translation? Answer "yes" or "no": '
      for f, s in zip(formals, slangs)
    ]
    if prompts and ("{f}" in prompts[0] or "{s}" in prompts[0]):
      raise RuntimeError("Prompt formatting bug: found literal {f}/{s} in prompt.")

    enc = self.tokenizer(prompts, return_tensors="pt", padding=True, truncation=True)
    token_ids = torch.LongTensor(enc["input_ids"])
    attention_mask = torch.LongTensor(enc["attention_mask"])

    return {
      "token_ids": token_ids,
      "attention_mask": attention_mask,
      "labels": torch.LongTensor(labels01),  # 0/1
      "sent_ids": sent_ids,
    }


class SlangVerifierGPT(nn.Module):
  """GPT-2 model for slang pair verification with a binary classification head."""

  def __init__(self, args):
    super().__init__()
    params = model_size_to_params(args.model_size)
    self.gpt = GPT2Model.from_pretrained(model=args.model_size, **params)
    d = params["d"]
    self.dropout = nn.Dropout(0.2)
    self.classifier = nn.Linear(d, 2)

    for p in self.gpt.parameters():
      p.requires_grad = True

  def forward(self, input_ids, attention_mask):
    gpt_out = self.gpt(input_ids, attention_mask)
    last_h = gpt_out["last_token"]  # [bs, hidden]
    class_logits = self.classifier(self.dropout(last_h))  # [bs, 2]
    return class_logits


def save_model(model, optimizer, args, filepath: str) -> None:
  save_info = {
    "model": model.state_dict(),
    "optim": optimizer.state_dict(),
    "args": args,
    "system_rng": random.getstate(),
    "numpy_rng": np.random.get_state(),
    "torch_rng": torch.random.get_rng_state(),
  }
  torch.save(save_info, filepath)
  print(f"save the model to {filepath}")


@torch.no_grad()
def eval_accuracy(dataloader, model, device):
  model.eval()
  y_true: List[int] = []
  y_pred: List[int] = []
  sent_ids: List[str] = []
  for batch in tqdm(dataloader, desc="eval", disable=TQDM_DISABLE):
    b_ids = batch["token_ids"].to(device)
    b_mask = batch["attention_mask"].to(device)
    labels01 = batch["labels"].cpu().numpy().astype(int).tolist()

    logits = model(b_ids, b_mask)  # [bs, 2]
    preds01 = torch.argmax(logits, dim=1).detach().cpu().numpy().astype(int).tolist()

    y_true.extend(labels01)
    y_pred.extend(preds01)
    sent_ids.extend(batch["sent_ids"])

  acc = float(np.mean([int(p == t) for p, t in zip(y_pred, y_true)])) if y_true else 0.0
  # Diagnostics: class balance and confusion matrix.
  if y_true:
    true_pos = sum(1 for t in y_true if t == 1)
    pred_pos = sum(1 for p in y_pred if p == 1)
    tp = sum(1 for p, t in zip(y_pred, y_true) if p == 1 and t == 1)
    tn = sum(1 for p, t in zip(y_pred, y_true) if p == 0 and t == 0)
    fp = sum(1 for p, t in zip(y_pred, y_true) if p == 1 and t == 0)
    fn = sum(1 for p, t in zip(y_pred, y_true) if p == 0 and t == 1)
    print(
      f"[diag] true_pos_rate={true_pos/len(y_true):.3f} pred_pos_rate={pred_pos/len(y_pred):.3f} "
      f"confusion(tp={tp}, fp={fp}, tn={tn}, fn={fn})"
    )
  return acc, y_pred, y_true, sent_ids


@torch.no_grad()
def eval_zero_shot_yes_no(dataloader, base_gpt, tokenizer: GPT2Tokenizer, yes_id: int, no_id: int, device):
  """
  Zero-shot baseline using the pre-trained GPT-2 language model.

  For each example, we feed the prompt into GPT-2 and look at the next-token
  logits for the vocabulary tokens corresponding to "yes"/"no". The higher
  logit determines the prediction.
  """
  base_gpt.eval()
  y_true: List[int] = []
  y_pred: List[int] = []

  for batch in tqdm(dataloader, desc="zero-shot-eval", disable=TQDM_DISABLE):
    b_ids = batch["token_ids"].to(device)
    b_mask = batch["attention_mask"].to(device)
    labels01 = batch["labels"].cpu().numpy().astype(int).tolist()

    gpt_out = base_gpt(b_ids, b_mask)
    last_h = gpt_out["last_token"]  # [bs, hidden]
    vocab_logits = base_gpt.hidden_state_to_token(last_h)  # [bs, vocab]

    yes_logits = vocab_logits[:, yes_id]
    no_logits = vocab_logits[:, no_id]
    preds01 = (yes_logits > no_logits).long().cpu().numpy().astype(int).tolist()

    y_true.extend(labels01)
    y_pred.extend(preds01)

  acc = float(np.mean([int(p == t) for p, t in zip(y_pred, y_true)])) if y_true else 0.0
  return acc


def train_and_eval(args):
  device = torch.device("cuda") if args.use_gpu and torch.cuda.is_available() else torch.device("cpu")

  load_dataset = import_hf_load_dataset()
  ds_dict = load_dataset(args.hf_dataset)
  train_hf, dev_hf = build_splits(ds_dict, seed=args.seed, val_ratio=args.val_ratio)

  first_ex = train_hf[0]
  formal_col, slang_col = _guess_pair_columns(first_ex)
  print(f"Using columns: formal={formal_col!r}, slang={slang_col!r}")
  print(f"Train HF size={len(train_hf)}  Dev HF size={len(dev_hf)}")

  tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
  tokenizer.pad_token = tokenizer.eos_token

  train_examples = make_examples(train_hf, formal_col, slang_col, seed=args.seed, neg_ratio=args.neg_ratio)
  dev_examples = make_examples(dev_hf, formal_col, slang_col, seed=args.seed + 1, neg_ratio=args.neg_ratio)

  if args.max_train_examples is not None:
    train_examples = train_examples[: int(args.max_train_examples)]
  if args.max_dev_examples is not None:
    dev_examples = dev_examples[: int(args.max_dev_examples)]

  train_ds = SlangVerificationDataset(train_examples, tokenizer)
  dev_ds = SlangVerificationDataset(dev_examples, tokenizer)

  train_dl = DataLoader(train_ds, shuffle=True, batch_size=args.batch_size, collate_fn=train_ds.collate_fn)
  dev_dl = DataLoader(dev_ds, shuffle=False, batch_size=args.batch_size, collate_fn=dev_ds.collate_fn)

  # --- Baseline: zero-shot base GPT-2 predicting "yes"/"no" directly ---
  params = model_size_to_params(args.model_size)
  base_gpt = GPT2Model.from_pretrained(model=args.model_size, **params).to(device)
  zero_shot_acc = eval_zero_shot_yes_no(dev_dl, base_gpt, tokenizer, train_ds.yes_id, train_ds.no_id, device)
  print(f"[Slang detection] Zero-shot base GPT-2 dev accuracy: {zero_shot_acc:.4f}")

  model = SlangVerifierGPT(args).to(device)
  optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=0.0)

  best_dev_acc = -1.0
  for epoch in range(args.epochs):
    model.train()
    total_loss = 0.0
    n_batches = 0
    for batch in tqdm(train_dl, desc=f"train-{epoch}", disable=TQDM_DISABLE):
      b_ids = batch["token_ids"].to(device)
      b_mask = batch["attention_mask"].to(device)
      labels01 = batch["labels"].to(device)  # 0/1

      optimizer.zero_grad()
      logits = model(b_ids, b_mask)  # [bs, 2]
      loss = F.cross_entropy(logits, labels01.view(-1), reduction="mean")
      loss.backward()
      optimizer.step()

      total_loss += float(loss.item())
      n_batches += 1

    avg_loss = total_loss / max(1, n_batches)
    dev_acc, *_ = eval_accuracy(dev_dl, model, device)
    print(f"Epoch {epoch}: train loss :: {avg_loss:.4f}, dev acc :: {dev_acc:.4f}")

    if dev_acc > best_dev_acc:
      best_dev_acc = dev_acc
      save_model(model, optimizer, args, args.filepath)

  # Load best and write dev predictions
  try:
    saved = torch.load(args.filepath, weights_only=False)
  except TypeError:
    saved = torch.load(args.filepath)
  model.load_state_dict(saved["model"])
  model.eval()

  dev_acc, dev_pred, dev_true, dev_sent_ids = eval_accuracy(dev_dl, model, device)
  print(f"Best dev acc :: {dev_acc:.4f}")

  # Persist comparison metrics for later analysis/plotting.
  os.makedirs("results", exist_ok=True)
  metrics_path = os.path.join("results", "slang_detection_metrics.csv")
  header = "seed,model_size,epochs,lr,val_ratio,neg_ratio,zero_shot_dev_acc,ft_best_dev_acc\n"
  row = (
    f"{args.seed},{args.model_size},{args.epochs},{args.lr},{args.val_ratio},{args.neg_ratio},"
    f"{zero_shot_acc:.6f},{dev_acc:.6f}\n"
  )
  write_header = not os.path.exists(metrics_path)
  with open(metrics_path, "a+") as f:
    if write_header:
      f.write(header)
    f.write(row)

  os.makedirs(os.path.dirname(args.dev_out) or ".", exist_ok=True)
  lines = ["id, \tPredicted_Is_Slang_Correct"] + [f"{sid}, \t{p}" for sid, p in zip(dev_sent_ids, dev_pred)]
  with open(args.dev_out, "w+") as f:
    f.write("\n".join(lines))

  return dev_acc


def get_args():
  p = argparse.ArgumentParser()
  p.add_argument("--seed", type=int, default=11711)
  p.add_argument("--use_gpu", action="store_true")

  p.add_argument("--hf_dataset", type=str, default="Programmer-RD-AI/genz-slang-pairs-1k")
  p.add_argument("--val_ratio", type=float, default=0.1)
  p.add_argument("--neg_ratio", type=float, default=1.0, help="negatives per positive in each split")

  p.add_argument("--model_size", type=str, choices=["gpt2", "gpt2-medium", "gpt2-large"], default="gpt2")
  p.add_argument("--epochs", type=int, default=5)
  p.add_argument("--batch_size", type=int, default=8)
  p.add_argument("--lr", type=float, default=1e-5)
  p.add_argument("--max_train_examples", type=int, default=None, help="for quick smoke tests")
  p.add_argument("--max_dev_examples", type=int, default=None, help="for quick smoke tests")

  p.add_argument("--filepath", type=str, default="slang-verifier.pt")
  p.add_argument("--dev_out", type=str, default="predictions/slang-dev-output.csv")
  return p.parse_args()


def main():
  args = get_args()
  seed_everything(args.seed)
  train_and_eval(args)


if __name__ == "__main__":
  main()

