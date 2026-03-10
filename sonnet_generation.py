'''
Sonnet generation starter code.

Running:
  `python sonnet_generation.py --use_gpu`

trains your SonnetGPT model and writes the required submission files.
'''

import argparse
import random
import torch

import numpy as np
import torch.nn.functional as F

from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import GPT2Tokenizer
from einops import rearrange

from datasets import (
  SonnetsDataset,
)
from models.gpt2 import GPT2Model

from optimizer import AdamW

TQDM_DISABLE = False


# Fix the random seed.
def seed_everything(seed=11711):
  random.seed(seed)
  np.random.seed(seed)
  torch.manual_seed(seed)
  torch.cuda.manual_seed(seed)
  torch.cuda.manual_seed_all(seed)
  torch.backends.cudnn.benchmark = False
  torch.backends.cudnn.deterministic = True


class SonnetGPT(nn.Module):
  """Your GPT-2 Model designed for paraphrase detection."""

  def __init__(self, args):
    super().__init__()
    self.gpt = GPT2Model.from_pretrained(model=args.model_size, d=args.d, l=args.l, num_heads=args.num_heads)
    self.tokenizer = GPT2Tokenizer.from_pretrained('gpt2')
    self.tokenizer.pad_token = self.tokenizer.eos_token

    # By default, fine-tune the full model. TODO: this is maybe not idea.
    for param in self.gpt.parameters():
      param.requires_grad = True

  def forward(self, input_ids, attention_mask):
    """
    This is similar to the forward for ParaphraseGPT, but we now want to produce a logit for each token in our sequence;
    not just the last token! This will allow our model to learn the natural language distribution that composes sonnets,
    not just the distribution over next tokens for the last token!
    """
    ### YOUR CODE HERE
    # Run GPT-2
    outputs = self.gpt(input_ids=input_ids, attention_mask=attention_mask)

    # Hidden states for every token
    hidden_states = outputs['last_hidden_state']   # [batch, seq_len, hidden]

    # Convert to vocabulary logits
    logits = self.gpt.hidden_state_to_token(hidden_states)

    return logits


  def get_device(self):
    for param in self.gpt.parameters():
      return param.device

  @torch.no_grad()
  def generate(
    self,
    encoding,
    temperature=0.7,
    top_k=40,
    top_p=0.85,
    repetition_penalty=1.1,
    max_new_tokens=128,
    target_new_lines=11,
    newline_bias=2.0,
    line_length_soft_cap=12,
    min_new_tokens_before_eos=30
  ):
    """
    Generate the rest of a sonnet autoregressively.

    Improvements over the starter code:
    1. Stops when we reach the target number of total lines (default: 14)
    2. Uses both top-k and top-p filtering for more stable sampling
    3. Applies light repetition penalty to reduce loops
    4. Removes brittle string slicing at decode time
    5. Keeps generation aligned with the sonnet task: continue from first 3 lines

    Args:
        encoding: tokenized prompt ids of shape [1, seq_len]
        temperature: softmax temperature; lower = more conservative
        top_k: keep only the top_k highest logit tokens before nucleus filtering
        top_p: nucleus sampling threshold
        repetition_penalty: penalize tokens already generated
        max_new_tokens: max number of tokens to generate beyond the prompt
        target_total_lines: stop once the full decoded sonnet reaches this many lines

    Returns:
        token_ids: full generated token ids including the prompt
        generated_output: decoded full text including the prompt
    """
    device = self.get_device()
    token_ids = encoding.to(device)
    # attention mask is all ones because we're generating one contiguous sequence
    attention_mask = torch.ones_like(token_ids, dtype=torch.int64, device=device)

    # store the original prompt len so we know how many new tokens we added
    prompt_len = token_ids.shape[1]

    # use newline token to stop after generating ~11 more sonnet lines
    newline_ids = self.tokenizer.encode("\n", add_special_tokens=False)
    newline_token_id = newline_ids[0] if len(newline_ids) > 0 else None
    generated_newlines = 0

    for _ in range(max_new_tokens):
      # forward pass: get logits for every position, then keep only the last step
      logits_sequence = self.forward(token_ids, attention_mask)
      next_token_logits = logits_sequence[:, -1, :]

      # apply repetition penalty to discourage loops
      # for every token already generated, slightly lower its attractiveness
      if repetition_penalty != 1.0:
        generated_token_set = set(token_ids[0].tolist())
        for token_id in generated_token_set:
          if next_token_logits[0, token_id] > 0:
            next_token_logits[0, token_id] /= repetition_penalty
          else:
            next_token_logits[0, token_id] *= repetition_penalty

      # temperature scaling where lower temp = less randomness
      next_token_logits = next_token_logits / temperature

      # encourage a newline when the current generated line is getting long
      if newline_token_id is not None:
        continuation_ids = token_ids[0, prompt_len:].tolist()

        if newline_token_id in continuation_ids:
          last_newline_pos = len(continuation_ids) - 1 - continuation_ids[::-1].index(newline_token_id)
          tokens_since_newline = len(continuation_ids) - last_newline_pos - 1
        else:
          tokens_since_newline = len(continuation_ids)

        if tokens_since_newline >= line_length_soft_cap:
          next_token_logits[:, newline_token_id] += newline_bias

        
      # ---------- Top-k filtering ----------
      if top_k is not None and top_k > 0:
        k = min(top_k, next_token_logits.size(-1))
        kth_vals = torch.topk(next_token_logits, k, dim=-1).values[:, -1].unsqueeze(-1)
        next_token_logits = torch.where(
          next_token_logits < kth_vals,
          torch.full_like(next_token_logits, -float("inf")),
          next_token_logits,
        )

      # convert filtered logits to probabilities before top-p filtering
      probs = torch.softmax(next_token_logits, dim=-1)

      # ---------- Top-p (nucleus) filtering ----------
      sorted_probs, sorted_indices = torch.sort(probs, descending=True, dim=-1)
      cumulative_probs = torch.cumsum(sorted_probs, dim=-1)

      # keep the smallest prefix whose cumulative probability exceeds top_p
      sorted_mask = cumulative_probs <= top_p
      sorted_mask[..., 1:] = sorted_mask[..., :-1].clone()
      sorted_mask[..., 0] = True  # always keep the best token

      filtered_sorted_probs = sorted_probs * sorted_mask
      filtered_sorted_probs = filtered_sorted_probs / filtered_sorted_probs.sum(dim=-1, keepdim=True)

      # sample one token from the filtered distribution
      sampled_sorted_idx = torch.multinomial(filtered_sorted_probs, num_samples=1)
      sampled_token = sorted_indices.gather(dim=-1, index=sampled_sorted_idx)

      sampled_id = sampled_token.item()

      num_generated_tokens = token_ids.shape[1] - prompt_len

      # stop if EOS token is reached / only allow EOS after enough continuation has been generated
      if sampled_id == self.tokenizer.eos_token_id:
        if num_generated_tokens >= min_new_tokens_before_eos:
          break
        else:
          continue

      # Append sampled token
      token_ids = torch.cat([token_ids, sampled_token], dim=1)
      attention_mask = torch.cat(
        [attention_mask, torch.ones((attention_mask.size(0), 1), dtype=torch.int64, device=device)],
        dim=1
      )

      # Count generated newlines so we stop around the rest of the sonnet.
      if newline_token_id is not None and sampled_id == newline_token_id:
        generated_newlines += 1
        if generated_newlines >= target_new_lines:
          break

    # Decode only the generated continuation for training preview/debugging.
    continuation_ids = token_ids[0, prompt_len:]
    generated_output = self.tokenizer.decode(continuation_ids, skip_special_tokens=True)

    return token_ids, generated_output


def save_model(model, optimizer, args, filepath):
  save_info = {
    'model': model.state_dict(),
    'optim': optimizer.state_dict(),
    'args': args,
    'system_rng': random.getstate(),
    'numpy_rng': np.random.get_state(),
    'torch_rng': torch.random.get_rng_state(),
  }

  torch.save(save_info, filepath)
  print(f"save the model to {filepath}")


def train(args):
  """Train GPT-2 for sonnet generation on the Sonnet dataset."""
  device = torch.device('cuda') if args.use_gpu else torch.device('cpu')
  # Create the data and its corresponding datasets and dataloader.
  sonnet_dataset = SonnetsDataset(args.sonnet_path)
  sonnet_dataloader = DataLoader(sonnet_dataset, shuffle=True, batch_size=args.batch_size,
                                 collate_fn=sonnet_dataset.collate_fn)

  # Create the held-out dataset: these only have the first 3 lines. Your job is to fill in the rest!
  held_out_sonnet_dataset = SonnetsDataset(args.held_out_sonnet_path)

  args = add_arguments(args)
  model = SonnetGPT(args)
  model = model.to(device)

  lr = args.lr
  optimizer = AdamW(model.parameters(), lr=lr)

  # change - track best & stop early to prevent overfit
  best_train_loss = float("inf")
  patience = 2
  epochs_without_improvement = 0
  min_delta = 0.01

  # Run for the specified number of epochs.
  for epoch in range(args.epochs):
    model.train()
    train_loss = 0.0
    num_batches = 0

    for batch in tqdm(sonnet_dataloader, desc=f'train-{epoch}', disable=TQDM_DISABLE):
      # Get the input and move it to the gpu (I do not recommend training this model on CPU).
      b_ids, b_mask = batch['token_ids'], batch['attention_mask']
      b_ids = b_ids.to(device)
      b_mask = b_mask.to(device)

      # Compute the loss, gradients, and update the model's parameters.
      optimizer.zero_grad()
      logits = model(b_ids, b_mask) # fwd pass

      # OUR CHANGE #
      # Shift logits left: predict token t+1 from positions up to t
      shift_logits = logits[:, :-1, :].contiguous()  # [batch, seq_len-1, vocab]
      shift_labels = b_ids[:, 1:].contiguous()       # [batch, seq_len-1]
      shift_mask = b_mask[:, 1:].contiguous()        # [batch, seq_len-1]

      # Ignore padded positions in the loss 
      # CrossEntropyLoss ignores label == -100
      shift_labels = shift_labels.masked_fill(shift_mask == 0, -100)

      # flatten for cross entropy
      shift_logits = rearrange(shift_logits, "b t d -> (b t) d")
      shift_labels = shift_labels.view(-1)

      loss = F.cross_entropy(shift_logits, shift_labels, ignore_index=-100)
      loss.backward()

      # stabilize training a bit
      torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

      optimizer.step()

      train_loss += loss.item()
      num_batches += 1

    train_loss = train_loss / num_batches
    print(f"Epoch {epoch}: train loss :: {train_loss :.3f}.")
    print('Generating several output sonnets...')
    model.eval()

    # CHANGE - only print 3 not all 
    num_previews = 3
    for i, batch in enumerate(held_out_sonnet_dataset):
      if i >= num_previews:
        break

      encoding = model.tokenizer(batch[1], return_tensors='pt', padding=True, truncation=True).to(device)
      output = model.generate(encoding['input_ids'], temperature=args.temperature, top_p=args.top_p)
      print(f'{batch[1]}{output[1]}\n\n')

    # save checkpoint
    save_model(model, optimizer, args, f'{epoch}_{args.filepath}')

    # NEW - TO SAVE BEST MODEL in comparison to delta
    if train_loss < best_train_loss - min_delta:
      best_train_loss = train_loss
      epochs_without_improvement = 0
      save_model(model, optimizer, args, f'best_{args.epochs-1}_{args.filepath}')
      print(f"New best model saved with train loss {best_train_loss:.3f}")
    else:
      epochs_without_improvement += 1
      print(f"No significant improvement for {epochs_without_improvement} epoch(s).")
    
    # TODO - early stopping condition to prevent overfitting
    if epochs_without_improvement >= patience:
      print(f"Early stopping triggered at epoch {epoch}.")
      break


@torch.no_grad()
def generate_submission_sonnets(args):
  device = torch.device('cuda') if args.use_gpu else torch.device('cpu')
  # saved = torch.load(f'{args.epochs-1}_{args.filepath}', weights_only=False) # OG version
  # NEW - load best model
  print(f"Loading model from best checkpoint...")
  saved = torch.load(f'best_{args.epochs-1}_{args.filepath}', weights_only=False)


  model = SonnetGPT(saved['args'])
  model.load_state_dict(saved['model'])
  model = model.to(device)
  model.eval()

  # Create the held-out dataset: these only have the first 3 lines. Your job is to fill in the rest!
  held_out_sonnet_dataset = SonnetsDataset(args.held_out_sonnet_path)

  generated_sonnets = []
  for batch in held_out_sonnet_dataset:
    sonnet_id = batch[0]
    encoding = model.tokenizer(batch[1], return_tensors='pt', padding=False, truncation=True).to(device)
    output = model.generate(encoding['input_ids'], temperature=args.temperature, top_p=args.top_p)[0][0]
    decoded_output = model.tokenizer.decode(output)
    full_sonnet = f'{decoded_output}\n\n'
    generated_sonnets.append((sonnet_id, full_sonnet))

    print(f'{decoded_output}\n\n')

  with open(args.sonnet_out, "w+") as f:
    f.write(f"--Generated Sonnets-- \n\n")
    for sonnet in generated_sonnets:
      f.write(f"\n{sonnet[0]}\n")
      f.write(sonnet[1])


def get_args():
  parser = argparse.ArgumentParser()

  parser.add_argument("--sonnet_path", type=str, default="data/sonnets.txt")
  parser.add_argument("--held_out_sonnet_path", type=str, default="data/sonnets_held_out.txt")
  parser.add_argument("--sonnet_out", type=str, default="predictions/generated_sonnets.txt")

  parser.add_argument("--seed", type=int, default=11711)
  parser.add_argument("--epochs", type=int, default=10)
  parser.add_argument("--use_gpu", action='store_true')

  # Generation parameters.
  parser.add_argument("--temperature", type=float, help="softmax temperature.", default=1.2)
  parser.add_argument("--top_p", type=float, help="Cumulative probability distribution for nucleus sampling.",
                      default=0.9)

  parser.add_argument("--batch_size", help='The training batch size.', type=int, default=8)
  parser.add_argument("--lr", type=float, help="learning rate", default=1e-5)
  parser.add_argument("--model_size", type=str, help="The model size as specified on hugging face.",
                      choices=['gpt2', 'gpt2-medium', 'gpt2-large', 'gpt2-xl'], default='gpt2')

  args = parser.parse_args()
  return args


def add_arguments(args):
  """Add arguments that are deterministic on model size."""
  if args.model_size == 'gpt2':
    args.d = 768
    args.l = 12
    args.num_heads = 12
  elif args.model_size == 'gpt2-medium':
    args.d = 1024
    args.l = 24
    args.num_heads = 16
  elif args.model_size == 'gpt2-large':
    args.d = 1280
    args.l = 36
    args.num_heads = 20
  else:
    raise Exception(f'{args.model_size} is not supported.')
  return args


if __name__ == "__main__":
  args = get_args()
  args.filepath = f'{args.epochs}-{args.lr}-sonnet.pt'  # Save path.
  seed_everything(args.seed)  # Fix the seed for reproducibility.
  train(args)
  generate_submission_sonnets(args)