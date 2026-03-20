import os
import math
import time
import logging
import argparse
from pathlib import Path
from typing import List, Dict, Tuple
from dataclasses import dataclass, field

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torch.utils.tensorboard import SummaryWriter

from accelerate import Accelerator
from accelerate.utils import set_seed

from datasets import load_dataset
from transformers import AutoTokenizer, get_scheduler
from torch.optim import AdamW
import evaluate

from model.smol_trans import SmolTransConfig, SmolTransModel


# ── Logging ────────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)


# ── Training Config ────────────────────────────────────────────────────────────

@dataclass
class TrainingConfig:
    # ── Paths
    tokenizer_path: str = "./models/wmt14-en-de-tokenizer"  # from train_tokenizer.py
    output_dir: str = "./models/smoltrans-checkpoints"
    hub_repo: str = "Neural-Navigator-Labs/smoltrans-en-de"

    # ── Data
    max_seq_len: int = 512  # truncate sequences longer than this
    # Token-level batching — paper uses ~25k src + ~25k tgt tokens per batch
    # With 2 GPUs, each GPU sees ~12.5k tokens; we accumulate to hit 25k
    tokens_per_batch: int = 25_000  # target tokens per gradient update
    max_batch_tokens: int = 4_000  # max tokens in a single forward pass per GPU
    # increase if VRAM allows

    # ── Optimiser (paper Section 5.3)
    beta1: float = 0.9
    beta2: float = 0.98  # paper uses 0.98, not default 0.999
    eps: float = 1e-9
    weight_decay: float = 0.0  # paper does not use weight decay

    # ── LR Schedule (paper eq. 3)
    warmup_steps: int = 4_000

    # ── Training duration
    # Paper trains base model for 100k steps
    max_train_steps: int = 100_000

    # ── Evaluation
    eval_every_steps: int = 1_000  # BLEU + val loss every N steps
    # also runs at end of every epoch

    # ── Checkpointing
    save_every_steps: int = 5_000
    keep_best_k: int = 3  # keep top-K checkpoints by val loss

    # ── Misc
    seed: int = 42
    log_every: int = 50  # log train loss every N steps
    push_to_hub: bool = False  # set True to push after training


# ── Dataset ────────────────────────────────────────────────────────────────────

class WMT14Dataset(Dataset):
    """
    Wraps WMT14 EN-DE split.
    Returns raw sentence pairs — collation (tokenization + padding) happens in collator.
    """

    def __init__(self, split: str):
        log.info(f"Loading WMT14 EN-DE ({split})...")
        ds = load_dataset("wmt/wmt14", "de-en", split=split, trust_remote_code=True)
        # Store as list of (en, de) tuples for fast indexing
        self.pairs = [(ex["translation"]["en"], ex["translation"]["de"]) for ex in ds]
        log.info(f"  {len(self.pairs):,} sentence pairs loaded")

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, idx: int) -> Tuple[str, str]:
        return self.pairs[idx]


class TokenBatchSampler:
    """
    Groups sentence pairs into batches where the total token count
    (src + tgt) stays close to max_batch_tokens.

    This matches the paper's batching strategy (Section 5.1):
    "Each training batch contained a set of sentence pairs containing
    approximately 25000 source tokens and 25000 target tokens."

    Since we don't know true token counts before tokenization, we use
    character length as a fast proxy (good enough for BPE).
    Sentences are sorted by length first to minimise padding waste.
    """

    def __init__(
            self,
            dataset: WMT14Dataset,
            max_batch_tokens: int,
            shuffle: bool = True,
            seed: int = 42,
    ):
        self.dataset = dataset
        self.max_batch_tokens = max_batch_tokens
        self.shuffle = shuffle
        self.seed = seed
        self.epoch = 0

        # Precompute approximate token counts (chars / 4 ≈ BPE tokens)
        self.approx_lens = [
            (len(en) + len(de)) // 4
            for en, de in dataset.pairs
        ]

    def __iter__(self):
        # Sort indices by approximate length (longest first → less padding)
        indices = sorted(range(len(self.dataset)), key=lambda i: self.approx_lens[i], reverse=True)

        # Optionally shuffle within length buckets to add randomness
        if self.shuffle:
            import random
            rng = random.Random(self.seed + self.epoch)
            # Shuffle in chunks of 1000 to preserve rough length ordering
            chunk = 1000
            for i in range(0, len(indices), chunk):
                bucket = indices[i:i + chunk]
                rng.shuffle(bucket)
                indices[i:i + chunk] = bucket

        # Greedy bin-packing into token-budget batches
        batch = []
        batch_tokens = 0

        for idx in indices:
            approx = max(self.approx_lens[idx], 1)
            # If adding this sentence would exceed budget, yield current batch
            if batch and (batch_tokens + approx > self.max_batch_tokens):
                yield batch
                batch = []
                batch_tokens = 0
            batch.append(idx)
            batch_tokens += approx

        if batch:
            yield batch

    def set_epoch(self, epoch: int):
        self.epoch = epoch

    def __len__(self):
        # Approximate — actual count varies by shuffle
        total = sum(self.approx_lens)
        return max(1, total // self.max_batch_tokens)


class Seq2SeqCollator:
    """
    Tokenizes a batch of (en, de) pairs and builds:
        encoder_input_ids:  [B, src_len]  — source (EN), padded
        decoder_input_ids:  [B, tgt_len]  — target right-shifted: <sos> w1 w2 ... wN
        labels:             [B, tgt_len]  — target left-shifted:         w1 w2 ... wN <eos>

    The shift is what enables teacher-forcing:
        At position t, decoder sees tokens 0..t-1 and must predict token t.
    """

    def __init__(self, tokenizer, max_seq_len: int, pad_id: int):
        self.tokenizer = tokenizer
        self.max_seq_len = max_seq_len
        self.pad_id = pad_id

    def __call__(self, batch: List[Tuple[str, str]]) -> Dict[str, torch.Tensor]:
        src_texts = [pair[0] for pair in batch]
        tgt_texts = [pair[1] for pair in batch]

        # Tokenize — add_special_tokens=True adds <sos> and <eos> (from post-processor)
        src_enc = self.tokenizer(
            src_texts,
            padding=True,
            truncation=True,
            max_length=self.max_seq_len,
            return_tensors="pt",
            add_special_tokens=True,
        )
        tgt_enc = self.tokenizer(
            tgt_texts,
            padding=True,
            truncation=True,
            max_length=self.max_seq_len + 1,  # +1 because we'll trim after shift
            return_tensors="pt",
            add_special_tokens=True,
        )

        # tgt_ids shape: [B, tgt_len]
        # After tokenization with post-processor:
        #   tgt_ids = [<sos>, w1, w2, ..., wN, <eos>]
        tgt_ids = tgt_enc["input_ids"]

        # decoder_input = everything except last token:  <sos> w1 w2 ... wN
        # labels        = everything except first token:       w1 w2 ... wN <eos>
        decoder_input_ids = tgt_ids[:, :-1].contiguous()
        labels = tgt_ids[:, 1:].contiguous()

        # Pad positions in labels → pad_id so they're ignored in loss
        # (tgt padding from tokenizer is already pad_id, this is a safety measure)
        tgt_attention_mask = tgt_enc["attention_mask"][:, 1:].contiguous()
        labels = labels.masked_fill(tgt_attention_mask == 0, self.pad_id)

        return {
            "encoder_input_ids": src_enc["input_ids"],
            "decoder_input_ids": decoder_input_ids,
            "labels": labels,
        }


# ── LR Scheduler ──────────────────────────────────────────────────────────────

def get_paper_lr_lambda(d_model: int, warmup_steps: int):
    """
    Returns a lambda for LambdaLR implementing the paper's schedule (eq. 3):

        lr = d_model^(-0.5) * min(step^(-0.5), step * warmup_steps^(-1.5))

    Note: LambdaLR multiplies base_lr by the returned value.
          We set base_lr=1.0 in the optimizer so the lambda IS the lr.
          Step is 1-indexed to avoid division by zero.
    """
    d_model_factor = d_model ** -0.5

    def lr_lambda(current_step: int) -> float:
        step = max(current_step, 1)  # 1-indexed, never zero
        warmup_factor = step * (warmup_steps ** -1.5)
        decay_factor = step ** -0.5
        return d_model_factor * min(decay_factor, warmup_factor)

    return lr_lambda


# ── Gradient Norm ──────────────────────────────────────────────────────────────

def get_grad_norm(model: nn.Module) -> float:
    """Compute global gradient L2 norm across all parameters."""
    total_norm = 0.0
    for p in model.parameters():
        if p.grad is not None:
            total_norm += p.grad.detach().float().norm(2).item() ** 2
    return math.sqrt(total_norm)


# ── Checkpoint Manager ─────────────────────────────────────────────────────────

class CheckpointManager:
    """
    Saves checkpoints and keeps only the best K by validation loss.
    Checkpoints are saved as HF model directories (config.json + model.safetensors).
    """

    def __init__(self, output_dir: str, keep_best_k: int):
        self.output_dir = Path(output_dir)
        self.keep_best_k = keep_best_k
        self.checkpoints: List[Tuple[float, Path]] = []  # (val_loss, path)

    def save(self, model: SmolTransModel, step: int, val_loss: float, accelerator: Accelerator):
        """Save checkpoint; prune if more than keep_best_k exist."""
        if not accelerator.is_main_process:
            return

        ckpt_dir = self.output_dir / f"checkpoint-step-{step:07d}"
        # unwrap DDP wrapper before saving
        unwrapped = accelerator.unwrap_model(model)
        unwrapped.save_pretrained(ckpt_dir)
        log.info(f"Saved checkpoint → {ckpt_dir}  (val_loss={val_loss:.4f})")

        self.checkpoints.append((val_loss, ckpt_dir))
        # Sort by val_loss ascending; keep best K, delete rest
        self.checkpoints.sort(key=lambda x: x[0])
        while len(self.checkpoints) > self.keep_best_k:
            _, old_path = self.checkpoints.pop()  # worst checkpoint
            if old_path.exists():
                import shutil
                shutil.rmtree(old_path)
                log.info(f"Pruned checkpoint: {old_path}")

    @property
    def best_checkpoint(self) -> Path:
        return self.checkpoints[0][1] if self.checkpoints else None


# ── Evaluation ─────────────────────────────────────────────────────────────────

@torch.no_grad()
def evaluate_model(
        model: SmolTransModel,
        val_loader: DataLoader,
        tokenizer,
        accelerator: Accelerator,
        cfg: TrainingConfig,
        beam_size: int = 4,
) -> Tuple[float, float]:
    """
    Runs validation loop.
    Returns (val_loss, bleu_score).

    Translation uses greedy decoding for speed during training.
    Beam search (beam_size=4, length_penalty=0.6) is used for final eval
    to match paper results — but greedy is 4x faster and correlates well.
    """
    model.eval()
    sacrebleu = evaluate.load("sacrebleu")

    total_loss = 0.0
    total_tokens = 0
    predictions = []
    references = []

    for batch in val_loader:
        # ── Val loss
        out = model(
            encoder_input_ids=batch["encoder_input_ids"],
            decoder_input_ids=batch["decoder_input_ids"],
            labels=batch["labels"],
        )
        # Count non-pad tokens for proper averaging
        n_tokens = batch["labels"].ne(tokenizer.pad_token_id).sum().item()
        total_loss += out.loss.item() * n_tokens
        total_tokens += n_tokens

        # ── Greedy decoding for BLEU
        translations = greedy_decode(
            model=model,
            src_ids=batch["encoder_input_ids"],
            tokenizer=tokenizer,
            max_len=cfg.max_seq_len,
            accelerator=accelerator,
        )
        predictions.extend(translations)

        # Decode reference labels (skip pad and special tokens)
        for label_ids in batch["labels"]:
            ref_tokens = label_ids[label_ids != tokenizer.pad_token_id]
            ref_text = tokenizer.decode(ref_tokens, skip_special_tokens=True)
            references.append([ref_text])  # sacrebleu expects list of refs per sentence

    # Gather across GPUs
    val_loss = total_loss / max(total_tokens, 1)

    # BLEU only on main process (sacrebleu is not distributed)
    bleu = 0.0
    if accelerator.is_main_process and predictions:
        result = sacrebleu.compute(predictions=predictions, references=references)
        bleu = result["score"]

    model.train()
    return val_loss, bleu


@torch.no_grad()
def greedy_decode(
        model: SmolTransModel,
        src_ids: torch.Tensor,
        tokenizer,
        max_len: int,
        accelerator: Accelerator,
) -> List[str]:
    """
    Greedy autoregressive decoding.
    Starts with <sos>, stops at <eos> or max_len.
    """
    bos_id = tokenizer.bos_token_id
    eos_id = tokenizer.eos_token_id
    pad_id = tokenizer.pad_token_id
    B = src_ids.size(0)

    # Start decoder with <sos>
    decoder_ids = torch.full((B, 1), bos_id, dtype=torch.long, device=src_ids.device)
    finished = torch.zeros(B, dtype=torch.bool, device=src_ids.device)

    for _ in range(max_len):
        logits = model(
            encoder_input_ids=src_ids,
            decoder_input_ids=decoder_ids,
        ).logits  # [B, current_len, vocab_size]

        # Take the last position's prediction
        next_token = logits[:, -1, :].argmax(dim=-1)  # [B]

        # Replace finished sequences with pad
        next_token = next_token.masked_fill(finished, pad_id)
        decoder_ids = torch.cat([decoder_ids, next_token.unsqueeze(1)], dim=1)

        # Mark sequences that just produced <eos>
        finished = finished | (next_token == eos_id)
        if finished.all():
            break

    # Decode to strings
    translations = []
    for seq in decoder_ids:
        # Strip <sos>, <eos>, padding
        text = tokenizer.decode(seq, skip_special_tokens=True)
        translations.append(text)

    return translations


def train(cfg: TrainingConfig):
    # ── 1. Accelerator — handles DDP + bf16 automatically
    accelerator = Accelerator(
        mixed_precision="bf16",
        gradient_accumulation_steps=1,  # we handle accumulation manually for token batching
        log_with=None,  # using TensorBoard directly
    )
    set_seed(cfg.seed)

    # ── 2. TensorBoard — main process only
    writer = None
    if accelerator.is_main_process:
        Path(cfg.output_dir).mkdir(parents=True, exist_ok=True)
        writer = SummaryWriter(log_dir=os.path.join(cfg.output_dir, "tensorboard"))
        log.info(f"TensorBoard: tensorboard --logdir {cfg.output_dir}/tensorboard")

    # ── 3. Tokenizer
    log.info("Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(cfg.tokenizer_path)

    # ── 4. Datasets
    train_dataset = WMT14Dataset("train")
    val_dataset = WMT14Dataset("validation")

    # ── 5. Samplers + Collator
    collator = Seq2SeqCollator(
        tokenizer=tokenizer,
        max_seq_len=cfg.max_seq_len,
        pad_id=tokenizer.pad_token_id,
    )

    train_sampler = TokenBatchSampler(
        dataset=train_dataset,
        max_batch_tokens=cfg.max_batch_tokens,
        shuffle=True,
        seed=cfg.seed,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_sampler=train_sampler,
        collate_fn=collator,
        num_workers=4,
        pin_memory=True,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=32,  # fixed batch size for eval — no need for token batching
        shuffle=False,
        collate_fn=collator,
        num_workers=4,
        pin_memory=True,
    )

    # ── 6. Model
    log.info("Building model...")
    model_config = SmolTransConfig(
        vocab_size=len(tokenizer),
        max_seq_len=cfg.max_seq_len,
    )
    model = SmolTransModel(model_config)

    if accelerator.is_main_process:
        n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        log.info(f"Model parameters: {n_params:,}")

    # ── 7. Optimizer
    # Paper uses Adam with β2=0.98, no weight decay
    # base_lr=1.0 because the lambda scheduler IS the full lr formula
    optimizer = AdamW(
        model.parameters(),
        lr=1.0,
        betas=(cfg.beta1, cfg.beta2),
        eps=cfg.eps,
        weight_decay=cfg.weight_decay,
    )

    # ── 8. LR Scheduler — paper equation 3
    lr_lambda = get_paper_lr_lambda(model_config.d_model, cfg.warmup_steps)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)

    # ── 9. Prepare with Accelerate — wraps model in DDP, moves to GPU
    model, optimizer, train_loader, val_loader, scheduler = accelerator.prepare(
        model, optimizer, train_loader, val_loader, scheduler
    )

    # ── 10. Checkpoint manager
    ckpt_manager = CheckpointManager(cfg.output_dir, cfg.keep_best_k)

    # ── Training state
    global_step = 0
    best_val_loss = float("inf")
    epoch = 0

    # Token accumulation for gradient accumulation to hit ~25k tokens/step
    accum_tokens = 0
    accum_loss = torch.tensor(0.0, device=accelerator.device)
    optimizer.zero_grad()

    log.info("Starting training...")
    log.info(f"  Target tokens/step: {cfg.tokens_per_batch:,}")
    log.info(f"  Max tokens/forward: {cfg.max_batch_tokens:,}")
    log.info(f"  Warmup steps:       {cfg.warmup_steps:,}")
    log.info(f"  Max train steps:    {cfg.max_train_steps:,}")

    # ────────────────────────────────────────────────────────────────────────────
    while global_step < cfg.max_train_steps:
        epoch += 1
        train_sampler.set_epoch(epoch)

        t_epoch_start = time.time()
        epoch_tokens = 0

        for batch in train_loader:
            if global_step >= cfg.max_train_steps:
                break

            t_step_start = time.time()

            # Count non-pad tokens in this batch (src + tgt)
            src_tokens = batch["encoder_input_ids"].ne(tokenizer.pad_token_id).sum().item()
            tgt_tokens = batch["labels"].ne(tokenizer.pad_token_id).sum().item()
            batch_tokens = src_tokens + tgt_tokens

            # ── Forward pass (inside accelerator context for gradient sync)
            with accelerator.accumulate(model):
                out = model(
                    encoder_input_ids=batch["encoder_input_ids"],
                    decoder_input_ids=batch["decoder_input_ids"],
                    labels=batch["labels"],
                )
                loss = out.loss
                accelerator.backward(loss)

                accum_loss = accum_loss + loss.detach()
                accum_tokens += batch_tokens
                epoch_tokens += batch_tokens

                # ── Gradient step when we've accumulated enough tokens
                if accum_tokens >= cfg.tokens_per_batch:
                    # Clip gradients — paper doesn't specify but 1.0 is standard
                    grad_norm = accelerator.clip_grad_norm_(model.parameters(), max_norm=1.0)

                    optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad()

                    global_step += 1
                    step_time = time.time() - t_step_start
                    tokens_per_sec = accum_tokens / step_time
                    avg_loss = (accum_loss / (accum_tokens / cfg.tokens_per_batch)).item()
                    perplexity = math.exp(min(avg_loss, 10))  # cap to avoid overflow
                    current_lr = scheduler.get_last_lr()[0]

                    # Reset accumulators
                    accum_loss = torch.tensor(0.0, device=accelerator.device)
                    accum_tokens = 0

                    # ── Logging
                    if accelerator.is_main_process and global_step % cfg.log_every == 0:
                        log.info(
                            f"step={global_step:6d} | loss={avg_loss:.4f} | ppl={perplexity:.2f} "
                            f"| lr={current_lr:.2e} | grad={grad_norm:.3f} | tok/s={tokens_per_sec:,.0f}"
                        )
                        if writer:
                            writer.add_scalar("train/loss", avg_loss, global_step)
                            writer.add_scalar("train/perplexity", perplexity, global_step)
                            writer.add_scalar("train/lr", current_lr, global_step)
                            writer.add_scalar("train/grad_norm", grad_norm, global_step)
                            writer.add_scalar("train/tokens_per_sec", tokens_per_sec, global_step)

                    # ── Step-level evaluation
                    if global_step % cfg.eval_every_steps == 0:
                        val_loss, bleu = evaluate_model(
                            model, val_loader, tokenizer, accelerator, cfg
                        )
                        if accelerator.is_main_process:
                            perp_val = math.exp(min(val_loss, 10))
                            log.info(
                                f"[EVAL step={global_step}] val_loss={val_loss:.4f} "
                                f"| val_ppl={perp_val:.2f} | BLEU={bleu:.2f}"
                            )
                            if writer:
                                writer.add_scalar("val/loss", val_loss, global_step)
                                writer.add_scalar("val/perplexity", perp_val, global_step)
                                writer.add_scalar("val/bleu", bleu, global_step)

                        ckpt_manager.save(model, global_step, val_loss, accelerator)

                    # ── Step-level checkpoint (independent of eval)
                    if global_step % cfg.save_every_steps == 0:
                        ckpt_manager.save(model, global_step, float("inf"), accelerator)

        # ── End of epoch evaluation
        log.info(f"Epoch {epoch} complete — running epoch-end evaluation...")
        val_loss, bleu = evaluate_model(
            model, val_loader, tokenizer, accelerator, cfg
        )
        if accelerator.is_main_process:
            perp_val = math.exp(min(val_loss, 10))
            epoch_time = time.time() - t_epoch_start
            log.info(
                f"[EPOCH {epoch}] val_loss={val_loss:.4f} | val_ppl={perp_val:.2f} "
                f"| BLEU={bleu:.2f} | epoch_tokens={epoch_tokens:,} | time={epoch_time:.0f}s"
            )
            if writer:
                writer.add_scalar("epoch/val_loss", val_loss, epoch)
                writer.add_scalar("epoch/val_ppl", perp_val, epoch)
                writer.add_scalar("epoch/bleu", bleu, epoch)

        ckpt_manager.save(model, global_step, val_loss, accelerator)

    # ── End of training
    log.info("Training complete.")

    if accelerator.is_main_process:
        if writer:
            writer.close()

        # Save final model
        final_dir = Path(cfg.output_dir) / "final"
        unwrapped = accelerator.unwrap_model(model)
        unwrapped.save_pretrained(final_dir)
        tokenizer.save_pretrained(final_dir)
        log.info(f"Final model saved → {final_dir}")

        if cfg.push_to_hub:
            log.info(f"Pushing to HF Hub: {cfg.hub_repo} ...")
            unwrapped.push_to_hub(cfg.hub_repo, commit_message="Training complete")
            tokenizer.push_to_hub(cfg.hub_repo)
            log.info(f"Model live at: https://huggingface.co/{cfg.hub_repo}")

    if ckpt_manager.best_checkpoint:
        log.info(f"Best checkpoint: {ckpt_manager.best_checkpoint}")


def parse_args() -> TrainingConfig:
    parser = argparse.ArgumentParser(description="Train SmolTrans on WMT14 EN-DE")
    parser.add_argument("--tokenizer_path", default="./models/wmt14-en-de-tokenizer")
    parser.add_argument("--output_dir", default="./models/smoltrans-checkpoints")
    parser.add_argument("--hub_repo", default="Neural-Navigator-Labs/smoltrans-en-de")
    parser.add_argument("--max_train_steps", type=int, default=100_000)
    parser.add_argument("--warmup_steps", type=int, default=4_000)
    parser.add_argument("--tokens_per_batch", type=int, default=25_000)
    parser.add_argument("--max_batch_tokens", type=int, default=4_000)
    parser.add_argument("--eval_every_steps", type=int, default=1_000)
    parser.add_argument("--save_every_steps", type=int, default=5_000)
    parser.add_argument("--max_seq_len", type=int, default=512)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--push_to_hub", action="store_true")
    args = parser.parse_args()

    cfg = TrainingConfig()
    for k, v in vars(args).items():
        setattr(cfg, k, v)
    return cfg


if __name__ == "__main__":
    cfg = parse_args()
    train(cfg)
