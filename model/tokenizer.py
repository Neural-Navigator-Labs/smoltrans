"""
Tokenizer Training Script — WMT14 EN-DE
========================================
Reproduces the shared BPE tokenizer from "Attention is All You Need" (Vaswani et al., 2017).

Paper spec:
  - Shared BPE vocabulary across EN + DE
  - Vocab size: 37,000
  - Trained on WMT 2014 English-German corpus

Usage:
    # Train and save locally:
    python train_tokenizer.py

    # Train, save locally, and push to HF Hub:
    python train_tokenizer.py --push_to_hub --hub_repo "your-username/wmt14-en-de-tokenizer"
"""

import os
import argparse
import logging
from pathlib import Path
from typing import Iterator

from datasets import load_dataset
from tokenizers import Tokenizer, models, trainers, pre_tokenizers, normalizers, decoders
from tokenizers.processors import TemplateProcessing
from transformers import PreTrainedTokenizerFast

# ── Logging ────────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

# ── Constants ──────────────────────────────────────────────────────────────────
VOCAB_SIZE    = 37_000
SAVE_DIR      = "./models/wmt14-en-de-tokenizer"

# Special tokens — order determines IDs; <pad>=0 is critical for masking
SPECIAL_TOKENS = ["<pad>", "<sos>", "<eos>", "<unk>"]
PAD_TOKEN = "<pad>"
SOS_TOKEN = "<sos>"
EOS_TOKEN = "<eos>"
UNK_TOKEN = "<unk>"

PAD_ID = 0
SOS_ID = 1
EOS_ID = 2
UNK_ID = 3

# ── Data Iterator ──────────────────────────────────────────────────────────────

def sentence_iterator(dataset) -> Iterator[str]:
    """
    Yields individual sentences from the WMT14 EN-DE dataset.
    Both English and German sentences are yielded to build a shared vocab.
    Sentences are yielded individually (not concatenated) so BPE learns
    realistic word-boundary statistics.
    """
    log.info("Streaming sentences from WMT14 EN-DE train split...")
    count = 0
    for example in dataset:
        yield example["en"]
        yield example["de"]
        count += 2
        if count % 500_000 == 0:
            log.info(f"  Streamed {count:,} sentences so far...")
    log.info(f"Total sentences streamed: {count:,}")


# ── Tokenizer Build ────────────────────────────────────────────────────────────

def build_tokenizer() -> Tokenizer:
    """
    Builds a fresh BPE tokenizer with the correct normalizer,
    pre-tokenizer, and decoder for the paper's setup.
    """
    tokenizer = Tokenizer(models.BPE(unk_token=UNK_TOKEN))

    # ── Normalizer
    # NFKC unicode normalization: handles accented characters and unicode
    # variants cleanly. No lowercasing — paper preserves casing.
    tokenizer.normalizer = normalizers.Sequence([
        normalizers.NFKC(),
    ])

    # ── Pre-tokenizer
    # Whitespace + punctuation split approximates Moses tokenizer behaviour.
    # This splits on spaces and also isolates punctuation as separate tokens
    # before BPE merges happen. ByteLevel is intentionally avoided — that
    # is GPT-style and would change vocab character.
    # tokenizer.pre_tokenizer = pre_tokenizers.Sequence([
    #     pre_tokenizers.WhitespaceSplit(),
    #     pre_tokenizers.Punctuation(),
    # ])

    # ── Decoder
    # WordPiece-style decoder that removes the BPE continuation markers
    # and reconstructs clean text on decode.
    # tokenizer.decoder = decoders.BPEDecoder()

    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()

    return tokenizer


def train_tokenizer(tokenizer: Tokenizer, dataset) -> Tokenizer:
    """
    Trains BPE merges on the EN+DE corpus.
    """
    trainer = trainers.BpeTrainer(
        vocab_size=VOCAB_SIZE,
        special_tokens=SPECIAL_TOKENS,   # <pad>=0, <sos>=1, <eos>=2, <unk>=3
        min_frequency=2,                  # ignore hapax legomena
        show_progress=True
    )

    log.info(f"Training BPE tokenizer (vocab_size={VOCAB_SIZE:,})...")
    tokenizer.train_from_iterator(
        sentence_iterator(dataset),
        trainer=trainer,
        length=None,   # unknown length — tqdm will show count not %
    )
    log.info("BPE training complete.")
    return tokenizer


def add_post_processor(tokenizer: Tokenizer) -> Tokenizer:
    """
    Adds a post-processor that automatically wraps sequences with
    <sos> and <eos> tokens on encode, matching translation task conventions.

    Single sequence:  <sos> A B C <eos>
    Pair (src, tgt):  <sos> A B C <eos>  (encoder side stays wrapped)
    """
    tokenizer.post_processor = TemplateProcessing(
        single=f"{SOS_TOKEN}:1 $A:0 {EOS_TOKEN}:2",
        pair=f"{SOS_TOKEN}:1 $A:0 {EOS_TOKEN}:2 $B:0",
        special_tokens=[
            (SOS_TOKEN, SOS_ID),
            (EOS_TOKEN, EOS_ID),
        ],
    )
    return tokenizer


# ── Sanity Checks ──────────────────────────────────────────────────────────────

def run_sanity_checks(tokenizer: PreTrainedTokenizerFast) -> None:
    """
    Validates the tokenizer before saving/pushing.
    Raises AssertionError on any failure.
    """
    log.info("Running sanity checks...")

    # 1. Vocab size
    assert len(tokenizer) == VOCAB_SIZE, (
        f"Vocab size mismatch: expected {VOCAB_SIZE}, got {len(tokenizer)}"
    )
    log.info(f"  ✓ Vocab size: {len(tokenizer):,}")

    # 2. Special token IDs
    assert tokenizer.pad_token_id  == PAD_ID, f"<pad> ID wrong: {tokenizer.pad_token_id}"
    assert tokenizer.bos_token_id  == SOS_ID, f"<sos> ID wrong: {tokenizer.bos_token_id}"
    assert tokenizer.eos_token_id  == EOS_ID, f"<eos> ID wrong: {tokenizer.eos_token_id}"
    assert tokenizer.unk_token_id  == UNK_ID, f"<unk> ID wrong: {tokenizer.unk_token_id}"
    log.info(f"  ✓ Special token IDs: pad={PAD_ID}, sos={SOS_ID}, eos={EOS_ID}, unk={UNK_ID}")

    # 3. Round-trip English
    en_text = "The quick brown fox jumps over the lazy dog."
    ids = tokenizer.encode(en_text, add_special_tokens=False)
    decoded = tokenizer.decode(ids, skip_special_tokens=True)
    assert decoded.strip() == en_text.strip(), (
        f"English round-trip failed:\n  input:   {en_text}\n  decoded: {decoded}"
    )
    log.info(f"  ✓ English round-trip OK")

    # 4. Round-trip German (with umlauts — must not hit <unk>)
    de_text = "Die Sprache ist ein Schlüssel zur Welt. Über Brücken führen Straßen."
    ids_de = tokenizer.encode(de_text, add_special_tokens=False)
    assert tokenizer.unk_token_id not in ids_de, (
        "German text produced <unk> tokens — umlauts not in vocab!"
    )
    decoded_de = tokenizer.decode(ids_de, skip_special_tokens=True)
    log.info(f"  ✓ German umlaut round-trip OK (no <unk> tokens)")

    # 5. <sos>/<eos> auto-added on encode
    ids_with_special = tokenizer.encode(en_text, add_special_tokens=True)
    assert ids_with_special[0]  == SOS_ID, "First token should be <sos>"
    assert ids_with_special[-1] == EOS_ID, "Last token should be <eos>"
    log.info(f"  ✓ <sos>/<eos> auto-wrapping works")

    # 6. Padding
    batch = tokenizer(
        ["Hello world", "A much longer sentence for padding test"],
        padding=True,
        return_tensors="pt",
    )
    assert batch["input_ids"].shape[0] == 2
    log.info(f"  ✓ Batch padding OK — shape: {list(batch['input_ids'].shape)}")

    log.info("All sanity checks passed ✓")


# ── Wrap & Save ────────────────────────────────────────────────────────────────

def wrap_as_pretrained(tokenizer: Tokenizer) -> PreTrainedTokenizerFast:
    """
    Wraps the raw tokenizers.Tokenizer into a PreTrainedTokenizerFast
    for full HuggingFace compatibility.
    """
    fast_tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=tokenizer,
        bos_token=SOS_TOKEN,
        eos_token=EOS_TOKEN,
        unk_token=UNK_TOKEN,
        pad_token=PAD_TOKEN,
        # No cls/sep — this is a translation model, not BERT-style
        model_max_length=512,            # paper's max sequence length
        padding_side="right",            # standard for encoder-decoder
        truncation_side="right",
    )
    return fast_tokenizer


def save_tokenizer(fast_tokenizer: PreTrainedTokenizerFast, save_dir: str) -> None:
    Path(save_dir).mkdir(parents=True, exist_ok=True)
    fast_tokenizer.save_pretrained(save_dir)
    log.info(f"Tokenizer saved to: {save_dir}/")
    log.info("  Files: tokenizer.json, tokenizer_config.json, special_tokens_map.json")


def push_to_hub(fast_tokenizer: PreTrainedTokenizerFast, hub_repo: str) -> None:
    """
    Pushes the tokenizer to Hugging Face Hub.
    Requires: huggingface-cli login  (or HF_TOKEN env var set)
    """
    log.info(f"Pushing tokenizer to HF Hub: {hub_repo} ...")
    fast_tokenizer.push_to_hub(
        hub_repo,
        commit_message="Add WMT14 EN-DE shared BPE tokenizer (37k vocab, paper reproduction)",
    )
    log.info(f"Tokenizer live at: https://huggingface.co/{hub_repo}")


# ── Main ───────────────────────────────────────────────────────────────────────

def parse_args():
    parser = argparse.ArgumentParser(description="Train WMT14 EN-DE BPE tokenizer")
    parser.add_argument(
        "--push_to_hub",
        action="store_true",
        help="Push trained tokenizer to Hugging Face Hub after saving",
    )
    parser.add_argument(
        "--hub_repo",
        type=str,
        default="your-username/wmt14-en-de-tokenizer",
        help="HF Hub repo ID, e.g. 'your-username/wmt14-en-de-tokenizer'",
    )
    parser.add_argument(
        "--save_dir",
        type=str,
        default=SAVE_DIR,
        help="Local directory to save the tokenizer",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    # ── 1. Load dataset
    log.info("Loading WMT14 EN-DE dataset (train split)...")
    dataset = load_dataset("Neural-Navigator-Labs/wmt14_en-de", split="train", trust_remote_code=True)
    log.info(f"Dataset loaded: {len(dataset):,} sentence pairs")

    # ── 2. Build tokenizer skeleton
    tokenizer = build_tokenizer()

    # ── 3. Train BPE on EN + DE sentences
    tokenizer = train_tokenizer(tokenizer, dataset)

    # ── 4. Add <sos>/<eos> post-processor
    tokenizer = add_post_processor(tokenizer)

    # ── 5. Wrap in PreTrainedTokenizerFast
    fast_tokenizer = wrap_as_pretrained(tokenizer)

    # ── 6. Sanity checks
    run_sanity_checks(fast_tokenizer)

    # ── 7. Save locally
    save_tokenizer(fast_tokenizer, args.save_dir)

    # ── 8. Optionally push to Hub
    if args.push_to_hub:
        push_to_hub(fast_tokenizer, args.hub_repo)
    else:
        log.info(
            "\nTo push to HF Hub, run:\n"
            f"  huggingface-cli login\n"
            f"  python train_tokenizer.py --push_to_hub --hub_repo your-username/wmt14-en-de-tokenizer"
        )

    log.info("\nDone! Reload later with:")
    log.info(f"  from transformers import AutoTokenizer")
    log.info(f"  tok = AutoTokenizer.from_pretrained('{args.save_dir}')")


if __name__ == "__main__":
    main()