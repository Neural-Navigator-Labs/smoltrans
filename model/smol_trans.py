
import os
import json
import math
import argparse
import torch
import torch.nn as nn
# import tiktoken
from safetensors.torch import load_file
import torch
from torch import nn

import torch.nn.functional as F
from dataclasses import dataclass
from typing import Optional

from transformers import PretrainedConfig, PreTrainedModel
from transformers.modeling_outputs import ModelOutput



DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

PAD_ID = 100257
BOS_ID = 100258
EOS_ID = 100259


@dataclass
class SmolTransOutput(ModelOutput):
    """
    Output type for SmolTransModel.

    Args:
        loss:   Label-smoothed cross-entropy loss (only present when labels supplied).
        logits: Raw pre-softmax scores [batch, tgt_seq_len, vocab_size].
    """
    loss: Optional[torch.FloatTensor] = None
    logits: Optional[torch.FloatTensor] = None


class SmolTransConfig(PretrainedConfig):
    """
    Configuration for SmolTransModel.

    Defaults reproduce the Transformer Base from the paper:
        d_model=512, n_heads=8, n_layers=6, d_ff=2048, dropout=0.1

    To get Transformer Big:
        SmolTransConfig(d_model=1024, n_heads=16, d_ff=4096, dropout=0.3)
    """

    # Required by HF AutoModel registry — must be unique across your models
    model_type = "smoltrans"

    def __init__(
            self,
            vocab_size: int = 37_000,  # shared EN-DE BPE vocab (paper)
            d_model: int = 512,  # embedding / hidden dimension
            n_heads: int = 8,  # attention heads
            n_encoder_layers: int = 6,  # encoder stack depth
            n_decoder_layers: int = 6,  # decoder stack depth
            d_ff: int = 2048,  # feed-forward inner dimension
            max_seq_len: int = 512,  # maximum sequence length
            dropout: float = 0.1,  # dropout (0.3 for Big)
            label_smoothing: float = 0.1,  # paper Section 5.4
            pad_token_id: int = 0,  # <pad> token id
            bos_token_id: int = 1,  # <sos> token id
            eos_token_id: int = 2,  # <eos> token id
            **kwargs,
    ):
        # Pass HF standard names directly — no aliasing needed
        super().__init__(
            pad_token_id=pad_token_id,
            bos_token_id=bos_token_id,
            eos_token_id=eos_token_id,
            **kwargs,
        )
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_encoder_layers = n_encoder_layers
        self.n_decoder_layers = n_decoder_layers
        self.d_ff = d_ff
        self.max_seq_len = max_seq_len
        self.dropout = dropout
        self.label_smoothing = label_smoothing


def generate_positional_encoding(sequence_length, embedding_size):
    pe = torch.zeros((sequence_length, embedding_size))
    position = torch.arange(0, sequence_length, dtype=torch.float).unsqueeze(1)
    div_term = torch.exp(torch.arange(0, embedding_size, 2).float() * -(math.log(10000.0) / embedding_size))
    pe[:, 0::2] = torch.sin(position * div_term)
    pe[:, 1::2] = torch.cos(position * div_term)
    return pe


class AddNorm(nn.Module):
    def __init__(self, d_model, dropout=0.1):
        super().__init__()
        self.layer_norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, sublayer_output):
        return self.layer_norm(x + self.dropout(sublayer_output))


class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, num_heads, dropout=0.1):
        super().__init__()
        assert d_model % num_heads == 0
        self.d_model   = d_model
        self.num_heads = num_heads
        self.head_dim  = d_model // num_heads
        self.w_q = nn.Linear(d_model, d_model, bias=False)
        self.w_k = nn.Linear(d_model, d_model, bias=False)
        self.w_v = nn.Linear(d_model, d_model, bias=False)
        self.w_o = nn.Linear(d_model, d_model, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, mask=None):
        batch_size, seq_len, d_model = x.shape
        Q = self.w_q(x).view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        K = self.w_k(x).view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        V = self.w_v(x).view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.head_dim)
        if mask is not None:
            scores = scores.masked_fill(mask == 0, float("-inf"))
        attn_weights = torch.softmax(scores, dim=-1)
        attn_weights = self.dropout(attn_weights)
        output = torch.matmul(attn_weights, V)
        output = output.transpose(1, 2).contiguous().view(batch_size, seq_len, d_model)
        return self.w_o(output)


class MultiHeadCrossAttention(nn.Module):
    def __init__(self, d_model, num_heads, dropout=0.1):
        super().__init__()
        assert d_model % num_heads == 0
        self.d_model   = d_model
        self.num_heads = num_heads
        self.head_dim  = d_model // num_heads
        self.q_linear = nn.Linear(d_model, d_model, bias=False)
        self.k_linear = nn.Linear(d_model, d_model, bias=False)
        self.v_linear = nn.Linear(d_model, d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        self.dropout   = nn.Dropout(dropout)

    def forward(self, x_decoder, x_encoder, mask=None):
        batch_size, out_seq_len, _ = x_decoder.shape
        in_seq_len = x_encoder.shape[1]
        Q = self.q_linear(x_decoder).view(batch_size, out_seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        K = self.k_linear(x_encoder).view(batch_size, in_seq_len,  self.num_heads, self.head_dim).transpose(1, 2)
        V = self.v_linear(x_encoder).view(batch_size, in_seq_len,  self.num_heads, self.head_dim).transpose(1, 2)
        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.head_dim)
        if mask is not None:
            scores = scores.masked_fill(mask == 0, float("-inf"))
        attn_weights = torch.softmax(scores, dim=-1)
        attn_weights = self.dropout(attn_weights)
        context = torch.matmul(attn_weights, V)
        context = context.transpose(1, 2).contiguous().view(batch_size, out_seq_len, self.d_model)
        return self.out_proj(context)


class PositionedFeedForward(nn.Module):
    def __init__(self, d_model, d_ff, dropout=0.1):
        super().__init__()
        self.linear1 = nn.Linear(d_model, d_ff)
        self.relu    = nn.ReLU()
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(d_ff, d_model)

    def forward(self, x):
        return self.linear2(self.dropout(self.relu(self.linear1(x))))


class Encoder(nn.Module):
    def __init__(self, d_model, n_heads, d_ff, dropout=0.1):
        super().__init__()
        self.attn      = MultiHeadAttention(d_model, n_heads, dropout=dropout)
        self.add_norm1 = AddNorm(d_model, dropout=dropout)
        self.ffn       = PositionedFeedForward(d_model, d_ff=d_ff, dropout=dropout)
        self.add_norm2 = AddNorm(d_model, dropout=dropout)

    def forward(self, x, src_key_padding_mask=None):
        x = self.add_norm1(x, self.attn(x, mask=src_key_padding_mask))
        x = self.add_norm2(x, self.ffn(x))
        return x


class Decoder(nn.Module):
    def __init__(self, d_model, n_heads, d_ff, dropout=0.1):
        super().__init__()
        self.masked_multihead_attn = MultiHeadAttention(d_model, n_heads, dropout=dropout)
        self.add_norm1             = AddNorm(d_model, dropout=dropout)
        self.cross_attn            = MultiHeadCrossAttention(d_model, n_heads, dropout=dropout)
        self.add_norm2             = AddNorm(d_model, dropout=dropout)
        self.ffn                   = PositionedFeedForward(d_model, d_ff=d_ff, dropout=dropout)
        self.add_norm3             = AddNorm(d_model, dropout=dropout)

    def forward(self, x1, x2, src_mask=None):
        seq_len = x1.size(1)
        mask = torch.tril(torch.ones(seq_len, seq_len, device=x1.device)).unsqueeze(0).unsqueeze(0)
        x1 = self.add_norm1(x1, self.masked_multihead_attn(x1, mask=mask))
        x1 = self.add_norm2(x1, self.cross_attn(x1, x2, mask=src_mask))
        x1 = self.add_norm3(x1, self.ffn(x1))
        return x1


class SmolTransArchitecture(nn.Module):
    def __init__(self,
                 config: SmolTransConfig,
                 ):
        super().__init__()
        self.config=config
        self.d_model         = config.d_model
        self.token_embedding = nn.Embedding(config.vocab_size, config.d_model)
        self.register_buffer("positional_embedding", generate_positional_encoding(config.max_seq_len, config.d_model))
        self.encoder_layers  = nn.ModuleList([Encoder(config.d_model, config.n_heads, config.d_ff, config.dropout) for _ in range(config.n_encoder_layers)])
        self.decoder_layers  = nn.ModuleList([Decoder(config.d_model, config.n_heads, config.d_ff, config.dropout) for _ in range(config.n_decoder_layers)])
        self.linear_softmax  = nn.Linear(config.d_model, config.vocab_size, bias=False)
        self.pad_id=config.pad_token_id
        self.linear_softmax.weight = self.token_embedding.weight # weight tying
        self.dropout = nn.Dropout(config.dropout)

        self._init_weights()

    def _init_weights(self):
        """Xavier uniform initialization — standard for transformers."""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, mean=0, std=self.config.d_model ** -0.5)
                # Re-zero pad embedding so it never contributes to gradients
                if self.config.pad_token_id is not None:
                    nn.init.zeros_(module.weight[self.config.pad_token_id])

    def forward(self, encoder_input, decoder_input):
        enc_seq_len = encoder_input.size(1)
        dec_seq_len = decoder_input.size(1)

        src_padding_mask = (encoder_input != self.pad_id)  # [B, src_len]
        src_padding_mask = src_padding_mask.unsqueeze(1).unsqueeze(2)  # [B, 1, 1, src_len]

        x_enc = self.dropout(self.token_embedding(encoder_input) * math.sqrt(self.d_model) + self.positional_embedding[:enc_seq_len].unsqueeze(0))
        x_dec = self.dropout(self.token_embedding(decoder_input) * math.sqrt(self.d_model) + self.positional_embedding[:dec_seq_len].unsqueeze(0))

        for layer in self.encoder_layers:
            x_enc = layer(x_enc, src_key_padding_mask=src_padding_mask)

        for layer in self.decoder_layers:
            x_dec = layer(x_dec, x_enc, src_mask=src_padding_mask)

        return self.linear_softmax(x_dec)


# ----------------- HF Wrapper ----------------- #

class SmolTransModel(PreTrainedModel):
    """
    HuggingFace-compatible wrapper around SmolTransArchitecture.

    Inheriting PreTrainedModel gives you:
        • save_pretrained() / from_pretrained()
        • push_to_hub()
        • num_parameters()
        • gradient checkpointing support
        • automatic safetensors serialization
        • device_map / accelerate support
    """

    config_class = SmolTransConfig  # ties config ↔ model for AutoModel
    base_model_prefix = "smoltrans"

    def __init__(self, config: SmolTransConfig):
        super().__init__(config)
        self.smoltrans = SmolTransArchitecture(config)
        # HF convention: call post_init() at end of __init__
        self.post_init()

    def get_input_embeddings(self) -> nn.Embedding:
        """Required by PreTrainedModel for embedding resize utilities."""
        return self.smoltrans.token_embedding

    def set_input_embeddings(self, new_embeddings: nn.Embedding):
        self.smoltrans.token_embedding = new_embeddings
        # Re-tie weights after any embedding resize
        self.smoltrans.linear_softmax.weight = new_embeddings.weight

    def forward(
            self,
            encoder_input_ids: torch.Tensor,  # [B, src_len]
            decoder_input_ids: torch.Tensor,  # [B, tgt_len]
            labels: Optional[torch.Tensor] = None,  # [B, tgt_len]  — supply for training
            **kwargs,
    ) -> SmolTransOutput:
        """
        Args:
            encoder_input_ids: Tokenized source sentences.
            decoder_input_ids: Tokenized target sentences, right-shifted by one
                               (starts with <sos>, ends before <eos>).
            labels:            Target token ids shifted left by one (starts after <sos>,
                               ends with <eos>). Pad positions should be set to pad_id —
                               they are ignored in the loss.

        Returns:
            SmolTransOutput with .loss (if labels given) and .logits.
        """
        logits = self.smoltrans(encoder_input_ids, decoder_input_ids)
        # logits: [B, tgt_len, vocab_size]

        loss = None
        if labels is not None:
            loss = self._label_smoothed_cross_entropy(logits, labels)

        return SmolTransOutput(loss=loss, logits=logits)

    def _label_smoothed_cross_entropy(
            self,
            logits: torch.Tensor,  # [B, T, vocab_size]
            labels: torch.Tensor,  # [B, T]
    ) -> torch.Tensor:
        """
        Label-smoothed cross-entropy loss — paper Section 5.4.
        ε = 0.1 means the model is penalized for being too confident:
            true label gets probability (1 - ε) = 0.9
            all other labels share the remaining ε = 0.1 uniformly

        Pad positions (label == pad_id) are masked out and don't contribute to loss.
        """
        eps = self.config.label_smoothing
        vocab_size = logits.size(-1)

        # Flatten to [B*T, vocab_size] and [B*T]
        logits_flat = logits.view(-1, vocab_size)
        labels_flat = labels.view(-1)

        # Log-softmax — numerically stable
        log_probs = F.log_softmax(logits_flat, dim=-1)

        # Smooth target distribution:
        # true class → (1 - ε + ε/V),  other classes → ε/V
        with torch.no_grad():
            smooth_labels = torch.full_like(log_probs, eps / vocab_size)
            smooth_labels.scatter_(1, labels_flat.unsqueeze(1), 1.0 - eps + eps / vocab_size)

        # Loss = -sum(smooth_labels * log_probs)  per token
        loss_per_token = -(smooth_labels * log_probs).sum(dim=-1)

        # Mask out pad positions — they carry no learning signal
        pad_mask = labels_flat.ne(self.config.pad_token_id).float()
        loss = (loss_per_token * pad_mask).sum() / pad_mask.sum()

        return loss
