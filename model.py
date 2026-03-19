"""
Minimal GPT-style Transformer for Mechanistic Interpretability experiments.

Architecture:
    - 1 layer, 4 attention heads, d_model=64
    - W_Q / W_K / W_V are stored per-head as nn.Parameter for direct access
    - Causal (autoregressive) attention mask
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class MultiHeadAttention(nn.Module):
    """
    Multi-head causal self-attention.

    Weight matrices are stored as explicit Parameters so researchers can
    inspect them directly:
        attn.W_Q  shape: (n_heads, d_model, d_head)
        attn.W_K  shape: (n_heads, d_model, d_head)
        attn.W_V  shape: (n_heads, d_model, d_head)
        attn.W_O  shape: (n_heads, d_head, d_model)
    """

    def __init__(self, d_model: int, n_heads: int):
        super().__init__()
        assert d_model % n_heads == 0
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.scale = math.sqrt(self.d_head)

        # Per-head weight matrices — the core of interpretability analysis
        self.W_Q = nn.Parameter(torch.empty(n_heads, d_model, self.d_head))
        self.W_K = nn.Parameter(torch.empty(n_heads, d_model, self.d_head))
        self.W_V = nn.Parameter(torch.empty(n_heads, d_model, self.d_head))
        self.W_O = nn.Parameter(torch.empty(n_heads, self.d_head, d_model))
        self.b_O = nn.Parameter(torch.zeros(d_model))

        self._init_weights()

    def _init_weights(self):
        for w in (self.W_Q, self.W_K, self.W_V, self.W_O):
            nn.init.xavier_uniform_(w.view(w.shape[0], -1).unsqueeze(0)
                                    .squeeze(0)
                                    .reshape(w.shape[0], -1))
        # re-init properly per head
        for w in (self.W_Q, self.W_K, self.W_V, self.W_O):
            for h in range(w.shape[0]):
                nn.init.xavier_uniform_(w[h])

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            x: (batch, seq_len, d_model)
        Returns:
            out:      (batch, seq_len, d_model)
            attn_w:   (batch, n_heads, seq_len, seq_len)  attention weights
        """
        B, T, _ = x.shape

        # Project to Q, K, V for each head: (B, n_heads, T, d_head)
        Q = torch.einsum("btd,hdk->bhtk", x, self.W_Q)
        K = torch.einsum("btd,hdk->bhtk", x, self.W_K)
        V = torch.einsum("btd,hdk->bhtk", x, self.W_V)

        # Scaled dot-product attention with causal mask
        # Q,K,V shape: (B, H, T, d_head)
        scores = torch.einsum("bhid,bhjd->bhij", Q, K) / self.scale  # (B,H,T,T)
        causal_mask = torch.triu(
            torch.ones(T, T, device=x.device, dtype=torch.bool), diagonal=1
        )
        scores = scores.masked_fill(causal_mask, float("-inf"))
        attn_w = F.softmax(scores, dim=-1)  # (B, H, T, T)

        # Weighted sum of values
        context = torch.einsum("bhij,bhjd->bhid", attn_w, V)  # (B,H,T,d_head)

        # Project back to d_model and sum over heads
        out = torch.einsum("bhtd,hde->bte", context, self.W_O) + self.b_O

        return out, attn_w


class FeedForward(nn.Module):
    def __init__(self, d_model: int, d_ff: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Linear(d_ff, d_model),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class TransformerBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = MultiHeadAttention(d_model, n_heads)
        self.ln2 = nn.LayerNorm(d_model)
        self.ff = FeedForward(d_model, d_ff)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        attn_out, attn_w = self.attn(self.ln1(x))
        x = x + attn_out
        x = x + self.ff(self.ln2(x))
        return x, attn_w


class MinGPT(nn.Module):
    """
    Minimal single-layer GPT-style Transformer.

    Default hyperparameters are tuned for the Induction Head task.

    Quick access to weight matrices:
        model.blocks[0].attn.W_Q  # (n_heads, d_model, d_head)
        model.blocks[0].attn.W_K
        model.blocks[0].attn.W_V
        model.blocks[0].attn.W_O
    """

    def __init__(
        self,
        vocab_size: int = 20,
        seq_len: int = 11,
        d_model: int = 64,
        n_heads: int = 4,
        n_layers: int = 1,
        d_ff: int = 256,
    ):
        super().__init__()
        self.seq_len = seq_len

        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(seq_len, d_model)

        self.blocks = nn.ModuleList(
            [TransformerBlock(d_model, n_heads, d_ff) for _ in range(n_layers)]
        )
        self.ln_f = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

        # Tie input/output embeddings (common GPT practice)
        self.lm_head.weight = self.tok_emb.weight

        self._init_weights()

    def _init_weights(self):
        nn.init.normal_(self.tok_emb.weight, std=0.02)
        nn.init.normal_(self.pos_emb.weight, std=0.02)

    def forward(
        self, idx: torch.Tensor
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        """
        Args:
            idx: (batch, seq_len) token indices
        Returns:
            logits:    (batch, seq_len, vocab_size)
            attn_maps: list of (batch, n_heads, seq_len, seq_len) per layer
        """
        B, T = idx.shape
        pos = torch.arange(T, device=idx.device)

        x = self.tok_emb(idx) + self.pos_emb(pos)

        attn_maps = []
        for block in self.blocks:
            x, attn_w = block(x)
            attn_maps.append(attn_w)

        x = self.ln_f(x)
        logits = self.lm_head(x)
        return logits, attn_maps
