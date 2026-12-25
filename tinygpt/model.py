"""A GPT-2 style language model, written out piece by piece.

Shapes in comments use:
    B = batch size, T = sequence length (tokens), C = n_embd (channels),
    H = n_head, D = C // H (size of one head), V = vocab_size.

The data flow for one forward pass:

    token ids (B, T)
      -> token embedding + position embedding         (B, T, C)
      -> n_layer x Block:
            x = x + attention(layer_norm(x))           tokens look at earlier tokens
            x = x + mlp(layer_norm(x))                 each token "thinks" on its own
      -> final layer_norm
      -> lm_head: one score (logit) per vocabulary entry  (B, T, V)

The logits at position t are the model's prediction for token t + 1.
Module names follow OpenAI's GPT-2 (wte, wpe, h, c_attn, c_proj, ...).
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class GPTConfig:
    vocab_size: int = 65
    block_size: int = 256  # longest context the model can see
    n_layer: int = 6
    n_head: int = 6
    n_embd: int = 384
    dropout: float = 0.0
    bias: bool = True  # GPT-2 has biases in its Linear and LayerNorm layers
    # "manual" spells out the attention math below; "sdpa" calls PyTorch's
    # fused kernel (same result, faster, less memory). tests/ checks they agree.
    attention: str = "sdpa"

    def to_dict(self) -> dict:
        return asdict(self)


class KVCache:
    """Keys and values of the tokens seen so far, per layer.

    Generating token t+1 needs every earlier token's key and value, but those
    don't change once computed (a token only attends to the past). Keeping them
    turns each generation step from processing the whole context into
    processing one token.

    Without max_len, each step concatenates: simple, but it copies the whole
    cache every step (24 copies per token for GPT-2). With max_len, the memory
    is allocated once and each token is written into its slot, as inference
    servers do; vLLM goes further and pages it in fixed-size blocks, so many
    requests of different lengths can share GPU memory without waste.
    """

    def __init__(self, n_layer: int, max_len: int | None = None):
        self.max_len = max_len
        self.layers: list[tuple[torch.Tensor, torch.Tensor] | None] = [None] * n_layer
        self.lengths = [0] * n_layer

    @property
    def length(self) -> int:
        return self.lengths[0]

    def layer_length(self, layer: int) -> int:
        return self.lengths[layer]

    def append(self, layer: int, k: torch.Tensor, v: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Add (B, H, T, D) keys and values; return all of this layer's so far."""
        start, end = self.lengths[layer], self.lengths[layer] + k.size(2)
        self.lengths[layer] = end
        if self.max_len is None:
            if self.layers[layer] is not None:
                past_k, past_v = self.layers[layer]
                k, v = torch.cat([past_k, k], dim=2), torch.cat([past_v, v], dim=2)
            self.layers[layer] = (k, v)
            return k, v
        if self.layers[layer] is None:
            B, H, _, D = k.shape
            self.layers[layer] = (k.new_empty(B, H, self.max_len, D), v.new_empty(B, H, self.max_len, D))
        k_buf, v_buf = self.layers[layer]
        k_buf[:, :, start:end] = k
        v_buf[:, :, start:end] = v
        return k_buf[:, :, :end], v_buf[:, :, :end]

    def clear(self) -> None:
        """Forget the tokens; preallocated memory is kept for reuse."""
        self.lengths = [0] * len(self.lengths)
        if self.max_len is None:
            self.layers = [None] * len(self.layers)

    def nbytes(self) -> int:
        return sum(k.nbytes + v.nbytes for k, v in filter(None, self.layers))


class CausalSelfAttention(nn.Module):
    """Every token builds a weighted average of the tokens before it (and itself).

    Each token emits three vectors:
      query: what am I looking for?
      key:   what do I contain?
      value: what do I pass on if someone attends to me?
    The weight token i gives token j is softmax over j of (q_i . k_j) / sqrt(D),
    with j > i masked out so the model cannot peek at the future.
    Doing this in H smaller "heads" in parallel lets different heads track
    different relations (previous word, matching quote, subject of the verb...).
    """

    def __init__(self, config: GPTConfig):
        super().__init__()
        assert config.n_embd % config.n_head == 0, "n_embd must be divisible by n_head"
        self.n_head = config.n_head
        self.n_embd = config.n_embd
        self.dropout = config.dropout
        self.attention = config.attention
        # One matrix computes q, k and v for all heads at once.
        self.c_attn = nn.Linear(config.n_embd, 3 * config.n_embd, bias=config.bias)
        # Mixes the heads' outputs back together.
        self.c_proj = nn.Linear(config.n_embd, config.n_embd, bias=config.bias)
        self.attn_dropout = nn.Dropout(config.dropout)
        self.resid_dropout = nn.Dropout(config.dropout)
        # Lower-triangular ones: position i may attend to positions 0..i.
        mask = torch.tril(torch.ones(config.block_size, config.block_size, dtype=torch.bool))
        self.register_buffer("causal_mask", mask.view(1, 1, config.block_size, config.block_size),
                             persistent=False)

    def forward(self, x: torch.Tensor, cache: KVCache | None = None, layer: int = 0) -> torch.Tensor:
        B, T, C = x.shape
        q, k, v = self.c_attn(x).split(self.n_embd, dim=2)  # 3 x (B, T, C)
        # Split channels into heads: (B, T, C) -> (B, H, T, D)
        q = q.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        k = k.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        v = v.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)

        # With a cache, x holds only the new tokens: their keys and values are
        # appended to those of the earlier tokens, which never change.
        past = 0
        if cache is not None:
            past = cache.layer_length(layer)  # not cache.length: layer 0 has already appended
            k, v = cache.append(layer, k, v)  # (B, H, past + T, D)
        # Rows: the new tokens (positions past..past+T-1); columns: all tokens so far.
        mask = self.causal_mask[:, :, past:past + T, :past + T]

        if self.attention == "manual":
            # (B, H, T, D) @ (B, H, D, S) -> (B, H, T, S): score of every query against every key.
            # Dividing by sqrt(D) keeps the scores' spread independent of the head size,
            # so softmax doesn't saturate into a one-hot choice early in training.
            scores = (q @ k.transpose(-2, -1)) / math.sqrt(k.size(-1))
            scores = scores.masked_fill(~mask, float("-inf"))
            weights = F.softmax(scores, dim=-1)  # each row sums to 1
            weights = self.attn_dropout(weights)
            y = weights @ v  # (B, H, T, S) @ (B, H, S, D) -> (B, H, T, D)
        else:
            dropout = self.dropout if self.training else 0.0
            if past == 0:
                y = F.scaled_dot_product_attention(q, k, v, is_causal=True, dropout_p=dropout)
            elif T == 1:
                # One new token may attend to every cached one: no mask, which
                # also lets PyTorch pick its fastest kernel.
                y = F.scaled_dot_product_attention(q, k, v, dropout_p=dropout)
            else:
                # is_causal assumes queries and keys start at the same position.
                y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, dropout_p=dropout)

        # Put the heads side by side again: (B, H, T, D) -> (B, T, C)
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.resid_dropout(self.c_proj(y))


class MLP(nn.Module):
    """A small two-layer network applied to each position independently.

    Attention moves information between tokens; the MLP processes it. Most of a
    transformer's parameters (and, it seems, much of its stored knowledge) are here.
    """

    def __init__(self, config: GPTConfig):
        super().__init__()
        self.c_fc = nn.Linear(config.n_embd, 4 * config.n_embd, bias=config.bias)
        self.gelu = nn.GELU(approximate="tanh")  # the GELU approximation GPT-2 used
        self.c_proj = nn.Linear(4 * config.n_embd, config.n_embd, bias=config.bias)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(self.c_proj(self.gelu(self.c_fc(x))))


class Block(nn.Module):
    """One transformer layer: attention then MLP, each in a residual branch.

    "Pre-norm" (GPT-2): normalize the input of each branch, and add the branch's
    output back onto x. The un-normalized x is a "residual stream" that runs
    straight from the embeddings to the output, which keeps gradients healthy
    in deep stacks; each block reads from it and writes a correction into it.
    """

    def __init__(self, config: GPTConfig):
        super().__init__()
        self.ln_1 = nn.LayerNorm(config.n_embd, bias=config.bias)
        self.attn = CausalSelfAttention(config)
        self.ln_2 = nn.LayerNorm(config.n_embd, bias=config.bias)
        self.mlp = MLP(config)

    def forward(self, x: torch.Tensor, cache: KVCache | None = None, layer: int = 0) -> torch.Tensor:
        x = x + self.attn(self.ln_1(x), cache, layer)
        x = x + self.mlp(self.ln_2(x))
        return x


class GPT(nn.Module):
    def __init__(self, config: GPTConfig):
        super().__init__()
        self.config = config
        self.transformer = nn.ModuleDict(dict(
            wte=nn.Embedding(config.vocab_size, config.n_embd),  # token id -> vector
            wpe=nn.Embedding(config.block_size, config.n_embd),  # position -> vector
            drop=nn.Dropout(config.dropout),
            h=nn.ModuleList([Block(config) for _ in range(config.n_layer)]),
            ln_f=nn.LayerNorm(config.n_embd, bias=config.bias),
        ))
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)
        # Weight tying: reading a token in and scoring it as output use the same
        # matrix. Saves V x C parameters and works as well or better.
        self.transformer.wte.weight = self.lm_head.weight

        self.apply(self._init_weights)
        # Each block adds two branches to the residual stream; scale their output
        # layers down so the stream's variance doesn't grow with depth (GPT-2 paper).
        for name, param in self.named_parameters():
            if name.endswith("c_proj.weight"):
                nn.init.normal_(param, mean=0.0, std=0.02 / math.sqrt(2 * config.n_layer))

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def num_params(self, non_embedding: bool = True) -> int:
        """Parameter count; position embeddings excluded by default, like the GPT-2 paper.
        Token embeddings count once, since they are shared with lm_head."""
        n = sum(p.numel() for p in self.parameters())
        if non_embedding:
            n -= self.transformer.wpe.weight.numel()
        return n

    def forward(self, idx: torch.Tensor, targets: torch.Tensor | None = None,
                cache: KVCache | None = None, last_only: bool = False):
        """idx: (B, T) token ids. targets: (B, T) the next token at each position.

        Returns (logits (B, T, V), loss or None). The loss is cross-entropy: the
        average of -log(probability the model gave to the correct next token).
        A model guessing uniformly scores ln(V), e.g. 4.17 for 65 characters.

        With a cache, idx holds only tokens that follow the cached ones; their
        keys and values are added to the cache.

        last_only: score only the last position (B, 1, V). Generation needs
        nothing else, and scoring every position costs T x V numbers per step:
        for GPT-2 at batch 8 and 500 tokens, 200 million.
        """
        B, T = idx.shape
        past = cache.length if cache is not None else 0
        if past + T > self.config.block_size:
            raise ValueError(f"sequence of {past + T} tokens is longer than block_size {self.config.block_size}")
        pos = torch.arange(past, past + T, device=idx.device)
        x = self.transformer.wte(idx) + self.transformer.wpe(pos)  # (B, T, C) + (T, C)
        x = self.transformer.drop(x)
        for i, block in enumerate(self.transformer.h):
            x = block(x, cache, i)
        x = self.transformer.ln_f(x)
        if last_only:
            x = x[:, -1:, :]
        logits = self.lm_head(x)  # (B, T, V)

        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        return logits, loss

    @torch.no_grad()
    def generate(
        self,
        idx: torch.Tensor,
        max_new_tokens: int,
        temperature: float = 1.0,
        top_k: int | None = None,
        stop_token: int | None = None,
        use_cache: bool = True,
    ) -> torch.Tensor:
        """Append tokens one at a time, each sampled from the model's prediction.

        temperature < 1 sharpens the distribution (safer, more repetitive),
        > 1 flattens it (more surprising, more mistakes). top_k keeps only the k
        most likely tokens.

        With use_cache, the prompt is processed once ("prefill") and each later
        step feeds only the newest token ("decode"). Without it, every step
        re-runs the whole context. Both give the same tokens.
        """
        block = self.config.block_size
        cache = KVCache(self.config.n_layer, max_len=block) if use_cache else None
        for _ in range(max_new_tokens):
            if cache is None:
                logits, _ = self(idx[:, -block:], last_only=True)  # the model only sees block_size tokens
            else:
                if cache.length == block:
                    # Learned absolute positions can't slide: once the window is
                    # full, every step must re-run it (as without a cache).
                    # Models with relative positions (RoPE) can keep going.
                    cache.clear()
                new = idx[:, -block:] if cache.length == 0 else idx[:, -1:]
                logits, _ = self(new, cache=cache, last_only=True)
            logits = logits[:, -1, :]  # prediction for the next token: (B, V)
            if temperature <= 0:
                next_id = logits.argmax(dim=-1, keepdim=True)  # greedy
            else:
                logits = logits / temperature
                if top_k:
                    kth = torch.topk(logits, min(top_k, logits.size(-1))).values[:, [-1]]
                    logits = logits.masked_fill(logits < kth, float("-inf"))
                probs = F.softmax(logits, dim=-1)
                next_id = torch.multinomial(probs, num_samples=1)  # (B, 1)
            idx = torch.cat([idx, next_id], dim=1)
            if stop_token is not None and (next_id == stop_token).all():
                break
        return idx

    def configure_optimizer(self, lr: float, weight_decay: float, betas=(0.9, 0.95)):
        """AdamW, with weight decay only on matrices (Linear and Embedding weights).
        Biases and LayerNorm parameters are left alone, as is standard."""
        params = [p for p in self.parameters() if p.requires_grad]
        decay = [p for p in params if p.dim() >= 2]
        no_decay = [p for p in params if p.dim() < 2]
        groups = [
            {"params": decay, "weight_decay": weight_decay},
            {"params": no_decay, "weight_decay": 0.0},
        ]
        fused = next(self.parameters()).is_cuda  # one kernel for all parameters
        return torch.optim.AdamW(groups, lr=lr, betas=betas, fused=fused)
