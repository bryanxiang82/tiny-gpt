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

GPTConfig's defaults are GPT-2. Four options turn it into a Llama-style model,
the design most current open models share:
    norm="rmsnorm"   RMSNorm instead of LayerNorm
    pos="rope"       rotary position embeddings instead of a learned position table
    mlp="swiglu"     a gated MLP instead of GELU
    n_kv_head < n_head   grouped-query attention: query heads share key/value heads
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
    # The defaults are GPT-2. Llama-style models (Llama, Qwen, Mistral, DeepSeek)
    # use norm="rmsnorm", pos="rope", mlp="swiglu", fewer KV heads, bias=False.
    norm: str = "layernorm"        # or "rmsnorm"
    pos: str = "learned"           # or "rope"
    mlp: str = "gelu"              # or "swiglu"
    n_kv_head: int | None = None   # key/value heads; fewer than n_head = grouped-query attention
    rope_theta: float = 10000.0

    def to_dict(self) -> dict:
        return asdict(self)

    @property
    def kv_heads(self) -> int:
        return self.n_kv_head or self.n_head


# ---- Llama-style components -------------------------------------------------------

class RMSNorm(nn.Module):
    """LayerNorm without centering: x / sqrt(mean(x^2) + eps) * weight.

    LayerNorm subtracts the mean and divides by the standard deviation, then
    adds a bias. RMSNorm only rescales: one statistic instead of two and no
    bias, slightly cheaper, and in practice just as stable.
    """

    def __init__(self, dim: int, eps: float = 1e-6, fused: bool = True):
        super().__init__()
        self.eps = eps
        self.fused = fused
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.fused:
            # Same math in one kernel; the version below takes five, and was
            # a third slower in training (see README).
            return F.rms_norm(x, (x.size(-1),), self.weight, self.eps)
        # Computed in float32: squares of bfloat16 values lose precision.
        rms = torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + self.eps)
        return (x.float() * rms).type_as(x) * self.weight


def make_norm(config: GPTConfig) -> nn.Module:
    if config.norm == "rmsnorm":
        return RMSNorm(config.n_embd, fused=config.attention != "manual")
    return nn.LayerNorm(config.n_embd, bias=config.bias)


def rope_cos_sin(positions: torch.Tensor, head_dim: int, theta: float) -> tuple[torch.Tensor, torch.Tensor]:
    """Rotation angles for RoPE: (T, head_dim) cosines and sines.

    Channel pair i of the token at position m is rotated by angle
    m * theta^(-2i / head_dim): fast-turning pairs encode fine position,
    slow ones coarse position.
    """
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, device=positions.device).float() / head_dim))
    angles = torch.outer(positions.float(), inv_freq)        # (T, head_dim / 2)
    angles = torch.cat([angles, angles], dim=-1)             # (T, head_dim)
    return angles.cos(), angles.sin()


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Rotary position embedding: rotate q and k by their position's angles.

    Rotating q by angle(m) and k by angle(n) makes q . k depend only on m - n:
    attention sees *relative* positions. Nothing is added to the token
    vectors, and no position table limits the length (contrast GPT-2's wpe).
    """
    half = x.size(-1) // 2
    rotated = torch.cat([-x[..., half:], x[..., :half]], dim=-1)  # (x1, x2) -> (-x2, x1)
    # In x's precision (bf16 when training), as Llama implementations do:
    # converting q and k to float32 and back cost more than the rotation.
    return x * cos.to(x.dtype) + rotated * sin.to(x.dtype)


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
        self.start = 0  # tokens dropped from the front (sliding window)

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
        self.start = 0
        if self.max_len is None:
            self.layers = [None] * len(self.layers)

    def drop_front(self, n: int) -> None:
        """Forget the n oldest tokens (a sliding window). Only valid with
        relative positions (RoPE): the remaining keys keep their rotations."""
        for i, entry in enumerate(self.layers):
            if entry is None:
                continue
            k, v = entry
            length = self.lengths[i]
            if self.max_len is None:
                self.layers[i] = (k[:, :, n:], v[:, :, n:])
            else:
                k[:, :, :length - n] = k[:, :, n:length].clone()
                v[:, :, :length - n] = v[:, :, n:length].clone()
            self.lengths[i] = length - n
        self.start += n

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
        assert config.n_head % config.kv_heads == 0, "n_head must be a multiple of n_kv_head"
        self.n_head = config.n_head
        self.n_kv_head = config.kv_heads
        self.head_dim = config.n_embd // config.n_head
        self.n_embd = config.n_embd
        self.dropout = config.dropout
        self.attention = config.attention
        # One matrix computes q, k and v for all heads at once. With grouped-query
        # attention, groups of query heads share one key/value head: fewer k/v
        # channels here, and a KV cache n_head / n_kv_head times smaller.
        self.kv_dim = self.n_kv_head * self.head_dim
        self.c_attn = nn.Linear(config.n_embd, config.n_embd + 2 * self.kv_dim, bias=config.bias)
        # Mixes the heads' outputs back together.
        self.c_proj = nn.Linear(config.n_embd, config.n_embd, bias=config.bias)
        self.attn_dropout = nn.Dropout(config.dropout)
        self.resid_dropout = nn.Dropout(config.dropout)
        # Lower-triangular ones: position i may attend to positions 0..i.
        mask = torch.tril(torch.ones(config.block_size, config.block_size, dtype=torch.bool))
        self.register_buffer("causal_mask", mask.view(1, 1, config.block_size, config.block_size),
                             persistent=False)

    def forward(self, x: torch.Tensor, cache: KVCache | None = None, layer: int = 0,
                rope: tuple[torch.Tensor, torch.Tensor] | None = None) -> torch.Tensor:
        B, T, C = x.shape
        q, k, v = self.c_attn(x).split([self.n_embd, self.kv_dim, self.kv_dim], dim=2)
        # Split channels into heads: (B, T, C) -> (B, H, T, D); k and v have n_kv_head heads.
        q = q.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_kv_head, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_kv_head, self.head_dim).transpose(1, 2)
        if rope is not None:
            # Rotate before caching: a cached key keeps its position's rotation.
            q, k = apply_rope(q, *rope), apply_rope(k, *rope)

        # With a cache, x holds only the new tokens: their keys and values are
        # appended to those of the earlier tokens, which never change.
        past = 0
        if cache is not None:
            past = cache.layer_length(layer)  # not cache.length: layer 0 has already appended
            k, v = cache.append(layer, k, v)  # (B, H_kv, past + T, D)
        if self.n_kv_head != self.n_head:
            # Each key/value head serves n_head / n_kv_head query heads. (SDPA's
            # enable_gqa avoids this copy, but here it lost FlashAttention and was
            # 30% slower; the copy is cheap next to attention itself.)
            k = k.repeat_interleave(self.n_head // self.n_kv_head, dim=1)
            v = v.repeat_interleave(self.n_head // self.n_kv_head, dim=1)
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
            options = dict(dropout_p=self.dropout if self.training else 0.0)
            if past == 0:
                y = F.scaled_dot_product_attention(q, k, v, is_causal=True, **options)
            elif T == 1:
                # One new token may attend to every cached one: no mask, which
                # also lets PyTorch pick its fastest kernel.
                y = F.scaled_dot_product_attention(q, k, v, **options)
            else:
                # is_causal assumes queries and keys start at the same position.
                y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, **options)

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


class SwiGLU(nn.Module):
    """Gated MLP (Shazeer, 2020): c_proj(silu(gate(x)) * up(x)).

    One branch decides, per channel, how much of the other passes. Three
    matrices instead of two, so the hidden width is 8/3 of n_embd (rounded)
    instead of 4x, keeping the parameter count about the same.
    """

    def __init__(self, config: GPTConfig):
        super().__init__()
        hidden = 8 * math.ceil(8 * config.n_embd / 3 / 8)  # a multiple of 8 for efficient matmuls
        self.c_fc = nn.Linear(config.n_embd, 2 * hidden, bias=config.bias)  # gate and up, fused
        self.c_proj = nn.Linear(hidden, config.n_embd, bias=config.bias)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate, up = self.c_fc(x).chunk(2, dim=-1)
        return self.dropout(self.c_proj(F.silu(gate) * up))


class Block(nn.Module):
    """One transformer layer: attention then MLP, each in a residual branch.

    "Pre-norm" (GPT-2): normalize the input of each branch, and add the branch's
    output back onto x. The un-normalized x is a "residual stream" that runs
    straight from the embeddings to the output, which keeps gradients healthy
    in deep stacks; each block reads from it and writes a correction into it.
    """

    def __init__(self, config: GPTConfig):
        super().__init__()
        self.ln_1 = make_norm(config)
        self.attn = CausalSelfAttention(config)
        self.ln_2 = make_norm(config)
        self.mlp = SwiGLU(config) if config.mlp == "swiglu" else MLP(config)

    def forward(self, x: torch.Tensor, cache: KVCache | None = None, layer: int = 0,
                rope: tuple[torch.Tensor, torch.Tensor] | None = None) -> torch.Tensor:
        x = x + self.attn(self.ln_1(x), cache, layer, rope)
        x = x + self.mlp(self.ln_2(x))
        return x


class GPT(nn.Module):
    def __init__(self, config: GPTConfig):
        super().__init__()
        self.config = config
        modules = dict(
            wte=nn.Embedding(config.vocab_size, config.n_embd),  # token id -> vector
            drop=nn.Dropout(config.dropout),
            h=nn.ModuleList([Block(config) for _ in range(config.n_layer)]),
            ln_f=make_norm(config),
        )
        if config.pos == "learned":
            modules["wpe"] = nn.Embedding(config.block_size, config.n_embd)  # position -> vector
        self.transformer = nn.ModuleDict(modules)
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
        if non_embedding and "wpe" in self.transformer:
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
        x = self.transformer.wte(idx)  # (B, T, C)
        rope = None
        if self.config.pos == "rope":
            # Absolute positions keep counting after a sliding window drops tokens;
            # only differences matter to RoPE.
            start = cache.start if cache is not None else 0
            positions = torch.arange(start + past, start + past + T, device=idx.device)
            rope = rope_cos_sin(positions, self.config.n_embd // self.config.n_head, self.config.rope_theta)
        else:
            x = x + self.transformer.wpe(torch.arange(past, past + T, device=idx.device))  # + (T, C)
        x = self.transformer.drop(x)
        for i, block in enumerate(self.transformer.h):
            x = block(x, cache, i, rope)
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
                    if self.config.pos == "rope":
                        # Relative positions: drop the oldest token and keep going
                        # (a sliding window, as in Mistral). Not identical to re-running
                        # the window: the kept keys were computed while the dropped
                        # tokens were still visible.
                        cache.drop_front(1)
                    else:
                        # Learned absolute positions can't slide: once the window is
                        # full, every step must re-run it (as without a cache).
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
