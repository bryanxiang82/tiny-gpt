# tiny-gpt

A small GPT-2 style language model built from scratch, to study how transformers work:
tokenizer, model, training loop, sampling and a local HTTP API, each in a short,
commented file. It trains on one laptop GPU.

| Model | Data | Parameters | Training time* | Result |
|---|---|---|---|---|
| `shakespeare-char` | 1 MB of Shakespeare, one token per character | 10.7M | ~11 min | Shakespeare-looking text |
| `tinystories` | 500 MB of simple children's stories, own BPE tokenizer (4096 tokens) | 27.3M | ~50 min | Short coherent stories |

\* on an RTX PRO 2000 laptop GPU (8 GB); see "Results" below.

## Setup

```powershell
py -3.13 -m venv .venv
.venv\Scripts\pip install torch --index-url https://download.pytorch.org/whl/cu128   # GPU build, ~3 GB
.venv\Scripts\pip install -r requirements.txt
.venv\Scripts\python -m pytest
```

Blackwell GPUs (RTX 50xx, RTX PRO xxxx Blackwell) need PyTorch built for CUDA 12.8 or newer.
Behind a proxy, add `--proxy http://host:port` to pip and set `HTTPS_PROXY` for `prepare.py`.

## Run

```powershell
# 1. Shakespeare, one token per character
python prepare.py shakespeare
python train.py shakespeare-char
python generate.py out/shakespeare-char --prompt "ROMEO:"

# 2. TinyStories with our own BPE tokenizer
python prepare.py tinystories            # downloads 500 MB, trains the tokenizer, encodes
python train.py tinystories
python generate.py out/tinystories --prompt "Once upon a time" --num-samples 3

# 3. Serve a model over HTTP
python serve.py out/tinystories          # http://127.0.0.1:8090/docs

# Llama-style architecture (RMSNorm, RoPE, SwiGLU, GQA), and the step-by-step comparison
python train.py tinystories --llama
python compare_arch.py --runs out/ablation

# 4. Fine-tune with LoRA (or fully) on Shakespeare, and compare
python finetune_lora.py --mode lora --targets c_attn c_fc
python finetune_lora.py --mode full

# 5. Inference: KV cache and batching, on our models or OpenAI's GPT-2
python bench.py out/tinystories --bf16
python gpt2_demo.py --compare            # GPT-2 weights in our GPT class vs Hugging Face
python bench.py gpt2 --new-tokens 500 --batch-sizes 1 16 --bf16
```

GPT-2 needs `model.safetensors` and `config.json` from
[openai-community/gpt2](https://huggingface.co/openai-community/gpt2) in `data/gpt2/`,
plus `pip install safetensors tiktoken transformers` (transformers only for `--compare` and the tests).

`train.py` accepts overrides for every preset value, e.g. `--max-iters 500 --n-layer 4`,
and `--attention manual` to train with the hand-written attention instead of PyTorch's fused kernel.
If a run is interrupted (e.g. the laptop sleeps), continue it with `--resume`.

API (`serve.py`):

```powershell
Invoke-RestMethod http://127.0.0.1:8090/generate -Method Post -ContentType application/json `
  -Body '{"prompt": "Once upon a time", "max_new_tokens": 120, "temperature": 0.8, "seed": 1}'
Invoke-RestMethod http://127.0.0.1:8090/tokenize -Method Post -ContentType application/json `
  -Body '{"text": "The little dog was happy."}'
```

## Reading guide

Suggested order:

1. **`tinygpt/tokenizer.py`**: how text becomes numbers. `CharTokenizer` is trivial; `BPETokenizer`
   starts from 256 bytes and repeatedly merges the most frequent adjacent pair. Try
   `python generate.py out/tinystories --show-tokens --prompt "..."` or `/tokenize` to see the pieces.
2. **`tinygpt/model.py`**: the transformer, top to bottom:
   - `GPT.forward`: token embedding + position embedding, the blocks, final LayerNorm, `lm_head`.
   - `Block`: pre-norm residual branches, `x = x + attn(ln(x))`, `x = x + mlp(ln(x))`.
   - `CausalSelfAttention`: queries, keys, values, scaled dot products, the causal mask,
     softmax, weighted sum of values, multiple heads. The `manual` branch spells it out;
     `sdpa` is PyTorch's fused version of the same math.
   - `MLP`: expand to 4x width, GELU, project back.
   - `generate`: temperature and top-k sampling, one token at a time.
   - `KVCache`: the keys and values of earlier tokens, kept between generation steps
     ("prefill" the prompt once, then "decode" one token per step).
3. **`tinygpt/batches.py`**: a training example is a window of tokens and the same window
   shifted by one; every position is a next-token prediction.
4. **`train.py`**: AdamW, warmup + cosine learning-rate schedule, gradient accumulation,
   gradient clipping, bfloat16 autocast, evaluation and checkpointing.
5. **`tests/test_model.py`**: the properties that make it a correct GPT: causality (future
   tokens can't influence earlier predictions, checked on outputs and on gradients), manual
   attention equals the fused kernel, the parameter-count formula, and that it can memorize
   a batch.

### Parameter count

For `n_layer` L, width C, vocabulary V and context T, each block has about 12·C² weights
(attention: 4·C², MLP: 8·C²). The total is roughly 12·L·C² + V·C (embeddings, shared with
the output layer) + T·C (positions). GPT-2 small: L=12, C=768, V=50257 gives 124M.

### Reading the loss

The loss is the average −log(probability given to the correct next token).

- At the start it is about ln(V): 4.17 for 65 characters, 8.32 for 4096 tokens.
- exp(loss) is the "perplexity": the model is as unsure as if it chose uniformly among
  that many tokens. A character model at 1.5 is choosing among ~4.5 characters.
- When validation loss stops falling while training loss keeps falling, the model is
  memorizing the training text (overfitting): use more data, dropout, or a smaller model.

## Results

Measured on an RTX PRO 2000 Blackwell laptop GPU (8 GB).

**`shakespeare-char`**: 10.7M parameters, ~100 ms per step, 5000 steps in 11 minutes.
Best validation loss 1.468 at step 1750 (nanoGPT reports ~1.47 for the same settings).
After that, training loss kept falling to 0.61 while validation loss rose to 1.71: with only
1 MB of text the model starts memorizing it, and late samples quote real lines. The saved
checkpoint is the best one.

```
MERCUTIO:
I can believe thee well, or the state here, if it
be it did not the more of the part of the prince have more changed
him. But when he would can hear the taste of thee?
```

**`tinystories`**: 27.3M parameters, ~185 ms per step (88k tokens/s), 15000 steps
(246M tokens, two passes over the 124M training tokens) in about 50 minutes.
Validation loss: 8.44 at the start, 1.43 at step 8000, best 1.316 at step 14000.
Training and validation loss stay close together: with this much data there is no overfitting.
The BPE tokenizer (trained in 6 s on 20 MB) averages 4 characters per token and keeps
common words whole: `Once | upon | a | time | , | there | was | a | little | girl`.

```
Once upon a time, there was a little girl named Lily. She was afraid of the dark. One day,
her mom took her to a special place. Lily saw a big, shiny thing called a crystal. [...]
Lily and her mom watched the crystal light up the whole time. They were not scared of the
dark anymore.
```

It follows the prompt and ends stories sensibly, but still slips on details: in
"Tom and his dad went to the beach", Tom later shows a rock "to his mom and dad".

## Inference: KV cache, batching, GPT-2

**GPT-2 on our code.** `tinygpt/gpt2.py` loads OpenAI's GPT-2 small (123.7M parameters) into
our `GPT` class. The only conversions: GPT-2 stores its linear layers transposed (`Conv1D`),
keeps its causal mask as a weight, and doesn't store the tied `lm_head`. Compared with Hugging
Face's `GPT2LMHeadModel`, the largest logit difference is 4.6e-5 (on logits from −127 to −28)
and 40 greedy tokens are identical. `tests/test_gpt2.py` checks the same on a small random GPT-2.

**Benchmark** (`bench.py`, bf16, best of 3 runs, tokens generated per second across the batch):

| Model | Batch | Without cache | With cache | Speed-up |
|---|---|---|---|---|
| tinystories (27M), 200 tokens | 1 | 122 | 121 | 1.0x |
| | 64 | 2,901 | 6,305 | 2.2x |
| GPT-2 (124M), 500 tokens | 1 | 85 | 79 | 0.9x |
| | 16 | 356 | 1,081 | 3.0x |

What the numbers show:

- **A decode step costs about the same for 1 or 64 sequences** (8–15 ms on this laptop), so
  throughput grows almost linearly with the batch. One sequence at a time leaves the GPU idle:
  that is why inference servers batch requests from many users, and keep adding new ones as
  others finish (continuous batching).
- **At batch 1 the cache doesn't help here.** The time goes to Python and to launching many
  small GPU kernels, not to arithmetic, so saving arithmetic changes nothing. Production engines
  remove that overhead with CUDA Graphs, `torch.compile` or C++ runtimes (llama.cpp).
- **Without the cache, throughput stops growing** with the batch: every step re-processes the
  whole, ever-longer context. With it, each step processes one token per sequence.
- **Score only the last position.** `lm_head` turns every position into 50,257 scores; generation
  needs only the last. Scoring all of them ran GPT-2 out of memory at batch 8 (`last_only`).
- **Preallocating the cache** (instead of concatenating each step) made no measurable
  difference at these sizes; the copies weren't the bottleneck. It matters when memory is
  the limit: vLLM pages the cache in blocks so many requests can share GPU memory.

## From GPT-2 to a Llama-style model

Current open models (Llama, Qwen, Mistral, DeepSeek) share four changes to GPT-2's design. Each is
a `GPTConfig` option (`norm`, `pos`, `mlp`, `n_kv_head`, `bias`), GPT-2 stays the default, and
`train.py --llama` turns them all on. `tests/test_llama.py` checks, among others, that RoPE scores
depend only on relative position and that GQA shrinks the KV cache by n_head / n_kv_head.

| Component | GPT-2 | Llama-style | What it changes |
|---|---|---|---|
| Normalization | LayerNorm | RMSNorm | only rescales (no centering, no bias): fewer operations, same stability |
| Positions | learned table (`wpe`) | RoPE | rotates q and k by position so attention sees *relative* positions; no length table |
| MLP | GELU, 4x width | SwiGLU, 8/3x width | a gate decides per channel how much passes; same parameter count |
| Attention | 8 KV heads | 2 KV heads (GQA) | query heads share key/value heads: 4x smaller KV cache |

**Cumulative ablation** on TinyStories (8 layers x 512, same seed and data, 3000 steps each,
`compare_arch.py --runs out/ablation`):

| Step | Parameters | KV cache / token | Training step | Validation loss |
|---|---|---|---|---|
| 1. GPT-2 | 27.3M | 16 KB | 81 ms | 1.565 |
| 2. + RMSNorm | 27.3M | 16 KB | 81 ms | 1.567 |
| 3. + RoPE | 27.3M | 16 KB | 96 ms | 1.535 |
| 4. + SwiGLU | 27.4M | 16 KB | 109 ms | **1.508** |
| 5. + GQA (2 of 8 KV heads), no bias | **24.2M** | **4 KB** | 99 ms | 1.519 |

- **RoPE and SwiGLU improve quality** (-0.03 loss each; run-to-run noise is about 0.01).
  **RMSNorm doesn't, and isn't meant to**: its gain is cost.
- **GQA trades a little quality for memory**: a 4x smaller KV cache (more concurrent requests or
  longer contexts in the same GPU memory) for +0.011 loss, with 12% fewer parameters.
- The Llama-style model beats GPT-2 (1.519 vs 1.565) with fewer parameters.

**Making it fast** taught as much as the architecture. The first version was 1.6x slower than GPT-2:

| Change | Training step |
|---|---|
| hand-written RMSNorm (5 kernels) -> `F.rms_norm` (1 kernel) | 110 -> 81 ms at step 2 |
| RoPE in float32 -> in bf16, as Llama implementations do | 142 -> 96 ms at step 3 |
| GQA with SDPA's `enable_gqa` instead of copying k/v | 135 -> **176** ms: it lost FlashAttention; reverted |

**Sliding window**: with RoPE the KV cache can drop its oldest token and keep generating past the
256-token window (learned positions can't, so GPT-2 re-runs the window). At batch 1 on this GPU it
was *slower* (103 vs 194 tokens/s over 700 tokens): re-running 256 tokens costs about as much as one
cached step when the GPU is waiting on kernel launches, and shifting the cache adds copies. It pays
off with long contexts and big batches, and it keeps memory bounded.

## Fine-tuning: LoRA vs full

`tinygpt/lora.py` implements LoRA: the pretrained weight W stays frozen and the update is learned
as the product of two thin matrices, `y = W x + (alpha/r) * B (A x)`. B starts at zero, so training
starts from exactly the pretrained model, and B A can be merged into W afterwards
(`tests/test_lora.py` checks both). `finetune_lora.py` fine-tunes the TinyStories model on
Shakespeare (600 steps, ~1 minute each) and measures the new task and forgetting of the old one:

| Method | Trained parameters | Learning rate | Shakespeare loss | TinyStories loss (forgetting) |
|---|---|---|---|---|
| before | — | — | 5.95 | 1.30 |
| LoRA r=8, attention only | 0.48% | 2e-3 | 3.85 | 3.40 |
| LoRA r=8, attention + MLP | 1.87% | 2e-3 | 3.45 | 3.81 |
| LoRA r=8, attention + MLP | 1.87% | 5e-4 | 3.65 | 3.17 |
| LoRA r=8, attention + MLP | 1.87% | 2e-4 | 3.86 | 2.62 |
| full fine-tuning | 100% | 1e-4 | 3.38 | 2.45 |

- **Forgetting follows how far training moves the model**, not the method: lower learning rates
  forget less and learn less. Here, with a 27M model and a big change of style, full fine-tuning
  gives the better trade-off.
- **LoRA's advantages are cost and deployment**: 0.5M parameters with gradients and optimizer
  state instead of 27M (for a 1.7B model, the difference between fitting on an 8 GB GPU or not),
  a 2 MB adapter instead of a 110 MB model, and many adapters can share one base model in a server.

## Ideas for further study

- Quantize the weights to INT8 / INT4 and measure quality against memory and speed.
- Speculative decoding: a small draft model proposes tokens, the bigger model checks them.
- Plot attention weights of a trained model to see what individual heads look at.
