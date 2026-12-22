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
```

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

## Ideas for further study

- Add a KV cache to `generate` so each step only computes the new token.
- Load OpenAI's GPT-2 weights into `GPT` (the module names match; GPT-2 stores its
  linear layers transposed) and compare outputs with Hugging Face's implementation.
- Replace LayerNorm with RMSNorm, learned positions with rotary embeddings (RoPE),
  GELU with SwiGLU: the changes that lead to Llama-style models.
- Plot attention weights of a trained model to see what individual heads look at.
