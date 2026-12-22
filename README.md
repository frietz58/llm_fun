## Setup

```bash
uv sync
```

Installs `torch`, `transformers`, `accelerate`, `datasets`, `trl` and `peft`.

## `chat-base-model`: talk to a base model

Code: [`src/llm_fun/chat_base_model.py`](src/llm_fun/chat_base_model.py), registered as a uv command in `pyproject.toml` (`[project.scripts]`).

Loads a *base* (pretrained, not instruction-tuned) model and opens a CLI chat.
A base model has only learned to continue text, so don't expect a proper assistant: the point is to get a feel for what a model can do *before* post-training.

```bash
uv run chat-base-model                     # default model: Qwen/Qwen3-1.7B-Base
uv run chat-base-model --help              # all options
```

### Choosing a model / using the local cache

`--model` takes any Hub model id. On first use the weights are downloaded to
`~/.cache/huggingface/hub` (change with `HF_HOME`); later runs load straight
from there. For example, to run Qwen3-1.7B-Base or Qwen3-0.6B-Basefrom the cache:

```bash
uv run chat-base-model --model Qwen/Qwen3-1.7B-Base
```

### In-session commands

| Command | |
|---|---|
| `/prompt` | Show the exact text the model receives |
| `/arch` | Print the model architecture (see below) |
| `/reset` | Clear the conversation |
| `/quit` | Exit (or Ctrl-D) |

Each `You:` prompt shows how much of the context window is in use, e.g.
`[ctx 0.1% · 35/32,768 tok]`, and each reply ends with a line like
`[19 tokens generated · 54.7 tok/s · model started the next 'User:' turn]`
(the reason is one of: next turn, end-of-sequence token, or `--max-new-tokens`).

### Sampling options

| Option | Default | Effect |
|---|---|---|
| `--temperature` | 0.7 | Divides the logits before sampling. `<1` = more predictable, `>1` = more random, `0` = greedy (always the most likely token, deterministic) |
| `--top-p` | 0.9 | Nucleus sampling: only sample from the smallest set of tokens whose probabilities sum to p. `1.0` = off |
| `--max-new-tokens` | 256 | Cap on reply length; base models rarely stop on their own |

### Generation: streaming mode vs. manual mode

There are two interchangeable implementations of the decoding loop:

**Streaming mode (default), `generate_streaming`:** uses Hugging Face's
`model.generate()` in a background thread with a `TextIteratorStreamer`,
which hands back text chunks as they're produced. This is the standard way
to do it.

**Manual mode (`--manual`), `generate_manual`:** the same job, written
out by hand so every step is visible:

1. **Prefill**: one forward pass over the whole prompt fills the KV cache.
2. **Logits**: take `out.logits[0, -1]`, one score per vocabulary entry.
3. **Sample** (`sample_next`): greedy argmax, or temperature → softmax →
   top-p filter → `torch.multinomial`.
4. **Detokenize**: decode *all* generated ids and print only the new part.
   If the text ends in `�`, a multi-byte UTF-8 character is split across
   tokens, so wait for the next one.
5. **Decode step**: feed only the new token, letting the cache provide the
   context, and repeat until end-of-sequence, the stop string or
   `--max-new-tokens`.

With `--temperature 0`, both modes produce identical output.

```bash
uv run chat-base-model --manual
```

#### `--show-tokens`: watch every token

`--show-tokens` (implies `--manual`) prints one row per generated token
instead of flowing text, then the assembled reply:

```bash
uv run chat-base-model --show-tokens --temperature 0
```

```
  step      id       p  BPE token         decoded
     5   57417   0.802  'thank'           'thank'
     6     498   0.999  'Ġyou'            ' you'
    12   85690   0.259  'ãģĤãĤĬãģĮãģ¨ãģĨ' 'ありがとう'
    15     277   0.722  'ar'              'ar'
    16     343   1.000  'ig'              'ig'
```

- `id`: the token's index in the vocabulary.
- `p`: the model's own probability for that token (before temperature or top-p).
- `BPE token`: the raw vocabulary entry. Qwen uses *byte-level* BPE, so
  `Ġ` marks a leading space, and non-ASCII text shows up as its UTF-8 bytes
  (here the whole word ありがとう is a single token).
- `decoded`: the same token turned back into text.

### Printing the model architecture

Use `/arch` inside a session, or `--arch` to print any Hub model's
architecture and exit. `--arch` builds the model from its config on PyTorch's
`meta` device, so **no weights are downloaded**, and it's instant even for
very large models:

```bash
uv run chat-base-model --arch                                   # default model
uv run chat-base-model --model Qwen/Qwen3-30B-A3B-Base --arch   # 30B MoE, still instant
```

The output has three parts:
- the PyTorch module tree;
- the key hyperparameters (layers, hidden/MLP size, attention heads and
  their type (MHA/GQA/MQA), vocab size, context length, activation, tied
  embeddings, MoE expert counts);
- a parameter breakdown: embeddings, the transformer blocks, the components
  inside one block, and the rest.

It works across architecture families (tested on Qwen3, Qwen3-MoE,
Qwen3.5, Llama/SmolLM2, GPT-2, GPT-NeoX/Pythia, OPT and OLMo-2).
