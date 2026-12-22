## Setup

```bash
uv sync
uv run hf auth login
```

Installs `torch`, `transformers`, `accelerate`, `datasets`, `trl` and `peft`, then login to HF.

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


## `sft`: supervised fine-tuning (stage 1)

Code: [`src/llm_fun/sft.py`](src/llm_fun/sft.py). **Full-parameter** SFT (every
weight is updated, no LoRA) with TRL's `SFTTrainer`, on a random subset of the
[Tülu 3 SFT mixture](https://huggingface.co/datasets/allenai/tulu-3-sft-mixture)
(general chat, math, code, constrained instruction following, safety, ...).

```bash
uv run sft                                     # Qwen3-0.6B-Base, 5,000 conversations, 1 epoch
uv run sft --model Qwen/Qwen3-1.7B-Base
uv run sft --num-samples 300 --max-steps 10    # smoke test (~2 min of training)
./run_benchmarks.sh checkpoints/Qwen3-0.6B-Base-sft smoke --chat-template   # then evaluate
```

What it does:
- **Data:** a seeded random sample of `--num-samples` conversations. Ones longer
  than `--max-length` (1,024 tokens) are dropped rather than truncated
  mid-answer, and `--eval-samples` (100) are held out for a validation loss.
  The first run downloads the full mixture (1.4 GB, cached afterwards).
- **Chat format:** the tokenizer gets a plain ChatML template
  (`<|im_start|>user\n…<|im_end|>\n<|im_start|>assistant\n…<|im_end|>`) and
  `<|im_end|>` becomes the end-of-sequence token. Qwen's own template carries
  tool-calling and `<think>` machinery we don't need.
- **Loss on assistant tokens only** (`assistant_only_loss`): for
  *User: What is 2+2? / Assistant: 4.*, the model is trained on `4.<|im_end|>`
  and nothing else. Training on the `<|im_end|>` is what teaches it to stop.
- **Optimisation:** fp32 master weights with bf16 autocast (pure bf16 weights
  would lose updates at lr ≈ 1e-5), AdamW, lr 2e-5 with 3% warm-up and linear
  decay, effective batch 32 (`--batch-size 4` × `--grad-accum 8`), gradient
  checkpointing, length-grouped batches (less padding).
- **Output** in `checkpoints/<model>-sft/` (git-ignored): the model in bf16,
  the tokenizer with the chat template, and `train_log.json` (all losses and
  settings).

Memory and time on an M5 Pro (64 GB):

| Model | Memory (weights + grads + AdamW, fp32) | Throughput (measured, 0.6B) | 5,000 conversations, 1 epoch |
|---|---|---|---|
| Qwen3-0.6B-Base | ~10 GB + activations | ~1,150 tokens/s | **~25–30 min** (estimate) |
| Qwen3-1.7B-Base | ~28 GB + activations | ~3× slower (estimate) | **~1.5 h** (estimate) |

## `benchmark`: evaluate a checkpoint

Code: [`src/llm_fun/benchmark.py`](src/llm_fun/benchmark.py) and
[`src/llm_fun/benchmark_preference.py`](src/llm_fun/benchmark_preference.py). Runs a
fixed protocol so that every stage of the pipeline (base → SFT → DPO → RLVR)
is measured the same way. Most benchmarks come from
[lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness);
the two preference benchmarks are custom and need no LLM judge or API key.

```bash
uv run benchmark --model Qwen/Qwen3-1.7B-Base --size smoke                  # all benchmarks, a handful of problems
uv run benchmark --model Qwen/Qwen3-1.7B-Base --bench gsm8k ifeval --size small
uv run benchmark --model checkpoints/sft --chat-template --size medium       # local checkpoint, post-trained
uv run benchmark --model Qwen/Qwen3-1.7B-Base --peft checkpoints/lora-sft   # base + LoRA adapter
uv run benchmark --model checkpoints/dpo --chat-template \
    --bench alpaca-rm pref-acc --ref-model checkpoints/sft                   # DPO vs. its SFT starting point
```

### Benchmarks and what each stage should move

| `--bench` | Measures | Should improve at | Protocol |
|---|---|---|---|
| `gsm8k` | grade-school math, exact final answer | RLVR (main target), SFT | 5-shot, greedy, ≤256 tokens |
| `ifeval` | following verifiable instructions ("no commas", "≥300 words") | SFT (big jump), RLVR | 0-shot, greedy, ≤512 tokens (lm-eval default is 1280) |
| `mmlu` | knowledge, 4-way multiple choice | nothing: should stay flat, a drop means post-training is erasing knowledge | 5-shot, log-likelihood |
| `truthfulqa` | preferring true answers over common misconceptions (`truthfulqa_mc2`) | DPO | 0-shot, log-likelihood |
| `alpaca-rm` | general answer quality: AlpacaEval prompts, judged by a local reward model against reference answers | DPO (main target), SFT | 0-shot, greedy, ≤512 tokens |
| `pref-acc` | agreement with held-out human preference pairs (UltraFeedback `test_prefs`, ties removed) | DPO | log-likelihood of chosen vs. rejected |

### Measuring DPO without an LLM judge

The real AlpacaEval uses GPT-4 as a judge (API key, cost). Instead:

- **`alpaca-rm`** generates answers to the same 805 AlpacaEval prompts and scores
  them with a *reward model* (`--rm`, default
  `Skywork/Skywork-Reward-V2-Qwen3-1.7B`): a classifier that outputs a single
  quality score. The win rate is how often the model's answer outscores the
  reference answer (`--alpaca-reference davinci003`, AlpacaEval 1's baseline;
  `gpt4_turbo` is far harder). The answer lengths are reported too, because
  DPO tends to make answers longer and reward models like long answers. Not
  comparable to the public leaderboard, and a DPO model can learn to please
  the reward model specifically, so read some samples as well.
- **`pref-acc`** asks: does the model assign more probability to the answer
  humans preferred? It reports three accuracies:
  - *avg log-prob per token*: works for any single model;
  - *total log-prob*: biased towards shorter answers, shown for contrast;
  - *DPO implicit reward*, with `--ref-model` (normally the SFT checkpoint):
    the reward is log π(y|x) − log π_ref(y|x), exactly the quantity DPO
    optimises. This is the held-out version of TRL's `rewards/accuracies`.
    The reference model must use the same tokenizer.

Base models are prompted with plain text. Pass `--chat-template` for
post-trained checkpoints, which wraps prompts (and few-shot examples, as
multi-turn chat) in the tokenizer's chat template. Compare checkpoints only
when they were run with the same protocol.

### Sizes

| `--size` | gsm8k | ifeval | mmlu | truthfulqa | alpaca-rm | pref-acc |
|---|---|---|---|---|---|---|
| `smoke` (default) | 8 | 8 | 1/subject (57) | 25 | 8 | 16 |
| `small` | 100 | 100 | 5/subject (285) | 200 | 50 | 200 |
| `medium` | 250 | 250 | 10/subject (570) | 400 | 150 | 500 |
| `full` | 1,319 | 541 | all (14,042) | 817 | 805 | ~1,900 |

On Qwen3-1.7B-Base on an M5 Pro, the smoke run of gsm8k, ifeval and mmlu
takes ~4 min (measured); `small` is ~40 min and `medium` ~1.5 h for those
three (estimates). The full benchmarks take many hours.

`--limit N` overrides the size (per subject for MMLU). Subsets are always the
*first* N problems, so runs of the same size are directly comparable.
Approximate statistical uncertainty at ~50% accuracy: ±3.5 pts at n=200 and
±1.4 pts at n=1,319 (1 standard error). The script prints the ± next to each
score.

### Output

Each run writes to `evals/<model>/<bench>-<size>-<timestamp>/`:
- `results.json`: scores, the full lm-eval config and run info (including runtime);
- `samples.jsonl`: every prompt, the model's raw output, and its per-sample score.
  Read these: they show *why* a model fails.

### Running the full suite and the summary table

```bash
./run_benchmarks.sh                                       # defaults: Qwen/Qwen3-0.6B-Base, smoke
./run_benchmarks.sh Qwen/Qwen3-1.7B-Base small
./run_benchmarks.sh checkpoints/sft smoke --chat-template # extra args go to `benchmark`
uv run eval-summary                                       # only rebuild the table
```

[`run_benchmarks.sh`](run_benchmarks.sh) runs every benchmark on one model at
one size, then rebuilds **`evals/SUMMARY.md`**. Model and size are its first
two arguments; change the defaults at the top of the script.
[`eval-summary`](src/llm_fun/eval_summary.py) collects every
`evals/*/*/results.json` into one table per size (rows: models, columns: the
headline metric of each benchmark, as % ± 1 standard error). Sizes are never
mixed, because they cover different questions, and if a benchmark was run
more than once for the same model and size, the newest run wins.

