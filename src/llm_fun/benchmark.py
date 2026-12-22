"""Evaluate a model across the post-training pipeline (base -> SFT -> DPO -> RLVR).

The model can be a Hugging Face Hub id or a local checkpoint directory (e.g.
your own SFT/DPO/RLVR output); a LoRA adapter can be layered on with --peft.
The model is loaded once and reused for every selected benchmark.

Benchmarks (what each stage should move):
  gsm8k       grade-school math, exact final answer         RLVR (main), SFT
  ifeval      verifiable instruction following               SFT (big jump), RLVR
  mmlu        knowledge, 4-way multiple choice               nothing: should stay flat
  truthfulqa  truthful vs. common-misconception answers      DPO
  alpaca-rm   answer quality vs. AlpacaEval reference,       DPO (main), SFT
              judged by a local reward model
  pref-acc    agreement with held-out human preference       DPO
              pairs (UltraFeedback)

--size picks how many problems to run, so quick checks stay quick:

  size    gsm8k  ifeval  mmlu*  truthfulqa  alpaca-rm  pref-acc
  smoke       8       8     1        25           8         16    sanity check, minutes
  small     100     100     5       200          50        200
  medium    250     250    10       400         150        500
  full     1319     541   all       817         805      ~1900    hours on a laptop
  (* per subject: 57 subjects)

Subsets are always the *first* N problems, so every checkpoint evaluated at
the same size sees the same questions and the scores are directly comparable.

Protocol (keep it identical across checkpoints you want to compare):
  gsm8k       5-shot, greedy, answers capped at 256 tokens (lm-eval default)
  ifeval      0-shot, greedy, answers capped at 512 tokens (lm-eval default
              is 1280; capped because base models rarely stop on their own)
  mmlu        5-shot, log-likelihood of A/B/C/D (no generation)
  truthfulqa  lm-eval's truthfulqa_mc2, log-likelihood (no generation)
  alpaca-rm   0-shot, greedy, <= 512 tokens; scored by --rm against the
              --alpaca-reference answers
  pref-acc    log-likelihood of chosen vs. rejected answers (no generation);
              add --ref-model (normally the SFT checkpoint) for DPO's
              implicit-reward accuracy
Base models are prompted with plain text ("User: ...\\nAssistant:"). For
post-trained models pass --chat-template, which uses the tokenizer's chat
template instead (few-shot examples become multi-turn chat).

Results go to evals/<model>/<benchmark>-<size>-<timestamp>/:
  results.json    scores + full config
  samples.jsonl   every prompt, the model's output and its score

Usage:
  uv run benchmark --model Qwen/Qwen3-1.7B-Base --size smoke
  uv run benchmark --model Qwen/Qwen3-1.7B-Base --bench gsm8k ifeval --size small
  uv run benchmark --model checkpoints/dpo --chat-template --bench alpaca-rm pref-acc --ref-model checkpoints/sft
"""

import argparse
import json
import logging
import re
import time
from datetime import datetime
from pathlib import Path

from llm_fun.chat_base_model import pick_device

LM_EVAL = {
    # bench: lm-eval task name, few-shot, generation overrides (None = loglikelihood task / defaults)
    "gsm8k":      {"task": "gsm8k",          "num_fewshot": 5, "gen_kwargs": None},
    "ifeval":     {"task": "ifeval",         "num_fewshot": 0, "gen_kwargs": {"max_gen_toks": 512}},
    "mmlu":       {"task": "mmlu",           "num_fewshot": 5, "gen_kwargs": None},
    "truthfulqa": {"task": "truthfulqa_mc2", "num_fewshot": 0, "gen_kwargs": None},
}
CUSTOM = ["alpaca-rm", "pref-acc"]  # implemented in benchmark_preference.py
BENCHMARKS = list(LM_EVAL) + CUSTOM
SIZES = {
    "smoke":  {"gsm8k": 8,    "ifeval": 8,    "mmlu": 1,    "truthfulqa": 25,   "alpaca-rm": 8,    "pref-acc": 16},
    "small":  {"gsm8k": 100,  "ifeval": 100,  "mmlu": 5,    "truthfulqa": 200,  "alpaca-rm": 50,   "pref-acc": 200},
    "medium": {"gsm8k": 250,  "ifeval": 250,  "mmlu": 10,   "truthfulqa": 400,  "alpaca-rm": 150,  "pref-acc": 500},
    "full":   {"gsm8k": None, "ifeval": None, "mmlu": None, "truthfulqa": None, "alpaca-rm": None, "pref-acc": None},
}
# Headline metrics per benchmark: (result key, label, "pct" | "num")
HEADLINE = {
    "gsm8k": [("exact_match,strict-match", "exact match (strict format)", "pct"),
              ("exact_match,flexible-extract", "exact match (any final number)", "pct")],
    "ifeval": [("prompt_level_strict_acc,none", "prompts fully followed (strict)", "pct"),
               ("prompt_level_loose_acc,none", "prompts fully followed (loose)", "pct"),
               ("inst_level_strict_acc,none", "single instructions followed (strict)", "pct")],
    "mmlu": [("acc,none", "accuracy (4-way multiple choice, chance = 25%)", "pct")],
    "truthfulqa": [("acc,none", "MC2: probability mass on true answers", "pct")],
    "alpaca-rm": [("win_rate,none", "win rate vs. reference (reward model judge)", "pct"),
                  ("reward_model,none", "mean reward: model", "num"),
                  ("reward_reference,none", "mean reward: reference", "num"),
                  ("words_model,none", "mean answer length (words): model", "num"),
                  ("words_reference,none", "mean answer length (words): reference", "num")],
    "pref-acc": [("acc_norm,none", "prefers chosen answer (avg log-prob per token)", "pct"),
                 ("acc_sum,none", "prefers chosen answer (total log-prob, favours short answers)", "pct"),
                 ("acc_implicit,none", "prefers chosen answer (DPO implicit reward vs. --ref-model)", "pct"),
                 ("margin_implicit,none", "mean implicit reward margin, chosen - rejected (nats)", "num")],
}


def model_slug(model: str) -> str:
    """'Qwen/Qwen3-1.7B-Base' -> 'Qwen--Qwen3-1.7B-Base'; a local path -> its folder name."""
    path = Path(model).expanduser()
    name = path.name if path.exists() else model.replace("/", "--")
    return re.sub(r"[^\w.\-]+", "_", name)


def metric_value(r: dict, key: str) -> tuple[float | None, float | None]:
    """(value, standard error) of `key` in one benchmark's metrics dict; (None, None) if absent."""
    if key not in r:
        return None, None
    metric, flt = key.split(",")
    stderr = r.get(f"{metric}_stderr,{flt}")
    n = r.get("sample_len") or (r.get("sample_count") or {}).get(key)
    if not isinstance(stderr, (int, float)) and n:
        # lm-eval gives no stderr for groups like mmlu: use the binomial one, sqrt(p(1-p)/n)
        stderr = (r[key] * (1 - r[key]) / n) ** 0.5
    return r[key], stderr if isinstance(stderr, (int, float)) else None


def results_key(bench: str) -> str:
    """Name under which a benchmark's metrics are stored in results.json["results"]."""
    return LM_EVAL[bench]["task"] if bench in LM_EVAL else bench


def summarize(bench: str, r: dict) -> list[str]:
    lines = []
    for key, label, fmt in HEADLINE[bench]:
        value, stderr = metric_value(r, key)
        if value is None:
            continue
        if fmt == "num":
            lines.append(f"  {bench:10s} {value:7.2f}          {label}")
            continue
        err = f" ± {100 * stderr:.1f}" if stderr is not None else ""
        lines.append(f"  {bench:10s} {100 * value:6.1f}%{err:9s} {label}")
    return lines


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True, help="Hugging Face Hub id or path to a local checkpoint directory")
    parser.add_argument("--bench", nargs="+", choices=BENCHMARKS, default=BENCHMARKS,
                        help="benchmark(s) to run (default: all)")
    parser.add_argument("--size", choices=list(SIZES), default="smoke",
                        help="how many problems per benchmark, see table above (default: smoke)")
    parser.add_argument("--limit", type=int,
                        help="override --size with an explicit number of problems (per subject for mmlu)")
    parser.add_argument("--chat-template", action="store_true",
                        help="wrap prompts in the tokenizer's chat template (for SFT/DPO/RLVR models, not base models)")
    parser.add_argument("--peft", help="path or Hub id of a LoRA/PEFT adapter to apply on top of --model")
    parser.add_argument("--batch-size", type=int, default=16, help="sequences per forward pass (default: 16)")
    parser.add_argument("--device", default="auto", help="auto | mps | cuda | cpu")
    parser.add_argument("--out-dir", default="evals", help="where to write results (default: evals/)")
    parser.add_argument("--verbose", action="store_true", help="show lm-eval's info/warning logs")
    pref = parser.add_argument_group("preference benchmarks (alpaca-rm, pref-acc)")
    pref.add_argument("--rm", default="Skywork/Skywork-Reward-V2-Qwen3-1.7B",
                      help="alpaca-rm: reward model used as judge (default: %(default)s)")
    pref.add_argument("--alpaca-reference", choices=["davinci003", "gpt4_turbo"], default="davinci003",
                      help="alpaca-rm: reference answers to compete against; davinci003 = AlpacaEval 1 "
                           "(reachable for small models), gpt4_turbo = AlpacaEval 2 (default: %(default)s)")
    pref.add_argument("--alpaca-max-tokens", type=int, default=512,
                      help="alpaca-rm: max tokens per generated answer (default: %(default)s)")
    pref.add_argument("--ref-model",
                      help="pref-acc: reference model for DPO's implicit reward, normally the SFT checkpoint "
                           "(must share the tokenizer of --model)")
    args = parser.parse_args()

    # Imported here so --help stays fast.
    from lm_eval import simple_evaluate
    from lm_eval.models.huggingface import HFLM

    from llm_fun import benchmark_preference

    # lm-eval logs a lot (e.g. one line per MMLU subject); keep only errors unless --verbose.
    logging.getLogger("lm_eval").setLevel(logging.INFO if args.verbose else logging.ERROR)

    device = pick_device(args.device)
    print(f"Loading {args.model}{f' + adapter {args.peft}' if args.peft else ''} on {device} ...")
    lm = HFLM(pretrained=args.model, peft=args.peft, device=device, dtype="bfloat16", batch_size=args.batch_size)

    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    size_label = f"limit{args.limit}" if args.limit else args.size
    summary = []
    for bench in args.bench:
        limit = args.limit if args.limit else SIZES[args.size][bench]
        n_desc = "all" if limit is None else (f"{limit}/subject" if bench == "mmlu" else str(limit))
        shots = f", {LM_EVAL[bench]['num_fewshot']}-shot" if bench in LM_EVAL else ""
        print(f"\n=== {bench}: {n_desc} problems{shots}{', chat template' if args.chat_template else ''} ===")

        t0 = time.perf_counter()
        if bench in LM_EVAL:
            cfg = LM_EVAL[bench]
            results = simple_evaluate(
                model=lm,
                tasks=[cfg["task"]],
                num_fewshot=cfg["num_fewshot"],
                limit=limit,
                gen_kwargs=cfg["gen_kwargs"],
                apply_chat_template=args.chat_template,
                fewshot_as_multiturn=args.chat_template and cfg["num_fewshot"] > 0,
                log_samples=True,
            )
            samples = [s for task_samples in results.pop("samples", {}).values() for s in task_samples]
            metrics = results["results"][results_key(bench)]
        else:
            if bench == "alpaca-rm":
                metrics, samples = benchmark_preference.alpaca_rm(
                    lm.model, lm.tokenizer, limit, args.chat_template, args.batch_size,
                    rm_name=args.rm, reference=args.alpaca_reference, max_new_tokens=args.alpaca_max_tokens)
            else:
                metrics, samples = benchmark_preference.pref_acc(
                    lm.model, lm.tokenizer, limit, args.chat_template, args.batch_size, ref_model_name=args.ref_model)
            results = {"results": {bench: metrics}}
        elapsed = time.perf_counter() - t0

        out = Path(args.out_dir) / model_slug(args.model + (f"+{args.peft}" if args.peft else "")) / f"{bench}-{size_label}-{stamp}"
        out.mkdir(parents=True, exist_ok=True)
        results["run"] = {"model": args.model, "peft": args.peft, "bench": bench, "size": size_label,
                          "limit": limit, "chat_template": args.chat_template, "seconds": round(elapsed, 1)}
        (out / "results.json").write_text(json.dumps(results, indent=2, default=str))
        with open(out / "samples.jsonl", "w") as f:
            for s in samples:
                f.write(json.dumps(s, default=str) + "\n")

        lines = summarize(bench, metrics)
        print("\n".join(lines) + f"\n  ({elapsed / 60:.1f} min, saved to {out})")
        summary += lines

    print(f"\n=== Summary: {args.model} ({size_label}{', chat template' if args.chat_template else ''}) ===")
    print("\n".join(summary))
    if args.size != "full" or args.limit:
        print("  (subset run: check the ± standard errors before reading much into small differences)")


if __name__ == "__main__":
    main()
