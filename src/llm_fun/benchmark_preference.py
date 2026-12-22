"""Judge-free evaluations for the preference (DPO) stage.

  alpaca-rm  Generate answers to AlpacaEval prompts and let a *reward model*
             (a classifier that outputs one quality score, not a chatbot)
             compare them with AlpacaEval's reference answers. Reports the
             win rate, mean rewards and answer lengths. A local stand-in for
             AlpacaEval's LLM judge, so the numbers are not leaderboard-comparable.

  pref-acc   On held-out preference pairs (UltraFeedback test_prefs, ties
             removed), how often the model prefers the human-preferred answer:
               - by average per-token log-prob (works for any single model)
               - by DPO's implicit reward log pi(y|x) - log pi_ref(y|x), if a
                 reference model is given (normally the SFT checkpoint).
                 This is exactly the quantity DPO optimises.

Both return (metrics, samples) with metric keys in lm-eval's "metric,filter"
format, so benchmark.py can treat them like any lm-eval task.
"""

import json
import math

import torch
from datasets import load_dataset
from huggingface_hub import hf_hub_download
from transformers import AutoModelForCausalLM, AutoModelForSequenceClassification, AutoTokenizer

BASE_STOP = "\nUser:"  # same plain-text chat format as chat_base_model.py
ALPACA_REFERENCES = {
    "davinci003": "alpaca_eval.json",                  # AlpacaEval 1 baseline: within reach of small models
    "gpt4_turbo": "alpaca_eval_gpt4_baseline.json",    # AlpacaEval 2 baseline: much stronger
}


# --------------------------------------------------------------------------- helpers

def format_prompt(tokenizer, messages: list[dict], chat_template: bool) -> str:
    """Render a conversation that ends with a user turn, ready for the assistant's reply."""
    if chat_template:
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    turns = "".join(f"{'User' if m['role'] == 'user' else 'Assistant'}: {m['content']}\n" for m in messages)
    return turns + "Assistant:"


def format_response(text: str, chat_template: bool) -> str:
    # In the plain-text format the reply follows "Assistant:" after a space.
    return text if chat_template else " " + text


def binomial_stderr(p: float, n: int) -> float:
    return math.sqrt(p * (1 - p) / n) if n else float("nan")


@torch.inference_mode()
def generate_batch(model, tokenizer, prompts: list[str], max_new_tokens: int, batch_size: int,
                   stop: str | None) -> list[str]:
    """Greedy batched generation. Prompts are left-padded so all of them end at the same position."""
    side, tokenizer.padding_side = tokenizer.padding_side, "left"
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    outputs = []
    try:
        for i in range(0, len(prompts), batch_size):
            batch = prompts[i:i + batch_size]
            enc = tokenizer(batch, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
            gen = model.generate(
                **enc, max_new_tokens=max_new_tokens, do_sample=False, temperature=None, top_p=None, top_k=None,
                pad_token_id=pad_id, **({"stop_strings": [stop], "tokenizer": tokenizer} if stop else {}),
            )
            for row in gen[:, enc["input_ids"].shape[1]:]:
                text = tokenizer.decode(row, skip_special_tokens=True)
                outputs.append((text.split(stop)[0] if stop else text).strip())
            print(f"    generated {len(outputs)}/{len(prompts)}", flush=True)
    finally:
        tokenizer.padding_side = side
    return outputs


@torch.inference_mode()
def response_logprobs(model, tokenizer, prompts: list[str], responses: list[str], batch_size: int,
                      max_len: int = 2048) -> list[tuple[float, int]]:
    """Sum of log p(response token | everything before) and number of response tokens, per pair.

    Prompt and response are tokenized separately and concatenated, so we know
    exactly which positions belong to the response.
    """
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    seqs = []
    for p, r in zip(prompts, responses):
        p_ids = tokenizer(p, add_special_tokens=False).input_ids
        r_ids = tokenizer(r, add_special_tokens=False).input_ids
        ids = (p_ids + r_ids)[:max_len]
        seqs.append((ids, len(p_ids), len(ids)))

    results = []
    for i in range(0, len(seqs), batch_size):
        batch = seqs[i:i + batch_size]
        width = max(len(ids) for ids, _, _ in batch)
        input_ids = torch.full((len(batch), width), pad_id)
        mask = torch.zeros((len(batch), width), dtype=torch.long)
        for j, (ids, _, _) in enumerate(batch):
            input_ids[j, :len(ids)] = torch.tensor(ids)
            mask[j, :len(ids)] = 1
        logits = model(input_ids=input_ids.to(model.device), attention_mask=mask.to(model.device)).logits
        for j, (ids, start, end) in enumerate(batch):
            if end <= start:  # response truncated away entirely
                results.append((0.0, 0))
                continue
            # logits at position t predict token t+1
            lp = logits[j, start - 1:end - 1].float().log_softmax(-1)
            targets = input_ids[j, start:end].to(lp.device)
            results.append((lp.gather(-1, targets[:, None]).sum().item(), end - start))
    return results


# --------------------------------------------------------------------------- alpaca-rm

@torch.inference_mode()
def reward_scores(rm, rm_tok, instructions: list[str], responses: list[str], batch_size: int) -> list[float]:
    texts = [rm_tok.apply_chat_template([{"role": "user", "content": q}, {"role": "assistant", "content": a}],
                                        tokenize=False) for q, a in zip(instructions, responses)]
    scores = []
    for i in range(0, len(texts), batch_size):
        enc = rm_tok(texts[i:i + batch_size], return_tensors="pt", padding=True, truncation=True,
                     max_length=4096, add_special_tokens=False).to(rm.device)
        scores += rm(**enc).logits[:, 0].float().tolist()
    return scores


def alpaca_rm(model, tokenizer, limit: int | None, chat_template: bool, batch_size: int,
              rm_name: str, reference: str, max_new_tokens: int) -> tuple[dict, list[dict]]:
    data = json.load(open(hf_hub_download("tatsu-lab/alpaca_eval", ALPACA_REFERENCES[reference],
                                          repo_type="dataset")))[:limit]
    instructions = [d["instruction"] for d in data]
    references = [d["output"] for d in data]

    print(f"  generating {len(instructions)} answers (greedy, <= {max_new_tokens} tokens) ...")
    prompts = [format_prompt(tokenizer, [{"role": "user", "content": q}], chat_template) for q in instructions]
    outputs = generate_batch(model, tokenizer, prompts, max_new_tokens, batch_size,
                             stop=None if chat_template else BASE_STOP)

    print(f"  scoring with reward model {rm_name} ...")
    rm_tok = AutoTokenizer.from_pretrained(rm_name)
    rm = AutoModelForSequenceClassification.from_pretrained(rm_name, dtype=torch.bfloat16, num_labels=1).to(model.device).eval()
    r_model = reward_scores(rm, rm_tok, instructions, outputs, max(1, batch_size // 2))
    r_ref = reward_scores(rm, rm_tok, instructions, references, max(1, batch_size // 2))
    del rm
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()

    wins = [1.0 if a > b else 0.5 if a == b else 0.0 for a, b in zip(r_model, r_ref)]
    n = len(wins)
    win_rate = sum(wins) / n
    words = lambda xs: sum(len(x.split()) for x in xs) / len(xs)
    metrics = {
        "win_rate,none": win_rate, "win_rate_stderr,none": binomial_stderr(win_rate, n),
        "reward_model,none": sum(r_model) / n, "reward_reference,none": sum(r_ref) / n,
        "words_model,none": words(outputs), "words_reference,none": words(references),
        "empty_answers,none": sum(not o for o in outputs),
        "sample_len": n, "reward_model_name": rm_name, "reference": reference, "max_new_tokens": max_new_tokens,
    }
    samples = [{"doc_id": i, "instruction": q, "prompt": p, "output": o, "reference": ref,
                "reward_output": a, "reward_reference": b, "win": w}
               for i, (q, p, o, ref, a, b, w) in enumerate(zip(instructions, prompts, outputs, references,
                                                                r_model, r_ref, wins))]
    return metrics, samples


# --------------------------------------------------------------------------- pref-acc

def pref_acc(model, tokenizer, limit: int | None, chat_template: bool, batch_size: int,
             ref_model_name: str | None) -> tuple[dict, list[dict]]:
    ds = load_dataset("HuggingFaceH4/ultrafeedback_binarized", split="test_prefs")
    ds = ds.filter(lambda r: r["score_chosen"] > r["score_rejected"])  # drop ties: no right answer
    if limit:
        ds = ds.select(range(min(limit, len(ds))))

    prompts, chosen, rejected = [], [], []
    for r in ds:
        prompts.append(format_prompt(tokenizer, r["chosen"][:-1], chat_template))
        chosen.append(format_response(r["chosen"][-1]["content"], chat_template))
        rejected.append(format_response(r["rejected"][-1]["content"], chat_template))
    n = len(prompts)
    bs = max(1, batch_size // 4)  # sequences are long (prompt + full answer)

    print(f"  scoring {n} chosen/rejected pairs with the policy ...")
    pol_c = response_logprobs(model, tokenizer, prompts, chosen, bs)
    pol_r = response_logprobs(model, tokenizer, prompts, rejected, bs)

    avg = lambda lp: lp[0] / max(lp[1], 1)
    norm_correct = [avg(c) > avg(r) for c, r in zip(pol_c, pol_r)]
    sum_correct = [c[0] > r[0] for c, r in zip(pol_c, pol_r)]
    acc_norm, acc_sum = sum(norm_correct) / n, sum(sum_correct) / n
    metrics = {
        "acc_norm,none": acc_norm, "acc_norm_stderr,none": binomial_stderr(acc_norm, n),
        "acc_sum,none": acc_sum, "acc_sum_stderr,none": binomial_stderr(acc_sum, n),
        "sample_len": n, "dataset": "HuggingFaceH4/ultrafeedback_binarized:test_prefs (ties removed)",
    }

    margins = [None] * n
    implicit_correct = [None] * n
    if ref_model_name:
        print(f"  scoring the same pairs with reference model {ref_model_name} ...")
        ref = AutoModelForCausalLM.from_pretrained(ref_model_name, dtype=torch.bfloat16).to(model.device).eval()
        ref_c = response_logprobs(ref, tokenizer, prompts, chosen, bs)
        ref_r = response_logprobs(ref, tokenizer, prompts, rejected, bs)
        del ref
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()
        # DPO implicit reward (up to the factor beta, which doesn't change the ranking)
        margins = [(pc[0] - rc[0]) - (pr[0] - rr[0]) for pc, rc, pr, rr in zip(pol_c, ref_c, pol_r, ref_r)]
        implicit_correct = [m > 0 for m in margins]
        acc_imp = sum(implicit_correct) / n
        metrics.update({
            "acc_implicit,none": acc_imp, "acc_implicit_stderr,none": binomial_stderr(acc_imp, n),
            "margin_implicit,none": sum(margins) / n, "ref_model": ref_model_name,
        })

    samples = [{"doc_id": i, "prompt": p, "chosen": c, "rejected": r,
                "logp_chosen": pc[0], "ntok_chosen": pc[1], "logp_rejected": pr[0], "ntok_rejected": pr[1],
                "correct_norm": nc, "correct_sum": sc, "implicit_margin": m, "correct_implicit": ic}
               for i, (p, c, r, pc, pr, nc, sc, m, ic) in enumerate(zip(prompts, chosen, rejected, pol_c, pol_r,
                                                                         norm_correct, sum_correct, margins,
                                                                         implicit_correct))]
    return metrics, samples
