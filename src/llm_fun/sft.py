"""Full-parameter supervised fine-tuning (SFT): stage 1 of the Tülu 3 pipeline.

Turns a base model into an assistant by training it on (user, assistant)
conversations from a random subset of the Tülu 3 SFT mixture
(allenai/tulu-3-sft-mixture: general chat, math, code, instruction following
with constraints, safety, ...). Every parameter is updated (no LoRA).

What happens:
  1. Sample --num-samples conversations (seeded shuffle of the full mixture),
     drop the ones longer than --max-length tokens (instead of truncating
     them mid-answer), hold out --eval-samples for a validation loss.
  2. Give the tokenizer a plain ChatML chat template:
        <|im_start|>user\\n...<|im_end|>\\n<|im_start|>assistant\\n...<|im_end|>\\n
     and make <|im_end|> the end-of-sequence token, so the model learns to
     *stop* after its answer: something base models can't do.
  3. Train with loss on the assistant tokens only (the model shouldn't learn
     to write the user's messages). fp32 master weights + bf16 autocast,
     AdamW, linear LR decay with warm-up, gradient checkpointing.
  4. Save model (in bf16), tokenizer + template, and the training log to
     --output-dir. Evaluate it with `benchmark --chat-template`.

Memory (full fine-tuning, AdamW, fp32 weights): ~16 bytes per parameter plus
activations, so about 10 GB for Qwen3-0.6B and 28 GB for Qwen3-1.7B.

Usage:
  uv run sft                                             # Qwen3-0.6B-Base, 5000 samples, 1 epoch
  uv run sft --model Qwen/Qwen3-1.7B-Base
  uv run sft --num-samples 200 --max-steps 10            # smoke test, a few minutes
"""

import argparse
import json
import math
import time
from pathlib import Path

CHATML_TEMPLATE = (
    "{%- for message in messages %}"
    "{{- '<|im_start|>' + message['role'] + '\\n' }}"
    "{%- if message['role'] == 'assistant' %}"
    # {% generation %} marks the tokens that count for the loss (assistant_only_loss)
    "{% generation %}{{- message['content'] + '<|im_end|>' }}{% endgeneration %}{{- '\\n' }}"
    "{%- else %}"
    "{{- message['content'] + '<|im_end|>\\n' }}"
    "{%- endif %}"
    "{%- endfor %}"
    "{%- if add_generation_prompt %}{{- '<|im_start|>assistant\\n' }}{%- endif %}"
)
END_OF_TURN = "<|im_end|>"


def default_output_dir(model: str) -> str:
    return f"checkpoints/{Path(model).name}-sft"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default="Qwen/Qwen3-0.6B-Base", help="base model: Hub id or local path (default: %(default)s)")
    parser.add_argument("--dataset", default="allenai/tulu-3-sft-mixture", help="conversational dataset with a `messages` column (default: %(default)s)")
    parser.add_argument("--num-samples", type=int, default=5000, help="conversations to sample before length filtering (default: %(default)s)")
    parser.add_argument("--eval-samples", type=int, default=100, help="held out for validation loss (default: %(default)s)")
    parser.add_argument("--max-length", type=int, default=1024, help="drop conversations longer than this many tokens (default: %(default)s)")
    parser.add_argument("--epochs", type=float, default=1.0, help="passes over the training data (default: %(default)s)")
    parser.add_argument("--max-steps", type=int, default=-1, help="stop after this many optimizer steps; overrides --epochs (for smoke tests)")
    parser.add_argument("--lr", type=float, default=2e-5, help="peak learning rate (default: %(default)s)")
    parser.add_argument("--batch-size", type=int, default=4, help="sequences per forward pass (default: %(default)s)")
    parser.add_argument("--grad-accum", type=int, default=8, help="forward passes per optimizer step; effective batch = batch-size x grad-accum (default: %(default)s)")
    parser.add_argument("--no-grad-checkpointing", action="store_true", help="faster, but much more activation memory")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", help="where to save the model (default: checkpoints/<model>-sft)")
    args = parser.parse_args()

    # Heavy imports after argparse so --help stays fast.
    import torch
    from datasets import load_dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from trl import SFTConfig, SFTTrainer

    output_dir = Path(args.output_dir or default_output_dir(args.model))
    t_start = time.perf_counter()

    # --- tokenizer + chat template --------------------------------------------------
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    tokenizer.chat_template = CHATML_TEMPLATE
    tokenizer.eos_token = END_OF_TURN  # generation should stop at the end of the assistant's turn
    if tokenizer.pad_token is None or tokenizer.pad_token == END_OF_TURN:
        tokenizer.pad_token = "<|endoftext|>"
    end_id = tokenizer.convert_tokens_to_ids(END_OF_TURN)

    # --- data ---------------------------------------------------------------------
    print(f"Loading {args.dataset} (first run downloads it) ...")
    ds = load_dataset(args.dataset, split="train")
    ds = ds.shuffle(seed=args.seed).select(range(min(args.num_samples + args.eval_samples, len(ds))))
    ds = ds.select_columns(["messages"] + (["source"] if "source" in ds.column_names else []))

    def n_tokens(example):
        text = tokenizer.apply_chat_template(example["messages"], tokenize=False)
        return {"n_tokens": len(tokenizer(text, add_special_tokens=False).input_ids)}

    ds = ds.map(n_tokens, desc="measuring lengths")
    n_before = len(ds)
    ds = ds.filter(lambda e: e["n_tokens"] <= args.max_length and any(m["role"] == "assistant" for m in e["messages"]))
    print(f"  kept {len(ds)}/{n_before} conversations <= {args.max_length} tokens "
          f"({sum(ds['n_tokens']) / max(len(ds), 1):.0f} tokens on average)")
    split = ds.train_test_split(test_size=args.eval_samples, seed=args.seed)
    train_ds, eval_ds = split["train"], split["test"]
    if "source" in train_ds.column_names:
        counts = {}
        for s in train_ds["source"]:
            counts[s] = counts.get(s, 0) + 1
        print("  mixture:", ", ".join(f"{k.split('/')[-1]} {v}" for k, v in sorted(counts.items(), key=lambda kv: -kv[1])[:8]))
    train_ds = train_ds.select_columns(["messages"])
    eval_ds = eval_ds.select_columns(["messages"])

    # --- model --------------------------------------------------------------------
    # fp32 master weights: bf16 weights would swallow small updates (lr ~1e-5).
    # The forward/backward pass still runs in bf16 via autocast (bf16=True below).
    print(f"Loading {args.model} (fp32 weights for training) ...")
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float32)
    model.generation_config.eos_token_id = [end_id, tokenizer.convert_tokens_to_ids("<|endoftext|>")]
    model.generation_config.pad_token_id = tokenizer.pad_token_id
    n_params = sum(p.numel() for p in model.parameters())

    steps_per_epoch = math.ceil(len(train_ds) / (args.batch_size * args.grad_accum))
    total_steps = args.max_steps if args.max_steps > 0 else math.ceil(steps_per_epoch * args.epochs)
    print(f"Training {n_params / 1e6:.0f}M parameters on {len(train_ds)} conversations: "
          f"{total_steps} optimizer steps x {args.batch_size * args.grad_accum} sequences")

    config = SFTConfig(
        output_dir=str(output_dir),
        # data
        max_length=args.max_length,
        assistant_only_loss=True,
        packing=False,
        # optimisation
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        learning_rate=args.lr,
        lr_scheduler_type="linear",
        warmup_steps=0.03,  # a float < 1 means: this fraction of all steps
        weight_decay=0.0,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        gradient_checkpointing=not args.no_grad_checkpointing,
        bf16=True,
        train_sampling_strategy="group_by_length",  # batch similar lengths together: much less padding
        seed=args.seed,
        # bookkeeping
        logging_steps=5,
        eval_strategy="steps",
        eval_steps=max(1, total_steps // 5),
        save_strategy="no",  # we save once at the end (in bf16)
        report_to="none",
        dataloader_num_workers=0,
    )
    trainer = SFTTrainer(model=model, args=config, train_dataset=train_ds, eval_dataset=eval_ds,
                         processing_class=tokenizer)
    t_train = time.perf_counter()
    trainer.train()
    train_minutes = (time.perf_counter() - t_train) / 60

    # --- save ---------------------------------------------------------------------
    output_dir.mkdir(parents=True, exist_ok=True)
    model = trainer.model.to(torch.bfloat16)  # halves the checkpoint size; inference runs in bf16 anyway
    model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)
    log = {"args": vars(args), "train_conversations": len(train_ds), "eval_conversations": len(eval_ds),
           "optimizer_steps": trainer.state.global_step, "train_minutes": round(train_minutes, 1),
           "total_minutes": round((time.perf_counter() - t_start) / 60, 1), "log_history": trainer.state.log_history}
    (output_dir / "train_log.json").write_text(json.dumps(log, indent=2))

    losses = [h for h in trainer.state.log_history if "loss" in h]
    evals = [h for h in trainer.state.log_history if "eval_loss" in h]
    print(f"\nDone in {train_minutes:.1f} min of training. Saved to {output_dir}/")
    if losses:
        print(f"  train loss: {losses[0]['loss']:.3f} (step {losses[0]['step']}) -> {losses[-1]['loss']:.3f} (step {losses[-1]['step']})")
    if evals:
        print(f"  eval loss:  {evals[0]['eval_loss']:.3f} -> {evals[-1]['eval_loss']:.3f}")
    print("\nNext:")
    print(f"  ./run_benchmarks.sh {output_dir} smoke --chat-template")


if __name__ == "__main__":
    main()
