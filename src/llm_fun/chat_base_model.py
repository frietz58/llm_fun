"""Chat with a *base* (not instruction-tuned) model from the Hugging Face Hub.

The model is downloaded on first use and cached in ~/.cache/huggingface/hub
(override with the HF_HOME env var); later runs load from the cache.

A base model has never been taught to be an assistant: it only continues text.
Two modes let you poke at that:

  chat  - Your messages are put into a plain-text transcript
          ("User: ...\nAssistant: ...") and the model continues it. Any
          "chat" ability comes purely from in-context pattern matching.
  raw   - Each input is a standalone prompt; the model just continues it.
          Try "The capital of France is" or the start of a code snippet.

In-session commands: /prompt (show exactly what the model sees),
/arch (show the model architecture), /reset (clear the conversation), /quit.

Usage:
  uv run chat-base-model
  uv run chat-base-model --model HuggingFaceTB/SmolLM2-360M --mode raw
  uv run chat-base-model --model Qwen/Qwen3-30B-A3B-Base --arch   # config only, no weight download
"""

import argparse
import threading
import time

import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, TextIteratorStreamer

# DEFAULT_MODEL = "Qwen/Qwen3-0.6B-Base"
DEFAULT_MODEL = "Qwen/Qwen3-1.7B-Base"
# PREAMBLE = "The following is a conversation between a User and a helpful AI Assistant.\n\n"
PREAMBLE = ""
STOP = "\nUser:"


def pick_device(requested: str) -> str:
    if requested != "auto":
        return requested
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _fmt(n: int) -> str:
    for div, unit in ((1e9, "B"), (1e6, "M"), (1e3, "K")):
        if n >= div:
            return f"{n / div:.2f}{unit}"
    return str(n)


def _cfg(cfg, *names):
    """First non-None config attribute among `names` (architectures name things differently)."""
    for name in names:
        value = getattr(cfg, name, None)
        if value is not None:
            return value
    return None


def _n_params(module: torch.nn.Module) -> int:
    return sum(p.numel() for p in module.parameters())


def find_blocks(model: torch.nn.Module) -> tuple[str, torch.nn.ModuleList] | None:
    """Locate the stack of transformer blocks: the ModuleList holding the most parameters.

    Choosing by parameter count, not length, avoids picking a MoE layer's expert list.
    """
    lists = [(n, m) for n, m in model.named_modules() if isinstance(m, torch.nn.ModuleList) and len(m) > 0]
    return max(lists, key=lambda nm: _n_params(nm[1]), default=None)


def describe_model(model: torch.nn.Module) -> str:
    """Module tree, key hyperparameters and a parameter breakdown, for any causal LM."""
    full_cfg = model.config
    cfg = full_cfg.get_text_config() if hasattr(full_cfg, "get_text_config") else full_cfg
    out = [f"===== {type(model).__name__} (model_type={full_cfg.model_type}) =====", str(model), ""]

    # --- hyperparameters -------------------------------------------------
    hidden = _cfg(cfg, "hidden_size", "n_embd", "d_model")
    n_layers = _cfg(cfg, "num_hidden_layers", "n_layer", "num_layers")
    n_heads = _cfg(cfg, "num_attention_heads", "n_head", "num_heads")
    n_kv = _cfg(cfg, "num_key_value_heads", "num_kv_heads") or n_heads
    head_dim = _cfg(cfg, "head_dim") or (hidden // n_heads if hidden and n_heads else None)
    mlp = _cfg(cfg, "intermediate_size", "n_inner", "ffn_dim", "d_ff") or (4 * hidden if hidden else None)
    experts = _cfg(cfg, "num_experts", "num_local_experts", "n_routed_experts")
    experts_per_tok = _cfg(cfg, "num_experts_per_tok", "moe_topk")
    tied = getattr(full_cfg, "tie_word_embeddings", None)

    if n_heads and n_kv:
        kind = "MHA" if n_kv == n_heads else ("MQA" if n_kv == 1 else "GQA")
        attn = f"{n_heads} query / {n_kv} key-value heads ({kind}), head dim {head_dim}"
    else:
        attn = "?"
    rows = [
        ("layers (blocks)", n_layers),
        ("hidden size", hidden),
        ("MLP size", mlp if not experts else f"{_cfg(cfg, 'moe_intermediate_size') or mlp} per expert"),
        ("attention", attn),
        ("vocab size", f"{_cfg(cfg, 'vocab_size'):,}" if _cfg(cfg, "vocab_size") else None),
        ("max context", f"{_cfg(cfg, 'max_position_embeddings', 'n_positions'):,}"
         if _cfg(cfg, "max_position_embeddings", "n_positions") else None),
        ("activation", _cfg(cfg, "hidden_act", "activation_function")),
        ("tied embeddings", {True: "yes", False: "no", None: "?"}[tied]),
    ]
    if experts:
        rows.append(("experts (MoE)", f"{experts} total, {experts_per_tok} active per token"))
    out.append("Config")
    out += [f"  {k:17s}{v}" for k, v in rows if v is not None]

    # --- parameter breakdown ---------------------------------------------
    total = _n_params(model)  # .parameters() counts tied weights once
    pct = lambda n: f"{100 * n / total:5.1f}%"
    out += ["", f"Parameters: {_fmt(total)} total"]
    accounted = 0

    emb_in = model.get_input_embeddings()
    emb_out = model.get_output_embeddings()
    if emb_in is not None:
        n = emb_in.weight.numel()
        is_tied = emb_out is not None and emb_out.weight is emb_in.weight
        out.append(f"  {'input embedding':22s}{_fmt(n):>9s} {pct(n)}" + ("  (shared with lm_head)" if is_tied else ""))
        accounted += n
        if emb_out is not None and not is_tied:
            n = _n_params(emb_out)
            out.append(f"  {'lm_head':22s}{_fmt(n):>9s} {pct(n)}")
            accounted += n

    found = find_blocks(model)
    if found:
        name, blocks = found
        n_blocks = _n_params(blocks)
        sizes = {_n_params(b) for b in blocks}
        each = f"{_fmt(sizes.pop())} each" if len(sizes) == 1 else "sizes vary"
        out.append(f"  {f'{len(blocks)} blocks':22s}{_fmt(n_blocks):>9s} {pct(n_blocks)}  ({each}, at `{name}`)")
        out.append("    inside one block:")
        for child_name, child in blocks[0].named_children():
            if (n := _n_params(child)) > 0:
                out.append(f"      {child_name:28s}{_fmt(n):>9s}")
        accounted += n_blocks

    if (rest := total - accounted) > 0:
        out.append(f"  {'everything else':22s}{_fmt(rest):>9s} {pct(rest)}")
    return "\n".join(out) + "\n"


def context_window(model, tokenizer) -> int | None:
    """Max sequence length the model was trained for, from its config (or the tokenizer as fallback)."""
    cfg = model.config.get_text_config() if hasattr(model.config, "get_text_config") else model.config
    n = _cfg(cfg, "max_position_embeddings", "n_positions", "max_sequence_length", "seq_length")
    if n is None and tokenizer.model_max_length < 10**7:  # HF uses a huge sentinel when unknown
        n = tokenizer.model_max_length
    return n


def context_tag(n_tokens: int, window: int | None) -> str:
    """Dimmed '[ctx 1.2% · 392/32,768 tok]' prefix for the input prompt."""
    if window:
        body = f"ctx {100 * n_tokens / window:.1f}% · {n_tokens:,}/{window:,} tok"
    else:
        body = f"ctx {n_tokens:,} tok"
    return f"\033[2m[{body}]\033[0m "


def eos_ids(model, tokenizer) -> set[int]:
    """All token ids that end generation (generation configs may list several)."""
    ids = getattr(model.generation_config, "eos_token_id", None)
    ids = set(ids) if isinstance(ids, list) else ({ids} if ids is not None else set())
    if tokenizer.eos_token_id is not None:
        ids.add(tokenizer.eos_token_id)
    return ids


def generate_streaming(model, tokenizer, prompt: str, args, stop: str | None) -> str:
    """Generate a continuation of `prompt`, printing it as it streams.

    If `stop` is given, generation halts once the model emits it and the stop
    text itself is neither printed nor returned.
    """
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    streamer = TextIteratorStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True)
    gen_kwargs = dict(
        **inputs,
        streamer=streamer,
        max_new_tokens=args.max_new_tokens,
        do_sample=args.temperature > 0,
        pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
    )
    if args.temperature > 0:
        gen_kwargs.update(temperature=args.temperature, top_p=args.top_p)
    if stop:
        gen_kwargs.update(stop_strings=[stop], tokenizer=tokenizer)

    result = {}

    def run() -> None:
        result["ids"] = model.generate(**gen_kwargs)

    t0 = time.perf_counter()
    thread = threading.Thread(target=run)
    thread.start()

    # Stream text, but hold back any tail that might be the start of the stop
    # string so we never print a partial "\nUser:".
    text, printed, stopped = "", 0, False
    for chunk in streamer:
        if stopped:
            continue  # drain the streamer so the generation thread can finish
        text += chunk
        if stop and stop in text:
            text = text[: text.index(stop)]
            stopped = True
            safe = len(text)
        elif stop:
            safe = len(text)
            for k in range(min(len(stop) - 1, len(text)), 0, -1):
                if stop.startswith(text[-k:]):
                    safe = len(text) - k
                    break
        else:
            safe = len(text)
        print(text[printed:safe], end="", flush=True)
        printed = safe
    print(text[printed:], flush=True)
    thread.join()
    elapsed = time.perf_counter() - t0

    # Count the token ids generate() actually produced (re-tokenizing the text
    # could give a different number). This includes the stop string's tokens
    # and any end-of-sequence token, since the model did generate those.
    new_ids = result["ids"][0, inputs["input_ids"].shape[1]:]
    n_new = len(new_ids)
    if n_new >= args.max_new_tokens:
        reason = "hit --max-new-tokens"
    elif stopped:
        reason = f"model started the next {stop.strip()!r} turn"
    elif n_new and new_ids[-1].item() in eos_ids(model, tokenizer):
        reason = "end-of-sequence token"
    else:
        reason = "stopped"
    print(f"\033[2m[{n_new} tokens generated · {n_new / elapsed:.1f} tok/s · {reason}]\033[0m")
    return text


def sample_next(logits: torch.Tensor, temperature: float, top_p: float) -> int:
    """Pick the next token id from the last position's logits (shape: [vocab_size])."""
    if temperature <= 0:
        return int(logits.argmax())  # greedy
    probs = torch.softmax(logits.float() / temperature, dim=-1)
    if top_p < 1.0:
        # Nucleus: keep the most likely tokens until their cumulative prob reaches
        # top_p (always keeping at least the top one), renormalise, sample.
        sorted_p, sorted_ids = probs.sort(descending=True)
        keep = (sorted_p.cumsum(-1) - sorted_p) < top_p
        sorted_p = sorted_p * keep
        choice = torch.multinomial(sorted_p / sorted_p.sum(), num_samples=1)
        return int(sorted_ids[choice])
    return int(torch.multinomial(probs, num_samples=1))


def _printable_len(text: str, stop: str | None) -> int:
    """How much of `text` is safe to print: hold back a tail that could be the start of `stop`."""
    if stop:
        for k in range(min(len(stop) - 1, len(text)), 0, -1):
            if stop.startswith(text[-k:]):
                return len(text) - k
    return len(text)


@torch.inference_mode()
def generate_manual(model, tokenizer, prompt: str, args, stop: str | None, show_tokens: bool = False) -> str:
    """Same job as generate_streaming, but with the decoding loop written out by hand.

    Each step: run the model on the newest token (reusing the KV cache for
    everything before it), take the logits at the last position, sample a
    token id, then turn the ids generated so far back into text.

    show_tokens=True prints one row per step (id, raw BPE token, the model's
    probability for it) instead of the flowing text, then the assembled reply.
    """
    stop_ids = eos_ids(model, tokenizer)
    input_ids = tokenizer(prompt, return_tensors="pt").input_ids.to(model.device)
    t0 = time.perf_counter()

    # Prefill: one forward pass over the whole prompt. The KV cache stores every
    # layer's keys/values so later steps only need to process the new token.
    out = model(input_ids=input_ids, use_cache=True)
    cache, logits = out.cache, out.logits[0, -1]

    generated: list[int] = []
    text, printed, reason = "", 0, None
    if show_tokens:
        print(f"\n  {'step':>4}  {'id':>6}  {'p':>6}  {'BPE token':<18}decoded")
    while len(generated) < args.max_new_tokens:
        next_id = sample_next(logits, args.temperature, args.top_p)
        generated.append(next_id)

        if show_tokens:
            p = torch.softmax(logits.float(), dim=-1)[next_id].item()  # model's own prob (temperature 1)
            raw = tokenizer.convert_ids_to_tokens(next_id)  # e.g. 'ĠParis': Ġ marks a leading space in byte-level BPE
            print(f"  {len(generated):>4}  {next_id:>6}  {p:6.3f}  {raw!r:<18}{tokenizer.decode([next_id])!r}")

        if next_id in stop_ids:
            reason = "end-of-sequence token"
            break

        # Detokenize: decode ALL generated ids, not just the new one. A single
        # token can be part of a multi-byte UTF-8 character (e.g. an emoji
        # split over 2-3 tokens), which decodes to the replacement char '�'
        # until the remaining bytes arrive, so we wait in that case.
        full = tokenizer.decode(generated, skip_special_tokens=True)
        if not full.endswith("\ufffd"):
            text = full
            if stop and stop in text:
                text = text[: text.index(stop)]
                reason = f"model started the next {stop.strip()!r} turn"
            if not show_tokens:
                safe = len(text) if reason else _printable_len(text, stop)
                print(text[printed:safe], end="", flush=True)
                printed = safe
            if reason:
                break

        # Decode step: feed only the new token; the cache supplies the context.
        out = model(input_ids=torch.tensor([[next_id]], device=model.device), cache=cache, use_cache=True)
        cache, logits = out.cache, out.logits[0, -1]

    elapsed = time.perf_counter() - t0
    if show_tokens:
        print(f"\nModel: {text}")
    else:
        print(text[printed:], flush=True)
    n_new = len(generated)
    reason = reason or "hit --max-new-tokens"
    print(f"\033[2m[{n_new} tokens generated · {n_new / elapsed:.1f} tok/s · {reason} · manual loop]\033[0m")
    return text


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default=DEFAULT_MODEL, help=f"Hub model id (default: {DEFAULT_MODEL})")
    parser.add_argument("--mode", choices=["chat", "raw"], default="chat",
                        help="chat: wrap messages in a 'User:/Assistant:' transcript that grows each turn; "
                             "raw: each input is a standalone prompt the model simply continues (default: chat)")
    parser.add_argument("--no-preamble", action="store_true", help="chat mode: don't prepend the 'conversation' framing line")
    parser.add_argument("--max-new-tokens", type=int, default=256,
                        help="max tokens generated per reply; caps length, since base models rarely stop on their own (default: 256)")
    parser.add_argument("--temperature", type=float, default=0.7,
                        help="divides the logits before sampling: <1 sharpens the distribution (more predictable), "
                             ">1 flattens it (more random); 0 = greedy, always pick the most likely token (default: 0.7)")
    parser.add_argument("--top-p", type=float, default=0.9,
                        help="nucleus sampling: sample only from the smallest set of tokens whose probabilities "
                             "sum to p; lower = safer/more focused, 1.0 = off. Ignored when temperature is 0 (default: 0.9)")
    parser.add_argument("--device", default="auto", help="auto | mps | cuda | cpu")
    parser.add_argument("--manual", action="store_true",
                        help="use the hand-written decoding loop (generate_manual) instead of HF generate()")
    parser.add_argument("--show-tokens", action="store_true",
                        help="with the manual loop, print every generated token (id, BPE piece, probability); implies --manual")
    parser.add_argument("--arch", action="store_true",
                        help="print the architecture and exit (builds from config only: no weight download)")
    args = parser.parse_args()

    if args.arch:
        config = AutoConfig.from_pretrained(args.model)
        with torch.device("meta"):  # shapes only, no memory allocated
            model = AutoModelForCausalLM.from_config(config)
        print(describe_model(model))
        return

    device = pick_device(args.device)
    print(f"Loading {args.model} on {device} (downloads on first run, then cached)...")
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.bfloat16 if device != "cpu" else torch.float32
    ).to(device)
    model.eval()
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Loaded: {n_params / 1e6:.0f}M parameters. Mode: {args.mode}. Commands: /prompt /arch /reset /quit\n")

    window = context_window(model, tokenizer)
    n_tokens = lambda text: len(tokenizer(text).input_ids)

    start = "" if args.no_preamble else PREAMBLE
    transcript = start
    last_prompt = ""
    # Tokens in the model's context: the whole transcript in chat mode; in raw
    # mode each prompt starts fresh, so this is the last prompt + its output.
    used = n_tokens(transcript) if args.mode == "chat" else 0

    while True:
        try:
            user = input(f"{context_tag(used, window)}You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not user:
            continue
        if user == "/quit":
            break
        if user == "/reset":
            transcript = start
            used = n_tokens(transcript) if args.mode == "chat" else 0
            print("(conversation cleared)\n")
            continue
        if user == "/arch":
            print(describe_model(model))
            continue
        if user == "/prompt":
            shown = transcript if args.mode == "chat" else last_prompt
            print(f"----- exact model input -----\n{shown}\n-----------------------------\n")
            continue

        prompt = transcript + f"User: {user}\nAssistant:" if args.mode == "chat" else user
        if window and n_tokens(prompt) + args.max_new_tokens > window:
            print(f"(warning: prompt + {args.max_new_tokens} new tokens exceeds the {window:,}-token "
                  "context window; output may degrade, /reset to start over)")

        print("Model: ", end="", flush=True)
        stop = STOP if args.mode == "chat" else None
        if args.manual or args.show_tokens:
            reply = generate_manual(model, tokenizer, prompt, args, stop=stop, show_tokens=args.show_tokens)
        else:
            reply = generate_streaming(model, tokenizer, prompt, args, stop=stop)
        if args.mode == "chat":
            transcript = prompt + f"{reply.rstrip()}\n"
            used = n_tokens(transcript)
        else:
            last_prompt = user
            used = n_tokens(prompt + reply)
        print()


if __name__ == "__main__":
    main()
