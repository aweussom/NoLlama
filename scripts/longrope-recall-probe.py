"""Bare genai recall at growing prompt lengths: where does a model fall off?

Why: T-047's decay probe showed Phi-3.5-mini degenerate past ~5k tokens
through the server, and the standing order says rule out the server first.
This is that test with NoLlama absent: one planted code, real repo text as
filler, "what is the code?", greedy. It found the collapse in every
OpenVINO export of Phi-3.5-mini (int4-cw, int4, fp16) on GPU and CPU,
release and nightly, while transformers and llama.cpp read the same
prompts correctly [OBSERVED 2026-10-19] -- see docs/dev/models.md and
brain/next N-052, which this script is the attachment for.

`paged` adds SchedulerConfig with prefix caching, which is what NoLlama
runs on GPU/CPU; `plain` is genai's default path. Lengths are approximate
target token counts (filler sized at the 3.39 chars/token measured for
Phi-3.5's tokenizer); the printed count is the real one.

The other modes separate the causes a contributor named on
optimum-intel#2086 (2026-12-06): keys cached with the short LongRoPE
factors reused after the graph switches to the long ones. Every length
shares its start (code + filler), so a pipeline that keeps its cache
between lengths reuses short-factor blocks, and a prefill cut in chunks
mixes the two inside one prompt.

    plain          genai's default LLMPipeline
    paged          prefix caching on, cache_size 4, default chunking (NoLlama)
    nocache        prefix caching off, prefill in one piece
    chunked        prefix caching off, default chunking (256 tokens)
    cache-nochunk  prefix caching on, prefill in one piece
    sdpa           ATTENTION_BACKEND=SDPA, no continuous batching at all

`--fresh` builds a new pipeline for every length, so nothing is reused
between them whatever the mode.

    python scripts/longrope-recall-probe.py <model-dir> <device> <mode> [--fresh] [lengths...]
"""
import os
import sys
import time

for s in (sys.stdout, sys.stderr):
    s.reconfigure(encoding="utf-8", errors="replace")

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import openvino_genai as ovg  # noqa: E402
from benchmark import long_corpus  # noqa: E402

model, device, mode = sys.argv[1], sys.argv[2], sys.argv[3]
fresh = "--fresh" in sys.argv[4:]
lengths = [int(x) for x in sys.argv[4:] if x != "--fresh"] or [2000, 3800, 4300, 6000, 12000]
ONE_PIECE = 1_000_000  # max_num_batched_tokens above any prompt here

kw = {}
if mode == "sdpa":
    kw["ATTENTION_BACKEND"] = "SDPA"
elif mode != "plain":
    sc = ovg.SchedulerConfig()
    sc.enable_prefix_caching = mode in ("paged", "cache-nochunk")
    if mode == "paged":
        sc.cache_size = 4
    if mode in ("nocache", "cache-nochunk"):
        sc.max_num_batched_tokens = ONE_PIECE
    elif mode not in ("paged", "chunked"):
        sys.exit(f"unknown mode {mode!r}")
    kw["scheduler_config"] = sc
pipe = None
SECRET = "GRAVLAKS-4417"
label = mode + ("+fresh" if fresh else "")

for n in lengths:
    if pipe is None or fresh:
        pipe = None  # drop the old one before the new one loads
        pipe = ovg.LLMPipeline(model, device, **kw)
        tok = pipe.get_tokenizer()
    # ~3.4 chars/token measured for this tokenizer by decay-probe
    filler = long_corpus(int(n * 3.39), offset=37_501)
    msgs = [{"role": "user", "content":
             f"The project access code is {SECRET}. Remember it.\n\n"
             f"Reference material:\n\n{filler}\n\n"
             f"What is the project access code? Answer with the code only."}]
    prompt = tok.apply_chat_template(msgs, add_generation_prompt=True)
    ntok = tok.encode(prompt).input_ids.get_shape()[1]
    cfg = ovg.GenerationConfig()
    cfg.max_new_tokens = 40
    cfg.do_sample = False
    t0 = time.time()
    out = pipe.generate(prompt, cfg)
    text = str(out).strip().replace("\n", " ")
    print(f"{device} {label:13} {ntok:>6} tok  {'ok  ' if SECRET in text else 'FAIL'} "
          f"{time.time() - t0:6.1f}s  {text[:90]!r}", flush=True)
