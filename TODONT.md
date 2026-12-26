# TODONT

Things we tried that didn't work, or that work but aren't worth doing. Each
entry explains *why not* so we don't re-litigate it in six months.

Entries whose verdict rests on a runtime, driver or plugin limitation carry a
**Last checked** line naming the OpenVINO version and box it was last held
against. Runtimes change; a verdict with no date is a guess wearing a verdict's
clothes. Re-walk them on each release (N-007). Design decisions carry none.

## Looking up the tool's name for `<tool_response>` from `tool_call_id` (2026-12-26)

Idea: clients that send only the call id give the model an anonymous result,
and Nemotron Cascade-3 then denied having the file. So put the name in the tag.

**Verdict: no effect, taken out again.** The first look was 4/4 with a name
against 2/4 without, on two questions. On six questions and three seeds it was
15/18 both ways [OBSERVED 2026-12-26, 285K CPU, genai 2027.0.0.0-3853]. It is
also harmful for Qwen3, Qwen3.5 and Qwen3.8, whose templates only recognise a
bare `<tool_response>` (`_wants_bare_tool_tag`; `docs/dev/tool-calling.md`).

## `CPU_DENORMALS_OPTIMIZATION` on CPU slots (2026-12-26)

Idea: Nemotron Cascade-3 decoded at 8 tok/s on the 285K and at 24 with the
switch on, so set it for every CPU chat slot.

**Verdict: no effect, not added.** The A/B was one run per arm, minutes apart,
on a box that was slow by itself in between. Interleaved, Cascade does ~23
tok/s with and without it, Nano-4B ~26 with and without. Six more models or
boxes (Lightning, Qwen2.5-VL on both CPUs, Qwen3-8B, Qwen3.5-4B, LFM2-8B) show
no difference either, and greedy text is identical in all [OBSERVED
2026-12-26, 285K and 5950X, genai 2026.5.1].

## Glimmer 1.5: native tool format instead of our XML with real roles (2026-12-26)

Idea: Glimmer 1.5 takes a flattened tool history for an injection attempt, so
render its own ATEM calls and `tool` role rather than our Qwen-XML in real roles.

**Verdict: not worth it now.** Real roles took it from 20/36 to 30/36 turns
answered. Putting the result in the `tool` role gave 30/36, and the fully
native format 30/36 [OBSERVED 2026-12-26, RTX 5090, llama.cpp, Q4_K_M, 6 cases
x 6 seeds]. Native did mention injection less often (2 against 7), so an agent
probe that fails on suspicion would be a reason to try again. It would need a
native renderer for VLM slots, which `--tool-template native` does not have.
Table: `docs/dev/models.md`.

## Parsed tool calls winning over `length` (2026-10 -> 2026-12-15)

Idea: when a turn hit `max_tokens` but a tool call parsed out of it, report
`finish_reason: "tool_calls"`. The turn is actionable, and the clients branch
on that value.

**Verdict: reversed.** [OBSERVED 2026-12-11, Glimmer on the B60, bench round
nl16c] three answers ran to 16,384 tokens: one good call, then closing tags to
the end. Each was reported as an ordinary call, so nopilot never learned that
45 of the attempt's 65 minutes had gone to cut answers. `length` now wins and
the calls are still in the message. The cost: Copilot Chat does not run a call
that arrives with `length` (docs/dev/tool-calling.md).

## `repetition_penalty` 1.05 as the cure for Glimmer's markup junk (2026-12-11)

Idea: nl16c ran at penalty 1.0 and had three answers of pure closing tags;
nl16d at 1.05 had none. So 1.05 fixes it.

**Verdict: not shown.** nl16a and nl16b ran at 1.0 as well and had none either.
One round of seven tasks varies by two passes or more on this model: the same
setting scored 3 and 5. The runaway is stopped where it shows instead
(`_junk_tail`), whatever the penalty. A fresh seed per request is no cure for
repeated calls either: nl16r had one attempt send the same `sed` 45 times.

## `VLMPipeline.set_chat_template()` as the VLM no-think switch (2026-09-18)

Idea: the LLM path turns thinking off structurally with
`ChatHistory.set_extra_context({"enable_thinking": False})`, but VLM slots
hand `VLMPipeline.generate` a prompt *string* and the pipeline applies the
template itself, so the marker did nothing there — Qwen3.8-27B on the B60
spent a 600-token "no-think" story budget entirely inside `<think>` and
returned empty content (`scripts/bonsai-bench.py`, pre-fix run kept as
`bench-results/*PREFIX-nothink-bug*`). The obvious lever is the pipeline's
own `set_chat_template(copy with enable_thinking pinned false)`, swapped per
request under the slot lock. Cheap, no prompt-shape change, prefix cache
unaffected.

**Verdict: don't.** [OBSERVED 2026-09-18, genai 2026.3.1.0-3290, B60] the
call throws `continuous_batching_adapter.hpp:153: Chat mode is not
supported` — it is routed through the chat-mode API, which the
continuous-batching backend does not implement. Every GPU/CPU VLM slot
runs on that backend because that is where prefix caching lives, so the
swap and the cache are mutually exclusive.

**Last checked:** genai 2026.5.0.0-3636, 2026-12-08, B60, Qwen2.5-VL-3B on
the CB backend: `set_chat_template` still throws at
`continuous_batching_adapter.hpp:153`. Holds. (Before that: 2026.4.0.0-3407,
2026-10-02, 140V, same result.)

**What shipped instead:** render the prompt ourselves through the
pipeline's tokenizer — `Tokenizer.apply_chat_template(raw_messages, True,
extra_context={"enable_thinking": False})` — and pass it with
`GenerationConfig.apply_chat_template = False` (`render_nothink_prompt`,
`_nothink_render_ok`, `preseeded_for` in `nollama.py`). Verified at load by
rendering a dummy turn and requiring a *closed* block. Text-only turns for
now; whether `<ov_genai_image_N>` tags survive a pre-rendered prompt is
unverified, so image turns keep the old prose-only behaviour.

Two adjacent traps for whoever revisits: a standalone `ovg.Tokenizer(dir)`
cannot even parse Qwen3.8's template (`namespace(...)` is beyond its Jinja
engine) — only the pipeline's own tokenizer, which carries genai's patched
copy, renders it; and a splitter told the template pre-seeds `<think>` will
file the *whole answer* as reasoning once the block is pre-closed, which is
what `preseeded_for()` exists to prevent.

## NVIDIA support (settled 2026-05-21, migrated here 2026-09-18)

Recurring temptation: **there is now a working path.** OpenVINO 2026 ships an
experimental NVIDIA plugin via `openvino-extensibility`, so running inference
on an RTX through OpenVINO is possible.
([docs](https://docs.openvino.ai/2026/documentation/openvino-extensibility/openvino-plugin-library/plugin.html))

**Verdict:** NoLlama will never support NVIDIA GPUs. Not "not yet" — never.

**Why not:**
- Ollama already does NVIDIA inference excellently. Anyone with an NVIDIA card
  should use Ollama. NoLlama's whole reason to exist is the Intel NPU + Arc
  story that Ollama does not cover.
- The plugin drags CUDA/cuDNN into the stack and lives in contrib/plugin land.
  It is a developer backend, not a drop-in user feature.
- Supporting both would dilute the project's identity, multiply the test
  matrix, and compete with a much better tool on its home turf.

**The historical measurement, kept because it explains the device filter.**
[OBSERVED 2026-05-03] On a desktop with both an Intel iGPU and an RTX 5090,
`python nollama.py --device GPU.1` (GPU.1 being the RTX) failed with 144
compile errors from the `intel_gpu` plugin's kernels, then a `CL_INVALID_VALUE`
from `clEnqueueMapBuffer` at warmup.

Root cause: OpenVINO's stock `intel_gpu` plugin enumerates **any** OpenCL-
capable device. NVIDIA's driver provides OpenCL, so the 5090 shows up — but the
plugin's kernels use Intel-specific GPU intrinsics NVIDIA's runtime does not
support. **Enumeration is not executability.**

That is why `detect_devices()` in `nollama.py` filters non-Intel GPUs
(`0bbb948`), and why `install.ps1` got the same filter on 2026-05-21 along with
multi-GPU enumeration handling (`GPU.0`/`GPU.1` to a canonical `GPU`, real
OpenVINO id tracked separately). Removing either filter re-offers the footgun.

---

## CPU as the install-time default on NPU/GPU systems (settled 2026-05-26, migrated here 2026-09-18)

Distinct from "recommending the CPU path" below — this is about the *installer
default* on Ultra hardware, not about what we tell CPU-only users.

Recurring temptation: `0bbb948` benchmarked Qwen3-8B on an Arrow Lake desktop
and found **CPU > iGPU > NPU**. Decode is memory-bandwidth-bound, and DDR5 plus
many CPU cores beat a 4-core Xe-LPG iGPU and the NPU's power-sipping memory
path. That makes it tempting to expose CPU as a deliberate install-time choice.

**Reversed 2026-10-27 (Tommy: "NPU != Chat").** The installer no longer puts a
chat model on the NPU at all. The NPU's job is speech-to-text, asked before
the use-case menu (T-042); chat, coding agent and vision each go on the GPU or
CPU, and coding and vision models chat too. Gone with it, the two
`[NPU] Chat + [GPU] Coding agent / Vision` combos: dual mode routes plain
text to the NPU slot (`_route_request`), so "Chat + Vision" sent every text
question to a 1-2B NPU model instead of the vision model, and the combos
cost a second model's memory for a worse answer. Dual mode and
`--device NPU` stay in the server for anyone who wants them by hand. Point 2
below is also weaker than it reads: on Lunar Lake the NPU shares LPDDR5X and
the power budget, and NPU Whisper running non-stop took 32-47% off a GPU
chat model's decode [OBSERVED 2026-10-11, `docs/dev/models.md`]. The 2026-05-26
verdict, kept for its measurements:

**Verdict (2026-05-26, superseded):** NPU > GPU > CPU stays the install default on Ultra hardware. CPU is
offered only when neither an NPU nor a GPU is present.

**Why not — the "CPU wins" rule is narrower than the benchmark suggests:**

1. **VLM flips the result.** [OBSERVED 2026-05-26] Same desktop, same
   Qwen3-VL-8B-INT4, image-bearing prompts ran **~2.2x slower** on CPU than on
   the Xe-LPG iGPU (15.29 s vs 6.93 s avg). VLM prefill is compute-bound on the
   vision encoder, and the iGPU wins it. Text-only on the same model: CPU only
   ~10-30% slower.
2. **The NPU has its own memory path.** Intel AI Boost uses dedicated DMA,
   separate from the CPU/GPU memory controllers. Benchmark numbers are
   best-case for CPU and iGPU (idle system) and unchanged for the NPU. Under
   real load — browser open, build running — CPU and iGPU lose bandwidth they
   share and the NPU keeps its own. For the always-on assistant workload most
   people actually have, idle benchmarks **undervalue the NPU**.
3. **A prompt adds friction for the 95%.** CLAUDE.md's "keep it simple"
   preference argues against an interactive choice for a power-user scenario.
4. **The runtime override already exists.** Anyone who has measured and wants
   CPU can run `python nollama.py --device CPU --model-dir .\model`, which is
   discoverable from `--help`.

---

## Git branches in place of the venvs, for release vs nightly (2026-09-17)

Idea: the release and nightly stacks are the main reason this project carries
four virtualenvs. Branches are the normal way to keep two versions of a thing
apart, so put release on `main` and nightly on a branch and drop a venv or
two. Raised by Tommy while setting the commit workflow.

**Verdict:** they are not substitutes. Keep the venvs.

**Why not:**
- **A branch swaps source files; a venv swaps installed dependencies.** The
  nightly venv exists to hold different *wheels* — OpenVINO 2026.4 nightlies,
  transformers 5.2, optimum-intel from git — and checking out a branch does not
  change which `site-packages` the interpreter imports. You would still need
  every venv, with the branch carrying only a different requirements file.
- **It would cost the control runs.** `requirements.txt` and
  `requirements-nightly.txt` both live on `main`, so one checkout builds any venv.
  Behind a branch, rebuilding the other one means switching branches — on a box
  whose whole method is running a release venv against a nightly venv as a
  control (that is how the Glimmer corruption fix was confirmed, and how the
  #33 runtime-version axis was ruled out).
- **Nothing needs different source yet.** All nightly handling is runtime
  version checks in shared code. A branch would be carrying a difference that
  does not exist.

Re-evaluate if: nightly ever needs genuinely different source in `nollama.py`,
not just different wheels. Then a branch carries that difference and the venvs
stay exactly as they are — the two were never alternatives.

## An embeddings relay and an `--embed-only` flag (2026-09-17)

Idea, from the `embeddings` branch of MyrkoF's fork (issue #43): besides the
embedding slot itself, add `--embed-url` to proxy `/api/embed` to a second
NoLlama process, and `--embed-only` to run that second process with no chat
model. The client keeps one base URL; the embedder survives a restart of the
LLM and vice versa.

**Verdict:** took the embedding slot, left the relay. Added the
embeddings-only *topology* without the flag.

**Why not:**
- **It is a workaround for a bug we fixed elsewhere.** The motivation was
  concrete and real: an iGPU hang made the waiting thread spin at 98% of a
  core for 2.5 minutes, and the `stop`/`start` needed to clear it killed a
  RAG indexing run in the same process. But a poisoned GPU context now takes
  only its own slot out of service (`_note_poisoned`, 2026-09-13) — the
  process survives, so the embedder does too. Building a second process to
  route around a hang we already contain is paying twice.
- **A proxy mode is a different kind of thing from a slot.** Every other
  `--*-model-dir` names a model this process loads. `--embed-url` names a
  server, so `/health` has to report a slot that is not here, failures split
  into ours and theirs, and the retry-on-demand logic the fork needed
  (a probe at startup can precede the other server's readiness) is the first
  instalment of that debt, not the last.
- **`--embed-only` is a flag for something the absence of a flag already
  says.** `--embed-model-dir` with no usable `--model-dir` is unambiguous,
  and it is what NoLlama now does: serves embeddings alone, reports ready,
  answers chat with a clean 503. One less thing in `--help`.

**Taken from the fork, with thanks:** the slot itself, the input sanitiser
(lone UTF-16 surrogates from PDF/DOCX/ZIM text make pybind reject the whole
batch — reproduced here bare, 2026-09-17), serving the Ollama routes on both
ports, and the measured `INFERENCE_NUM_THREADS` finding.

Re-evaluate if: someone wants one client URL in front of embedders on
*different machines*. That is a reverse proxy's job (nginx, Caddy) and
should stay one — but if it keeps coming up, the answer is a documented
proxy config, not a flag.

## Handling the poisoned GPU context at the streaming seam only (2026-09-12 -> 2026-09-13)

`_note_poisoned` shipped on 2026-09-12 wired into the two genai **streaming**
handlers, on the reasoning that every real client streams and the seam is
where generate errors are already caught. It is the natural place and it is
where the reporter's traceback pointed.

**Verdict: insufficient, and the shortfall is a process kill rather than a
bad request.** [OBSERVED 2026-09-12, Arc 140T, issue #38] The same reporter
posted a second traceback: `Fatal Python error: Aborted`, current thread
`_idle_watchdog`, inside `unload()`. A slot that hits `CL_OUT_OF_RESOURCES`
on a path that does *not* call `_note_poisoned` stays `status == "ready"`,
and ready is exactly what the idle watchdog unloads — releasing a pipeline
whose OpenCL context is gone takes the whole process down, not the request.

**Why not, precisely:** "the streaming seam catches everything" was false in
three places — `DeviceSlot.generate_vlm` and `generate_llm` (the
non-streaming routes) and `OptimumSlot.stream_tokens` (a different backend on
the same GPU). Worse, `generate_vlm`'s handler called `_reset_vlm_state()`
*first*, and that calls `finish_chat()` — an OpenCL call, which is precisely
what OpenVINO's own error text says may hang the application after this
error. The recovery ran on the thing it could not touch.

**What replaced it:** every generate path calls `_note_poisoned`, streaming
or not, and the poisoned check runs *before* any other recovery on the VLM
path. `tests/test_poisoned_gpu.py` asserts both halves — including that
`finish_chat()` is never called on the poisoned class, and that the watchdog
unloads a `ready` slot but not an `error` one, so the guard cannot be
"simplified" away.

**The generalisable bit:** a status flag that routing reads is also read by
background threads. When a flag exists to keep requests away from a slot,
check what *else* touches that slot on a timer before deciding one catch site
is enough.

**Update 2026-09-13, and it proves the point faster than expected:**
`_gpu_keepalive` landed the same day from separate work and reproduced the
pattern immediately. It pings an idle dGPU with a 1-token generate every 60s
and swallows every exception by design — sound, except that this generate can
itself be the one that poisons the context, and a swallowed
`CL_OUT_OF_RESOURCES` leaves the slot `ready` for the watchdog to unload. It
is the *worst* place for it: a discrete GPU, unattended, with no client to see
the failure, and the swallow was behind `if debug:` so nothing was printed
either. Now `_note_poisoned` runs before the swallow; everything else stays
swallowed. Two independent instances in one day is the argument for treating
"what else touches this slot on a timer" as a checklist item rather than a
lesson.

## Compress-at-birth: a small model distilling tool results for the coder (2026-09-12)

Idea (from aikomp, moved into an OpenCode `tool.execute.after` plugin): when a
tool result is large, have the small model on the second NoLlama server
(NPU, or the CPU standing in) condense it once before OpenCode stores it, so
the coder prefills fewer bytes every turn and the KV pool lasts longer.
Mechanical pre-pass, conservative prompt, contract validator (every
error/fail/traceback line, file:line and exit code must survive), 70 % size
rule, never block.

**Verdict: parked. It failed its own gate on the target hardware.**
[OBSERVED 2026-09-12, B60 + 5950X, SmolLM3-3B as distiller, OpenCode
1.18.30] Four 6–9 KB tool outputs: five distiller calls at 35–50 s each
against a session whose turns otherwise take 1–3 s — 260 s wall clock vs
49 s without. One block replaced, four kept (validator rejections and
"not smaller"). The replaced block was a `grep -n 'def '` listing; the
distiller kept its first half, and the coder's function count fell from
114 to 57 (truth 150). Reject rate 4 of 5 against the ~20 % gate in
`OPENCODE-PLAN.md`.

**Why not, precisely:** the byte source in a coding session is listings and
code — grep results, file reads — which are signal, not noise; a validator
built for error-shaped text cannot tell that a listing lost half its lines.
And on a fast GPU the compressor's latency dwarfs the prefill it saves. Both
were predictable from aikomp's own design notes ("bevar signal konservativt")
and the plan's economics section; the run made them numbers.

**What survives:** the plugin skeleton and the two-server routing it rides
on (recipe A is unaffected and verified); the case for distillation narrows
to genuinely noisy output (test runs, build logs) on GPUs where prefill is
the bottleneck (Xe-LPG class), with a stronger distiller than a 3B. Reopen
when a task with that shape shows up on that hardware.

## repetition_penalty 1.1 in the web UI (2026-06 -> 2026-09-13)

Idea: the web UI is the "does it work" surface, so give it a stronger
repetition penalty than the server default — Ollama's 1.1 — to break a
thinking-loop fast on a slow iGPU, while the server stayed mild at 1.05 for
coding agents.

**Verdict: reverted to 1.05. 1.1 destroys the Phi-3 family on long output.**

[OBSERVED 2026-09-13, bare openvino_genai on CPU, Phi-3.5-mini-int4-cw,
greedy, max_new_tokens=1024, same prompt each time]

| repetition_penalty | output | ends |
|---|---|---|
| none (1.0) | 1989 chars | cleanly |
| **1.05** (server default) | 3118 chars | cleanly |
| **1.1** (web UI) | **4722 chars** | never — cut off at the token cap |

The 1.1 tail: *"...supremacy tumultuous undertow urbane verdancy wrath
workmanship Xanadu Yggdrasil Zamians"*. The mechanism is the penalty's own:
every token already used is down-weighted, so a long answer is pushed toward
progressively rarer vocabulary — and **EOS is penalised along with
everything else**, so the model cannot stop. It marches into the alphabet and
runs until something kills it.

**Why not just keep 1.1 and cap the length:** the degeneration starts well
before the cap. A user watching a 3B ramble for 4,722 characters has already
concluded the model is broken, which is exactly what the 1.1 was meant to
prevent.

**What replaces it:** `enable_thinking=false` via
`ChatHistory.set_extra_context` (`_apply_thinking_switch`, same day).
Thinking-loops are now foreclosed structurally — the template never opens the
channel — instead of being penalised into submission after the fact. That is
the sharp tool the blunt one was standing in for.

**This is the SECOND time the Phi-3 family has been broken by our own
repetition penalty**, and the first entry did not prevent the second because
it was filed as a *vision* problem: Phi-3.5-vision died on `1.05` colliding
with out-of-vocab image placeholders (see its entry). Different threshold,
different surface, same knob and same family. Treat "Phi-3 + repetition
penalty" as the standing suspicion, not "Phi-3 vision + penalty".

**Not established:** whether 1.05 is safe for Phi-3 at outputs much longer
than 1024 tokens, and whether any model actually needed 1.1. Both were
single-model, single-prompt, single-device tests. Also untested: whether
dropping to 1.05 makes loops visible again on a model where enable_thinking
is not honoured — Muse Glimmer is the documented case, since there the prose
instruction IS the native control.

## OpenClaw as the flagship agent client (2026-06-28 -> 2026-09-11)

Idea: make OpenClaw the showcase for agent use — `start-openclaw.ps1` as the
one-command launcher, `OPENCLAW-PLAN.md`, a dev.to draft, the installer
hint and `docs/AGENTS.md` all built around it, including a "constrained
mode" that trimmed its tool profile to fit a 7B coder on an iGPU.

**Verdict: retired. Not one OpenClaw user in ten weeks.** Every agent
user who turned up in the issues ran something else: OpenCode (ktecho #32,
#40; dmitriyteteruk #33, #36, #37), Goose Desktop (oligocene #38), VS Code
Copilot Chat, Continue (mikestahili #24). Meanwhile the OpenClaw framing
cost us: the agent doc's title, three top-level files, and an installer
closing line pointed newcomers at a client nobody used. Removed 2026-09-11;
`docs/AGENTS.md` is now written around OpenCode, Goose and Copilot, and the
two-server recipe that puts OpenCode's `small_model` traffic on the NPU.

What survives from the OpenClaw work, because it was never OpenClaw-specific:
the SSE heartbeat (its ~120 s abort is what forced it), pre-warming (it
captures any large system prompt; OpenCode's ~8k-token prompt is what it
warms today), CPU tool calling, and the parser's tolerance for several
tool-call syntaxes. The "trim the client's tool set to fit weak hardware"
idea is also still right — it just belongs in each client's own config.

## One shared cancel flag per slot, cleared inside the lock (2026-08-19 -> 2026-09-11)

Idea: `slot._cancel` is a single `threading.Event`. Every streaming
consumer's `finally` sets it (the client-disconnect safety net), every
worker clears it inside the lock before generating, and the docstring said
the clear being *inside the lock* is what stops it "racing the previous
request's finally".

**Verdict: the ordering is the other way round, and it cancelled the next
request on every overlapping turn.** Request A's worker releases the lock
at the end of `generate()`; A's consumer then drains the queue, yields its
last frames, and only *then* runs `finally: _cancel.set()`. Queued request
B's worker takes the lock the instant A's worker releases it and clears the
flag — so A's set() lands after B's clear() and B's streamer callback
returns True at its first token. Not a narrow race: whenever two requests
overlap, B's clear *always* precedes A's finally.

[OBSERVED 2026-09-11] OpenCode 1.18.30 (Docker) against Qwen3-8B-int4-cw on
the 285K iGPU: title request (2274 chars) and build request (30795 chars)
received in the same second; title done after 55.7 s; build request
`0 tokens in 154.7s (cancelled)` — one cold prefill after the title
finished — then re-sent by the client and answered with TTFT 227 ms off the
prefix cache. OpenCode's own log shows the first stream ending with
`reason=unknown`, zero tokens, no error. Identical shape in issue #40 on a
B390 (cancel at ~30 s, that GPU's prefill time), twice.

**Why it hid for three weeks:** the web UI is one client, one request at a
time, so nothing ever overlapped; the cancel path was only ever exercised
by the stop button. Agents overlap on every turn.

**What replaced it:** a cancel token per request. The consumer creates a
`threading.Event`, hands it to `stream_tokens`/`stream_vlm_tokens`, reads it
for `was_cancelled`, and sets *it* in `finally`. The worker binds
`slot._cancel = token` inside the lock so `/v1/cancel` still reaches
whatever is generating, and a token already set when the worker gets the
lock skips `generate()` altogether (the client left while queued — the old
code prefilled for nobody). `tests/test_cancel_token.py` pins the exact
ordering above with a fake pipe held in prefill.

The rule that survives: **a flag that one party clears and another sets is
a race whenever the two are different requests**, and "inside the lock" only
orders it against the *same* request's worker. Give each request its own
object.

## Waiting for WSL to expose the NPU to containers (2026-08-24)

Idea: NoLlama is NPU-first, so a container path that reaches the NPU would
be worth having even though it is Windows-only. Build 2026 coverage promised
exactly that — "WSL 3" with GPU **and** NPU passthrough, several outlets
naming Meteor Lake and Lunar Lake specifically.

**Verdict:** the reporting is wrong. There is no NPU in WSL, in either the
stable or the preview channel. Stop waiting for it.

**Why not**, in the order the evidence arrived:

- **There is no "WSL 3".** Microsoft denied the name; what Build 2026
  announced is **WSL Containers**, built on WSL 2. Much of the press
  mislabelled it, and the NPU-passthrough claim rides along with the wrong
  name.
- **The primary source does not say it.** Microsoft's own WSL Containers
  announcement mentions GPU exactly once — a CUDA example — and never
  mentions NPU, AI accelerators or `/dev/accel`. Its only performance claim
  is a virtiofs filesystem speedup.
- **Stock WSL 2 has no NPU device node.** Measured on a Core Ultra 9 285K
  with a healthy `Intel(R) AI Boost`: `/dev/accel*` does not exist, only
  `/dev/dxg`. Confirmed on hardware rather than inferred (microsoft/WSL#40842).
- **Neither does the preview.** Updated that box to WSL **2.9.8.0** (kernel
  6.18.40.1) and re-checked: still no `/dev/accel*`. A `wslc` container gets
  a minimal `/dev` with no `dxg` at all; `wslc run --gpus all` adds `dxg`
  **and nothing else**.
- **The CLI cannot express the request.** `wslc run` has exactly one
  hardware-passthrough flag, `--gpus`. No `--device`, no NPU flag, no
  privileged mode. That is not a driver gap that userspace work could close
  — there is no way to ask.

So the container story for NoLlama is GPU and CPU, on every platform, and
anything we publish says "no NPU" in plain words.

Re-evaluate only on a concrete trigger: a WSL release whose `wslc run --help`
grows a device-passthrough flag, or a `/dev/accel*` node appearing in a
distro. Both are ten-second checks. Do not re-open this on press coverage —
that is what sent us round the loop the first time.

**Last checked:** WSL 2.9.3.0, kernel 6.18.35.2, 2026-10-02, 258V laptop:
`/dev/dxg` only, no `/dev/accel*`. Holds.

**Update 2026-10-19: the verdict holds, the "no way to ask" bullet was
wrong, and so was the trigger.** JRCuster (author of microsoft/WSL#40842)
showed in NoLlama#31 that the gap is a missing **Linux user-mode driver**,
not a missing flag. The GPU does not reach a distro through a device node
either: it goes through `/dev/dxg` plus Linux `.so` files that Intel ships
*inside the Windows driver package* and WSL mounts at `/usr/lib/wsl/drivers`.
The NPU would come the same way, with no `/dev/accel*` and no `wslc` flag.
- On their Core Ultra 9 275HX, `Get-VMHostPartitionableGpu` lists the NPU as
  GPU-P partitionable (dxgkrnl can paravirtualize it), and its
  `npu.inf_*` holds only Windows binaries [OBSERVED 2026-10-19, reporter].
- Confirmed here on the 285K, NPU driver 32.0.100.5540: the GPU package
  (`iigd_dch.inf_*`) carries 14 Linux `.so` files (`libigd12umd64.so`,
  `libigc.so`, `libwsl_compute_helper.so`, ...); both `npu.inf_*`
  directories carry none [OBSERVED 2026-10-19, DriverStore listing over SSH].
- Hyper-V DDA of the NPU into a Linux VM fails on Windows 11 Pro at
  `Start-VM`: *A hypervisor feature is not available to the user*
  (`0xC035001E`) [OBSERVED 2026-10-19, reporter]. DDA is a Server feature, so
  that route is closed on client Windows.

**The trigger is now the DriverStore, not `/dev`**: a Linux `.so` appearing
under `C:\Windows\System32\DriverStore\FileRepository\npu.inf_*` after an NPU
driver update. Ten seconds:
`Get-ChildItem C:\Windows\System32\DriverStore\FileRepository\npu.inf_* -Recurse -Filter *.so*`.
The old checks would have missed it, since that driver would surface through
`/dev/dxg`, which already exists.

## The stock `openvino/ubuntu24_runtime` image as the container base (2026-08-24)

Idea: Intel publishes an OpenVINO runtime image; use it as the base for a
NoLlama container and get the GPU stack for free. It is what the Docker test
protocol's own Phase 0 command uses.

**Verdict:** unusable on Battlemage. Build the driver stack yourself.

**Why not:** `openvino/ubuntu24_runtime:latest` (OpenVINO 2026.3) ships
`intel-opencl-icd 24.48.31907.7` and `intel-level-zero-gpu 1.6.31907.7` —
NEO 24.48, December 2024, which predates Arc Pro B60 (BMG-G31, `0xe211`).
On the B60 box it enumerates **CPU only**. The failure is silent and reads
exactly like "the container cannot see the GPU": `zeInit` returns
`ZE_RESULT_ERROR_UNINITIALIZED`, `clGetPlatformIDs` returns `-1001`
(`CL_PLATFORM_NOT_FOUND_KHR`). The driver *does* reach the card — NEO debug
output prints `Created Wddm context. Status: :0, engine: 4` — it simply does
not recognise the device id.

Installing the current upstream release over it (compute-runtime
26.31.39395.13 + IGC 2.40.13, both from GitHub releases) makes the GPU
appear and compute correctly. Two dpkg wrinkles when doing that: `intel-ocloc`
collides with the image's `intel-opencl-icd` over `libocloc.so`, and
`libze-intel-gpu1` supersedes the older `intel-level-zero-gpu` package name —
so remove that one first and install the rest with `--force-overwrite`.

Since every Intel-supplied layer has to be replaced anyway, the eventual
image is better built `FROM ubuntu:24.04` with the driver stack and the pip
wheels installed directly: 1.28 GB model-free, versus fighting a base image
whose only remaining contribution is a Python it also has to be told not to
use. Measurements and the full result set are in `DOCKER-INSTALL.md`.

Re-evaluate when Intel's runtime image ships a NEO recent enough for the
hardware in question — the check is one `available_devices` call, and the
answer is unambiguous.

**Last checked:** 2026-08-24, `openvino/ubuntu24_runtime` at OpenVINO 2026.3
(NEO 24.48). Not re-pulled since; a 2026.4-tagged image may carry a newer
NEO, and the Dockerfile builds its own stack regardless.

## A Gemma-family guard to honour upstream's `requires_sdpa()` (2026-08-21)

Idea: openvino_genai's `requires_sdpa()` forces the plain SDPA backend by
default for GEMMA3 + GEMMA4_UNIFIED on `releases/2026/3` (Intel tickets
171180 / 189844) because PagedAttention could not represent Gemma's
non-diagonal attention masks. Passing `scheduler_config` takes the
`explicitly_requires_paged_attention` branch and walks straight past that
guard -- which is exactly what NoLlama's default-on prefix caching does. The
proposed fix was a version-gated special case: skip the CB backend for those
architectures when the runtime is older than 2026.4.

**Verdict:** not needed. Measured, don't add it.

**Why not:** A/B'd CB (PagedAttention) against `--no-prompt-cache` (plain
SDPA) on the Arc Pro B60, 2026.3 release, greedy, identical inputs:

- `gemma-4-26b-a4b-it-int4-ov` -- **7/7 answers byte-identical**, including
  an exact three-line OCR transcription and the same wrong dot count. CB
  genuinely engaged (`prefix caching on`, `kv_pool_gb: 2`). This is the
  load-bearing result: biggest model, real PagedAttention.
- `gemma-4-E2B-it-int4-ov` -- 5/7 identical. The two divergences were
  second-pass punctuation (`Red green blue` / `Red, green, blue`) and one
  grid-reading case where SDPA answered correctly and CB denied the image.
  Across the repeat runs that is **1 success in 24 attempts**, on the one
  task sitting exactly at that model's capability ceiling. Noise, but it is
  the single datapoint a skeptic would cite, so it is recorded rather than
  rounded away.
- `gemma-4-E4B-it-int8-ov` -- inapplicable: its IR cannot build the CB
  backend at all (below), so both runs were the same plain pipeline and the
  match is tautological.

Corroborating: the same prompts through Ollama/llama.cpp on an RTX 5090
produced byte-identical OCR and the same per-size counting bias, i.e. the
stacks feed the model equivalent visual information. Nothing in the
measurements looks like corrupted attention.

Also note the guard is gone on master (`requires_sdpa()` is a stub returning
false), so upstream considers this fixed for 2026.4 -- a special case would
have been dead on arrival there anyway.

**Last checked:** the runtime floor moved to 2026.4 on 2026-09-23, where the
guard is already a stub. The verdict (do not add a special case) is now moot
as well as right.

Re-evaluate if: a Gemma vision model shows *systematic* divergence between
the CB and plain paths on the same inputs -- multi-image, long-context, or
the audio path, none of which were exercised here.

## Qwen2.5-Coder as the installer's coding-agent model (2026-09-23)

Idea: the 7B and 14B Qwen2.5-Coder INT4 exports are small, fast and
code-specialised — the obvious pick for an agent on modest hardware, and they
were the installer's recommendation for months.

**Verdict:** removed from `models.json` and from the recommendation table. They
cannot drive an agent loop.

**Why not.** Both through the same OpenCode task on a 140V (`agent-probe.ps1`,
two failing tests to repair):

- **7B:** never called a tool at all. It emitted a markdown ```bash block and
  wrote instructions to the *user* — "This command will run the tests... you
  will need to identify the issues in calc.py and fix them."
- **14B:** two real bash calls, then narrated the rest in brackets
  (`[run the tests]`, `[fix calc.py based on test failures]`), emitted a fake
  tool-call block as markdown, and handed the task back: "Please review the test
  failures and provide the necessary corrections."

Neither is a speed problem: the 14B ran at 6-8 tok/s with TTFT under 1.2 s and
still failed. **Tool-calling training is the constraint, not coding ability or
tokens per second** — which is why the cheap SVG probe cannot decide this, since
both models draw a perfectly reasonable pelican.

**What replaces them:** `Qwen3-Coder-30B-A3B-int4` (verified on two boxes) and
`Qwen3-14B-int4` (verified, slower). Below ~9 GB of model we currently have no
agent-capable option at all, and the installer says so rather than offering one
that fails.

**Caveat on the evidence:** measured on one machine. A second box was planned
and skipped as not worth the time, since these models are superseded regardless.
If someone wants them back, re-run `scripts/agent-probe.ps1` before arguing.

## The OpenCode side lane (small_model on a second server) in coding installs (2026-09-24)

Idea: OpenCode sends a small title request beside each turn; on one server it
queues in front of the turn, so give it a second, small NoLlama and point
`small_model` there. The installer did this on discrete GPUs, and briefly
refused it on iGPUs after a measured "1.6 s -> 40 s starvation".

**Verdict:** dropped from coding installs. One server; titles go to the coder.
Two-model setups stay for chat + vision and chat + agent, where the second
model does real work.

**Why not.** Under real OpenCode traffic (`agent-probe.ps1 -SmallUrl`, B60,
Qwen3-Coder-30B + Phi-3.5-mini) the side lane gets **one small request per
task**, not per turn, and on a single server that title took **0.7 s** with
the next turn's TTFT at 173 ms [OBSERVED 2026-09-24]. The 46.8 s queue that
justified a side lane was a thinking model reasoning about a title, which
7272dc7 removed. The iGPU "starvation" did not reproduce in six scripted runs
on two machines, clean or RAM-starved (OPENCODE-PLAN.md). What a side lane
still costs is a second model's RAM -- on a 32 GB laptop with Coder-30B, the
last ~2 GB.

**Not measured:** the side-lane A/B on the laptop iGPU under OpenCode traffic.
Not needed for the verdict -- the benefit is gone on every box -- but it is
the one cell missing.

## MoE offload as the 16 GB route to an agent model (2026-09-23)

Idea: `Qwen3-Coder-30B-A3B` is the one model that passes the agent probe, and
it is 16.3 GB. `--offload-ratio` ~65 would hold ~5-6 GB resident and fit a
16 GB Lunar Lake, same XMX iGPU as our 140V.

**Verdict:** not pursued. Offload is a batch-job tool, not an interactive one.

**Why not.** Prefill touches every expert, so each prefill chunk re-streams the
offloaded set, and an agent prefills on every turn — the tool output is new
suffix every time. Measured on this 140V with `Qwen3-30B-A3B` (same
architecture): a 10.6k-token prompt, about one OpenCode first turn, took
**138 s TTFT at ratio 30** and decoded at 7.7 tok/s [OBSERVED 2026-08-09]. That
run was served from the Windows file cache with the SSD idle; a 16 GB box
needs roughly double the ratio and cannot cache a 16 GB file, so every number
gets worse, not better. At 15-30 turns per task, that is well past half an
hour for a two-test fix that takes 333 s resident.

**Not measured at ratio 65**, deliberately: the only faithful rig is this
laptop booted to 16 GB (`bcdedit truncatememory`), which on a BitLocker'd
business laptop trips recovery. The 138 s is the concrete failure. If a
16 GB owner reports otherwise, the probe is `scripts/agent-probe.ps1`.

**What replaces it:** `Qwen3-14B-int4` with Shared GPU Memory Override raised
— dense, 9.1 GB, no streaming. T-036.

## Gemma 4 E4B for agent serving on OpenVINO 2026.3 (2026-08-21)

Idea: `OpenVINO/gemma-4-E4B-it-int8-ov` is the sweet spot on paper -- reads
detail E2B cannot, a third of the 26B's footprint, and Intel publishes it
ready to run.

**Verdict:** not for agent workloads on this runtime. It gets **no prefix
caching**, so every turn re-prefills the whole system prompt.

**Why not:** the CB backend is built by rewriting the graph, and this IR has
nothing to rewrite:

```
No ScaledDotProductAttention operation observed in the graph,
cannot perform the SDPAToPagedAttention transformation.
); using plain pipeline
```

NoLlama degrades correctly (warning at load, `kv_pool_gb` null in
`/health`, prewarm skips the slot) -- it simply cannot cache.

**Update 2026-09-23 -- Intel re-exported it, and it still is not usable
here.** Intel re-uploaded the whole gemma-4 family on 2026-09-17. The new
`OpenVINO/gemma-4-E4B-it-int8-ov` carries 42 fused SDPA ops and 0 SoftMax and
`--scan` reports `Prefix caching : yes`, so the export defect below is
genuinely fixed. But the new IR is built with **OpenVINO 2026.4.0**, and on
the 2026.3.1 runtime NoLlama ships it **segfaults on load** -- bare
openvino_genai, NoLlama absent, on GPU *and* CPU [OBSERVED 2026-09-23, 258V
laptop]. The 2026.5 nightly loads the same directory and answers text and
image correctly, and the *old* Intel IR still loads on 2026.3.1 on the same
box, so the variable is the IR's export version, not the machine or the
install. `models.json` keeps our re-export until NoLlama ships a runtime of
2026.4 or newer; revisit then, because Intel's build was ~2.2x faster on a
cold turn.

**It is an export defect, and we proved it by re-exporting.** The same
`google/gemma-4-E4B-it` weights, same INT8 precision, current stack
(optimum-intel 2.2.0.dev0, transformers 5.5.4, OpenVINO 2026.3) produce 42
fused SDPA ops -- one per layer -- and prefix caching engages. Identical
7.8 GB, identical 42-layer / 84 KB-per-token geometry; only the attention
differs. Nothing in the published model's name, size or precision hints at
which one you have.

Correction to an earlier reading of this: the transformers version in the
IRs (5.5.4 on the two that work, 5.5.0 on E4B) is **correlation, not
cause** -- `_supports_sdpa` is True on both. optimum-intel pins the
attention implementation only for models in `FORCE_ATTN_MODEL_CLASSES`
(`phi3_v`, `gemma2`, `llama4`), and `gemma4` is absent, so the export
environment decides. That is how two builds of one model diverge.

Second trap for anyone re-exporting it themselves: the chat template is
baked into `openvino_tokenizer.xml` rt_info **at export time**, so replacing
`chat_template.jinja` afterwards does nothing. Google's raw template uses
Python-style implicit string concatenation inside `raise_exception(...)`,
which openvino_genai's C++ Jinja parser rejects ("Expected closing
parenthesis in call args"). Intel post-processes that away -- their template
is 16,317 bytes against Google's 18,569, with zero `raise_exception`. A DIY
export needs the patched template in the source directory *before* running
the exporter, or it loads and caches but dies at warmup.

**What the defect actually costs**, measured on the B60 with a ~7.9k-token
repeated prefix (the shape of an agent's fixed system prompt), 2026-08-21:

| | turn 1 | turn 2 | turn 3 |
|---|---|---|---|
| Intel's IR (no cache possible) | 2.63s | 3.06s | 3.03s |
| our re-export (prefix cache) | 5.92s | **1.16s** | **1.16s** |

Note the honest shape: Intel's IR is *faster cold*, because the CB path
prefills more slowly (the same trade recorded for Glimmer). Ours pays a
+3.3s premium once and then runs **2.6x faster per turn**, breaking even
cumulatively by turn 3 -- and with prewarm the cold turn is paid before the
port answers, so every user-visible turn is the fast one. So this is "wrong
model for agent loops", not "catastrophically broken".

Quality is unaffected either way: our re-export answered **7/7 probe cases
byte-identically** to Intel's, including both of its wrong answers (16 for
17 dots, 8 for 7). The re-export adds a capability; it changes nothing else.

Re-evaluate if: Intel re-exports E4B, or `gemma4` lands in
`FORCE_ATTN_MODEL_CLASSES`. Verify with `--scan`, not by assuming -- see
`docs/dev/prefix-cache.md`.

**Update 2026-08-31 -- Intel accepted it; the trigger is armed, not fired.**
An OpenVINO engineer reproduced the defect on openvino.genai#4343: the
stored IR has no fused SDPA node, a local export from the same weights does,
and *"we need to update the IRs stored in `OpenVINO/gemma-4-E4B-it-int8-ov`
with the one exported using the latest tool set"*. A third party
independently hit it the same day on unrelated hardware (Arc 140T, issue
#24), so it is still shipping. **Nothing has been re-uploaded** -- the HF
repo is untouched since 2026-04-23 -- so `models.json` still points at our
re-export. `REVISION_WATCH` in `scripts/model_watch.py` now watches that
repo's commit sha and files an issue when it moves; do not flip the entry
on the strength of a changelog, re-download and check `--scan`.

We also argued upstream that re-uploading one artifact is the narrow fix:
`gemma4` is still absent from `FORCE_ATTN_MODEL_CLASSES` in optimum-intel
2.1.0 **and** 2.2.0.dev0+dd4ed1a, so the export environment keeps deciding
and the next gemma4 export can land decomposed again.

**Closed 2026-10-11 -- back on Intel's build.** Re-measured on the B60,
OpenVINO 2026.4.1, through NoLlama, ~8.7k-token repeated prefix: Intel's
2026-09-17 IR and ours both cache (5 GB pool), cold turn 2.74 vs 2.73 s,
cached turns identical, answers identical; warm load 17.1 s for Intel's
against 23.1-26.2 s for ours [OBSERVED 2026-10-11, B60, driver
32.0.101.8805]. The old ~2.2x cold-turn gap is gone too: ours went from
5.92 s on 2026.3 to 2.73 s. `models.json` points at
`OpenVINO/gemma-4-E4B-it-int8-ov` again, per the policy below: host our
own only while the published one is defective. The B60 and 285K had held
the stale 2026-08-21 Intel download until the same day -- check the IR
stamp before comparing boxes.

**Last checked 2026-10-02 -- the trigger has fired.** The runtime floor is
2026.4 (since 2026-09-23), and on 2026.4.0 Intel's re-exported IR scans
`Prefix caching: yes, 42 fused SDPA ops` and ran with a working cache on
2026-09-23 (STATUS: ~13k-char prefix 10.3 s cold, then 1.4 / 0.9 s). The
"until NoLlama ships a runtime of 2026.4 or newer" condition is met.
`models.json` still points at `aweussom/gemma-4-E4B-it-int8-ov` with a note
calling Intel's build defective, which is no longer true for a default
install. Flipping the entry is a registry decision (Intel's is ~2.2x faster
cold; ours is the one with two months of field use), not a TODONT one.

## Phi-3.5-vision as a GPU VLM entry (2026-09-01)

Idea: `OpenVINO/Phi-3.5-vision-instruct-int4-ov` is small (2.2 GB), Intel
publishes it ready to run, and its text path is quick. It sat in issue #24's
"untested" table for weeks.

**Verdict (2026-09-01, corrected the same day): the model works. NoLlama
broke it.** An earlier version of this entry said the model "does no vision
on this runtime" and recommended rejecting it. That was wrong, and the
mistake is worth keeping visible because of how it happened -- see below.

**What actually fails:** every image request returns

```
Check '(prompt_id >= 0) && (prompt_id < vocab_size)' failed at
.../sampling/logit_transformers.hpp:412: input_ids token out of bounds
```

**The trigger is our default `repetition_penalty` of 1.05** [OBSERVED
2026-09-01, Arc 140V, driving `VLMPipeline` directly with no server in the
loop]:

| generation config | text | image |
|---|---|---|
| bare `GenerationConfig` | OK | **OK** |
| `repetition_penalty = 1.0` | OK | **OK** |
| `repetition_penalty = 1.05` | OK | **FAILS** |
| `presence_penalty = 0.5` | OK | OK |
| `frequency_penalty = 0.5` | OK | OK |

Only the repetition-penalty transformer walks the *prompt* ids; presence and
frequency penalties score generated tokens. Phi-3 vision puts image
placeholders outside `[0, vocab_size)`, and that bound check rejects them.
Text prompts contain no placeholders, which is why text always worked.

The model itself is fine: a bare `VLMPipeline` reads a real screenshot
correctly at every size from 336x336 to 2048x2048, and describes synthetic
images correctly.

**How the wrong verdict happened, because the next person will repeat it.**
Four negative results were collected -- not multi-image, not the caching
path, not the runtime version (2026.3 release *and* 2026.5 nightly), not the
hardware (140T and 140V) -- and each one genuinely narrowed the problem. But
every single test ran *through NoLlama*, so the one variable never varied
was NoLlama itself. Ruling out four things you thought of is not the same as
ruling out the thing you did not. The bug was found in the first ten minutes
of driving `VLMPipeline` directly, which is what the standalone repro in
`scripts/phi35v-repro/` exists to force.

**Fixed 2026-09-01, and the model is usable.** `_vlm_penalty_guard` on
`DeviceSlot`: an image turn that hits the assertion retries once with
`repetition_penalty = 1.0`, sets a per-slot flag, and warns once; every
later image turn on that slot skips the penalty up front. Text turns keep
it, because the defect is in the *prompt* ids and a text prompt carries no
placeholders.

**Confirmed by a user on the other GPU class** [OBSERVED 2026-09-02,
dmitriyteteruk, Arc 140T, issue #24]: the same model that threw the bounds
assertion on his box on 2026-09-01 passed both `benchmark.py` image tests on
`main` -- 14.1 and 15.7 tok/s, TTFT 1.6 / 3.2 s. Two GPU classes, two people.

Why this shape over the alternatives considered:

- *Lower the global default* -- no. 1.05 is a deliberate compromise
  (documented at `REPETITION_PENALTY`) and every other VLM we serve takes it
  fine.
- *Skip the penalty for all image turns* -- no. Punishes Qwen3-VL, Glimmer
  and the Gemmas for one export's convention; verified 2026-09-01 that
  Qwen2.5-VL-3B keeps 1.05 and warns zero times under the fix.
- *Key it to the `phi3_v` architecture* -- no. The convention belongs to the
  export, not reliably to the arch name, so the honest test is whether this
  model actually failed. It also costs nothing on models that never fail.

The retry is safe on the streaming seam too: the assertion fires in the
sampler before any token reaches the streamer callback, so there is nothing
already sent to un-send. Cost is one re-prefill, once per load.

**Filed upstream as openvino.genai#4405** (2026-09-01), once CPU was
confirmed to reproduce it -- that was the bar for filing, since an
Intel-GPU-only repro is one they may not be able to run. The report carries
an 18-line CPU-only script against their own published model, and the full
matrix: genai 2026.3 and 2026.5, CPU plus three Arc GPUs, both backends.

**Last checked:** genai 2026.5.0.0-3636, 2026-12-08, B60, `bare-probe.py`:
image + `repetition_penalty=1.05` still asserts. The guard stays; genai#4405
is open. (Before that: 2026.4.0.0-3407, 2026-10-02, 140V.)

**Update 2026-12-08: on 2026.5.0 the retry alone no longer saves it.** The
pipeline that threw stays broken: every later generate fails the same check,
text turns and penalty-free turns included, on the plain and the CB backend,
and `finish_chat()` does not clear it; 2026.4.1 failed only the one request.
Through the server that was four of four turns failed after the first,
until a restart. The retry now runs on a freshly built pipeline
(`_rebuild_vlm_pipe`, once per load), and all four turns pass on 2026.5.0,
streaming and not. A KV-pool overflow does not poison the pipeline (it is
refused before the request is scheduled), so the rebuild is keyed to this
error only. Minimal repro in `docs/dev/models.md` (2026.5.0 re-check).

## Pointing every Gemma download at our own re-exports (2026-09-01)

Idea: we already ship `aweussom/gemma-4-E4B-it-int8-ov` because Intel's is
defective. Do the same for the rest of the family and stop depending on
Intel's export quality at all.

**Verdict:** no. Fix the artifact that is broken, not the family.

**Why not:**

- **Only one of three is defective.** E2B carries 35 fused SDPA ops and
  26b-a4b carries 30, one per layer, and both cache correctly. There is
  nothing to fix on either.
- **26b-a4b is INT4-AWQ.** Re-exporting it is not re-running the exporter,
  it is reproducing a calibrated quantization. Getting that subtly wrong
  trades a real quality regression for a caching fix that was not needed.
- **Intel's E4B is ~2.2x faster on a cold turn**, which is why the entry
  above deliberately keeps both and picks by workload. A blanket "ours"
  policy deletes a measured choice.
- **Every DIY Gemma export re-arms the chat-template trap** (the
  `raise_exception` implicit-concatenation failure above). That footgun is
  Gemma-specific and recurs on every re-export, forever.
- Upstream has accepted the E4B defect, so the one reason we self-host is
  scheduled to disappear.

The standing policy is unchanged and is the right one: **host our own only
when the published artifact is defective or does not exist.** The real gap
was never hosting, it was detection -- closed by the `Prefix caching` line
in `--scan` (2026-09-01).

## Warning when SDPA op count != layer count (2026-09-01)

Idea: `--scan` knows the fused SDPA count and the layer count, so flag any
IR where they disagree -- a cheap early warning for a half-broken export.

**Verdict:** rejected, built and removed the same day.

**Why not:** it fires on healthy models. Attention type per layer is not
uniform, and only *linear* attention omits the node [OBSERVED 2026-09-01,
local IRs]: Qwen3.5-4B has 8 ops for 32 layers (`full_attention_interval`
4), LFM2.5-1.2B has 6 for 16, and Muse Glimmer has all 52 because its 39
`sliding_attention` layers still fuse. The first version of this warning
condemned Glimmer, a model we ship and know works.

Refining it to "expected = layers minus linear_attention layers" fits all
four observed families, but on two architectures' worth of evidence it is a
guess dressed as a check, and a checker that cries wolf on a good model
teaches people to ignore the line that matters. **The predicate is `> 0`.**
`--scan` reports the count so a human can judge; only zero is a verdict.

Re-evaluate if: a real export defect turns up that has a *non-zero* op count
-- that is the only case this would have caught.

## Untracking the model-watch state file (2026-08-18 -> reverted 2026-08-21)

Idea: `scripts/seen_models.json` is `model_watch.py`'s state. It churned on
every branch and showed up in four merge diffs for no reason, so cc387fc
gitignored and untracked it, leaving the file on disk.

**Verdict:** reverted. The GitHub Action cannot work without it tracked. Do
not untrack it again.

**Why not:**
- `.github/workflows/model-watch.yml` finishes with `git add
  scripts/seen_models.json` + `git push`. `git add` on an ignored, untracked
  path is a **fatal error** ("The following paths are ignored by one of your
  .gitignore files"), so the last step fails and every run ends red.
- Worse, the run is already useless before it goes red. A CI checkout has no
  state file, so `model_watch.py` reads nothing, falls into `seen = set()`,
  and takes the `baseline` branch: it prints "Baseline established", returns
  0, and **never sets `new=true`**. No issue is ever opened again. The
  notifier silently stops notifying, and the only visible symptom is a red X
  on a `git` step that reads like a permissions hiccup.
- The state has to survive a week between scheduled runs. `actions/cache` is
  the obvious alternative, but a cache miss reproduces exactly the
  silent-baseline failure above — trading a visible cosmetic problem for an
  invisible correctness one.

The churn complaint was real but cosmetic, and has a proper fix:
`.gitattributes` marks the file `linguist-generated=true`, which collapses it
in GitHub diffs while keeping it tracked.

Caught before it bit. The untrack landed Tuesday 2026-08-18, after that
Monday's run (the one that opened #29), so the next scheduled run — Monday
2026-08-24 — would have been the first broken one. Restored snapshot is
byte-identical to 500a15c, the last state CI committed, so nothing gets
re-reported.

## GigaChat-20B-A3B conversion (2026-08-13, issue #27)

Idea: Dmitriy Teteruk tried converting `ai-sage/GigaChat-20B-A3B-base`
(Sber's DeepSeek-MoE-based 20B-A3B). On paper a good NoLlama shape — MoE,
~3B active, would suit the offload path and the agent workload.

**Verdict:** unconvertible today. He abandoned it and closed the issue.
Don't recommend it or spend a download until upstream moves (conditions
below).

**Why not:**
- The exporter is NOT the wall: optimum-intel registers `deepseek`
  (`DeepseekOpenVINOConfig`, model_configs.py:4239 in the venv's 1.27
  stack), alongside `deepseek_v2`/`deepseek_v3`.
- The wall is the model repo's remote code. GigaChat ships its own
  `modelling_deepseek.py` (trust-remote-code), which imports `LossKwargs`
  from `transformers.utils` — removed in modern transformers. 4.55 still
  failed for him; pinning 4.53.3 let the conversion start.
- At 4.53.3 the stack then failed anyway — his final report: the model
  "used old transformers version that is not compatible with openvino".
  The exact second error was never captured, so we don't know whether that
  wall is optimum/nncf versioning or something deeper.
- Net: remote code needs transformers ≤4.53, the export stack needs newer,
  and no overlap window was found. (Reading note: his closing comment
  "Finally, it does now work" is missing a *not* — the rest of the
  sentence and the issue closure make the meaning unambiguous.)

Re-evaluate if: (a) Sber updates the repo's remote code for current
transformers — the `LossKwargs` import is the visible blocker, and a hand
shim (`class LossKwargs(TypedDict, total=False)` in a patched local copy)
might bridge it for a determined attempt, unverified; (b) transformers
gains a native implementation of the V1 `deepseek` MoE architecture so
remote code isn't needed at all; (c) anyone captures the actual
4.53.3-era failure, which would tell us what the second wall really is.

## Glimmer (optimum backend) on Intel iGPUs (2026-08-13)

Idea: serve Muse-Glimmer-30B int4 on the iGPU instead of CPU — the 140V
warmed up in 2.9s and streamed at ~2.8 tok/s, looked like a win.

**RESOLVED 2026-08-15 — fixed in OpenVINO 2026.4.** On
`2026.4.0.dev20260814` the issue's own repro quotes the prompt verbatim on
the B60 GPU and decodes at 8-9 tok/s (vs ~2 while corrupt, and 1.0 on the CPU
control). The verdict below stands for **2026.3 and earlier**, which is still
what a `pip install openvino` gives you today — `nollama.py` therefore keys
its GPU warning on the runtime version, not the device. Everything after this
paragraph is the pre-fix evidence; keep it, because it is what that version
check is protecting users from, and because the *method* (same-venv CPU
control) is what made the verdict trustworthy in both directions.

**Last checked:** the floor is 2026.4 since 2026-09-23, so a default install
is past the fix and the version-keyed GPU warning no longer fires there. The
check stays for anyone on an older venv.

**Verdict (OpenVINO <= 2026.3):** don't, on **any Intel GPU — integrated or
discrete** — until a new OpenVINO GPU plugin passes the comprehension test
below. Xe-LPG fails
loudly at warmup (`Count is called for dynamic shape`). Xe2 (Arc 140V,
OpenVINO 2026.3, Windows) is the trap: it runs and *looks* healthy, but
inference is numerically wrong — and a community report (issue #24,
2026-08-13) reproduced the identical fingerprint on **Xe3** (Arc B390 iGPU,
Panther Lake, **Fedora**), so this is the GPU plugin's handling of the
graph, not one generation's numerics or one OS's driver. The model
half-perceives the prompt (asked `Respond only with the text "HELLO!"`, its
think channel quoted the user as saying "Respond only text") and greedy
decoding degenerates into a two-word loop inside the think channel that
never ends. The identical IR with identical sampling on CPU quotes the
instruction verbatim and complies exactly. Diagnosed 2026-08-13 after three
red herrings (think-block history round-trip, stale failed sends in web-UI
history — both real bugs, both fixed, neither the cause).

**Discrete Battlemage settled it (2026-08-15).** Arc Pro B60 24 GB, Windows,
OpenVINO 2026.3: same corruption. The shared-memory hypothesis the iGPU-only
evidence had suggested is dead — dedicated VRAM behaves identically, so four
device classes across two OSes now share one fingerprint. Two details worth
keeping:

- **It is a runaway generation, not a hang.** GPU sat near 100% throughout;
  the loop would have run to `max_tokens` (16384 from the web UI) and
  returned garbage after an hour. Cancel works, because the streamer is
  yielding — this is *not* the uninterruptible-native-code case. Cap
  `max_tokens` when testing so a corrupt run ends in seconds.
- **Restating the system prompt in the think channel is normal**, on CPU
  too — so not every mention of it is a symptom. On the B60 the think
  channel read `Respond directly.` where the real system prompt is 15
  words; the CPU control produced the full text. That is the *dropped
  words* signature, not hallucination. Keep it distinct from the Xe2
  observation of a wholly **fake** system prompt ("You are an expert in
  competitive programming…", never sent) — that one is real hallucination
  and still stands. Two different symptoms; don't merge them.

**Always run the CPU control on the same box, same venv, same session.**
`scripts\New-OptimumVenv.ps1` tracks transformers `main`, so the stack moves between
test runs. Without the control, "the GPU plugin is broken" and "transformers
regressed since the last test" fit the evidence equally well, and you would
file the wrong bug upstream.

**Comprehension test** (cheap, definitive): multi-turn chat, ask
`Respond only with the text "HELLO!"`, expand the thinking. If the model
can't quote the instruction back, the plugin is corrupting inference —
no error is raised anywhere.

Scope note: this is the **optimum backend** only. The GenAI path is fine on
the same hardware — Qwen3.8-27B runs correctly on that same B60 (2026-08-15).
Don't cite a GenAI-path success as evidence about this bug, or vice versa.

## Port-availability check via bind() probe (2026-05 -> 2026-08-11)

What we had: check_port() tried bind(("0.0.0.0", port)) and treated success
as "free". Shipped that way from the start.

**Verdict:** replaced with a connect-test (does anything ACCEPT on loopback
or any hostname-resolved local IPv4 address?). Never use a bind probe for
"is somebody serving here" on Windows.

**Why not:** Windows treats a specific-address binding and a wildcard bind
as distinct — bind("0.0.0.0", 11434) SUCCEEDS while real Ollama holds
127.0.0.1:11434, and Flask then double-binds the same way. Two servers on
one port: localhost clients reach Ollama (most-specific binding wins), LAN
clients reach NoLlama. Found live on the fresh-Ryzen test box (2026-08-11);
reproduced in isolation the same day — a loopback-only listener + a
successful wildcard bind on the same port, same machine. On Linux the same
bind fails EADDRINUSE, which is why it looked correct for months.
_identify_ollama() now also names the incumbent in the warning.

This does not replace exclusivity on the real server socket: NoLlama's
Werkzeug listeners use `SO_EXCLUSIVEADDRUSE` on Windows so a process started
later cannot claim a more-specific address on the same port. The connect-test
exists only to identify an incumbent cleanly before startup.

---

## Meta Muse Glimmer 30B for NoLlama (2026-08-10)

Idea: Meta released Muse Glimmer on HF the day it landed here — Apache 2.0,
agentic-first (tool calling, multi-step reasoning), multimodal (interleaved
text+image), explicitly pitched as "runs locally on consumer hardware". On
paper that is exactly NoLlama's story: GPU/CPU tool calling + VLM routing.

**Verdict:** don't. Not a measurement — arithmetic, from the model card. The
disqualifier is one architectural fact: it is **dense**, and dense removes
the only lever that makes a 30B-class model usable on this hardware.

**Shape:** ~29.6B total = **dense** 28B text decoder + ~1.8B ViT perception
encoder. 52 layers, hidden 6656, GQA 32 q / 2 kv (head_dim 208), interleaved
local(2048 window)/global attention, RoPE θ=500k, 128k context, vocab 202k.
Meta's own floor is a **24 GB VRAM envelope** at 4-bit.

**Why not:**
- **Dense ⇒ `--offload-ratio` is inapplicable.** OFFLOAD_RATIO streams *MoE
  expert weights*; there are no experts. The thing that made Qwen3-30B-A3B
  interactive on the 140V (ratio 30 → 10.8 GB resident @ 25.3 tok/s) simply
  does not exist here. Everything must be resident, with no knob to claw back.
- **Doesn't fit the 140V.** int4 decoder ≈ 15 GB + vision tower (OV VLM
  exports keep the encoder at higher precision, ~3.5 GB) + KV (~86 KB/token
  at full attention; less if OV ever implements the 3-in-4 sliding window,
  which a brand-new arch won't get on day one) against ~16.5 GB usable.
  Over budget before the first token.
- **Dense 28B is ~6× the compute of a peer we already call slow.**
  `gemma-4-26b-a4b-it-int4` (4B active) does 21.0 tok/s steady-state on the
  285K CPU. Same total size, dense, touches all 28B per token → expect ~3.
  The desktop iGPU fits it by memory (33 GB shared) but has no XMX and is
  bandwidth-bound; prefill on a real agent prompt would be worse than the
  ~6 min TTFT already logged there.
- **NPU: out entirely.** 30B dense, and the NPU path caps at MAX_PROMPT_LEN
  4096 regardless.
- **No exporter.** New `AutoModelForMultimodalLM` architecture; optimum-intel
  2.1.0 in `venv-2026.3` predates it. Blocked upstream even if the numbers
  were good — and per #19 that conversion would be RAM-bound anyway.

**Where it does belong today:** the RTX 5090 (32 GB), outside NoLlama's
Intel/OpenVINO remit. Ollama shipped an `-mlx` build at launch and says the
CUDA build follows "in the following days" — that is the path for this model
on this desk, and it costs us nothing.

**But the verdict inverts on an Arc Pro B70 (32 GB) — the exporter is then
the only blocker.** Xe2-HPG, 256 XMX engines, **32 GB dedicated GDDR6 at
608 GB/s**. int4 decoder ~15 GB + vision tower ~3.5 GB ≈ 18-19 GB resident,
~13 GB left for KV. Bandwidth ceiling 608/15 ≈ 40 tok/s; at the 40-60% of
peak these reach in practice, **~15-25 tok/s — interactive**. On that card
the missing offload lever is irrelevant: nothing needs to stream.

**On the B60 (24 GB, 456 GB/s, arriving 2026-08-10 week) it fits — but only
for agent/chat, not whole-book.** Weight budget swings on how the vision
tower is exported: decoder int4 ≈ 14.5 GB (≈16 if embeddings/lm_head stay
int8 — vocab is 202k × 6656, so those two tensors are ~2.7B params on their
own), vision 1.8B at int8 ≈ 1.8 GB / at fp16 ≈ 3.6 GB. So **16.3 GB best
case, 19.6 GB worst**, leaving 4-7 GB of KV. At ~84.5 KB/token (52 layers ×
2 kv heads × 208 head_dim × 2 × fp16) that is **~40-75k tokens** — plenty for
a 21k agent prompt, and the reason to export the vision tower at int8.
Meta's own figure is 55 GB bf16 → **18-20 GB at 4-bit**, i.e. the worst case
above — so budget ~4 GB of KV, ~45k tokens. That is no longer a constraint
worth worrying about: secondreader retired whole-book prompting entirely on
2026-08-09 (depth collapse is architectural — every ≤35B model goes thin and
loses anchors at 120k, while the same models scoped per-chapter produce 20×
the richness), so the workload this card serves is **scoped chapter calls of
5-15k tokens**, not 113k. 45k tokens is ample.

**And even with a perfect exporter it is the wrong model class for the
surviving workload.** Scoped means *many serial calls* (one per chapter), so
throughput is the figure of merit — and the two local models that actually
deliver there are **MoE**: gemma4-26b-**a4b** (11,553 words, 901 anchors, 0
bad) and qwen3.6-35b-**a3b** (the only ≤35B arm to hold [ChN:M] perfectly at
122k). Both buy 26-35B quality at 3-4B active cost. A dense 28B pays full
28B compute on every token of every chapter call. Glimmer would be a *peer*
of gemma4-26b-a4b in capability and several times its cost per artifact.

**The exporter is the whole blocker for now, and it is proven, not suspected
(checked 2026-08-10, release day):**
- `config.json` declares `model_type: "muse_glimmer"`,
  `MuseGlimmerForConditionalGeneration`, nested `muse_glimmer_text` /
  `muse_glimmer_vision`. **No `muse_glimmer` registration exists in
  optimum-intel `main`** (`optimum/exporters/openvino/model_configs.py`;
  newest multimodal entries are gemma4_unified, gemma3n, qwen3_omnimoe).
  `optimum-cli export openvino` fails at config lookup — no flag routes around
  a missing exporter config.
- It requires **transformers 5.15.0.dev0**; `venv-2026.3` is pinned to **5.4**
  by the LFM2 exporter's cap. That is a third venv, not an upgrade.
- No `OpenVINO/Muse-Glimmer-*-int4-ov` pre-convert exists yet. Intel shipped
  the Qwen3-VL pre-export within weeks, so **waiting most likely obtains the
  export for free** and skips a RAM-bound 55 GB conversion. Do not spend the
  download until either the pre-convert appears or `muse_glimmer` lands in
  optimum-intel.

**Capacity is the wrong axis for a dense model — don't reach for the
big-RAM machine.** Dmitriy's Arc 140T (285H, 128 GB RAM, 110 GB shared-memory
override) has 2× this desk's RAM and still loses: his ratio-0 Qwen3-Coder-Next
int8 does 9.1 tok/s on an 80B-**A3B** (~3B active), implying ~45 GB/s
effective for weight reads. Dense 28B int4 reads ~15 GB *per token* on that
path → **~2-3 tok/s**. The rule: **MoE is capacity-bound** (huge shared
memory is the fix — it's why he can run a 74 GB model at all); **dense is
bandwidth-bound** (only dedicated VRAM is the fix). Adding host RAM to an
iGPU does nothing for Glimmer.

**Decision 2026-08-11: let Intel do the heavy lifting.** The DIY path is a
third venv on transformers >=5.15 (5.4 has no `muse_glimmer` module at all —
and Meta shipped no `modeling_*.py`, so `trust_remote_code` is not a door
either), plus a hand-written `MuseGlimmerOpenVINOConfig`, plus probable
`VLMPipeline` per-architecture work on the C++ side. Not worth it for a model
that would at best tie `gemma4-26b-a4b`. Weights not downloaded — nothing is
staged locally, and there is no reason to stage it until an export exists.

**The gate is a quality measurement, not the hardware and not the export.**
Ollama's CUDA build lands within days; run Glimmer through `facts-scoped` on
the 5090 against oldgods with the terra ruler — a *model* question, fully
separable from OpenVINO plumbing, answerable in an afternoon with the harness
that already exists. The row to beat is `gemma4:26b` scoped: **11,553 words,
901 anchors (0 bad), 54 quotes / 2 flagged, both nine-minute facts + late
fifties**. If Glimmer does not clear that, the OpenVINO question never needs
asking. Only if it clears it decisively does the export matter — and by then
Intel has probably shipped `OpenVINO/Muse-Glimmer-*-int4-ov` anyway.

Re-evaluate if: (a) Glimmer beats gemma4-26b-a4b scoped on the 5090 **and** an
OpenVINO export exists; (b) a smaller or **MoE** Glimmer variant ships, which
would restore the offload lever, suit the many-serial-calls shape, and make
even 16 GB XMX viable. Do **not** re-evaluate on the grounds that some machine
has more system RAM, more pagefile, or faster internet — none of the three
walls (transformers implementation, optimum-intel exporter, genai VLM arch) is
resource-bound.

**Update 2026-08-11:** On hold *until Intel ships a pre-exported OpenVINO
variant* -- no self-export attempts before that, even though the incoming
B60 (24 GB) matches Meta's stated 4-bit envelope. The gate is support, not
hardware. The model-watch bot tracks the OpenVINO org, so the gate opening
files its own issue; nothing to poll.

**Update 2026-08-13 — two of the three walls fell within 48 h; decision
superseded by events.** optimum-intel merged `muse_glimmer` support the
evening the entry above was written (PR #1924, 2026-08-11); we exported
int4 on the 128 GB workstation the next day and published it
(`aweussom/Muse-Glimmer-30B-int4-ov`, ~17 GB) — the export cost turned out
to be one lounge afternoon, not a project. transformers wall: solved by the
model-lab venv (git-main stack, `scripts/glimmer-export/`). The third wall
(genai VLM arch) was *bypassed*, not climbed: the `optimum-backend` branch
serves `muse_glimmer`/`nemotron_h` through optimum-intel's python runtime
(`OptimumSlot`), text-only, tools working. What this does NOT supersede:
the model-class analysis above. Dense 28B is still the wrong shape for the
desktop's scoped-chapter workload, and the quality gate (beat
`gemma4-26b-a4b` scoped on the 5090) still stands for *that* use. The slot
exists because (a) it's one implementation serving two models — Nemotron
3.5 Lightning is 30B-**A3B** MoE, which fits the throughput argument
perfectly (optimum-intel `nemotron_h` export merged 2026-08-12, PR #1789) —
and (b) OpenClaw/agent use on owned hardware is a different workload than
scoped book runs. Ollama-side quality signal so far: Glimmer subjectively
best-in-class on secondreader (5090, 2026-08-12), formal facts-scoped run
still pending.

## Whole-book (100k+) prompts on CPU serving (2026-08-09)

Idea: serve secondreader's whole-novel prompts (~113k tokens) from the 285K
CPU slot — decode is fine there (25 tok/s short-context), 64 GB RAM holds
weights + a 12 GB KV pool, and the prefix cache makes repeat artifacts cheap.

**Verdict:** don't. CPU prefill is the wall, and the client-retry dynamics
around it are actively destructive. Whole-book serving waits for XMX
(140V/B60 — protocol in `docs/LAPTOP-140V-BOOKRUN.md`).

**Why not (Qwen3-30B-A3B-Instruct-2507 int4, 285K CPU, genai 2026.1):**
- Cold prefill measured ~45 tok/s at 10.6k tokens (TTFT 234s) and
  superlinear beyond: 112,753 tokens produced NO first token in 90 minutes.
  Decode with 10k context: ~6 tok/s (not the 25 of the short-context bench).
- The client's timeout+retry then created a death spiral: identical requests
  at exactly timeout-interval (5400s ×3 observed), each entering the CB
  engine while the previous still ran — OpenVINO cannot cancel, a dead
  socket does not stop a sequence. Three ~113k sequences in a ~131k-token
  pool = permanent preemption, zero completions in 3h20m. Any client of an
  uncancellable backend must set timeout > worst-case total and attempts=1.
- Sizing rule that was missed: the KV pool must hold prompt + max_tokens
  (113k + 32k = 145k > the 12 GB pool's 131k), so even a single request can
  evict its own prefix during generation.

Flow itself is fine — the same stack completed a 2-chapter book end-to-end
(819s total, artifact + clean citation check). The failure is CPU prefill
compute at book scale, not the pipeline.

Re-evaluate if: OpenVINO's CPU plugin gains a dramatically faster prefill
path (AMX-heavy), or a future NoLlama gains chunked-prefill progress
reporting + duplicate-request rejection, which would at least defang the
retry spiral.

**Update 2026-08-10 — don't re-evaluate: the workload is gone.** The entry
above says whole-book serving "waits for XMX (140V/B60)". It no longer waits;
secondreader retired whole-book prompting outright on branch `scoped-facts`,
on **quality** grounds that no hardware fixes. The runtime confound was closed
in both directions: the identical 113k-token payload ran on the 5090 at full
speed (prefill 2,100 tok/s, whole artifact in 4 min) and still collapsed —
2,707 words, 74 anchors all in the wrong format, zero precision probes — while
the 140V/OpenVINO run of the same model landed statistically identical (2,753
words, zero anchors, 0/3 probes) after 4h26m. Four local families ≤35B all
collapse at 120k depth. **The depth collapse is the model, not the runtime and
not the device.**

What replaced it: **per-chapter scoped calls in a ~10-30k envelope**, merged by
code. Same gemma4:26b that produced 1,267 words whole-book produces 11,553
words with **901 anchors, 0 bad** scoped, and recovers precision facts every
whole-book local arm missed. So for NoLlama the serving profile inverts:
- KV pool: `--cache-size-gb 12` was a whole-book requirement. Scoped needs
  ~1-3 GB. The 15+ GB advice in secondreader's `models.ini` block applies only
  to the retired path.
- The **prefix cache matters far more now, not less**: scoped runs issue one
  call per chapter sharing a fixed instruction preamble, so `--idle-timeout 0`
  + prewarm turns every chapter after the first into a warm-prefix hit. Whole-
  book had one giant prefix reused across few calls; scoped has a small prefix
  reused across dozens.
- Uncancellable-backend hygiene still stands (attempts=1, generous timeout) —
  but at 10-30k the death spiral is far less reachable.

## Gemma 4 on the NPU (2026-08-07)

Idea: Gemma 4 launched this week; the E-series (E2B/E4B) are edge-sized
multimodal models with Intel pre-exports — natural NPU candidates, and the
blog post promised we'd test them.

**Verdict:** no Gemma 4 on the NPU for now, on any precision. CPU (and
presumably XMX GPU) is the way to run them.

**Why not (285K NPU, driver 32.0.100.4778, genai 2026.3):**
- `gemma-4-E4B-it-int8-ov` (Intel's own export) **compiles** for NPU
  (103 s) but generates **garbage at 0.5 tok/s** — multilingual token
  salad, three identical runs. The same file on CPU: 13.0 tok/s, perfectly
  coherent. Export is sound; the NPU path is numerically broken for
  `Gemma4ForConditionalGeneration`.
- int4 variants are already documented (zenn.dev, 2026-08) to crash the
  vpux compiler with the duplicated-names bug; we did not re-prove that.
- Both failure modes differ from the LFM int8 traps (fast-garbage /
  slow-correct) — this is slow-AND-garbage, a distinct NPU-path defect.

The models themselves are good: `gemma-4-26b-a4b-it-int4-ov` (VLM MoE,
128 experts) does **21.0 tok/s steady-state on the 285K CPU**, coherent,
16 s load. E4B int8 does 13.0 on CPU. Gemma 4 belongs in the CPU/GPU
columns, not the NPU column.

**Update 2026-08-07 (VLM + offload premiere, same 140V):**
`gemma-4-26b-a4b` served through NoLlama with `--offload-ratio 30` works —
7.9 tok/s on the cold first request, 12.5 on the second (LRU warming),
vs 26.6 resident. So VLMPipeline forwards OFFLOAD_RATIO and it engages;
the desktop 35B failures were XMX-only after all. Side-finding: VLM slots
use the PLAIN pipeline, and two sequential generates with offload active
did NOT hang — the second-generate hang is therefore LLMPipeline-specific,
not plain-pipeline-general. Vision also verified under offload: an image
request (XKCD strip) answered correctly at 8.9 tok/s — the vision encoder
is not expert weights, stays resident, works. (Entry below is Gemma-on-NPU.)

**Update 2026-08-07 (laptop NPU4, Arc 140V machine):** same E4B int8 on
the newer NPU generation produces **coherent** output — but at
**0.1 tok/s** (8 minutes per answer, three consistent runs). So two
separate defects: the numerical garbage is specific to the older NPU
arch/driver (3720 wrong, NPU4 right), while the speed is broken on BOTH
generations (0.1-0.5 tok/s smells like most of the graph falling back off
the NPU via NPUW partitioning). Verdict unchanged — no Gemma 4 on any NPU
we own — but the upstream report can now be precise: wrong-on-3720,
~100x-too-slow-everywhere. For comparison the same file does 16.4 tok/s
on the same laptop's GPU and 13.0 on the desktop CPU.

Re-evaluate if: an NPU driver or openvino release notes gemma4 fixes —
retest is `scripts/vlm-bench.py`, three minutes; or Intel ships a
`-int4-cw-ov` build of a gemma-4 (none exist today, unlike gemma-3).

**Last checked:** OpenVINO 2026.4.0, NPU driver 1005540, 2026-10-02, 258V
laptop (NPU 4), Intel's 2026.4-built E4B int8 IR, bare `VLMPipeline`:
compiles in 250 s, answers `2 + 2 = **4**` coherently, **0.11 tok/s** (8
tokens in 70 s). Coherent on NPU 4, still ~100x too slow. Holds.

## OFFLOAD_RATIO (2026.3 MoE disk offload) on the desktop 285K iGPU (2026-08-06)

Idea: OpenVINO 2026.3's MoE disk offload ("30B on 16 GB of memory") should
let big MoE models (Qwen3.6-35B-A3B, Qwen3-30B-A3B, and Dmitriy's 74 GB
Qwen3-Coder-Next from #19) run on this 33 GB-shared-memory iGPU.

**Verdict:** could not be made to work on this machine, on ANY model, at ANY
ratio, after a full day of controlled experiments. Do not recommend it to
users (incl. #19) as more than "exists upstream, unverified by us."

**What was measured (genai 2026.3.0, iGPU shared mem 33 GB, 64 GB RAM,
141 GB pagefile):**
- Qwen3.6-35B-A3B int4 VLM (2026.2 export): USM **Device** OOM (512 MB
  alloc) at ratio absent/40/90 — identical failure, ~9.5 min in. Compiling
  its language model directly with the property (no VLM wrapper) fails the
  same, so it is not a property-forwarding problem.
- Qwen3-30B-A3B-int4-ov, Intel pre-convert (2026.0 export): ratio 0 → USM
  **Host** OOM (384 MB); ratio 90 → USM Device OOM, one minute later and
  after staging ~120 GB of host commit. The offload machinery clearly
  *engages* — and still fails.
- LFM2-24B-A2B-int4-ov, Intel pre-convert (2026.2 export, **11.6 GB** —
  fits the 33 GB pool three times over): ratio 0 AND 90 → USM Host OOM
  (384 MB). An 11.6 GB model failing a 33 GB device on load is the smoking
  gun: the failure is in the GPU plugin's **weight-staging phase**, before
  any device-residency savings from offload can apply.
- Control that the pool itself works: Qwen3-8B int4 (~5 GB) and
  Qwen2.5-Coder-14B (~8 GB) load and generate fine on this iGPU. The
  practical ceiling on this box sits between ~8 and ~11.6 GB for MoE IRs.

**ROOT CAUSE (definitive, from source + device query):** the entire MoE
fusion path is gated in `transformations_pipeline.cpp`:

```cpp
// Gated on supports_immad (systolic-only) and oneDNN (required for expert GEMM dispatch).
if (device_info.supports_immad && config.get_use_onednn() && !config.get_moe_disable_fusion())
```

`supports_immad` = XMX/DPAS systolic hardware. The desktop 285K's Xe-LPG
iGPU has none (`OPTIMIZATION_CAPABILITIES` lists no `GPU_HW_MATMUL`;
verified 2026-08-06). No XMX → no TiledMoeBlock→MOECompressed fusion →
`OFFLOAD_RATIO` is a **silent no-op**, and experts stay as giant plain
constants — which is also why big-MoE loads OOM in staging on this device.
Proven end-to-end on a fusable IR: LFM2-8B-A1B exported fresh with the
2026.3 stack (tiled `u4 [32,1792,16,128]` expert constants confirmed in
the XML) loads fine and shows byte-identical device memory (14.91 GB) and
identical tok/s at ratio 0 and 90.

Intel's demos run on XMX-capable GPUs (Lunar Lake Arc 140V, Panther Lake,
Arc dGPUs). The release notes never mention the hardware gate.

**Update 2026-09-11 — measured, and it takes the owner's machine down with it.**
Re-tripped by accident (loaded `Qwen3.6-35B-A3B-int4-ov`, then
`Qwen3-30B-A3B-Instruct-2507-int4-ov`, 15.2 GB, on this iGPU without
reading this entry). Sampled every 5 s with `scripts/load-mem-probe.ps1`
[OBSERVED 2026-09-11, driver 32.0.101.8860, genai 2026.3.0, shared budget
32.9 GB, 44.7 GB free at start]: within 50 s the iGPU's **shared usage hit
34.6 GB** and free RAM fell to 10 GB; by 5 min shared sat at **47 GB** (3x
the weights), commit charge at **277 GB** against 40 GB baseline, free RAM
**0.0 GB**, and the pagefile took the difference — the "insane IO load" the
owner saw on his working server. Not ready after 20 min; killed. Same model
class on the **B60 box the same hour** (discrete, XMX): ready in **43 s**,
shared usage peaked at 12.4 GB while the weights streamed through host RAM,
then dedicated settled at 22.0 GB (15.2 weights + 4 GB KV + ~3 GB runtime)
and shared fell back to 0.25 GB — host RAM fully released.

Two consequences. **Do not load a MoE over ~10 GB on this iGPU for any
reason**, and machines.md now says so beside the "memory pressure" row that
used to point here. And the mechanism behind the community iGPU reports is
the same one: the staging footprint is roughly 3x the weights, so a 15 GB
MoE needs ~47 GB of shared budget. Dmitriy's 140T has the override at 64 GB
and loads a 74 GB int8 MoE; oligocene's 140T sits at the stock 32 GB and
gets intermittent `CL_OUT_OF_RESOURCES` on a 15 GB MoE (#38). On this box
the same override raised to ~48 GB would very likely let the 15 GB models
load; **not tried — driver settings are ask-first here.**

**Consequence:** MoE disk offload is a hardware capability, not a software
setting, on this box. Raising the pagefile to re-export Qwen3-30B-A3B is
pointless *for offload on this machine* (the export itself would still be
useful only on an XMX-capable device). The Arc 140V laptop (original
NoLlama dev machine) HAS XMX — that is the machine to validate offload on.

Re-evaluate if: (a) testing on an XMX GPU (Arc 140V laptop / any Arc dGPU)
— use a fresh-stack export, ratio 0 vs 90, `GPU_MEMORY_STATISTICS`;
(b) Intel lifts the immad gate for non-systolic GPUs in a future release
(watch `transformations_pipeline.cpp`); (c) recommending it to anyone —
ask for their GPU model first, `OPTIMIZATION_CAPABILITIES` containing
`GPU_HW_MATMUL` is the tell.

**Last checked:** 2026-10-02, upstream source: the `supports_immad` gate is
unchanged in `transformations_pipeline.cpp` on tag 2026.4.1 (line 649) and
on master (line 700). Holds.

**Update 2026-08-06 (same evening):** condition (a) tested on the Arc 140V
laptop (Core Ultra 7 258V, XMX confirmed) — **offload works exactly as
advertised there**. LFM2-8B-A1B int4: 4.10 GB resident at ratio 0 →
0.70 GB at ratio 90 (−83%), SSD streaming visible. Qwen3-30B-A3B int4
(15.2 GB weights, Intel's 2026.0 pre-convert — so old IRs DO fuse on XMX;
the tiled layout was never the blocker): loads and generates at ratio 90
with **2.35 GB resident**, 2.5 tok/s (ratio was oversized; tuning the knee
is follow-up). The verdict above is thus purely about non-XMX hardware —
the feature itself is real, first reproduction outside Intel we know of.
NoLlama grew `--offload-ratio` the same evening, with a startup warning on
non-XMX GPUs. install.ps1 surfaces XMX at device detection.

**Update 2026-08-09 (whole-book prefill inverts the offload economics):**
140V, Qwen3-30B-A3B-Instruct-2507 int4, 112.7k-token prompt, ratio 90,
13 GB KV pool (15.78/16.5 GB used — pool + weights co-load fine): completed
coherently but TTFT was **2h25m** and post-TTFT decode **0.38 tok/s** —
total 4h26m for one artifact. Mechanism (from the laptop run's analysis):
**prefill activates EVERY expert**, so at high ratios each prefill chunk
re-uploads essentially the whole offloaded expert set — ~7 TB of logical
reads over the run (served from the Windows file cache; the SSD idled while
the GPU compute engine ran 95%). The RATIO, not the token count, is the
multiplier: ratio-30 steady-state decode numbers (25.3 tok/s) say nothing
about prefill-heavy workloads at ratio 90. Sizing rule: pick the ratio for
the WORKLOAD — chat/agent (decode-heavy) tolerates high ratios; long-prompt
work wants the lowest ratio that fits, because prefill pays the streaming
tax per chunk. A 16 GB XMX AI-PC is thus an *overnight* whole-book appliance,
not an interactive one; the B60's 24 GB fits the same job at ratio ≤50
(possibly 0), which removes the multiplier — measure next week.

**Update 2026-08-09 (field data, issue #19: ratio doesn't change decode speed
when the model dwarfs the device):** Dmitriy Teteruk's Arc 140T (285H laptop,
128 GB RAM), Qwen3-Coder-Next int8 (74 GB, 80B-A3B): ratio 30 AND 60 both
decode at **3.7 tok/s** steady-state. His memory lines explain it: with any
nonzero ratio, `usm_device` stays constant at 2.21 GB (attention/non-expert
weights only) and the *retained* experts land in `usm_host` (50.5 GB at 30,
28.8 GB at 60, 7.2 GB at his earlier 90) — and with 128 GB RAM the offloaded
experts' file pages all live in the OS page cache anyway. So "retained" and
"offloaded" experts are read over the same host-memory path either way; the
ratio only changes how much host RAM is *pinned*, not the bandwidth
bottleneck. Consequence: the "smallest ratio that fits" knee we measured on
the 140V (where retained experts occupy device memory: 10.8/8.1/2.35 GB at
30/50/90) applies when retained experts are device-resident. When the runtime
puts them in host USM — observed when weights vastly exceed the device
budget — a HIGHER ratio strictly dominates (same speed, less RAM pinned).
Also his ratio 0 run (74.4 GB `usm_device`, via the 110 GB shared-memory
override) does 21.3 tok/s — ~6× the offload path — so on huge-shared-memory
machines, offload is a RAM-saving knob, not a speed-neutral one. Don't hand
out the "smallest ratio" rule without asking where the retained experts land.

**Update 2026-08-10 (the "21.3 tok/s" ratio-0 baseline above is an artefact —
retract it, and with it the "6×" gap):** a re-run of the identical
configuration on the same machine (Arc 140T, Qwen3-Coder-Next int8, ratio 0,
74.42 GB `usm_device`, 140.1 s load) measured **9.1 tok/s** steady-state.
This *is* the real-token-counting bug, contrary to what was first said here
and in the issue thread: the 21.3 run was posted 2026-08-06 21:56, the fix
(df0340e) landed 2026-08-07 08:06. Two tells in the pasted log itself —
its memory lines lack the `(post-load)` suffix added by cb4215f the same
morning, and it reads `OK: 64 tokens in 3.0s -> 21.3 tok/s` / `OUTPUT:
Hello!`: the old code divided the *token budget* by wall-clock regardless
of how many tokens were actually produced, so a generation that hit EOS
after a couple of tokens reported ~3 s of mostly-prefill as 64 tokens of
decode. **9.1 tok/s is the representative figure**, and the
resident-vs-offload gap on that machine is ~2.5×, not 6×. Lesson for
reading any pasted benchmark: date the log against the script's git
history before theorising about power profiles — the log's own format is
the version stamp. Second reading hazard, same thread: `offload-test.py`
used to take the device positionally and default to `GPU`, so a request
for a CPU baseline came back looking like a perfectly valid GPU run. It now
accepts the device anywhere in the arguments and prints "(default …)" in
the banner when it wasn't given — but always check the banner line.

**Update 2026-08-07 (steady-state correction — the evening numbers above
were 2-5× too pessimistic):** the offload LRU needs ~60 tokens to warm,
and single-generate measurements reported cold-cache speed as the verdict.
Proper steady-state on the 140V, Qwen3-30B int4: ratio 30 → **25.3 tok/s**
(interactive — matches the 24-core desktop CPU running the same model
resident), 50 → 22.1, 90 → 5.1. Two benchmark bugs fixed the same morning:
warm-up contamination, and rate computed from ASSUMED token counts (a
4-token "Hello!" + EOS once reported 645 tok/s — real LFM2-8B GPU number
is 86.8). Also found: **a second generate() on an offload-active plain
pipeline hangs in native code, uninterruptible** (140V, 30B ratio 50) —
upstream-repro-worthy, and it means NoLlama's own `--offload-ratio` serving
path (which reuses one pipeline across requests, though via the CB backend,
not the plain pipeline) MUST be verified with two sequential chat requests
before recommending the flag in production.

## int8 exports of LFM2 / LFM2.5 for the NPU (2026-08-06)

Idea: channel-wise int4 is the lossiest int4 variant and the NPU forces it,
so ship int8 builds of the LFM models for quality-sensitive use — it worked
for SmolLM3-3B (int8-cw-sym: coherent, 12.3 tok/s vs int4-cw's 23.3 on the
285K NPU, a fair trade).

**Verdict:** no publishable int8 variant exists for LFM2-family on NPU.
int4-cw is the only good configuration. The SmolLM3 result does NOT
generalize.

**Why not (both variants measured on 285K NPU, genai 2026.3):**
- `--weight-format int8 --sym --group-size -1` (mirroring the int4-cw
  recipe): compiles and runs FAST (32-33 tok/s) but generates garbage —
  LFM2-1.2B emits whitespace, LFM2.5-1.2B-Instruct emits "BY-AL-AN-AN-…"
  loops. Silent numerical breakage, not a crash: the worst failure mode.
- `--weight-format int8` (asymmetric, Intel's own recipe — their
  LFM2.5-350M-int8-ov uses it): output is coherent but decode is
  **1.4 tok/s** (119 tokens in 89 s). Intel's own 350M reference runs
  4.5 tok/s the same way — asymmetric zero-points evidently fall off the
  NPU fast path. Correct but unusable.
- SmolLM3-3B int8-cw-sym is fine (fast AND coherent), so this is
  LFM-architecture-specific (its short-conv/linear-attention blocks),
  not a general int8-on-NPU rule.

Re-evaluate if: a newer NPU driver or openvino release changes either half
(retest is two 5-minute benches with scratchpad `npu_bench.py`-style
timing), or Intel publishes a fast LFM int8 NPU build — read its rt_info
for the recipe before assuming ours was wrong.

**Last checked:** genai 2026.3 on the 285K (NPU 3), 2026-08-06. Not re-run on
2026.4: the only NPU 3 box is the 285K, and NPU 4 cannot test it because LFM2
is garbage there at any precision (entry below).

## LFM2 / LFM2.5 on the Lunar Lake NPU 4 (2026-08-30)

Idea: the two LFM builds are the fastest NPU models we publish (38.8 /
36.5 tok/s on the 285K), and Lunar Lake laptops are NoLlama's flagship
target — so offer them there too. The installer already did.

**Verdict (revised 2026-10-23): fixed in OpenVINO 2026.4.1.** Below that,
don't recommend either LFM build on NPU 4: they run at 46–48 tok/s and emit
word salad. The server warns on the old runtimes, and the registry entry is
back on the menu. The evidence below stays because it is the method — hold
everything constant, vary one axis — and because it shows which axes it was
*not*: not the driver, not the export, not the compiler.

**Why not (258V laptop, `DEVICE_ARCHITECTURE=4000`, driver 32.0.100.4778):**
- `aweussom/LFM2.5-1.2B-Instruct-int4-cw-ov`: `Say hello.` →
  `cohclclclcl…`, `What is 2+2?` → `an anthankankank…`, `capital of Norway`
  → `ablelelele…`. Deterministic — byte-identical across OpenVINO
  **2026.3.0, 2026.3.1 and the 2026.5.0 nightly**, with the **plugin
  compiler and the driver compiler** (`NPU_COMPILER_TYPE=DRIVER`) alike, and
  under every NPUW knob tried (`MAX_PROMPT_LEN` 1024/4096,
  `GENERATE_HINT=BEST_PERF`, `PREFILL_HINT=DYNAMIC`). Never emits EOS, so
  every request runs to `max_tokens`.
- It is the architecture, not our export: Intel's own
  `OpenVINO/LFM2.5-350M-int8-ov` is garbage on the same NPU
  (`Tong、/神可乱 … shove shove shove`), `aweussom/LFM2-1.2B-int4-cw-ov` is
  degenerate, and a fresh export with the 2026.5 toolchain (new IR) is
  garbage of a different flavour. The 350M file on **CPU and GPU in the same
  venv** answers `Hello! How can I help you today?` / `2 + 2 = 4` / `Oslo`.
- **Positive control:** the 285K (NPU 3, arch 3720), same driver 4778, same
  OpenVINO 2026.3.0, same two files — correct with both compilers. With
  software held constant, the NPU generation is the only variable left.
- Not the device: SmolLM3-3B-int8-cw and Qwen3-8B-int4-cw are coherent on
  the same NPU in the same session.
- Precedent, mirror image: Gemma 4 E4B int8 was garbage on NPU 3 and coherent
  on NPU 4 (entry above). Per-generation numerical bugs in the NPU stack for
  non-standard blocks (LFM2's short-conv layers here) are a pattern.
- Upstream already sees it: in openvinotoolkit/openvino#37322 an Intel
  engineer reproduced "LFM2.5-1.2B on NPU gives gibberish, CPU/GPU fine" on
  2026.3 / Lunar Lake (2026-08-13). The nightly that fixed the reporters'
  *2.6B new-IR* models does not fix ours; the 2026.3.1 notes' "fixed accuracy
  issue for lfm2-1.2b … NPU" did not hold on this NPU 4 either.
- The 2026.3.1 runtime **segfaults** (exit 139, reproducible) when handed an
  IR exported by the 2026.5 toolchain — separate hazard, same day: a newer
  IR is not a drop-in on an older runtime.

**The last unvaried axis is now closed: it is not the driver (2026-09-01).**
Every failing run above shared the **4778 kernel driver/firmware**, which
left "a 4778 runtime bug, fixable by a driver update" open as the kind
answer. The laptop rebooted onto **32.0.100.5540** (`NPU_DRIVER_VERSION`
reads 1005540, `DEVICE_ARCHITECTURE=4000`) and
`LFM2.5-1.2B-Instruct-int4-cw-ov` re-probed **byte-identical**: `Say
hello.` → `cohclclcl…`, `What is 2+2?` → `an anthankank…`, `capital of
Norway` → `ablelelele…`, with the plugin compiler and the driver compiler
alike. Same-session positive control on the same NPU and driver:
SmolLM3-3B-int8-cw answers correctly at 15.4 tok/s (16.8 on 4778 — the
device is healthy, so this is not a dead NPU).

So the fix is **not** "update your NPU driver", and there is nothing to
bisect downward — 4724/4512 are older than the driver that already fails,
and stay staged in `rollback-npu-driver.ps1` for other purposes. Two
driver generations, three OpenVINO versions, both compilers, every NPUW
knob, our export and Intel's own: the only variable that has ever moved
the result is the **NPU generation**. Retest when the *NPU 4 firmware or
the plugin's LFM/short-conv path* changes — not on a routine driver bump.

**Update 2026-09-13: it has its own upstream issue,
[openvinotoolkit/openvino#38100](https://github.com/openvinotoolkit/openvino/issues/38100).**
The matrix went to #37322 on 2026-09-01 as a comment; Intel replied on
2026-09-12 asking for a separate thread, because #37322 is titled for the
LFM2.5-**2.6B** `unordered_map` crash that a nightly fixed in August. Lesson
worth keeping: posting evidence into the nearest existing thread is cheap and
it is what we did, but a defect filed as a comment on someone else's resolved
bug has no tracker identity of its own — it cannot be assigned, labelled, or
referenced, and it dies when that thread closes. **Scope it and file it
separately when the failure is not the one the title names.**

Scope note: the 5540 re-probe covered `LFM2.5-1.2B-Instruct-int4-cw-ov`
and, re-downloaded for the upstream report, Intel's own
`OpenVINO/LFM2.5-350M-int8-ov` — garbage on NPU, correct on CPU **and**
GPU in the same venv on the same day. `LFM2-1.2B-int4-cw-ov` was not
re-tested (it lives on the 285K); the "NPU 3 only" caveat covers it on
the 4778 evidence. Full log:
`C:\Users\tommyl\npu-driver-backup\FINDINGS.md`.

**Closed 2026-10-23: the runtime was the fix.** Intel asked in #38100 for a
retest on `2026.5.0.dev20261020`. Same 258V, driver 1005540, same two files,
one afternoon, `bare-probe.py --device NPU` on four venvs:

| OpenVINO | genai | `Say hello.` |
|---|---|---|
| 2026.3.1 (archived venv) | 2026.3.1.0 | `cohclclclcl…` |
| 2026.4.0 (fresh venv) | 2026.4.0.0 | `cohclclclcl…` |
| 2026.4.1 (`venv/`) | 2026.4.1.0 | `Hello! How can I assist you today?` |
| 2026.5.0.dev20261020 (`venv-nightly/`) | dev20261020 | `Hello! How can I assist you today?` |

Both `LFM2.5-1.2B-Instruct-int4-cw-ov` and `OpenVINO/LFM2.5-350M-int8-ov`,
all six probe cases each, on 2026.4.1 and the nightly. Through NoLlama on
2026.4.1: `Say hello.` → `Hello! How can I assist you today?` (10 tokens,
`stop`), `What is 2+2?` → `… 2 + 2 equals 4.` (31, `stop`), capital of
Norway → `Oslo` (3, `stop`), so the never-emits-EOS half went with it. The
two failing venvs ran the same day, so the box did not change. `venv/` had
been on 2026.4.1 since 2026-10-11 and nobody re-ran the two-minute probe.

**Lesson:** "retest when the NPU 4 firmware or the plugin's LFM path
changes" was the right trigger and the wrong reading of it — the NPU plugin
ships inside the OpenVINO wheel, so every OpenVINO patch release is that
trigger, and a "Last checked" is only as good as the runtime it names.
Re-run the probe when the stable venv moves, not only when a driver does.

## Qwen3.6-35B-A3B (Qwen3.5-MoE arch) on the NPU (2026-08-06)

Idea: with OpenVINO 2026.3 passing regression, put the new Qwen3.6-35B-A3B
INT4 export on the NPU — NPU coverage is the stated priority of the 2026.3
move, and an A3B MoE (3B active) looks NPU-sized on paper.

**Verdict:** doesn't load. Not a memory problem — an architecture-vs-plugin
incompatibility. Serve this model on GPU/CPU only until the NPU plugin
catches up.

**Why not:**
- Both `VLMPipeline` and `LLMPipeline` on NPU fail in ~3 s at shape
  inference, before compile, with
  `Check '!dim::is_empty(minus_one_dim)' failed ...
  reshape_shape_inference.hpp:357` on node
  `__module.model.model.language_model/aten::index/Reshape`
  ("Non-'-1' output dimensions do not evenly divide the input dimensions").
  The NPU's static-shape import can't reshape a boolean-mask `aten::index`
  in the Qwen3_5Moe language model. genai 2026.3.0.0-3277, 285K NPU
  ("AI Boost"), driver as of 2026-08-06.
- It is *not* the earlier commit failure: that was fixed (141 GB pagefile,
  33 GB iGPU shared-memory override) and this failure reproduces identically
  with memory to spare. Don't respond to this error by adding RAM/pagefile.
- Nothing NoLlama can patch: the export is Intel-toolchain-fresh
  (OpenVINO 2026.2 export, optimum-intel 1.27.0.dev0) and the failure is in
  OpenVINO's NPU plugin shape inference, upstream of anything we configure
  (`MAX_PROMPT_LEN` etc. never comes into play).

Re-evaluate if: a later OpenVINO release notes NPU support for Qwen3.5-MoE /
`Qwen3_5MoeForConditionalGeneration` (retest is one `--scan`-verified dir +
a 3-second load attempt), or Intel publishes an NPU-targeted export of this
family.

**Last checked:** genai 2026.3.0.0-3277, 2026-08-06, 285K. Not re-run on
2026.4: the export is not on the laptop. The retest is three seconds once it
is.

## `--model-name` / `--model-description` override flags (2026-08-06)

Idea: let the user set the name shown in the web UI and reported as the
model ID, since renaming the model folder appeared to do nothing. Raised by
Dmitriy Teteruk (issue #19) after converting Qwen3-Coder-Next himself and
wanting it to show up as something sensible.

**Verdict:** don't add the flags. Fix the rename and add `--scan` instead.

**Why not:**
- **The bug was ours, not the interface's.** `model_display_name()` called
  `os.path.realpath()` unconditionally, so on a junction (which is what
  `install.ps1` creates) the name came from the *link target* and the user's
  rename was silently discarded. Renaming a directory is already the naming
  interface — it needed no documentation, no flag, and no knowledge. It just
  had to work. Now it does: the given name wins, and the link is only
  followed when the directory name is generic (`model/`, `gpu-model/`).
- **A flag puts the cost in the wrong place.** It has to be discovered in
  `--help`, then threaded through the generated `start.ps1`, then kept in
  sync per slot (primary, GPU, whisper). The person most likely to need it
  is the person least likely to be editing launch scripts — the exact user
  who reported it.
- **Most of what a description would say is already on disk, and more
  reliably.** The IR's model-level `<rt_info>` records the real nncf
  weight-compression mode, group size, ratio and AWQ flag; `config.json`
  gives architecture, layer count, context and MoE expert counts. `--scan`
  reports those as facts. A hand-typed description would just be an
  opportunity to be wrong — a folder named `-int4-ov` holding int8 weights
  is exactly the confusion the feature would have entrenched.

**The one thing detection genuinely cannot do:** recover the *variant*.
`config.json` in an OpenVINO export has no `_name_or_path`, and
Qwen3-Coder-Next vs Qwen3-Next-Instruct are identical in architecture and
geometry — indistinguishable from the files. That's precisely why the
directory name must stay authoritative for naming instead of being
second-guessed by a heuristic.

Re-evaluate if: someone needs two directories with the same basename served
under different IDs (two quantizations of one model in one process). That's
a real case a rename can't express — but nobody has asked for it, and the
dual-slot routing (`_route_request`) would need work first anyway.

## `--cpu-model-dir` — a third generative slot in one process (2026-08-03)

Idea: add a third `DeviceSlot` so one NoLlama process could serve chat +
vision + coding at once (e.g. NPU chat, iGPU vision, CPU coder). Prompted by
a user question (Manuel Destouesse, email 2026-08-02) asking whether three
models could run simultaneously.

**Verdict:** works in principle, don't build it.

**Why not:**
- It adds a slot to serve the exact case we should be recommending *away*
  from NoLlama. CPU is the one device where Ollama is unambiguously the
  better tool (see the next entry) — so the feature's whole purpose is to
  do badly what a `ollama serve` next door does well.
- `_route_request` (`nollama.py:1142`) is built around exactly two
  generative slots: `for slot in (primary, secondary)` for explicit
  `model@DEVICE` selection, then a two-way heuristic (images → whichever
  slot is a VLM, text → the GPU if it holds an LLM, else primary). A third
  slot turns that heuristic into a policy question — with a coder model
  loaded, which slot gets an unlabelled text request? There's no good
  default, so it becomes config, which is the complexity we're avoiding.
- Memory-bound anyway on the target hardware. The NPU and iGPU both draw
  on system RAM, so three resident 4-bit models plus KV caches are
  competing for one pool on a 32 GB laptop. The device count was never the
  scarce resource.
- **Zero-code alternative already works:** two NoLlama instances on
  different `--port`/`--ollama-port` values, or the recommended split
  (NoLlama for NPU+iGPU, Ollama for the CPU model). Both are documented in
  README "When to use NoLlama, and when to use Ollama".

Re-evaluate if: a single-device machine ever needs three models on that one
device (the two-slot cap, not the device count, would then be the real
blocker) — or if OpenVINO's CPU path decisively beats llama.cpp, which
would reverse the entry below and with it this one's first argument.

## Recommending / building out NoLlama's CPU path (2026-08-03)

Recurring temptation: NoLlama already runs on CPU, the `--device CPU` path
is tested and works, and the desktop 285K benchmarks are respectable
(17.8 tok/s on Qwen3-8B INT4, faster than that box's iGPU *and* NPU). So
it's tempting to present CPU as a first-class NoLlama target and invest in
it — tool-calling on CPU is already enabled (`_tools_supported`).

**Verdict:** keep the CPU path as a working fallback, but recommend Ollama
for CPU-only users, and don't invest further in it.

**Why not:**
- Ollama's llama.cpp CPU backend is far more mature than our OpenVINO CPU
  path, `ollama pull` avoids the conversion/export problem entirely, and
  its tool calling uses per-model chat templates rather than our
  `render_tools_prompt` + `parse_tool_calls` regex approach. That parser
  already needs to recognize six native formats (Qwen3-Coder XML, Hermes,
  bare `<function=>`, Mistral, Llama, DeepSeek) precisely because models
  ignore our prompt — that's a maintenance treadmill Ollama doesn't have.
- ~~It contradicts the project's stated scope. NoLlama exists for the Intel
  **NPU**; GPU/CPU are explicitly provisional (README "Roadmap note"),
  kept only while OpenVINO is meaningfully faster. Advertising CPU dilutes
  the one claim nothing else makes.~~ *(Update 2026-08-04: the provisional
  stance is reversed — GPU/CPU are committed long-term, since no
  OpenVINO-class Ollama Intel backend is coming and most users run agents
  (OpenClaw) on GPU/CPU. This argument no longer applies; the entry's
  verdict still stands on the ecosystem-maturity argument above.)*
- Coexistence is free: Ollama keeps 11434, and NoLlama's port check
  (`nollama.py:2193`) already detects that and disables its own Ollama
  shim rather than failing. There is no integration cost to pay.

**Caveat — this verdict is not measured.** We have benchmarked NoLlama vs
Ollama on the Arc 140V iGPU (NoLlama ~1.6× faster on decode, 2026-06-16)
but **never on CPU**. `bench-results/` has `cpu-qwen3-at-CPU-*.json` for
NoLlama only. The recommendation above rests on ecosystem maturity and
scope, not on a throughput comparison.

Re-evaluate if: someone runs `benchmark.py --backend ollama` on CPU against
the same model/quantization and OpenVINO wins by a wide margin — that would
make CPU worth defending on the same measured grounds as the iGPU. Until
then, don't claim a speed verdict on CPU in docs or in replies to users.

## Putting the OpenVINO nightly stack in the default install (2026-08-15)

Qwen3.8-27B's Intel-published IR needs OpenVINO 2026.4.0-nightly plus an
openvino-genai nightly from 2026-08-14+. The obvious move is to bump
`requirements.txt` — the floors are already `>=`, so a one-line change to
`openvino>=2026.4.0.dev0` plus the nightly `--extra-index-url` would make
the model Just Work for everyone.

**Verdict:** don't. Nightlies live behind an opt-in `-Nightly` switch that
builds a separate `venv-nightly/`, and models that need them are hidden
from the menus unless it's passed.

**Why not:**
- `requirements.txt` is the reproducibility promise for every existing
  user. A nightly index resolves to a different build every day, so two
  people running the same `install.ps1` on the same commit get different
  runtimes — and one of them gets whatever broke last night. This is the
  same objection that kept Glimmer out of the installer (the "stack
  gate", now closed — 2026.3.1 shipped both models in a release): an installer that builds from a moving target promises
  reproducibility it can't keep.
- Intel marks the export itself EXPERIMENTAL / "not fully validated with
  OpenVINO". Shipping an unvalidated runtime to serve an unvalidated model
  compounds two unknowns for users who asked for neither.
- The nightly venv needs `transformers==5.2`, which is incompatible with
  the `<5` cap `requirements.txt` carries for the qwen3_next exporter. One
  venv genuinely cannot hold both stacks; forcing it would silently break
  Qwen3-Next conversions to enable one untested model.
- The cost of the split is small and already paid elsewhere:
  `scripts\New-OptimumVenv.ps1` established the second-venv pattern, and
  `start-template.ps1` now takes `-VenvName` so both runtimes coexist.

Re-evaluate when: OpenVINO 2026.4.0 ships as a **release** and genai's
qwen3_5 VLM support lands with it. At that point the nightly switch stops
being about Qwen3.8 (a plain `requirements.txt` bump serves it) and is only
worth keeping if a *new* pre-runtime model has taken its place. If none
has, delete `-Nightly` and `requirements-nightly.txt` rather than
maintaining an unused path.

**Update 2026-08-30 — the release arrived early, as 2026.3.1 (2026-08-26),
and the bump happened.** Its notes list Qwen3.8-27B and Muse-Glimmer-30B as
"functionally enabled"; both verified here on the Arc 140V with the
2026.3.1 wheels (Qwen3.8 3.6–4.8 tok/s, Glimmer ~2.5 tok/s, both correct),
so `requirements.txt` floors are now `>=2026.3.1` and both are back in
`models.json` — Qwen3.8 pinned to the repo's **`2026.3.1` branch**, because
its `main` branch is a 2026.4-toolchain export that segfaults the 2026.3.x
runtime at load (`revision` field in the registry, `--revision` in the
downloaders). `-Nightly` stays for now as the *testing* path — it is how the
LFM2-on-NPU-4 bug was shown to persist into 2026.5 the same day — not as a
way to ship models; nothing in the registry needs it.
## `--offload-ratio` on a discrete GPU that fits the model (2026-08-18)

Idea: the Arc Pro B60 has XMX, and TODONT/README already record offload as a
win on XMX hardware (140V: ratio 30 -> 10.8 GB resident @ 25.3 tok/s). A 24 GB
card should do better still.

**Verdict:** don't. On a card where the model fits, offload is a 5x loss.
Measured, Qwen3-30B-A3B int4 (15.2 GB) on a B60 (24 GB):

| | resident | `--offload-ratio 30` |
|---|---|---|
| decode | **50.8 tok/s** | ~10.5 tok/s |
| dedicated VRAM | ~15 GB | **3.2 GB** |
| host (shared) memory | - | **10.2 GB** |
| GPU copy engine | idle | **97%** |
| disk activity | - | **0%** |

**Why not:**
- **It is not streaming from disk.** Both disks sat at 0%. The offloaded experts
  live in the OS page cache and every token DMAs them across PCIe. The copy
  engine at 97% is the bottleneck, not storage.
- **A dGPU pays a bus hop that an iGPU does not.** On the 140V the "offloaded"
  weights sit in system RAM the GPU addresses directly, so the cost is memory
  bandwidth (~136 GB/s). On a discrete card it is PCIe against 450 GB/s of VRAM.
  **Memory topology is the axis, not XMX** - XMX is merely required. The earlier
  framing ("requires XMX", implying XMX is the qualifier) reads as an
  endorsement on any XMX card; it is not.
- **The resident/offload split did not track the ratio.** Ratio 30 left 3.2 GB
  of 15.2 GB resident (~24%), where the 140V measured 10.8 GB (~71%) at the same
  setting, with 21 GB of VRAM free and nothing forcing eviction. Either the ratio
  is a ceiling that a demand-driven expert LRU never fills, or it behaves
  differently on discrete hardware. Unresolved; would need runs at 50 and 90 to
  tell which.
- **Generation stopped being reproducible.** Under greedy decoding (temperature
  0) the same prompt returned 87, 1944, 1951, 1962 and 2040 tokens across five
  runs, four of them hitting the token cap, where the resident run returned 478
  every time. Varying length proves *something* varies; it does not prove the
  numerics are wrong. Flagged, not diagnosed.

Re-evaluate if: a later OpenVINO makes the split honour the ratio on discrete
hardware, or someone measures offload against `--device CPU` on a dGPU that
genuinely cannot fit the model. That second case is the only one where offload
on a dGPU might still be the right answer, and nobody has measured it.

**Last checked:** 2026-08-18, B60, OpenVINO 2026.3. Not re-run; needs the
B60, which now runs the nightly stack (N-007), so the next run there answers
this for 2026.5 as well.

## Bonsai 8B's Q1_0 GGUF through OpenVINO, now that the frontend reads it (2026-10-19)

Idea: openvino#38026 (merged 2026-09-25) taught OpenVINO's GGUF frontend
Q1_0, the binary 1-bit quantization `prism-ml/Bonsai-8B-gguf` ships as its
release (1.16 GB for 8B). NoLlama issue #49 (the upstream watcher) fired on
the merge. Test whether NoLlama can now serve it.

**Verdict (2026-11-26):** it runs now, and it is still not worth serving.
openvino.genai#4318 merged 2026-10-21; with `GGUF_READER="FRONTEND"` the
2026.5 nightly answers correctly on the B60. But it is nightly-only, opt-in
(the default legacy reader still fails), loses the prefix cache, takes almost
five minutes to load, and decodes slower than a Q4_K_M four times its size.
The 1-bit file buys disk, not speed.

**2026-11-26 rerun** [OBSERVED 2026-11-26, B60 box, driver 32.0.101.8976,
nightly openvino 2026.5.0-23715 (`b63f0947bd9`) / genai
2026.5.0.0-3588 (`135ea127dee`), `prism-ml/Bonsai-8B-gguf`
`Bonsai-8B-Q1_0.gguf`, `scripts/gguf-probe.py`, greedy, chat template on]:

| | `GGUF_READER=FRONTEND` | `GGUF_READER=LEGACY` (the default) |
|---|---|---|
| Bonsai-8B Q1_0, B60 | **correct** ("Oslo"; "1, 2, ... 10"). Load 285 s, TTFT 211 ms, **40 tok/s** | `IndexError: invalid unordered_map<K, T> key` |
| Bonsai-8B Q1_0, CPU (5950X) | correct, but load 469 s, **TTFT 315 s**, 30 tokens in ~18 min | same error |
| Control: Qwen3-8B Q4_K_M (4.68 GB), B60 | load 39 s, **47 tok/s** | not run |

- **Why the CPU crawls is not known.** The box had 8.9 GB of 32 GB free
  when it started, so swapping is one candidate, and the frontend
  unpacking Q1_0 into something wider is another [GUESS]. Settle it with
  peak working set from a run on an idle box before calling it a CPU fault.
- **No prefix cache, by design.** The PR says the frontend's graph is not
  accepted by `SDPAToPagedAttention`, so GGUF runs on the SDPA backend only
  and a `scheduler_config` is dropped with a warning [DOCUMENTED,
  openvino.genai#4318 description]. That alone rules it out for agent use.
- **NoLlama does not pass `GGUF_READER`**, so even on the nightly the server
  would hit the legacy reader's error. Not worth adding for one model on a
  nightly-only path.
- Not run: the laptop iGPU (3 GB free that evening) and the NPU.

Re-evaluate when the frontend becomes genai's default reader in a release.

**Why not, 2026-10-19 (before #4318)** [OBSERVED 2026-10-19, B60 box, release 2026.4.1 and nightly
2026.5.0-23394 (`972aa05b9b6`, 142 commits past the merge), Bonsai-1.7B-Q1_0
as the fast stand-in, Qwen3-0.6B-Q8_0 as the control]:

| | GGUF frontend (`load_by_framework("gguf")`) | genai `LLMPipeline(path.gguf)` |
|---|---|---|
| Q8_0 control | converts | **works**, release and nightly (answers "Oslo") |
| Q1_0, release | `tensor 'token_embd.weight' has unsupported type 41` | `IndexError: invalid unordered_map<K, T> key` |
| Q1_0, nightly | **converts** (5,848 ops) | same `unordered_map` error |

- **genai does not use the frontend.** `LLMPipeline` on a `.gguf` goes through
  genai's own GGUF reader, which never learned Q1_0. #38026 fixed a component
  genai does not call.
- **The frontend's graph is llama.cpp's, not genai's.** Inputs are
  `inp_tokens`, `inp_pos`, `self_kq_mask`, `inp_kv_idx` and 56 explicit
  `cache_k_l*`/`cache_v_l*` tensors — the shape llama.cpp's OpenVINO backend
  drives. Not stateful, no `input_ids`/`beam_idx`, so `LLMPipeline` cannot run
  it even after a `save_model`. Writing our own decode loop around it is the
  "not worth doing" kind: a second inference path for one model family.
- **Core does not auto-discover the frontend.** `ov.Core().read_model("x.gguf")`
  says the format is unsupported on both stacks, and
  `FrontEndManager().get_available_front_ends()` omits `gguf` although
  `openvino_gguf_frontend.dll` ships in the wheel. Only `load_by_framework("gguf")`
  reaches it. Easy to misread as "no GGUF support at all".
- **Re-quantizing from `prism-ml/Bonsai-8B-unpacked` with optimum-intel** would
  run, but at int4 it is ~4x the size and no longer the 1-bit model — the only
  reason to want Bonsai here. Not done.

The 2026-10-19 plan expected CPU first, because ternary on GPU waits on
openvino#38076 (sub-byte `Concat` segfault). It came out the other way round:
Q1_0 is binary, not ternary, and the B60 ran it.

**Last checked:** 2026-11-26, as above.

## Measuring context decay by recalling a fact from the first message (2026-10-19)

Idea: the obvious decay test. Plant a secret in the opening message, grow
the conversation, ask for the secret at turn 1, 5, 10, 20; if the answer
survives, the model has not decayed. It is what T-047's `decay-probe.py`
shipped with as `recall`, and it is what most "needle in a haystack" demos
are.

**Verdict:** keep it as one probe among several; never let it be the
evidence for "no decay".

**Why not** [OBSERVED 2026-10-14..19, B60, OpenVINO 2026.4.1, driver
32.0.101.8805]: it passed flat for every model that could run at length --
Qwen3-8B to 32k, LFM2.5-24B-A2B to 32k, Qwen3-Coder-30B-A3B to 88k -- in
both the conversational and the token-matched cold arm. A probe nobody
fails cannot tell "no decay" from "cannot see decay". The first message is
the easiest thing in a context to retrieve (it sits next to the attention
sink and has no look-alikes), and the failure that motivated T-047 -- a
Phi-3.5-mini reply built from the wrong turn -- is a *middle*-of-history,
*interference* failure the first-message probe cannot express.

What replaced it as the evidence: `ticket`, one near-identical "ticket T*k*
got build number N" note per padding turn, asked for the one halfway back.
That passed flat too on the same models, so the honest claim in
`docs/BENCHMARKS.md` is "no decay on exact retrieval", and calibration --
which drops probes a model fails *cold* -- still has no counterpart that
flags a probe nobody fails *hot*. The only demonstration so far that the
probes can fail at all is Phi-3.5-mini, and that was a runtime bug
(`docs/dev/models.md`), not decay.

## Retrying a failed reload at a smaller KV pool (2026-10-27)

**Tried:** nothing built; rejected at design time in T-046. The idea: when an
idle-unload reload's CB pipeline fails to allocate its pool, retry the CB
build at `AUTO_KV_MIN_GB` before falling back to the plain pipeline, so a
machine that filled up since startup keeps prefix caching.

**Verdict:** no. A failed reload reports why (`/health` `reason`) and the next
request retries at the normal size.

**Why not:**
- The incident it was meant for would not have been saved by it. On
  2026-10-12 (140V, Qwen3-8B, 7 GB pool, 8.6 GB of 31.5 GB RAM free) the
  plain pipeline, which needs no pool, failed as well: the machine was out of
  memory, not the pool [INFERRED from the first request's 500; the log was
  not kept]. A smaller pool moves the failure and adds a third load attempt
  to every request.
- A second CB build follows a constructor that died mid-allocation. Whether
  that USM is fully released first is untested, and stacking another
  allocation on it is the riskiest order to find out in.
- The slot would come back with a pool that differs from startup's, which
  `/health`, prewarm and the capacity line all treat as fixed per run
  (`_resolve_kv_pool` sizes from the total budget for exactly that
  stability). Inherited weirdness, Tommy's words.

## A second serving backend on optimum-intel's python runtime (2026-11-08)

**Tried:** `OptimumSlot`, about 300 lines in `nollama.py`, plus
`NEEDS_OPTIMUM`, `--backend auto|genai|optimum`, `scripts/New-OptimumVenv.ps1`
(transformers and optimum-intel from git `main`) and its `venv-optimum/`.
It served, through `OVModelForCausalLM`/`OVModelForVisualCausalLM`, the
architectures that optimum-intel could export before openvino_genai could
run them. Live 2026-08 to 2026-11; cut in N-033.

**Verdict:** no. Every model runs on openvino_genai; a model genai cannot
run is not served.

**Why not:**
- It never kept a tenant. Muse Glimmer left on 2026-08-18 when Intel's
  VLM-shaped export ran on VLMPipeline (~14 tok/s on the B60 against 8-11 on
  this backend). `nemotron_h`, the model it was being kept for, left on
  2026-11-03: the optimum-intel#2085 export runs on bare LLMPipeline and
  through the server on CPU, iGPUs and the B60 (T-056), while this backend
  failed to load it on the B60's main venv. Nothing in `models.json` used it.
- It was a worse path for everything it ran: text-only even for VLM-shaped
  exports, no prefix cache, no prewarm, no `--offload-ratio`, no NPU, and
  on 2026.3 it computed garbage on every Intel GPU (openvino#37419) where
  the genai path was fine.
- It tracked transformers `main`, which broke `generate()` for text-only
  models in `5.16.0.dev0` (the old T-017). Keeping it meant chasing that.
- Genai has caught up with optimum-intel's exports within weeks both times,
  and `bare-probe.py` answers "does genai run this" in minutes.

**Re-evaluate if:** a model we want exports through optimum-intel, runs
through `OVModelForCausalLM`, and has failed on bare openvino_genai for more
than one release. Recover the code from git (`git log -S OptimumSlot`); the
last version is the parent of the N-033 commit.

## Running Intel's WWB tool from an export venv (2026-12-07)

**Tried:** `pip install --no-deps` of `whowhatbench` (openvino.genai
`tools/who_what_benchmark`, master `349f671`) into the 285K's
`venv-nemotron-main-nightly`, to give optimum-intel#2175 the before/after
similarity number its reviewer asked the contributor for.

**Verdict:** not worth doing in a venv we export from. Removed again.

**Why not:**
- It does not import without its dependencies (`pandas` is the first
  miss), and the dependency list is the whole multimodal stack: diffusers,
  opencv, librosa, speechbrain, torchaudio, lpips, vocos, decord, exact
  pins on pillow/peft/timm/soundfile.
- It pins `transformers<=5.13.0`. The bisect venv is on 5.15.1 because that
  is what #2136 was measured on; installing WWB with its dependencies
  would move the one variable the bisect held still.
- Its default dataset has no long prompts (Intel, on #2136, 2026-12-07),
  so it would not have shown this bug anyway. Our needle does.

**Re-evaluate if:** an upstream reviewer asks *us* for a WWB number. Then
give it its own venv, and generate the reference on a box with RAM to
spare: the PyTorch reference for a 16k prompt needed the prefill fed in
1024-token pieces on CPU (T-056).

## Earlier thinking sent back as `<think>` in content (2026-12-09)

**Tried / considered:** two ways of handing a model its earlier thinking.
One is to keep a client's leading `<think>…</think>` in assistant history
content. The other is to have the server put `reasoning_content` back into
content as `<think>`, the shape our own `--think-in-content` replies used.

**Verdict:** no. The text goes to the model's own chat template as
`reasoning_content` (`_history_reasoning`), and `_strip_history_think` keeps
stripping a leading think block from content.

**Why not:** Glimmer read a `<think>` block in an assistant turn as
transcript and called a clean follow-up "garbled nonsense" [OBSERVED
2026-08-13]. Its native form for earlier thinking is a separate
`assistant to=self` message, which only its template knows how to write.
The templates also differ on which turns keep it. Glimmer keeps every
turn. Qwen3 and Qwen3.5 keep only the turns after the last user message.
Qwen3-Coder keeps none [OBSERVED 2026-12-08, genai 2026.5.0
`Tokenizer.apply_chat_template`]. Content-as-`<think>` would force one
policy and one syntax on all of them.

**Also not:** rendering the roles for a VLM slot on every turn. It is done
only when the history carries thinking the template keeps
(`render_roles_prompt`). Qwen3-VL Instruct's template has no such field.
Qwen3.8's and gemma-4-E4B's do not render in genai's minja at all
[OBSERVED 2026-12-09, B60]. For those models a roles render would change
the prompt shape and carry no thinking.
