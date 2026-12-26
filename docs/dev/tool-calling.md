# Tool calling / agent turns

Read this before touching `tools` handling, `render_tools_prompt`,
`parse_tool_calls`, or the SSE heartbeat.

## Where it works

**GPU/iGPU + CPU**, on both LLM and VLM slots. VLM tool turns — including
images alongside tools — landed 2026-08-18; they are buffered like LLM tool
turns and generated through the VLM pipeline.

Gated by `_tools_supported`, i.e. `device_name in ("GPU","CPU")`. The
**NPU is excluded**: it has a hard prompt cap and small NPU-class models
can't drive agent loops, so when the NPU serves the request we ignore
`tools` and answer as plain chat. `/api/show` advertises the `tools`
capability only for GPU/CPU slots, so Copilot won't offer NPU models for
agent mode.

CPU is viable for agents on strong desktops (e.g. Core Ultra 9, many
cores) where prefill can beat a weak iGPU.

## How a turn works

Tool specs from the request's `tools` array are rendered into a system
prompt (Qwen3-Coder native format); the model's emitted call is parsed back
into OpenAI/Ollama `tool_calls`.

**That one dialect is spoken to every model** — tool list, the model's own
prior calls, and tool results (as `user` turns in `<tool_response>`).
A result carries its tool's name (`<tool_response name="read_file">`) when the
client sends one. Exception: templates that
test `startswith('<tool_response>')` (Qwen3, Qwen3.5, Qwen3.8) get the bare
tag, because a named one reads as a new user question there and the running
chain's thinking is dropped (`_wants_bare_tool_tag`).
`--tool-template native` (experimental, OpenAI endpoint, genai LLM slots)
renders the model's own `chat_template.jinja` instead: LFM2.5 gets
`List of tools: [...]`, Pythonic call history and a `tool` role; Qwen3 gets
Hermes JSON. Rendered with sandboxed jinja2 directly, because transformers
4.57 cannot load LFM2.5's tokenizer config and genai's
`apply_chat_template(tools=)` rendered its history as generic JSON
[OBSERVED 2026-09-23]. Whether this changes agent verdicts is T-036's A/B.

`parse_tool_calls` recognizes several native formats, because a model often
ignores our prompt and falls back to whatever it was trained on:

- Qwen3-Coder XML
- Hermes JSON-in-`<tool_call>`
- bare `<function=>` with no wrapper (Qwen2.5-Coder native)
- Mistral `[TOOL_CALLS]`
- Llama `<|python_tag|>`
- DeepSeek `<｜tool▁calls▁begin｜>` blocks
- **LFM2.5 `<|tool_call_start|>[name(arg='v')]<|tool_call_end|>`** — a Python
  list, not JSON, parsed with `ast` and never `eval` (`_pythonic_calls`).
  Liquid's models write Pythonic calls by default, and without this a model
  that calls tools correctly reads as one that only talks: LFM2.5-8B emitted
  every call and the agent probe reported "never called a tool"
  [OBSERVED 2026-09-23]
- bare-JSON fallback

**When nothing parses, the markup is stripped before the text is shown**
(`_strip_tool_markup`). The gate holds from the first opener to the end of the
turn, so an opener that never becomes a call used to reach the user verbatim —
a real session rendered two bare `<tool_call>` markers into the assistant's
reply [OBSERVED 2026-09-23, Qwen3-14B]. The prose is kept, the markers go, and
a held block that was *only* markup emits nothing.

### Damaged Qwen-XML calls (2026-12-15)

`_xml_calls` scans for the XML form instead of matching it with one regex.
All of these came from Muse Glimmer on the B60, bench rounds nl15 and nl16
[OBSERVED 2026-12-10 to 2026-12-12]:

- **Markup inside an argument.** An agent editing NoLlama writes tool calls as
  file content. `_param_end` takes the `</parameter>` that a tag follows and
  that balances the openers inside the value, not the first one.
- **No closing tag at all.** Taken as a call only when it is finished: a
  declared tool, every `required` parameter present, nothing but closing tags
  after it. A call cut in the middle of a value stays text, because running
  half a `write` is worse than reporting none.
- **Runaway closing tags.** One good call, then `</function></code></parameter>`
  to `max_tokens` (14 minutes a time). `_junk_tail` sees 60 closing tags with
  no word between them and `_sse_tool_stream` stops the generation. The call
  before the run is kept. Streamed turns only.

See `render_tools_prompt` / `parse_tool_calls`. Tests:
`tests/test_tool_call_damage.py`.

Client surfaces: Copilot Chat 0.53+, OpenCode and Zed hit
`/v1/chat/completions` (delegates to `chat_completions`); `/api/chat` is
also handled (pre-0.53 Copilot, Open WebUI).

## Token-streamed, gated at the tool-call opener (since 2026-08-30)

Tool-enabled turns on `/v1/chat/completions` **stream**. `_sse_tool_stream`
consumes the token seam (`stream_tokens`, or `stream_vlm_tokens` on a VLM
slot) and runs each chunk through two filters:

- `_ThinkSplitter` — `<think>…</think>` spans go out as
  `delta.reasoning_content`, everything else as `delta.content`. Tags can
  straddle chunks, so a possible tag prefix is held for one chunk. Some
  templates (Qwen3.5, Qwen3.8) open the block *in the prompt*, so the model
  emits only `</think>`; `_prompt_preseeds_think` renders one dummy turn
  through the loaded pipeline's tokenizer at load time and the splitter then
  starts inside a block (`slot.think_preseeded`). It must use the pipeline's
  own tokenizer — a fresh `ovg.Tokenizer` on an IR newer than the runtime
  segfaults (2026.3.0 + Qwen3.8 main-branch IR, 2026-08-30).
- `_ToolCallGate` — answer text passes through until the first opener of
  any syntax `parse_tool_calls` understands (`<tool_call>`, `<function=`,
  `<atem:function_calls>`, `[TOOL_CALLS]`, `<|python_tag|>`, the DeepSeek
  marker); from there the turn is held. An answer whose first non-blank
  character is `{`/`[` is held whole (the bare-JSON fallback has no opener).

When generation ends, `parse_tool_calls(gate.held, tools)` produces the
structured `tool_calls` deltas and `finish_reason: "tool_calls"` (`"length"`
when `max_tokens` was hit, see below); an opener
that never became a call is released as content. Only the held text can
contain a call — nothing past an opener was ever released — so the
pre-opener text is never re-sent.

Why it was buffered before, and why that hurt: a structured `tool_calls`
delta needs the whole block parsed, and the simple way to guarantee that was
to buffer the turn. But agent clients send `tools` on **every** request, so
they never saw a live token — OpenCode showed a "Thinking" spinner until the
turn ended (issue #36). Reasoning also has to travel as `reasoning_content`
for those clients to render it live (OpenCode decodes exactly that field,
anomalyco/opencode#35283); the web UI folds the field back into `<think>`
tags (`appendDelta` in `app.js`) so its renderer is unchanged.

`--think-in-content` restores the old wire shape (tags inside `content`) for
a client that turns out to depend on it. The **Ollama surface is
unchanged**: `/api/chat` keeps `<think>` in content and still emits a
tool-enabled turn as one buffered ndjson line.

Two layers of test, and they cover different halves. `scripts/agent-loop-test.py`
runs the **round trip against real weights**: stream a turn that ends in
`tool_calls`, send the conversation back with a tool-call-only assistant
message (`content: null`) plus a `tool` result, stream the second turn, and
check the model actually used the result. That second-turn history is the
shape that broke Zed (#24) and the one `prepare_messages_for_tools` re-renders
every turn — nothing else exercises it. Point it at a running GPU/CPU server:
`python scripts/agent-loop-test.py http://127.0.0.1:8000` (verified 2026-08-31,
Qwen3-8B on an Arc 140V).

Tests: `tests/test_stream_tools.py` drives the real `_sse_tool_stream` with
a fake seam (fuzzed chunkings, keep-alives, false alarms, bare JSON, errors,
legacy flag) — no model needed.

## `length` wins over `tool_calls` (since 2026-12-15)

A turn that hit `max_tokens` reports `length` even when a call parsed, and the
calls are still sent. Before, the client could not tell that a turn was cut.
What the clients do with it, read in their source 2026-12-15, not run:

- **OpenCode** (dev branch) runs the calls that are complete and then continues
  with a note to the model about the output limit.
- **Copilot Chat** hands tool calls on only for `tool_calls` or `stop`. A cut
  turn is reported as cut and the call is not run. That is how it treats
  OpenAI's own API too.
- **nopilot** handles `length` with calls.

## Heartbeat — why it exists

A slow prefill on a big agent prompt trips client idle watchdogs
(Copilot aborts with no output after ~120s). So:

- every SSE consumer (`_sse_stream` behind `stream_llm`/`stream_vlm`, and
  `_sse_tool_stream`) turns the seam's `None` marker — `HEARTBEAT_SECS` of
  silence — into an empty-content delta, which resets content- and
  byte-based client watchdogs alike and is a no-op for message assembly.
- `_sse_tool_stream` also sends one when `HEARTBEAT_SECS` pass with tokens
  arriving but nothing going out, which is what a held call block looks
  like. Before that, a long call (a whole file for a `write`) was minutes
  of silence. [OBSERVED 2026-10-06, #51, 140T, Qwen3-Coder-30B-A3B]
  OpenCode gave up on a 55k-char turn whose call ran to ~3800 tokens and
  resent it every 6–7 minutes. The server did not notice it had left, because
  it wrote nothing, so each dead generation ran to the end holding the lock
  and the retry queued behind it. Greedy decoding wrote the same call
  every time, so it never ended. The ping also finds a departed client:
  [OBSERVED 2026-10-06, 140V, Qwen3-1.7B] a client that closed 10 s into a
  held `write` call was logged gone at 15.0 s and 508 tokens. Before, it
  would have run to the end of the call.

Big agent prompts (some agent clients ship ~21k-token system prompts; OpenCode ~8k) prefill slowly
on weak iGPUs — ~6 min TTFT on the desktop 285K Xe-LPG. Mitigations: a
smaller coder model, CPU on strong desktops, trimming the client's tool
set, and the keep-alive above so turns complete instead of aborting.

OpenVINO **can't cancel a blocked prefill**, so an aborted client leaves
the generation churning — another reason to keep clients connected via
heartbeat. (Same root cause as the `/v1/cancel` caveat: cancel relies on
OpenVINO invoking the streamer callback.)

### The heartbeat hides a hang, so a watchdog looks for one (2026-12-15)

[OBSERVED 2026-12-11, Glimmer on the B60] a generate call never produced a
token. One thread ran at a full core for over six hours and the driver did not
reset. Every request queued behind it got keep-alives and looked alive.

`_stall_watchdog` checks every 15 s how long the running streamed generation
has been silent, counted from when it took the lock. Past `--stall-timeout`
(1800 s, 0 = off) `_check_stall` sets the slot to `error` with the reason in
`/health`, and every waiting stream ends with an error. It is a thread because
the client may have left long before. Python cannot stop the native call, so a
restart is the cure; if a token comes after all, the slot goes back to `ready`.

The limit must exceed the longest prefill on the machine. Blocking
(non-streamed) generations are not watched: they show no progress to judge by.

### Overlapping requests: OpenCode sends two per turn (2026-09-11)

OpenCode fires a small **title** request (~2k chars, `agent=title` in its
log) in the same second as the turn's **build** request (30k+ chars). They
serialise on the slot lock, so the build request waits out a whole title
generation before its cold prefill even starts — a turn on a slow iGPU can
sit for a minute with nothing but keep-alives. That is by design of the
client and only costs latency.

What it exposed was ours [OBSERVED 2026-09-11, Qwen3-8B on the 285K iGPU,
OpenCode 1.18.30 in Docker]: with one shared cancel flag per slot, the
title request's `finally` set the flag *after* the build request's worker
had taken the lock and cleared it, so the build request died at its first
token — `0 tokens ... (cancelled)` in our log, `step_finish reason=unknown`
with zero tokens in OpenCode's, and OpenCode immediately re-sent the turn.
Same shape on ktecho's B390 in issue #40 (29 s there, 155 s here: the
difference is prefill speed). Fixed by giving every request its own cancel
token (`stream_tokens`, `tests/test_cancel_token.py`); the slot flag now
only names the active request's token for `/v1/cancel`. TODONT has the
post-mortem of the defence that did not work.

Note the "minutes of prefill" worry does not generalize: on the B60 class,
33k tokens prefill in ~9s on the plain pipeline.
