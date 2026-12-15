# API and clients

## Usage

```powershell
# Auto-detect (picks best device)
python nollama.py

# Force a specific device
python nollama.py --device NPU
python nollama.py --device GPU
python nollama.py --device CPU

# Dual mode: NPU chat + GPU vision
python nollama.py --model-dir model --gpu-model-dir gpu-model

# Different port
python nollama.py --port 9000

# Change the default idle-unload timeout (default is 1800 = 30 min)
python nollama.py --idle-timeout 600     # unload after 10 min idle
python nollama.py --idle-timeout 0       # never unload — keep models loaded forever

# Log every inbound API request (method, path, User-Agent, body) — handy when
# wiring up a new agent client and you need to see exactly what it sends
python nollama.py --debug

# Report a real Ollama version on /api/version so VS Code's Ollama client
# accepts the server (needed for VS Code Copilot Chat in Ollama mode)
python nollama.py --vscode-compat

# Prefix (KV) caching is ON by default for GPU/CPU LLM slots — a repeated prompt
# prefix is prefilled once, not every turn (big win for agent loops, ~47x on a
# cached turn). The pool is auto-sized per device from its memory budget and
# the model's KV geometry (a third of what the weights leave free, floor 2 GB,
# cap ~64k tokens' worth) — the startup log shows the chosen size and its
# token capacity. Pin the size, or disable caching:
python nollama.py --cache-size-gb 4     # pin the KV-cache pool (skips auto-sizing)
python nollama.py --no-prompt-cache     # disable prefix caching

# Pre-warm the cache at startup so the FIRST agent turn is fast too (not just
# turn 2+). The file auto-populates from the first big prompt served, so the
# workflow is: run once, then restart with --prewarm to skip the cold prefill.
# With --idle-timeout 0 this is automatic (as prewarm-<port>.json; opt out
# with --no-prewarm) — combining --prewarm with idle unload gets a warning,
# because the warmed cache is thrown away when the model idle-unloads.
python nollama.py --prewarm prewarm.json

# What models do I actually have? Reports each model directory's real
# contents — no server started, no model loaded.
python nollama.py --scan
python nollama.py --scan D:\models      # search somewhere else
```

### What have I got? (`--scan`)

`--scan` answers that from the files on disk rather than from what a folder
is called:

```
  C:\Users\you\models\Qwen3-30B-A3B-int4-ov
    Name in API/UI : Qwen3-30B-A3B      (from directory name)
    Kind           : LLM (text)
    Architecture   : Qwen3MoeForCausalLM / qwen3_moe
    Weights        : INT4 (asymmetric, group size 128)   15.2 GB on disk
    MoE            : 128 experts, 8 active per token
    Geometry       : 48 layers, 40,960-token context, 96 KB/token KV
    Exported with  : OpenVINO 2026.0.0, optimum-intel 1.27.0.dev0, transformers 4.57.6
    Prefix caching : yes — 48 fused SDPA ops
    Agent mode     : tool calling on GPU/CPU; never on NPU (hard prompt cap)
    Integrity      : weights complete
```

The precision comes from the IR's own `nncf` record, not the directory name
— a folder called `-int4-ov` can contain anything, and `--scan` reports what
the weights actually are (including partial quantization and AWQ). It also
runs the truncation check, so it's the quickest way to tell a bad download
from a bad model.

**`Prefix caching` is the one line that can save you a download.** Caching is
built by rewriting the fused `ScaledDotProductAttention` nodes in the
language model's IR, so an export that traced attention decomposed into
matmul+softmax cannot cache at all, and says so:

```
    Prefix caching : NO — no fused SDPA op in the language model, so the
                     caching backend cannot be built and this IR runs on
                     the plain pipeline. An export defect — re-export fixes it.
```

Nothing in a model's name, size, precision or geometry reveals this, and
until you see it you have no way to know: Intel's own
`OpenVINO/gemma-4-E4B-it-int8-ov` had the defect while its two siblings did
not (openvino.genai#4343; fixed in Intel's 2026-09-17 re-export, which in
turn needs a 2026.4+ runtime). On a `NO` model every turn re-prefills the whole
prompt — fine for one-shot vision, wrong for an agent loop.

Don't read the count as "one per layer". That holds for dense models, but
hybrids emit one node per *attention* layer: Qwen3.5-4B shows 8 for 32
layers because it interleaves linear attention every fourth layer, and it is
perfectly healthy. **Any count above zero can cache.** NPU slots never
cache regardless — they keep the plain pipeline by design.

**To rename a model,** rename its directory: that name is what the web UI
shows and what clients request as the model ID. There's deliberately no
`--model-name` flag — see `TODONT.md`.

**The KV pool sizes itself.** The pool must hold the whole conversation:
bytes-per-token scale with the model's layer/head geometry (~56 KB/token
for a 7B coder, ~96 KB/token for Qwen3-Coder-30B). Too small doesn't just
evict cache — generation on a big agent prompt **fails outright**
(`Got unfinished GenerationStatus`, see issue #21). So NoLlama sizes the
pool per device at load: a third of what the weights leave free in the
device's memory budget, floored at 2 GB and capped at ~64k tokens of the
model's geometry (enough for a big agent system prompt plus a long
session). It's a ceiling the cache grows into, not an upfront allocation
— and the fraction leaves RAM for the compilers and tests an agent runs
on the same machine. The startup log shows the chosen size and its token
capacity; `--cache-size-gb N` pins it when you know better (e.g. whole-book
contexts). The preflight still warns when agent prompts would exhaust the
pool, and when model + pool exceed the device budget entirely. On Core
Ultra iGPUs that budget is ~half of system RAM by default — raise it with
Intel Graphics Software's "Shared GPU Memory Override" (driver 101.6987+).
**Run Intel Graphics Software as Administrator** for that: unelevated, the
toggle is greyed out and the app crashes when you try it, on two different
Core Ultra machines so far ([#38](https://github.com/aweussom/NoLlama/issues/38)).
If the slider will not stick either, the README has the registry value it
writes, which can be set by hand.
Per-request log lines include TTFT, so a prefix-cache hit (sub-second) vs
a cold prefill (seconds-to-minutes) is visible directly; `/health` reports
the cache config (`prompt_cache_info.auto`, per-slot `kv_pool_gb`) and
each slot's last TTFT.

### Idle unload

NoLlama frees model memory after **30 minutes of inactivity by default**
(an 8B INT4 model holds ~5 GB of RAM; a VLM another ~3 GB). The next
request automatically reloads the model — the client just sees a slow
first response (~30-60s for an 8B model on NPU). The web UI shows
"Reloading model..." while it waits.

Change with `--idle-timeout <seconds>`. Use `0` to keep models loaded
forever (the old behavior) — recommended for agent use: it also
auto-enables `--prewarm`, and the warmed prefix cache survives (an idle
unload discards it until the next restart, which is why mixing
`--prewarm` with idle unload prints a warning).

`/health` reports `idle_unloaded` slots; the overall status stays
`ready` because requests can still be served (with a reload).

### When a generation hangs

If a streamed generation goes **30 minutes without a single token**, NoLlama
treats it as hung: the slot's status in `/health` becomes `error` with the
reason, and clients waiting on it get an error instead of endless
keep-alives. Restart NoLlama to recover. Change the limit with
`--stall-timeout <seconds>`, `0` turns it off. Keep it longer than your
slowest prefill: a big agent prompt on a weak iGPU can take many minutes
before its first token.

### Repetition penalty (`nollama.ini`)

NoLlama applies a **repetition penalty of 1.05** to every request unless the
client sends its own. It is the one generation setting with a non-neutral
default, so it is worth knowing it exists.

The penalty down-weights tokens that have already appeared, making the model
less likely to pick them again. It is the main defence against degeneration
— a phrase repeating verbatim, a list that never ends, or a thinking model
spiralling inside `<think>` until it burns the whole token budget.

The cost is that **some text is supposed to repeat.** Code is the clearest
case: a variable named eight times must be named eight times, and `return`,
`if` and `self` recur constantly. Penalising them nudges the model toward a
synonym or a subtly altered identifier. JSON keys, tables and any format
with required repetition have the same problem. That is why NoLlama uses
1.05 rather than Ollama's 1.1, which is known to degrade code output.

| Value | Effect |
|---|---|
| `1.0` | off — nothing discouraged, loops possible |
| **`1.05`** | NoLlama's default: loop insurance with little distortion |
| `1.1` | Ollama's default; noticeable, hurts code |
| `1.2`+ | heavy; visibly avoids correct repeated words |

**It scores the prompt, not just the output** [OBSERVED 2026-09-01 — the
bounds assertion below fires on a *prompt* token before any generation].
With a large agent system prompt, every word already in the prompt starts
slightly disfavoured in the answer — which is the same setup where the
answer most needs to reuse identifiers from the prompt verbatim. If you are
driving a coding agent and the model keeps renaming things, this is the
first knob to try at `1.0`.

To change the default, copy `nollama.ini.example` to `nollama.ini` (beside
`nollama.py`, gitignored) and edit `[generation] repetition_penalty`.

Per-request overrides always win: OpenAI clients send `repetition_penalty`,
Ollama clients `options.repeat_penalty`. Note the real OpenAI API has no
`repetition_penalty` field — it has `frequency_penalty`/`presence_penalty` —
so most agent tooling never sends one and quietly runs on the default.

**Automatic exception on some vision models.** A few VLM exports encode
image placeholders as token ids outside the model's vocabulary, and the
repetition-penalty transformer asserts when it walks them
(`input_ids token out of bounds`). NoLlama detects this on the first image
turn, warns once, and serves that slot's image turns with the penalty off;
text turns on the same slot keep it. The practical effect is that image
descriptions from such a model have a slightly higher chance of repeating
themselves. `OpenVINO/Phi-3.5-vision-instruct-int4-ov` is the known case,
filed upstream as openvino.genai#4405.

### Sampling is reproducible unless you send a seed

`temperature` above 0 samples, but the runtime seeds its random generator
with 0 unless told otherwise, so **the same request returns the same text
every time**. Benchmarks rely on that. To get a different sample, send a
seed: OpenAI clients `seed`, Ollama clients `options.seed`. The same seed
gives the same text again; a different seed usually gives different text.
On a predictable prompt several seeds can land on the same answer, which is
the model being confident, not the seed being ignored. Before 2026-10-25
the seed was accepted and ignored (T-049).

A client that cannot vary the seed per request (one fixed request body for
a whole agent session) can start the server with **`--random-seed`**: a
request that samples and sends no seed then gets a fresh seed every time.
A seed the client does send still wins, and greedy requests are untouched.
It is off by default, so the paragraph above stays true unless you ask.
`/health`'s `provenance.random_seed` says which mode the server is in.

One exception, from the runtime, not NoLlama: **with prefix caching on
(the GPU/CPU default), the first request for a new prompt can differ from
its repeats at the same seed.** The cached prefix is numerically a hair off
the freshly computed one, and sampling amplifies that. Bare openvino_genai
on CPU: 2 of 6 new prompts differed on the first call with the cache on,
0 of 6 with it off [OBSERVED 2026-10-25, Qwen3-1.7B int4, genai 2026.4.1,
laptop]. Through the server on the 140V GPU it also showed with
`--no-prompt-cache`, 1 of 4 prompts, so the cache may not be the only
source there [OBSERVED 2026-10-25, n=4]. If you need exact repeats, throw
away the first answer, or run with `--no-prompt-cache` on CPU.

## API

Standard OpenAI `/v1/chat/completions`. Works with any OpenAI client.

### Text chat

```bash
curl http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"messages":[{"role":"user","content":"Hello!"}]}'
```

### Image (VLM, requires GPU with vision model)

```bash
curl http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "messages":[{"role":"user","content":[
      {"type":"text","text":"What is in this image?"},
      {"type":"image_url","image_url":{"url":"data:image/jpeg;base64,..."}}
    ]}]
  }'
```

### Local file shortcut

When client and server are on the same machine, skip base64:

```python
{"type": "image_url", "image_url": {"url": "file:///C:/path/to/image.jpg"}}
```

**Note:** `file://` URIs only work locally. Remote clients must use base64.

### Streaming

```bash
curl -N http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"messages":[{"role":"user","content":"Tell me a story"}],"stream":true}'
```

#### Token usage

Every non-streaming reply carries real `usage` counts:
`prompt_tokens`, `completion_tokens` and `total_tokens`. The counts come
from the runtime itself, so they include the chat template and, on a vision
model, the image tokens. For a stream, send
`"stream_options": {"include_usage": true}` and the last chunk before
`[DONE]` has `usage` and an empty `choices` list, as OpenAI does it. A
runtime that reports no counts returns `-1` in every field rather than a
made-up number. Before 2026-09-29, every reply returned `-1`.

With prefix caching on (the default on GPU and CPU), `usage` also carries
`prompt_tokens_details.cached_tokens`: how many prompt tokens came from the
cache instead of being prefilled. That count is the runtime's own and needs
OpenVINO GenAI 2026.5.0 or newer. On an older runtime, or on the NPU, the
field is absent rather than `0`. The count is in whole KV blocks, so a full
repeat shows slightly less than `prompt_tokens`: 4,544 of 4,558 in our test.

#### Reasoning comes back as `reasoning_content`

Thinking models' `<think>…</think>` spans are **not** in `content`. Streaming
chunks carry them in `delta.reasoning_content` (the field OpenCode, Zed and
other OpenAI-compatible agent clients render as live thinking), and the
non-streaming reply in `message.reasoning_content`; `content` is the answer
only. An empty think block (a `/no_think` turn) is dropped.

```json
{"choices":[{"delta":{"reasoning_content":"The user wants"},"finish_reason":null}]}
{"choices":[{"delta":{"content":"Oslo"},"finish_reason":null}]}
```

Tool-enabled turns stream too: reasoning and any prose before the call arrive
token by token, then the parsed `tool_calls` delta and
`finish_reason: "tool_calls"`. A turn cut by `max_tokens` ends with
`finish_reason: "length"`, also when it carries tool calls: the calls in it
are complete, but the model may not have been done. Start the server with `--think-in-content` to
get the pre-2026-08-30 shape (tags inside `content`) for a client that
depends on it. The Ollama API (`/api/chat`) is unaffected either way.

#### Sending earlier thinking back

Send an earlier assistant turn back with its thinking in `reasoning_content`,
as you got it. Ollama's and OpenRouter's name, `reasoning`, is read too.
NoLlama hands it to the model's own chat template, which puts it in the
model's native form and decides which turns keep it:

| model | thinking kept from |
|---|---|
| Muse Glimmer | every earlier turn, on its `to=self` channel |
| Qwen3, Qwen3.5 | the turns since the last user message, i.e. inside the current tool chain |
| models that do not think (Qwen3-Coder, Qwen3-VL Instruct) | none |

Do not put it back into `content` as `<think>…</think>`. A leading think block
in assistant content is stripped, because Glimmer reads one there as a
garbled transcript. On a vision model the roles are rendered through the
template only when the history carries thinking the template keeps.
Otherwise the prompt is the same as before. A template that genai cannot
render (Qwen3.8, gemma-4-E4B) gets no earlier thinking; the server says so
once in its log.

#### Turning thinking off

There is no `enable_thinking` field in the OpenAI request shape, so NoLlama
reads the switch off a **system** message: any system message containing
`Reasoning strength: minimal` (the web UI's no-think checkbox sends
`Respond directly and concisely, with no internal reasoning preamble.
Reasoning strength: minimal.`) makes the server render the chat template
with `enable_thinking=false`, which pre-closes the think block before the
model writes a token. Works on LLM slots and, since 2026-09-18, on VLM
slots for text-only turns (Qwen3, Qwen3.8, SmolLM3 templates honour it;
Muse Glimmer reads the prose itself). A user message quoting the phrase
does not trigger it. Before the VLM fix, Qwen3.8-27B on a VLM slot kept
reasoning through the marker and a 600-token no-think budget could come
back as empty `content`.

### Embeddings (RAG)

`--embed-model-dir DIR` loads a text-embedding model into its own slot, so
one NoLlama answers both chat and retrieval. This is what a RAG client needs
to point at a single base URL; without it, such a client chats happily and
then silently fails to build or query its index.

```bash
python nollama.py --model-dir model --embed-model-dir ~/models/bge-m3-ov
```

```bash
curl http://localhost:8000/v1/embeddings \
  -d '{"input": ["first chunk", "second chunk"]}'
```

The vectors are MEAN-pooled and L2-normalized, which is what these models
were trained for. **Task prefixes are the client's job** — a model whose card
asks for `search_query: ` or `query: ` expects the caller to add it, and
NoLlama deliberately adds nothing, because prefixing twice changes the
vector.

The slot is never idle-unloaded (an embedding model is small, and reloading
it would stall the next batch), and it is not a chat model: `/api/show`
reports its capability as `embedding`, not `completion`.

Flags:

| flag | meaning |
|---|---|
| `--embed-model-dir DIR` | the model; enables all the endpoints below |
| `--embed-device` | `CPU` (default), `GPU`. **Not the NPU** — see below |
| `--embed-name` | the name to advertise it under, when a client has one hard-coded |
| `--embed-max-length N` | truncate inputs to N tokens; off by default |
| `--embed-batch-size N` | texts per pipeline call (default 16) |
| `--embed-threads N` | CPU only, ignored with a warning elsewhere |

**Indexing a corpus takes minutes, and that is the model, not the server.**
A RAG client sends its whole corpus in a single request — LangChain's
embedding classes do no batching of their own — so NoLlama slices it
internally. On this laptop's CPU, nomic-embed-text manages roughly 1.7
chunks per second, so 483 chunks of documentation is about five minutes.
Progress is logged while it runs. Queries sent during an indexing run are
answered between slices rather than queued behind the whole corpus,
measured at 0.4-5.7s while 68 chunks indexed.

Do not raise `--embed-batch-size` expecting throughput: 16 measured *faster*
than 64 (597 vs 773 ms/chunk) and keeps query latency down. `0` disables
slicing and hands the client's whole request to the pipeline, which on a
375-chunk corpus cost 431s and 18.5 GB against 224s and ~5 GB sliced.

`--embed-model-dir` also works **without a chat model**: if `--model-dir`
points nowhere, the process serves embeddings alone. That is the shape to run
when you want the embedder to survive restarts of the chat model.

**The NPU cannot serve embeddings.** Its plugin requires SDPA nodes in the
graph and refuses a standard encoder export outright (`Check
'check_sdpa_nodes(model)' failed`). CPU and GPU both work, and their vectors
agree closely enough to share one index — cosine 0.999999 on nomic-embed-text
v1.5, 0.999781 on an int8 MiniLM (measured 2026-09-17, Arc 140V).

For which models to use and how to convert one, see
[MODELS.md](MODELS.md#embedding-models).

### Speech-to-text

`--whisper-dir DIR` loads a Whisper model into its own slot and enables
`POST /v1/audio/transcriptions`, OpenAI's shape: multipart upload, field
`file`. `--whisper-device` picks CPU (default), GPU or NPU; see
[MODELS.md](MODELS.md#speech-to-text-whisper) for which.

```bash
curl http://localhost:8000/v1/audio/transcriptions \
  -F file=@jfk.wav -F language=en
# {"text": "And so my fellow Americans, ask not what your country can do for you, ask what you can do for your country."}
```

```python
from openai import OpenAI
client = OpenAI(base_url="http://localhost:8000/v1", api_key="unused")
with open("jfk.wav", "rb") as f:
    print(client.audio.transcriptions.create(model="whisper", file=f, language="en").text)
```

- `file`: anything `soundfile` reads (WAV, FLAC, OGG, and MP3 with a
  recent libsndfile). Stereo is mixed to mono, any rate resampled to 16 kHz.
  Longer than 30 s is fine; the pipeline chunks it.
- `language`: an ISO code, `en`, `no`, `de`. Set it when you know it;
  without it Whisper guesses from the audio.
- Silence and steady noise return `{"text": ""}` without running the model.
  Whisper has no "nothing said" answer of its own: a 10 s silent clip came
  back as `"you"` on CPU and GPU and as a Norwegian phrase repeated to the
  token limit on the NPU [OBSERVED 2026-10-11, whisper-base, 258V laptop,
  bare genai]. The check is the clip's loud-to-quiet level spread, not its
  loudness, so quiet speech still goes through; `--whisper-min-spread`
  sets it (default 10 dB, 0 disables). A phrase the model repeats four or
  more times back to back is cut to one copy.
- `response_format`: `json` (default, `{"text": ...}`), `text`, or
  `verbose_json`. Anything else (`srt`, `vtt`) is a 400. No `translate`
  endpoint.
- `timestamp_granularities[]`: `segment` and/or `word`, with
  `verbose_json` only (default `segment`, as OpenAI). The answer has
  `task`, `language` (what you sent, or null; the detected language is not
  reported), `duration`, `text`, and `segments` (`id`, `start`, `end`,
  `text`) and/or `words` (`word`, `start`, `end`), in seconds. OpenAI's
  `avg_logprob`, `no_speech_prob` and friends are left out, not faked.
  The repeat-loop cut above is not applied here: it would remove repeated
  choruses, and the words would stop matching the text.

  ```python
  r = client.audio.transcriptions.create(model="whisper", file=f, language="en",
      response_format="verbose_json", timestamp_granularities=["segment", "word"])
  for w in r.words: print(w.start, w.end, w.word)
  ```

  Word timestamps need a second Whisper pipeline, built on the first word
  request, because one built for words aligns on every call. On the NPU
  that first request takes about 2.5 minutes, and later ones are about 5x
  a plain call (60 s of song: 1.4 s plain, 7.1 s with words); CPU and GPU
  pay seconds [OBSERVED 2026-11-07, whisper-small int8, 258V laptop, genai
  2026.4.1, bare and through the server, same 15 segments / 111 words on
  NPU, CPU and GPU]. The first word of a song can absorb the instrumental
  intro (0.00 to 7.10 s for "I" in that test); segment starts are the
  better anchor there.
- Send 32-bit float WAV if you can (`ffmpeg -ac 1 -ar 16000 -c:a pcm_f32le`).
  The same minute as 16-bit WAV gave 14 segments with different
  boundaries instead of 15, in bare genai as well as the server
  [OBSERVED 2026-11-07, one song; not yet checked on others].
- `model` is accepted and ignored; the loaded Whisper answers.

### Other endpoints

- `GET /health` — device status, model names, readiness. Also `provenance`:
  OpenVINO / genai versions, Python and OS, the Intel GPU driver (display
  driver on Windows, compute-runtime package on Linux) and NPU driver, `--offload-ratio` and `--cache-size-gb`. `benchmark.py`
  copies it into every results file, so a number can be cited upstream
  without asking the reporter what it ran on
- `GET /v1/models` — list loaded models (OpenAI format)
- `POST /v1/embeddings` — embeddings, OpenAI format (needs `--embed-model-dir`)
- `POST /api/embed` — embeddings, Ollama format; also on the main port
- `POST /api/embeddings` — the pre-0.3 Ollama shape, one vector

### Response headers

Every response includes `X-Device` and `X-Model` headers so you can
see which device handled it:

```
X-Device: NPU
X-Model: qwen3-8b
```

## Using with the openai Python package

```python
from openai import OpenAI
client = OpenAI(base_url="http://localhost:8000/v1", api_key="unused")
resp = client.chat.completions.create(
    model="qwen3-8b",
    messages=[{"role": "user", "content": "Hello!"}],
    stream=True,
)
for chunk in resp:
    print(chunk.choices[0].delta.content or "", end="")
```

## Ollama API

NoLlama also serves a full Ollama-compatible API on port 11434 (the
Ollama default). Any tool or client that talks to Ollama works without
modification — it thinks it's talking to a real Ollama instance.

Supported endpoints:

- `POST /api/chat` — chat with streaming (newline-delimited JSON)
- `POST /api/generate` — single-turn completion
- `GET /api/tags` — list models
- `POST /api/show` — model info
- `POST /api/embed` — embeddings (with `--embed-model-dir`)
- `POST /api/embeddings` — the pre-0.3 single-vector shape

The two embedding routes are served on **both** ports. A RAG client is
configured with one base URL for chat and embeddings, and with
`--ollama-port 0` that port does not exist at all.

```bash
curl http://localhost:11434/api/chat \
  -d '{"model":"qwen3-8b-int4-cw","messages":[{"role":"user","content":"Hello!"}]}'
```

The final message of `/api/chat` and `/api/generate` (the `"done": true`
line of a stream, or the whole reply) has `prompt_eval_count` and
`eval_count` from the runtime, counted the same way as the OpenAI `usage`
above. Ollama leaves a count out when it has none, and so does NoLlama: no
`-1` here. A stream cut off by the 120-second no-token timeout falls back to
counting chunks for `eval_count`, which comes out slightly low. Before
2026-10-02 that chunk count was all a stream returned, and non-streamed
replies returned no counts at all.

Disable with `--ollama-port 0` if you don't need it or port 11434 is taken.

## Using with OpenWebUI

OpenWebUI can connect via either API:

**OpenAI mode** (recommended):

| Field | Value |
|---|---|
| Base URL | `http://host.docker.internal:8000/v1` |
| API Key | `not-needed` |

**Ollama mode** (no config needed if NoLlama runs on default port):

| Field | Value |
|---|---|
| Ollama Base URL | `http://host.docker.internal:11434` |

## Web UI

The server includes a built-in chat interface at http://localhost:8000.
No separate install, no Docker, no Node.js.

![NoLlama chat UI](docs/images/nollama-chat.gif)

A native Windows GUI is planned to replace the browser-based UI.

Features:
- Streaming chat with tokens appearing in real-time
- Collapsible "Thinking..." blocks (Qwen3 reasoning models)
- Drag-and-drop / paste images for VLM queries
- Model selector showing loaded models and their devices
- Device badge on each response (`[NPU 1.2s]`, `[GPU 2.8s]`)
- Dark theme
- Keyboard shortcuts: Enter to send, Shift+Enter for newline,
  Ctrl+V to paste images, Ctrl+N for new chat, Escape to cancel
- Push-to-talk, when the server runs a Whisper model (`--whisper-dir`):
  hold the microphone button, or hold Space while the input box is empty,
  and release. The transcript goes into the input box for you to check; it
  is not sent. Pick the spoken language next to the button. Browsers only
  allow the microphone on `https` or `localhost`, so opened as
  `http://<lan-address>:8000` from another machine the button is greyed
  out and says why.
