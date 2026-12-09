# STATUS.md — where things stand

**For whoever picks this up next, human or session.** What is true right now,
what is merely *built*, and what is in flight. Three minutes to read; updated at
the end of a working session. If `README.md` disagrees, this one is younger —
say so and fix the older.

**As of 2026-11-09. Release `2026-11-08` cut that day (22 commits after
`2026-10-29`), all on `main`.** Recent theme: NVIDIA Nemotron runs on
openvino_genai through the optimum-intel#2085 export, Lightning 30B-A3B
included, but only on the 2026.5 nightly (GroupedMatMul), so it has no
installer entry (T-056). With nothing left on it, the second serving backend
(optimum-intel's python runtime, `--backend`) was cut 2026-11-08 (N-033,
`TODONT.md`); `/health` lost its `backend` field with it. Whisper answers
`verbose_json` with segment and word timestamps (T-057). The NPU's job is
still speech-to-text, not chat (Tommy, 2026-10-27).

**Read this first if you are picking up the agent work.** Decode speed tracks
**active** parameters, not model size: a 30B-A3B MoE runs 18-32 tok/s on a 140V
where a dense 14B manages ~7 on the same box and task. That single fact
reorganised the model list, and it is why the search for a 16 GB-tier agent
model is a search for a *small MoE*, not a small dense model.

---

## The one-paragraph version

NoLlama serves chat, vision, transcription and embeddings from one process
across the full Intel stack, on both the OpenAI and Ollama wire protocols.
GPU and iGPU are the usable path: prefix caching on by default, tool calling on
LLM *and* VLM slots, agents (OpenCode, Goose, Copilot Chat) working. CPU works
and is deliberately not invested in — llama.cpp's CPU kernels beat OpenVINO
on AMD (5950X), OpenVINO is 1.2x ahead on Intel (285K); `docs/BENCHMARKS.md`
has both. Every model runs on openvino_genai; optimum-intel is the export
stack only. The NPU is real but narrow: short prompts, no tool calling, no prefix
cache, and a per-generation correctness split that the installer now gates on.
Working state is `brain/next/` (needs Tommy), `brain/todo/` (startable cold) and
`brain/proposed/` (noticed, not trusted), one file per item.

## Verified, with dates

| | |
|---|---|
| Embeddings closed by a real RAG client: LangChain over FAISS, 25 files / 483 chunks through `/api/embed`, 3 of 3 answers correct and grounded | 2026-09-17 |
| `embed()` slicing: 431 s and 18.52 GB peak unsliced vs 224 s and ~5 GB at `--embed-batch-size 16`, 375 chunks | 2026-09-17 |
| Idle alone does not poison an Intel GPU context: 210 min on a 140V, 180 min on a B60, generate within noise of the warm baseline | 2026-09-16 |
| dGPU idle penalty **plateaus**: 0.60 s warm, 1.82 s at 5 min, 3.68 / 3.13 / 3.02 s at 45 / 120 / 180 min — three hours costs no more than forty-five | 2026-09-16 |
| NoLlama vs llama.cpp's OpenVINO backend on a B60: cold prefill a tie, decode 65.7 vs 38.7 tok/s (1.7x), agent-shaped 8k prompt 3.98 s cold vs 0.205 s cached (19x) | 2026-09-07 |
| llama.cpp's own CPU backend beats **every** OpenVINO row including ours (91.5/9.74 vs 78.3/9.08) — the measurement behind "use Ollama if you are CPU-only" | 2026-09-07 |
| **Ollama 0.40's Vulkan path decodes at parity with us on the B60** (60.6 vs 68.4 on count, 63.8 vs 63.8 thinking; Qwen3-8B 4-bit). The 140V iGPU, re-run cool the same evening, still favours us 1.3-1.5x (20.3 vs 13.7 on count). So: dGPU parity, iGPU edge. Ollama caches prefixes too (0.3 s on a repeated 5.9k-token prompt), so that is not a differentiator | 2026-10-07 |
| **OpenCode session, both stacks, Qwen3-Coder-30B-A3B**: per token near parity (Ollama a little ahead), cold prefill 3-4x faster on both GPUs, dense and MoE alike (Vulkan prompt processing on Intel is the slow part, not the MoE kernel), cached turns under a second on both. NoLlama 8/10 tasks, Ollama 6/8; Ollama's one stack-caused fail was its parser passing a Qwen3-Coder XML tool call through as prose. `agent-probe.ps1` needed stdin and PWD fixes for OpenCode 1.18.32 | 2026-10-07 |
| **CPU is vendor-dependent**: on the 285K OpenVINO beats llama.cpp's CPU kernels 1.2x on prefill and decode (Qwen3-8B 4-bit, 12k prompt), the reverse of the 5950X result that the README's CPU row rested on. README row now says AMD → Ollama, Intel → either. Measured on the 285K's then OpenVINO 2026.3.0 | 2026-10-08 |
| **#33 closed: the int8 MoE matmul failure on the Arc 140T is gone** on OpenVINO 2026.4.0 release and on the nightly, both on driver 32.0.101.9033 (3/3 and 6/6 of `benchmark.py --long`). Fix is in 2026.4.0 or the driver; not split further. Forwarded to openvino#38211, which Intel closed 2026-10-08 without a word on which | 2026-10-07 |
| Prefix caching on VLM slots: 33k-token prefix 53.7 s → 1.4 s TTFT through the serving path (B60/Glimmer) | 2026-08-18 |
| Prewarm on VLM slots: first turn after restart 12.4 s → 0.65 s TTFT | 2026-08-18 |
| GPU in a container at native throughput: 74-79 vs 76-78 tok/s; prefix cache 1.9→0.3 s vs 2.1→0.2 s native | 2026-08-24 |
| Phi-3.5-vision fix (`_vlm_penalty_guard`) verified on 140V and B60, both API paths; hardware-independent across three GPUs and two GPU classes | 2026-09-01 |
| NPU generation gate: arch `4000` hides LFM2, simulated `3720` keeps it, GPU drops it as `npu_only`; 10/10 test modules; `check-docs -Render` ALL OK | 2026-09-18 |
| Runtime floor moved to OpenVINO **2026.4** (stable since 2026-09-16). Laptop and B60 both upgraded; 10/10 test modules after fixing a test double that had been failing since 3e9a918 on both boxes. Intel's re-exported gemma-4-E4B int8 segfaults on 2026.3.1 and runs on 2026.4, where its prefix cache works: ~13k-char prefix 10.3 s cold then 1.4 / 0.9 s | 2026-09-23 |
| **All three boxes on OpenVINO/genai 2026.4.1, each with a 2026.5 nightly venv** (285K came from 2026.3.0). The B60 and 285K had held Intel's stale 2026-08-21 gemma-4-E4B download (IR stamped 2026.2); re-fetched | 2026-10-11 |
| **gemma-4-E4B back on Intel's export.** B60 / 2026.4.1: Intel's re-export and ours both cache, cold turn 2.74 vs 2.73 s, warm load 17 s vs 23-26 s. `models.json` flipped; ours marked superseded on the Hub, deletion due 2027-01..04 (N-043) | 2026-10-11 |
| **Whisper on the NPU (Lunar Lake)**: base and small as shipped, fastest device (50x / 25x real time), WER equal to CPU; medium dies with `ZE_RESULT_ERROR_DEVICE_LOST`. Served through `--whisper-device NPU`. Silence guard added (level spread + repeat-loop collapse). Running non-stop it slows an iGPU chat by 32-47%, so "the NPU leaves the GPU alone" is false under load; a dictated sentence costs ~0.5 s | 2026-10-11 |
| **Whisper on NPU 3 (285K): all three run, medium included** — 64/64 clips, WER equal to CPU, same driver (5540) and runtime as the laptop. Medium's `DEVICE_LOST` is NPU 4 only, the LFM2 pattern again. The "new driver" turned out to be the Arc one; NPU 5540 is Intel's newest. Re-confirmed on release and nightly 2026-10-20, filed as genai#4677 (N-007 watch list) | 2026-10-20 |
| **Push-to-talk in the web UI, merged.** Real microphone in Edge and Firefox on the laptop, word-perfect; a 2.0 s clip transcribes in 0.4 s on the NPU with Qwen3-8B on the iGPU beside it (GPU driver 32.0.101.8991, NPU 32.0.100.5540, OpenVINO 2026.4.1). Headless Chrome with a WAV as fake mic: 0.6-0.8 s release-to-text (`scripts/ptt-e2e.mjs`) | 2026-10-12 |
| **LFM2.5-24B-A2B shows turn-count decay**, four sampled runs: in a growing conversation it stops answering and keeps summarising, `ticket` 0/9 against 4/8 for a cold prompt of the same size. The ~73k wall from the first run did not reproduce. Not in the registry. Seed now honoured (T-049). `docs/BENCHMARKS.md` | 2026-10-25 |
| **No answer decay on the agent model**: `scripts/decay-probe.py`, conversational arm vs a token-matched cold arm. Qwen3-Coder-30B-A3B 17/17 + 17/17 to 88k tokens on the B60, 14/14 + 10/10 on the 285K CPU; Qwen3-8B 14/14 + 14/14 to 32k. Exact retrieval and arithmetic only — instruction-following is untested, every model fails that probe cold. `docs/BENCHMARKS.md` | 2026-10-20 |
| **Phi-3.5-mini collapses past ~4-5k prompt tokens under OpenVINO** — Intel's int4-cw and int4 exports and our fp16 one, GPU and CPU, 2026.4.1 and the 2026.5 nightly; still on current drivers (B60 .8976, 285K iGPU .9150). transformers and llama.cpp (RTX 5090) read the same prompts to 30k. NPU is safe behind its 4096 cap. Reported as optimum-intel#2086 | 2026-10-27 |
| **A failed idle reload no longer sticks the slot in `loading` (T-046).** It returns to `idle_unloaded` with the reason in `/health`, and the next request retries; the endless "still loading..." was the load ticker never being stopped, not a hung pipeline. Laptop iGPU end to end: 500, 500, 200 | 2026-10-27 |
| Qwen3.5-4B's B60 crash (T-051) was the driver: on 32.0.101.8976 bare `bare-probe.py` passes 12/12 and the server survives the sequence that killed it on .8805. Same 2026.4.1 runtime | 2026-10-25 |
| **The B60 KV-pool overshoot was the driver too (T-031).** On 32.0.101.8976 Qwen3.8 (5 GB), Qwen3-Coder-30B (5 GB) and Glimmer (3 GB) each pass a 35-request ~40k-token agent load at their auto pool, no host spill. Glimmer peaks 0.13 GiB under the budget. Sizer unchanged | 2026-10-26 |
| **Whisper `verbose_json` timestamps (T-057)**: same 15 segments / 111 words on the NPU, CPU and GPU, bare and through the server (whisper-small int8, laptop, 2026.4.1). Words cost a second pipeline: on the NPU 60 s of song takes 1.4 s plain, 7.1 s with words, and the first word request ~2.5 min | 2026-11-07 |
| **Nemotron Lightning 30B-A3B on genai, grouped-MatMul export (#2085 head f294ba2, nightly 2026.5.0.dev20261102)**: all correct, needle 3/3. B60 43-44 tok/s, 16k TTFT 4.8 s; 285K CPU 21-25 tok/s, 175 s; 140V iGPU 23-28 tok/s, 21.0 s, peaks 22.1 GB private and touches the pagefile on 32 GB. 285K iGPU cannot (no XMX, openvino#34415). Release 2026.4.1 refuses the IR. Not agent-probed | 2026-11-04 / 11-08 |
| **Earlier thinking reaches the model.** An assistant turn's `reasoning_content` (or Ollama's `reasoning`) goes to the model's own template. On LLM slots it goes via ChatHistory. On VLM slots `render_roles_prompt` renders the roles, but only when the template keeps the thinking. Glimmer gets it on its `to=self` channel and names a codeword planted only there. In the agent probe, passing it does no harm: 3/4 tasks passed vs 2/4 stripped, at 60k (`docs/API.md`) | 2026-12-09 |
| **Muse Glimmer 30B drives OpenCode: agent probe 4/4 on the B60** after two fixes of ours. As shipped it scored 0/6 because `_AtemPlainFilter` left its Qwen-XML calls inside `<think>`; then one deterministic mis-nested `</tool_call>` dropped a call. 161-598 s a task, 3-4x Qwen3-14B. `--tool-template native` never reaches a VLM slot (now said at the first tool turn). Flagged `agent: true` in `models.json`, with a note that it is for discrete GPUs only. The installer's coding menu now offers it, on a discrete GPU only (`docs/dev/models.md`). **On 2026.5.0 at the installer's 60k context: 8/8 after a third fix.** On the CB backend Glimmer sometimes names the call only in its channel header (`assistant to=read<parameter=…>`), and our filter dropped that header. Bare genai confirmed that the model writes it and that the penalty is not the cause. The probe had run at 32k, not the product's 60k, until 2026-12-09 | 2026-12-09 |
| **B60 box on OpenVINO/genai 2026.5.0.** All twelve registry models on disk pass bare. Through the server, all pass text, stream, tool and image, except the tool turn on the two NPU entries, which fail identically on 2026.4.1. One regression, fixed on our side: a VLM pipe that throws in the sampler now stays broken (Phi-3.5-vision went 4/4 turns failed until a restart), so the penalty retry rebuilds the pipe. #37501 is fixed in the release. Floor stays 2026.4.1. Laptop and 285K not done yet (T-060) | 2026-12-08 |
| **Nemotron Nano-4B, same export**: B60 97-118 tok/s bare, ~119 through the server, prefix-cache repeats 48 ms; 140V iGPU 35-38 tok/s, ~37 through the server | 2026-11-03 / 11-08 |
| **GPU driver 32.0.101.9150 resets the iGPU override to 57** (laptop budget 16.45 GB) and the elevated Intel app would not take a new value. `SystemPartitionCommitLimitPercentage` = 85 written directly, reboot: 24.7 GB. README says so | 2026-11-08 |
| OpenCode completes a real task on the 140V with `Qwen3-Coder-30B-A3B-int4`: 333 s, correct fix, tests green — TTFT 0.2–0.7 s cached against 16–28 s on a new suffix. The CPU side-model split is a **dGPU** recipe: 1.6 s idle, 40 s while an iGPU prefills | 2026-09-23 |
| Agent-capable models, measured: `Qwen3-Coder-30B-A3B` PASS, `Qwen3-14B` PARTIAL (correct but 9 min), `Qwen2.5-Coder-14B`/`-7B` and `Qwen3-8B` FAIL — they narrate or fake tool calls. Tool training, not coding ability, is the constraint | 2026-09-23 |

## Where the agent story stands (2026-09-23)

| model | on disk | agent verdict |
|---|---|---|
| `Qwen3-Coder-30B-A3B-int4` | 16.3 GB | **PASS** — 333 s, two boxes |
| `Qwen3-30B-A3B-int4` | 15.2 GB | passes the fix task by hand (2.5 min) |
| `Qwen3-14B-int4` | 9.1 GB | **works, slowly**: 7 of 8 tasks on the 140V + B60 once two of our bugs were fixed; 3-17 min a task on the iGPU, ~13 GB GPU memory -- the 16 GB answer, with the override at ~80% |
| `Qwen2.5-Coder-14B` / `-7B` | — | **retired from the registry** (TODONT): narrate tool use, never call |
| `Qwen3-8B-int4` | 4.6 GB | invents paths, never recovers — in its native dialect too |
| `LFM2.5-8B-A1B-int4` | 4.2 GB | **FAIL** 0/2 in both dialects — invents paths |

**A 32 GB machine has one fast agent model; a 16 GB machine has one slow one.**
`Qwen3-14B` failed only because of two bugs of ours (calls dropped inside an
unclosed `<think>`, and a CRLF test fixture). Fixed, it passes 7 of 8 tasks on
the 140V and the B60 -- slowly, 3-17 minutes a task on the iGPU, at ~13 GB of
GPU memory -- and the installer offers it, labelled SLOW, only where
Qwen3-Coder-30B does not fit (2026-09-24). Qwen3-8B and LFM2.5-8B-A1B fail in
both tool dialects. MoE offload is out for interactive agents, and coding
installs run one server: the OpenCode side lane is gone (both in `TODONT.md`).
What a better 16 GB answer needs is a ~10 GB MoE with ~3B active and real
tool training -- none exists in an OpenVINO export yet. Nemotron Lightning
(30B-A3B, ~16 GB int4, NVIDIA pitches it for agents) is the next 32 GB candidate, waiting on a
release OpenVINO with GroupedMatMul before it gets an agent probe (T-056).

## Built, not yet proven

- **`brain/` itself.** Adopted from `ace-brain` on 2026-09-18 and this repo is
  its first instance outside that one. The `triage` and `premise-sweep` skills
  there have never run against a repo.
- **The release ZIP** (every release since v1.0.0). Nobody has yet unzipped one on
  a clean box and run `install-windows.bat` from it. That is the path
  release-ZIP users take and the one a checkout never exercises.
- **Docker Phase 3.** `Dockerfile`, `docker-compose.yml` and
  `docker-compose.wsl.yml` are in the repo and publish both ports, but
  `DOCKER-INSTALL.md` is the only thing that has exercised them. No clean-box
  `compose up`.
- **Native Linux.** Confirmed working by a user (issue #6); we have never run
  it. `/dev/dri` in a container is untested and is what #31 actually asks for —
  run book at `docs/dev/linux-native-gpu-test.md`, USB prepared. (`T-026`)
- **Embeddings on the GPU with a large slice** — the one case where dispatch
  overhead might amortise. Untested. (`T-022`)
- **The NPU's intended workload.** Norwegian document translation is why the
  NPU is in this project at all, and no translation model has been probed yet.
  (`T-011`)

## In flight

Nothing is running. No background jobs, no scheduled probes on this box.

The B60 is **unloaded** (2026-09-24). Its evaluation rig is still registered
as scheduled tasks `nollama-gpu-8000` (Qwen3-Coder-30B-A3B int4, 6 GB pool)
and `nollama-cpu-8002` (SmolLM3-3B), stopped; `Start-ScheduledTask` brings it
back. Logs in `C:\Users\wossn\b60-eval\`. Its HF login is now an API token.

## Known and accepted, so nobody re-investigates

- **The NPU cannot drive an agent.** 4096-token prompt cap, no tool calling, no
  prefix cache. This is structural, not a missing feature.
- **A model can be correct on one NPU generation and word salad on the next.**
  `FULL_DEVICE_NAME` is `Intel(R) AI Boost` on all of them, so
  `DEVICE_ARCHITECTURE` (`3720` = NPU 3, `4000` = NPU 4) is the only
  discriminator. The one case on record, LFM2 on NPU 4 (openvino#38100), was
  fixed by OpenVINO 2026.4.1 and by no driver; the server still warns when an
  older runtime loads that pairing.
- **We own no stock-cap iGPU with XMX.** The 285K is stock-cap but has no
  `GPU_HW_MATMUL`; the community 140T has both. The model-against-budget axis
  behind issues #24, #33 and #38 is not testable on our hardware.
- **NPU in a container: no.** No `/dev/accel*` in either WSL channel and no
  device flag on `wslc run`. Closed 2026-08-24, see `TODONT.md`.
- **CPU is a fallback, not a target**, and NVIDIA is never happening. Both in
  `TODONT.md` with the measurements.
- GitHub is used as backup; work goes straight to `main`, no branch ceremony.

## Blocked on someone else

Two community reporters (#38, #24, `brain/next/waiting/`) and upstream:
Intel's OpenVINO and genai tickets plus optimum-intel, all on one watch list,
`brain/next/waiting-on-time/007` (N-007). The one that unblocks the most is
a release OpenVINO with GroupedMatMul (Nemotron, T-056).

## Where everything else lives

| | |
|---|---|
| `brain/next/` | Needs Tommy — a decision, or someone chased |
| `brain/todo/` | Startable cold |
| `brain/proposed/` | Noticed, not acted on, **not trusted** |
| `TODONT.md` | Rejected approaches and why. **Read before proposing anything structural** |
| `CLAUDE.md` | Conventions, and which deep note to read before touching an area |
| `docs/dev/machines.md` | Which box to run a test on, and which one is off-limits |

---

**Keeping this useful.** Update it when a session ends, keep it roughly this
length, and delete what stopped being true rather than appending its
correction. A count here is dated or it is absent.
