# N-007 — Upstream tickets: the watch list

**Cost:** 10 min · **Asks:** Tommy · **Waiting on:** Intel. Check when a new
OpenVINO release lands, and otherwise monthly — last swept 2026-12-07, next
due 2027-01-07.

**OpenVINO 2026.5.0 shipped 2026-11-30; the release walk is half done**
(part of T-060). Done on the B60 2026-12-08: #37501's fix is in the release
(row dropped, see below), and TODONT's set_chat_template and Phi-3.5-vision
lines are re-dated. Still to do: re-probe #39053 on the NPU 4 laptop, and
the TODONT lines that need the laptop or the 285K.

One item deliberately, not six: the action is identical for all of them (look,
and do nothing unless something moved). A `Ref. <number>` in a thread is how
Intel marks acceptance into engineering triage.

| ticket | what | status |
|---|---|---|
| [openvino#39053](https://github.com/openvinotoolkit/openvino/issues/39053) (was genai#4677) | whisper-medium-int8-ov: `ZE_RESULT_ERROR_DEVICE_LOST` on first inference on NPU 4, runs on NPU 3, driver 5540 on both, release and 2026.5.0 nightly | filed 2026-10-20 (T-050), moved to `openvino` by 2026-10-22. No `Ref.` yet. #38100 turned out to be a runtime fix, so re-probe this one on each OpenVINO release too |
| [genai#4405](https://github.com/openvinotoolkit/openvino.genai/issues/4405) | Phi-3.5-vision asserts under `repetition_penalty` | `Ref. 194483`, accepted. **New on 2026.5.0** (2026-12-08, B60): after the assert the pipeline stays broken for every later generate; 2026.4.1 recovered. Worked around in NoLlama (`_rebuild_vlm_pipe`). Posted with a verified repro 2026-12-08 (issuecomment-7531594349). When fixed: the rebuild becomes harmless, not wrong, so leave it until a release drops 2026.5.0 from the support window |
| [genai#4343](https://github.com/openvinotoolkit/openvino.genai/issues/4343) | VLMPipeline's `scheduler_config` / prefix caching is undocumented | a contributor's docs PR, [genai#4829](https://github.com/openvinotoolkit/openvino.genai/pull/4829) (Prefix Caching page + a VLM cross-reference), is open with changes requested, last touched 2026-12-01. Closes when it merges |
| [optimum-intel#2080](https://github.com/huggingface/optimum-intel/issues/2080) | `nemotron_h` exporter request (Lightning 30B-A3B; Super-VL is `nemotron_h_omni` on top of it. **Not Bolt-E2B**: that one is `gemma4` [OBSERVED 2026-12-08, config.json], exportable today, T-059). #1789 merged descoped, #1724/#1844 closed unmerged | filed 2026-10-24 (was N-003), offered testing on 140V/B60/CPU. PR #2085 is the fix; tracked in T-056 |
| [genai#4734](https://github.com/openvinotoolkit/openvino.genai/issues/4734) | SLIDING_WINDOW cache type for CB: sliding-attention layers keep only their window. Glimmer 64k context 3.25 GiB here vs 949 MiB in llama.cpp. #4146 checked, not related (RoPE fp16) | filed 2026-10-26 (was N-035), offered testing on B60/140V/285K. `Ref. 199168`, accepted (2026-11-04). Intel 2026-11-26: priority rises with the Voxtral Realtime input-streaming work, and they want to know first whether it would disable prefix caching. When a branch appears: Glimmer on the B60 at 64k+ with a smaller pool, then revisit the auto pool sizing |
| [optimum-intel#2086](https://github.com/huggingface/optimum-intel/issues/2086) | Phi-3.5-mini OpenVINO IR collapses past ~4.5k prompt tokens (LongRoPE short/long switch suspected); transformers and llama.cpp fine to 30k | filed 2026-10-27 (was N-052), on current drivers (B60 8976, 285K iGPU 9150), offered testing on B60/140V/285K. **Diagnosed by a contributor 2026-12-06 as a GenAI runtime bug, not the export, and reproduced by us 2026-12-07** on the B60 and the Ryzen CPU, 2026.5.0 release (table in `docs/dev/models.md`; posted as issuecomment-7492056349, asking rkazants to pick a fix and say whether it moves to openvino.genai): cached keys rotated with the short LongRoPE factors get reused after the graph switches to the long ones past 4096. Triggers: prefix caching (our probe shares a prefix across lengths), prefill chunking (`max_num_batched_tokens`), generation crossing 4096, continuous batching. Their table: prefix cache off + no chunking passes to 6.8k, so does `ATTENTION_BACKEND=SDPA`; Intel's int4-cw/int4 exports hold only the short factors and fail regardless. Three fixes proposed, waiting on rkazants to pick; they asked us to test on Arc once one exists. Ours meanwhile: NoLlama serves any LongRoPE model wrong past 4096, since its GPU/CPU slots use both prefix caching and chunked prefill. When fixed: rerun the probe, then drop the warning in `docs/dev/models.md` |
| [optimum-intel#2136](https://github.com/huggingface/optimum-intel/issues/2136) | NemotronH dt clamp at `time_step_min` breaks 16k recall on Nano-4B (T-056) | filed 2026-11-20. transformers#48989 merged 2026-11-23, shipped in 5.25.0. Fix PR [#2175](https://github.com/huggingface/optimum-intel/pull/2175) (a contributor's; the one-line revert plus dropping the single-token override) is open; rkazants asked for WWB accuracy on int4 before/after, and Intel says the default WWB set has no 16k prompts. Its two red checks are arcee / qwen3_vl `stop_token_id` asserts, not Nemotron. **Tested by us at head `42bb9c50` 2026-12-07 and posted on the PR** (issuecomment-7491822117): 16k needle passes on the B60, the Ryzen CPU, the 285K CPU and its iGPU; the main export still fails on the B60. Nothing more of ours until it merges |
| [optimum-intel#1948](https://github.com/huggingface/optimum-intel/issues/1948) | export can silently produce an IR with no fused SDPA op, so no PagedAttention | **no response since 2026-09-02**. Added 2026-10-19 |

openvino#37501 (full-sequence logits allocation) dropped 2026-12-08: the
2026.5.0 release carries genai#4511. The issue's repro, unchanged, passes 3/3
on the B60 (attempt 1 in 27.9 s, where 2026.4 failed with a 32 GB request).
openvino#38211 (MoE matmul on Xe-LPG+) dropped 2026-10-19: closed by Intel
2026-10-08 without saying whether the runtime or the driver carried the fix
(`STATUS.md`). openvino#37419 (muse_glimmer int4 wrong on GPU) dropped
2026-12-07: closed as completed 2026-11-25, fixed in 2026.4 by our own
2026-08-15 measurement on the B60.

## Two things that are ours, not theirs

- **#37501 carries a retraction.** We read a x1.1 ratio into the allocation
  sizes and sent Intel down that path. `202,048 = 11 x 18,368`, so *every*
  allocation of the form `vocab_size x n x width` divides by 1.1 for any n. Two
  data points fitting a ratio is not evidence when the ratio's factors sit in
  the operands. Worth remembering as a method failure, not just a wrong answer.
- **Intel's suggested workaround for #37501 does not work** — a dummy short
  generate first, measured 2026-08-25, fails identically. It tightens the
  predicted length from prompt+55 to prompt+7, i.e. 0.12% against a 7.0 GB gap.

## Also on each release: re-walk TODONT's "Last checked" lines

Folded in from T-029 on 2026-10-02. Every runtime-dependent `TODONT.md` entry
carries a **Last checked** line. On a new OpenVINO release, re-run the cheap
ones (the lines name the probe) and re-date the rest. First walk done against
2026.4.0: seven re-run on the laptop, all held; one trigger fired (gemma-4 E4B
prefix cache on Intel's IR; registry flipped 2026-10-11, see N-043); three need the B60 or the
285K.

## Saying yes means

Nothing, until one of them moves. Quote the `Ref.` number if anyone asks.
