# T-060 — OpenVINO/genai 2026.5.0 release: move the boxes onto it

**Effort:** 3 h per box · **Produces:** `venv/` on 2026.5.0 on all three
boxes, the docs saying so, and N-007's release walk done · **Area:**
`requirements*.txt`, `docs/dev/runtime-stacks.md`, N-007

2026.5.0 shipped on PyPI 2026-11-30. `requirements.txt` only sets floors, so a
fresh install already gets it; the boxes and the docs still say 2026.4.1.
Several new Intel IRs name 2026.5.0 as their minimum (LFM3-1.7B/VL-2B,
MiniCPM5-2B, LFM2.5-2.6B, Qwen3-Coder-Next-int4, MiniCPM-OCR) [OBSERVED
2026-12-08, model cards], so T-055, T-062 and any of those entries need it.

## Done when

- [ ] Each box: `venv/` upgraded, every `models.json` entry the box can hold
      loads and answers through `scripts/bare-probe.py`, then the server.
      Record driver and runtime with each result.
  - [x] **B60 box, 2026-12-08**: twelve entries, bare and server, table in
        `docs/dev/models.md`. Found and fixed one regression: a VLM pipe that
        threw stays broken (`_rebuild_vlm_pipe`). The old stack is restorable
        with `pip install openvino==2026.4.1 openvino-genai==2026.4.1.0
        openvino-tokenizers==2026.4.1.0`.
  - [ ] 140V laptop (NPU 4, iGPU): Tommy's box; the NPU entries and whisper
        go there.
  - [ ] 285K: find its NoLlama checkout first, and ask before touching
        anything, since Ollama and ComfyUI live there.
- [x] Floor: **stays 2026.4.1.** No registry entry needs 2026.5.0, since all
      twelve ran on 2026.4.1 the same day. Raise it with the first entry that
      names 2026.5.0 as its minimum (T-055, T-062). Container file brought
      in step (it still said 2026.1.0).
- [x] `docs/dev/runtime-stacks.md` and `install.ps1`'s Python range re-dated
      (`install.ps1` asks PyPI live; its OBSERVED line is from 2026-12-08).
- [ ] N-007's release walk. On the B60: #37501's fix is present (row dropped)
      and two TODONT lines are re-dated. Still to do: #39053 on NPU 4, plus the
      laptop and 285K TODONT lines.
