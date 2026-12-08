# T-060 — OpenVINO/genai 2026.5.0 release: move the boxes onto it

**Effort:** 3 h per box · **Produces:** `venv/` on 2026.5.0 on all three
boxes, the docs saying so, and N-007's release walk done · **Area:**
`requirements*.txt`, `docs/dev/runtime-stacks.md`, N-007

2026.5.0 shipped on PyPI 2026-11-30. `requirements.txt` only sets floors, so a
fresh install already gets it; the boxes and the docs still say 2026.4.1.
Several new Intel IRs name 2026.5.0 as their minimum (LFM3-1.7B/VL-2B,
MiniCPM5-2B, LFM2.5-2.6B, Qwen3-Coder-Next-int4, MiniCPM-OCR) [OBSERVED
2026-12-08, model cards], so T-055, T-062 and any of those entries need it.

The B60 box already has a side venv, `venv-2026.5/` (genai
2026.5.0.0-3636), used for the #2086 reproduction on 2026-12-07.

## Done when

- [ ] Each box: `venv/` upgraded, every `models.json` entry the box can hold
      loads and answers through `scripts/bare-probe.py`, then the server.
      Record driver and runtime with each result.
- [ ] Decide the floor: raise `requirements.txt` to 2026.5.0 only if a
      registry entry needs it (say which in the comment). Container file in step.
- [ ] `docs/dev/runtime-stacks.md` and the Python-range check in `install.ps1`
      re-dated against 2026.5.0.
- [ ] N-007's release walk: #39053 on NPU 4, #37501 fix present, TODONT's
      "Last checked" lines.
