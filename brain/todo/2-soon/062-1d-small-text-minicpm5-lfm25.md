# T-062 — Small text candidates: MiniCPM5-2B and LFM2.5-2.6B

**Effort:** 1 d · **Produces:** verdicts per device, NPU included · **Area:**
`models.json` (npu, gpu_llm), `docs/dev/models.md`

Two Intel exports from 2026-12-02, 1.5 GB each at int4, both needing
OpenVINO 2026.5.0 (T-060) [OBSERVED 2026-12-08, model cards]:

- `OpenVINO/MiniCPM5-2B-int{4,8}-ov`: `model_type: llama`, 42 layers. Plain
  llama is the friendliest architecture the NPU has; worth a `-cw` export.
  `docs/dev/models.md` has MiniCPM5-1B as "no NPU support upstream", so
  check what that rested on before assuming either way.
- `OpenVINO/LFM2.5-2.6B-int{4,8}-ov`: `lfm2`, the bigger sibling of our
  LFM2.5-1.2B NPU entry. Remember NPU 3 vs NPU 4 (openvino#38100); test both.

## Done when

- [ ] Both: bare-probe then server on CPU, iGPU, B60.
- [ ] Both: an int4-cw export on NPU 3 and NPU 4.
- [ ] Against the current small entries (LFM2.5-1.2B, SmolLM3-3B, Qwen3.5-4B)
      on the same prompts. Entries only for clear wins.
