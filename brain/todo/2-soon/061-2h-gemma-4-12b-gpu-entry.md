# T-061 — gemma-4-12B-it int4 as a GPU VLM entry

**Effort:** 2 h · **Produces:** a verdict and, if it passes, a `gpu_vlm`
entry · **Area:** `models.json`, `docs/dev/models.md`

`OpenVINO/gemma-4-12B-it-int4-ov` (Intel, 2026-10-30, 7.5 GB download, card
says converted on 2026.4.1) [OBSERVED 2026-12-08, Hub]. It fills the gap
between E4B (~8 GB int8) and 26B-A4B in the gemma-4 row: dense, so slower per
token than 26B-A4B but much smaller, which matters on the 140V.

Watch for what bit E4B: Intel's first E4B IR broke prefix caching
(`docs/dev/prefix-cache.md`), so check caching explicitly, not just answers.

## Done when

- [ ] bare-probe on CPU, 140V iGPU, B60; then the server, image + text + tools.
- [ ] Prefix cache: repeated long prefix, cold vs warm turn.
- [ ] Compare against E4B and 26B-A4B on the same prompts; entry only if it
      wins something on some box.
