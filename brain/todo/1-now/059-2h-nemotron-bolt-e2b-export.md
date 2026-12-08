# T-059 — Nemotron 3.5 Bolt-E2B: export it, it is a gemma4

**Effort:** 2 h · **Produces:** our own int4/int8 IR (or a verdict), and a
verified-list row in `docs/dev/models.md` · **Area:** export, `models.json`

`nvidia/NVIDIA-Nemotron-3.5-Bolt-E2B-BF16` and `-2GB` (2026-11-18) report
`model_type: gemma4`, `Gemma4ForConditionalGeneration`, 35 layers, hidden
1536 [OBSERVED 2026-12-08, config.json on the Hub]. That is the architecture
of `gemma-4-E2B-it`, which we already ship from Intel's export. N-007 had
filed Bolt under `nemotron_h_omni`, waiting on optimum-intel#2080; for the
E2B that is wrong. It should export on the release stack today [INFERRED:
same `model_type`; confirm by exporting].

It is the most-downloaded new small model in the watch (2GB variant 11.7k/mo,
53 likes on 2026-12-08). The `-2GB` repo is presumably a pre-quantized build;
check its `quantization_config` before choosing which one to export from.

## Done when

- [ ] Export from the BF16 repo with `venv/` (int4 and int8), `--scan` clean.
- [ ] `scripts/bare-probe.py` on CPU, the 140V iGPU and the B60; then through
      the server. Text, image, and a tool-call turn.
- [ ] Side by side with `gemma-4-E2B-it-int4-ov` on the same prompts: is it
      better at anything we serve? If not, TODONT entry, not a registry entry.
- [ ] NPU: gemma4 has no NPU entry today; record what the NPU does with it.
