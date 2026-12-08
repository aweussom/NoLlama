# N-064 — Qwen4-35B-A3B and MiniCPM5-15B-A2.5B: wait for a release

**Cost:** 0 until it moves · **Asks:** Tommy, when it does · **Waiting on:**
an OpenVINO release that runs `qwen4_moe` and `minicpm5_moe`. Check with each
release (N-007), or when Qwen publishes a smaller Qwen4.

Both Intel IRs (2026-12-04) need nightly `2027.0.0.dev20261202`+ and say "not
fully validated" [OBSERVED 2026-12-08, model cards]. Nightly-only models get
no installer entry (CLAUDE.md, leading edge), so nothing to do yet.

- **Qwen4-35B-A3B** (`qwen4_moe`, image-text-to-text): 3B active, but plus
  20B n-gram embeddings and 2B MTP; Intel leaves the embeddings uncompressed,
  so the int4 IR is **37.7 GB** [OBSERVED 2026-12-08, Hub file sizes]. It
  fits neither the B60's 24 GB nor the 32 GB laptop as shipped. Only Qwen4 on
  the Hub so far. The card ships an MTP draft for speculative decoding.
- **MiniCPM5-15B-A2.5B** (`minicpm5_moe`, text): 7.9 GB int4. The more
  interesting one for us: a MoE that fits the 140V.

## Saying yes means

When a release carries them: MiniCPM5-15B-A2.5B gets a T- item and the full
device walk. Qwen4-35B-A3B only if someone exports the n-gram embeddings
smaller, or a smaller Qwen4 appears — then a bare-probe on the 285K first.
