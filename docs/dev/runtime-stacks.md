# Environment, venvs, backends

Read this before installing, changing pins, or deciding which python runs
a given model.

## Platform

- Primary: Windows 11, Python 3.11+.
- Hardware here: Intel Core Ultra (NPU) + Intel ARC 140V 16 GB (GPU);
  desktop Core Ultra 9 285K; Arc Pro B60 24 GB.
- OpenVINO 2026.5.1+ with `openvino_genai` (the floor moved from 2026.4.1 on
  2026-12-25: Intel's 2026-12-15 re-exports of Qwen3-8B and Phi-3.5-mini
  int4-cw are built with 2026.5.1. An older runtime does not refuse a newer
  IR cleanly, it segfaults on load, so `ir_runtime_mismatch` refuses it
  first. See `TODONT.md`).
- Python: whatever minors OpenVINO ships cp3XX wheels for, which lags new
  Pythons, and drops old ones (3.10–3.14 as of 2026.4.1, checked 2026-11-25;
  **3.11–3.15 as of 2026.5.0**, checked 2026-12-08. A fresh install on a
  3.10-only machine is refused with a winget hint. An existing 3.10 venv
  cannot meet the floor; the installer says so and asks before rebuilding). `install.ps1` asks
  PyPI for that range at install time rather than hardcoding it, and if the
  default python is outside it, tries `py -3.X` / `python3.X` by name
  (issue #62: a distro on 3.15 got only pip's "No matching distribution").
  `-Nightly` skips the check; the nightly index can be ahead of PyPI.
- Cross-platform: scripts use `#requires -Version 7.0` and branch on
  `$IsWindows`. Linux + PowerShell 7 is confirmed working (user-reported on
  Core Ultra 7 258V with NPU + GPU, issue #6). **There is no install.sh** —
  Linux runs the same `install.ps1` via pwsh. On Linux, NPU/GPU need the
  Intel userspace drivers or only CPU is detected, and the Linux NPU stack
  (`intel-npu-driver`) is less mature than Windows.

## The venvs

Two, not interchangeable. Activate before running.

| venv | Built by | Stack | Use for |
|---|---|---|---|
| `venv/` | `install.ps1` | `requirements.txt` — floor OpenVINO/genai 2026.5.1 (the latest release, 2026-12-09; the registry models on the B60 box were last re-checked on 2026.5.0, 2026-12-08), transformers `<5` (4.57.6), optimum-intel `>=1.27` | Everything normal. **Qwen3-Next conversions must use this one** — the exporter refuses to run on transformers 5.x |
| `venv-nightly/` | `install.ps1 -Nightly` | `requirements-nightly.txt` + nightly OpenVINO/genai/tokenizers wheels (2026.5.x), transformers `==5.2`, optimum-intel from git | Dating an upstream fix before it reaches a release (LFM2 on NPU 4, #37501, whisper on NPU 4). No `models.json` entry needs it since 2026.3.1; kept on purpose (N-002, 2026-10-24) |

Things that keep biting:

- The transformers pin in `requirements.txt` (`<5`) is the **opposite** of
  the one in `requirements-nightly.txt` (`==5.2`), on purpose. Read the
  comment blocks in both files before "harmonising" them.
- Nightly wheels move daily and carry no reproducibility promise, which is
  why `venv/` must keep pointing at `requirements.txt` (see `TODONT.md`,
  "Making the nightly OpenVINO stack the default install").
- `pip install --pre -U` picks a beta (`2026.5.0b1`) over newer `.dev`
  nightlies, because pip ranks a beta above a dev release. Pin
  `==2026.5.0.dev<date>` for openvino, openvino-tokenizers and
  openvino-genai together.

## One serving backend

Every model runs on **openvino_genai** (`LLMPipeline`, `VLMPipeline`,
`WhisperPipeline`, `TextEmbeddingPipeline`).

There used to be a second one: `OptimumSlot`, serving through optimum-intel's
python runtime for architectures that exported before genai could run them
(`NEEDS_OPTIMUM`, `--backend`, `venv-optimum/`). Both of its tenants moved to
genai, Muse Glimmer on 2026-08-18 and `nemotron_h` on 2026-11-03 (T-056), and
it was cut on 2026-11-08 (N-033). Why, and what would bring it back:
`TODONT.md`, "A second serving backend on optimum-intel's python runtime".

optimum-intel is still installed: it is the **export** stack
(`download-model.ps1 -Convert`, `install.ps1`).

## Policy: leading edge, not bleeding edge

A model that needs a nightly wheel does not get a menu entry in
`install.ps1`/`models.json` — the manual path is the honest offering until
the runtime ships as a *release*. Docs may say we know it will work; the
installer may not act on it.
