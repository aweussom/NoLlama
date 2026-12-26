# The test machines

Which box to use for what, and what not to touch. Every measured number in
`docs/` came from one of these three, so knowing which one matters when
comparing results.

**A model gets run on CPU, iGPU, B60 and (where it fits) NPU** — the standing
order in `CLAUDE.md`. No single box has all of those, so the matrix below is
what makes that rule executable. The two NPUs are **different generations**,
and that has already been the whole answer once (LFM2), so "the NPU" is never
one device.

## 1. B60 box — the primary workstation

Where this repo lives and where most measurements are taken.

| | |
|---|---|
| CPU | AMD Ryzen 9 5950X, 16C/32T (DDR4) |
| GPU | **Intel Arc Pro B60, 24 GB, discrete** (Battlemage, XMX), driver `32.0.101.8976` (Arc Pro Q3.26 WHQL, Intel's current Arc Pro release; installed 2026-10-19, Intel's updater reports up to date 2026-10-25). The laptop's `32.0.101.9xxx` is the consumer Arc branch — not comparable — **plus an AMD Radeon RX 580**, so it is not a single-vendor box after all |
| NPU | **none** |
| RAM | 32 GB |
| OS | Windows 11 Pro 26300 (was 26200; seen 2026-12-08) |
| WSL | 2.7.12.0, Ubuntu 24.04.4, kernel 6.18.33.2-2 |
| Docker | Docker Desktop 4.87.0 / engine 29.7.2 |
| venvs | `venv` — **OpenVINO 2026.5.1 + genai 2026.5.1.0, upgraded from 2026.5.0 on 2026-12-24 (2026.4.1 before 2026-12-08); date a measurement before believing its runtime** — pre-upgrade `pip freeze` in `venv\venv-freeze-before-2026.5.1.txt`; `venv-2026.5/` (genai 2026.5.0.0-3636, the #2086 reproduction; keeps 2026.5.0 now that `venv` has moved on); `venv-nightly` (2026.5.0-23394, refreshed 2026-10-11) |

**The B60 is out of this box temporarily (2026-12-24)**; an NVIDIA RTX 3060 sits in its place, and OpenVINO's `GPU` there is that card via OpenCL. NoLlama refuses non-Intel GPUs, so until the B60 is back an Intel GPU test means the 285K's iGPU or the laptop. The rest of this section describes the box with the B60 in it.

**The clean Intel GPU test.** No other GPU vendor in play, so an enumeration
result here is unambiguous. Also where the Docker work happens (#31) — the
container GPU results in `DOCKER-INSTALL.md` are all from this box.

Reachable over SSH at **`wossn@100.81.4.88`** (Tailscale range; hostname
`r9-5950x`). Not to be confused with `wossn@100.98.33.88`, which is the 285K
— same username, different box, and the addresses differ by two digits.

**Working on it over SSH — four rules learned the hard way** [OBSERVED
2026-09-11]:

- **A process started with `Start-Process` from an SSH session dies when the
  session ends**, even `-WindowStyle Hidden`. Two conversions and a download
  died silently that way before the pattern was seen. Long work runs either
  inside an SSH session kept alive for the duration, or as a **scheduled
  task**: `Register-ScheduledTask` with `-UserId $env:USERNAME` (the
  `WORKGROUP\` prefix does not resolve to a SID on this box), `-LogonType
  Interactive` (the console session is normally logged in), and the **full
  path to the executable** — the task environment has no `pwsh` on its PATH
  because PowerShell 7 is a Store app here (result `0x80070002`). The NoLlama
  CPU server runs that way as task `nollama-cpu-8002`.
- **The SSH session here is elevated, so what it starts is elevated too**
  [OBSERVED 2026-10-14]. A process left behind by a remote session cannot be
  killed from an ordinary interactive PowerShell — `Stop-Process` needs an
  elevated one. Worth knowing before hunting a phantom: the symptom was
  "Ollama fails in a weird way", and the cause was a NoLlama test server
  holding port 11434 that the console user could see but not stop.
- **A NoLlama started for testing on a box that has Ollama needs
  `--ollama-port 0`.** It binds Ollama's 11434 for the compatibility surface
  by default and wins the race, so Ollama then refuses to start. Both the
  B60 and the 285K have Ollama installed. → `docs/API.md`
- **Docker is unusable over SSH**: every pull, even anonymous, dies on
  "error getting credentials" because Docker Desktop's credential helper
  needs the interactive logon, and a config without a store does not stop
  the CLI from calling it. Run the harness container on the 285K instead
  and point it at this box.
- **`pip install` fails until the Codex bin directory leaves `PATH`**
  [OBSERVED 2026-09-23, upgrading OpenVINO to 2026.4]. pip walks `PATH` when
  it installs console scripts and dies on
  `C:\Users\wossn\AppData\Local\Programs\OpenAI\Codex\bin`:
  `[WinError 448] ... inneholder et ikke-klarert monteringspunkt` -- an
  untrusted mount point. pip then rolls the whole install back, so the venv
  is unharmed and *nothing is upgraded*, which reads like the command
  succeeded. Drop that entry from `$env:PATH` for the pip run and it
  installs normally. Same family as the app-control rules above: the box
  distrusts anything that is not a plain signed file.
- **A script piped to `pwsh -NoProfile -Command -` over SSH can produce no
  output at all** -- the same script run with `-File` after `scp` works.
  When a remote step returns nothing, copy it over and run it as a file
  before believing the result.
- **Ollama's runner is `llama-server.exe`, and it outlives `ollama.exe`.**
  Stopping the serve task and killing `ollama*` leaves the runner holding
  the model: six of them were found at once, 67 GB of private bytes between
  them, the card refusing a 100 MB USM allocation to NoLlama and a clean
  agent-probe pass running at 6.5 tok/s instead of 48 [OBSERVED 2026-10-07,
  Ollama 0.40.0]. Kill `llama-server` by name as well, and check
  `Get-Process | Sort-Object PrivateMemorySize64` (working set reads 0 for
  a compressed process) before reading any GPU number on this box.
- **`localhost` costs 2 s per connection on this box** [OBSERVED 2026-10-07,
  Ollama 0.40 bound to `127.0.0.1:11434`]: `localhost` resolves to `::1`
  first, the IPv6 connect is refused only after 2.0 s, then the client falls
  back. `127.0.0.1` answers in 4 ms, `GET /api/version` included, and the
  laptop refuses `::1` instantly, so it is this box. Any IPv4-only listener
  here reads as a flat 2 s TTFT when benchmarked through `localhost`; the
  NoLlama server on 8010 did not show it. Use `127.0.0.1`.
- **Inbound firewall**: rule "NoLlama 8000-8002 from Tailscale" allows TCP
  8000–8002 from `100.64.0.0/10`, created 2026-09-11. Health and chat on
  8002 verified from the 285K and from a container on the 285K.
- The Tailscale interface is on the Private profile; the RX 580 shares the
  box with the B60 (see the table); RAM is the constraint, not disk (630 GB
  free).
**Smart App Control is OFF here since 2026-09-29, so this box runs the
nightly stack.** Until then it blocked two things with *"En
programkontrollpolicy har blokkert denne filen"* [OBSERVED 2026-09-01]:
venv console-script shims such as `venv\Scripts\hf.exe`, and the nightly's
`py_openvino_genai.pyd`. Intel signs that module in release wheels but
**not in nightlies** (`Get-AuthenticodeSignature`, 2026-09-29; the nightly's
`openvino_genai.dll` is signed). Elevation never helped. The block is
**not in Windows Security's protection history**, only in Event Viewer
under `Microsoft-Windows-CodeIntegrity/Operational`, events 3033/3077,
policy `{0283ac0f-fff1-49ae-ada1-8a933130cad6}`. Check the state with
`(Get-ItemProperty HKLM:\SYSTEM\CurrentControlSet\Control\CI\Policy).VerifiedAndReputablePolicyState`
(0 off, 1 enforce, 2 evaluation). The switch was turned off with no reboot,
and should be assumed one-way.

Users can have SAC on, so `download-model.ps1` still avoids console-script
names (`scripts/hf_download.py` through python, `python -m
optimum.commands.optimum_cli`). Keep writing `python -m <module>` rather
than a shim name.

Watch the RAM: 32 GB with ~19-26 GB typically free. Loading a big model
stages through host RAM at roughly model size, so **one model server at a
time** — two concurrent 14 GB loads thrashed the pagefile for 40 minutes on
2026-08-21 and produced nothing. `.wslconfig` sets `memory=24GB` so WSL does
not take its default ~50% share and squeeze this further.

### Qwen3.8-27B int4 runs on the 140V — the failure was my own memory pressure

[OBSERVED 2026-09-23, OpenVINO 2026.4.0 / genai 2026.4.0.0, `bare-probe.py`,
NoLlama absent] A first run on the laptop failed every image case with
`infer_request.cpp:224`, and passed on the B60 under the identical runtime,
script and model revision — which looked like a clean device result. It was
not. Two abandoned NoLlama servers were still resident holding ~14 GB of a
32 GB box while that probe ran; the model load alone took the best part of
fifteen minutes against 29.7 s once they were gone.

With the box idle, everything passes: all twelve probe cases, and a size
sweep at 224, 336, 448 and 672 px, both on one pipeline in sequence and on a
fresh pipeline per size. So **image size was not the variable either** —
that was the standing hypothesis and it is dead.

Two things changed between the failing run and the clean one — the leftover
processes were killed *and* the laptop went onto an active cooling pad — so
thermal throttling cannot be formally excluded. The memory account is the
one that fits the evidence: an allocation-shaped exception, a fifteen-minute
load, and a shared-memory iGPU asked for ~15 GB of weights on a box that had
14 GB spoken for.

**The lesson is about method, not about the model.** Check what else is
resident before reading a GPU failure on a 32 GB box, and kill your own
servers by verifying the process is gone rather than trusting the kill.

### Qwen3.8-27B int4 on the B60: fits, but not with the auto-sized KV pool

[OBSERVED 2026-09-18, driver `32.0.101.8805`, OpenVINO 2026.3.1,
`OpenVINO/Qwen3.8-27B-int4-ov` rev `2026.3.1`, VLM slot] Bare genai passes
every `bare-probe.py` case (text and image). Under NoLlama the auto-sized
pool came out at **5 GB** on top of ~15 GB of weights, and the slot died on
the 34th request of a benchmark run — a 323-char prompt, `max_tokens` 512 —
with `CL_OUT_OF_RESOURCES`, after a ~4.5k-token prefill and three 500-token
generations had already succeeded. **`--cache-size-gb 3` ran the same
sequence plus a second full pass without incident.** Whether 5 GB is a
genuine headroom problem or the driver leaks per request is not settled; the
pool size is the lever that worked. **It was the driver:** on
`32.0.101.8976` the same auto 5 GB pool ran a 35-request agent load with
~40k-token prompts, dedicated memory flat at 20.35–21.64 GiB, no error
[OBSERVED 2026-10-26, OpenVINO 2026.4.1, `main`-branch IR]. (An earlier version of this note said "a
dGPU has no shared-memory spill". That is wrong: Glimmer on this card spilled
2.2 GiB to host memory at a 3 GB pool on 2026-09-29, see
`prefix-cache.md`.)
Decode is **~23 tok/s** on this card, prefill ~1,150 tok/s (4.5k tokens in
3.9 s).

## 2. 285K box — the NPU + Ollama + ComfyUI machine

Reachable over SSH at `wossn@100.98.33.88` (Tailscale-range address). **The
SSH shell is PowerShell, not bash** — `uname`, `/dev/null` and `2>/dev/null`
all mangle, and PowerShell quoting inside a bash-side `ssh '...'` is a
reliable source of `SyntaxError`. Copy a script over and run that instead of
fighting the quoting.

**The B60 box can SSH here directly** (`ssh wossn@100.98.33.88` from
`r9-5950x`) [OBSERVED 2026-10-14]. So a model directory moves box to box
without a laptop in the middle — worth knowing before copying 10+ GB twice
over Tailscale. Mind what the destination is doing first: a big write onto a
box that is paging hard competes with the thing already running on it.

**C: is the only real disk; G: is Google Drive** [OBSERVED 2026-11-17]:
`Win32_LogicalDisk` reports G: as a FAT32 volume labelled "Google Drive",
with "free space" that tracks C: (it swung 56 → 43 → 73 GB in one night).
Never point an export or a model directory at it — it would upload. It is
also not mounted for a scheduled task (`New-Item` fails with "Could not find
a part of the path"), which is what stopped a 16 GB IR going there. C: is
1.86 TB but typically has well under 100 GB free, and exporting a 30B model
needs ~60 GB of uncompressed intermediate in `TEMP` *plus* the int4 result:
Nemotron Lightning's export died in `save_model` with `ios_base::badbit`
at 59 GB free.

**The banner problem is fixed (2026-08-24).** The login profile used to print
a shortcut banner and PSReadLine errors into every non-interactive session,
which contaminated piped output and made `scp` fail outright with `Received
message too long`. The profile now returns early when stdio is redirected
(`[Console]::IsOutputRedirected -or ::IsInputRedirected`), so `scp`, `sftp`
and `ssh host <command>` are all clean. The coreutils block below that guard
still loads, so aliases non-interactive scripts might use keep working.
Backup of the original: `Microsoft.PowerShell_profile.ps1.bak-20260824`
beside the profile.

Its NoLlama venv was on **OpenVINO 2026.1** and was upgraded to **2026.3** on
2026-08-24 — byte-identical build strings to the B60 box, so results from the
two are now comparable.

**CPU numbers from this box come at two speeds, about 3x apart** [OBSERVED
2026-12-26, "Optimal ytelse" power plan, OpenVINO 2026.5.1 and 2027.0.0-24478].
In a slow spell every OpenVINO thread on the machine runs on one logical core
(no. 23) and the other P-cores idle: Nemotron Nano-4B 8.4 tok/s against 25,
Lightning and Cascade-3 8 against 23, an 8-thread matmul 23/s against 107.
Spells lasted from one 2 s sample to at least 3 minutes and hit bare genai and
the server alike. OpenVINO still picks 8 threads; process and thread affinity,
CPU sets, EcoQoS and core parking showed no limit, and no other process was
busy. Cause unknown; Windows or Intel's scheduling is the suspect [INFERRED].
**So: interleave the arms of any CPU comparison here, repeat them, and watch
per-core load.** Two one-off comparisons that day gave false causes (a
denormals switch, then our own server). Older CPU numbers from this box may
have been taken in a slow spell.

**Its iGPU is the stock-cap, no-XMX class the community reports come from**
[OBSERVED 2026-09-11]: `OPTIMIZATION_CAPABILITIES` has no `GPU_HW_MATMUL`, and
a 60k-char (12,825-token) prompt through bare genai on `SmolLM3-3B-int8-cw`
died with *Exceeded max size of memory object allocation: requested
5,466,652,672 bytes, max 4,294,959,104* — the same ~4.29 GB cap as the 140T
in #24, which the 140V with its 27.2 GB override cannot hit. **This is the
repro box for allocation-cap reports.** `GPU_ENABLE_LARGE_ALLOCATIONS=True`
got the same prompt through (80 s prefill). Same session, same device:
`Qwen3-0.6B-int8-ov` (INT8 asymmetric, dense) prefilled the same 60k chars
cleanly with and without `DYNAMIC_QUANTIZATION_GROUP_SIZE=0`, so the #33
`matmul primitive` failure is not "int8 zero-points on a non-XMX GPU" — with
the reporter's symmetric re-convert also failing, MoE is the axis left.

Two failures seen there on 2026.1, and re-tested after the upgrade, because
"old runtime" is a tempting explanation that is only sometimes the right one:

| Failure on 2026.1 | On 2026.3 | Verdict |
|---|---|---|
| gemma-4 VLM dies at `vlm_config.cpp:34` | loads and answers | **version gap** — gemma-4 VLM needs 2026.3 |
| `LFM2-1.2B-int4-cw` dies on a broadcast shape (`infer_request.cpp:224`, dim 19 vs 10) | **still dies**, now at warmup | **not** the version. That export, or LFM2 support generally, is broken |

Also carries the local LFM2 quant experiments (several `LFM2-*` directories)
— those are the owner's, not project models, and at least one of them does
not load.

| | |
|---|---|
| CPU | **Intel Core Ultra 9 285K** (Arrow Lake) |
| GPU | NVIDIA RTX 5090 32 GB (driver `32.0.16.1742`) **+** Intel Xe-LPG iGPU (driver `32.0.101.9175`, dated 2026-11-04); OpenVINO enumerates the iGPU as `GPU.0` and the 5090 as `GPU.1` (checked 2026-12-24) |
| NPU | **Intel AI Boost, present, status OK**, driver `32.0.100.5600` (checked 2026-12-24) |
| RAM | 63 GB |
| OS | Windows 11 Pro 26300 (checked 2026-12-24) |
| WSL | **3.0.5.0** (checked 2026-12-24; was 2.9.8.0 pre-release, which brought the WSL Containers preview `wslc.exe`), Ubuntu |
| Docker | 29.10.1 (checked 2026-12-24) |
| venvs | `venv` — **OpenVINO 2026.5.1 + genai 2026.5.1.0, upgraded from 2026.4.1 on 2026-12-24 (from 2026.3.0 on 2026-10-11); date a measurement before believing its runtime** — pre-upgrade `pip freeze` in `venv\venv-freeze-before-2026.5.1.txt`; `pip check` flags `optimum-onnx 0.1.0` against `optimum 2.3.0`, which predates the upgrade; `venv-nightly` (2026.5.0-23394, built 2026-10-11); `venv-2026.3` (transformers 5.4 — the one that knows `lfm2_moe`, use it for `-Convert`), `venv-2026.3.1` (scratch, runtime-version tests only, created 2026-09-11); `venv-nemotron-main-2026.4.1` and `venv-nemotron-main-nightly` (2026.5.1.dev20261116), the Nemotron bisect stacks. |
| Ollama | 0.40.21 (checked 2026-12-24; was 0.34.0 on 2026-09-18), well stocked (gemma4, muse-glimmer, qwen3-coder-next, **qwen3.8:27b** q4_K_M pulled 2026-09-18 for the Bonsai comparison, …) |
| Bonsai-demo | `C:\devel\Bonsai-demo` — PrismML's llama.cpp fork demo, release `prism-b10685`. **Three backends installed side by side**: `bin\vulkan` (what `setup.ps1` picked on its own), `bin\cuda` (13.3 build + cudart, added 2026-09-18) and `bin\cpu`. `start_llama_server.ps1` prefers `bin\cuda` when present. Its `setup.ps1` is patched on a local branch `fix/nvidia-smi-cuda-umd-version`; `main` there is untouched upstream. **The curated copy is the private fork `aweussom/Bonsai-demo`** (clone on the B60 box at `C:\devel\aweussom\Bonsai-demo`): upstream `main` + the fix + `bench/` with the harness, every result JSON and a README on reproducing the arms, including on a laptop iGPU. Point the 285K checkout's remote at the fork if the two should stop diverging |

**Ollama runs Qwen3.8 with its MTP drafter by default** [OBSERVED 2026-09-18,
Ollama 0.34.0, `qwen3.8:27b`]: `ollama show` lists `draft_num_predict 4`
and the server log prints `draft-mtp` statistics (mean accepted length ~4.3
on a count-to-100 prompt). A decode number from this box's Ollama is a
*speculative* number unless the request sets `options.draft_num_predict=0`
— `scripts/bonsai-bench.py --ollama-opt draft_num_predict=0` does that.
Ollama with `num_gpu 0` is the CPU arm; it honours the option (17 GB model,
5-11 tok/s on the 285K).

**The Bonsai-demo setup script sends this box to Vulkan** [OBSERVED
2026-09-18, driver 616.92]: it greps `nvidia-smi` for `CUDA Version:` while
the current header reads `CUDA UMD Version: 13.4`, so `$GpuType` stays
empty and "Vulkan SDK detected" wins. Vulkan has no PQ2_0 kernels
(`MODEL-FORMATS.md` in the demo), and the result is a server that answers
correctly at **4.9 tok/s** where the CUDA build of the same release does
**132 tok/s** on the same file. Upstream issue PrismML-Eng/Bonsai-demo#176
(our measurement is posted there); PRs #170/#178/#185 fix it. Long-running
work on this box runs as a scheduled task with `New-ScheduledTaskPrincipal
-UserId $env:USERNAME -LogonType Interactive` (the `-UserId` parameter is on
the principal, not on `Register-ScheduledTask`); the benchmark chains live
as `bonsai-bench-chain*` tasks, results in `~\bench-results`.

**The only machine available for NPU-in-container work**, since the laptop is
off-limits (below). Also the cross-stack reference: Ollama/llama.cpp results
come from here.

Poor choice for an *Intel GPU* test — the RTX 5090 has populated
`/usr/lib/wsl/lib` with 24 NVIDIA libraries and zero Intel ones, so two
vendors muddy any result.

It is a **working server**. Ollama serves from it and ComfyUI runs the
graphic-novel work — ask before mutating those.

**WSL there is fair game**, granted 2026-08-24: the owner does not use WSL on
this box (that happens on the laptop), so WSL experiments do not need asking
each time. That is how it reached the pre-release channel for the B2 test.
Ollama, ComfyUI and the drivers are still ask-first.

## 3. The 258V laptop — DO NOT TOUCH WSL

| | |
|---|---|
| CPU | Intel Core Ultra 7 258V (Lunar Lake) |
| GPU | Intel Arc 140V iGPU — **~25.5 GB budget**, not the stock 16 GB (Intel Shared GPU Memory Override is on) |
| NPU | yes — **NPU 4, `DEVICE_ARCHITECTURE=4000`.** The newer generation, and not the better one for every model |
| Drivers | GPU `32.0.101.9150` (released 2026-10-08, **installed 2026-10-18**; was `8991` from 2026-09-14), NPU `32.0.100.5540` (released 2026-08-20, installed 2026-09-14, and still Intel's newest NPU driver as of 2026-10-20). Intel numbers them apart: graphics is `32.0.101.x`, the NPU is `32.0.100.x`; do not read an Arc update as an NPU one |
| venvs | `venv` — **OpenVINO 2026.4.1 + genai 2026.4.1.0, upgraded from 2026.4.0 on 2026-10-11** (2026.4.0 since 2026-09-23; anything measured here before that is a 2026.3.1 number); `venv-nightly` (2026.5.0-23394, refreshed 2026-10-11) |

**WSL and Docker: hands off.** The owner needs this machine to work and is
unwilling to have WSL messed with on it. That is a hard constraint, not a
preference — do not install, update or reconfigure either, here, ever.

**Drivers: ask first, and the owner does the reboot** — see *Drivers* below.
The NPU work in Aug–Sep 2026 happened here because it is the only NPU 4; it
was asked for each time. Consent does not carry to the next swap.

Running scripts, probes and model loads needs no permission — that is what
the box is for.

Also, for benchmarking: a busy 140V reads about **30% low**, so numbers from
this machine are not comparable to the desktops unless it is otherwise idle.

**It is the only NPU 4 we have**, so every NPU-generation comparison needs it
and the 285K together.

### The override is lost easily, and restoring it needs elevation

[OBSERVED 2026-09-13] The budget collapsed from 25.34 GB to **16.5 GB** — the
stock ~50%-of-RAM default — and Intel Graphics Software crashed when used
normally. **The fix was running Intel Graphics Software as Administrator**;
the split could then be changed, and `GPU_DEVICE_TOTAL_MEM_SIZE` came back to
**27,208,896,512**, byte-identical to the 2026-09-01 reading.
[OBSERVED 2026-09-16] Not a quirk of this laptop: the #38 reporter's Arc 140T
box shows the same thing — toggle disabled, app crashes on the attempt — so
"run it elevated" is now in the user docs (`docs/API.md`).

Three hypotheses died on the way, and each is worth not re-running:

- **Not HVCI.** Memory Integrity was on before and is still on after
  (`Enabled = 1`, VBS status 2, services {1,2,3,4}). It never mattered.
- **Not the BIOS.** A flash from 1.14 (N4IET28W) to 1.16 (N4IET30W) happened
  in the same session and looked causal for a while. It was not — the
  elevation is what changed the outcome. Do not spend a reflash on this.
- **Not the adapter key.** `SharedSystemMemorySize`, `DedicatedSegmentSize` and
  `AllowSharedMemoryOverride` under the adapter key are **absent in both
  states**, at 16.5 GB and at 25.3 GB. Reading them tells you nothing; they
  are not the mechanism.

**The real lever is one registry value** [OBSERVED 2026-10-04, #38]:
`HKLM\SYSTEM\CurrentControlSet\Control\GraphicsDrivers\MemoryManager`,
`SystemPartitionCommitLimitPercentage`. The Intel app is only a front end
for it; this laptop read 87 while the budget was 27.2 GB. Found by
TL-A-B-S in #38, whose slider never committed even elevated. When the app
will not take, set it directly from an elevated shell and reboot (57 is
the default):

```powershell
reg add "HKLM\SYSTEM\CurrentControlSet\Control\GraphicsDrivers\MemoryManager" /v SystemPartitionCommitLimitPercentage /t REG_DWORD /d 87 /f
```

[OBSERVED 2026-11-06] Driver .9150 reset it to 57 here (budget back to
16.45 GB), and elevating the app no longer helped. Check the value after
every driver update.

[OBSERVED 2026-11-08] Set to 85 from PowerShell, rebooted: the runtime
reports 24.7 GB on driver 32.0.101.9150. The direct write survives where
the app did not.

**The only trustworthy check** is the runtime's own view:

```powershell
.\venv\Scripts\python.exe -c "import openvino as ov; c=ov.Core(); print('%.1f GB' % (c.get_property('GPU','GPU_DEVICE_TOTAL_MEM_SIZE')/2**30))"
```

Note the adapter's *name* is literally `Intel(R) Arc(TM) 140V GPU (16GB)` — a
driver INF label that appears in Task Manager, the registry `DriverDesc` and
OpenVINO's `FULL_DEVICE_NAME`. It is not a measurement and does not change
with the override. `Win32_VideoController.AdapterRAM` reports 4.00 GB, the
int32 overflow. Both are traps.

Shared GPU memory is a **ceiling, not a carve-out**: with the override active
and nothing loaded, Windows still reported 25.26 GB of 31.52 GB free. A drop
in available RAM means a model is resident, not that the iGPU reserved it.

**The memory override also moved the per-allocation cap, and that costs repro
ability** [OBSERVED 2026-09-01]: `GPU_DEVICE_MAX_ALLOC_MEM_SIZE` reads
**27,208,896,512** here against the ~4.29 GB (`4,294,959,104`) a stock iGPU
reports — which is what users actually have. So this box **cannot reproduce an
allocation-cap bug** at any sane prompt length: the dense `[1,1,S,S]` mask that
dies at 67k tokens elsewhere would need ~165k tokens here. When a report names
*"Exceeded max size of memory object allocation"*, reach for another box, and
never read a clean run here as a refutation (issue #24).

## A discrete GPU evicts its VRAM on idle; an integrated one does not

[OBSERVED 2026-09-13] On the B60 box a loaded model disappears from the card
about 80 seconds after the last request and is copied back on the next one.
**NoLlama is not doing it** — `/health` reports `ready` throughout, the
allocation is never released (committed memory is unchanged), and at
`--idle-timeout 0` the unload watchdog thread is never even constructed.

| | Arc Pro B60 (discrete) | Arc 140V (integrated) |
|---|---|---|
| idle eviction | **20.34 GB → 0 at 80s, 80s, 79s** (3/3) | none — 15.90 → 15.82 GB over 4 min (09-13); commit flat at 5.17 GB across **210 min** (09-15) |
| where it goes | +20.1 GB into host RAM, 1:1 | nowhere; its VRAM *is* host RAM |
| next request | ~10s TTFT (copied back over PCIe) | **0.1s** after 300s idle (09-13); **1.35s** after 210 min idle, against a 1.42s cold baseline (09-15) |

**The iGPU column's long window, and a trap inside it.** [OBSERVED 2026-09-15,
140V, `Qwen3-8B-int4-ov`, bare genai, driver `32.0.101.8991`] Rungs of 5, 45,
120 and 210 minutes of untouched idle all generated in 1.19–1.35s against a
1.42–1.55s cold baseline — so an iGPU allocation does not decay with time, and
the 4-minute window above was simply too short to say so with any weight. The
trap is the **working set**: on a run competing for RAM it fell 5.06 → 0.16 GB
while commit held at 5.22 GB, and on a quiet run it stayed flat at 4.96 GB for
all 211 samples of the 210-minute rung. Same box, same model, same day. **The
trim tracks memory pressure, not idle time**, and a reader watching only Task
Manager's working-set column will call it an unload when the allocation is
perfectly alive. Read commit. Probe: `scripts/idle-residency-probe.py`.

**The dGPU penalty plateaus — three hours costs no more than forty-five.**
[OBSERVED 2026-09-16, Arc Pro B60, `Qwen3-8B-int4-ov`, bare genai, driver
`32.0.101.8805`, OpenVINO 2026.3.1] Same model and build as the 140V run
above, so the device is the only variable. Warm baseline **0.60 s**, then
**1.82 s** after 5 min idle and **3.68 / 3.13 / 3.02 s** after 45 / 120 / 180
min. So the copy-back cost saturates once eviction has fully happened,
somewhere between 5 and 45 minutes, and does not keep growing with idle
length. The 5-minute rung is cheap because it caught the eviction partway
through, **not** because a short idle is safe.

Read that against the ~10 s TTFT in the table: this model is 4.55 GB against
the ~20 GB one measured there, and ~3 s of penalty at a quarter of the size is
consistent with a cost that scales with bytes moved. The probe samples **host**
counters only and never the GPU — a VRAM query during the idle window would be
the keepalive touch whose absence is under test — so eviction here is inferred
from the host-side signature (working set ~4.6–5.0 GB after a generate, trimmed
to 0.4–2.5 GB across the idle, commit steady at 5.70 GB), not measured on the
card.

Both arms failed to reproduce issue #38, where a reporter's 140T poisoned its
OpenCL context after 2–3 hours at `--idle-timeout 0`. A null result is **not**
a refutation: his model is ~15 GB inside a stock 32 GB shared ceiling against
4.55 GB inside the laptop's 27.2 GB override, and his driver was
`32.0.101.8508`. Model-against-budget is the untested axis — **and we cannot
test it.** The 285K was the candidate because its iGPU is stock-cap, but it has
no `GPU_HW_MATMUL` and his Arc Pro 140T reports `XMX: yes`, so it matches his
allocation cap and not his maths units. No box here is a stock-cap iGPU *with*
XMX. An attempt on the 285K with his own `gemma-4-26b-a4b-it-int4-ov` was
killed after ~35 minutes of pagefile thrashing that never finished loading.

**It is not memory pressure.** The first eviction fired with **21.5 GB of
host RAM free**. Two separate explanations built on pressure were proposed and
both were wrong; what settled it was logging residency against wall clock and
finding a flat ~80s timer.

The tell in Task Manager is a **1:1 swap**: dedicated VRAM falls, host memory
rises by the same amount, **disk stays at 0%**, and GPU utilisation spikes to
~100% on the way back in — that spike is the copy, not inference.

**It never touches the M.2, and the wording matters.** The weights are copied
between host RAM and VRAM, not re-read from storage: measured 10.46 -> 30.59
GB of host memory at one eviction, +20.1 GB against the 20.34 GB that left the
card. So the cost scales with PCIe bandwidth and WDDM overhead, not with
storage speed — a faster SSD would not help. Call it "evicted to host RAM and
copied back", never "reloaded", which implies a disk read and sends the next
reader looking in the wrong place. (Disk DOES appear if the host is
over-committed, because then the host-side copy is itself paged: that is what
a 97% disk reading during the 24 GB CPU-pool era was, and it is a different
problem.)

**How often this actually bites: almost always.** [OBSERVED 2026-09-13,
passive 5s sampling, two comparable windows of ~2h15m each on the same box and
model]

| | evictions | time the model was resident |
|---|---|---|
| before `--gpu-keepalive` | **5** | **5%** (903 of 955 samples at ~0 GB) |
| after | **0** | **100%** (3 of 909, all pre-first-ping) |

Read the second column twice. Un-mitigated, the model spent **95% of an
interactive session evicted**, so essentially every turn paid the copy-back
and the occasional fast one was luck — the user happened to ask again inside
the 80s window. Any timing taken on a discrete GPU before `e17c291` is a
mixture of warm and copied-back turns with no way to separate them from the
wall clock, and should be re-measured rather than trusted.

**Mitigation:** `--gpu-keepalive` (default 60s) pings an idle dGPU slot with a
one-token generate. It never arms on an iGPU or CPU — `_keepalive_eligible`
gates on OpenVINO's `FULL_DEVICE_NAME`, which ends in `(dGPU)` or `(iGPU)`.

**Why it matters most for agent work:** a human reading a turn before replying
crosses 80s constantly, so the reload is paid on *most* turns rather than
once. A benchmark loop never idles and never sees it — which is why the B60
ran for weeks without this showing up.

## Drivers — never forcibly, but never stale either

Two halves, and the second is the one that gets forgotten.

**Never update a driver unprompted.** Ask, and let the owner reboot. Leading
edge, not bleeding edge: a driver swap costs a reboot on a machine someone is
working on, and it can move a result you are mid-way through explaining.

**But do not let a box drift.** Users run the latest driver, and when
something breaks, *updating the driver is the first thing they will try* —
and the first thing Intel will tell them to try. Two consequences we have
already paid for:

- **A bug reported from a stale driver gets closed as "update your driver."**
  The LFM2 report only survived contact with Intel because we were on
  32.0.100.5540 and could say the failure is byte-identical on two driver
  generations. On 4778 alone it would have been dismissed in one reply, and
  correctly so.
- **A bug we cannot reproduce may simply be newer than us.** If a user is on
  a driver we have never run, "works here" means nothing.

So: **record the driver with every measurement**, and check the gap before
believing a negative result. `explain_genai_error` and the model cards name
driver versions for this reason.

Read 2026-09-01:

| Box | GPU driver | NPU driver |
|---|---|---|
| 258V laptop | `32.0.101.8991` (driver date 2026-08-24, **checked 2026-09-13**) — current | `32.0.100.5540` (2026-08-20) — current |
| 285K | `32.0.101.9175` (2026-11-04, **checked 2026-12-24**; Xe-LPG; the RTX 5090 is on `32.0.16.1742`) | `32.0.100.5600` (**checked 2026-12-24**) |
| B60 box | `32.0.101.8805` (re-checked 2026-09-13, unchanged) — **now the stale box** | none (no NPU) |

**The laptop is no longer behind (2026-09-13)** — it is on `.8991`, the
release named as latest below. That inverts the warning in the paragraph
that follows: cross-box GPU comparisons now carry a **driver delta between
the laptop and the B60** (`.8991` vs `.8805`), and the B60 is the side to
bring forward.

**2026-10-05: `.9033` exists** (the #33 reporter runs it), so the laptop is
one release behind again. Deliberately not updated (Tommy, 2026-10-05): it
gets the new driver when a test needs it, not before. A test needs it when
its result goes upstream or into an issue, or when we are trying to
reproduce a report from a newer driver. Update the driver first, then measure.

Latest Intel Arc driver at that date was **`32.0.101.8991`** (2026-08-25,
WHQL, re-certified 08-29), with `.8974` before it on 08-15 — per the driver
trackers; intel.com 403s an automated fetch, so confirm by hand before
acting. **Both boxes are two releases behind on the GPU**, so a GPU negative
from either is worth re-checking against a current driver before it is
believed — which matters right now, because the gemma-4-E4B work (issue #24)
is a GPU story.

**Both NPUs are on 5540 since some time before 2026-10-19** (found that day;
the update date is not recorded). Every NPU 3 positive control from before
then — including the one in the #38100 report — was taken on 4778, and was
like-for-like against NPU 4 on 4778. An NPU 3 result from 2026-10-19 on is a
5540 number, so NPU 3 vs NPU 4 is now a same-driver comparison by default.

Read them back with:

```powershell
Get-CimInstance Win32_VideoController | Select-Object Name, DriverVersion, DriverDate
Get-CimInstance Win32_PnPSignedDriver |
  Where-Object { $_.DeviceName -match 'AI Boost' } |
  Select-Object DeviceName, DriverVersion, DriverDate
```

From inside OpenVINO, the NPU reports its own:
`core.get_property("NPU", "NPU_DRIVER_VERSION")` — note that this reads the
*running* driver, so it still shows the old one after an install until the
machine reboots. That gap cost a day once: pnputil said 5540, every process
said 4778, and the difference was a pending reboot.

## Choosing a machine

| Question | Machine | Why |
|---|---|---|
| The full device matrix for a new model | all three | CPU+B60 here, iGPU+NPU4 on the laptop, NPU3+Xe-LPG on the 285K |
| Intel GPU / OpenVINO GPU plugin | B60 box | the only Intel GPU; an RX 580 sits beside it, but OpenVINO's GPU plugin is Intel-only so enumeration stays unambiguous |
| iGPU behaviour | laptop (140V) or 285K (Xe-LPG) | two iGPU generations; the B60 is discrete and not a substitute |
| NPU behaviour | **both** — 285K is NPU 3, laptop is NPU 4 | one NPU proves nothing; the generation has been the whole variable before |
| NPU in a container | 285K only | the laptop's WSL/Docker is off-limits |
| An allocation-cap or per-buffer-limit report | **not** the laptop | its cap is 27.2 GB, ~6x a stock iGPU |
| NPU in a container | 285K only | ditto, and it already has WSL + Docker |
| Ollama / llama.cpp comparison | 285K | that is where Ollama lives |
| Big-model memory pressure, **CPU loads** | 285K (63 GB) | the B60 box has half the RAM |
| Big MoE on an iGPU | **nowhere here** | the 285K's no-XMX iGPU stages ~3x the weights in shared memory and pages the box to a standstill (TODONT, 2026-09-11); the laptop's 140V has XMX and a 25.5 GB budget — ask the owner first |
| Anything needing a spare reboot | **not** the laptop | see above |
