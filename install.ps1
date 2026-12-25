#requires -Version 7.0
# install.ps1 — NoLlama setup: venv, dependencies, model selection
#
# Usage:
#     .\install.ps1                       # interactive setup
#     .\install.ps1 -SkipModel            # venv + deps only
#     .\install.ps1 -HfToken hf_xxx       # auth for gated/private models
#     .\install.ps1 -Nightly              # OpenVINO nightly stack in venv-nightly/
#
# Detects available devices (NPU, GPU, CPU), then asks what you want to DO
# (chat / coding agent / vision / combos) and places each model on the best
# device. Coding-agent models (OpenCode / Copilot, tool-calling) and CPU are
# first-class choices, not buried.
#
# -HfToken: a HuggingFace access token (https://huggingface.co/settings/tokens).
# Only needed for gated or private models — the curated OpenVINO models are
# public and download anonymously. We can't rely on 'hf auth login' here
# because this script is what installs 'hf' in the first place, so the token
# is passed through the HF_TOKEN env var that huggingface_hub reads at
# download time.
#
# -Nightly: build a SECOND venv (venv-nightly/) on the OpenVINO nightly
# wheels instead of touching venv/. Some Intel-published IRs land months
# before the runtime that reads them ships — Qwen3.8-27B needs OpenVINO
# 2026.4.0-nightly and an openvino-genai nightly from 2026-08-14+. Nightly
# wheels change daily and Intel marks those exports EXPERIMENTAL, so the
# stable venv keeps its reproducible requirements.txt and the generated
# start.ps1 records which venv it belongs to. Models that need this stack
# carry "requires_nightly": true in models.json and are hidden from the
# menus unless -Nightly is passed.

param(
    [switch]$SkipModel,
    [string]$HfToken,
    [switch]$Nightly,
    # Override if the nightly index moves, or point at a local wheel dir.
    [string]$NightlyIndex = "https://storage.openvinotoolkit.org/simple/wheels/nightly",
    # Catch-all. 'pwsh -File install.ps1 -Unknown' does NOT error: it binds what
    # it recognises, drops the rest, and runs with exit 0. Passing -Nightly to a
    # checkout that predates it therefore looked like success while building the
    # STABLE venv (hit twice, 2026-08-18).
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$ExtraArgs
)

if ($ExtraArgs) {
    Write-Host "ERROR: unrecognized argument(s): $($ExtraArgs -join ', ')" -ForegroundColor Red
    Write-Host "  Flags: -Nightly -SkipModel -HfToken <token> -NightlyIndex <url>" -ForegroundColor Yellow
    Write-Host "  If you expected one of these, check you are on a branch that has it:" -ForegroundColor Yellow
    Write-Host "    git branch --show-current" -ForegroundColor Yellow
    exit 1
}

# Drop PATH entries this session cannot traverse. Windows refuses to cross a
# user-created junction under a network logon (an SSH session), and pip walks
# PATH during install: it dies with ERROR_UNTRUSTED_MOUNT_POINT / WinError 448.
# The OpenAI Codex CLI ships exactly such a junction at
# %LOCALAPPDATA%\Programs\OpenAI\Codex\bin. Probed rather than name-matched,
# so any future offender is handled too. Interactive installs never see this.
$badPath = @()
$env:Path = (($env:Path -split ';') | Where-Object {
    if (-not $_) { return $false }
    try { Get-ChildItem -LiteralPath $_ -ErrorAction Stop | Out-Null; $true }
    catch { $script:badPath += $_; $false }
}) -join ';'
if ($badPath) {
    Write-Host "[i] Ignoring $($badPath.Count) untraversable PATH entry/entries for this install:" -ForegroundColor DarkGray
    $badPath | ForEach-Object { Write-Host "      $_" -ForegroundColor DarkGray }
}

$ErrorActionPreference = "Stop"
$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$ModelsRoot = Join-Path $HOME "models"
Push-Location $ScriptDir

# Make a passed HF token available to every 'hf download' below. huggingface_hub
# reads HF_TOKEN from the environment automatically, so the download calls need
# no change. Only set when -HfToken was given; otherwise any token already
# stored via 'hf auth login' is used as before.
if ($HfToken) {
    $env:HF_TOKEN = $HfToken
    Write-Host "[+] HF token set for this session (gated/private model auth)" -ForegroundColor DarkGray
}

# Cross-platform venv layout: Windows uses Scripts/<tool>.exe, POSIX uses bin/<tool>.
$VenvBinDir = if ($IsWindows) { "Scripts" } else { "bin" }
$ExeExt     = if ($IsWindows) { ".exe" }   else { "" }

Write-Host ""
Write-Host "=== NoLlama Install ===" -ForegroundColor Cyan
Write-Host ""

# ---------------------------------------------------------------------------
# 1. Create venv
# ---------------------------------------------------------------------------

# -Nightly gets its own venv so a nightly experiment can never leave the
# stable install in a half-upgraded state. Both are complete NoLlama runtimes;
# start.ps1 is generated pointing at whichever one built it.
$VenvName = if ($Nightly) { "venv-nightly" } else { "venv" }
$VenvDir  = Join-Path $ScriptDir $VenvName

if ($Nightly) {
    Write-Host "[!] Nightly mode: building $VenvName/ on OpenVINO nightly wheels." -ForegroundColor Yellow
    Write-Host "    Your stable venv/ is left untouched. Nightly builds are not" -ForegroundColor DarkGray
    Write-Host "    reproducible and Intel marks the models needing them EXPERIMENTAL." -ForegroundColor DarkGray
    Write-Host "    Index: $NightlyIndex" -ForegroundColor DarkGray
    Write-Host ""
    # optimum-intel is installed from git in this stack (qwen3_5 VLM support
    # is unreleased), and pip shells out to git to fetch it.
    if (-not (Get-Command git -ErrorAction SilentlyContinue)) {
        Write-Host "ERROR: -Nightly needs 'git' on PATH (optimum-intel installs from GitHub)." -ForegroundColor Red
        Pop-Location; exit 1
    }
}

# Validate existing venv. A venv that was moved or renamed is genuinely dead:
# every script launcher bakes the absolute path to python.exe into itself at
# install time, so they all fail with "Unable to create process". Catch that
# here and recreate, rather than failing mid-install. The probe itself must
# not use one of those launchers — see the comment on the check below.
function Remove-VenvOrExplain {
    <#
    Delete a venv directory, naming the process that prevents it.

    Why: Windows refuses to delete a file a running process has open, so a
    NoLlama server still serving from this venv makes Remove-Item throw
    mid-install. With $ErrorActionPreference = "Stop" that aborts the whole
    installer on an error that says "access denied" and not "your server is
    still running" — which is the one thing the user needs to be told.
    Observed 2026-09-13 on the B60 (a server left running over SSH).

    In: the venv directory. Out: nothing on success; on failure it prints the
    holding process ids and exits 1, because continuing would build on top of
    a venv that is half-deleted.
    #>
    param([string] $Dir)

    try {
        Remove-Item -Recurse -Force $Dir -ErrorAction Stop
    } catch {
        Write-Host ""
        Write-Host "ERROR: could not delete $Dir" -ForegroundColor Red
        $holders = @(Get-Process python, pythonw -ErrorAction SilentlyContinue |
                     Where-Object { $_.Path -and $_.Path.StartsWith($Dir, [StringComparison]::OrdinalIgnoreCase) })
        if ($holders) {
            Write-Host "  A process is still using it - almost certainly a running NoLlama:" -ForegroundColor Yellow
            foreach ($h in $holders) { Write-Host "    PID $($h.Id)  $($h.Path)" -ForegroundColor Yellow }
            Write-Host "  Stop it and re-run:" -ForegroundColor Yellow
            Write-Host "    Stop-Process -Id $($holders[0].Id) -Force" -ForegroundColor Yellow
        } else {
            Write-Host "  $($_.Exception.Message)" -ForegroundColor Yellow
            Write-Host "  Nothing obvious is holding it; close anything using the venv and re-run." -ForegroundColor Yellow
        }
        exit 1
    }
}

function Get-OpenVinoPythonMinors {
    <#
    Ask PyPI which Python 3.x minors the current openvino AND openvino-genai
    release wheels exist for.

    Why: OpenVINO ships compiled cp3XX wheels only, and lags new Pythons. On a
    distro whose python3 is newer (3.15, issue #62) pip says "No matching
    distribution found for openvino>=..." and nothing more, which reads like a
    typo in requirements.txt. Asking PyPI instead of hardcoding 3.14 keeps the
    bound from going stale the day OpenVINO adds the next Python.
    [OBSERVED 2026-11-25] 2026.4.1 of both packages: cp310..cp314.
    [OBSERVED 2026-12-08] 2026.5.0 of both packages: cp311..cp315. The
    window moves at both ends: 3.10 dropped as 3.15 arrived.

    In: nothing; needs pypi.org, same as pip does. Out: sorted int[] of minors
    present for both packages, or $null with a printed warning when PyPI cannot
    be asked. $null means "upper bound unknown", never "everything is fine".
    #>
    $common = $null
    foreach ($pkg in @("openvino", "openvino-genai")) {
        try {
            $meta = Invoke-RestMethod -Uri "https://pypi.org/pypi/$pkg/json" -TimeoutSec 20
        } catch {
            Write-Host "[!] Could not ask PyPI which Pythons $pkg supports: $($_.Exception.Message)" -ForegroundColor Yellow
            Write-Host "    Upper-bound check skipped. If pip later says 'No matching distribution'," -ForegroundColor DarkGray
            Write-Host "    your Python is probably newer than OpenVINO's wheels." -ForegroundColor DarkGray
            return $null
        }
        $minors = @()
        foreach ($file in $meta.urls) {
            if ($file.filename -match '-cp3(\d+)-') { $minors += [int]$Matches[1] }
        }
        $minors = @($minors | Sort-Object -Unique)
        if ($minors.Count -eq 0) {
            Write-Host "[!] PyPI lists no cp3XX wheels for $pkg $($meta.info.version); upper-bound check skipped." -ForegroundColor Yellow
            return $null
        }
        if ($null -eq $common) {
            $common = $minors
        } else {
            $common = @($common | Where-Object { $minors -contains $_ })
        }
    }
    return ,$common
}

function Get-PythonVersion {
    <#
    Run a Python command and report its version and real executable path.

    Why: 'python' on PATH may be the Microsoft Store stub (exists, runs
    nothing), and 'py -3.13' is a launcher, not an interpreter; the venv
    must be made from the interpreter itself.

    In: command name plus launcher args (e.g. 'py', @('-3.13')). Out:
    @{ Major; Minor; Exe } or $null when the command is missing or does not
    run Python.
    #>
    param([string] $Cmd, [string[]] $CmdArgs = @())

    if (-not (Get-Command $Cmd -ErrorAction SilentlyContinue)) { return $null }
    $out = & $Cmd @CmdArgs -c "import sys; print(sys.version_info[0], sys.version_info[1], sys.executable)" 2>$null
    if ($LASTEXITCODE -ne 0 -or -not $out) { return $null }
    $line = @($out)[-1]
    $parts = $line -split ' ', 3
    if ($parts.Count -ne 3) { return $null }
    return @{ Major = [int]$parts[0]; Minor = [int]$parts[1]; Exe = $parts[2] }
}

# Which Python minors OpenVINO has wheels for. -Nightly skips the question:
# the nightly index can carry a Python before the release does, and refusing
# one there would block exactly the experiment -Nightly exists for.
$OkMinors = $null
if ($Nightly) {
    Write-Host "[i] -Nightly: not checking Python against the release wheels on PyPI." -ForegroundColor DarkGray
} else {
    Write-Host "Asking PyPI which Python versions OpenVINO has wheels for..."
    $OkMinors = Get-OpenVinoPythonMinors
    if ($OkMinors) {
        Write-Host "[OK] OpenVINO wheels exist for Python 3.$($OkMinors[0]) - 3.$($OkMinors[-1])"
    }
}

if (Test-Path $VenvDir) {
    # Probe with python.exe -m pip, NEVER pip.exe. pip.exe is a generated
    # console-script shim, and an application-control policy can refuse to run
    # one while python.exe from the same venv is fine — that is the B60 box
    # (docs/dev/machines.md: venv\Scripts\hf.exe is blocked the same way).
    # Probing the shim made a HEALTHY venv look broken there, and the broken
    # branch below deletes without asking, so this mis-probe was one stray
    # process away from destroying a working install on a machine where pip
    # cannot easily rebuild one (its PyPI downloads die on an SSL record-MAC
    # error). Verified 2026-09-13 on the B60: pip.exe --version produces
    # nothing, python.exe -m pip --version prints pip 26.2.1.
    $venvPython = Join-Path $VenvDir $VenvBinDir "python$ExeExt"
    $venvOk = $false
    if (Test-Path $venvPython) {
        & $venvPython -m pip --version 2>&1 | Out-Null
        $venvOk = ($LASTEXITCODE -eq 0)
    }
    if ($venvOk) {
        # Show what's actually installed: "venv exists" hid that the runtime
        # could be releases behind (requirements.txt floors are >=, so a
        # fresh venv always gets the newest OpenVINO).
        $genaiVer = & $venvPython -c "import openvino_genai as og; print(og.__version__)" 2>$null
        $venvPy = Get-PythonVersion -Cmd $venvPython
        # A venv without openvino-genai on a Python OpenVINO has no wheels for
        # is what a failed first run leaves behind (issue #62). Reusing it
        # fails the same way forever, and it holds nothing worth keeping.
        if (-not $genaiVer -and $OkMinors -and $venvPy -and ($OkMinors -notcontains $venvPy.Minor)) {
            Write-Host "[!] $VenvName runs Python $($venvPy.Major).$($venvPy.Minor), which OpenVINO has no wheels for," -ForegroundColor Yellow
            Write-Host "    and has no OpenVINO in it. Deleting it to rebuild on a supported Python." -ForegroundColor Yellow
            Remove-VenvOrExplain -Dir $VenvDir
            $venvOk = $false
        }
        # A working venv on a Python the release has since dropped (3.10, gone
        # with OpenVINO 2026.5) cannot meet requirements.txt's floor: pip would
        # stop at "No matching distribution" and never name Python as the cause.
        # It still runs, so ask before deleting it.
        elseif ($genaiVer -and $OkMinors -and $venvPy -and ($OkMinors -notcontains $venvPy.Minor)) {
            Write-Host "[!] $VenvName runs Python $($venvPy.Major).$($venvPy.Minor) with openvino-genai $genaiVer." -ForegroundColor Yellow
            Write-Host "    Current OpenVINO needs Python 3.$($OkMinors[0]) - 3.$($OkMinors[-1]), so this venv cannot be upgraded." -ForegroundColor Yellow
            $reply = Read-Host "    Delete it and rebuild on a supported Python? [y/N]"
            if ($reply -notin @("y", "Y", "yes")) {
                Write-Host "Nothing changed. The existing venv still works with start.ps1." -ForegroundColor Yellow
                Pop-Location; exit 1
            }
            Remove-VenvOrExplain -Dir $VenvDir
            $venvOk = $false
        }
    }
    if ($venvOk) {
        if (-not $genaiVer) { $genaiVer = "openvino-genai not installed?" }
        Write-Host "[OK] $VenvName already exists (openvino-genai $genaiVer)"
        Write-Host "     Recreating it pulls the newest OpenVINO runtime." -ForegroundColor DarkGray
        $reply = Read-Host "     Delete and recreate venv for a fresh install? [y/N]"
        if ($reply -in @("y", "Y", "yes")) {
            Remove-VenvOrExplain -Dir $VenvDir
        }
    } elseif (Test-Path $VenvDir) {
        Write-Host "[!] $VenvName at $VenvDir is broken (likely moved from another path). Recreating..." -ForegroundColor Yellow
        Remove-VenvOrExplain -Dir $VenvDir
    }
}

if (-not (Test-Path $VenvDir)) {
    # Windows ships 'python'; most Linux distros only ship 'python3'. The
    # default one wins if OpenVINO has wheels for it. If not (a distro on
    # 3.15, issue #62), try each supported minor by name: 'py -3.X' on
    # Windows, 'python3.X' on Linux. After the venv exists, plain 'python'
    # resolves to the venv's binary on both platforms.
    $candidates = @()
    if ($IsWindows) {
        $candidates += @{ Cmd = "python";  CmdArgs = @() }
        $candidates += @{ Cmd = "python3"; CmdArgs = @() }
    } else {
        $candidates += @{ Cmd = "python3"; CmdArgs = @() }
        $candidates += @{ Cmd = "python";  CmdArgs = @() }
    }
    if ($OkMinors) {
        $newestFirst = @($OkMinors | Sort-Object -Descending)
        foreach ($m in $newestFirst) {
            if ($IsWindows) {
                $candidates += @{ Cmd = "py"; CmdArgs = @("-3.$m") }
            } else {
                $candidates += @{ Cmd = "python3.$m"; CmdArgs = @() }
            }
        }
    }

    $sysPython = $null
    $rejected = @()
    foreach ($c in $candidates) {
        $label = (@($c.Cmd) + $c.CmdArgs) -join ' '
        $found = Get-PythonVersion -Cmd $c.Cmd -CmdArgs $c.CmdArgs
        if (-not $found) { continue }
        $ver = "$($found.Major).$($found.Minor)"
        if ($found.Major -ne 3 -or $found.Minor -lt 11) {
            $rejected += "$label -> Python $ver (too old, need 3.11+)"
            continue
        }
        if ($OkMinors -and ($OkMinors -notcontains $found.Minor)) {
            $rejected += "$label -> Python $ver (no OpenVINO wheels for it)"
            Write-Host "[i] Skipping '$label': Python $ver, OpenVINO has no wheels for it. Looking for another." -ForegroundColor DarkGray
            continue
        }
        $sysPython = $found
        break
    }
    if (-not $sysPython) {
        $range = if ($OkMinors) { "3.$($OkMinors[0]) - 3.$($OkMinors[-1])" } else { "3.11+" }
        Write-Host "ERROR: no Python in the range OpenVINO supports ($range) was found." -ForegroundColor Red
        if ($rejected) {
            Write-Host "  Found, but unusable:" -ForegroundColor Yellow
            foreach ($r in $rejected) { Write-Host "    $r" -ForegroundColor Yellow }
        } else {
            Write-Host "  Neither 'python' nor 'python3' runs from PATH." -ForegroundColor Yellow
        }
        # Suggest the newest supported minor; 3.13 when PyPI could not be asked.
        $suggest = "3.13"
        if ($OkMinors) { $suggest = "3.$($OkMinors[-1])" }
        Write-Host "  Install a Python in $range alongside your current one:" -ForegroundColor Yellow
        Write-Host "    Windows: winget install -e --id Python.Python.$suggest" -ForegroundColor Yellow
        Write-Host "    Linux:   your package manager (e.g. python$suggest), or: uv python install $suggest" -ForegroundColor Yellow
        Write-Host "  The installer finds it by name; it does not need to be the default python." -ForegroundColor Yellow
        Pop-Location; exit 1
    }
    Write-Host "Creating Python $VenvName (using $($sysPython.Exe), Python $($sysPython.Major).$($sysPython.Minor))..."
    & $sysPython.Exe -m venv $VenvDir
    if (-not $?) { Write-Host "ERROR: Failed to create venv." -ForegroundColor Red; Pop-Location; exit 1 }
    Write-Host "[OK] $VenvName created"
}

$ActivateScript = Join-Path $VenvDir $VenvBinDir "Activate.ps1"
& $ActivateScript

Write-Host "Installing dependencies..."
python -m pip install --upgrade pip wheel setuptools 2>&1 | Out-Null
if ($Nightly) {
    # Two passes, deliberately. Everything that lives on PyPI installs
    # normally; only the three OpenVINO packages get --pre against the
    # nightly index. A single --pre pass over the whole set would also let
    # pip pick release candidates of numpy/pillow/etc, which is a different
    # (and unwanted) experiment.
    python -m pip install -r (Join-Path $ScriptDir "requirements-nightly.txt")
    if (-not $?) { Write-Host "ERROR: pip install failed (base deps)" -ForegroundColor Red; Pop-Location; exit 1 }

    Write-Host "Upgrading OpenVINO to nightly..." -ForegroundColor Yellow
    python -m pip install --pre -U openvino openvino-tokenizers openvino-genai --extra-index-url $NightlyIndex
    if (-not $?) { Write-Host "ERROR: pip install failed (nightly OpenVINO)" -ForegroundColor Red; Pop-Location; exit 1 }

    # Print what actually landed. The versions are the thing to quote when
    # reporting a nightly result upstream — "openvino nightly" is not a
    # reproducible statement, "2026.4.0.dev20260814" is.
    $ovVers = python -c "import openvino, openvino_genai; print(openvino.__version__); print(openvino_genai.__version__)" 2>$null
    if ($ovVers) {
        $lines = @($ovVers -split "`r?`n" | Where-Object { $_ })
        Write-Host "[OK] Nightly runtime: openvino $($lines[0])" -ForegroundColor Green
        Write-Host "                      openvino-genai $($lines[1])" -ForegroundColor Green
        Write-Host "     Quote these two lines in any bug report." -ForegroundColor DarkGray
    } else {
        Write-Host "[!] Installed, but 'import openvino_genai' failed - the nightly may be broken today." -ForegroundColor Yellow
        Write-Host "    Retry tomorrow, or pin an older nightly with -NightlyIndex." -ForegroundColor DarkGray
    }
} else {
    python -m pip install -r (Join-Path $ScriptDir "requirements.txt")
    if (-not $?) { Write-Host "ERROR: pip install failed" -ForegroundColor Red; Pop-Location; exit 1 }
}
Write-Host "[OK] Dependencies installed"
Write-Host ""

# ---------------------------------------------------------------------------
# 2. Detect devices
# ---------------------------------------------------------------------------

Write-Host "Detecting devices..." -ForegroundColor Cyan
# Mirror nollama.py's detect_devices(): canonical-keyed {kind: {id, name}}.
# Filter non-Intel GPUs (NVIDIA/AMD enumerated via OpenCL are unusable —
# crash with CL_INVALID_VALUE at warmup). Normalize multi-GPU enumeration
# (GPU.0/GPU.1) to a single canonical "GPU" entry pointing at the first
# Intel GPU; "id" preserves the real OpenVINO device id for --device.
$DeviceInfo = python -c @"
import openvino as ov, json
core = ov.Core()
out = {}
for dev in core.get_available_devices():
    try: full = core.get_property(dev, 'FULL_DEVICE_NAME')
    except: full = dev
    if dev.startswith('GPU'):
        if 'intel' not in full.lower(): continue
        if 'GPU' not in out:
            # XMX (systolic) gates OpenVINO's MoE disk offload: without it,
            # big MoE models must fit entirely in GPU memory (see TODONT.md).
            try: caps = core.get_property(dev, 'OPTIMIZATION_CAPABILITIES')
            except: caps = []
            # DEVICE_TYPE decides whether the CPU is a free lane. On a
            # discrete card it is: the side-model split measured well on the
            # B60. On an integrated one the CPU shares the package with the
            # GPU, and the same 128-token side request went from 1.6 s idle
            # to 40 s while the iGPU prefilled (2026-09-23, 140V).
            try: kind = 'discrete' if 'DISCRETE' in str(core.get_property(dev, 'DEVICE_TYPE')).upper() else 'integrated'
            except: kind = 'unknown'
            try: mem_gb = round(core.get_property(dev, 'GPU_DEVICE_TOTAL_MEM_SIZE') / 2**30, 1)
            except: mem_gb = 0
            out['GPU'] = {'id': dev, 'name': full, 'xmx': 'GPU_HW_MATMUL' in caps,
                          'type': kind, 'mem_gb': mem_gb}
    elif dev in ('NPU', 'CPU'):
        out[dev] = {'id': dev, 'name': full}
        if dev == 'NPU':
            # DEVICE_ARCHITECTURE is the ONLY thing that separates NPU
            # generations: FULL_DEVICE_NAME is 'Intel(R) AI Boost' on all of
            # them. '3720' = NPU 3 (Meteor/Arrow Lake), '4000' = NPU 4 (Lunar
            # Lake). Some models are correct on one and silently wrong on the
            # other, so the model menu gates on this (models.json
            # npu_arch_deny).
            try: out[dev]['arch'] = core.get_property(dev, 'DEVICE_ARCHITECTURE')
            except: out[dev]['arch'] = ''
print(json.dumps(out))
"@ | ConvertFrom-Json

# Turn a DEVICE_ARCHITECTURE string into the name people actually use. The
# generation matters because model defects track it: an IR can be correct on
# NPU 3 and word salad on NPU 4 with everything else held constant.
function Get-NpuGenLabel {
    param([string]$Arch)
    switch ($Arch) {
        "3720" { "NPU 3, Meteor/Arrow Lake" }
        "4000" { "NPU 4, Lunar Lake" }
        ""     { "generation unknown" }
        default { "arch $Arch" }
    }
}

$HasNPU = $null -ne $DeviceInfo.NPU
$HasGPU = $null -ne $DeviceInfo.GPU
$IsDiscreteGPU = $HasGPU -and $DeviceInfo.GPU.type -eq "discrete"
# RAM in GB this install may size models against. 0 if unknown.
#
# Why: Get-CimInstance is Windows-only, and install-linux.sh hands off to
# this same script, so the memory check killed every Linux install at this
# line (#52, Fedora 44 / Panther Lake, 2026-10-08). Same answer the server's
# _system_ram_bytes gives: on Linux the smaller of /proc/meminfo and the
# cgroup ceiling, because inside a container MemTotal is the host's.
#
# In: nothing. Out: whole GB; 0 when no source answers, which the caller
# treats as "no RAM budget" rather than as a failure.
function Get-SystemRamGB {
    try {
        if ($IsWindows) {
            return [math]::Round((Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory / 1GB)
        }
        if ($IsMacOS) {
            return [math]::Round([long](sysctl -n hw.memsize) / 1GB)
        }
        $line = (Get-Content /proc/meminfo) -match '^MemTotal:' | Select-Object -First 1
        $bytes = [long]($line -replace '\D') * 1KB
        foreach ($f in "/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory/memory.limit_in_bytes") {
            if (Test-Path $f) {
                $raw = (Get-Content $f -ErrorAction SilentlyContinue | Select-Object -First 1).Trim()
                if ($raw -match '^\d+$' -and [long]$raw -lt $bytes) { $bytes = [long]$raw }
                break
            }
        }
        return [math]::Round($bytes / 1GB)
    } catch { return 0 }
}

$SystemRamGB = Get-SystemRamGB
# On an integrated GPU the "GPU memory" is system RAM, so a model competes
# with the OS, the user's applications and the loader's own staging copy.
# 8 GB goes to the OS and the applications the person is actually using; a
# 16 GB model with a 5 GB pool on a 32 GB laptop left 1-2 GB free with
# ordinary apps open (2026-09-23, 140V), which is where paging starts.
#
# The iGPU's own limit (GPU_DEVICE_TOTAL_MEM_SIZE, what Shared GPU Memory
# Override sets) is NOT the ceiling: it is a setting, and the server's
# preflight checks it. A model that fits RAM - 8 but not the current limit is
# installed, and the end of the install says how to raise the limit (Tommy,
# 2026-10-27: "It WILL fit, once I change the limit"). Found when a 32 GB
# laptop at the default 16.5 GB limit got Qwen3-Coder-30B (15.2 GB) with no
# word from the installer and a refusal from the server.
$UsableModelGB = if ($IsDiscreteGPU) { $DeviceInfo.GPU.mem_gb } else { [math]::Max(0, $SystemRamGB - 8) }
$IgpuLimitGB = if ($HasGPU -and -not $IsDiscreteGPU) { [double]$DeviceInfo.GPU.mem_gb } else { 0 }
$script:RaiseLimitToGB = 0.0   # set by Confirm-Fit when a pick needs a higher iGPU limit

Write-Host ""
if ($HasNPU) {
    Write-Host "  [+] NPU: $($DeviceInfo.NPU.name) ($(Get-NpuGenLabel $DeviceInfo.NPU.arch))" -ForegroundColor Green
} else {
    Write-Host "  [-] NPU: not found" -ForegroundColor DarkGray
}
if ($HasGPU) {
    $gpuSuffix = if ($DeviceInfo.GPU.id -ne "GPU") { " [$($DeviceInfo.GPU.id)]" } else { "" }
    Write-Host "  [+] GPU$($gpuSuffix): $($DeviceInfo.GPU.name)" -ForegroundColor Green
    if ($IsDiscreteGPU) {
        Write-Host "      Discrete, $($DeviceInfo.GPU.mem_gb) GB of its own memory" -ForegroundColor DarkGray
    } else {
        Write-Host "      Integrated: its memory IS system RAM ($SystemRamGB GB total), so a model" -ForegroundColor DarkGray
        Write-Host "      competes with everything else you run. Budgeting $UsableModelGB GB for models." -ForegroundColor DarkGray
        if ($IgpuLimitGB -gt 0 -and $IgpuLimitGB -lt $UsableModelGB) {
            Write-Host "      The GPU is set to use at most $IgpuLimitGB GB of it. Bigger models are still offered;" -ForegroundColor DarkGray
            Write-Host "      the end of the install says how to raise that limit." -ForegroundColor DarkGray
        }
    }
    if ($DeviceInfo.GPU.xmx) {
        Write-Host "      XMX: yes — large MoE models can stream experts from disk (OpenVINO 2026.3+);" -ForegroundColor DarkGray
        Write-Host "      fine for chat, too slow for coding agents (every turn re-streams them)" -ForegroundColor DarkGray
    } else {
        Write-Host "      XMX: no — MoE disk offload will NOT work on this GPU; models must fit" -ForegroundColor Yellow
        Write-Host "      entirely in GPU memory. Size your model choice accordingly." -ForegroundColor Yellow
    }
} else {
    Write-Host "  [-] GPU: not found (non-Intel GPUs are filtered)" -ForegroundColor DarkGray
}
Write-Host "  [+] CPU: $($DeviceInfo.CPU.name)" -ForegroundColor DarkGray
Write-Host ""

# ---------------------------------------------------------------------------
# 3. Scan existing local models in ~/models/
# ---------------------------------------------------------------------------

$LocalModels = @()
if (Test-Path $ModelsRoot) {
    # Require the .bin + .xml pair: a folder with only the big weights file
    # (interrupted download) would be offered as "Already on disk" and then
    # fail at load with "Could not find a model in the directory" (#17).
    $LocalModels = @(Get-ChildItem -Path $ModelsRoot -Directory | Where-Object {
        ((Test-Path (Join-Path $_.FullName "openvino_language_model.bin")) -and
         (Test-Path (Join-Path $_.FullName "openvino_language_model.xml"))) -or
        ((Test-Path (Join-Path $_.FullName "openvino_model.bin")) -and
         (Test-Path (Join-Path $_.FullName "openvino_model.xml")))
    } | ForEach-Object {
        $vlmBin = Join-Path $_.FullName "openvino_language_model.bin"
        $llmBin = Join-Path $_.FullName "openvino_model.bin"
        $binPath = if (Test-Path $vlmBin) { $vlmBin } else { $llmBin }
        $binSize = (Get-Item $binPath).Length
        $sizeGB = [math]::Round($binSize / 1GB, 1)
        # Mirror nollama.py is_vlm(): the definitive VLM signal is the
        # presence of a separate vision encoder; fall back to arch/model_type
        # keys for older exports. Catches new generations (Qwen3.5 reports
        # Qwen3_5ForConditionalGeneration / qwen3_5, matching no key).
        $mtype = "llm"
        # An embedding model ships the same openvino_model.bin/.xml pair as a
        # chat model, so without this it lands in the chat and coding-agent
        # menus -- which is exactly what happened (all-MiniLM offered as a
        # coding agent, 2026-09-23). Encoder architectures and the
        # sentence-transformers layout are the tells.
        # The IR itself is the reliable tell, and it needs no config.json --
        # which matters, because Intel's nomic-embed export ships only the
        # OpenVINO files. A generative model produces "logits"; an encoder
        # produces last_hidden_state and no logits.
        #
        # NOT past_key_values, which was the obvious choice and is wrong:
        # LFM2.5, Qwen3.5-4B and Qwen3.8-27B have no past_key_values anywhere
        # in their IR because of linear/hybrid attention, and would have been
        # classified as embedding models and dropped from every chat menu
        # (caught before shipping, 2026-09-23). The whole file is read because
        # results are declared at the end.
        $irXml = if (Test-Path (Join-Path $_.FullName "openvino_model.xml")) {
            Join-Path $_.FullName "openvino_model.xml"
        } else { Join-Path $_.FullName "openvino_language_model.xml" }
        $isEmbed = $false
        try { $isEmbed = -not ([System.IO.File]::ReadAllText($irXml) -match '"logits"') } catch {}
        if ($isEmbed) {
            $mtype = "embed"
        } elseif (Test-Path (Join-Path $_.FullName "openvino_vision_embeddings_model.xml")) {
            $mtype = "vlm"
        } else {
            $cfgPath = Join-Path $_.FullName "config.json"
            if (Test-Path $cfgPath) {
                try {
                    $cfg = Get-Content $cfgPath -Raw | ConvertFrom-Json
                    $arch = ""
                    if ($cfg.architectures -and $cfg.architectures.Count -gt 0) { $arch = $cfg.architectures[0].ToLower() }
                    $mt = if ($cfg.model_type) { $cfg.model_type.ToLower() } else { "" }
                    if ($arch -match "vl|vision|llava|qwen2vl|internvl|minicpm" -or $mt -match "vl|vision") {
                        $mtype = "vlm"
                    }
                } catch {}
            }
        }
        [PSCustomObject]@{ Name = $_.Name; Path = $_.FullName; SizeGB = $sizeGB; Type = $mtype }
    })
}

if ($LocalModels.Count -gt 0) {
    Write-Host "  Local models ($ModelsRoot):" -ForegroundColor DarkGray
    foreach ($lm in $LocalModels) {
        Write-Host "    $($lm.Name)  ($($lm.SizeGB) GB, $($lm.Type.ToUpper()))" -ForegroundColor DarkGray
    }
    Write-Host ""
}

if ($SkipModel) {
    Write-Host "Skipping model selection (-SkipModel)"
    Write-Host ""
    Write-Host "=== Install complete (no model) ===" -ForegroundColor Yellow
    Pop-Location; exit 0
}

# Say whether a model fits the budget worked out at detection, and why not.
#
# Why annotate instead of filtering: a hidden option is a fact withheld. The
# user is entitled to know that the 17 GB model exists and what it would take.
# $UsableModelGB is VRAM on a discrete card and (system RAM - 8 GB) on an
# integrated one, where the model, the KV pool and the OS share the same
# memory.
function Get-FitTag {
    param([double]$SizeGB)
    if ($script:UsableModelGB -le 0 -or $SizeGB -le 0) { return "" }
    $needGB = Get-FitNeedGB $SizeGB
    if ($needGB -gt $script:UsableModelGB) {
        return "  [WON'T FIT: ~$needGB GB with a cache, you have ~$($script:UsableModelGB) GB]"
    }
    if ($script:IgpuLimitGB -gt 0 -and $needGB -gt $script:IgpuLimitGB) {
        return "  [RAISE GPU LIMIT: ~$needGB GB with a cache, the GPU is set to $($script:IgpuLimitGB) GB]"
    }
    if ($needGB -gt ($script:UsableModelGB - 2)) {
        $hint = if ($script:IsDiscreteGPU) { "little room left for long prompts" } else { "close the browser" }
        return "  [TIGHT: ~$needGB GB with a cache of ~$($script:UsableModelGB) GB - $hint]"
    }
    return ""
}

# GB a model needs with its prompt cache, the way the server's preflight counts.
#
# Why: weights are not the whole cost -- the prompt cache is what makes a
# second turn fast, and it scales with the model (2-4 GB in practice). The
# x1.1 is _preflight_memory's runtime overhead, so the menu and the server
# agree on what fits.
#
# In: weights in GB. Out: GB, one decimal.
function Get-FitNeedGB {
    param([double]$SizeGB)
    $poolGB = [math]::Min(4, [math]::Max(2, [math]::Round($SizeGB / 3)))
    return [math]::Round(($SizeGB + $poolGB) * 1.1, 1)
}

# Ask before installing a model tagged WON'T FIT; $true means go ahead.
#
# Why: the tag sits in a list and is easy to read past, and the cost of
# missing it is a download of many GB followed by a server that refuses to
# load (or pages for minutes). A pick tagged RAISE GPU LIMIT is not asked
# about: it will fit once the iGPU's limit is raised, so it is recorded in
# $script:RaiseLimitToGB and Write-RaiseLimit says how at the end.
#
# In: a menu item (SizeGB). Out: $true when it fits, is tight, needs the
# limit raised, or the user said yes; $false sends the caller back.
function Confirm-Fit {
    param($Item)
    $tag = Get-FitTag $Item.SizeGB
    if ($tag.Contains("RAISE GPU LIMIT")) {
        $script:RaiseLimitToGB = [math]::Max([double]$script:RaiseLimitToGB, [double](Get-FitNeedGB $Item.SizeGB))
        return $true
    }
    if (-not $tag.Contains("WON'T FIT")) { return $true }
    Write-Host ""
    Write-Host "  $($Item.Name):$tag" -ForegroundColor Yellow
    Write-Host "  More than this machine can give a model, whatever the settings. Pick a smaller" -ForegroundColor Yellow
    Write-Host "  model or quant; as it stands the server will refuse it or crawl." -ForegroundColor Yellow
    return ((Read-Host "  Install anyway? [y/N]") -match '^\s*[yY]')
}

# After the install: tell the user to raise the iGPU limit, and how.
#
# Why: a model that fits RAM but not the iGPU's current limit is installed
# (see Confirm-Fit); without this the first sign is the server's preflight
# warning. Two ways, both in README.md: Intel Graphics Software's Shared GPU
# Memory Override, which must be run as Administrator (unelevated the toggle
# is greyed out and the app crashes, two machines), or the registry value
# that slider writes. The suggested percentage comes from two readings on one
# 32 GB laptop: 57% gave 16.5 GB, 87% gave 25.3 GB, so the limit is about
# 0.92 x percent x RAM [INFERRED from those two points]. Rounded up, plus a
# margin, never under 70 (README's sane start) or over 90.
#
# In: nothing (reads $script:RaiseLimitToGB, $IgpuLimitGB, $SystemRamGB).
# Out: nothing; prints only when a pick needs the limit raised.
function Write-RaiseLimit {
    if ($script:RaiseLimitToGB -le 0 -or $SystemRamGB -le 0) { return }
    $pct = [math]::Ceiling($script:RaiseLimitToGB / (0.92 * $SystemRamGB) * 100) + 3
    $pct = [math]::Min(90, [math]::Max(70, $pct))
    $key = 'HKLM\SYSTEM\CurrentControlSet\Control\GraphicsDrivers\MemoryManager'
    $check = ".\$VenvName\Scripts\python -c `"import openvino as ov; print(round(ov.Core().get_property('GPU','GPU_DEVICE_TOTAL_MEM_SIZE')/2**30,1), 'GB')`""
    Write-Host ""
    Write-Host "=== Before you start: raise the GPU memory limit ===" -ForegroundColor Yellow
    Write-Host "  Your model needs ~$($script:RaiseLimitToGB) GB on the GPU; it is set to $IgpuLimitGB GB of $SystemRamGB GB RAM." -ForegroundColor Yellow
    Write-Host "  Either:"
    Write-Host "    - Intel Graphics Software, RUN AS ADMINISTRATOR -> Shared GPU Memory Override,"
    Write-Host "      set it to $pct% or more. Unelevated, the toggle is greyed out and the app may crash."
    Write-Host "    - or from an elevated PowerShell (the value that slider writes):"
    Write-Host "        reg add `"$key`" /v SystemPartitionCommitLimitPercentage /t REG_DWORD /d $pct /f" -ForegroundColor Cyan
    Write-Host "  Then reboot. A driver update can reset it. Check what the GPU gets with:"
    Write-Host "    $check" -ForegroundColor Cyan
    Write-Host "  More in README.md, 'Raising the iGPU memory budget'." -ForegroundColor DarkGray
}

# The verified agent models to offer for this device: the LLMs everywhere, and
# the VLMs flagged agent only on a discrete GPU.
#
# Why the VLM gate: Muse Glimmer 30B is a gpu_vlm entry that drives OpenCode,
# 4/4 on the agent probe on an Arc Pro B60, but at 161-598 s a task because it
# always reasons [OBSERVED 2026-12-08]. At ~2.5 tok/s on a 140V iGPU the same
# task would take over an hour, and a CPU is slower still, so offering it there
# would be a trap with a "verified" label on it. Before this the coding menu
# read gpu_llm only, so the flag reached nobody.
#
# In: "GPU" or "CPU"; reads $Registry and $script:IsDiscreteGPU. Out: registry
# entries, LLMs first.
function Get-AgentCoders {
    param([string]$Device)
    $llm = @($Registry.gpu_llm | Where-Object { $_.agent })
    if ($Device -ne "GPU" -or -not $script:IsDiscreteGPU) { return $llm }
    return $llm + @($Registry.gpu_vlm | Where-Object { $_.PSObject.Properties['agent'] -and $_.agent })
}

# Whether at least one verified agent model fits the detected memory budget.
function Test-AgentFits {
    param([object[]]$Coders)
    @($Coders | Where-Object { -not (Get-FitTag $_.est_size_gb).Contains("WON'T FIT") }).Count -gt 0
}

# The coding-agent menu's registry entries: the verified models, plus the slow
# fallback when none of them fits.
#
# Why: on a 16 GB machine the verified model is tagged WON'T FIT, and the one
# thing that does work there -- Qwen3-14B, 7 of 8 OpenCode tasks, 3-17 min a
# task on an iGPU -- was only named in a message, so the menu offered nothing
# installable (2026-09-24). Entries flagged agent_fallback in models.json are
# added at the top, their notes led by "SLOW", only when needed: where the
# fast model fits, the slow one would be a worse default, not an option.
#
# In: the verified entries. Out: the list to show. Copies, never the
# registry objects themselves -- the notes are rewritten -- and property
# enumeration rather than .Copy(), so it runs in ConstrainedLanguage.
function Get-AgentRegistry {
    param([object[]]$Coders)
    if (Test-AgentFits $Coders) { return $Coders }
    $slow = foreach ($m in @($Registry.gpu_llm | Where-Object { $_.PSObject.Properties['agent_fallback'] -and $_.agent_fallback })) {
        $h = [ordered]@{}
        foreach ($p in $m.PSObject.Properties) { $h[$p.Name] = $p.Value }
        $h["notes"] = "SLOW: works, 3-17 min per small task on an iGPU; check its work. " + $m.notes
        [PSCustomObject]$h
    }
    return @($slow) + @($Coders)
}

# Name the recommended vision model for this machine before the vision menu.
#
# Why: the menu alone shows several entries with fit tags, leaving the reader
# to work out which one is meant for their box. The rule (docs/MODELS.md,
# same-car job 2026-09-25/28): Qwen3-VL 8B INT4 wherever it fits -- tied with
# Qwen3.8 on catches, twice as fast, fewest false alarms; Qwen3.8 27B offered
# on top when it fits, for users who want the newest; Qwen2.5-VL 3B only where
# the 8B does not fit. models.json lists them in this order.
#
# In: nothing (reads $Registry and the budget via Get-FitTag). Out: one to
# three lines; a fallback line when not even the 3B fits.
function Write-VisionPick {
    $fits = {
        param($name)
        $e = @($Registry.gpu_vlm | Where-Object { $_.name -eq $name })[0]
        if ($null -ne $e -and -not (Get-FitTag $e.est_size_gb).Contains("WON'T FIT")) { return $e }
        return $null
    }
    $pick = & $fits "Qwen3-VL 8B (INT4)"
    if ($null -eq $pick) { $pick = & $fits "Qwen2.5-VL 3B (INT8)" }
    Write-Host ""
    if ($null -eq $pick) {
        Write-Host "  No recommended vision model fits comfortably; Qwen2.5-VL 3B (~4 GB) is the" -ForegroundColor Yellow
        Write-Host "  smallest proven one." -ForegroundColor Yellow
        return
    }
    Write-Host "  Recommended for this machine: $($pick.name) (~$($pick.est_size_gb) GB)." -ForegroundColor Cyan
    $newest = & $fits "Qwen3.8 27B (INT4)"
    if ($null -ne $newest) {
        Write-Host "  Want the newest? Qwen3.8 27B (~$($newest.est_size_gb) GB) fits too: same results on our" -ForegroundColor DarkGray
        Write-Host "  test, half the speed." -ForegroundColor DarkGray
    }
    Write-Host "  Numbers in docs/MODELS.md." -ForegroundColor DarkGray
}

# Say so before the coding-agent menu when the verified agent model won't fit.
#
# Why: the menu only lists verified agent models, so on a 16 GB machine it
# showed one entry tagged WON'T FIT and left the user to work out what else
# there is. One thing: Qwen3-14B drives OpenCode, slowly -- 7 of 8 probe tasks
# on a 140V and a B60, 3-17 minutes a task on the iGPU, ~13 GB of GPU memory
# (docs/MODELS.md, 2026-09-24). Qwen3-8B and LFM2.5-8B-A1B do not. Saying it
# plainly beats letting someone download 17 GB to find out.
#
# In: the verified agent entries. Out: nothing; prints only when none fits.
function Write-NoAgentFits {
    param([object[]]$Coders)
    if (Test-AgentFits $Coders) { return }
    Write-Host ""
    Write-Host "  The fast coding-agent model does not fit this machine (~$($script:UsableModelGB) GB for models)." -ForegroundColor Yellow
    Write-Host "  Qwen3-14B (9 GB) works, slowly: 3-17 minutes per small task on a laptop iGPU, and it" -ForegroundColor Yellow
    Write-Host "  needs ~13 GB of GPU memory (raise Shared GPU Memory Override). See docs/MODELS.md." -ForegroundColor Yellow
}

# ---------------------------------------------------------------------------
# Helper: show a model menu and return the selection
# ---------------------------------------------------------------------------

$Registry = Get-Content (Join-Path $ScriptDir "models.json") -Raw | ConvertFrom-Json

function Split-Wrapped {
    # Word-wrap text to lines of at most $Width characters.
    #
    # Why: menu notes run to several hundred characters, and written as one
    # line the console wrapped them wherever the window ended -- mid-word,
    # with no indent, so the next entry's number vanished into the previous
    # entry's prose (user report, 2026-09-24). A word longer than $Width gets
    # a line to itself rather than being cut.
    #
    # In: text (null or empty -> no lines) and a width. Out: an array of
    # strings. Operators only, no .NET calls, so it runs in ConstrainedLanguage.
    param([string]$Text, [int]$Width = 64)
    $lines = @()
    $current = ""
    foreach ($word in ($Text -split '\s+')) {
        if (-not $word) { continue }
        if (-not $current) { $current = $word }
        elseif (($current.Length + 1 + $word.Length) -le $Width) { $current = "$current $word" }
        else { $lines += $current; $current = $word }
    }
    if ($current) { $lines += $current }
    return $lines
}

function Write-MenuEntry {
    # Print one menu entry: number, name and size on a line, then any fit
    # warning, then the notes wrapped under a hanging indent.
    #
    # Why a fixed layout: see Split-Wrapped. Every line stays within ~72
    # columns, so the numbers stay findable in a normal-width terminal.
    #
    # In: the entry's index, name, the grey metadata ("(~9 GB, download)"),
    # the fit tag from Get-FitTag (may be empty), notes, and the notes colour.
    # Out: console lines only.
    param([int]$Index, [string]$Name, [string]$Meta, [string]$Fit, [string]$Notes,
          [string]$NoteColor = "DarkGray")
    $indent = "       "
    Write-Host "    $Index. $Name" -NoNewline
    Write-Host "  $Meta" -ForegroundColor DarkGray
    if ($Fit) {
        foreach ($l in (Split-Wrapped ($Fit.Trim()) 64)) { Write-Host "$indent$l" -ForegroundColor Yellow }
    }
    foreach ($l in (Split-Wrapped $Notes 64)) { Write-Host "$indent$l" -ForegroundColor $NoteColor }
}

function Show-ModelMenu {
    param(
        [string]$Title,
        [array]$RegistryModels,
        [array]$LocalModels,
        [string]$LocalLabel = "Already on disk (instant)",
        [bool]$AllowSkip = $false
    )

    if ($null -eq $LocalModels) { $LocalModels = @() }

    Write-Host "=== $Title ===" -ForegroundColor Cyan
    Write-Host ""

    $items = @()

    # Partition into on-disk vs downloadable.
    #
    # On-disk has two sources:
    #   1. The generic ~/models scan passed in as $LocalModels.
    #   2. Any registry model whose cache already exists. This catches
    #      multimodal models that the type-based scan filtered out of THIS
    #      menu — e.g. Qwen3.5 reports architecture Qwen3_5ForConditional-
    #      Generation, so the scan tags it "llm" and it never reaches the
    #      vlm-filtered vision menu. Checking the cache directly (the same
    #      path Install-Model would use) is independent of that fragile
    #      classification, so it shows as instant instead of a bogus download.
    $onDisk = @()
    foreach ($lm in $LocalModels) {
        # AgentTag is set by Sort-AgentLocal and is the only thing that tells
        # a user which of their downloaded models has actually been measured.
        $note = if ($lm.PSObject.Properties['AgentTag'] -and $lm.AgentTag) { $lm.AgentTag } else { "Already on disk" }
        $onDisk += [PSCustomObject]@{
            Action = "local"; Name = $lm.Name; Path = $lm.Path
            HfId = $null; Source = $null; Weight = $null; Trust = $false
            SizeGB = $lm.SizeGB; Notes = $note
        }
    }

    $localNames = @($LocalModels | ForEach-Object { $_.Name.ToLower() })
    $downloads = @()
    $hiddenNightly = 0
    foreach ($dm in $RegistryModels) {
        # Models whose IR only loads on the OpenVINO nightly runtime stay out
        # of the stable menu entirely — offering a 16 GB download that then
        # fails to load is worse than not offering it. Same filter for the
        # on-disk branch below: having the weights doesn't help if this venv
        # can't read them.
        if ($dm.requires_nightly -and -not $Nightly) { $hiddenNightly++; continue }
        # Withdrawn entries ("withdrawn": "<reason>" in models.json) are kept
        # in the registry with their evidence, but offered nowhere until the
        # reason is gone -- see Test-Withdrawn.
        if ($dm.PSObject.Properties['withdrawn'] -and $dm.withdrawn) { continue }

        $repoName = ($dm.hf_id -split '/')[-1]
        # Already surfaced by the generic scan (matched on folder name)?
        if ($repoName.ToLower() -in $localNames) { continue }

        # Compute the cache path Install-Model would use (convert appends the
        # weight format so int4/int8 of the same model don't collide).
        $cacheName = if ($dm.source -eq "convert") { "$repoName-$($dm.weight_format)" } else { $repoName }
        $cachePath = Join-Path $ModelsRoot $cacheName

        if (Test-ModelCacheValid -Path $cachePath) {
            $onDisk += [PSCustomObject]@{
                Action = "local"; Name = $dm.name; Path = $cachePath
                HfId = $dm.hf_id; Source = $dm.source
                Weight = $dm.weight_format; Trust = $dm.trust_remote_code
                SizeGB = $dm.est_size_gb; Notes = "Already on disk"
            }
        } else {
            $downloads += [PSCustomObject]@{
                Action = $dm.source; Name = $dm.name; Path = $null
                HfId = $dm.hf_id; Source = $dm.source
                Weight = $dm.weight_format; Trust = $dm.trust_remote_code
                SizeGB = $dm.est_size_gb; Notes = $dm.notes
            }
        }
    }

    if ($onDisk.Count -gt 0) {
        Write-Host "  $LocalLabel" -ForegroundColor Yellow
        foreach ($od in $onDisk) {
            $items += $od
            $i = $items.Count
            $noteColor = if ($od.Notes -like "NOT an agent*") { "DarkYellow" } else { "DarkGray" }
            Write-MenuEntry -Index $i -Name $od.Name -Meta "($($od.SizeGB) GB)" `
                -Fit (Get-FitTag $od.SizeGB) -Notes $od.Notes -NoteColor $noteColor
        }
        Write-Host ""
    }

    if ($downloads.Count -gt 0) {
        Write-Host "  Download from HuggingFace:" -ForegroundColor Yellow
        foreach ($dm in $downloads) {
            $items += $dm
            $dlTag = if ($dm.Source -eq "pre-exported") { "download" } else { "convert" }
            $i = $items.Count
            Write-MenuEntry -Index $i -Name $dm.Name -Meta "(~$($dm.SizeGB) GB, $dlTag)" `
                -Fit (Get-FitTag $dm.SizeGB) -Notes $dm.Notes
        }
    }

    if ($script:AgentLocalOmitted -gt 0) {
        Write-Host ""
        Write-Host "  ($($script:AgentLocalOmitted) other local model(s) not listed: untested as coding agents," -ForegroundColor DarkGray
        Write-Host "   or measured not to work. Any model still runs by hand:" -ForegroundColor DarkGray
        Write-Host "   python nollama.py --model-dir <path>)" -ForegroundColor DarkGray
        $script:AgentLocalOmitted = 0
    }

    if ($hiddenNightly -gt 0) {
        Write-Host ""
        Write-Host "  ($hiddenNightly model(s) hidden: they need the OpenVINO nightly runtime." -ForegroundColor DarkGray
        Write-Host "   Re-run as '.\install.ps1 -Nightly' to see them.)" -ForegroundColor DarkGray
    }

    Write-Host ""

    if ($AllowSkip) {
        $prompt = "Pick a model [1-$($items.Count)] or press Enter to skip"
    } else {
        $prompt = "Pick a model [1-$($items.Count)]"
    }

    while ($true) {
        $choice = Read-Host $prompt
        if ($AllowSkip -and [string]::IsNullOrWhiteSpace($choice)) {
            return $null
        }
        $num = 0
        if ([int]::TryParse($choice, [ref]$num) -and $num -ge 1 -and $num -le $items.Count) {
            $picked = $items[$num - 1]
            if (Confirm-Fit $picked) { return $picked }
            continue
        }
        Write-Host "Enter a number between 1 and $($items.Count)" -ForegroundColor Red
    }
}

# ---------------------------------------------------------------------------
# Helper: download or link a model into a target directory
# ---------------------------------------------------------------------------

function Test-ModelCacheValid {
    # A cache is valid only if the main weights .bin file exists AND is
    # substantial (>100 MB) AND its matching .xml descriptor exists. Partial
    # downloads fail both ways: the XML + small tokenizer files complete
    # quickly while the multi-GB weights file may be 0 bytes or missing —
    # and the reverse (big .bin, no .xml) also happens and makes OpenVINO
    # fail at load with "Could not find a model in the directory" (#17).
    # Smallest real model in our registry (DeepSeek-1.5B INT4) is ~700 MB;
    # tokenizer .bin files top out around 10 MB. 100 MB separates the two.
    #
    # Whisper is the exception: an encoder/decoder pair, no openvino_model,
    # and much smaller (whisper-base int8: 23 MB encoder, 52 MB decoder).
    # Without its own branch a cached Whisper read as "incomplete" and was
    # deleted and re-downloaded on every install (caught in T-042, 2026-10-27).
    param([string]$Path)
    if (-not (Test-Path $Path)) { return $false }
    foreach ($base in @("openvino_language_model", "openvino_model")) {
        if (Test-IrComplete -Path $Path -Base $base -MinBytes 100MB) { return $true }
    }
    return ((Test-IrComplete -Path $Path -Base "openvino_encoder_model" -MinBytes 10MB) -and
            (Test-IrComplete -Path $Path -Base "openvino_decoder_model" -MinBytes 10MB))
}

# One IR (<base>.xml + <base>.bin) is present, big enough, and not truncated.
#
# Why: the truncation check is what catches a download that lost its last few
# bytes; Test-ModelCacheValid needs it for one IR (chat models) or two (Whisper).
#
# In: model dir, IR base name, minimum .bin size. Out: $true or $false; prints a
# line when the .bin is truncated, since that file is about to be re-fetched.
function Test-IrComplete {
    param([string]$Path, [string]$Base, [int64]$MinBytes)
    $bin = Join-Path $Path "$Base.bin"
    $xml = Join-Path $Path "$Base.xml"
    if (-not ((Test-Path $bin) -and ((Get-Item $bin).Length -gt $MinBytes) -and (Test-Path $xml))) {
        return $false
    }
    # The IR .xml records each weight blob's offset+size into the .bin, so
    # max(offset+size) is the exact minimum byte count the .bin must have.
    $need = [int64]0
    foreach ($m in [regex]::Matches((Get-Content $xml -Raw), 'offset="(\d+)" size="(\d+)"')) {
        $end = [int64]$m.Groups[1].Value + [int64]$m.Groups[2].Value
        if ($end -gt $need) { $need = $end }
    }
    if ($need -gt 0 -and (Get-Item $bin).Length -lt $need) {
        Write-Host "  $Base.bin in $Path is truncated ($((Get-Item $bin).Length) of $need bytes) - re-fetching." -ForegroundColor Yellow
        return $false
    }
    return $true
}

function New-ModelJunction {
    # Windows: junction (works without admin/dev-mode).
    # POSIX:   symlink.
    param([string]$TargetDir, [string]$CachePath)
    if (Test-Path $TargetDir) {
        $item = Get-Item $TargetDir -Force
        if ($item.LinkType) {
            # Remove the link without following it.
            if ($IsWindows) { cmd /c rmdir "`"$TargetDir`"" | Out-Null }
            else            { Remove-Item -Force $TargetDir }
        } else {
            Remove-Item -Recurse -Force $TargetDir
        }
    }
    if ($IsWindows) {
        cmd /c mklink /J "`"$TargetDir`"" "`"$CachePath`"" | Out-Null
    } else {
        New-Item -ItemType SymbolicLink -Path $TargetDir -Target $CachePath | Out-Null
    }
}

function Install-Model {
    param(
        [PSCustomObject]$Selected,
        [string]$TargetDir
    )

    if ($Selected.Action -eq "local") {
        Write-Host "Linking to: $($Selected.Path)" -ForegroundColor Green
        New-ModelJunction -TargetDir $TargetDir -CachePath $Selected.Path
        Write-Host "[OK] $($Selected.Name)" -ForegroundColor Green
        return $true
    }

    # pre-exported and convert both cache into ~/models/<name>/ first, then
    # junction $TargetDir → cache. Lets re-installs detect the existing
    # model (scan looks at ~/models/) and skip the download.
    if ($Selected.Action -eq "pre-exported") {
        $cacheName = ($Selected.HfId -split '/')[-1]
        $cachePath = Join-Path $ModelsRoot $cacheName

        if (Test-ModelCacheValid -Path $cachePath) {
            Write-Host "Using cached $($Selected.Name) at $cachePath" -ForegroundColor Green
        } else {
            if (Test-Path $cachePath) {
                Write-Host "  Found incomplete cache at $cachePath, removing." -ForegroundColor DarkGray
                Remove-Item -Recurse -Force $cachePath
            }
            New-Item -ItemType Directory -Path $ModelsRoot -Force | Out-Null
            Write-Host "Downloading $($Selected.Name)..." -ForegroundColor Cyan
            Write-Host "  From: $($Selected.HfId)"
            Write-Host "  To:   $cachePath"
            Write-Host ""
            $env:PYTHONIOENCODING = "utf-8"
            # An entry may pin a repo branch/tag ("revision"): Intel keeps the
            # IR for the current release on a branch while main tracks the next
            # runtime (Qwen3.8's main branch segfaulted 2026.3.x at load; pinned
            # until the 2026.4 floor, 2026-10-25).
            $revArgs = @()
            if ($Selected.PSObject.Properties['revision'] -and $Selected.revision) {
                $revArgs = @("--revision", $Selected.revision)
                Write-Host "  Revision: $($Selected.revision)"
            }
            hf download $Selected.HfId --local-dir $cachePath @revArgs
            if (-not $?) {
                Write-Host "ERROR: Download failed." -ForegroundColor Red
                Write-Host "  If 401/403 (gated/private model): re-run with a token --" -ForegroundColor Yellow
                Write-Host "    .\install.ps1 -HfToken hf_xxx   (get one at https://huggingface.co/settings/tokens)" -ForegroundColor Yellow
                return $false
            }
        }

        New-ModelJunction -TargetDir $TargetDir -CachePath $cachePath
        Write-Host "[OK] $($Selected.Name)" -ForegroundColor Green
        return $true
    }

    if ($Selected.Action -eq "convert") {
        # Include weight format in cache name so int4 and int8 conversions
        # of the same model don't collide.
        $cacheName = "$(($Selected.HfId -split '/')[-1])-$($Selected.Weight)"
        $cachePath = Join-Path $ModelsRoot $cacheName

        if (Test-ModelCacheValid -Path $cachePath) {
            Write-Host "Using cached $($Selected.Name) at $cachePath" -ForegroundColor Green
        } else {
            if (Test-Path $cachePath) {
                Write-Host "  Found incomplete cache at $cachePath, removing." -ForegroundColor DarkGray
                Remove-Item -Recurse -Force $cachePath
            }
            New-Item -ItemType Directory -Path $ModelsRoot -Force | Out-Null
            Write-Host "Converting $($Selected.Name)..." -ForegroundColor Cyan
            Write-Host "  From: $($Selected.HfId)"
            Write-Host "  To:   $cachePath"
            Write-Host "  This may take 5-20 minutes."
            Write-Host ""
            $args = @("export", "openvino", "--model", $Selected.HfId, "--weight-format", $Selected.Weight)
            if ($Selected.Trust) { $args += "--trust-remote-code" }
            $args += $cachePath
            Write-Host "Running: optimum-cli $($args -join ' ')" -ForegroundColor DarkGray
            & optimum-cli @args
            if (-not $?) {
                Write-Host "ERROR: Conversion failed." -ForegroundColor Red
                Write-Host "  If unsupported architecture: needs newer optimum-intel" -ForegroundColor Yellow
                return $false
            }
        }

        New-ModelJunction -TargetDir $TargetDir -CachePath $cachePath
        Write-Host "[OK] $($Selected.Name)" -ForegroundColor Green
        return $true
    }

    Write-Host "ERROR: Unknown action '$($Selected.Action)'" -ForegroundColor Red
    return $false
}

# ---------------------------------------------------------------------------
# 4. Model selection — use-case first
# ---------------------------------------------------------------------------
# Ask what the user wants to DO, then place the model on the GPU or the CPU.
# One model per install: chat, coding agent or vision. Speech-to-text is
# asked separately (on the NPU first, where there is one).

$ModelDir = Join-Path $ScriptDir "model"
$StartArgs = @()  # collect args for start.ps1

function Select-Device {
    param([string]$Purpose, [string[]]$Choices, [string]$Note = "")
    if ($Choices.Count -eq 1) { return $Choices[0] }
    Write-Host ""
    Write-Host "  Run $Purpose on which device?" -ForegroundColor Cyan
    if ($Note) { Write-Host "    $Note" -ForegroundColor DarkGray }
    for ($i = 0; $i -lt $Choices.Count; $i++) { Write-Host "    $($i + 1). $($Choices[$i])" }
    while ($true) {
        $c = Read-Host "  [1-$($Choices.Count)]"
        $n = 0
        if ([int]::TryParse($c, [ref]$n) -and $n -ge 1 -and $n -le $Choices.Count) { return $Choices[$n - 1] }
        Write-Host "  Enter 1-$($Choices.Count)" -ForegroundColor Red
    }
}

# Drop registry entries that cannot work on the device they would be placed on.
# Two gates, both measured rather than inferred:
#   npu_arch_deny - correct on one NPU generation and silently wrong on another,
#                   with no fixed runtime known. LFM2.5-1.2B on NPU 4 was the
#                   first entry (word salad at full speed) and left the list
#                   when OpenVINO 2026.4.1 fixed it; nollama.py's
#                   npu_arch_warning keeps the version-gated memory of it.
#   npu_only      - an NPU-shaped export (static shapes, int4 channel-wise) that
#                   does not load on CPU/GPU at all.
# Listing a model IS recommending it, so one that cannot work here does not
# belong in the list. Say what was dropped and why, though: a silent absence
# reads as a missing download and sends people hunting for it.
function Where-NpuUsable {
    param([object[]]$Models, [string]$Device)
    $arch = if ($HasNPU) { [string]$DeviceInfo.NPU.arch } else { "" }
    $blocked = @($Models | Where-Object {
        ($Device -eq "NPU" -and $arch -and ($_.npu_arch_deny -contains $arch)) -or
        ($Device -ne "NPU" -and $_.npu_only)
    })
    if ($blocked.Count -gt 0) {
        $why = if ($Device -eq "NPU") { "not usable on this NPU ($(Get-NpuGenLabel $arch))" }
               else { "NPU-only builds, they do not load on $Device" }
        Write-Host ""
        Write-Host "  Not offered - ${why}:" -ForegroundColor Yellow
        foreach ($b in $blocked) { Write-Host "    - $($b.name)" -ForegroundColor DarkGray }
        Write-Host "  docs/MODELS.md explains." -ForegroundColor DarkGray
    }
    @($Models | Where-Object { $blocked -notcontains $_ })
}

# What the registry knows about a local folder, matched on the repo name the
# downloader used. Without this a local model is an anonymous directory and the
# menu cannot say whether we have tested it.
function Find-RegistryEntry {
    param([string]$Name)
    foreach ($bucket in @("npu", "gpu_llm", "gpu_vlm", "embed", "whisper")) {
        foreach ($e in $Registry.$bucket) {
            if ((($e.hf_id -split '/')[-1]) -ieq $Name) { return $e }
        }
    }
    # Fall back to the family, ignoring the quantization suffix: whether a
    # model can drive a tool loop is a property of its training, not of
    # int4 vs int8. Without this, Qwen3-8B-int4-ov learns nothing from what
    # we measured on Qwen3-8B-int4-cw-ov.
    $stem = ($Name -replace '-(int4|int8|fp16|bf16)(-cw)?(-ov)?$', '') -replace '-ov$', ''
    foreach ($bucket in @("npu", "gpu_llm", "gpu_vlm")) {
        foreach ($e in $Registry.$bucket) {
            $rstem = ((($e.hf_id -split '/')[-1]) -replace '-(int4|int8|fp16|bf16)(-cw)?(-ov)?$', '') -replace '-ov$', ''
            if ($rstem -ieq $stem) { return $e }
        }
    }
    return $null
}

# Rank and label local models for the coding-agent menu.
#
# Why: the agent menu was listing every folder in ~/models alphabetically --
# embedders included -- so the models measured to FAIL sat above the one that
# works (2026-09-23). Only models that have been measured to drive OpenCode
# are offered: verified first, then the slow-but-working fallback
# (agent_fallback in models.json). Untested and failed models are counted,
# not listed. The first version listed them with labels ("nothing hidden"),
# and a 1.9 GB Phi-3.5-mini under "Coding agent" read as a suggestion
# whatever its label said (user, 2026-09-24). A model not offered here still
# runs by hand: python nollama.py --model-dir <path>.
function Sort-AgentLocal {
    param([object[]]$Models, [int]$KeepUntested = 0)
    $ranked = foreach ($m in $Models) {
        $reg = Find-RegistryEntry $m.Name
        $rank = 1; $tag = "untested for agents"
        if ($null -ne $reg -and $reg.PSObject.Properties['agent']) {
            if ($reg.agent) { $rank = 0; $tag = "verified agent model" }
            else            { $rank = 2; $tag = "NOT an agent model (tested)" }
        } elseif ($null -ne $reg -and $reg.PSObject.Properties['agent_fallback'] -and $reg.agent_fallback) {
            $rank = 0.5; $tag = "works, SLOWLY (3-17 min a task on an iGPU)"
        }
        [PSCustomObject]@{ M = $m; Rank = $rank; Tag = $tag }
    }
    $sorted = @($ranked | Sort-Object Rank, @{Expression = {-$_.M.SizeGB}})
    # Offer what is measured to work; count the rest. The count is printed by
    # the caller -- summarised, not silently dropped. -KeepUntested N lists
    # the N largest untested models too, for anyone who wants to try one.
    $keep = @($sorted | Where-Object { $_.Rank -eq 0 }) +
            @($sorted | Where-Object { $_.Rank -eq 0.5 }) +
            @($sorted | Where-Object { $_.Rank -eq 1 } | Select-Object -First $KeepUntested)
    $script:AgentLocalOmitted = $sorted.Count - $keep.Count
    @($keep | ForEach-Object {
        $_.M | Add-Member -NotePropertyName AgentTag -NotePropertyValue $_.Tag -Force -PassThru
    })
}

# Chat models for the GPU or CPU: the small NPU-class entries run there too,
# beside the bigger GPU LLMs. Where-NpuUsable drops the npu_only builds.
function Get-ChatRegistry { param([string]$Device)
    return Where-NpuUsable (@($Registry.npu) + @($Registry.gpu_llm)) $Device
}
function Get-ChatLocal { param([string]$Device, [string]$Exclude = "")
    @($LocalModels | Where-Object { $_.Type -eq "llm" -and $_.Name -ne $Exclude -and -not (Test-Withdrawn $_.Name) })
}

# Whether a local model's registry entry is withdrawn from the installer.
#
# Why: withdrawing only the download entry would still offer a copy already on
# disk under "Already on disk", and that is where a withdrawn model sits on
# the machines that hit its bug (LFM2.5-1.2B on NPU 4 was the case, 2026-09-24
# to 2026-10-23). Find-RegistryEntry's family fallback means an int8 copy of a
# withdrawn int4 model is withdrawn too.
#
# In: a local model directory name. Out: $true when its entry says withdrawn.
function Test-Withdrawn {
    param([string]$Name)
    $reg = Find-RegistryEntry $Name
    return [bool]($null -ne $reg -and $reg.PSObject.Properties['withdrawn'] -and $reg.withdrawn)
}
# The coding-agent menu's local models, ranked by what has actually been
# measured. LLMs always (an embedder is not a coding agent); a VLM only when
# its registry entry is flagged agent and Get-AgentCoders would offer it here,
# i.e. on a discrete GPU. An untested local VLM stays out: vision folders are
# not agent candidates by default, and listing them would bury the one that is.
#
# In: device ("GPU"/"CPU"), optional folder name to exclude. Out: see
# Sort-AgentLocal.
function Get-AgentLocal { param([string]$Device = "CPU", [string]$Exclude = "")
    $vlmOk = $Device -eq "GPU" -and $script:IsDiscreteGPU
    Sort-AgentLocal @($LocalModels | Where-Object {
        $_.Name -ne $Exclude -and (
            $_.Type -eq "llm" -or
            ($vlmOk -and $_.Type -eq "vlm" -and $(
                $reg = Find-RegistryEntry $_.Name
                $null -ne $reg -and $reg.PSObject.Properties['agent'] -and $reg.agent)))
    })
}

# Ask for speech-to-text and install it; returns the start.ps1 args, or @().
#
# Why: Whisper serves POST /v1/audio/transcriptions and the web UI's
# push-to-talk, but before T-042 (decided 2026-10-19) it was only reachable by
# editing start.ps1. The mic button only appears when this slot is configured
# and ready, so skipping here leaves nothing half-offered.
#
# -Upfront is the NPU case, asked BEFORE the use-case menu: speech-to-text is
# what an NPU is best at today, so it is pitched as the NPU's job, not tucked
# in after the chat model (Tommy, 2026-10-27). The device is the NPU, no
# question. Without an NPU it is an add-on, asked after the models, on CPU or
# GPU. Chat and Whisper both on NPU 4 share it fine [OBSERVED 2026-10-27,
# laptop, LFM2.5-1.2B + whisper-small: both ready, 0.2-0.3 s a clip].
#
# Offers only what fits the hardware (Tommy, 2026-10-27): withdrawn entries
# (base) go nowhere, npu_arch_deny drops medium on a Lunar Lake NPU, and when
# one model is left it is taken without a menu -- NPU 4 gets small, no
# question.
#
# In: -Upfront or not (reads $HasNPU, $HasGPU, $DeviceInfo, $Registry,
# $ScriptDir). Out: an args array; empty when declined, skipped or the
# download failed. A function so tests/test_install_whisper.ps1 can drive it.
function Select-SpeechToText {
    param([switch]$Upfront)
    Write-Host ""
    if ($Upfront) {
        $arch = [string]$DeviceInfo.NPU.arch
        Write-Host "=== Your NPU: speech-to-text ===" -ForegroundColor Cyan
        Write-Host "  $($DeviceInfo.NPU.name) ($(Get-NpuGenLabel $arch))."
        Write-Host "  Its best job today is Whisper: push-to-talk in the web UI and"
        Write-Host "  /v1/audio/transcriptions, ~20x faster than real time with Whisper small,"
        Write-Host "  as accurate as the CPU."
        if ($arch -eq "4000") {
            Write-Host "  On Lunar Lake it slows a GPU chat model while it transcribes (~0.5 s per spoken sentence)." -ForegroundColor DarkGray
        }
        $answer = Read-Host "  Put Whisper on the NPU? [Y/n]"
        if ($answer -match '^\s*[nN]') { return @() }
        $dev = "NPU"
    } else {
        $sttDevices = @("CPU"); if ($HasGPU) { $sttDevices += "GPU" }
        Write-Host "=== Speech-to-text (optional) ===" -ForegroundColor Cyan
        Write-Host "  Whisper: push-to-talk in the web UI, and /v1/audio/transcriptions." -ForegroundColor DarkGray
        $answer = Read-Host "  Add it? [Y/n]"
        if ($answer -match '^\s*[nN]') { return @() }
        $dev = Select-Device -Purpose "speech-to-text" -Choices $sttDevices `
            -Note "GPU is faster; CPU leaves the GPU to the chat model."
    }
    $fit = @(Where-NpuUsable $Registry.whisper $dev |
             Where-Object { -not ($_.PSObject.Properties['withdrawn'] -and $_.withdrawn) })
    if ($fit.Count -eq 0) { return @() }
    if ($fit.Count -eq 1) {
        $e = $fit[0]
        Write-Host "  $($e.name) - the only Whisper model offered for $dev here." -ForegroundColor Green
        $sel = [PSCustomObject]@{
            Action = $e.source; Name = $e.name; Path = $null; HfId = $e.hf_id; Source = $e.source
            Weight = $null; Trust = $false; SizeGB = $e.est_size_gb; Notes = $e.notes
        }
    } else {
        Write-Host ""
        $sel = Show-ModelMenu -Title "Whisper model ($dev)" -RegistryModels $fit -LocalModels @() -AllowSkip $true
    }
    if (-not $sel) { return @() }
    if (-not (Install-Model -Selected $sel -TargetDir (Join-Path $ScriptDir "whisper-model"))) { return @() }
    return @("--whisper-dir", "whisper-model", "--whisper-device", $dev)
}

# With an NPU, speech-to-text is asked first: it is the NPU's job.
$SttArgs = if ($HasNPU) { @(Select-SpeechToText -Upfront) } else { @() }

# --- Use-case menu (filtered by available hardware) ---
Write-Host ""
Write-Host "=== What will you use NoLlama for? ===" -ForegroundColor Cyan
Write-Host ""
$cases = @()
# One model, on the GPU or the CPU. The NPU is not a chat device (Tommy,
# 2026-10-27): its job here is speech-to-text, asked above. Coding and
# vision models chat too, so each case below is a complete chat setup.
# The two "[NPU] Chat + [GPU] ..." combos are gone for the same reason, and
# because dual mode routes plain text to the NPU slot (_route_request), so
# "[NPU] Chat + [GPU] Vision" sent every text question to a 1-2B NPU model
# instead of the vision model. Dual mode itself stays in the server
# (--gpu-model-dir) for anyone who wants it by hand. TODONT.md has the entry.
$chatDevices  = @(); if ($HasGPU) { $chatDevices += "GPU" }; $chatDevices += "CPU"
$agentDevices = $chatDevices
$devNote = if ($chatDevices.Count -gt 1) { "pick $($chatDevices -join ' or ') next" } else { "on the $($chatDevices[0])" }
$cases += [PSCustomObject]@{ Key = "chat";   Label = "Chat";         Desc = "text assistant ($devNote)" }
$cases += [PSCustomObject]@{ Key = "agent";  Label = "Coding agent"; Desc = "OpenCode / Goose / VS Code Copilot, tool-calling; chats too ($devNote)" }
if ($HasGPU) {
    $cases += [PSCustomObject]@{ Key = "vision"; Label = "Vision"; Desc = "image understanding on the GPU; a vision model answers plain chat too" }
}
for ($i = 0; $i -lt $cases.Count; $i++) {
    Write-Host ("  {0}. {1}" -f ($i + 1), $cases[$i].Label) -NoNewline
    Write-Host "  $($cases[$i].Desc)" -ForegroundColor DarkGray
}
Write-Host ""
$useKey = $null
while ($null -eq $useKey) {
    $c = Read-Host "Pick [1-$($cases.Count)]"
    $n = 0
    if ([int]::TryParse($c, [ref]$n) -and $n -ge 1 -and $n -le $cases.Count) { $useKey = $cases[$n - 1].Key }
    else { Write-Host "Enter 1-$($cases.Count)" -ForegroundColor Red }
}

$isAgent = $false
$OpenCodeArgs = $null   # set by the agent cases; consumed after start.ps1 is written

function Install-Primary { param($Sel, [string]$Device)
    if (-not (Install-Model -Selected $Sel -TargetDir $ModelDir)) {
        Write-Host "Model installation failed. Re-run install.ps1 to retry." -ForegroundColor Yellow; Pop-Location; exit 1
    }
    $script:StartArgs += @("--device", $Device)
}

function Get-InstalledDirName { param($Sel)
    # The directory name Install-Model ends up linking to — what nollama.py
    # derives the advertised model id from (resolve_display_name follows the
    # generic model/ link to this). Mirrors the three branches of Install-Model:
    # local pick = its own folder; pre-exported = the HF repo name; convert =
    # repo name plus weight format. New-OpenCodeConfig.ps1 strips the export
    # suffixes the same way the server does.
    if ($Sel.Action -eq "local") { return (Split-Path $Sel.Path -Leaf) }
    $repo = ($Sel.HfId -split '/')[-1]
    if ($Sel.Source -eq "convert") { return "$repo-$($Sel.Weight)" }
    return $repo
}

switch ($useKey) {
    "chat" {
        $dev = Select-Device -Purpose "chat" -Choices $chatDevices
        $sel = Show-ModelMenu -Title "Chat model ($dev)" -RegistryModels (Get-ChatRegistry $dev) -LocalModels (Get-ChatLocal $dev)
        if ($sel) { Install-Primary $sel $dev }
    }
    "agent" {
        $dev = Select-Device -Purpose "the coding agent" -Choices $agentDevices `
            -Note "GPU is usually faster; CPU often wins on strong desktops / weak iGPUs."
        $coders = Get-AgentCoders $dev   # OpenCode/Copilot-ready, for this device
        $loc = Get-AgentLocal -Device $dev
        Write-NoAgentFits $coders
        $sel = Show-ModelMenu -Title "Coding agent model ($dev) - OpenCode / Copilot ready" -RegistryModels (Get-AgentRegistry $coders) -LocalModels $loc
        if ($sel) {
            Install-Primary $sel $dev; $StartArgs += @("--prewarm", "prewarm.json", "--vscode-compat", "--idle-timeout", "0"); $isAgent = $true
            # One server, always: OpenCode's side requests (session titles)
            # go to the coder itself. The second "side lane" server is gone
            # from coding installs (2026-09-24). Under real OpenCode traffic
            # it gets one small request per task, and on a single server that
            # title took 0.7 s with no queue behind it (B60) -- since titles
            # stopped triggering thinking (7272dc7), the 46.8 s queue that
            # justified it no longer exists. What it still cost was a second
            # model's RAM. The 1.6 s -> 40 s "starvation" behind the old
            # iGPU-only rule did not reproduce in six runs on two machines.
            # OPENCODE-PLAN.md has the measurements; TODONT.md the verdict.
            $OpenCodeArgs = @{ CoderDir = (Get-InstalledDirName $sel); CoderDevice = $dev; Mode = "two-servers" }
        }
    }
    "vision" {
        $loc = @($LocalModels | Where-Object { $_.Type -eq "vlm" })
        Write-VisionPick
        $sel = Show-ModelMenu -Title "Vision model (GPU)" -RegistryModels $Registry.gpu_vlm -LocalModels $loc
        if ($sel) { Install-Primary $sel "GPU" }
    }
}

if ($isAgent) {
    Write-Host ""
    Write-Host "Coding agent ready. Point OpenCode, Goose or Copilot Chat at it - see docs/AGENTS.md" -ForegroundColor Green
}


# Without an NPU, speech-to-text is an add-on, asked once the models are in.
if (-not $HasNPU) { $SttArgs = @(Select-SpeechToText) }
$StartArgs += $SttArgs

# ---------------------------------------------------------------------------
# 5. Generate start.ps1
# ---------------------------------------------------------------------------

$StartScript = Join-Path $ScriptDir "start.ps1"
$TemplateScript = Join-Path $ScriptDir "start-template.ps1"
$ArgsStr = $StartArgs -join " "

# Generate start.ps1 — a one-liner that calls the template with the right args.
# -VenvName pins the launcher to the venv this install built, so a machine can
# hold both a stable venv/ and an experimental venv-nightly/ without start.ps1
# silently launching the wrong runtime.
$Content = "# Auto-generated by install.ps1`n"
$Content += "& '$(Join-Path $ScriptDir "start-template.ps1")' -ServerArgs '$ArgsStr' -VenvName '$VenvName' @args"
Set-Content -Path $StartScript -Value $Content -Encoding UTF8
Write-Host "[OK] Generated start.ps1" -ForegroundColor Green

# Coding-agent installs also get opencode.json. No start-small.ps1 any more:
# coding installs run one server (see the "agent" case above).
if ($OpenCodeArgs) {
    & (Join-Path $ScriptDir "scripts" "New-OpenCodeConfig.ps1") @OpenCodeArgs -Out (Join-Path $ScriptDir "opencode.json")
}

# ---------------------------------------------------------------------------
# Done
# ---------------------------------------------------------------------------

Write-RaiseLimit
Write-Host ""
Write-Host "=== NoLlama install complete ===" -ForegroundColor Green
Write-Host ""
Write-Host "To start the server:"
Write-Host "  .\start.ps1"
if ($OpenCodeArgs) {
    Write-Host ""
    Write-Host "For OpenCode, one command does the rest:" -ForegroundColor Cyan
    Write-Host "  .\launch-agent.ps1 -Path <your project>"
    Write-Host "  Starts the server if it is down, waits for the model to finish loading," -ForegroundColor DarkGray
    Write-Host "  puts opencode.json where OpenCode reads it, and opens OpenCode there." -ForegroundColor DarkGray
    Write-Host ""

    # Check the client here rather than only in launch-agent.ps1: this is the
    # moment the user learns what the setup needs, and "npm install -g" is a
    # download they would rather start now than after the next command fails.
    $ocCmd = Get-Command opencode -ErrorAction SilentlyContinue
    if ($ocCmd) {
        $ocVer = try { (& opencode --version 2>$null | Select-Object -First 1) } catch { $null }
        Write-Host "  [OK] opencode found$(if ($ocVer) { " ($ocVer)" }) at $($ocCmd.Source)" -ForegroundColor Green
    } else {
        Write-Host "  [!] 'opencode' is not on PATH - launch-agent.ps1 will stop until it is." -ForegroundColor Yellow
        Write-Host "      Install it with:  npm install -g opencode-ai" -ForegroundColor Yellow
    }

    Write-Host ""
    Write-Host "  By hand instead - point OpenCode at the config without copying it:" -ForegroundColor DarkGray
    Write-Host "    `$env:OPENCODE_CONFIG = '$(Join-Path $PSScriptRoot 'opencode.json')'" -ForegroundColor DarkGray
    Write-Host "    opencode" -ForegroundColor DarkGray
    Write-Host "  That layers on top of your existing settings rather than replacing them." -ForegroundColor DarkGray
    Write-Host "  The config carries the model ids NoLlama advertises, an honest context limit," -ForegroundColor DarkGray
    Write-Host "  and the timeouts a slow iGPU needs. Details: docs/AGENTS.md" -ForegroundColor DarkGray
}
Write-Host ""

Pop-Location
