#!/usr/bin/env python3
"""NoLlama — OpenAI-compatible API server for Intel NPU / ARC GPU.

Auto-detects available devices (NPU, GPU, CPU) and model type (VLM/LLM).
NPU-first: works on any Intel Core Ultra laptop. ARC GPU optional.
Dual mode: NPU for chat + GPU for vision, simultaneously.

Usage:
    python nollama.py                                        # auto-detect device
    python nollama.py --device NPU                           # force NPU
    python nollama.py --device GPU                           # force GPU
    python nollama.py --gpu-model-dir gpu-model              # dual: NPU chat + GPU vision
    python nollama.py --model-dir ~/models/qwen3-14b-int4-ov --device GPU  # big LLM on GPU
    python nollama.py --whisper-dir whisper-model             # add speech-to-text
    python nollama.py --scan                                 # what models do I have?
"""

# Date-based, because semver invites arguments about whether a fix is "minor"
# and tells a user nothing about what code they actually have. A git checkout
# also reports its short commit (see _version_string below), so a bug report
# names the exact tree. Nothing parses this: the version VS Code's Ollama client
# validates is a separate faked one on /api/version.
#
# Release tags are the date too (`2026-10-29`). `v1.0.0` (2026-09-18) is the
# one named milestone and stays the only one (Tommy, 2026-10-29): no v1.x
# follows it. A release moves this line to that day's date.
__version_date__ = "2026-10-29"

import argparse
import ast
import base64
import hashlib
import io
import itertools
import json
import math
import os
import re
import secrets
import socket
import sys
import time


def _version_string():
    """"<date>" from a release ZIP, "<date>-<commit>" from a git checkout.

    Release ZIPs carry no .git, so they report the date alone. A checkout adds
    the short commit — including local commits ahead of the tag, which is the
    case where "0.10.0" would have been a lie.
    """
    try:
        import subprocess
        here = os.path.dirname(os.path.abspath(__file__))
        r = subprocess.run(["git", "-C", here, "rev-parse", "--short", "HEAD"],
                           capture_output=True, text=True, timeout=2)
        if r.returncode == 0 and r.stdout.strip():
            return f"{__version_date__}-{r.stdout.strip()}"
    except Exception:
        pass          # no git, no repo, or git is slow — the date alone is fine
    return __version_date__


__version__ = _version_string()
import faulthandler
import threading
import uuid
import xml.etree.ElementTree as ET
from datetime import datetime
from pathlib import Path
from queue import Queue, Empty
from urllib.parse import unquote

# Silence OpenVINO's verbose property dump on model load (Model: OV Tokenizer
# + ~25 lines of NETWORK_NAME / NUM_STREAMS / INFERENCE_NUM_THREADS / ...).
# Must be set BEFORE openvino is imported.
os.environ.setdefault("OPENVINO_LOG_LEVEL", "0")

# Make a native crash leave evidence. An access violation or abort inside a
# plugin DLL kills the interpreter before any `except` or log line runs, so
# the user sees a completed response and then their shell prompt -- nothing
# else (issue #37). faulthandler installs OS-level signal handlers that dump
# the faulting thread's stack to stderr on the way down, which costs nothing
# until something dies. Enabled before openvino is imported so the handlers
# are already in place while its DLLs load.
faulthandler.enable()

import numpy as np
import openvino as ov
import openvino_genai as ovg
from flask import Flask, Response, jsonify, request, render_template
from PIL import Image
from werkzeug.serving import ThreadedWSGIServer
try:
    import soundfile as sf
except ImportError:
    sf = None

# ---------------------------------------------------------------------------
# Model detection
# ---------------------------------------------------------------------------

def is_vlm(model_dir):
    """Detect if a model is a VLM.

    The definitive signal is structural: OpenVINO exports a VLM as a
    multi-component model with a separate vision encoder alongside the language
    model, whereas a text-only LLM is a single openvino_model.xml. Match *any*
    vision-encoder component file rather than one exact name — the filenames
    vary across generations (Qwen3.5 ships three:
    openvino_vision_embeddings_model.xml, ..._merger_model.xml, ..._pos_model.xml;
    LLaVA-style exports use image_encoder), and a single hard-coded name would
    miss a future variant. Architecture-name sniffing misses new generations
    too — e.g. Qwen3.5 reports Qwen3_5ForConditionalGeneration / qwen3_5,
    matching none of the keys below — so check the files first and fall back to
    the config keys.
    """
    try:
        for fn in os.listdir(model_dir):
            low = fn.lower()
            if low.endswith(".xml") and ("vision" in low or "image_encoder" in low):
                return True
    except OSError:
        pass
    cfg_path = os.path.join(model_dir, "config.json")
    if not os.path.isfile(cfg_path):
        return False
    try:
        with open(cfg_path) as f:
            cfg = json.load(f)
        arch = cfg.get("architectures", [""])[0].lower()
        model_type = cfg.get("model_type", "").lower()
        return any(
            k in arch or k in model_type
            for k in ("vl", "vision", "llava", "qwen2vl", "internvl", "minicpm",
                      "multimodal", "image_text", "got_ocr")
        )
    except Exception:
        return False


# Model families that compile cleanly, decode at full speed, and return wrong
# tokens anyway — on one NPU generation only. Keyed by config.json model_type,
# valued by the DEVICE_ARCHITECTURE strings where that was measured.
#
# [OBSERVED 2026-09-01] LFM2 350M and 1.2B int4-cw emit byte-identical word
# salad on NPU 4 (arch 4000, Lunar Lake 258V) with NPU drivers 32.0.100.4778
# and .5540, OpenVINO 2026.3.0 / 2026.3.1 / 2026.5-nightly, the plugin and the
# driver compiler alike, and Intel's own LFM2.5-350M export — while the same
# files on NPU 3 (arch 3720, Arrow Lake 285K) are correct, and CPU/GPU in the
# same venv are correct. Filed as openvinotoolkit/openvino#38100. A 2.6B on a
# 256V was reported working upstream, so this is not the whole family: warn,
# never refuse.
#
# [OBSERVED 2026-10-23] Fixed in the runtime, not the driver. Same 258V,
# driver 5540, same two files, same afternoon, bare genai `Say hello.`:
# 'cohclclcl...' on 2026.3.1 and 2026.4.0, 'Hello! How can I assist you
# today?' on 2026.4.1 and 2026.5.0.dev20261020 (the build Intel asked for in
# #38100). Through the server on 2026.4.1: 'Oslo', finish_reason 'stop'. The
# pairing is bad only below the fixed-in version, so the warning is gated on
# it. A nightly older than the fix but numbered 2026.5 slips through; that
# is accepted, nightlies are not the installer's runtime.
#
# Keyed by config.json model_type; valued by {DEVICE_ARCHITECTURE: fixed-in
# (major, minor, patch)}, None meaning no fix is known yet.
NPU_ARCH_SUSPECT = {"lfm2": {"4000": (2026, 4, 1)}}


def npu_arch_warning(model_dir, npu_platform, installed=None):
    """Warning text when this model is known to be wrong on this NPU generation
    with this runtime.

    Why: the failure is silent. The model compiles, the tok/s look right, and
    the output is fluent nonsense — nothing in the log or the timings says
    otherwise, so a user reads it as the model being dim rather than the device
    being wrong for it. install.ps1 installs a runtime past the fix, but a venv
    that was never re-pipped, or a model already on disk, never passes the
    installer — and the fix shipped in a patch release (2026.4.0 → 2026.4.1),
    so a major.minor check is not enough to know.

    In: a model directory, the resolved DEVICE_ARCHITECTURE ("" when it could
    not be read), and optionally the installed OpenVINO version string (read
    from openvino.__version__ when omitted; tests pass it). Out: a one-line
    string, or None when the pairing is not a known-bad one or the runtime is
    at or past its fix. An unreadable or absent config.json counts as not known
    bad; an unparseable version counts as before the fix — this never blocks a
    load, and when in doubt about the runtime it warns.
    """
    if not npu_platform:
        return None
    try:
        with open(os.path.join(model_dir, "config.json")) as f:
            mtype = json.load(f).get("model_type", "").lower()
    except Exception:
        return None
    fixed_in = NPU_ARCH_SUSPECT.get(mtype, {}).get(str(npu_platform), False)
    if fixed_in is False:
        return None
    if fixed_in is None:
        return (f"'{mtype}' models are known to return word salad on this NPU "
                f"(arch {npu_platform}) while looking healthy. Check the output "
                f"before trusting it; CPU, GPU and NPU 3 are unaffected.")
    if installed is None:
        try:
            import openvino as _ov
            installed = _ov.__version__
        except Exception:
            installed = ""
    m = re.match(r"\s*(\d+)\.(\d+)\.(\d+)", installed or "")
    if m and tuple(int(g) for g in m.groups()) >= fixed_in:
        return None
    fix = ".".join(str(n) for n in fixed_in)
    return (f"'{mtype}' models return word salad on this NPU (arch "
            f"{npu_platform}) while looking healthy on OpenVINO older than "
            f"{fix}; this runtime is {installed or 'unknown'}. Fixed upstream "
            f"(openvinotoolkit/openvino#38100): update the venv (pip install "
            f"-U openvino openvino-genai openvino-tokenizers) or check every "
            f"reply. CPU, GPU and NPU 3 are unaffected.")


# Suffixes describing the *export* rather than the model, dropped from the
# display name (and so from the model ID clients configure).
_NAME_SUFFIXES = ("-ov", "-openvino", "-int8", "-int4")

# Directory names carrying no information. install.ps1 links model/ -> the
# real model directory, so one of these means "look through the link".
# Deliberately excludes "whisper-model": it's a real directory name people
# download into, and treating it as generic would rename that model's API ID
# from "whisper-model" to "whisper" for no gain.
_GENERIC_DIR_NAMES = ("model", "models", "gpu-model", "npu-model", "")


def _strip_name_suffixes(name):
    """Drop export-format suffixes (-ov, -int4, ...) from a display name.

    Why: the suffix describes the export, not the model — see _NAME_SUFFIXES.
    In: any name. Out: the name with each matching suffix removed once, in
    _NAME_SUFFIXES order (case-insensitive match, original casing kept).
    """
    for suffix in _NAME_SUFFIXES:
        if name.lower().endswith(suffix):
            name = name[: -len(suffix)]
    return name


def resolve_display_name(model_dir):
    """Return (name, why) for the name NoLlama shows and clients request.

    The directory name as given wins. Only when it carries no information
    (install.ps1 links a generic model/ at the real directory) do we follow
    the link to find a real name. Resolving symlinks unconditionally — what
    this did before #19 — silently threw away a deliberate rename, so
    renaming a model folder appeared to have no effect at all. Renaming the
    directory is the one naming interface that needs no documentation, so it
    has to work.
    """
    given = _strip_name_suffixes(
        os.path.basename(os.path.normpath(os.path.abspath(model_dir))))
    if given.lower() not in _GENERIC_DIR_NAMES:
        return given, "directory name"

    target = _strip_name_suffixes(
        os.path.basename(os.path.normpath(os.path.realpath(model_dir))))
    if target.lower() not in _GENERIC_DIR_NAMES:
        return target, "link target (directory name is generic)"

    try:
        with open(os.path.join(model_dir, "config.json")) as f:
            model_type = json.load(f).get("model_type")
        if model_type:
            return model_type, "config.json model_type (no usable directory name)"
    except Exception:
        pass
    return "unknown", "nothing identifiable found"


def model_display_name(model_dir):
    """Human-readable model name — see resolve_display_name()."""
    return resolve_display_name(model_dir)[0]


# ---------------------------------------------------------------------------
# Image loading
# ---------------------------------------------------------------------------

def load_image(url_or_data, max_dim):
    """Load an image from a base64 data URI or file:// URI."""
    if url_or_data.startswith("data:"):
        header, b64data = url_or_data.split(",", 1)
        img_bytes = base64.b64decode(b64data)
        return Image.open(io.BytesIO(img_bytes)).convert("RGB")
    elif url_or_data.startswith("file:///"):
        path = unquote(url_or_data[8:])
        if not os.path.isfile(path):
            raise FileNotFoundError(f"File not found: {path}")
        return Image.open(path).convert("RGB")
    else:
        raise ValueError(
            f"Unsupported image URL scheme. Use data:image/...;base64,... "
            f"or file:///path. Got: {url_or_data[:80]}"
        )


def pil_to_tensor(img, max_dim):
    """Convert PIL Image to OpenVINO Tensor (NHWC uint8)."""
    if max(img.width, img.height) > max_dim:
        ratio = max_dim / max(img.width, img.height)
        img = img.resize(
            (int(img.width * ratio), int(img.height * ratio)), Image.LANCZOS
        )
    arr = np.ascontiguousarray(np.asarray(img, dtype=np.uint8)[None, ...])
    return ov.Tensor(arr)


# ---------------------------------------------------------------------------
# Request parsing
# ---------------------------------------------------------------------------

# Reasoning we emitted to the client (<think> blocks) comes back verbatim in
# the next turn's history — clients echo assistant content as-is. It must not
# reach the model again: Muse Glimmer reasons on a separate ATEM channel, so
# <think> text inside an assistant-to-user turn reads as a corrupted transcript
# ([OBSERVED 2026-08-13, Glimmer] the model calls a clean follow-up question
# "garbled nonsense"),
# and for every model it burns prompt tokens on stale reasoning. Leading block
# only — that's where our stream filter puts it; anything later is quoted text.
_LEADING_THINK_RE = re.compile(r"^\s*<think>.*?</think>\s*", re.DOTALL)


def _strip_history_think(role, text):
    """Remove OUR echoed <think> block from an assistant history turn.

    Why: clients echo assistant content verbatim, so reasoning we emitted
    comes back in the next request — see _LEADING_THINK_RE above for the
    observed damage. In: role + text. Out: text, with only a LEADING think
    block removed on assistant turns (anything later is quoted text).
    """
    if role == "assistant":
        return _LEADING_THINK_RE.sub("", text, count=1)
    return text


def _history_reasoning(msg):
    """The thinking a client sent back on an earlier assistant turn, or None.

    Why: a model that thinks between tool calls does much better when it is
    handed its own earlier thinking with the history [OBSERVED 2026-12-08 by
    nopilot's bench, through Ollama: GLM 5.3 Flash 5/7 -> 7/7 bug tasks in a
    third of the steps, DeepSeek V4.1 Flash 0/6 -> 4/6]. Clients send it back
    in the field the endpoint gave it out in, `reasoning_content` for us;
    Ollama and OpenRouter use `reasoning`, so both are read. The text goes to
    the model's own template as `reasoning_content`, never back into content
    as `<think>`. Each template knows its model's native form and which turns
    keep it: Glimmer keeps every earlier turn on its `to=self` channel, Qwen3
    only the turns since the last user message, and Qwen3-Coder none
    [OBSERVED 2026-12-08, genai 2026.5.0 Tokenizer.apply_chat_template].

    In: one OpenAI message dict. Out: a non-empty string for an assistant
    message that carries one, else None. Not a string (e.g. a structured
    reasoning object) counts as absent.
    """
    if msg.get("role") != "assistant":
        return None
    for key in ("reasoning_content", "reasoning"):
        val = msg.get(key)
        if isinstance(val, str) and val.strip():
            return val
    return None


def _raw_entry(role, content, reasoning):
    """One raw_messages entry: role and content, plus reasoning_content when there is some.

    Why one builder: parse_messages has two append sites and the tool path a
    third, and a field added at one and forgotten at another is how history
    silently loses it. In: role, content text, reasoning (str or None).
    Out: a dict for ChatHistory or a template render.
    """
    entry = {"role": role, "content": content}
    if reasoning:
        entry["reasoning_content"] = reasoning
    return entry


def parse_messages(messages, max_dim):
    """Parse OpenAI messages. Returns (text_prompt, images, raw_messages).

    text_prompt is the flattened text the VLM pipeline gets when nothing
    renders the roles. It never includes earlier thinking. raw_messages keeps
    the roles, and an earlier assistant turn's thinking as reasoning_content
    (_history_reasoning), for the paths that render a chat template.
    """
    text_parts = []
    images = []
    raw_messages = []

    for msg in messages:
        role = msg.get("role", "user")
        # `or ""`: OpenAI clients legally send "content": null (assistant
        # turns that carried only tool_calls — Zed does this); .get's default
        # covers a missing key, not an explicit null, and iterating None was
        # a 500 (issue #24 report, 'NoneType' surfaced in Zed).
        content = msg.get("content") or ""

        if isinstance(content, str):
            content = _strip_history_think(role, content)
            text_parts.append(content)
            raw_messages.append(_raw_entry(role, content, _history_reasoning(msg)))
            continue

        msg_text = []
        for block in content:
            btype = block.get("type", "")
            if btype == "text":
                msg_text.append(block.get("text", ""))
            elif btype == "image_url":
                url = block.get("image_url", {}).get("url", "")
                if url:
                    img = load_image(url, max_dim)
                    images.append(pil_to_tensor(img, max_dim))
                    # Anchor the image to ITS turn in the flattened prompt —
                    # without the tag, genai clusters all images before the
                    # prompt and the model answers about image #1 regardless
                    # of which turn asked the question.
                    msg_text.append(f"<ov_genai_image_{len(images) - 1}>")

        joined = _strip_history_think(role, " ".join(msg_text))
        text_parts.append(joined)
        raw_messages.append(_raw_entry(role, joined, _history_reasoning(msg)))

    return "\n".join(text_parts), images, raw_messages


# ---------------------------------------------------------------------------
# Memory preflight — warn (never block) when a model won't fit its device
# ---------------------------------------------------------------------------

def _cgroup_mem_limit_bytes():
    """The container's memory ceiling in bytes, or None when unlimited/absent.

    Why: inside a container /proc/meminfo still reports the *host* total, so
    sizing the KV pool from it promises memory the container can never have —
    a `--memory=4g` container was measured auto-sizing a 4 GB pool on top of
    1.6 GB of weights [OBSERVED 2026-08-24, Docker 29.7.2 / WSL 2.7.12], which
    is issue #21's `Got unfinished GenerationStatus` waiting to happen.

    In: nothing. Out: bytes, or None on a bare host, on cgroup v2's literal
    'max', or when the value is absurdly large (some runtimes write
    PAGE_COUNTER_MAX rather than 'max' for "no limit").
    """
    for path in ("/sys/fs/cgroup/memory.max",                  # cgroup v2
                 "/sys/fs/cgroup/memory/memory.limit_in_bytes"):  # cgroup v1
        try:
            with open(path) as f:
                raw = f.read().strip()
        except OSError:
            continue
        if raw == "max":
            return None
        try:
            val = int(raw)
        except ValueError:
            continue
        # v1 writes a near-2**63 sentinel for "unlimited"; anything past a
        # petabyte is that sentinel, not a real ceiling.
        if 0 < val < 2 ** 50:
            return val
    return None


class _Tee:
    """Write to the console and to a log file at once.

    Why not the logging module: every diagnostic in this server is a print()
    aimed at a human watching a terminal — the per-request timing lines, the
    load progress, the pool arithmetic. Routing those through logging would
    reformat all of it. This keeps the terminal identical and copies the same
    bytes to a file.

    Why it matters: a server started by a launcher, a scheduled task or an SSH
    session has no window anyone can read afterwards, so a crash or a TTFT
    number is simply lost. That cost us the transcript of a benchmark run
    [OBSERVED 2026-09-23].

    In: the original stream and an already-open file. Out: nothing; both get
    every write. Flushes the file on each write — a server that dies takes its
    buffer with it, and the last line before a crash is the interesting one.
    A failing file write is swallowed: losing the log must never take the
    server down with it.
    """

    def __init__(self, stream, handle):
        """Wrap one stream and one open file; neither is closed by this object.

        In: the stream being replaced (the real stdout or stderr) and a file
        opened for append. Out: nothing. The file stays owned by the caller,
        because the process exiting is what closes it.
        """
        self._stream = stream
        self._handle = handle

    def write(self, text):
        """Send text to the console first, then to the log.

        Why that order: the console is what someone is watching, and a stalled
        or full disk must not delay it. A failed file write is swallowed —
        losing the log is not a reason to lose the server.

        In: a string. Out: its length, which is what callers of a file-like
        write expect.
        """
        self._stream.write(text)
        try:
            self._handle.write(text)
            self._handle.flush()
        except (OSError, ValueError):
            pass
        return len(text)

    def flush(self):
        """Flush both, tolerating a log that has gone away."""
        self._stream.flush()
        try:
            self._handle.flush()
        except (OSError, ValueError):
            pass

    def isatty(self):
        """Answer for the console, not the file.

        Why: progress output asks this before using carriage returns to redraw
        a line in place. Answering for the file would turn the load progress
        into a wall of lines on screen — the user is watching the terminal.
        """
        return getattr(self._stream, "isatty", lambda: False)()


def _start_log_file(path):
    """Begin copying stdout and stderr to `path`, appending.

    In: a path, whose parent must exist. Out: nothing on success; on failure it
    prints why and carries on without a log, because a bad --log-file is not a
    reason to refuse to serve.
    """
    try:
        handle = open(path, "a", encoding="utf-8", buffering=1)
    except OSError as e:
        print(f"  [!] --log-file {path}: {e} — continuing without it", flush=True)
        return
    print("", file=handle)
    print("=== NoLlama " + __version__ + " log opened "
          + time.strftime("%Y-%m-%d %H:%M:%S") + " ===", file=handle)
    sys.stdout = _Tee(sys.stdout, handle)
    sys.stderr = _Tee(sys.stderr, handle)


def _system_ram_bytes():
    """RAM in bytes that this process may actually use. None if unknown.

    Why: 'total physical RAM' is the wrong answer in a container — the cgroup
    ceiling is lower and is the one the OOM killer enforces, so the smaller of
    the two is what the KV pool and the preflight must size against.

    In: nothing. Out: bytes, or None when neither source answers. A cgroup
    limit larger than physical RAM (common — no limit set) is ignored.
    """
    try:
        if os.name == "nt":
            import ctypes
            class _MemStatus(ctypes.Structure):
                _fields_ = ([("dwLength", ctypes.c_ulong),
                             ("dwMemoryLoad", ctypes.c_ulong)] +
                            [(n, ctypes.c_ulonglong) for n in (
                                "ullTotalPhys", "ullAvailPhys",
                                "ullTotalPageFile", "ullAvailPageFile",
                                "ullTotalVirtual", "ullAvailVirtual",
                                "ullAvailExtendedVirtual")])
            st = _MemStatus(dwLength=ctypes.sizeof(_MemStatus))
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st)):
                return int(st.ullTotalPhys)
        else:
            with open("/proc/meminfo") as f:
                for line in f:
                    if line.startswith("MemTotal:"):
                        phys = int(line.split()[1]) * 1024
                        limit = _cgroup_mem_limit_bytes()
                        return min(phys, limit) if limit else phys
    except Exception:
        pass
    return None


def _preflight_verdict(need, mem, slack=0.05):
    """Classify an estimated memory need against a device budget.

    Why: the estimate carries a flat 10 % overhead margin, so a need that
    lands within a few percent above the budget is the margin talking, not
    the hardware. On 2026-09-12 the Arc Pro B60 was told "needs ~23.3 GB but
    the device budget is 23.3 GB — this will likely NOT work" and then
    served a 30B coder for an hour. A discrete card reports its VRAM
    exactly, so the band between 'fits' and 'over' is real and needs a
    third word.

    In: byte counts (any unit, only the ratio matters) and the slack as a
    fraction. Out: 'fits' when need <= mem, 'tight' when need is over by at
    most `slack`, 'over' beyond that. Equality is 'fits'.
    """
    if need <= mem:
        return "fits"
    if need <= mem * (1 + slack):
        return "tight"
    return "over"


def _device_mem_bytes(device_name, device_id):
    """Memory budget for a device, in bytes. None if unknown.

    GPU: ask the driver — on Windows iGPUs the reported figure already
    reflects the OS shared-memory policy (default ~half of RAM) and Intel's
    "Shared GPU Memory Override" driver setting, so it is the real budget,
    not a guess. CPU: total system RAM.
    """
    if device_name == "GPU":
        try:
            return int(ov.Core().get_property(device_id, "GPU_DEVICE_TOTAL_MEM_SIZE"))
        except Exception:
            return None
    if device_name == "CPU":
        return _system_ram_bytes()
    return None


def _gpu_is_integrated(device_id):
    """Whether a GPU shares system RAM rather than having its own.

    Why it decides the KV pool: a discrete card's budget is dedicated, so
    spending nearly all of it costs the machine nothing. An integrated GPU's
    "budget" is a slice of the same RAM the OS, the editor and the loader's
    own staging copy are using, so the same arithmetic starves the box. The
    auto-sizer read 25.3 GiB on a 32 GB laptop, chose a 12 GiB pool for an
    8 GiB model, and put 32 GB through the pagefile [OBSERVED 2026-09-23,
    140V]. [DOCUMENTED] ov::device::type reports Type.INTEGRATED/DISCRETE.

    In: an OpenVINO device id ("GPU", "GPU.1"). Out: True when integrated,
    False when discrete, and True when the property is missing — the safe
    default is the conservative one, because guessing "discrete" is what
    swaps a laptop.
    """
    try:
        return "DISCRETE" not in str(ov.Core().get_property(device_id, "DEVICE_TYPE")).upper()
    except Exception:
        return True


# Compiled-model caches OpenVINO writes INSIDE the model dir on first GPU
# load (optimum-intel defaults CACHE_DIR to <model>/model_cache). The .blob
# mirrors the weights, so counting it doubles the apparent model size and
# turns the memory preflight into a false alarm on every run after the first.
_CACHE_DIR_NAMES = {"model_cache", ".cache"}



def _largest_weight_tensor_bytes(model_dir):
    """Size of the biggest single weight blob any IR in this directory
    declares. None if nothing is readable.

    Why: the GPU plugin allocates per constant, so the largest single tensor —
    not the largest `.bin`, and not the directory total — is the biggest one
    allocation a load attempts, and it is what a per-allocation cap has to be
    compared against. The distinction is load-bearing, not pedantic
    [OBSERVED 2026-08-24, WSL container, 1 GiB cap: SmolLM3-3B loads fine with
    a 1.56 GB .bin because its constants are many and small, while Gemma 4
    E2B dies on a single 2,348,810,240-byte request — which happens to be its
    whole per-layer-embeddings .bin, one enormous constant].

    Reads the same `offset="N" size="M"` attributes as
    `_verify_weights_integrity`, taking max(size) where that takes
    max(offset+size). **Do not unify them**: one asks "how big is the biggest
    piece", the other "how far into the file does the last piece end". They
    coincide only for a single-constant IR.

    In: a model directory; every `.xml` in it is scanned. Out: bytes, or None
    when no IR declares a weight blob (an int8 graph with no constants, an
    unreadable directory).
    """
    try:
        names = [f for f in os.listdir(model_dir) if f.endswith(".xml")]
    except OSError:
        return None
    biggest = 0
    for name in names:
        try:
            with open(os.path.join(model_dir, name), "rb") as f:
                data = f.read()
        except OSError:
            continue
        for m in re.finditer(rb'offset="(\d+)" size="(\d+)"', data):
            biggest = max(biggest, int(m.group(2)))
    return biggest or None


def _gpu_large_alloc_props(device_id, model_dir):
    """Plugin properties letting one weights buffer exceed the driver's
    per-allocation cap. Empty dict unless this model actually needs them.

    Why: a per-allocation cap far below the total budget is the NORMAL case,
    not a fault — the OpenCL spec only guarantees a quarter of global memory
    [OBSERVED 2026-08-24, native Windows: Arc Pro B60 allows its full
    25,055,051,776; a Xe-LPG iGPU 4,294,959,104 of 35,346,505,728 (0.12); an
    RTX 5090 exactly 0.25. The same B60 through WSL /dev/dxg allows only
    1,073,741,824 while still reporting the full total]. So "cap below total"
    cannot be the trigger; it would fire on every iGPU NoLlama exists to
    serve. The only question is whether *this model's* biggest buffer fits
    under *this device's* cap.

    Comparing against the model is also what makes it right off WSL entirely:
    a big enough model meets the iGPU's ~4 GB cap natively and wants the same
    hint for the same reason. The exact 1 GiB is the /dev/dxg path, not the
    B60 [OBSERVED 2026-10-19, reporter in #31: an Arrow Lake-HX iGPU caps at
    4,294,959,104 natively and 1,073,741,824 through WSL /dev/dxg].

    In: an OpenVINO device id ("GPU", "GPU.1") and a model directory. Out: {}
    when the model fits, or when either number is unreadable — the hint is
    added only on positive evidence, never guessed.
    """
    try:
        max_alloc = int(ov.Core().get_property(device_id,
                                               "GPU_DEVICE_MAX_ALLOC_MEM_SIZE"))
    except Exception:
        return {}
    biggest = _largest_weight_tensor_bytes(model_dir)
    if not biggest or biggest <= max_alloc:
        return {}
    return {"GPU_ENABLE_LARGE_ALLOCATIONS": True}


def _dir_size_bytes(model_dir):
    """Size of a model directory excluding cache subdirs (≈ weight bytes).
    None on failure."""
    try:
        total = 0
        for root, dirs, files in os.walk(model_dir):
            dirs[:] = [d for d in dirs if d not in _CACHE_DIR_NAMES]
            for fn in files:
                total += os.path.getsize(os.path.join(root, fn))
        return total or None
    except OSError:
        return None


def _verify_weights_integrity(model_dir):
    """Byte-exact completeness check. The IR .xml records each weight blob's
    offset+size into the .bin, so max(offset+size) is the exact minimum byte
    count the .bin must have — catches a download/copy that lost even the
    last 8 bytes (the IR carries no checksum, so corruption-in-place is out
    of scope; truncation is the realistic failure). Returns an error string,
    or None when intact / not checkable.

    Checks **every** IR .xml in the directory. Two reasons this isn't the two
    hardcoded names it used to be:

    - A modern VLM export is several IRs, not one: Qwen3.6-35B-A3B ships
      language_model + text_embeddings + vision_embeddings(+_merger/_pos),
      and any single one of them can arrive short.
    - A .bin that is missing *entirely* used to be skipped rather than
      reported, so it read as "weights complete". Found the hard way: a
      17 GB openvino_language_model.bin whose transfer died left a directory
      that passed the check with 4 GB of the 18 GB present.

    An .xml declaring no weight blobs needs no .bin, so absence is only an
    error when the graph actually references weights.
    """
    try:
        names = sorted(f for f in os.listdir(model_dir) if f.endswith(".xml"))
    except OSError:
        return None
    for name in names:
        base = name[:-4]
        binf = os.path.join(model_dir, base + ".bin")
        try:
            with open(os.path.join(model_dir, name), "rb") as f:
                data = f.read()
            need = max((int(m.group(1)) + int(m.group(2)) for m in
                        re.finditer(rb'offset="(\d+)" size="(\d+)"', data)),
                       default=0)
        except (OSError, ValueError):
            continue
        if not need:
            continue
        if not os.path.isfile(binf):
            return (f"{base}.bin is missing, but {name} references "
                    f"{need:,} bytes of weights. Incomplete download or copy "
                    f"— delete the model directory and re-fetch it "
                    f"(install.ps1 / download-model.ps1).")
        have = os.path.getsize(binf)
        if have < need:
            return (f"{base}.bin is truncated: {have:,} bytes on disk but "
                    f"{name} expects at least {need:,}. Incomplete "
                    f"download or copy — delete the model directory and "
                    f"re-fetch it (install.ps1 / download-model.ps1).")
    return None


def _text_config(model_dir):
    """config.json for the language model — VLMs nest it under text_config."""
    with open(os.path.join(model_dir, "config.json")) as f:
        cfg = json.load(f)
    nested = cfg.get("text_config")
    return nested if isinstance(nested, dict) else cfg


LOAD_TIMES_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                               ".load-times.json")
# Gaps between keepalive lines, in seconds; the last value repeats forever.
# Front-loaded deliberately: the first line lands at 5s, because the question a
# user has at 5s ("is it doing anything at all?") is urgent and the question at
# 5 minutes ("is it still going?") is not. A flat interval has to choose between
# answering the first one late and spamming the second.
LOAD_HEARTBEAT_SCHEDULE = (5, 10, 15, 30)


def _load_time_key(model_dir, device_name):
    """Identity for a remembered load duration: this model on this device.

    Why: compile time is dominated by the model's size and the device's
    compiler, and the two vary independently — the same 30B takes minutes on
    an iGPU and seconds from a warmed OpenVINO cache, so a duration keyed on
    the model alone would mispredict badly on the other device.

    In: a model directory (any form) and a device name. Out: a stable string;
    the directory is basename'd so a junction and its target agree.
    """
    return f"{os.path.basename(os.path.normpath(str(model_dir)))}@{device_name}"


def _remembered_load_time(key):
    """Seconds the last successful load of this model+device took, or None.

    Why: OpenVINO's compile is one blocking native call with no progress
    callback, so a true percentage is not obtainable. The previous duration is
    the next best thing and turns "it has hung" into "it is 40% through" —
    the whole point of the heartbeat.

    In: a key from _load_time_key. Out: a float, or None when nothing has been
    recorded (first load, or the file is missing/corrupt — a bad file must not
    break loading, so every failure reads as None).
    """
    try:
        with open(LOAD_TIMES_FILE) as f:
            return json.load(f).get(key)
    except Exception:
        return None


def _record_load_time(key, seconds):
    """Persist how long a successful load took, for the next run's estimate.

    Why: without persistence the heartbeat can only ever count up, which is
    what makes a long load feel like a hang. Written after success only —
    timing a failed load would poison the estimate with a duration that ends
    in an exception.

    In: a key and elapsed seconds. Out: nothing; all errors are swallowed
    because failing to write a convenience file must never fail a load.
    """
    try:
        data = {}
        if os.path.exists(LOAD_TIMES_FILE):
            with open(LOAD_TIMES_FILE) as f:
                data = json.load(f)
        data[key] = round(seconds, 1)
        with open(LOAD_TIMES_FILE, "w") as f:
            json.dump(data, f, indent=2)
    except Exception:
        pass


class _LoadProgress:
    """Print a progress line every LOAD_HEARTBEAT_SEC while a load blocks.

    Why: a 15 GB model on an iGPU takes minutes inside a single uninterruptible
    native call that prints nothing. Users read silence as a hang and kill the
    server — the launcher's wait loop has the same problem from the outside.
    OpenVINO exposes no progress callback, so a true percentage is impossible;
    the honest substitute is elapsed time, turned into a percentage only when a
    previous run of this same model+device was timed.

    Deliberately a start/done pair rather than a context manager: the
    construction it wraps is a long if/elif tree, and re-indenting that to fit
    a `with` would be a large diff for no behavioural gain.

    In: device name and model dir. Out: nothing directly; done() records the
    elapsed time for next run's estimate, and must NOT be called on a failed
    load — a duration that ends in an exception would poison the estimate. The
    ticker is a daemon thread, so a load that dies hard cannot hold the process
    open.
    """

    def __init__(self, device_name, model_dir, still_loading=None):
        """Read any remembered duration for this model+device; start nothing yet.

        Why the split from start(): the caller builds this before the load
        begins but the clock must start at the load, not at construction —
        weight-integrity verification and the memory preflight run in between
        and would otherwise be counted into the estimate.

        In: device name, model dir, and an optional predicate the ticker polls
        to notice a load that died. Out: nothing; self.prior is None on a first
        load, which is what makes the ticker say so instead of inventing a
        percentage.
        """
        self.device_name = device_name
        self.key = _load_time_key(model_dir, device_name)
        self.prior = _remembered_load_time(self.key)
        self.started = None
        self._stop = threading.Event()
        # Second stop condition, because the construction this wraps can raise
        # and the caller's `except` is a level up in _load_in_background (which
        # sets status "error"). Without this the ticker would print forever
        # after a failed load.
        self._still_loading = still_loading or (lambda: True)

    def start(self):
        """Begin timing and start the ticker thread."""
        self.started = time.time()
        threading.Thread(target=self._tick, daemon=True).start()
        if self.prior:
            print(f"  [{self.device_name}] last load took {self.prior:.0f}s",
                  flush=True)

    def _tick(self):
        """Ticker body — one keepalive line per scheduled gap until stopped.

        Prints on every tick whether or not a prior duration is known: the
        keepalive is the point, the percentage is a bonus when we have the
        evidence for one.
        """
        idx = 0
        while True:
            gap = LOAD_HEARTBEAT_SCHEDULE[min(idx, len(LOAD_HEARTBEAT_SCHEDULE) - 1)]
            idx += 1
            if self._stop.wait(gap):
                return
            if not self._still_loading():
                return
            elapsed = time.time() - self.started
            if self.prior:
                pct = min(99, int(elapsed / self.prior * 100))
                print(f"  [{self.device_name}] still loading... {elapsed:.0f}s "
                      f"(~{pct}% of last run's {self.prior:.0f}s)", flush=True)
            else:
                print(f"  [{self.device_name}] still loading... {elapsed:.0f}s "
                      f"(first load of this model - timing it for next time)",
                      flush=True)

    def done(self):
        """Stop the ticker and remember the duration. Call only on success."""
        self._stop.set()
        if self.started is not None:
            elapsed = time.time() - self.started
            _record_load_time(self.key, elapsed)
            print(f"  [{self.device_name}] loaded in {elapsed:.0f}s", flush=True)

    def abort(self):
        """Stop the ticker without recording — for a load that raised."""
        self._stop.set()


# The web UI's "No-think" checkbox prepends this as a system message
# (static/js/app.js NO_THINK_PROMPT). Matched on a distinctive fragment rather
# than the whole string so a reworded prompt does not silently stop matching.
NO_THINK_MARKER = "Reasoning strength: minimal"

# Agent side requests that want an answer, not reasoning. OpenCode's session
# title request opens its system prompt with this sentence [OBSERVED
# 2026-09-24, opencode 1.18.32, captured request body]; it is sent before the
# task's real first turn and holds the slot lock while it runs, so a thinking
# model delays the actual work by however long it muses about a title --
# 735 tokens / ~85 s on Qwen3-14B on a 140V [OBSERVED 2026-09-23].
SIDE_REQUEST_MARKERS = ("You are a title generator. You output ONLY a thread title.",)


def _no_think_requested(raw_messages):
    """True when the caller asked for no reasoning preamble, or never needed one.

    Why a prose sniff and not a flag: the request arrives as an OpenAI-shaped
    body with no field for this, and the web UI has been sending the prose
    since before the native switch was reachable. Detecting it server-side is
    what lets the prose keep working for clients while the real switch does
    the work. The same sniff catches known agent side requests
    (SIDE_REQUEST_MARKERS): nobody reads a title's reasoning, and it queues
    the real turn behind it.

    In: the raw message list. Out: bool; only `system` messages are examined,
    so a user quoting the phrase cannot disable thinking by accident, and
    non-string content (parts lists) never matches.
    """
    for msg in raw_messages:
        if msg.get("role") != "system":
            continue
        content = msg.get("content")
        if not isinstance(content, str):
            continue
        if NO_THINK_MARKER in content or any(m in content for m in SIDE_REQUEST_MARKERS):
            return True
    return False


def _apply_thinking_switch(history, raw_messages):
    """Set enable_thinking=false on the history when no-think was asked for.

    Why: prose cannot turn thinking off. A chat template that has already
    emitted '<think>' has opened the channel before the model writes a token,
    so the best a polite instruction achieves is a shorter ramble — Qwen3.8
    was observed answering "Constraint 3: Reasoning strength: minimal" from
    *inside* its reasoning. `enable_thinking=false` forecloses the channel
    structurally ('<think>\\n\\n</think>' pre-closed), and SmolLM3, Qwen3 and
    Qwen3.8 templates all honour it.

    This matters most on a side-request: a thinking model given a small budget
    can spend all of it reasoning and return EMPTY content — SmolLM3-3B on
    NPU 4 did exactly that for OpenCode's title request, 3/3 deterministic.

    The prose is deliberately left in the history as well, because for Muse
    Glimmer it IS the native control and works; removing it would regress that
    model to fix the others.

    In: an ovg.ChatHistory already populated, and the raw messages. Out:
    nothing; the history is mutated. A runtime without set_extra_context (pre
    2026.3) is left alone rather than raising — the prose still reaches the
    model, which is the old behaviour.
    """
    if not _no_think_requested(raw_messages):
        return
    if not hasattr(history, "set_extra_context"):
        return
    try:
        history.set_extra_context({"enable_thinking": False})
    except Exception:
        pass   # a template that rejects the kwarg must not fail the request


TUNING_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                           "model-tuning.json")
_TUNING_CACHE = {}


def _model_family(model_dir):
    """The model_type from config.json — the key model-tuning.json is written on.

    Why model_type and not the directory name: it is intrinsic to the export, so
    renaming a model cannot silently change which tuning applies, and it is
    family-level, which is how these failures actually cluster (every phi3 has
    the repetition-penalty ceiling, not just the one we measured).

    In: a model directory. Out: the string, or None when config.json is absent
    or unreadable — a model with no family gets no tuning, which is the safe
    default. A VLM's language model is read through text_config, matching
    _kv_bytes_per_token; note phi3 and phi3_v are DIFFERENT families.
    """
    try:
        cfg = _text_config(model_dir)
        return cfg.get("model_type")
    except Exception:
        return None


def _tuning_for(model_dir):
    """Measured generation limits for this model's family, or {}.

    Why a file and not code: these are empirical facts — a run produced them —
    and they have to be editable without a release. Why not per-model: the
    failures are family traits, and a per-model table would need a row for every
    export of the same architecture.

    In: a model directory. Out: the family's dict from model-tuning.json, or an
    empty dict when the file is missing, malformed, or has no entry. Every
    failure path returns {} on purpose: a tuning file that cannot be read must
    degrade to "no limits", never to a startup error.
    """
    fam = _model_family(model_dir)
    if not fam:
        return {}
    if TUNING_FILE not in _TUNING_CACHE:
        try:
            with open(TUNING_FILE, encoding="utf-8") as f:
                _TUNING_CACHE[TUNING_FILE] = json.load(f).get("families", {})
        except Exception:
            _TUNING_CACHE[TUNING_FILE] = {}
    return _TUNING_CACHE[TUNING_FILE].get(fam, {})


def _apply_tuning(gen, slot):
    """Clamp a request's generation config to what this model family tolerates.

    Why clamp rather than trust the caller: the caller is often us. The web UI
    sent repetition_penalty 1.1 to every model for three months because it broke
    thinking-loops on one, and it silently destroyed the Phi-3 family on long
    output — bad text raises nothing, so nobody found it until someone read the
    output. A ceiling enforced at the server holds no matter which surface or
    client asks.

    Only ever LOWERS a value. A caller asking for less than the ceiling gets
    what they asked for.

    In: a GenerationConfig about to be used, and the slot it will run on. Out:
    nothing; gen is mutated in place. Logs once per slot per knob so a clamp is
    visible without spamming a per-token path.
    """
    t = _tuning_for(getattr(slot, "model_dir", "") or "")
    if not t:
        return
    cap = t.get("repetition_penalty_max")
    if cap is not None and getattr(gen, "repetition_penalty", 1.0) > cap:
        asked = gen.repetition_penalty
        gen.repetition_penalty = cap
        seen = getattr(slot, "_tuning_logged", set())
        if "repetition_penalty" not in seen:
            seen.add("repetition_penalty")
            slot._tuning_logged = seen
            print(f"  [{slot.device_name}] repetition_penalty {asked} -> {cap} "
                  f"({_model_family(slot.model_dir)}: {t.get('note', 'model-tuning.json')})",
                  flush=True)


def _kv_bytes_per_token(model_dir):
    """KV-cache bytes per token from config.json geometry (K+V, fp16).

    E.g. Qwen2.5-Coder-7B (28 layers x 4 KV heads x 128 head-dim) ≈ 57 KB/tok;
    Qwen3-Coder-30B ≈ 96 KB/tok. None when the geometry can't be read.

    VLM configs nest the language model under "text_config" (the top level
    holds only the vision/text split), so read through that when present —
    otherwise every VLM silently skipped the KV half of the preflight.
    """
    try:
        cfg = _text_config(model_dir)
        layers = cfg["num_hidden_layers"]
        heads = cfg["num_attention_heads"]
        kv_heads = cfg.get("num_key_value_heads") or heads
        head_dim = cfg.get("head_dim") or cfg["hidden_size"] // heads
        return 2 * layers * kv_heads * head_dim * 2
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Model introspection (--scan)
# ---------------------------------------------------------------------------

def _flatten_rt_info(elem, prefix=""):
    """Flatten <a><b value="x"/></a> into {"a/b": "x"}."""
    out = {}
    for child in elem:
        key = prefix + child.tag
        if child.get("value") is not None:
            out[key] = child.get("value")
        out.update(_flatten_rt_info(child, key + "/"))
    return out


def read_ir_rt_info(model_dir):
    """Model-level <rt_info> from the IR .xml — the authoritative record of
    how a model was exported: nncf weight-compression mode and group size,
    plus the OpenVINO / optimum-intel / transformers versions that built it.
    Believe this over the directory name, which can say anything.

    Read from the tail of the file. The .xml holds the graph (tens of MB on a
    large model) and the model-level block is the last <rt_info> in it —
    per-node ones live inside <layers>, which precedes <edges> and the
    trailing block.

    In: a model directory. Out: flat {"a/b": "x"} dict; {} when no IR is
    found or the block is unparseable. Covers LLM, VLM and Whisper exports
    (the encoder IR carries the same block), so ir_runtime_mismatch can
    gate every slot type.
    """
    for base in ("openvino_model", "openvino_language_model",
                 "openvino_encoder_model"):
        xml = os.path.join(model_dir, base + ".xml")
        if not os.path.isfile(xml):
            continue
        try:
            with open(xml, "rb") as f:
                f.seek(max(0, os.path.getsize(xml) - 262144))
                tail = f.read()
            start = tail.rfind(b"<rt_info>")
            end = tail.rfind(b"</rt_info>")
            if start == -1 or end <= start:
                return {}
            fragment = tail[start:end + len(b"</rt_info>")]
            return _flatten_rt_info(ET.fromstring(fragment))
        except (OSError, ET.ParseError):
            return {}
    return {}


def _runtime_pair(version):
    """(major, minor) from an OpenVINO version string, or None.

    Why: the toolchain generation is what decides whether an IR is readable,
    and both the installed runtime ("2026.4.0-22959-...") and an IR's
    Runtime_version ("2026.4.0-22959-...-releases/2026/4") lead with it.
    Compare numerically: "2026.10" sorts before "2026.4" as a string.

    In: any string or None. Out: tuple of two ints, or None when the string
    does not start with digits.digits.
    """
    m = re.match(r"\s*(\d+)\.(\d+)", version or "")
    return (int(m.group(1)), int(m.group(2))) if m else None


def ir_runtime_mismatch(model_dir, installed=None, rt=None):
    """Refuse an IR exported by a newer OpenVINO than the one installed.

    Why: a newer IR on an older runtime does not fail, it takes the process
    down in native code with no message [OBSERVED 2026-09-23, 258V laptop:
    Intel's 2026.4-built gemma-4-E4B int8 under 2026.3.1, GPU and CPU alike,
    bare openvino_genai; and 2026-08-30, Qwen3.8 main-branch IR under
    2026.3.0]. Every Hub model Intel rebuilds is exposed, so this is a floor
    on the runtime itself rather than a per-model guard. Major.minor is the
    toolchain generation; patch releases have not been seen to matter
    [INFERRED] — a 2026.3.1 IR loading on 2026.3.0 would confirm it.

    A check, never an upgrade: reaching into someone's venv is what
    TODONT.md rules out for the nightly stack, and the same holds here.

    In: model dir; `installed` overrides openvino.__version__ (tests);
    `rt` reuses an already-read rt_info. Out: a message naming the two
    versions and the pip line, or None when the IR is not newer, either
    version is unreadable, or --ignore-ir-version is set. Unreadable means
    pass: an IR with no Runtime_version is older than this convention, and
    a runtime that will not import fails loudly on its own.
    """
    if IGNORE_IR_VERSION:
        return None
    rt = read_ir_rt_info(model_dir) if rt is None else rt
    ir_ver = rt.get("Runtime_version")
    if installed is None:
        try:
            import openvino as _ov
            installed = _ov.__version__
        except Exception:
            return None
    ir_pair, inst_pair = _runtime_pair(ir_ver), _runtime_pair(installed)
    if not ir_pair or not inst_pair or ir_pair <= inst_pair:
        return None
    return (f"this IR was exported with OpenVINO {ir_ver} but the installed "
            f"runtime is {installed}. A newer IR takes the older runtime down "
            f"in native code with no error message, so NoLlama refuses it. "
            f"Fix: pip install -U openvino openvino-genai openvino-tokenizers "
            f"(or re-run install.ps1). To try anyway: --ignore-ir-version")


def _count_sdpa_ops(model_dir):
    """Count fused ScaledDotProductAttention nodes in a model's language IR.

    Why: the continuous-batching backend is built by rewriting those nodes
    (`SDPAToPagedAttention`), so an export that traced attention decomposed
    into matmul+softmax has nothing to rewrite and silently loses prefix
    caching. Nothing in a model's name, size, precision or geometry reveals
    which one you got, so the failure only ever surfaced at load time --
    reading it here lets --scan say so before a download is spent.
    optimum-intel pins the attention implementation only for models in
    `FORCE_ATTN_MODEL_CLASSES`; everything else takes whatever the export
    environment resolved to (openvino.genai#4343).

    Only the *language* model counts. A VLM's vision tower can be fused while
    its language model is not, which is exactly the shape of Intel's
    `gemma-4-E4B-it-int8-ov` [OBSERVED 2026-08-21, Arc Pro B60 / OpenVINO
    2026.3: 0 SDPA ops in the language model, 32 in the vision tower].

    In: a model directory. Out: an int count, or None when no top-level IR is
    readable. **Zero is a real answer** meaning "cannot cache" -- callers must
    not conflate it with None.
    """
    needle = b'type="ScaledDotProductAttention"'
    for base in ("openvino_model", "openvino_language_model"):
        xml = os.path.join(model_dir, base + ".xml")
        if not os.path.isfile(xml):
            continue
        try:
            count, carry = 0, b""
            with open(xml, "rb") as f:
                while True:
                    chunk = f.read(1 << 20)
                    if not chunk:
                        break
                    buf = carry + chunk
                    count += buf.count(needle)
                    # Keep needle-1 bytes so a match split across the read
                    # boundary is still seen; too short to hold a whole
                    # needle, so nothing is counted twice.
                    carry = buf[-(len(needle) - 1):]
            return count
        except OSError:
            return None
    return None


def weight_precision(model_dir, rt=None):
    """Human-readable weight precision, read from the IR's own nncf record.

    A directory called -int4-ov can contain anything; this is what the
    weights actually are.
    """
    rt = read_ir_rt_info(model_dir) if rt is None else rt
    mode = rt.get("nncf/weight_compression/mode")
    if not mode:
        try:
            with open(os.path.join(model_dir, "config.json")) as f:
                cfg = json.load(f)
            dtype = cfg.get("dtype") or cfg.get("torch_dtype")
            return f"{dtype} (weights not compressed)" if dtype else "unknown"
        except Exception:
            return "unknown"

    bits = ("INT4" if "int4" in mode else
            "INT8" if "int8" in mode else
            "FP8" if "f8" in mode or "fp8" in mode else mode)
    detail = []
    if mode.endswith("_sym"):
        detail.append("symmetric")
    elif mode.endswith("_asym"):
        detail.append("asymmetric")
    group_size = rt.get("nncf/weight_compression/group_size")
    if group_size == "-1":
        detail.append("channel-wise")
    elif group_size:
        detail.append(f"group size {group_size}")
    label = bits + (f" ({', '.join(detail)})" if detail else "")

    ratio = rt.get("nncf/weight_compression/ratio")
    try:
        # ratio < 1 means only that fraction of layers got the low-bit
        # treatment and the rest fell back to backup_mode — a mixed model
        # that a folder name would report as plain "int4".
        if ratio and float(ratio) < 1.0:
            backup = rt.get("nncf/weight_compression/backup_mode", "int8")
            label += f", {float(ratio) * 100:.0f}% of layers (rest {backup})"
    except ValueError:
        pass
    if rt.get("nncf/weight_compression/awq") == "True":
        label += " +AWQ"
    if rt.get("nncf/weight_compression/scale_estimation") == "True":
        label += " +scale-estimation"
    return label


def describe_model(model_dir):
    """Everything NoLlama can determine about a model directory from its own
    files, with no user input.

    The one thing the files do NOT record is the variant: config.json has no
    _name_or_path, and e.g. Qwen3-Coder-Next and Qwen3-Next-Instruct are
    identical in architecture and geometry. So the directory name stays the
    carrier of the variant — which is why resolve_display_name() must respect
    a rename (#19).
    """
    name, why = resolve_display_name(model_dir)
    rt = read_ir_rt_info(model_dir)
    try:
        with open(os.path.join(model_dir, "config.json")) as f:
            cfg = json.load(f)
    except Exception:
        cfg = {}
    try:
        # Geometry lives under text_config on a VLM.
        geo = _text_config(model_dir)
    except Exception:
        geo = cfg

    if cfg.get("model_type") == "whisper":
        kind = "Whisper (speech-to-text)"
    elif is_vlm(model_dir):
        kind = "VLM (vision + text)"
    else:
        kind = "LLM (text)"

    return {
        "path": os.path.abspath(model_dir),
        "name": name,
        "name_source": why,
        "kind": kind,
        "architecture": (cfg.get("architectures") or [None])[0],
        "model_type": cfg.get("model_type"),
        "layers": geo.get("num_hidden_layers"),
        "context": geo.get("max_position_embeddings"),
        "experts": geo.get("num_experts") or geo.get("num_local_experts"),
        "experts_active": geo.get("num_experts_per_tok"),
        "precision": weight_precision(model_dir, rt),
        "size_bytes": _dir_size_bytes(model_dir),
        "kv_per_token": _kv_bytes_per_token(model_dir),
        "integrity": _verify_weights_integrity(model_dir),
        "openvino_version": rt.get("Runtime_version"),
        "optimum_intel_version": rt.get("optimum/optimum_intel_version"),
        "transformers_version": rt.get("optimum/transformers_version"),
        "sdpa_ops": _count_sdpa_ops(model_dir),
    }


def _is_model_dir(path):
    """True when the directory holds an OpenVINO model (any top-level IR).

    In: a directory path. Out: bool — matches LLM (openvino_model.xml),
    VLM (openvino_language_model.xml) and Whisper (openvino_encoder_model.xml)
    exports alike.
    """
    return any(os.path.isfile(os.path.join(path, f)) for f in
               ("openvino_model.xml", "openvino_language_model.xml",
                "openvino_encoder_model.xml"))


def _model_dirs_under(path, depth):
    """Model directories at or below `path`, searching `depth` levels down."""
    if not os.path.isdir(path):
        return []
    if _is_model_dir(path):
        return [path]
    if depth <= 0:
        return []
    found = []
    try:
        for entry in sorted(os.listdir(path)):
            sub = os.path.join(path, entry)
            if os.path.isdir(sub) and not entry.startswith("."):
                found.extend(_model_dirs_under(sub, depth - 1))
    except OSError:
        pass
    return found


def scan_models(paths):
    """Print what NoLlama actually sees in each model directory.

    The alternative to this was a --model-name override flag, which needs
    knowledge a user shouldn't have to have (#19). This answers "what have I
    got, and what will it be called?" from the files on disk, so the answer
    comes from the machine rather than from documentation.
    """
    searched = [os.path.normpath(os.path.expanduser(p)) for p in
                (paths or [SCRIPT_DIR, "~/models"])]
    # One model reached by several paths (install.ps1 links model/ at a
    # directory in ~/models) is one model — report it once, listing the
    # aliases, rather than twice as if there were two copies.
    dirs, aliases = [], {}
    for path in searched:
        for d in _model_dirs_under(path, depth=2):
            real = os.path.realpath(d)
            if real in aliases:
                if d not in aliases[real]:
                    aliases[real].append(d)
                continue
            aliases[real] = []
            dirs.append(d)

    print("  NoLlama model scan\n")
    if not dirs:
        print("  No OpenVINO models found in:")
        for path in searched:
            print(f"    {path}")
        print("\n  A model directory is one holding openvino_model.xml + .bin.")
        print("  Fetch one with:  .\\download-model.ps1 <hf-repo-id>")
        return

    for directory in dirs:
        info = describe_model(directory)
        print(f"  {info['path']}")
        for alias in aliases.get(os.path.realpath(directory), []):
            print(f"    (also reachable as {alias})")
        print(f"    Name in API/UI : {info['name']}"
              f"      (from {info['name_source']})")
        print(f"    Kind           : {info['kind']}")
        arch = info["architecture"] or info["model_type"] or "unknown"
        if info["model_type"] and info["architecture"]:
            arch += f" / {info['model_type']}"
        print(f"    Architecture   : {arch}")
        print(f"    Weights        : {info['precision']}", end="")
        if info["size_bytes"]:
            print(f"   {info['size_bytes'] / (1 << 30):,.1f} GB on disk")
        else:
            print()
        if info["experts"]:
            active = info["experts_active"] or "?"
            print(f"    MoE            : {info['experts']} experts, "
                  f"{active} active per token")
        geometry = []
        if info["layers"]:
            geometry.append(f"{info['layers']} layers")
        if info["context"]:
            geometry.append(f"{info['context']:,}-token context")
        if info["kv_per_token"]:
            geometry.append(f"{info['kv_per_token'] / 1024:,.0f} KB/token KV")
        if geometry:
            print(f"    Geometry       : {', '.join(geometry)}")
        built = [v for v in (
            f"OpenVINO {info['openvino_version']}" if info["openvino_version"] else None,
            f"optimum-intel {info['optimum_intel_version']}" if info["optimum_intel_version"] else None,
            f"transformers {info['transformers_version']}" if info["transformers_version"] else None,
        ) if v]
        if built:
            print(f"    Exported with  : {', '.join(built)}")
        if not info["kind"].startswith("Whisper") and info["sdpa_ops"] is not None:
            if info["sdpa_ops"] == 0:
                print("    Prefix caching : NO — no fused SDPA op in the language "
                      "model, so the")
                print("                     caching backend cannot be built and this "
                      "IR runs on")
                print("                     the plain pipeline. An export defect — "
                      "re-export fixes it.")
            else:
                print(f"    Prefix caching : yes — {info['sdpa_ops']} fused SDPA ops")
        if info["kind"].startswith("LLM"):
            print(f"    Agent mode     : tool calling on GPU/CPU; never on NPU "
                  f"(hard prompt cap)")
        if info["integrity"]:
            print(f"    PROBLEM        : {info['integrity']}")
        else:
            print(f"    Integrity      : weights complete")
        print()

    print("  To change the name shown in the UI and requested by clients,")
    print("  rename the model directory — that name is what NoLlama uses.")


# ---------------------------------------------------------------------------
# Response extraction
# ---------------------------------------------------------------------------

def extract_text(result):
    """Extract text from an openvino_genai generate result."""
    if isinstance(result, str):
        return result.strip()
    for attr in ("texts", "text", "output_text", "response"):
        if hasattr(result, attr):
            val = getattr(result, attr)
            if isinstance(val, (list, tuple)):
                return val[0].strip() if val else ""
            return val.strip()
    return str(result).strip()


def extract_perf(result):
    """Pull (ttft_ms, gen_ms) off a genai result. Returns (None, None) when the
    build or pipeline doesn't provide perf_metrics — never raises.
    """
    pm = getattr(result, "perf_metrics", None)
    if pm is None:
        return None, None
    try:
        return pm.get_ttft().mean, pm.get_generate_duration().mean
    except Exception:
        return None, None


def extract_usage(result, usage):
    """Copy the runtime's own token counts off a genai result into `usage`.

    Why the runtime and not a tokenizer pass of our own: it counts what the
    model actually consumed — the chat-template render, and on a VLM the
    image tokens — which no re-tokenization of the request text reproduces.
    [OBSERVED 2026-09-29, genai 2026.4.0.0-3407, CPU and B60] perf_metrics
    reports both counts on the plain and scheduler_config pipelines, LLM and
    VLM, streamed or not; a streamed call's return value carries them too.
    The streamer's chunk count is NOT a token count (22 chunks for 24 tokens
    in the same probe), which is why the SSE paths prefer this.

    In: a genai result (or None) and the request's usage dict, or None when
    the caller did not ask. Out: nothing; fills `prompt_tokens` and
    `completion_tokens` only when perf_metrics exists and reports a
    positive input count, so a runtime without them leaves the dict
    untouched rather than writing zeros. Never raises.
    """
    if usage is None or result is None:
        return
    pm = getattr(result, "perf_metrics", None)
    if pm is None:
        return
    try:
        n_in, n_out = pm.get_num_input_tokens(), pm.get_num_generated_tokens()
    except Exception:
        return
    if n_in > 0:
        usage["prompt_tokens"], usage["completion_tokens"] = int(n_in), int(n_out)
        # The reused prefix, when the runtime reports it [OBSERVED 2026-12-08,
        # B60, genai 2026.5.0.0-3636, prefix caching on: Qwen2.5-VL-3B (VLM)
        # 0 cold, then 4544 of 4558 on a repeat, block-aligned; SmolLM3-3B
        # (LLM, ChatHistory) 0, then 3312 of 3314]. genai 2026.4.1 has no
        # such method, and then the key stays absent rather than 0, because
        # 0 would claim a cache miss nobody measured.
        hit = getattr(pm, "get_num_prefix_cache_hit_tokens", None)
        if hit is not None:
            try:
                usage["cached_tokens"] = int(hit())
            except Exception:
                pass


def usage_block(usage):
    """The OpenAI `usage` object for a request's collected counts.

    Why -1 survives as the fallback: the field is required by the schema,
    and a runtime that reports nothing (the NPU is unprobed) must not claim
    a zero-token prompt. Clients that do arithmetic on usage should see an
    obvious sentinel rather than a plausible lie.

    `prompt_tokens_details.cached_tokens` is OpenAI's field for the reused
    prompt prefix, and clients' meters read it there (nopilot, 2026-12-08:
    showed "0 cached" against a working cache). It appears only when the
    runtime reported a count (extract_usage), never as an invented 0.

    In: the dict extract_usage filled, possibly empty or
    None. Out: {prompt_tokens, completion_tokens, total_tokens}, plus
    prompt_tokens_details when a cache count exists; -1 in every count
    field unless both counts are present.
    """
    usage = usage or {}
    p, c = usage.get("prompt_tokens"), usage.get("completion_tokens")
    if p is None or c is None:
        return {"prompt_tokens": -1, "completion_tokens": -1, "total_tokens": -1}
    block = {"prompt_tokens": p, "completion_tokens": c, "total_tokens": p + c}
    if usage.get("cached_tokens") is not None:
        block["prompt_tokens_details"] = {"cached_tokens": usage["cached_tokens"]}
    return block


def ollama_counts(usage, chunks=None):
    """The Ollama `prompt_eval_count` / `eval_count` fields for a request.

    Why a twin of usage_block rather than one builder: the two surfaces
    disagree on what "unknown" looks like. OpenAI's schema requires the
    field, hence -1; Ollama's response simply omits a count it does not
    have, so a missing number stays missing here rather than becoming -1
    that an Ollama client would add up. `chunks` keeps the old streaming
    behaviour as the fallback: an eval_count from the streamer's chunk
    count undercounts (see extract_usage) but has always been sent there.

    In: the request's usage dict (possibly empty or None) and, on a
    streamed path, the number of chunks it yielded. Out: a dict to merge
    into the final frame — both counts from the runtime when it reported
    them, else {"eval_count": chunks}, else {} on a non-streamed path.
    """
    usage = usage or {}
    p, c = usage.get("prompt_tokens"), usage.get("completion_tokens")
    if p is not None and c is not None:
        return {"prompt_eval_count": p, "eval_count": c}
    return {} if chunks is None else {"eval_count": chunks}


def _usage_frame(completion_id, created, model, usage):
    """The final SSE chunk for a stream whose client set include_usage.

    Why a shared builder: _sse_stream and _sse_tool_stream both end with it,
    and the shape (empty `choices`, same id/created/model as the other
    chunks) is what clients key on — two hand-written copies would drift.

    In: the stream's ids, the model name and its usage dict. Out: one
    `data: ...` SSE line; usage falls back to -1 per usage_block.
    """
    return "data: " + json.dumps({
        "id": completion_id, "object": "chat.completion.chunk",
        "created": created, "model": model,
        "choices": [], "usage": usage_block(usage),
    }) + "\n\n"


def _is_poisoned_context_error(e):
    """Is this the GPU error after which the driver context cannot be trusted?

    Why: `CL_OUT_OF_RESOURCES` is not an ordinary throw. OpenVINO's message
    says a driver bug may hang any subsequent OpenCL call, and the field
    confirms it [OBSERVED 2026-09-12, issue #38: the slot never recovered
    without a process restart, and once needed a reboot]. Every other
    generate error leaves the slot usable; this one must take it out of
    service, so the check lives in one place.

    In: any exception. Out: True only for that OpenCL error text.
    """
    return "CL_OUT_OF_RESOURCES" in str(e)


def explain_genai_error(e, slot=None):
    """Map opaque OpenVINO GenAI runtime errors to actionable messages.
    Pass the serving slot when available — some hints cite its config."""
    msg = str(e)
    if "unfinished GenerationStatus" in msg or "did not fit in the available cache budget" in msg:
        # Continuous-batching scheduler couldn't fit the sequence in the KV
        # pool (seen with 30B-class models + big agent prompts, issue #21).
        # The second wording is what current runtimes raise instead:
        # "Request 0 was dropped by the scheduler because it did not fit in
        # the available cache budget" [OBSERVED 2026-12-08, B60, genai
        # 2026.4.1.0-3408 and 2026.5.0.0-3636, an 8-block pool and a long
        # prompt]. It names cache_size, a genai knob; ours is --cache-size-gb.
        pool = getattr(slot, "kv_pool_gb", 0) or PROMPT_CACHE_GB
        cur = f" (currently {pool} GB)" if pool else ""
        return (f"{msg} — likely the KV-cache pool is too small for this "
                f"prompt: raise --cache-size-gb{cur}")
    if "dynamic shape" in msg and "[GPU]" in msg:
        # GPU plugin limitation, not a loading conflict: some optimum-exported
        # graphs (e.g. Muse Glimmer's inputs_embeds LM) keep shapes dynamic in
        # ways the GPU plugin can't execute. Observed on Xe-LPG (285K iGPU).
        return (f"{msg} — the OpenVINO GPU plugin cannot run this model's "
                f"dynamic-shape graph on this GPU; serve it with --device CPU")
    if "AUTO_DETECT" in msg and (slot is None or slot.device_name == "NPU"):
        # NPU compiler-in-plugin couldn't resolve the default platform.
        # Gated on the slot because "AUTO_DETECT" is an OpenVINO-wide token:
        # a GPU-side message that merely mentions it must not collect NPU
        # advice (slot is None only for callers with no slot to hand us).
        # NoLlama pins NPU_PLATFORM from DEVICE_ARCHITECTURE (or --npu-platform)
        # so this path shouldn't trigger on current drivers; if it does,
        # the override is the fix. Must precede the generic "Compilation
        # failed" NPU branch below — the real error contains both strings.
        return (f"{msg} — the NPU compiler could not resolve the default "
                f"platform (AUTO_DETECT). NoLlama pins NPU_PLATFORM from "
                f"DEVICE_ARCHITECTURE; pass --npu-platform <arch> (e.g. 3720 "
                f"for Meteor Lake / Arrow Lake, 4000 for Lunar Lake) to set "
                f"it explicitly.")
    if "Compilation failed" in msg and ("NPU" in msg or "ZE_RESULT" in msg or "vpux" in msg):
        # NPU (vpux) compiler rejected the model — a model/driver-combination
        # problem, not a busy device (issue #20). Known trigger: an INT4
        # node-naming bug in older compilers (openvino#29823); also models
        # beyond the NPU envelope (>8B params).
        return (f"{msg} — the NPU compiler could not compile this model. "
                f"Usual causes: NPU driver too old for this model's INT4 "
                f"layout (update the Intel NPU driver; on Linux the "
                f"intel-npu-driver + compiler versions must match), or the "
                f"model is beyond the NPU envelope (proven NPU models are "
                f"INT4-CW, 8B params or less). Try an NPU model from the "
                f"install menu, or run this model on GPU/CPU instead.")
    if _is_poisoned_context_error(e):
        # OpenVINO's own text under this error says the driver bug leaves any
        # later OpenCL call liable to hang. A user confirmed it [OBSERVED
        # 2026-09-12, Arc 140T, issue #38]: after this the slot never
        # recovers, a NoLlama restart is needed, sometimes a reboot. No
        # pipeline-level reset can help, so say the true remedy up front.
        return (f"{msg} — the GPU driver's OpenCL context is poisoned and this slot "
                f"is out of service: restart NoLlama; if it recurs, reboot (Windows + "
                f"Intel driver uptime is a known factor). Before restarting, lower "
                f"--cache-size-gb or raise the iGPU's Shared GPU Memory Override so "
                f"the pool and the weights fit with headroom")
    if "Exceeded max size of memory object allocation" in msg:
        # One buffer over the device's PER-ALLOCATION cap — not "out of
        # memory": the device can hold it, no single object may be that big.
        # On the plain (non-CB) VLM path the largest such buffer is the dense
        # [1, 1, S, S] attention mask, so the real ceiling is a prompt
        # length, and it moves as the SQUARE of that length — which is why a
        # model that is fine at 60k tokens dies at 67k.
        # [OBSERVED 2026-09-01, Arc 140T iGPU, gemma-4-E4B int8: requested
        # 4,490,608,144 = 67,012**2 for a 67,012-token prompt against a
        # 4,294,959,104 cap. Reported in issue #24.]
        req = re.search(r"requested (\d+) bytes", msg)
        shape = ""
        if req:
            n = int(req.group(1))
            root = math.isqrt(n)
            if root * root == n:
                shape = (f" The {n:,} bytes is exactly {root:,}x{root:,} — a "
                         f"dense attention mask for a {root:,}-token prompt, "
                         f"so this is a prompt-length limit that grows as the "
                         f"square of the prompt.")
        return (f"{msg} — one buffer exceeded this GPU's per-allocation cap "
                f"(the device has the memory; no single object may be that "
                f"large).{shape} Remedies, cheapest first: send a shorter "
                f"prompt; keep prefix caching on, whose chunked prefill never "
                f"builds the full-sequence buffer (a model exported with "
                f"attention decomposed cannot use it — see docs/MODELS.md); "
                f"or restart with --gpu-large-alloc to lift the cap for this "
                f"model, which costs load time.")
    if "Could not find a model in the directory" in msg:
        # read_model() found neither openvino_model.xml nor
        # openvino_language_model.xml — usually an interrupted download that
        # left the big .bin without its .xml descriptor (issue #17).
        return (f"{msg} — the directory has no openvino_model.xml / "
                f"openvino_language_model.xml. Incomplete download or "
                f"conversion? If the directory is a link, check the link "
                f"target's contents; re-run install.ps1 or download-model.ps1 "
                f"to repair.")
    return msg


# ---------------------------------------------------------------------------
# Tool calling (function calling) — Qwen3-Coder native format
#
# VS Code Copilot Chat sends tool definitions in the request `tools` array and
# expects structured `tool_calls` back. OpenVINO GenAI applies the model's chat
# template but gives us no hook to pass `tools` through it, so we render the
# specs into a system prompt ourselves (the way Qwen3-Coder was trained) and
# parse the model's emitted calls back into OpenAI shape.
#
# Qwen3-Coder emits calls as:
#   <tool_call>
#   <function=NAME>
#   <parameter=KEY>
#   VALUE
#   </parameter>
#   </function>
#   </tool_call>
# ---------------------------------------------------------------------------

_FUNCTION_OPEN_RE = re.compile(r"<function=([^>\s]+)\s*>")
# A block that opens with the tool's name as its own tag ('<bash>' where
# '<function=bash>' belongs). Muse Glimmer wrote one at an agent-probe step
# [OBSERVED 2026-12-09, B60, --debug raw dump]. _xml_calls takes it only
# inside a <tool_call> and only for a declared tool.
_BARE_TOOL_TAG_RE = re.compile(r"<([A-Za-z_][\w.\-]*)>")
_ORPHAN_TAG_RE = re.compile(r"</(?:function|tool_call)>\s*|<tool_call>\s*")
_ANY_TAG_RE = re.compile(r"</?[A-Za-z_][^<>\n]*>")
_PARAM_OPEN_RE = re.compile(r"<parameter=([^>\s]+)\s*>")
# Where a call's parameter list continues or ends (_xml_params).
_PARAM_STEP_RE = re.compile(
    r"<parameter=([^>\s]+)\s*>|</function>|</?tool_call>|<function=")
_PARAM_TAG_RE = re.compile(r"<parameter=[^>\s]+\s*>|</parameter>")
# What may follow a </parameter> that really ends a parameter: the next tag,
# or the end of the text. Inside a source file it is usually a quote.
_AFTER_PARAM_RE = re.compile(r"\s*(?:<parameter=|<function=|<tool_call>|</|\Z)")
# A run of nothing but closing tags, stray openers and whitespace (_junk_tail).
_JUNK_RUN_RE = re.compile(r"(?:</[\w:.\-]{1,40}>|<tool_call>|\s)+")
# Muse Glimmer ATEM protocol (see the model's chat_template.jinja)
_ATEM_BLOCK_RE = re.compile(
    r"<atem:function_calls>\s*(.*?)\s*</atem:function_calls>", re.DOTALL)
_ATEM_INVOKE_RE = re.compile(
    r'<atem:invoke name="([^"]+)"\s*>(.*?)</atem:invoke>', re.DOTALL)
_ATEM_PARAM_RE = re.compile(
    r'<atem:parameter name="([^"]+)"\s*>(.*?)</atem:parameter>', re.DOTALL)

# Other model families emit their own native tool-call syntax. A small model
# often ignores our Qwen3-Coder system prompt and falls back to whatever it was
# trained on, so we recognize those too:
#   Mistral   : [TOOL_CALLS][{"name": ..., "arguments": {...}}, ...]
#   Llama 3.x : <|python_tag|>{"name": ..., "parameters": {...}}  (';'-separated)
#   DeepSeek  : <｜tool▁calls▁begin｜><｜tool▁call▁begin｜>function<｜tool▁sep｜>NAME
#               ```json\n{...}\n```<｜tool▁call▁end｜><｜tool▁calls▁end｜>
#   LFM2.5    : <|tool_call_start|>[name(arg='v', n=1)]<|tool_call_end|>
#               A PYTHON LIST, not JSON. Liquid's models write Pythonic
#               calls by default [DOCUMENTED, LiquidAI/LFM2.5-8B-A1B card];
#               prose may follow the closing token.
_MISTRAL_RE = re.compile(r"\[TOOL_CALLS\]")
_PYTHON_TAG_RE = re.compile(r"<\|python_tag\|>")
_LFM2_RE = re.compile(r"<\|tool_call_start\|>(.*?)<\|tool_call_end\|>", re.DOTALL)
_DS_BEGIN = "<｜tool▁calls▁begin｜>"
_DS_CALL_RE = re.compile(
    r"<｜tool▁call▁begin｜>\s*\w+\s*<｜tool▁sep｜>\s*([^\n`]+?)\s*"
    r"```(?:json)?\s*(\{.*?\})\s*```",
    re.DOTALL,
)


def _strip_tool_markup(text):
    """Remove tool-call markup from text that is about to be shown to a user.

    Why: the gate holds from the first opener to the end of the turn, and when
    nothing parses out of it the held text is emitted as the answer — markup
    included. A real session rendered a bare `<tool_call>` twice and a stray
    `TokenName` into the assistant's reply [OBSERVED 2026-09-23, Qwen3-14B under
    OpenCode], which makes a working model look broken and is the sort of thing
    that arrives as a screenshot in an issue.

    Dropping the whole held block instead would hide a real failure: the prose
    around the markup is often the model's actual answer. So the markers go and
    the words stay.

    In: the held text. Out: the same text without the opener/closer tokens of
    every format parse_tool_calls knows, collapsed blank lines, stripped. An
    empty result means there was nothing but markup, and the caller emits
    nothing at all.
    """
    for marker in ("<tool_call>", "</tool_call>", "<|tool_call_start|>",
                   "<|tool_call_end|>", "<|python_tag|>", "[TOOL_CALLS]",
                   "<atem:function_calls>", "</atem:function_calls>",
                   _DS_BEGIN, "<｜tool▁calls▁end｜>"):
        text = text.replace(marker, "")
    return re.sub(r"\n{3,}", "\n\n", text).strip()

def _pythonic_calls(source):
    """Read `[name(arg='v', n=1), other()]` into (name, args) pairs.

    Why not eval(): the text comes from a model, and a tool-call parser that
    executes it is a remote-code-execution hole. ast.parse builds the tree
    without running anything, and only literal arguments survive — an argument
    like `open('x').read()` parses fine and is dropped here.

    Why it exists: LFM2.5 writes Pythonic calls by default, and a model
    ignoring our JSON prompt is the normal case, not the exception. Without
    this, a model that calls tools correctly looks like one that only talks
    [OBSERVED 2026-09-23, LFM2.5-8B under OpenCode: every call emitted, none
    parsed, and the probe reported "never called a tool"].

    In: the text between the special tokens, brackets optional. Out: a list of
    (name, {arg: value}) — empty when nothing parses, so the caller falls
    through to the next format. Positional arguments are dropped: tool schemas
    are keyword-shaped and guessing an order is worse than reporting none.
    """
    src = source.strip()
    if not src:
        return []
    if not src.startswith("["):
        src = "[" + src + "]"
    try:
        tree = ast.parse(src, mode="eval")
    except (SyntaxError, ValueError):
        return []
    body = tree.body
    elements = body.elts if isinstance(body, (ast.List, ast.Tuple)) else [body]
    out = []
    for node in elements:
        if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Name):
            continue
        args = {}
        for kw in node.keywords:
            if kw.arg is None:
                continue
            try:
                args[kw.arg] = ast.literal_eval(kw.value)
            except (ValueError, SyntaxError):
                continue
        out.append((node.func.id, args))
    return out


def _tool_param_types(tools):
    """Map {tool_name: {param_name: json_schema_type}} for value coercion."""
    types = {}
    for t in tools or []:
        fn = t.get("function", t) if isinstance(t, dict) else {}
        name = fn.get("name")
        if not name:
            continue
        props = (fn.get("parameters") or {}).get("properties") or {}
        types[name] = {k: (v or {}).get("type", "string") for k, v in props.items()}
    return types


def _coerce_value(raw, json_type):
    """Best-effort coerce an XML <parameter> string to its schema type."""
    raw = raw.strip()
    try:
        if json_type in ("number", "integer", "object", "array"):
            return json.loads(raw)
        if json_type == "boolean":
            return raw.strip().lower() == "true"
    except (ValueError, TypeError):
        pass
    return raw


def _extract_name_args(obj):
    """Pull (name, args dict) from a tool-call dict across naming conventions.

    Handles name vs function.name vs function (string), and arguments vs
    parameters vs function.arguments, with args possibly JSON-encoded as a
    string. Returns (None, {}) if obj isn't a usable call.
    """
    if not isinstance(obj, dict):
        return None, {}
    fn = obj.get("function") if isinstance(obj.get("function"), dict) else None
    name = obj.get("name") or (fn or {}).get("name")
    if isinstance(obj.get("function"), str):
        name = obj["function"]
    args = obj.get("arguments")
    if args is None and fn:
        args = fn.get("arguments")
    if args is None:
        args = obj.get("parameters")
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except (ValueError, TypeError):
            args = {}
    if not isinstance(args, dict):
        args = {}
    return name, args


def _iter_json_objects(s):
    """Yield top-level {...} substrings from s, respecting string escaping.

    Lets us pull several JSON objects out of one blob (e.g. Llama's
    ';'-separated parallel calls) without a brittle balanced-brace regex.
    """
    depth = 0
    start = None
    in_str = False
    esc = False
    for i, ch in enumerate(s):
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            if depth == 0:
                start = i
            depth += 1
        elif ch == "}" and depth > 0:
            depth -= 1
            if depth == 0 and start is not None:
                yield s[start:i + 1]
                start = None


def _json_calls(blob):
    """Parse one-or-more tool-call dicts from a blob.

    Accepts a JSON array, a single JSON object, or several objects run together
    / separated by ';' or whitespace (the variants Mistral and Llama emit).
    """
    blob = blob.strip()
    if not blob:
        return []
    try:
        obj = json.loads(blob)
        if isinstance(obj, list):
            return [o for o in obj if isinstance(o, dict)]
        if isinstance(obj, dict):
            return [obj]
    except (ValueError, TypeError):
        pass
    calls = []
    for chunk in _iter_json_objects(blob):
        try:
            o = json.loads(chunk)
        except (ValueError, TypeError):
            continue
        if isinstance(o, dict):
            calls.append(o)
    return calls


def render_tools_prompt(tools):
    """Build a system-prompt block describing tools in Qwen3-Coder format."""
    specs = []
    for t in tools or []:
        fn = t.get("function", t) if isinstance(t, dict) else {}
        if fn.get("name"):
            specs.append(json.dumps(fn, ensure_ascii=False))
    if not specs:
        return ""
    return (
        "You have access to the following tools. When you need to call one, "
        "emit it exactly in this format (one <tool_call> block per call, and "
        "nothing else in that turn):\n"
        "<tool_call>\n<function=TOOL_NAME>\n<parameter=ARG_NAME>\nARG_VALUE\n"
        "</parameter>\n</function>\n</tool_call>\n\n"
        "Available tools (JSON schema):\n<tools>\n"
        + "\n".join(specs)
        + "\n</tools>"
    )


def _tool_calls_to_text(tool_calls):
    """Render assistant tool_calls (from history) back into Qwen3-Coder XML."""
    blocks = []
    for tc in tool_calls:
        fn = tc.get("function", {})
        name = fn.get("name", "")
        try:
            args = json.loads(fn.get("arguments") or "{}")
        except (ValueError, TypeError):
            args = {}
        params = "".join(
            f"<parameter={k}>\n{v if isinstance(v, str) else json.dumps(v)}\n</parameter>\n"
            for k, v in args.items()
        )
        blocks.append(f"<tool_call>\n<function={name}>\n{params}</function>\n</tool_call>")
    return "\n".join(blocks)


def prepare_messages_for_tools(messages, tools, name_results=True):
    """Normalize OpenAI messages for a tool-enabled turn.

    - Injects/extends a system message describing the tools.
    - Renders prior assistant tool_calls back into the model's XML so the
      conversation stays coherent across turns.
    - Folds `tool` result messages into tagged user content (works regardless
      of whether the chat template knows the `tool` role), carrying the
      tool's name when the client sent one. name_results=False leaves the tag
      bare, for templates that match it literally (_wants_bare_tool_tag).
    """
    tool_prompt = render_tools_prompt(tools)
    out = []
    injected = False
    for msg in messages:
        role = msg.get("role", "user")
        content = msg.get("content")

        if role == "system":
            sys_text = content if isinstance(content, str) else (content or "")
            if tool_prompt and not injected:
                sys_text = (sys_text + "\n\n" + tool_prompt).strip()
                injected = True
            out.append({"role": "system", "content": sys_text})
            continue

        if role == "assistant" and msg.get("tool_calls"):
            rendered = _tool_calls_to_text(msg["tool_calls"])
            base = content if isinstance(content, str) and content else ""
            out.append(_raw_entry("assistant", (base + "\n" + rendered).strip(),
                                  _history_reasoning(msg)))
            continue

        if role == "tool":
            name = msg.get("name", "") if name_results else ""
            result = content if isinstance(content, str) else json.dumps(content)
            tag = f' name="{name}"' if name else ""
            out.append({"role": "user",
                        "content": f"<tool_response{tag}>\n{result}\n</tool_response>"})
            continue

        # plain user/assistant (content may be None on a tool-call-only turn)
        entry = {"role": role, "content": content if content is not None else ""}
        reasoning = _history_reasoning(msg)
        if reasoning:
            entry["reasoning_content"] = reasoning  # parse_messages reads it again
        out.append(entry)

    if tool_prompt and not injected:
        out.insert(0, {"role": "system", "content": tool_prompt})
    return out


TOOL_TEMPLATE = "ours"  # --tool-template: "ours" (Qwen3-Coder XML for all) or "native"
_NATIVE_TEMPLATES = {}  # model_dir -> (compiled template, bos, eos), or None if unusable


def _load_native_template(model_dir):
    """Compile a model's own chat template for tool turns, cached per dir.

    Why jinja2 directly and not transformers: AutoTokenizer in the pinned
    transformers 4.57 refuses tokenizer configs written by transformers 5
    ("TokenizersBackend does not exist") — LFM2.5's is one [OBSERVED
    2026-09-23]. And not genai's Tokenizer.apply_chat_template: given
    LFM2.5's template with tools it rendered the call history and results as
    generic JSON instead of the template's <|tool_call_start|> and `tool`
    role [OBSERVED 2026-09-23, genai 2026.4]. Rendering the jinja ourselves
    is what HF does: sandboxed env, trim/lstrip blocks, a tojson filter,
    raise_exception. `{% generation %}` is an HF-only tag marking assistant
    spans for training masks; it is stripped, not emulated.

    In: a model directory. Out: (template, bos, eos) or None when the dir has
    no chat_template.jinja and no chat_template in tokenizer_config.json, or
    it does not compile — the caller falls back to our rendering.
    """
    if model_dir in _NATIVE_TEMPLATES:
        return _NATIVE_TEMPLATES[model_dir]
    import jinja2
    import jinja2.ext
    from jinja2.sandbox import ImmutableSandboxedEnvironment
    result = None
    try:
        cfg_path = os.path.join(model_dir, "tokenizer_config.json")
        cfg = {}
        if os.path.exists(cfg_path):
            with open(cfg_path, encoding="utf-8") as f:
                cfg = json.load(f)
        jinja_path = os.path.join(model_dir, "chat_template.jinja")
        if os.path.exists(jinja_path):
            with open(jinja_path, encoding="utf-8") as f:
                src = f.read()
        else:
            src = cfg.get("chat_template")
        if isinstance(src, str) and src:
            src = re.sub(r"\{%-?\s*(end)?generation\s*-?%\}", "", src)
            env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True,
                                                extensions=[jinja2.ext.loopcontrols])

            def raise_exception(message):
                raise jinja2.exceptions.TemplateError(message)

            env.filters["tojson"] = (lambda x, ensure_ascii=False, indent=None,
                                     separators=None, sort_keys=False:
                                     json.dumps(x, ensure_ascii=ensure_ascii, indent=indent,
                                                separators=separators, sort_keys=sort_keys))
            env.globals["raise_exception"] = raise_exception

            def special(key):
                v = cfg.get(key)
                return (v.get("content") if isinstance(v, dict) else v) or ""

            result = (env.from_string(src), special("bos_token"), special("eos_token"))
    except Exception as e:
        print(f"  !! native tool template unusable in {model_dir}: {e}", flush=True)
        result = None
    _NATIVE_TEMPLATES[model_dir] = result
    return result


def render_native_tool_prompt(model_dir, messages, tools):
    """Render a tool turn in the model's own dialect, or None to fall back.

    Why: prepare_messages_for_tools speaks Qwen3-Coder XML to every model —
    tool list, prior calls and results alike. Qwen3-Coder is the one model
    that passed the agent probe; LFM2.5 (Pythonic calls, native `tool` role)
    and Qwen3 (Hermes JSON) were trained on different shapes and read their
    own history in a foreign one from turn two on. This is the A/B arm that
    tests whether that costs them the task (T-036).

    In: the model dir, the request's OpenAI messages and tools. Content
    parts are flattened to text, tool_call arguments decoded from their JSON
    string to a mapping (templates `tojson` a mapping but pass a string
    through verbatim, which double-encodes), earlier thinking normalised to
    `reasoning_content` (_history_reasoning), and the web UI's no-think
    marker becomes enable_thinking=False. Out: the full prompt string, to be
    generated with apply_chat_template off; None if the model has no usable
    template or the render raised — logged, never fatal.
    """
    loaded = _load_native_template(model_dir)
    if loaded is None:
        return None
    template, bos, eos = loaded
    msgs = []
    for msg in messages:
        m = dict(msg)
        content = m.get("content")
        if isinstance(content, list):
            m["content"] = "".join(p.get("text", "") for p in content
                                   if isinstance(p, dict) and p.get("type") == "text")
        elif content is None:
            m["content"] = ""
        if m.get("tool_calls"):
            calls = []
            for tc in m["tool_calls"]:
                fn = dict(tc.get("function") or {})
                args = fn.get("arguments")
                if isinstance(args, str):
                    try:
                        fn["arguments"] = json.loads(args or "{}")
                    except ValueError:
                        pass
                calls.append({**tc, "function": fn})
            m["tool_calls"] = calls
        # Earlier thinking under the name templates read (Ollama's `reasoning`
        # included); content's own leading <think> is ours and goes, as in
        # parse_messages. See _history_reasoning.
        reasoning = _history_reasoning(msg)
        m.pop("reasoning", None)
        m.pop("reasoning_content", None)
        if reasoning:
            m["reasoning_content"] = reasoning
        if isinstance(m["content"], str):
            m["content"] = _strip_history_think(m.get("role", ""), m["content"])
        msgs.append(m)
    try:
        return template.render(messages=msgs, tools=tools, add_generation_prompt=True,
                               bos_token=bos, eos_token=eos,
                               enable_thinking=not _no_think_requested(messages))
    except Exception as e:
        print(f"{datetime.now():%H:%M:%S} -- native tool render failed ({e}); "
              f"using the Qwen-XML rendering", flush=True)
        return None


def _tool_required_params(tools):
    """Map {tool_name: set of required parameter names}.

    Why: a call the model never closed may have been cut between two
    parameters, and running it would act on half a request. The schema's own
    `required` list tells the two apart (_xml_calls).
    """
    required = {}
    for t in tools or []:
        fn = t.get("function", t) if isinstance(t, dict) else {}
        if fn.get("name"):
            required[fn["name"]] = set((fn.get("parameters") or {}).get("required") or [])
    return required


def _param_end(text, start):
    """Find the </parameter> that ends the value starting at `start`.

    Why not simply the first one: an agent that edits NoLlama writes tool-call
    markup as file content, and the first </parameter> is then inside the
    value. The argument was cut there and the rest of the file went out as
    prose [OBSERVED 2026-12-10, Glimmer on the B60, bench round nl15].

    Two signs mark the real end: a tag (or the end of the text) follows it,
    and the openers and closers inside the value balance. Both together win.
    A value that names only one of the pair, such as a grep for
    '<parameter=', never balances; then the first close followed by a tag is
    taken, and failing that the first close of any kind.

    In: the whole text and the offset just past '<parameter=NAME>'. Out: the
    regex match of the closing tag, or None when the value never closes. An
    unclosed value whose only candidate lies in a LATER call is None too, so
    one broken call does not swallow the next.
    """
    depth, first, followed = 0, None, None
    for m in _PARAM_TAG_RE.finditer(text, start):
        if m.group(0) != "</parameter>":
            depth += 1
            continue
        first = first or (m, depth)
        if _AFTER_PARAM_RE.match(text, m.end()):
            if depth == 0:
                return m
            followed = followed or (m, depth)
        depth -= 1
    pick = followed or first
    if pick is None:
        return None
    m, depth = pick
    if depth > 0 and "</tool_call>" in text[start:m.start()]:
        return None
    return m


def _xml_params(text, pos, types):
    """Read the <parameter=...> list of one Qwen-XML call.

    In: the text, the offset just past the call's opening tag, and the
    tool's {param: schema type}. Out: (args, end), where end is the offset
    after the last complete parameter. An unclosed parameter is left out and
    end stays in front of it, so the caller can see that the call was cut.
    """
    args = {}
    while True:
        m = _PARAM_STEP_RE.search(text, pos)
        if not m or not m.group(1):
            return args, pos
        close = _param_end(text, m.end())
        if close is None:
            return args, pos
        key = m.group(1).strip()
        args[key] = _coerce_value(text[m.end():close.start()], types.get(key, "string"))
        pos = close.end()


def _xml_calls(text, tools, wrapped):
    """Scan for Qwen-XML calls, wrapped in <tool_call> or bare.

    Why a scanner and not one regex per shape: where a call ends depends on
    where its parameters end (_param_end), which a lazy `.*?</function>`
    cannot know.

    A call with no closing tag at all is taken only when it looks finished:
    a declared tool, every required parameter present, at least one
    parameter, and nothing but stray closing tags after it. Glimmer ended a
    session on one, and the client took the text as the final answer
    [OBSERVED 2026-12-11, B60, bench round nl16c, cancel-reaches step 59].
    A call cut in the middle of a value stays text.

    Why the wrapped pass also takes a bare call of a declared tool when it
    comes first: its argument may hold a whole <tool_call> block (a file
    being written), which would otherwise be run in its place.

    In: the text, the request's tools, and the form to look for: wrapped, or
    bare calls of any name. Out: (calls, content, found): calls as
    (name, args) pairs, content with the calls' text removed, and found True
    when a complete <tool_call> block was seen even if nothing in it parsed.
    """
    param_types, required = _tool_param_types(tools), _tool_required_params(tools)
    calls, keep, found = [], [], False
    pos = kept = 0  # scan position; start of the text not yet copied to keep
    while True:
        start = text.find("<tool_call>", pos) if wrapped else -1
        if wrapped and start < 0:
            break
        m = _FUNCTION_OPEN_RE.search(text, pos, start if wrapped else len(text))
        while wrapped and m and m.group(1).strip() not in param_types:
            m = _FUNCTION_OPEN_RE.search(text, m.end(), start)
        in_block = wrapped and not m
        if in_block:
            body = start + len("<tool_call>")
            block_end = text.find("</tool_call>", body)
            if text[body:].lstrip()[:1] not in ("{", "["):
                m = _FUNCTION_OPEN_RE.search(text, body, block_end if block_end >= 0 else len(text))
                if not m:
                    lead = len(text[body:]) - len(text[body:].lstrip())
                    bare = _BARE_TOOL_TAG_RE.match(text, body + lead)
                    m = bare if bare and bare.group(1) in param_types else None
            if not m:
                if block_end < 0:
                    pos = body
                    continue
                # JSON inside <tool_call> (Hermes / Qwen2.5 style)
                found = True
                try:
                    obj = json.loads(text[body:block_end].strip())
                except (ValueError, TypeError):
                    obj = None
                name, args = _extract_name_args(obj)
                if name:
                    calls.append((name, args))
                keep.append(text[kept:start])
                pos = kept = block_end + len("</tool_call>")
                continue
        elif m:
            start = m.start()
        else:
            break

        name = m.group(1).strip()
        args, end = _xml_params(text, m.end(), param_types.get(name, {}))
        openers = ("<tool_call>",) if in_block else ("<tool_call>", "<function=")
        bound = min((at for at in (text.find(o, end) for o in openers) if at >= 0),
                    default=len(text))
        # Last closer wins: '</tool_call>' normally follows '</function>'. In a
        # mis-nested call it comes first, and the orphan is cleaned up later.
        stop = -1
        for tag in ("</function>", "</tool_call>") if in_block else ("</function>",):
            at = text.find(tag, end, bound)
            if at >= 0:
                stop = at + len(tag)
        if stop < 0:
            tail = text[end:bound]
            finished = (name in param_types and args and required[name] <= set(args)
                        and "<parameter" not in tail
                        and not re.sub(r"</[\w:.\-]*\Z", "", _ANY_TAG_RE.sub("", tail)).strip())
            if not finished:
                pos = m.end()
                continue
            stop = bound
        found = True
        calls.append((name, args))
        keep.append(text[kept:start])
        pos = kept = stop
    content = ("".join(keep) + text[kept:]).strip()
    if calls:
        # Orphaned tags beside a parsed call are litter, never an answer, and
        # so is a remainder with no words in it ('</code></parameter>...').
        content = _ORPHAN_TAG_RE.sub("", content).strip()
        if not _ANY_TAG_RE.sub("", content).strip():
            content = ""
    return calls, content, found


JUNK_RUN_TAGS = 60  # closing tags in a row, nothing between them, that end a tool turn (_junk_tail)


def _junk_tail(text):
    """Where a runaway run of closing tags starts, or None.

    Why: at repetition_penalty 1.0 Glimmer wrote one good call and then
    '</function> </code></parameter>' about 2000 times, to max_tokens.
    Three such answers took 45 of an attempt's 65 minutes
    [OBSERVED 2026-12-11, B60, bench round nl16c, raw-client steps 20-22].
    No real text has JUNK_RUN_TAGS closing tags with no word between them,
    ten of them </function>.

    In: the text held so far. Only its last 8000 characters are looked at,
    so it is cheap to call while tokens arrive. Out: the offset to cut at, or
    None. The run starts with the good call's own closing tags, so the cut
    comes after the first </function> (and its </tool_call>), not before.
    """
    base = max(0, len(text) - 8000)
    last = None
    for last in _JUNK_RUN_RE.finditer(text, base):
        pass
    # The text may stop in the middle of the next tag.
    if not last or not re.fullmatch(r"(?:<[\w/:.\-]{0,41})?", text[last.end():]):
        return None
    run = last.group(0)
    if run.count("</function>") < 10 or run.count(">") < JUNK_RUN_TAGS:
        return None
    own = re.search(r"</function>(?:\s*</tool_call>)?", run)
    return last.start() + own.end()


def parse_tool_calls(text, tools):
    """Extract tool calls from generated text.

    Returns (content_text, tool_calls) where tool_calls is a list of OpenAI
    tool_call dicts (empty if none found). Handles Qwen3-Coder XML, Hermes-style
    JSON-in-<tool_call>, Muse Glimmer ATEM blocks, Mistral [TOOL_CALLS], Llama
    <|python_tag|>, DeepSeek's <｜tool▁calls▁begin｜> blocks, and a bare JSON
    fallback.

    Why the recoveries: a Qwen-XML call whose </tool_call> comes before its
    </function> is still taken, with the orphaned closing tags dropped from
    content. Muse Glimmer emits exactly that, deterministically, at one step
    of the agent probe's fix task, and the lost call ended the turn
    [OBSERVED 2026-12-08, B60, byte-identical in two runs]. A block that
    names a declared tool as a bare tag ('<tool_call><bash><parameter=...')
    is taken as that tool's call (_BARE_TOOL_TAG_RE), only inside a
    <tool_call> block. Calls with no closing tag and markup inside an
    argument: see _xml_calls and _param_end.

    In: generated text (think spans already split off) and the request's
    tools. Out: (content, calls); content loses the call markup and, when a
    call was found, the stray tags around it.
    """
    param_types = _tool_param_types(tools)
    known = set(param_types)
    tool_calls = []

    def add(name, args):
        tool_calls.append({
            "id": "call_" + uuid.uuid4().hex[:24],
            "type": "function",
            "function": {"name": name,
                         "arguments": json.dumps(args, ensure_ascii=False)},
        })

    calls, content, found = _xml_calls(text, tools, wrapped=True)
    if found:
        for name, args in calls:
            add(name, args)
        return content, tool_calls

    # Muse Glimmer native: ATEM <atem:function_calls> blocks (the model's own
    # chat template renders tool calls this way, so this is what it emits no
    # matter what format our rendered prompt asks for).
    atem_blocks = _ATEM_BLOCK_RE.findall(text)
    if atem_blocks:
        content = _ATEM_BLOCK_RE.sub("", text).strip()
        for block in atem_blocks:
            for name, params in _ATEM_INVOKE_RE.findall(block):
                name = name.strip()
                args = {}
                for k, v in _ATEM_PARAM_RE.findall(params):
                    k = k.strip()
                    args[k] = _coerce_value(v, param_types.get(name, {}).get(k, "string"))
                add(name, args)
        if tool_calls:
            return content, tool_calls

    # Qwen2.5-Coder native: bare <function=NAME>...</function> with NO
    # surrounding <tool_call> wrapper. The Qwen2.5-Coder models emit this form
    # regardless of the prompt we render, so the wrapped path above never fires
    # for them. Only the literal <function=...> syntax matches, so this won't
    # trip on ordinary prose.
    calls, content, _ = _xml_calls(text, tools, wrapped=False)
    if calls:
        for name, args in calls:
            add(name, args)
        return content, tool_calls

    # Mistral: [TOOL_CALLS] followed by a JSON array of {name, arguments}.
    m = _MISTRAL_RE.search(text)
    if m:
        content = text[:m.start()].strip()
        for obj in _json_calls(text[m.end():]):
            name, args = _extract_name_args(obj)
            if name:
                add(name, args)
        if tool_calls:
            return content, tool_calls

    # Llama 3.x: <|python_tag|> then JSON object(s) (';'-separated for parallel).
    m = _PYTHON_TAG_RE.search(text)
    if m:
        content = text[:m.start()].strip()
        for obj in _json_calls(text[m.end():]):
            name, args = _extract_name_args(obj)
            if name:
                add(name, args)
        if tool_calls:
            return content, tool_calls

    # LFM2.5: a Python list of calls between special tokens.
    m = _LFM2_RE.search(text)
    if m:
        content = (text[:m.start()] + text[m.end():]).strip()
        for name, args in _pythonic_calls(m.group(1)):
            add(name, args)
        if tool_calls:
            return content, tool_calls

    # DeepSeek: function name + ```json args``` inside <｜tool▁call▁begin｜> blocks.
    if _DS_BEGIN in text:
        content = text.split(_DS_BEGIN, 1)[0].strip()
        for name, blob in _DS_CALL_RE.findall(text):
            try:
                args = json.loads(blob)
            except (ValueError, TypeError):
                args = {}
            if name.strip():
                add(name.strip(), args if isinstance(args, dict) else {})
        if tool_calls:
            return content, tool_calls

    # Fallback: bare JSON (object or array) where every call names a known tool
    # — the failure mode when the model isn't told the proper format. We only
    # treat it as tool calls if all names match, so normal JSON answers pass
    # through untouched.
    stripped = text.strip()
    if known and stripped[:1] in ("{", "["):
        named = []
        for obj in _json_calls(stripped):
            name, args = _extract_name_args(obj)
            if name is None:
                # Some models emit {"function": "x", "k": v, ...} with no
                # arguments wrapper — treat leftover keys as the arguments.
                continue
            if not args:
                args = {k: v for k, v in obj.items()
                        if k not in ("name", "function", "type",
                                     "arguments", "parameters")}
            named.append((name, args))
        if named and all(n in known for n, _ in named):
            for n, a in named:
                add(n, a)
            return "", tool_calls

    return text, tool_calls


# ---------------------------------------------------------------------------
# Device slot — holds one pipeline + its metadata
# ---------------------------------------------------------------------------

class DeviceSlot:
    """One loaded model on one device."""

    _pulse = None    # monotonic time of the streamed generation's last sign of life; None when idle
    stalled = False  # silent past --stall-timeout: the native call is presumed hung (_check_stall)

    def __init__(self, device_name, device_id=None, npu_platform=None):
        """Bare slot, nothing loaded; every field's meaning is inline below.

        In: canonical device kind ("NPU"/"GPU"/"CPU") plus the OpenVINO id
        when they differ (multi-GPU: "GPU.1"). npu_platform is the resolved
        NPU_PLATFORM ("" = plugin default). Out: a slot in status
        not_configured — load() + warmup() make it serve.
        """
        self.device_name = device_name   # canonical "NPU", "GPU", "CPU" (display + routing)
        self.device_id = device_id or device_name  # OpenVINO id (may be "GPU.1" on multi-GPU)
        self.npu_platform = npu_platform or ""     # resolved NPU_PLATFORM; "" -> plugin default
        self.device_full = ""            # "Intel(R) AI Boost"
        self.pipe = None
        self.model_name = ""
        self.model_type = ""             # "vlm" or "llm"
        self.status = "not_configured"   # not_configured -> loading -> warming_up -> ready / error / idle_unloaded
        self.lock = threading.Lock()
        self._cancel = threading.Event()  # the ACTIVE generation's cancel token (see stream_tokens)
        self._stream_error = None        # last stream_tokens backend exception (single consumer per lock)
        self.error_reason = None         # why the slot is not ready, for /health and the log (_note_poisoned, warmup, _reload_failed)
        self.last_used = time.time()     # for idle-unload watchdog
        self.model_dir = None            # remembered so we can reload after unload
        self.last_ttft_ms = None         # last request's time-to-first-token (prefix-cache hit ≈ low)
        self.recent_prompts = []         # last few request texts, newest last (_prefix_note)
        self.prewarmed = False           # did _prewarm_slot succeed for this load
        self.supports_prefix_cache = True  # every DeviceSlot; Whisper/Embed slots lack the attr (getattr default False)
        self.kv_pool_gb = 0              # resolved KV pool for THIS slot (_resolve_kv_pool)
        self._atem = False               # Muse Glimmer channel stream needs translating
        self.bare_tool_tag = False       # tool results go out as a bare <tool_response> (_wants_bare_tool_tag)
        self.roles_for_tools = False     # VLM tool turns render the real roles (_wants_roles_for_tools)
        self.think_preseeded = False     # chat template opens <think> in the generation prompt (Qwen3.5/3.8)
        # VLM slots only: True when the tokenizer can render a no-think prompt
        # (enable_thinking=false as extra context) that ends in a CLOSED think
        # block — see _nothink_render_ok / render_nothink_prompt.
        self._nothink_ok = False
        self._rep_penalty_breaks_images = False  # set once this model proves it (see _vlm_penalty_guard)

    def load(self, model_dir):
        """Load model, auto-detecting VLM vs LLM."""
        self.status = "loading"
        self.model_dir = model_dir
        self.model_name = model_display_name(model_dir)
        vlm = is_vlm(model_dir)
        self.model_type = "vlm" if vlm else "llm"
        # Muse Glimmer emits harmony-style channel routing; the GenAI pipeline
        # strips the special tokens, so what reaches the streamer is plain-text
        # routing words — _AtemPlainFilter translates them.
        try:
            with open(os.path.join(model_dir, "config.json")) as f:
                self._atem = json.load(f).get("model_type") == "muse_glimmer"
        except Exception:
            self._atem = False

        print(f"  [{self.device_name}] Detected: {self.model_type.upper()} ({self.model_name})")
        integrity_err = _verify_weights_integrity(model_dir)
        if integrity_err:
            raise RuntimeError(integrity_err)
        mismatch = ir_runtime_mismatch(model_dir)
        if mismatch:
            raise RuntimeError(mismatch)
        self._resolve_kv_pool(vlm)
        self._preflight_memory(vlm)
        print(f"  [{self.device_name}] Loading...", flush=True)
        progress = _LoadProgress(self.device_name, model_dir,
                                 still_loading=lambda: self.status == "loading")
        progress.start()
        try:
            self._build_pipeline(model_dir, vlm)
        except BaseException:
            # Without this the ticker outlives the load: it keys on status
            # 'loading', and a reload that raised left it there, printing
            # 'still loading...' indefinitely (T-046).
            progress.abort()
            raise
        progress.done()
        # Uses the pipeline's own tokenizer, never a fresh ovg.Tokenizer: on a
        # runtime older than the IR that second construction can segfault
        # [OBSERVED 2026-08-30, 2026.3.0 + Qwen3.8 main-branch IR].
        get_tok = getattr(self.pipe, "get_tokenizer", None)
        self.think_preseeded = _prompt_preseeds_think(get_tok() if get_tok else None)
        self._nothink_ok = (_nothink_render_ok(get_tok())
                            if (get_tok and self.model_type == "vlm") else False)
        if self._nothink_ok:
            print(f"  [{self.device_name}] no-think switch: pre-rendered prompt "
                  f"(VLMPipeline takes no ChatHistory)", flush=True)
        self.bare_tool_tag = _wants_bare_tool_tag(get_tok() if get_tok else None)
        self.roles_for_tools = bool(vlm and self._atem and get_tok
                                    and _wants_roles_for_tools(get_tok()))
        if self.roles_for_tools:
            print(f"  [{self.device_name}] tool turns: real roles, not one "
                  f"flattened message", flush=True)

    def _build_pipeline(self, model_dir, vlm):
        """Construct self.pipe for this device: NPU, CB with prefix cache, or plain.

        Why a separate method: load() must stop its _LoadProgress ticker when
        construction raises, and that needs one call to wrap, not a hundred
        lines of branches.

        In: model dir, whether it is a VLM; self.kv_pool_gb already resolved.
        Out: self.pipe set. A CB constructor that raises (property rejected,
        or the KV pool's allocation failing) falls back to the plain pipeline
        with kv_pool_gb=0; if the plain one raises too, that propagates.
        """
        # MoE disk offload (--offload-ratio): GPU-only plugin property, and it
        # only does anything on XMX hardware (Arc dGPU, Lunar Lake 140V+) —
        # [OBSERVED 2026-08-06] Qwen3-30B-A3B int4 runs in 2.35 GB resident at
        # ratio 90 on a 140V, while non-XMX iGPUs silently ignore it (TODONT.md).
        plugin_props = {}
        gpu_props = {}
        if OFFLOAD_RATIO > 0 and self.device_name == "GPU":
            gpu_props["OFFLOAD_RATIO"] = OFFLOAD_RATIO
            print(f"  [{self.device_name}] MoE disk offload on "
                  f"({OFFLOAD_RATIO}% of expert weights streamed)", flush=True)
        if self.device_name == "GPU":
            if GPU_LARGE_ALLOC:
                gpu_props["GPU_ENABLE_LARGE_ALLOCATIONS"] = True
                print(f"  [{self.device_name}] large allocations enabled "
                      f"(--gpu-large-alloc)", flush=True)
            else:
                large = _gpu_large_alloc_props(self.device_id, model_dir)
                if large:
                    gpu_props.update(large)
                    print(f"  [{self.device_name}] large allocations enabled — a "
                          f"weights buffer in this model exceeds the device's "
                          f"per-allocation cap", flush=True)
        if gpu_props:
            # Scoped to this GPU, never passed flat: a pipeline may compile
            # part of the model on CPU even when asked for GPU, and the CPU
            # plugin rejects any GPU-only key, failing the whole load
            # [OBSERVED 2026-12-21, #64: Qwen4-35B-A3B VLM on OpenVINO/genai
            # 2027.0 nightly, 140T iGPU — "Unsupported property
            # GPU_ENABLE_LARGE_ALLOCATIONS by CPU plugin"]. DEVICE_PROPERTIES
            # is applied only when compiling for the named device
            # [OBSERVED 2026-12-24, OpenVINO/genai 2026.5.0 on the 5950X box,
            # whose OpenVINO "GPU" was an RTX 3060 via OpenCL that day: flat
            # key fails a CPU compile with that exact error, scoped key
            # passes it, a GPU compile still reads back True / OFFLOAD_RATIO
            # 50, and VLMPipeline(Qwen2.5-VL-3B, GPU) loads and answers with
            # it. Same on the 285K, OpenVINO/genai 2026.4.1, Xe-LPG iGPU as
            # GPU.0 beside an RTX 5090 as GPU.1: the key "GPU.0" reaches only
            # GPU.0, "GPU.1" only GPU.1, a bare "GPU" every GPU, none the
            # CPU — hence keyed by device_id. The server with
            # --gpu-large-alloc --offload-ratio 50 loads Qwen2.5-VL-3B on the
            # iGPU with prefix caching and answers text and image correctly.
            # Not yet run on 2027.0, nor with a model that sub-compiles on
            # CPU, so #64's own failure is not reproduced here].
            plugin_props["DEVICE_PROPERTIES"] = {self.device_id: gpu_props}

        if vlm:
            VLMPipe = getattr(ovg, "VLMPipeline", None)
            if VLMPipe is None:
                raise RuntimeError("No VLMPipeline in this openvino_genai build.")
            if PROMPT_CACHE and self.kv_pool_gb and self.device_name in ("GPU", "CPU"):
                # VLMPipeline honors scheduler_config on current runtimes —
                # [OBSERVED 2026-08-18] 2026.3 release (140V, ~9k-token prefix
                # 21.7s -> 3.9s TTFT) and 2026.4 nightly (B60, 33k-token
                # prefix 54.5s -> 1.3s). The old "CB backend is LLM-only"
                # belief was stale. A runtime that rejects the property falls
                # back to the plain pipeline, same pattern as the LLM branch.
                try:
                    sc = ovg.SchedulerConfig()
                    sc.enable_prefix_caching = True
                    sc.cache_size = self.kv_pool_gb
                    self.pipe = VLMPipe(str(model_dir), device=self.device_id,
                                        scheduler_config=sc, **plugin_props)
                    src = "" if PROMPT_CACHE_GB is not None else \
                        ", auto-sized — pin with --cache-size-gb"
                    print(f"  [{self.device_name}] prefix caching on "
                          f"({self.kv_pool_gb} GB KV pool{src})", flush=True)
                except Exception as e:
                    print(f"  [{self.device_name}] prefix caching unavailable "
                          f"({e}); using plain pipeline", flush=True)
                    self.kv_pool_gb = 0  # no cache: report honestly, skip prewarm
                    self.pipe = VLMPipe(str(model_dir), device=self.device_id,
                                        **plugin_props)
            else:
                self.pipe = VLMPipe(str(model_dir), device=self.device_id,
                                    **plugin_props)
        else:
            # NPU has a default prompt limit of 1024 tokens — raise it
            if self.device_name == "NPU":
                _bad_arch = npu_arch_warning(model_dir, self.npu_platform)
                if _bad_arch:
                    print(f"  [NPU] WARNING: {_bad_arch}", flush=True)
                if self.npu_platform:
                    # Pin the architecture so the compiler never sees AUTO_DETECT.
                    # Provenance for why this kwarg exists:
                    # [OBSERVED 2026-08-27, Meteor Lake 135H, NPU 3720, Intel
                    # NPU driver 32.0.100.4841, OpenVINO 2026.3.0
                    # (openvino 2026.3.0-22451 / openvino-genai 2026.3.0.0-3277)]
                    # the NPU pipeline compile failed with::
                    #
                    #   Exception from src/plugins/intel_npu/src/plugin/src/plugin.cpp:576:
                    #   Exception from src/plugins/intel_npu/src/compiler_adapter/src/compiler_impl.cpp:280:
                    #   Compilation failed. vclAllocatedExecutableCreate4 result: 0x78000004
                    #     - [NPU_VCL] Compiler returned msg:
                    #   ENABLE_STRIDES_FOR not supported on NPU3720
                    #
                    # [OBSERVED 2026-08-30] on the same box with driver
                    # 32.0.100.5540 + OpenVINO 2026.3.1 the failure no longer
                    # reproduces — driver-correlated. The "isolate detect_devices
                    # in a subprocess" fix that was first proposed for this
                    # turned out to be unproven (no A/B on the same driver);
                    # it was dropped (PR #34). The verified guard is this
                    # constructor kwarg, pinned from DEVICE_ARCHITECTURE (or
                    # --npu-platform).
                    plugin_props["NPU_PLATFORM"] = self.npu_platform
                self.pipe = ovg.LLMPipeline(
                    str(model_dir), device=self.device_id,
                    MAX_PROMPT_LEN=4096, **plugin_props,
                )
            elif PROMPT_CACHE:
                # GPU/CPU: enable prefix (KV) caching via the continuous-batching
                # backend so a repeated prompt prefix — e.g. an agent's fixed
                # system prompt + tool schemas, identical every turn — is
                # prefilled once instead of every turn. Auto-invalidated by any
                # prefix change (no staleness). Opt out with --no-prompt-cache.
                try:
                    sc = ovg.SchedulerConfig()
                    sc.enable_prefix_caching = True
                    sc.cache_size = self.kv_pool_gb
                    self.pipe = ovg.LLMPipeline(
                        str(model_dir), device=self.device_id, scheduler_config=sc,
                        **plugin_props,
                    )
                    src = "" if PROMPT_CACHE_GB is not None else \
                        ", auto-sized — pin with --cache-size-gb"
                    print(f"  [{self.device_name}] prefix caching on "
                          f"({self.kv_pool_gb} GB KV pool{src})", flush=True)
                except Exception as e:
                    print(f"  [{self.device_name}] prefix caching unavailable "
                          f"({e}); using plain pipeline", flush=True)
                    self.kv_pool_gb = 0  # no cache: report honestly, skip prewarm
                    self.pipe = ovg.LLMPipeline(str(model_dir), device=self.device_id,
                                                **plugin_props)
            else:
                self.pipe = ovg.LLMPipeline(str(model_dir), device=self.device_id,
                                            **plugin_props)

    def _resolve_kv_pool(self, vlm):
        """Set self.kv_pool_gb — the KV-cache pool for this slot's CB backend.

        An explicit --cache-size-gb pins it. Otherwise auto-size from what
        the weights leave free in the device budget, floored at
        AUTO_KV_MIN_GB and capped at AUTO_KV_TOKENS of this model's KV
        geometry. Sized from the *total* budget, not free memory, so the
        result is stable across restarts and idle-unload reloads.

        **GPU** takes the larger of (headroom - AUTO_KV_RESERVE_GB) and a
        flat 1/AUTO_KV_HEADROOM_SHARE. The flat share alone under-spends a
        large budget badly — 25.3 GiB with 15.2 GiB of weights gave 2.87
        GiB, ~22k tokens, against an agent declaring 60k of context, and a
        pool that cannot hold prompt + max_tokens lets one request evict
        its own prefix mid-generation (TODONT.md).

        **CPU and integrated GPUs keep the flat share only.** There the
        "budget" is the whole machine's RAM, shared with the OS and whatever
        else is running, so a 2 GiB reserve is not a margin, it is a claim on
        everything: it asked for 27.8 GiB of a 32 GB box and only the token
        cap stopped it [OBSERVED 2026-09-13, B60 + Phi-3.5-mini].

        An earlier version of this note claimed an iGPU's budget was "a
        carve-out the driver already sized against the OS", and used the
        discrete branch for it. That was wrong: the carve-out is a ceiling,
        not a reservation, and every byte spent under it comes out of the
        same RAM. Sizing a 12 GiB pool for an 8 GiB model on a 32 GB laptop
        drove free memory to zero and pushed 32 GB through the pagefile
        [OBSERVED 2026-09-23, 140V + Qwen2.5-Coder-14B]. Integrated GPUs now
        take the CPU path, and are additionally capped so that weights and
        pool together leave AUTO_KV_HOST_RESERVE_GB for the machine.

        Either way the reserve/fraction exists because the CB backend grows
        into the pool and prefix-cached blocks are never released, so a long
        agent session really does end up owning all of it.

        Watch the cap on a model without GQA: Phi-3.5-mini has kv_heads ==
        heads, so 384 KB/token against the 30B coder's 96 KB, and
        AUTO_KV_TOKENS alone works out to 24 GiB.
        """
        # VLM slots size a pool too: openvino_genai honors scheduler_config
        # on VLMPipeline (verified on 2026.3 release and the 2026.4 nightly;
        # a runtime that rejects it falls back to the plain pipeline at load,
        # leaving the pool unused).
        if not (PROMPT_CACHE and self.supports_prefix_cache
                and self.device_name in ("GPU", "CPU")):
            self.kv_pool_gb = 0
            return
        if PROMPT_CACHE_GB is not None:
            self.kv_pool_gb = PROMPT_CACHE_GB
            return
        gib = 2 ** 30
        mem = _device_mem_bytes(self.device_name, self.device_id)
        weights = _dir_size_bytes(self.model_dir)
        if not mem or not weights:
            self.kv_pool_gb = AUTO_KV_MIN_GB  # can't estimate — old default
            return
        headroom = mem - weights * 1.1  # same overhead margin as the preflight
        # Two ways to spend the headroom; take whichever is larger. The flat
        # 1/(SHARE) is the right shape on a small budget, where a fixed
        # reserve would leave nothing. On a large one it under-spends badly:
        # a 25.3 GiB budget with 15.2 GiB of weights left 8.6 GiB free and
        # the third sized a 2.87 GiB pool — ~22k tokens against OpenCode's
        # declared 60k context, so a single long agent turn evicts its own
        # prefix mid-generation (TODONT.md: "the KV pool must hold prompt +
        # max_tokens"). Reserving a fixed working margin instead lands on
        # 6 GiB, which is what the B60 rig was pinned to by hand for this
        # same model (STATUS.md, task nollama-gpu-8000).
        # GPU only. On the CPU path "budget" is the machine's whole RAM, shared
        # with the OS and everything else the user is running, so "take all but
        # 2 GB" is not a reserve, it is a claim on the entire machine — it
        # wanted 27.8 GiB of a 32 GB box (B60, Phi-3.5-mini, 2026-09-13) and
        # only the token cap stopped it. A GPU budget is dedicated (or, on an
        # iGPU, a carve-out the driver already sized against the OS), so there
        # the fixed reserve is the right shape. CPU keeps the fraction.
        shared_ram = (self.device_name == "CPU" or
                      (self.device_name == "GPU" and _gpu_is_integrated(self.device_id)))
        if not shared_ram:
            pool = max(headroom / gib - AUTO_KV_RESERVE_GB,
                       headroom / AUTO_KV_HEADROOM_SHARE / gib)
        else:
            pool = headroom / AUTO_KV_HEADROOM_SHARE / gib
            # Second cap, and the one that actually protects a laptop: the
            # weights and the pool live in the same RAM as the OS. The device
            # budget can exceed what the machine can spare -- an iGPU happily
            # reports 25.3 GiB on a 32 GB box.
            ram = _system_ram_bytes()
            if ram:
                spare = (ram - weights * 1.1) / gib - AUTO_KV_HOST_RESERVE_GB
                pool = min(pool, spare)
        per_tok = _kv_bytes_per_token(self.model_dir)
        if per_tok:
            pool = min(pool, AUTO_KV_TOKENS * per_tok / gib)
        # round, not int: truncation cost a whole GiB at 2.87 and made the
        # result look like the floor had been hit when it had not.
        self.kv_pool_gb = max(AUTO_KV_MIN_GB, round(pool))

    def _preflight_memory(self, vlm):
        """Sanity-check model weights + KV pool against the device's memory
        budget before loading. Warns and keeps going — the numbers are
        estimates, and on 16 GB cards OpenVINO's silent CPU fallback (or a
        'Got unfinished GenerationStatus' abort mid-request) is far worse
        than a false-positive warning here.

        Three verdicts, from _preflight_verdict: fits (silent), tight (an
        info line — the estimate overshoots the budget by less than its own
        slack, and the load has been seen to work), over (the warning). The
        hint on 'over' is typed by device: an integrated GPU can raise its
        shared budget in the driver; a discrete card cannot, so it is told
        to shrink the model or the pool instead.
        """
        gib = 2 ** 30
        mem = _device_mem_bytes(self.device_name, self.device_id)
        weights = _dir_size_bytes(self.model_dir)
        if not mem or not weights:
            return  # can't estimate — stay quiet rather than guess
        kv_pool = self.kv_pool_gb * gib  # 0 when this slot can't prefix-cache
        need = (weights + kv_pool) * 1.1  # ~10% runtime/activation overhead
        verdict = _preflight_verdict(need, mem)
        if verdict == "tight":
            print(f"  [{self.device_name}] memory is tight: model (~{weights / gib:.1f} GB)"
                  f"{f' + KV pool ({kv_pool // gib} GB)' if kv_pool else ''} estimates to "
                  f"~{need / gib:.1f} GB against a {mem / gib:.1f} GB budget — loading anyway; "
                  f"if it fails, lower --cache-size-gb", flush=True)
        elif verdict == "over":
            if OFFLOAD_RATIO and self.device_name == "GPU":
                # MoE disk offload keeps only part of the expert weights
                # resident; the estimate above ignores that (expert share
                # isn't knowable from config geometry alone). Inform, don't
                # cry wolf — a 15.2 GB MoE serves fine on a 16 GB iGPU at
                # --offload-ratio 30 (measured).
                print(f"  [{self.device_name}] model (~{weights / gib:.1f} GB)"
                      f"{f' + KV pool ({kv_pool // gib} GB)' if kv_pool else ''} "
                      f"exceeds the {mem / gib:.1f} GB device budget, but "
                      f"--offload-ratio {OFFLOAD_RATIO} keeps only part of it "
                      f"resident — MoE models will likely fit; dense models "
                      f"will not (offload only covers MoE experts)", flush=True)
            else:
                # OpenVINO's FULL_DEVICE_NAME ends in "(iGPU)" / "(dGPU)"; only
                # the integrated kind has a driver-side budget to raise.
                if self.device_name == "GPU" and "(iGPU)" in (self.device_full or ""):
                    hint = ("raise the iGPU budget (Intel Graphics Software -> Shared GPU "
                            "Memory Override), use a smaller quant, or lower --cache-size-gb")
                else:
                    hint = "use a smaller quant or lower --cache-size-gb"
                print(f"  [{self.device_name}] WARNING: model (~{weights / gib:.1f} GB)"
                      f"{f' + KV pool ({kv_pool // gib} GB)' if kv_pool else ''} needs "
                      f"~{need / gib:.1f} GB but the device budget is {mem / gib:.1f} GB "
                      f"— this will likely NOT work ({hint})", flush=True)
        if kv_pool:
            per_tok = _kv_bytes_per_token(self.model_dir)
            if per_tok:
                capacity = kv_pool // per_tok
                line = (f"  [{self.device_name}] KV pool {self.kv_pool_gb} GB ~ "
                        f"{capacity // 1000}k tokens for this model "
                        f"({per_tok // 1024} KB/token)")
                if capacity < 32768:
                    line += (" — agent prompts (20k+ tokens) will exhaust it; "
                             "raise --cache-size-gb")
                print(line, flush=True)

    def warmup(self):
        """5-token greedy generate so the first real request isn't the compile.

        Why: the first generate pays kernel compilation / graph init (minutes
        on some GPU models) — paying it at startup keeps it out of a user's
        first-turn latency, and a model that can't generate at all fails HERE,
        visibly, instead of on someone's request. Out: status ready, or error
        with error_reason saying why (ensure_loaded reads it on a reload).
        """
        self.status = "warming_up"
        print(f"  [{self.device_name}] Warmup...", end="", flush=True)
        t0 = time.perf_counter()
        gen = ovg.GenerationConfig()
        gen.max_new_tokens = 5
        gen.do_sample = False
        gen.top_k = 1
        try:
            if self.model_type == "vlm":
                self.pipe.generate(prompt="Hello", generation_config=gen)
            else:
                history = ovg.ChatHistory()
                history.append({"role": "user", "content": "Hi"})
                self.pipe.generate(history, gen)
            elapsed = time.perf_counter() - t0
            print(f" done ({elapsed:.1f}s)", flush=True)
            self.status = "ready"
        except Exception as e:
            print(f" failed: {e}", flush=True)
            self.status = "error"
            self.error_reason = f"warmup failed: {e}"

    def unload(self):
        """Release the loaded pipeline. Caller must hold self.lock."""
        if self.pipe is None:
            return
        print(f"  [{self.device_name}] Idle — unloading {self.model_name}", flush=True)
        self.pipe = None
        self.status = "idle_unloaded"
        import gc
        gc.collect()

    def ensure_loaded(self):
        """Reload pipeline if it was unloaded. Blocks until ready.

        Why the failure path: load() sets status 'loading' first, and before
        T-046 a reload that raised left it there. 'loading' is not
        serviceable, so every later request got 503 and /health said
        'loading' with no reason, until a restart [OBSERVED 2026-10-12,
        laptop 140V, Qwen3-8B after idle unload: first request 500, then 503
        for 5+ minutes]. Startup had a failure path (_load_in_background);
        reload did not.

        In: nothing. Out: returns with status 'ready', or raises. On a raise
        the slot goes back to 'idle_unloaded' with error_reason set, so
        /health shows why and the NEXT request retries the load; a poisoned
        GPU context instead goes to 'error' via _note_poisoned and is never
        retried, because touching it again can abort the process. A warmup
        that fails without raising (DeviceSlot.warmup swallows) counts as a
        failed reload too.
        """
        if self.pipe is not None and self.status == "ready":
            return
        with self.lock:
            if self.pipe is not None and self.status == "ready":
                return  # someone else loaded it while we waited
            if self.model_dir is None:
                raise RuntimeError(f"Slot {self.device_name} has no model_dir")
            print(f"  [{self.device_name}] Reloading {self.model_name}...", flush=True)
            try:
                self.load(self.model_dir)
                self.warmup()
                if self.status != "ready":
                    raise RuntimeError(self.error_reason or "warmup failed")
            except Exception as e:
                self._reload_failed(e)
                raise
            self.error_reason = None

    def _reload_failed(self, e):
        """Leave a slot whose reload raised in a state the next request can retry.

        Why: see ensure_loaded. Kept separate so the state change is one
        place, and testable without a model.

        In: the exception. Out: status 'idle_unloaded', pipe dropped,
        error_reason set to the explained error; or status 'error' when the
        exception is the poisoned-context class (_note_poisoned decides).
        Caller holds self.lock and re-raises.
        """
        if _is_poisoned_context_error(e):
            self._note_poisoned(e)
            return  # never drop or reload a poisoned pipe; operator restarts
        self.pipe = None
        self.status = "idle_unloaded"
        self.error_reason = f"reload failed: {explain_genai_error(e, self)}"
        print(f"{datetime.now():%H:%M:%S} !! [{self.device_name}] {self.error_reason}"
              f" -- the next request retries the load", flush=True)
        import gc
        gc.collect()

    def render_nothink_prompt(self, raw_messages, images):
        """The chat template rendered with enable_thinking=false, or None.

        Why: the one way to close the think channel on a VLM slot (see
        _nothink_render_ok). Rendering the real roles is also a better
        prompt than the flattened single user turn the pipeline otherwise
        gets — but only no-think turns take this path, so the two shapes
        coexist.

        Image turns take it too. parse_messages writes `<ov_genai_image_N>`
        into the message text, the template passes the tags through as text,
        and the pipeline still maps them to their images with the template
        off: two images, pre-rendered with enable_thinking=false, came back
        "red square, blue circle" with no reasoning, where the default
        template thought for 45 s [OBSERVED 2026-09-24, bare openvino_genai
        2026.4, Qwen3.5-4B-int4 on CPU, two synthetic images]. Until then an
        image turn fell back to the thinking template, which is why thinking
        VLMs (Qwen3.5, Qwen3.8) could not answer a one-word vision question.

        In: the request's role/content messages and its image tensors (kept
        for the signature; the tags in the text are what carry them). Out: the
        rendered prompt string to pass with raw_prompt=True, or None when the
        switch is unavailable or the render fails.
        """
        if not self._nothink_ok:
            return None
        try:
            return str(self.pipe.get_tokenizer().apply_chat_template(
                raw_messages, True, extra_context=_NOTHINK_CONTEXT))
        except Exception as e:
            print(f"{datetime.now():%H:%M:%S} -- [{self.device_name}] no-think render "
                  f"failed ({e}); falling back to the pipeline's template", flush=True)
            return None

    def render_roles_prompt(self, raw_messages, always=False):
        """The chat template rendered over the real roles, earlier thinking included, or None.

        Why: a VLM slot otherwise gets the whole history flattened into one
        user message (parse_messages' text_prompt), so an earlier assistant
        turn has no message for its thinking to attach to and the template
        never sees it. Rendering the roles lets the template put that
        thinking in the model's native form: for Muse Glimmer the
        `assistant to=self` channel on every earlier turn [OBSERVED
        2026-12-08, genai 2026.5.0 Tokenizer.apply_chat_template].
        Called when the history carries thinking, so a client that does
        not send it back (OpenCode) keeps the flattened prompt that Glimmer
        1.0's 4/4 agent probe ran on. Also called, with always=True, for every
        tool turn on a slot with roles_for_tools (Glimmer 1.5), which cannot
        be trusted with a flattened tool history (_wants_roles_for_tools).

        Without always, used only when the template actually keeps some of
        that thinking.
        Templates differ, and on nopilot's probe history (thinking before the
        last user message) only Glimmer's kept it. Qwen3.5, Qwen3-VL,
        Qwen2.5-VL and gemma-4-26B rendered but dropped it, the Qwen3
        convention. gemma-4-E4B's and Qwen3.8's templates do not render
        through genai's minja at all [OBSERVED 2026-12-08, genai 2026.5.0,
        B60 box]. Switching those models to a role-rendered prompt would change
        its shape for nothing, so they keep the flattened one.

        In: raw_messages with their reasoning_content (and image tags in the
        text, which pass through as in render_nothink_prompt); always=True
        skips the kept-thinking test. Out: the rendered prompt, for
        raw_prompt="roles"; None when the render fails (said once per load)
        or keeps none of the thinking, and the caller keeps the flattened
        prompt.
        """
        try:
            out = str(self.pipe.get_tokenizer().apply_chat_template(raw_messages, True))
        except Exception as e:
            if not getattr(self, "_roles_render_noted", False):
                self._roles_render_noted = True
                first = str(e).strip().splitlines()[0] if str(e).strip() else repr(e)
                print(f"{datetime.now():%H:%M:%S} -- [{self.device_name}] this model's chat "
                      f"template does not render here ({first[:120]}); earlier thinking "
                      f"sent back is not passed to it", flush=True)
            return None
        if always:
            return out
        kept = any(m["reasoning_content"].strip()[:60] in out
                   for m in raw_messages if m.get("reasoning_content"))
        return out if kept else None

    def preseeded_for(self, raw_prompt):
        """Whether THIS turn's prompt ends inside an open <think> block.

        Why: `think_preseeded` describes the template's default. A prompt
        pre-rendered by render_nothink_prompt (raw_prompt True) ends in a
        CLOSED block instead, and a splitter told to start inside a block
        would wait for a </think> that never comes and file the whole answer
        under reasoning_content. A prompt from render_roles_prompt
        (raw_prompt "roles") is the template's default render, so it ends the
        way the template does.

        In: False, True (no-think render) or "roles". Out: bool for
        _ThinkSplitter / _split_think. Unchanged for LLM slots.
        """
        return self.think_preseeded and raw_prompt is not True

    def _vlm_generate_once(self, text_prompt, images, gen):
        """One VLMPipeline.generate call, images optional.

        Why it exists: generate_vlm may have to run the same call twice (see
        _vlm_penalty_guard), and duplicating the images/no-images branch at
        both call sites is how the two drift apart.

        In: prompt text, a list of ov.Tensor or empty, a GenerationConfig.
        Out: whatever genai returns — caller extracts text. Caller holds the
        lock; this does not take it.
        """
        if images:
            imgs = images[0] if len(images) == 1 else images
            return self.pipe.generate(
                prompt=text_prompt, images=imgs, generation_config=gen,
            )
        return self.pipe.generate(prompt=text_prompt, generation_config=gen)

    def _is_placeholder_bounds_error(self, exc):
        """True for the genai assertion raised by a penalty over image placeholders.

        Why: some VLM exports encode image placeholders as token ids outside
        `[0, vocab_size)`, and the repetition-penalty transformer — alone
        among the penalties — walks the *prompt* ids and asserts on them.
        Matching the text is ugly but it is all genai gives us: the failure
        arrives as a generic RuntimeError from native code.

        In: any exception. Out: bool. Deliberately matches on the two stable
        fragments of the message rather than the file/line, which move
        between builds. [OBSERVED 2026-09-01, identical string on genai
        2026.3.0.0-3277 and 2026.5.0.0-3402.]
        """
        text = str(exc)
        return "prompt_id" in text and "vocab_size" in text

    def _vlm_penalty_guard(self, gen, images):
        """Drop the repetition penalty when this model cannot survive it with images.

        Why not just lower the global default: 1.05 is a deliberate
        compromise (see REPETITION_PENALTY) and every other VLM we serve
        takes it fine. Why not key it to an architecture: the convention
        that breaks — out-of-vocab image placeholders — belongs to the
        export, not reliably to the arch name, so the honest test is whether
        this model actually failed. The flag is set by the caller's except
        branch on first failure and costs one re-prefill, once per load.

        In: the GenerationConfig and the request's images. Out: True when the
        penalty was cleared, so the caller can log it once.
        """
        if not (images and self._rep_penalty_breaks_images):
            return False
        if getattr(gen, "repetition_penalty", 1.0) == 1.0:
            return False
        gen.repetition_penalty = 1.0
        return True

    def _warn_penalty_disabled(self):
        """Say once, per load, that image turns run without a repetition penalty."""
        print(f"{datetime.now():%H:%M:%S} -- [{self.device_name}] this model's "
              f"image placeholders are outside its vocab; repetition_penalty "
              f"disabled for image turns (text turns keep it)", flush=True)

    def _reset_vlm_state(self):
        """Clear pipeline state that a throwing generate may leave half-updated.

        Why: a VLM generate that throws part-way skips the bookkeeping that
        runs after a normal return, and a later request can then size
        `prompt_ids` from an attention mask that never advanced while
        `tokenized_history` did — dying on `Prompt ids size is less than
        tokenized history size` for every request after it until the process
        restarts. [OBSERVED 2026-09-01, reported on an Arc 140T in issue #24,
        genai 2026.3.0.0-3277: a failed image turn made every later one fail
        this way; the reporter's log shows the failure and the assertion
        three seconds apart.]

        That the state diverges at exactly that point, and that
        `finish_chat()` is the lever which reconverges it, is [INFERRED] from
        reading the genai VLMPipeline source. It is NOT reproduced locally,
        and one attempt failed to reproduce it at all: on a 140V, a bare-genai
        throw at the sampler stage (the #4405 penalty assertion) left the
        pipeline fully usable for two later requests, with and without
        `finish_chat()` [OBSERVED 2026-09-01, scripts in issue #24's probe
        set]. That throw fires after prefill; the reporter's fires inside it,
        and this machine's 27.2 GB per-allocation cap puts the allocation
        failure that causes it out of reach without a ~165k-token prompt. So
        treat this as a cheap defensive reset rather than a verified fix —
        what IS established is that calling it on a healthy pipe costs
        nothing [OBSERVED 2026-09-01, same probe].

        What it can NOT do [OBSERVED 2026-09-12, Arc 140T, issue #38]: rescue
        a slot after `CL_OUT_OF_RESOURCES`. The reporter provoked that error
        and the slot stayed dead until NoLlama was restarted, once until a
        reboot — the driver context itself is gone, as OpenVINO's own error
        text warns. That class is handled by _note_poisoned, which takes the
        slot out of service instead.

        `finish_chat()` is deprecated as of genai 2026.3 — "will be removed
        in the next major release, use generate() with a ChatHistory
        argument" — so this needs rewriting before that lands.

        In: nothing; a no-op on runtimes with no `finish_chat`. Out: nothing.
        Never raises — it runs inside an exception handler and the caller's
        original error is the one that must survive.
        """
        fin = getattr(self.pipe, "finish_chat", None)
        if fin is None:
            return
        try:
            fin()
        except Exception:
            pass

    def _rebuild_vlm_pipe(self):
        """Replace the pipeline with a fresh one before the penalty-free retry.

        Why: on genai 2026.5.0 a generate that throws in the sampler leaves
        the pipeline broken: every later generate fails with the same
        `prompt_id < vocab_size` check, text turns and penalty-free turns
        included, plain and continuous-batching backends alike, and
        finish_chat() does not clear it. Only a new pipeline does. 2026.4.1
        failed only the one request [OBSERVED 2026-12-08, B60, driver
        32.0.101.8976, Phi-3.5-vision-instruct-int4-ov, bare genai and
        through the server: 2026.5.0 failed all four turns after the first,
        2026.4.1 passed all four]. A KV-pool overflow is refused before the
        request enters the scheduler and does not poison, so this is called
        for the placeholder-bounds error only.

        Cost: one pipeline build, once per load, because the guard skips the
        penalty up front after that. The prefix cache starts empty.

        In: nothing; caller holds self.lock, self.pipe is a VLM pipe that
        just threw. Out: self.pipe rebuilt in place, status unchanged. If the
        build raises, the slot goes to idle_unloaded via _reload_failed (the
        next request reloads) and the error propagates.
        """
        print(f"{datetime.now():%H:%M:%S} -- [{self.device_name}] rebuilding the "
              f"pipeline before the retry (a failed generate leaves it unusable)",
              flush=True)
        self.pipe = None
        import gc
        gc.collect()  # free the old pipe's KV pool before allocating a new one
        try:
            self._build_pipeline(self.model_dir, True)
        except Exception as e:
            self._reload_failed(e)
            raise
        self.prewarmed = False

    def generate_vlm(self, text_prompt, images, gen, raw_prompt=False, usage=None):
        """VLM generate — images optional.

        Retries once without the repetition penalty when the model turns out
        to encode image placeholders out of vocab, on a rebuilt pipeline
        (_rebuild_vlm_pipe); see _vlm_penalty_guard.
        A poisoned driver context takes the slot out of service instead, and
        does it before any other recovery runs — see the handler below.
        `raw_prompt` says text_prompt is already a rendered chat prompt
        (render_nothink_prompt), so the pipeline must not template it again;
        the caller pairs it with preseeded_for(). `usage`, when given, is the
        request's own dict and receives the token counts (extract_usage) —
        per request, never on the slot, because the next request may already
        hold the lock by the time the caller reads it.
        """
        if raw_prompt:
            gen.apply_chat_template = False
        with self.lock:
            self._vlm_penalty_guard(gen, images)
            try:
                result = self._vlm_generate_once(text_prompt, images, gen)
            except Exception as e:
                # Poisoned context is checked first and short-circuits,
                # because _reset_vlm_state issues an OpenCL call and that is
                # the one thing OpenVINO's own error text says may hang after
                # this error. It does worse than hang: a slot left "ready"
                # here reaches the idle watchdog, whose unload() aborted the
                # whole process [OBSERVED 2026-09-12, Arc 140T, issue #38 —
                # `Fatal Python error: Aborted`, current thread
                # _idle_watchdog inside unload()].
                if _is_poisoned_context_error(e):
                    self._note_poisoned(e)
                    raise
                # Unwedge before anything else: a throw skipped the
                # pipeline's own state reset, so both the retry below and
                # any later request would fail on stale history.
                self._reset_vlm_state()
                if not (images and self._is_placeholder_bounds_error(e)
                        and getattr(gen, "repetition_penalty", 1.0) != 1.0):
                    raise
                self._rep_penalty_breaks_images = True
                self._warn_penalty_disabled()
                gen.repetition_penalty = 1.0
                self._rebuild_vlm_pipe()  # genai 2026.5.0: the pipe that threw stays broken
                result = self._vlm_generate_once(text_prompt, images, gen)
            self.last_used = time.time()
        extract_usage(result, usage)
        text = extract_text(result)
        if self._atem:
            atem = _AtemPlainFilter()
            text = atem.feed(text) + atem.close()
        return text

    def generate_llm(self, raw_messages, gen, prompt=None, usage=None):
        """LLM generate — non-streaming.

        Why the try/except around one call: this is the only LLM path that
        does not go through stream_tokens, so without it a poisoned driver
        context reached on a non-streaming request would leave the slot
        "ready" and the idle watchdog would later unload it — which aborts
        the process [OBSERVED 2026-09-12, issue #38]. The error still
        propagates; _note_poisoned only records it.

        In: OpenAI-shaped messages and a GenerationConfig; `prompt`, when
        given, is an already-rendered chat prompt (render_native_tool_prompt)
        and is generated as-is with the pipeline's template off; `usage`, when
        given, receives the token counts (see generate_vlm for why it is per
        request). Out: the answer text; raises whatever genai raised, slot
        marked out of service first if the context is gone.
        """
        if prompt is not None:
            gen.apply_chat_template = False
            history = prompt
        else:
            history = ovg.ChatHistory()
            for msg in raw_messages:
                history.append(_raw_entry(msg["role"], msg["content"], msg.get("reasoning_content")))
            _apply_thinking_switch(history, raw_messages)
        _apply_tuning(gen, self)
        with self.lock:
            try:
                result = self.pipe.generate(history, gen)
            except Exception as e:
                self._note_poisoned(e)
                raise
            self.last_used = time.time()
        ttft_ms, _ = extract_perf(result)
        if ttft_ms is not None:
            self.last_ttft_ms = ttft_ms
        extract_usage(result, usage)
        return extract_text(result)

    def _note_poisoned(self, e):
        """Take the slot out of service after a GPU error the driver cannot
        recover from, so clients get one clear refusal instead of a failure
        per request.

        Why: after `CL_OUT_OF_RESOURCES` every later request on the slot
        fails or hangs until the process restarts [OBSERVED 2026-09-12,
        issue #38]. Marking status "error" makes _slot_serviceable route
        around it, /health show the reason, and the operator restart once
        rather than watch a stream of `!!` lines.

        Why every generate path calls it, streaming or not: status "error"
        is also what keeps the slot away from _idle_watchdog, and unloading
        a poisoned slot aborts the process rather than the request [OBSERVED
        2026-09-12, same reporter — `Fatal Python error: Aborted` inside
        unload()]. A path that catches a generate error without calling this
        leaves that abort reachable, which is how the non-streaming routes
        did until 2026-09-13.

        In: the exception from a generate. Out: nothing; sets status and
        error_reason only for the poisoned-context class, no-op otherwise.
        Never raises — callers are in except blocks re-raising the original.
        """
        if not _is_poisoned_context_error(e):
            return
        self.status = "error"
        self.error_reason = ("GPU driver context poisoned (CL_OUT_OF_RESOURCES); "
                             "restart NoLlama — if it recurs, reboot")
        print(f"{datetime.now():%H:%M:%S} !! [{self.device_name}] slot taken out of "
              f"service: {self.error_reason}", flush=True)

    def _check_stall(self, limit):
        """Take the slot out of service when its generation has gone silent.

        Why: a generate call can hang inside the native code with the lock
        held. The SSE heartbeat then kept every waiting client alive for
        good, and each new request queued behind it
        [OBSERVED 2026-12-11, Glimmer on the B60: no token for over six
        hours, one thread at a full core, no driver reset]. Nothing can stop
        such a call from Python, so the slot says so: status "error", reason
        in /health, waiting streams end with an error (_stall_error), and the
        idle watchdog leaves it alone.

        Why a slow machine is not harmed for good: the pulse starts when the
        lock is taken, not when the request arrives, and if a token does come
        after all, _end_pulse puts the slot back in service.

        In: seconds of silence allowed. Out: True when this call marked the
        slot. Streamed generations only; a blocking one shows no progress.
        """
        pulse = self._pulse
        if self.stalled or pulse is None or time.monotonic() - pulse < limit:
            return False
        self.stalled = True
        self.status = "error"
        self.error_reason = (f"generation hung: no token for {limit:.0f}s "
                             "(--stall-timeout); restart NoLlama")
        self._cancel.set()  # if it ever wakes up, stop at the first token
        print(f"{datetime.now():%H:%M:%S} !! [{self.device_name}] slot taken out of "
              f"service: {self.error_reason}", flush=True)
        return True

    def _stall_error(self):
        """End a waiting stream on a stalled slot: True when the caller must return.

        Why both seams ask on every quiet heartbeat: the hung request and
        those queued behind its lock would otherwise get keep-alives forever.
        Sets _stream_error, which the consumers turn into an error frame.
        """
        if not self.stalled:
            return False
        self._stream_error = RuntimeError(self.error_reason)
        return True

    def _end_pulse(self):
        """The streamed generate call returned or raised: no pulse to watch.

        Why it also clears a stall: a call that comes back was slow, not
        hung, and the slot works. A poisoned context is marked after this
        (_note_poisoned) and stays marked.
        """
        self._pulse = None
        if self.stalled:
            self.stalled = False
            self.status, self.error_reason = "ready", None
            print(f"{datetime.now():%H:%M:%S} -- [{self.device_name}] the stalled "
                  f"generation came back; slot in service again", flush=True)

    def cancel(self):
        """Signal the generation that currently holds the lock to stop.

        Why: /v1/cancel and the web UI's stop button target "whatever is
        generating now". self._cancel is rebound to each request's own token
        as its worker takes the lock, so setting it here reaches only that
        request — never one still queued behind it.
        """
        self._cancel.set()

    def stream_tokens(self, raw_messages, gen, heartbeat, tag="", cancel=None, prompt=None,
                      usage=None):
        """Low-level token stream — the seam between backend and protocol.

        Yields str (a decoded text chunk) as soon as one exists, or None when
        `heartbeat` seconds passed with no chunk and the generation worker is
        still alive (the caller decides: SSE pings, ndjson aborts). Terminates
        when generation completes, was cancelled, or the worker died.

        `cancel` is THIS request's cancel token (a threading.Event); the
        consumer creates it, reads it for was_cancelled, and sets it in its
        finally. The worker binds self._cancel to it inside the lock so
        slot.cancel() (/v1/cancel) reaches the active generation. A token
        already set when the worker gets the lock skips generate entirely —
        the client left while we were queued.

        Why a per-request token and not one shared flag: with one flag,
        request A's finally (`_cancel.set()`, the disconnect safety net) runs
        AFTER A's worker has released the lock — by then queued request B's
        worker has taken the lock and cleared the flag, so A's stale set()
        cancels B at its first token. Deterministic whenever two requests
        overlap, which every agent client does (OpenCode fires a title request
        beside each turn). [OBSERVED 2026-09-11, Qwen3-8B on a 285K iGPU
        through OpenCode 1.18.30: the 30k-char turn died "(cancelled)" with 0
        tokens exactly one prefill after the 2k-char title request finished;
        same shape as issue #40 on a B390.] Clearing inside the lock, the
        previous defence, assumed the opposite ordering.

        Owns: the worker thread, self.lock around generate, last_used, and
        recording any backend exception in self._stream_error (None on
        success) before terminating. Does NOT touch last_ttft_ms, set the
        token on exit, or emit protocol frames — those belong to the
        consumers. The safety net MUST stay in the consumers: a generator's
        finally also runs on normal exhaustion, which would make
        was_cancelled read True on every completed stream.

        `prompt`, when given, is an already-rendered chat prompt
        (render_native_tool_prompt): generated as-is, template off, and
        raw_messages is then ignored.

        `usage`, when given, is filled by the worker from generate's return
        value (extract_usage) BEFORE the end sentinel is queued, so it is
        complete once this generator is exhausted and not a moment sooner.
        """
        if prompt is not None:
            gen.apply_chat_template = False
            history = prompt
        else:
            history = ovg.ChatHistory()
            for msg in raw_messages:
                history.append(_raw_entry(msg["role"], msg["content"], msg.get("reasoning_content")))
            _apply_thinking_switch(history, raw_messages)
        _apply_tuning(gen, self)

        token_queue = Queue()
        self._stream_error = None
        if cancel is None:
            cancel = threading.Event()

        def streamer_callback(token):
            self._pulse = time.monotonic()
            if cancel.is_set():
                return True  # stop generation
            token_queue.put(token)
            return False

        def _generate():
            try:
                with self.lock:
                    if cancel.is_set():
                        return  # client gone while we were queued; don't prefill for nobody
                    self._cancel = cancel
                    self._pulse = time.monotonic()
                    try:
                        result = self.pipe.generate(history, gen, streamer_callback)
                    finally:
                        self._end_pulse()
                    self.last_used = time.time()
                extract_usage(result, usage)
            except Exception as e:
                self._stream_error = e
                print(f"{datetime.now():%H:%M:%S} !! [{self.device_name}] "
                      f"{tag}generate error: {explain_genai_error(e, self)}", flush=True)
                self._note_poisoned(e)
            finally:
                token_queue.put(None)

        t = threading.Thread(target=_generate, daemon=True)
        t.start()

        while True:
            try:
                token = token_queue.get(timeout=heartbeat)
            except Empty:
                if not t.is_alive():
                    return  # worker died without the sentinel — defensive
                if self._stall_error():
                    return
                yield None  # heartbeat marker
                continue
            if token is None:
                return
            yield token

    def stream_vlm_tokens(self, text_prompt, images, gen, heartbeat, tag="", cancel=None,
                          raw_prompt=False, usage=None):
        """VLM twin of stream_tokens — same contract, over VLMPipeline.

        Why a separate seam: VLMPipeline.generate takes prompt+images, not a
        ChatHistory, and its decoded text has had special tokens stripped, so
        Muse Glimmer's channel routing has to be rebuilt here by
        _AtemPlainFilter before any consumer sees a chunk (the LLM seam has no
        such step). Everything else — worker thread, lock, the per-request
        `cancel` token bound to self._cancel INSIDE the lock, _stream_error,
        None heartbeats, no finally-side cancel — matches stream_tokens (see
        its docstring for why the token is per request); the two must NOT be
        unified, the generate call and the filter step are the genuine
        differences. `usage` is filled the same way as in stream_tokens, from
        whichever generate call (first or penalty-free retry) completed.

        Yields translated str chunks, or None per `heartbeat` quiet seconds.
        """
        token_queue = Queue()
        self._stream_error = None
        atem = _AtemPlainFilter() if self._atem else None
        if cancel is None:
            cancel = threading.Event()

        def streamer_callback(token):
            self._pulse = time.monotonic()
            if cancel.is_set():
                return True  # stop generation
            token_queue.put(token)
            return False

        def _generate():
            try:
                with self.lock:
                    if cancel.is_set():
                        return  # client gone while we were queued
                    self._cancel = cancel
                    if raw_prompt:
                        gen.apply_chat_template = False  # already rendered, see generate_vlm
                    self._vlm_penalty_guard(gen, images)
                    kwargs = dict(prompt=text_prompt, generation_config=gen,
                                  streamer=streamer_callback)
                    if images:
                        kwargs["images"] = images[0] if len(images) == 1 else images
                    self._pulse = time.monotonic()
                    try:
                        result = self.pipe.generate(**kwargs)
                    except Exception as e:
                        # Same one-shot retry as generate_vlm. Safe to replay
                        # here because the assertion fires in the sampler
                        # before any token reaches streamer_callback, so the
                        # consumer has seen nothing to un-send.
                        self._reset_vlm_state()
                        if not (images and self._is_placeholder_bounds_error(e)
                                and getattr(gen, "repetition_penalty", 1.0) != 1.0):
                            raise
                        self._rep_penalty_breaks_images = True
                        self._warn_penalty_disabled()
                        gen.repetition_penalty = 1.0
                        self._rebuild_vlm_pipe()  # see generate_vlm
                        self._pulse = time.monotonic()
                        result = self.pipe.generate(**kwargs)
                    finally:
                        self._end_pulse()
                    self.last_used = time.time()
                extract_usage(result, usage)
            except Exception as e:
                self._stream_error = e
                print(f"{datetime.now():%H:%M:%S} !! [{self.device_name}] "
                      f"{tag}VLM generate error: {explain_genai_error(e, self)}", flush=True)
                self._note_poisoned(e)
            finally:
                token_queue.put(None)

        t = threading.Thread(target=_generate, daemon=True)
        t.start()

        while True:
            try:
                token = token_queue.get(timeout=heartbeat)
            except Empty:
                if not t.is_alive():
                    return  # worker died without the sentinel — defensive
                if self._stall_error():
                    return
                yield None  # heartbeat marker
                continue
            if token is None:
                break
            if atem is not None:
                token = atem.feed(token)
            if token:
                yield token
        if atem is not None:
            tail = atem.close()
            if tail:
                yield tail

    def stream_vlm(self, text_prompt, images, gen, completion_id, created, t0,
                   raw_prompt=False, include_usage=False):
        """VLM generate — SSE streaming. Protocol layer over stream_vlm_tokens().

        Same frames as stream_llm (keep-alive on None, reasoning_content for
        <think> spans, wall-clock TTFT on the first token). It used to abort
        after 180 quiet seconds with no keep-alive, which on a big prompt
        ended the stream mid-prefill; now it pings like the LLM path.
        `raw_prompt` reaches both the seam (no re-templating) and the splitter
        (preseeded_for), which must agree or the answer is filed as reasoning.
        `include_usage` is the request's stream_options.include_usage.
        """
        cancel, usage = threading.Event(), {}
        yield from self._sse_stream(
            self.stream_vlm_tokens(text_prompt, images, gen, heartbeat=HEARTBEAT_SECS,
                                   cancel=cancel, raw_prompt=raw_prompt, usage=usage),
            completion_id, created, t0, cancel, tag="VLM ",
            preseeded=self.preseeded_for(raw_prompt), usage=usage,
            include_usage=include_usage,
            max_tokens=getattr(gen, "max_new_tokens", None))

    def stream_llm(self, raw_messages, gen, completion_id, created, t0, include_usage=False):
        """LLM generate — SSE streaming. Protocol layer over stream_tokens().
        `include_usage` is the request's stream_options.include_usage."""
        cancel, usage = threading.Event(), {}
        yield from self._sse_stream(
            self.stream_tokens(raw_messages, gen, heartbeat=HEARTBEAT_SECS, cancel=cancel,
                               usage=usage),
            completion_id, created, t0, cancel, usage=usage, include_usage=include_usage,
            max_tokens=getattr(gen, "max_new_tokens", None))

    def _sse_stream(self, tokens, completion_id, created, t0, cancel, tag="", preseeded=None,
                    usage=None, include_usage=False, max_tokens=None):
        """Turn a token seam into OpenAI SSE frames — shared by stream_llm/stream_vlm.

        Why one body: the two paths differed only in which seam fed them, and
        the frame rules must stay identical or clients see two dialects:
        None -> empty-content keep-alive (resets content- and byte-based
        watchdogs alike, a no-op for message assembly); first token stamps
        wall-clock TTFT; <think> spans go out as reasoning_content via
        _ThinkSplitter; the client-disconnect safety net (finally:
        _cancel.set()) lives HERE, not in the seam — see stream_tokens.

        In: a stream_tokens-shaped generator; `preseeded` overrides the
        slot default for this turn (stream_vlm passes preseeded_for());
        `usage` is the dict the seam fills, complete once `tokens` is
        exhausted. Ends with finish_reason stop / cancelled / error, then —
        only when `include_usage` — a `choices: []` chunk carrying usage, then
        [DONE]; the log line prints after, using the runtime's token count
        when it has one (the chunk count undercounts, see extract_usage).

        [DOCUMENTED, OpenAI Chat Completions API reference, stream_options]
        The usage chunk is opt-in, goes last before [DONE], and has an empty
        choices list. Sending it unasked breaks clients that index choices[0]
        on every chunk, hence the flag.
        """
        token_count = 0
        was_cancelled = False
        done = False  # set only after [DONE]; False in finally means the client left
        splitter = _ThinkSplitter(self.think_preseeded if preseeded is None else preseeded)

        def frame(delta, finish=None):
            return "data: " + json.dumps({
                "id": completion_id, "object": "chat.completion.chunk",
                "created": created, "model": self.model_name,
                "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
            }) + "\n\n"

        try:
            yield frame({"role": "assistant"})
            for token in tokens:
                if token is None:
                    yield frame({"content": ""})  # keep-alive during a long prefill
                    continue
                if token_count == 0:
                    # Wall-clock TTFT: prefill is over when the first token lands.
                    self.last_ttft_ms = (time.perf_counter() - t0) * 1000
                token_count += 1
                for kind, text in splitter.feed(token):
                    yield frame({_DELTA_KEY[kind]: text})
            for kind, text in splitter.close():
                yield frame({_DELTA_KEY[kind]: text})

            # Capture state BEFORE the finally-block safety-net sets the token
            was_cancelled = cancel.is_set()
            if self._stream_error is not None:
                yield frame({"content": f"\n[error: {explain_genai_error(self._stream_error, self)}]"},
                            "error")
            else:
                yield frame({}, "cancelled" if was_cancelled else
                            ("length" if _hit_token_cap(usage, token_count, max_tokens)
                             else "stop"))
                if include_usage:
                    yield _usage_frame(completion_id, created, self.model_name, usage)
            yield "data: [DONE]\n\n"
            done = True
        finally:
            # Safety net: if client disconnects, stop OUR generation (own token,
            # never the slot flag — that cancelled the next queued request)
            cancel.set()
            if not done:
                # GeneratorExit skips everything after this block, so a request
                # whose client hung up would otherwise leave NO log line at all
                # — six such requests went unrecorded for 85 min on 2026-09-11.
                print(f"{datetime.now():%H:%M:%S} -> [{self.device_name}] {tag}client gone after "
                      f"{time.perf_counter() - t0:.1f}s, {token_count} tokens sent "
                      f"(generation stops at its next token)", flush=True)

        elapsed = time.perf_counter() - t0
        token_count = (usage or {}).get("completion_tokens", token_count)
        tps = token_count / elapsed if elapsed > 0 else 0
        err_tag = " (cancelled)" if was_cancelled else (" (error)" if self._stream_error else "")
        ttft = (f", TTFT {self.last_ttft_ms:.0f}ms" if token_count and
                self.last_ttft_ms is not None else "")
        print(f"{datetime.now():%H:%M:%S} -> [{self.device_name}] {tag}"
              f"{token_count} tokens in {elapsed:.1f}s ({tps:.1f} tok/s{ttft}){err_tag}",
              flush=True)

    @property
    def info(self):
        """This slot's block in /health — keys are read by the web UI status dot
        and by external launchers, so they are API surface, not just logging."""
        return {
            "status": self.status,
            "model": self.model_name,
            "type": self.model_type,
            "device": self.device_full,
            "device_name": self.device_name,   # canonical NPU/GPU/CPU (routing/checks)
            "tools": _tools_supported(self),    # can this slot drive an agent loop?
            "prewarmed": self.prewarmed,        # did the --prewarm prefill succeed
            "kv_pool_gb": self.kv_pool_gb or None,  # resolved KV pool (null: no prefix cache)
            "last_ttft_ms": (round(self.last_ttft_ms)
                             if self.last_ttft_ms is not None else None),
            "reason": self.error_reason,        # why not ready: poisoned context, failed warmup, failed reload
        }


# ---------------------------------------------------------------------------
# Stream filters: ATEM channels, <think> spans, tool-call gating
# ---------------------------------------------------------------------------

class _AtemPlainFilter:
    """ATEM channel translator for the GenAI path, where the markers are gone.

    VLMPipeline strips special tokens when decoding (GenerationConfig has no
    skip_special_tokens; only Tokenizer.decode takes one, and the pipeline
    doesn't expose it), so there is no <|start|> or <|message|> to key on
    (the marker-keyed filter went with the optimum backend, 2026-11-08). What survives of Muse Glimmer's channel framing is
    the routing the model emits as ordinary text: generation begins mid-header
    (the prompt ends with '<|start|>assistant'), so the stream opens with
    'to=self' glued straight onto the reasoning, and the channel switch
    arrives as 'assistant to=user' glued onto the answer — the <|eom|><|start|>
    pair between them detokenizes to nothing. [OBSERVED 2026-08-18] shape
    verified against real VLMPipeline output (B60).

    Surface: to=self content -> <think>...</think>,
    to=user -> plain text; tool calls are ordinary text and pass through to
    parse_tool_calls. A tool turn switches to a to=<name> channel instead of
    to=user, and that header — 'assistant to=<name>' glued straight onto the
    call's opening '<' — closes the think block and is dropped, before the
    first call and between calls alike. When the header is the only place
    the call is named, or the only opener it has, it becomes the missing
    '<tool_call>' / '<function=name>' instead (_header_call). The '<' is the delimiter: a channel
    name is glued to its content, so the name ends where the markup starts.
    A bare <atem:function_calls> with no header still closes the block too.

    Why the header and not the markup: the call's markup depends on our
    rendering. Under the default Qwen-XML tool prompt Glimmer writes
    'assistant to=glob<tool_call>...', and keying on <atem:function_calls>
    alone left every such call inside <think>: it went out as
    reasoning_content and OpenCode saw an empty turn [OBSERVED 2026-12-08,
    B60, agent probe 0/6, all "never called a tool", --debug raw dump].

    Necessarily more fragile than keying on markers — 'assistant to=user'
    could legitimately occur inside reasoning content — but the alternative
    is raw channel soup in every client. A recipient mentioned in prose is
    not followed by '<', so it stays reasoning.

    Glimmer 1.5 adds to=commentary: text the user should see while the turn
    goes on, usually one sentence before a tool call. It is answer text, and
    afterwards the model may go back to to=self, so a turn can hold several
    think blocks. Before this it stayed inside <think>, or leaked its header
    when it came first [OBSERVED 2026-12-26, Muse-Glimmer-1.5-30B-int4-ov,
    285K iGPU, genai 2027.0.0.0-3853: '...then tool.assistant to=commentaryI
    am about to read notes.txt to find the code inside it.assistant to=self
    Now tool call' + the call, --debug raw dump].
    """

    _OPENERS = ("to=self", "to=user", "to=commentary")
    _SWITCH = "assistant to=user"
    _COMMENT = "assistant to=commentary"
    _SELF = "assistant to=self"
    _TOOL_XML = "<atem:function_calls>"
    _HDR = "assistant to="
    _PARAM = "<parameter="
    _FUNC = "<function="
    # A tool channel: any recipient but user/self/commentary, then the call's '<'. A
    # stray '>' and whitespace may sit between them ('assistant to=read>\n
    # <function=read>'). Without that allowance the call stayed inside
    # <think> [OBSERVED 2026-12-09, B60, CB backend, byte-identical to the
    # server's --debug dump].
    _TOOL_HDR = re.compile(r"assistant to=(?!(?:user|self|commentary)(?![\w.]))([\w.]+)>?\s*(?=<)")
    _LEAD_HDR = re.compile(r"to=([\w.]+)>?\s*(?=<)")

    def _header_call(self, buf, m):
        """What a matched tool-channel header becomes, or None to wait for more text.

        Why: the header is not always redundant. Usually '<tool_call><function=
        read>' follows it and it is dropped. But Glimmer also writes
        'assistant to=read<parameter=filePath>...</function></tool_call>',
        where the recipient is the only place the function's name appears.
        Dropping it there lost the call, and the turn ended. That was both
        agent-probe 'fix' failures of a run [OBSERVED 2026-12-09, B60,
        greedy on the CB backend, raw chunks before this filter]. The plain
        pipeline, on the same prompt, wrote the full Qwen-XML form.

        The same header also stands in for a missing '<tool_call>':
        'assistant to=read>\\n<function=read>...</function>\\n</tool_call>'
        has no opener of its own. The block parser saw only the next
        call's wrapped block, and the first call was lost [OBSERVED
        2026-12-09, same dump].

        In: the buffer and a _TOOL_HDR/_LEAD_HDR match in it. Out:
        '<tool_call>\\n<function=NAME>\\n' when '<parameter=' follows (a
        'functions.' prefix is cut, as ATEM recipients carry one).
        '<tool_call>\\n' when '<function=' follows. '' when anything else
        follows, such as '<tool_call>' or ATEM XML. None when the text so far
        could still become either tag, so the caller holds it.
        """
        rest = buf[m.end():]
        if rest.startswith(self._PARAM):
            name = m.group(1)
            if name.startswith("functions."):
                name = name[len("functions."):]
            return f"<tool_call>\n<function={name}>\n"
        if rest.startswith(self._FUNC):
            return "<tool_call>\n"
        if any(len(rest) < len(t) and t.startswith(rest) for t in (self._PARAM, self._FUNC)):
            return None
        return ""

    def __init__(self):
        """Fresh filter, one per generation — state below is per-stream."""
        self._buf = ""
        # header -> think | commentary | answer. commentary can go back to
        # think; answer is final.
        self._state = "header"

    def _held_tail(self):
        """Length of the buffer tail that could be the start of a marker."""
        best = 0
        for mk in (self._SWITCH, self._TOOL_XML):
            for ln in range(min(len(self._buf), len(mk) - 1), 0, -1):
                if mk.startswith(self._buf[-ln:]):
                    best = max(best, ln)
                    break
        return max(best, self._header_tail())

    def _header_tail(self):
        """Length of the buffer tail that could still become a tool-channel header.

        Why: the header is only recognisable once the '<' after the recipient
        name arrives, and a chunk can end anywhere in 'assistant to=glob'.
        Emitting that tail early would leak the header into reasoning or into
        the content beside the call.

        In: the current buffer. Out: 0 when the tail cannot grow into a
        header; otherwise how many trailing characters to hold. A name may
        be followed by one '>' and whitespace before its '<'
        (_TOOL_HDR). Anything else after the name is prose, not a header,
        so it is never held.
        """
        buf = self._buf
        k = buf.rfind(self._HDR)
        if k >= 0 and re.fullmatch(r"[\w.]*(?:(?<=[\w.])>?\s*)?", buf[k + len(self._HDR):]):
            return len(buf) - k
        for ln in range(min(len(buf), len(self._HDR) - 1), 0, -1):
            if self._HDR.startswith(buf[-ln:]):
                return ln
        return 0

    def feed(self, text):
        """Translate one detokenized chunk; safe to call with any split point.

        A possible marker prefix is held back across chunks, keyed on the
        plain-text routing words that survive detokenization (see the class
        docstring for why the markers are gone on this path). In: decoded
        text, special tokens already stripped. Out: text to emit now
        ('' while a possible header/switch prefix is held).
        """
        self._buf += text
        out = []
        while self._buf:
            if self._state == "header":
                lead = self._buf.lstrip()
                opener = next((o for o in self._OPENERS if lead.startswith(o)), None)
                if opener:
                    self._buf = lead[len(opener):]
                    if opener == "to=self":
                        out.append("<think>")
                        self._state = "think"
                    elif opener == "to=commentary":
                        self._state = "commentary"
                    else:
                        self._state = "answer"
                    continue
                # Tool channel straight from the header (no reasoning first):
                # the name ends where its call starts — '<' delimits.
                m = self._LEAD_HDR.match(lead)
                if m and not lead.startswith(self._OPENERS):
                    rep = self._header_call(lead, m)
                    if rep is None:
                        break  # '<para...': hold until it is or is not a parameter
                    self._buf = rep + lead[m.end():]
                    self._state = "answer"
                    continue
                if (not lead or any(o.startswith(lead) for o in self._OPENERS)
                        or re.fullmatch(r"to=[\w.]*(?:(?<=[\w.])>?\s*)?", lead)):
                    break  # could still grow into a channel header — hold
                self._state = "answer"  # no header at all — pass through
                continue
            if self._state == "think":
                big = len(self._buf) + 1
                i = self._buf.find(self._SWITCH)
                j = self._buf.find(self._TOOL_XML)
                n = self._buf.find(self._COMMENT)
                h = self._TOOL_HDR.search(self._buf)
                pos = {"switch": i if i >= 0 else big,
                       "comment": n if n >= 0 else big,
                       "xml": j if j >= 0 else big,
                       "hdr": h.start() if h else big}
                first = min(pos, key=pos.get)
                if pos[first] < big:
                    rep = self._header_call(self._buf, h) if first == "hdr" else ""
                    if rep is None:
                        # '<para...' after the header: emit the reasoning
                        # before it, hold the header until the tag is known.
                        if h.start():
                            out.append(self._buf[:h.start()])
                            self._buf = self._buf[h.start():]
                        break
                    out.append(self._buf[:pos[first]] + "</think>\n")
                    if first == "comment":
                        self._buf = self._buf[n + len(self._COMMENT):]
                        self._state = "commentary"
                        continue
                    if first == "switch":
                        self._buf = self._buf[i + len(self._SWITCH):]
                    elif first == "hdr":
                        # Tool channel: the header goes; its name stays when
                        # it is the only name the call has (_header_call).
                        self._buf = rep + self._buf[h.end():]
                    else:
                        # Bare ATEM call: the marker is the call, keep it.
                        self._buf = self._buf[j:]
                    self._state = "answer"
                    continue
                held = self._held_tail()
                emit = self._buf[:-held] if held else self._buf
                self._buf = self._buf[-held:] if held else ""
                if emit:
                    out.append(emit)
                break
            if self._state == "commentary":
                # Visible text until the next channel. A tool header is left
                # in the buffer for the answer state, which handles it.
                hits = [(self._buf.find(mk), mk)
                        for mk in (self._SELF, self._SWITCH, self._COMMENT)]
                h = self._TOOL_HDR.search(self._buf)
                hits.append((h.start() if h else -1, None))
                hits = [x for x in hits if x[0] >= 0]
                if hits:
                    at, mk = min(hits, key=lambda x: x[0])
                    out.append(self._buf[:at])
                    self._buf = self._buf[at + len(mk or ""):]
                    if mk is None:
                        self._state = "answer"
                    elif mk == self._SELF:
                        out.append("\n<think>")
                        self._state = "think"
                    else:
                        out.append("\n\n")
                        self._state = "answer" if mk == self._SWITCH else "commentary"
                    continue
                held = self._header_tail()
                out.append(self._buf[:-held] if held else self._buf)
                self._buf = self._buf[-held:] if held else ""
                break
            # answer: pass through, minus the header in front of each further
            # call ('</tool_call>assistant to=glob<tool_call>'), or the header
            # turned into the call's opener (_header_call).
            parts, pos, pending = [], 0, None
            for m in self._TOOL_HDR.finditer(self._buf):
                rep = self._header_call(self._buf, m)
                if rep is None:
                    pending = m.start()
                    break
                parts.append(self._buf[pos:m.start()] + rep)
                pos = m.end()
            if pending is not None:
                out.append("".join(parts) + self._buf[pos:pending])
                self._buf = self._buf[pending:]
                break
            self._buf = "".join(parts) + self._buf[pos:]
            held = self._header_tail()
            emit = self._buf[:-held] if held else self._buf
            self._buf = self._buf[-held:] if held else ""
            if emit:
                out.append(emit)
            break
        return "".join(out)

    def close(self):
        """Flush whatever remains (stream ended mid-channel)."""
        rest, self._buf = self._buf, ""
        if self._state == "think":
            self._state = "answer"
            return rest + "</think>\n"
        return rest


def _prompt_preseeds_think(tokenizer):
    """True when the chat template itself opens a <think> block at the end of the prompt.

    Why: Qwen3.5/3.8-style templates append '<think>\n' to the assistant turn,
    so the model emits only the CLOSING tag — a splitter waiting for '<think>'
    streams the whole reasoning as content [OBSERVED 2026-08-30, Qwen3.8-27B
    on 2026.3.1: 'We need to respond only with...</think>\n\nHELLO!' arrived
    entirely in delta.content]. Rendering one dummy turn through the loaded
    tokenizer answers it exactly, per model, at load time.

    In: a genai Tokenizer (pipe.get_tokenizer()); None is accepted. Out: bool — False on any failure (no
    template, runtime without apply_chat_template), never an exception.
    """
    if tokenizer is None:
        return False
    msgs = [{"role": "user", "content": "hi"}]
    try:
        rendered = tokenizer.apply_chat_template(msgs, add_generation_prompt=True)
    except Exception:
        return False
    return str(rendered).rstrip().endswith("<think>")


def _wants_bare_tool_tag(tokenizer):
    """True when the chat template finds tool results by a literal `<tool_response>`.

    Why: Qwen3, Qwen3.5 and Qwen3.8 look for the last real question with
    content.startswith('<tool_response>'). A tag carrying the tool's name
    fails that test, so the result counts as a new question and the thinking
    from the running tool chain is dropped. Qwen3-Coder, Qwen3-VL, Nemotron
    and LFM2 have no such test [OBSERVED 2026-12-26, templates on disk].

    In: a genai Tokenizer, or None. Out: bool; False without a template.
    """
    try:
        return bool(re.search(r"""startswith\(\s*['"]<tool_response>""", tokenizer.chat_template or ""))
    except Exception:
        return False


def _wants_roles_for_tools(tokenizer):
    """True when this Muse Glimmer's tool turns need the real roles (1.5, not 1.0).

    Why: a VLM slot flattens the history into one user message, so a tool
    result arrives as text the user typed. Glimmer 1.5 called that history an
    injection attempt and spent its whole budget thinking about it; with the
    roles rendered it answered [OBSERVED 2026-12-26, 285K iGPU, genai
    2027.0.0.0-3853, Muse-Glimmer-1.5-30B-int4-ov, one greedy run each].
    Over 36 turns per shape it answered from the tool result in 20 flattened
    and 30 with roles [OBSERVED 2026-12-26, RTX 5090, llama.cpp build 10685,
    Q4_K_M, raw prompts; docs/dev/models.md].
    Glimmer 1.0 keeps the flattened prompt, which its 4/4 agent probe ran on.
    Both say model_type muse_glimmer, so the template tells them apart: only
    1.5's has the commentary channel.

    Every tool turn, not only those with a tool result in the history: a
    prompt that changed shape on the second turn would miss the prefix cache
    and prefill an agent's whole system prompt again.

    In: a genai Tokenizer. Out: bool; False when it exposes no template.
    """
    try:
        return "to=commentary" in (tokenizer.chat_template or "")
    except Exception:
        return False


_NOTHINK_CONTEXT = {"enable_thinking": False}


def _nothink_render_ok(tokenizer):
    """True when this VLM's tokenizer renders a no-think prompt that closes the think block.

    Why: VLMPipeline.generate takes a prompt *string* and applies the chat
    template itself, so there is no ChatHistory to carry `enable_thinking`
    the way _apply_thinking_switch does on the LLM path. The lever left is to
    render the template ourselves — Tokenizer.apply_chat_template takes the
    same extra_context — and hand the pipeline the finished string with
    `apply_chat_template=False` (render_nothink_prompt). [OBSERVED 2026-09-18,
    Qwen3.8-27B-int4-ov on an Arc Pro B60 VLM slot, genai 2026.3.1] with the
    prose marker alone every "no-think" turn still opened with 119-2491
    chars of reasoning and a 600-token story budget was spent inside <think>,
    returning empty content.

    Why not VLMPipeline.set_chat_template: it throws "Chat mode is not
    supported" (continuous_batching_adapter.hpp:153) on the prefix-caching
    backend every GPU/CPU VLM slot runs on [OBSERVED 2026-09-18, same box].

    Verified by rendering one dummy turn: only a result ending in a *closed*
    block counts, so a template without the switch degrades to the old
    prose-only behaviour rather than to a broken prompt.

    In: a genai Tokenizer (pipe.get_tokenizer()) or None. Out: bool. Never
    raises.
    """
    if tokenizer is None:
        return False
    try:
        rendered = tokenizer.apply_chat_template([{"role": "user", "content": "hi"}],
                                                 True, extra_context=_NOTHINK_CONTEXT)
    except Exception:
        return False
    return str(rendered).rstrip().endswith("</think>")


class _ThinkSplitter:
    """Incremental <think>...</think> splitter: reasoning vs answer, any split point.

    Why: OpenAI-compatible agent clients (OpenCode, and the Zed/LM Studio
    style of consumer) render live reasoning from `delta.reasoning_content`
    and treat `delta.content` as the answer; a <think> block inside content
    shows up as prose, or sits behind a "Thinking" spinner until the turn
    ends (issue #36). Models emit the tags as ordinary text and a tag can
    straddle two decoded chunks, so a possible tag prefix at the buffer tail
    is held back rather than emitted — the same dance as the ATEM filters,
    which run before this and produce the tags it keys on.

    In: decoded text chunks. Out of feed()/close(): an ordered list of
    (kind, text) with kind 'reasoning' or 'content'. A block that holds only
    whitespace (what a /no_think turn produces) is dropped, and the newlines
    a model puts right after </think> are trimmed from the answer. Under
    --think-in-content everything is 'content', tags included.
    """

    _OPEN = "<think>"
    _CLOSE = "</think>"

    def __init__(self, preseeded=False):
        """Fresh splitter, one per generation — state below is per-stream.

        preseeded: the chat template already opened a think block (see
        _prompt_preseeds_think), so start inside one and wait for </think>.
        """
        self._buf = ""
        self._think = bool(preseeded)
        self._think_started = False  # non-whitespace reasoning seen in this block
        self._trim_lead = False      # drop the newline(s) a model puts after </think>
        self._block = []             # reasoning text of the current think block
        self.ended_inside = False    # close() found the stream still inside a block
        self.unclosed_text = ""      # that block's text, when ended_inside

    @staticmethod
    def _held_tail(buf, tag):
        """Length of the buffer tail that could be the start of `tag`."""
        for ln in range(min(len(buf), len(tag) - 1), 0, -1):
            if tag.startswith(buf[-ln:]):
                return ln
        return 0

    def _content(self, text, out):
        """Queue an answer piece, trimming the post-</think> newlines once."""
        if self._trim_lead:
            text = text.lstrip("\n")
            if not text:
                return
            self._trim_lead = False
        if text:
            out.append(("content", text))

    def feed(self, text):
        """Split one chunk; returns the (kind, text) pieces ready to emit now."""
        out = []
        if THINK_IN_CONTENT:
            if text:
                out.append(("content", text))
            return out
        self._buf += text
        while self._buf:
            if not self._think:
                i = self._buf.find(self._OPEN)
                if i >= 0:
                    self._content(self._buf[:i], out)
                    self._buf = self._buf[i + len(self._OPEN):]
                    self._think, self._think_started = True, False
                    self._block = []
                    continue
                held = self._held_tail(self._buf, self._OPEN)
                emit, self._buf = (self._buf[:-held], self._buf[-held:]) if held else (self._buf, "")
                self._content(emit, out)
                break
            j = self._buf.find(self._CLOSE)
            if j >= 0:
                piece = self._buf[:j] if self._think_started else self._buf[:j].lstrip("\n")
                if piece.strip() or self._think_started:
                    out.append(("reasoning", piece))
                    self._block.append(piece)
                self._buf = self._buf[j + len(self._CLOSE):]
                self._think, self._trim_lead = False, True
                continue
            if not self._think_started and not self._buf.strip():
                break  # nothing but whitespace so far — may be an empty block
            held = self._held_tail(self._buf, self._CLOSE)
            emit, self._buf = (self._buf[:-held], self._buf[-held:]) if held else (self._buf, "")
            if emit:
                if not self._think_started:
                    emit = emit.lstrip("\n")
                    self._think_started = True
                out.append(("reasoning", emit))
                self._block.append(emit)
            break
        return out

    def close(self):
        """Flush what remains (stream ended mid-tag or mid-block).

        A stream that ends INSIDE a think block sets ended_inside and keeps
        the block's text in unclosed_text: Qwen3-14B writes tool calls, and
        sometimes its final answer, into a <think> it never closes, and the
        tool stream needs that text to recover them (_sse_tool_stream).
        """
        out = []
        rest, self._buf = self._buf, ""
        if self._think:
            if rest.strip() or self._think_started:
                out.append(("reasoning", rest))
            self.ended_inside = True
            self.unclosed_text = "".join(self._block) + rest
            self._think = False
        else:
            self._content(rest, out)
        return out


def _split_think(text, preseeded=False):
    """Non-streaming twin of _ThinkSplitter: (reasoning, content) for a whole reply.

    Same rules (whitespace-only block dropped, post-tag newlines trimmed,
    --think-in-content leaves everything in content) so the JSON reply and
    the streamed one describe the same turn.
    """
    sp = _ThinkSplitter(preseeded)
    pieces = sp.feed(text or "") + sp.close()
    return ("".join(t for k, t in pieces if k == "reasoning"),
            "".join(t for k, t in pieces if k == "content"))


class _ToolCallGate:
    """Stream answer text until a tool-call opener appears, then hold.

    Why: a structured tool_calls delta needs the whole call block parsed, but
    nothing before the block needs to wait — and agent clients send tools on
    every request, so buffering whole tool turns meant they never saw a live
    token (issue #36). The gate passes text through until the first opener of
    any syntax parse_tool_calls understands, holds from there to the end of
    the turn, and hands the held text back for parsing.

    A possible opener prefix at the tail is held for one more chunk (a lone
    '<' or '[' arrives a token late; nothing is lost). The bare-JSON fallback
    has no opener, so an answer whose first non-blank character is '{' or
    '[' is held whole — as every tool turn was before this gate existed.

    In: answer text only (reasoning goes around the gate). Out of feed(): the
    text safe to emit now ('' while holding). .held is the unreleased text.
    """

    _OPENERS = ("<tool_call>", "<function=", "<atem:function_calls>",
                "[TOOL_CALLS]", "<|python_tag|>", "<|tool_call_start|>", _DS_BEGIN)

    def __init__(self):
        """Fresh gate, one per generation."""
        self._buf = ""
        self._holding = False
        self._emitted = False

    @property
    def held(self):
        """Text not yet released to the client."""
        return self._buf

    def feed(self, text):
        """Pass through answer text up to a tool-call opener; hold the rest."""
        self._buf += text
        if self._holding:
            return ""
        hits = [(self._buf.find(o), o) for o in self._OPENERS]
        hits = [(p, o) for p, o in hits if p >= 0]
        if hits:
            pos = min(hits)[0]
            out, self._buf = self._buf[:pos], self._buf[pos:]
            self._holding = True
        elif not self._emitted and self._buf.lstrip()[:1] in ("{", "[", ""):
            return ""  # bare-JSON fallback candidate (or only whitespace yet): hold
        else:
            held = max((ln for o in self._OPENERS
                        for ln in range(min(len(self._buf), len(o) - 1), 0, -1)
                        if o.startswith(self._buf[-ln:])), default=0)
            out, self._buf = (self._buf[:-held], self._buf[-held:]) if held else (self._buf, "")
        if out.strip():
            self._emitted = True
        return out


# ---------------------------------------------------------------------------
# Whisper (speech-to-text) slot
# ---------------------------------------------------------------------------

def _load_audio(file_storage):
    """Read uploaded audio file to float32 numpy array at 16 kHz."""
    if sf is None:
        raise RuntimeError("soundfile not installed. pip install soundfile")
    audio, sr = sf.read(io.BytesIO(file_storage.read()), dtype="float32")
    # Stereo → mono
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    # Resample to 16 kHz if needed
    if sr != 16000:
        target_len = int(len(audio) * 16000 / sr)
        audio = np.interp(
            np.linspace(0, len(audio) - 1, target_len),
            np.arange(len(audio)),
            audio,
        ).astype(np.float32)
    return audio


WHISPER_MIN_SPREAD_DB = 10.0  # --whisper-min-spread; 0 sends everything to Whisper


def audio_level_spread(audio, sr=16000):
    """Loud-to-quiet spread of a clip in dB: 95th minus 10th percentile of
    30 ms frame RMS.

    Why: Whisper invents text on audio with no speech in it, and on the NPU
    it loops a phrase to max_new_tokens [OBSERVED 2026-10-11, whisper-base,
    258V NPU 4, 10 s of zeros]. An absolute loudness gate cannot catch that:
    FLEURS en is recorded so quietly that 14 of 20 clips peak below -50 dBFS
    and still transcribe almost perfectly. Speech is bursty, noise is
    steady, so the spread separates them at any level: real clips measured
    19.8-50 dB (NPSC is the floor), synthetic white/brown/hum/fan noise and
    a mic floor with key clicks 0-5.8 dB [OBSERVED 2026-10-11, the T-042 set].
    Speech under loud steady noise (low SNR) would also read low [INFERRED,
    not measured; no such clip in the set].

    In: float32 mono at sr. Out: float dB; 0.0 for digital silence and for a
    clip shorter than two frames, which is also nothing worth transcribing.
    """
    n = int(0.03 * sr)
    frames = len(audio) // n
    if frames < 2:
        return 0.0
    fr = np.asarray(audio[: frames * n], dtype=np.float64).reshape(frames, n)
    db = 20 * np.log10(np.maximum(np.sqrt((fr ** 2).mean(axis=1)), 1e-10))
    return float(np.percentile(db, 95) - np.percentile(db, 10))


def collapse_repeat_loop(text, min_repeats=4, max_phrase=10):
    """Cut a phrase repeated back to back into one copy.

    Why: the second half of the Whisper silence guard. Audio that passes
    the spread check can still send the decoder into a loop ("Vi har ikke en
    av de som er en av de som er en av de som ...", 440 words from 10 s of
    silence on the NPU). Real speech repeats phrases too ("ask not what your
    country can do for you, ask what you can do for your country"), but not
    four times running, and single words need eight ("no, no, no" stays).

    In: transcript. Out: the transcript with every run of >= min_repeats
    consecutive copies of a 2..max_phrase-word phrase (>= 8 for one word)
    reduced to one copy. Compares words case-folded with punctuation
    stripped, keeps the first copy's original spelling. Whitespace is
    normalised to single spaces whether or not anything was cut.
    """
    words = text.split()
    key = [re.sub(r"[^\w]", "", w).casefold() for w in words]
    out, i = [], 0
    while i < len(words):
        cut = 0
        for size in range(1, max_phrase + 1):
            need = 8 if size == 1 else min_repeats
            phrase = key[i:i + size]
            if len(phrase) < size or not any(phrase):
                break
            reps = 1
            while key[i + reps * size:i + (reps + 1) * size] == phrase:
                reps += 1
            if reps >= need:
                cut = size
                out.extend(words[i:i + size])
                i += reps * size
                break
        if not cut:
            out.append(words[i])
            i += 1
    return " ".join(out)


def whisper_verbose_json(result, duration, language, want_segments, want_words):
    """Shape a genai Whisper result as OpenAI's verbose_json transcript.

    Why: clients built for OpenAI's /v1/audio/transcriptions (the openai
    SDK's `verbose_json` + `timestamp_granularities`) read `segments` and
    `words` with start/end in seconds; matching that shape lets one client
    switch between a hosted model and NoLlama by base_url alone (T-057).

    In: WhisperDecodedResults or None (silence guard skipped the clip), the
    clip length in seconds, the requested ISO language or None, and which
    granularities were asked for. Out: dict with task, language, duration,
    text, plus `segments` and/or `words` as asked. genai's word and segment
    text carries Whisper's leading space; it is stripped, as OpenAI does.
    Segment fields genai does not give (avg_logprob, no_speech_prob,
    tokens, ...) are left out rather than faked; `language` is None when
    the caller did not set one, since genai does not report what it detected.
    """
    body = {"task": "transcribe", "language": language,
            "duration": round(duration, 2), "text": ""}
    segments, words = [], []
    if result is not None:
        body["text"] = (result.texts[0] if result.texts else "").strip()
        for i, chunk in enumerate(result.chunks or []):
            segments.append({"id": i, "start": round(chunk.start_ts, 2),
                             "end": round(chunk.end_ts, 2),
                             "text": chunk.text.strip()})
        for w in result.words or []:
            words.append({"word": w.word.strip(), "start": round(w.start_ts, 2),
                          "end": round(w.end_ts, 2)})
    if want_segments:
        body["segments"] = segments
    if want_words:
        body["words"] = words
    return body


class EmbedSlot:
    """Holds a TextEmbeddingPipeline — serves /v1/embeddings and /api/embed.

    Why: a RAG client needs chat *and* embeddings from one base URL. Without
    this, pointing one at NoLlama half-works — it chats, then silently fails
    to build or query its index, because there is nothing to turn a question
    into a vector (issue #43, Project NOMAD).

    Deliberately NOT a DeviceSlot, and deliberately without `last_used`: that
    absence is what exempts it from _idle_watchdog (see its getattr check).
    An embedding model is small (a few hundred MB) and reloading it would
    stall the next RAG batch to reclaim memory nobody needs back.

    In: a directory holding an embedding IR + tokenizer. Out: `embed()`
    returns one plain float list per input, L2-normalized, in input order.
    """

    def __init__(self, device_name, device_id=None, alias=None, threads=0,
                 max_length=0, batch_size=16):
        """Bare embedding slot; nothing is loaded until load().

        Why there is no `last_used`: its absence is the mechanism that
        exempts this slot from _idle_watchdog (same as WhisperSlot). Adding
        one would silently enrol the slot in idle unloading, and there is no
        unload() here to serve that.

        In: `alias` overrides the advertised name, empty means take it from
        the directory at load time. Out: status "not_configured" until
        load() runs; `dims` is 0 until warmup() has measured it.
        """
        self.device_name = device_name
        self.device_id = device_id or device_name
        self.device_full = ""
        self.pipe = None
        self.model_name = alias or ""
        self.model_type = "embed"
        self.status = "not_configured"
        self.dims = 0
        self.threads = int(threads or 0)
        self.max_length = int(max_length or 0)
        # 0 means one pipeline call per request, i.e. whatever the client
        # sent. See embed() for why that is a foot-gun rather than a
        # default worth having.
        self.batch_size = int(batch_size or 0)
        self.lock = threading.Lock()

    def load(self, model_dir):
        """Build the TextEmbeddingPipeline; fails with an upgrade hint on
        builds that predate it rather than an AttributeError.

        Why MEAN + normalize and no instruction prefix: that is the
        sentence-transformers contract these models were trained under, and
        it is what the vectors in an already-built index were made with.
        Task prefixes ("search_query: ") belong to the client — NOMAD adds
        its own, and adding ours too would change the vector [DOCUMENTED,
        nomic-embed-text-v1.5 model card].

        In: model dir. Out: pipeline built, status still "loading" until
        warmup() has confirmed it can actually embed.
        """
        self.status = "loading"
        if not self.model_name:
            self.model_name = model_display_name(model_dir)
        print(f"  [{self.device_name}] Loading embeddings ({self.model_name})...",
              flush=True)
        EmbedPipe = getattr(ovg, "TextEmbeddingPipeline", None)
        if EmbedPipe is None:
            raise RuntimeError(
                "No TextEmbeddingPipeline in this openvino_genai build. "
                "Upgrade to openvino-genai >= 2025.3."
            )
        cfg = EmbedPipe.Config()
        cfg.pooling_type = EmbedPipe.PoolingType.MEAN
        cfg.normalize = True
        # Bounds the worst case, not the common one: attention is quadratic,
        # the pipeline does not truncate at all by default, and one dense
        # chunk (code, base64, CJK) can then hold the lock for tens of
        # seconds. Off by default all the same — silently truncating a
        # document embeds it wrong and the caller never learns.
        if self.max_length:
            cfg.max_length = self.max_length
        props = {}
        if self.threads and self.device_name == "CPU":
            # OpenVINO's default LATENCY hint opens threads on the P-cores
            # only, which leaves a hybrid CPU half idle on a batch of chunks
            # [OBSERVED 2026-09-16, MyrkoF, Core Ultra 9 285H, 16 cores:
            # 1044 tok/s default -> 1378 at 12 threads, 1255 at 16].
            props["INFERENCE_NUM_THREADS"] = self.threads
        elif self.threads:
            # CPU-only property: the GPU plugin rejects it outright with
            # "Option not found: INFERENCE_NUM_THREADS" and the slot dies at
            # load [OBSERVED 2026-09-17, Arc 140V, OpenVINO 2026.3.1]. Warn
            # rather than fail — the flag is an optimisation, not a request
            # that has to be honoured for the answer to be correct.
            print(f"  [{self.device_name}] --embed-threads is a CPU-only setting; ignoring it.",
                  flush=True)
            self.threads = 0
        mismatch = ir_runtime_mismatch(model_dir)
        if mismatch:
            raise RuntimeError(mismatch)
        self.pipe = EmbedPipe(str(model_dir), self.device_id, cfg, **props)

    def warmup(self):
        """Embed one string to compile the graph and learn the dimension.

        Why it is not optional: the vector width is not in config.json for
        every export, and /health advertises it — so the first real caller
        would otherwise pay the compile *and* we would report dims 0.
        """
        self.dims = len(self.pipe.embed_documents(["warmup"])[0])
        self.status = "ready"
        print(f"  [{self.device_name}] Embeddings ready ({self.dims} dims)",
              flush=True)

    @staticmethod
    def _sanitize(text):
        """Make one input safe for the C++ tokenizer, never rejecting a batch.

        Why: text extracted from PDFs, DOCX and ZIM articles carries lone
        UTF-16 surrogates (half an emoji, a clipped glyph). pybind11 cannot
        convert those to std::string and raises for the WHOLE call, so one
        bad character loses every other document in the batch [OBSERVED
        2026-09-16, MyrkoF, 54 files lost on one ingestion run; reproduced
        bare here 2026-09-17, openvino-genai 2026.3.1 — tests/
        test_embed_slot.py fails if the runtime ever stops refusing].

        In: anything; non-strings are coerced. Out: a str with unconvertible
        characters replaced, never empty — an all-whitespace input becomes
        " " because some exports reject a zero-token sequence.
        """
        if not isinstance(text, str):
            text = str(text)
        text = text.encode("utf-8", "replace").decode("utf-8", "replace")
        return text if text.strip() else " "

    def embed(self, texts):
        """Embed any number of texts, in order, in bounded slices.

        Why the slicing is not an optimisation but the whole point: a RAG
        client sends its ENTIRE corpus in one call — LangChain's
        OllamaEmbeddings does no batching of its own — and handing that
        straight to the pipeline is both slower and enormously heavier.
        [OBSERVED 2026-09-17, nomic-embed-text v1.5 on CPU, 375 chunks of
        this repo's docs, 433k chars] one call: 431.0s, peak RSS 18.52 GB;
        the same chunks sliced: 223.9s, peak RSS ~5 GB. Nearly twice as fast
        on a third of the memory, so there is no trade-off to tune — an
        unbounded call is simply the wrong thing to issue. 18.5 GB was on a
        32 GB laptop; a modestly larger corpus takes the machine out.

        The lock is taken per slice, not once for the call, which bounds how
        long a query waits behind an indexing run to ONE slice rather than
        the whole corpus. It does not remove the wait: measured worst-case
        query latency during indexing is the slice's own duration [OBSERVED
        2026-09-17, same corpus] — 10.1s at 8, 15.4s at 16, 25.0s at 32,
        55.3s at 64. That is why the default is small even though nothing
        about memory forces it to be: total throughput is FLAT to slightly
        better at 16 (597 ms/chunk) than at 64 (773 ms/chunk), so a large
        slice buys nothing and costs a minute of query latency.

        In: any iterable of texts, empty allowed. Out: one float list per
        input, in input order, L2-normalized.
        """
        clean = [self._sanitize(t) for t in texts]
        size = self.batch_size or len(clean) or 1
        out = []
        started = time.time()
        for start in range(0, len(clean), size):
            with self.lock:
                vectors = self.pipe.embed_documents(clean[start:start + size])
            # embed_documents may hand back ints (binary/int8 embedding
            # types), and jsonify would emit those as ints — clients expect
            # floats.
            out.extend([float(x) for x in v] for v in vectors)
            # Progress only for work long enough to look like a hang. A
            # corpus index is minutes of silence otherwise, and the first
            # thing it looks like from outside is a wedged server.
            if len(clean) > size and time.time() - started > 10:
                print(f"  [{self.device_name}] embedding {len(out)}/{len(clean)} "
                      f"({time.time() - started:.0f}s elapsed)", flush=True)
                started = time.time()
        return out

    @property
    def info(self):
        """The embed block in /health (subset of DeviceSlot.info)."""
        return {
            "status": self.status,
            "model": self.model_name,
            "type": self.model_type,
            "device": self.device_full,
            "dims": self.dims,
            "max_length": self.max_length or None,
            "threads": self.threads or None,
            "batch_size": self.batch_size or None,
        }


class WhisperSlot:
    """Holds a WhisperPipeline for speech-to-text."""

    def __init__(self, device_name, device_id=None):
        """Bare STT slot. Deliberately NOT a DeviceSlot: no last_used/unload,
        which is what exempts it from the idle watchdog (see _idle_watchdog's
        getattr check) — a Whisper model is small enough to keep loaded."""
        self.device_name = device_name
        self.device_id = device_id or device_name
        self.device_full = ""
        self.pipe = None
        self.word_pipe = None  # built on the first word-timestamp request, see transcribe_timed
        self.model_dir = None
        self.model_name = ""
        self.model_type = "stt"
        self.status = "not_configured"
        self.lock = threading.Lock()

    def load(self, model_dir):
        """Build the WhisperPipeline; fails with an upgrade hint on builds
        that predate it rather than an AttributeError."""
        self.status = "loading"
        self.model_name = model_display_name(model_dir)
        print(f"  [{self.device_name}] Loading Whisper ({self.model_name})...",
              flush=True)
        WhisperPipe = getattr(ovg, "WhisperPipeline", None)
        if WhisperPipe is None:
            raise RuntimeError(
                "No WhisperPipeline in this openvino_genai build. "
                "Upgrade to openvino-genai >= 2025.1."
            )
        mismatch = ir_runtime_mismatch(model_dir)
        if mismatch:
            raise RuntimeError(mismatch)
        self.model_dir = model_dir
        self.pipe = WhisperPipe(str(model_dir), self.device_id)

    def warmup(self):
        """No warm-up generate: Whisper compiles fast and a fake transcription
        needs fake audio — just flip to ready."""
        self.status = "ready"
        print(f"  [{self.device_name}] Whisper ready", flush=True)

    def transcribe(self, audio_samples, language=None):
        """Transcribe float32 audio at 16 kHz, with the silence guard on both
        sides of the pipeline.

        Why: Whisper has no "nothing said" answer. Without a guard, silence
        or steady noise becomes invented text, worst on the NPU, where it
        loops to max_new_tokens; push-to-talk (T-045) sends exactly that
        every time a button is tapped by mistake. genai exposes no
        no-speech probability to gate on (2026.4.1), so the gate is ours:
        audio_level_spread before, collapse_repeat_loop after.

        In: float32 numpy at 16 kHz, optional ISO language. Out: stripped
        text; '' without running the model when the spread is below
        WHISPER_MIN_SPREAD_DB (0 disables the check). Logs when either
        guard fires, so a dropped clip is visible in the server log.
        """
        if WHISPER_MIN_SPREAD_DB > 0:
            spread = audio_level_spread(audio_samples)
            if spread < WHISPER_MIN_SPREAD_DB:
                print(f"{datetime.now():%H:%M:%S} -- [{self.device_name}] Whisper "
                      f"skipped: level spread {spread:.1f} dB < {WHISPER_MIN_SPREAD_DB:g} "
                      f"(silence or steady noise; --whisper-min-spread)", flush=True)
                return ""
        kwargs = {}
        if language:
            kwargs["language"] = f"<|{language}|>"
            kwargs["task"] = "transcribe"
        with self.lock:
            result = self.pipe.generate(audio_samples, **kwargs)
        if hasattr(result, "texts") and result.texts:
            text = result.texts[0].strip()
        else:
            text = str(result).strip()
        collapsed = collapse_repeat_loop(text)
        if len(collapsed.split()) < len(text.split()):
            print(f"{datetime.now():%H:%M:%S} -- [{self.device_name}] Whisper "
                  f"repeat loop collapsed: {len(text.split())} -> "
                  f"{len(collapsed.split())} words", flush=True)
            return collapsed
        return text

    def transcribe_timed(self, audio_samples, language=None, want_words=False):
        """Transcribe with segment timestamps, and word timestamps if asked.

        Why: verbose_json (OpenAI's timed transcript, T-057) needs start/end
        per segment and per word; karaoke and subtitles are built on them.
        Word timestamps need a pipeline built with word_timestamps=True, and
        that pipeline pays for word alignment on EVERY call, asked or not:
        60 s of song on the NPU went from 1.4 s to 7.1 s per call, and the
        load from 37 s to 137 s [OBSERVED 2026-11-07, whisper-model, 258V
        NPU 4, genai 2026.4.1; CPU 4.2 -> 5.5 s, GPU 1.9 -> 2.2 s]. So the
        plain pipeline keeps serving push-to-talk and segment requests, and
        a second one is built on the first word request.

        In: float32 numpy at 16 kHz, optional ISO language, want_words.
        Out: the genai WhisperDecodedResults (texts, chunks, words), or None
        when the silence guard skips the clip. The repeat-loop collapse is
        NOT applied: it would cut repeated choruses out of a song, and the
        timestamps could no longer line up with the text. A loop it would
        have cut is logged instead. The first word request blocks for the
        word pipeline's compile, minutes on the NPU, and says so in the log.
        """
        if WHISPER_MIN_SPREAD_DB > 0:
            spread = audio_level_spread(audio_samples)
            if spread < WHISPER_MIN_SPREAD_DB:
                print(f"{datetime.now():%H:%M:%S} -- [{self.device_name}] Whisper "
                      f"skipped: level spread {spread:.1f} dB < {WHISPER_MIN_SPREAD_DB:g} "
                      f"(silence or steady noise; --whisper-min-spread)", flush=True)
                return None
        kwargs = {"return_timestamps": True}
        if language:
            kwargs["language"] = f"<|{language}|>"
            kwargs["task"] = "transcribe"
        with self.lock:
            pipe = self.pipe
            if want_words:
                if self.word_pipe is None:
                    print(f"{datetime.now():%H:%M:%S} .. [{self.device_name}] Building "
                          f"the word-timestamp Whisper pipeline (first word request; "
                          f"minutes on the NPU, seconds elsewhere)", flush=True)
                    t0 = time.perf_counter()
                    self.word_pipe = ovg.WhisperPipeline(
                        str(self.model_dir), self.device_id, word_timestamps=True)
                    print(f"{datetime.now():%H:%M:%S} .. [{self.device_name}] "
                          f"Word-timestamp pipeline ready in "
                          f"{time.perf_counter() - t0:.1f}s", flush=True)
                pipe = self.word_pipe
                kwargs["word_timestamps"] = True
            result = pipe.generate(audio_samples, **kwargs)
        text = result.texts[0] if result.texts else ""
        if len(collapse_repeat_loop(text).split()) < len(text.split()):
            print(f"{datetime.now():%H:%M:%S} -- [{self.device_name}] Whisper "
                  f"repeat loop left in place (timed transcript; would collapse "
                  f"{len(text.split())} words)", flush=True)
        return result

    @property
    def info(self):
        """The whisper block in /health (subset of DeviceSlot.info)."""
        return {
            "status": self.status,
            "model": self.model_name,
            "type": self.model_type,
            "device": self.device_full,
        }


# ---------------------------------------------------------------------------
# Flask app
# ---------------------------------------------------------------------------

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
MAX_REQUEST_BYTES = 50 * 1024 * 1024  # 50 MB — enough for large base64 images
# --stall-timeout. Far above the slowest prefill measured (about 6 min for a
# 21k-token prompt on the 285K iGPU), because a false alarm cuts a working turn.
STALL_TIMEOUT = 1800
HEARTBEAT_SECS = 15  # SSE keep-alive cadence during long prefill (big prompts / tool turns)
THINK_IN_CONTENT = False  # legacy wire shape: <think> stays inside content (--think-in-content)
_DELTA_KEY = {"reasoning": "reasoning_content", "content": "content"}  # _ThinkSplitter kind -> delta field

# Default repetition penalty, overridable in nollama.ini ([generation] section)
# next to this file. Ollama ships 1.1, which breaks thinking-loops faster but
# is known to hurt code generation; 1.05 is the compromise default. Clients
# that send their own penalties (OpenAI frequency/presence_penalty, Ollama
# repeat_penalty) override this per-request — see apply_penalties().
import configparser as _configparser
_ini = _configparser.ConfigParser()
_ini.read(Path(__file__).parent / "nollama.ini")
REPETITION_PENALTY = _ini.getfloat("generation", "repetition_penalty", fallback=1.05)


def apply_penalties(gen, repetition=None, frequency=None, presence=None):
    """Set gen's penalties: per-request client values win over the
    nollama.ini/default repetition penalty. frequency/presence map through
    when this openvino-genai build supports them (CB pipelines do; the
    static NPU pipeline may ignore them)."""
    gen.repetition_penalty = repetition if repetition is not None else REPETITION_PENALTY
    for attr, val in (("frequency_penalty", frequency), ("presence_penalty", presence)):
        if val is not None:
            try:
                setattr(gen, attr, float(val))
            except Exception:
                pass


def apply_seed(gen, seed):
    """Set gen.rng_seed from a client's seed, if it sent one.

    Why: GenAI's GenerationConfig defaults rng_seed to 0 and nothing changed
    it, so sampling at any temperature returned the same tokens every call
    [OBSERVED 2026-10-14, genai 2026.4.1.0, LFM2.5-24B on the B60: five calls
    at 0.7, byte-identical]. A client varying `seed` (OpenAI) or
    `options.seed` (Ollama) to get a different sample got the same one.
    Reproducible-by-default stays: no seed, no change. T-049.

    --random-seed (RANDOM_SEED) changes only the no-seed case, and only
    when gen.do_sample is already set: each such request gets a fresh
    seed. Why: a client that cannot vary `seed` per request (nopilot's
    `extra` is one fixed object per session) otherwise replays seed 0 on
    every request of an agent loop, which is not what Ollama does; nl16
    tests both (mail 1796939555, owner's "try all", 2026-12-10). A switch,
    not a new default, so benchmarks that rely on repeatability keep it.

    In: the config and the raw request value (int, numeric string, None).
    Out: nothing. A value that is not an integer is ignored rather than
    rejected, the same leniency the penalties get; negatives wrap into
    rng_seed's unsigned 64-bit range instead of raising in the binding.
    Call it after do_sample is decided, or --random-seed sees greedy.
    """
    if seed is None and RANDOM_SEED and getattr(gen, "do_sample", False):
        gen.rng_seed = secrets.randbits(63)
        return
    if seed is None or isinstance(seed, bool):
        return
    try:
        gen.rng_seed = int(seed) & 0xFFFFFFFFFFFFFFFF
    except (TypeError, ValueError):
        pass


PROMPT_CACHE = True   # prefix-KV caching on GPU/CPU LLM slots (set False via --no-prompt-cache)
PROMPT_CACHE_GB = None  # KV pool GB pinned via --cache-size-gb; None = auto-size per slot at load
RANDOM_SEED = False  # --random-seed: a sampled request with no seed gets a fresh one (apply_seed)
AUTO_KV_MIN_GB = 2    # auto-size floor — the old fixed default; also the fallback when the
                      # device budget or model geometry can't be read
AUTO_KV_TOKENS = 65536  # auto-size cap, in tokens of the model's KV geometry: covers an
                        # agent's ~21k-token system prompt plus a long session; beyond that
                        # the pool is waste
AUTO_KV_RESERVE_GB = 2  # working space left unused after the pool on a large budget:
                        # compile scratch, the runtime's own buffers, and the fact
                        # that prefix-cached blocks are never released. Preferred over
                        # the flat share below whenever it yields the bigger pool.
AUTO_KV_HOST_RESERVE_GB = 8  # left for the OS, the user's applications and the loader's
                             # own staging copy when the pool comes out of system RAM
                             # (CPU slots, and integrated GPUs where "GPU memory" IS RAM).
                             # 8 GiB is measured: a 16 GiB model with a 5 GiB pool on a
                             # 32 GB laptop left 1-2 GB free with ordinary apps open, which
                             # is where paging starts [OBSERVED 2026-09-23, 140V].
AUTO_KV_HEADROOM_SHARE = 3  # auto takes at most 1/(this) of what's left after weights —
                            # iGPU "device memory" and the CPU pool are the same RAM the
                            # agent's own compilers and tests run in
PROVENANCE = {}  # runtime versions, drivers, flags — build_provenance() in main, served on /health
IGNORE_IR_VERSION = False  # --ignore-ir-version: load an IR exported by a newer OpenVINO
                           # than the installed one. Off because the default outcome
                           # is a native crash with no message (ir_runtime_mismatch).
GPU_LARGE_ALLOC = False  # force GPU_ENABLE_LARGE_ALLOCATIONS (--gpu-large-alloc). Off by
                         # default: it costs load time, and the automatic weight-based
                         # check in _gpu_large_alloc_props covers load-time failures. This
                         # is the escape hatch for a RUNTIME buffer over the cap, which no
                         # load-time inspection can predict (issue #24).
OFFLOAD_RATIO = 0     # % of MoE expert weights streamed from disk on GPU (--offload-ratio).
                      # Needs an XMX-capable GPU (Arc/Lunar Lake+) — silent no-op without.
                      # Measured on Arc 140V: 30B-A3B int4 runs in 2.35 GB resident at 90.
PREWARM_FILE = None   # path (--prewarm) to a saved prompt: prefilled at startup, auto-captured while serving
PREWARM_MIN_CHARS = 4000  # only pre-warm/capture big (agent-sized) system prompts, not plain chat
_prewarm_hash = None  # debounce: only re-capture when the system prompt changes

app = Flask("NoLlama",
            template_folder=os.path.join(SCRIPT_DIR, "templates"),
            static_folder=os.path.join(SCRIPT_DIR, "static"))
app.config["MAX_CONTENT_LENGTH"] = MAX_REQUEST_BYTES

# Device slots — filled in main()
primary = None        # main model (NPU, GPU, or CPU)
secondary = None      # optional second model (GPU, for vision or bigger LLM)
# Which slot --prewarm's saved prompt belongs to; set from topology in main().
# NOTE the names read the opposite way round from intuition in an agent setup:
# the big coder is `secondary` (it is the --gpu-model-dir slot) and the small
# side-request model is `primary` (whatever --device names, NPU or CPU).
PREWARM_SLOT = None
# Idle seconds before a discrete-GPU slot gets a 1-token ping. Must stay under
# the platform's eviction threshold, measured at ~80s on an Arc Pro B60
# (2026-09-13); 60 leaves room for a slow check cycle. 0 disables.
GPU_KEEPALIVE_SEC = 60
whisper_slot = None   # optional Whisper STT model
embed_slot = None     # optional text-embedding model (RAG clients, issue #43)
max_dim = 768
debug = False
vscode_compat = False  # report a real Ollama version so VS Code accepts us

# Ollama version reported under --vscode-compat. VS Code's Ollama client
# validates this field and rejects anything non-numeric, so it has to look like
# a real Ollama release; it is a shim for their check, not a claim about what we
# are. Override with --vscode-ollama-version if VS Code raises its floor. We
# deliberately do NOT look the current number up over the network: a local-first
# server should not need the internet to start, and "high enough" is all this
# has to be.
VSCODE_OLLAMA_VERSION = "0.18.3"
_request_counter = itertools.count(1)  # thread-safe id generator


def make_id():
    """Short sequential completion id ("arc-0001") — greppable in the console
    log, unlike a UUID; itertools.count is thread-safe without a lock."""
    return f"arc-{next(_request_counter):04d}"


def overall_status():
    """Ready when all configured devices are ready."""
    slots = [s for s in (primary, secondary) if s and s.status != "not_configured"]
    if not slots:
        # No generative slot does not mean nothing is served: an embeddings-only
        # instance answers /v1/embeddings, and a launcher health check that saw
        # "not_configured" would call it dead and never send it anything.
        if embed_slot and embed_slot.status != "not_configured":
            return "ready" if embed_slot.status == "ready" else embed_slot.status
        return "not_configured"
    # If ANY slot is ready or idle_unloaded (will reload on demand), we can
    # serve requests. A dead secondary shouldn't kill the primary.
    if any(s.status in ("ready", "idle_unloaded") for s in slots):
        return "ready"
    if all(s.status == "error" for s in slots):
        return "error"
    return "loading"


def openai_error(message, error_type="invalid_request_error", status=400):
    """OpenAI-shaped error body — clients parse error.message, so a bare
    string or Flask default page would surface as 'unknown error'."""
    return jsonify({"error": {"message": message, "type": error_type}}), status


def _hit_token_cap(usage, streamed_count, max_tokens):
    """True when generation stopped because it exhausted `max_tokens`.

    Why: the server knew this and threw it away. Every finish_reason was
    "stop", so a turn cut off mid-write was indistinguishable from one the
    model chose to end, and an agent client was told a half-finished tool call
    was complete (T-048). It also makes truncation unmeasurable: two runs of
    `scripts/decay-probe.py` scored truncated answers as wrong ones
    [OBSERVED 2026-10-14].

    Prefers the runtime's own completion_tokens and falls back to the frames
    the stream actually sent, because the chunk count UNDERCOUNTS (see
    extract_usage) and the NPU reports no usage at all, as -1.

    The comparison is `>=`, never `==`, and an unknown cap is False: an
    undercount then fails SAFE, reporting "stop" as before. The opposite
    error is worse — a false "length" invites a client to retry or continue a
    reply that was already complete.

    In: the usage dict (possibly empty or carrying -1), the streamed token
    count, the request's cap. Out: bool.
    """
    if not max_tokens or max_tokens <= 0:
        return False
    counted = (usage or {}).get("completion_tokens")
    if counted is None or counted < 0:
        counted = streamed_count
    return bool(counted) and counted >= max_tokens


def _assistant_message(text, tool_calls, preseeded=False, hit_cap=False):
    """Build the non-streaming assistant message: content, reasoning_content, tool_calls.

    Why: the JSON reply must describe the turn the same way the streamed one
    does — <think> spans go to reasoning_content (unless --think-in-content),
    and content is None on a call-only turn per the OpenAI spec. Returns
    (message, finish_reason).

    `hit_cap` makes the answer "length", also when it carries tool calls; see
    _hit_token_cap. The calls stay in the message and the client decides.
    Until 2026-12-15 calls won over the cap, and three answers cut at 16k
    tokens looked like ordinary turns to the client (TODONT.md).

    A reply that sits wholly inside a <think> it never closed, with no call,
    is also sent as content -- the same rescue as _sse_tool_stream, so an
    agent does not read an empty turn as "done". (Calls inside an unclosed
    block need no rescue here: parse_tool_calls already saw the whole text.)
    """
    sp = _ThinkSplitter(preseeded)
    pieces = sp.feed(text or "") + sp.close()
    reasoning = "".join(t for k, t in pieces if k == "reasoning")
    content = "".join(t for k, t in pieces if k == "content")
    if not tool_calls and not content.strip() and sp.ended_inside and sp.unclosed_text.strip():
        content = _strip_tool_markup(sp.unclosed_text).strip()
    if tool_calls:
        message = {"role": "assistant", "content": content or None, "tool_calls": tool_calls}
    else:
        message = {"role": "assistant", "content": content}
    finish = "length" if hit_cap else ("tool_calls" if tool_calls else "stop")
    if reasoning.strip():
        message["reasoning_content"] = reasoning
    return message, finish


def _sse_tool_stream(slot, raw_messages, gen, tools, completion_id, created, t0,
                     vlm=None, native_prompt=None, include_usage=False):
    """Token-streamed tool turn: text flows live, the call block is parsed at the end.

    Why: agent clients send tools on every request, so buffering tool turns
    meant they never saw a live token — OpenCode showed a spinner until the
    turn ended (issue #36). Reasoning streams as reasoning_content, answer
    text streams as content until _ToolCallGate sees a tool-call opener; from
    there the turn is held and, when generation ends, parse_tool_calls turns
    the held text into structured tool_calls deltas. Keep-alive frames cover
    a long prefill (the seam's None marker) and a long held call block (no
    frame for HEARTBEAT_SECS while tokens flow into the gate, #51: OpenCode
    gave up on a ~3800-token write call and retried it in a loop). OpenVINO
    still cannot cancel a blocked prefill, so an aborted client leaves it
    churning.

    vlm: (text_prompt, images) when the slot is a VLM — same frames, fed by
    stream_vlm_tokens. If the opener never became a call, the held text is
    released as content before finishing (the gate's false-alarm case).

    native_prompt: an LLM turn already rendered in the model's own dialect
    (--tool-template native). It is generated as-is, and whether it opens
    <think> is read off the prompt itself — the slot's think_preseeded
    describes the pipeline's template, not this render.

    include_usage: the request's stream_options.include_usage — a final
    usage chunk after the finish chunk, as in _sse_stream.

    A held turn that has turned into a run of closing tags is stopped
    (_junk_tail): the run is cut off, a call before it is kept, and with no
    call the turn ends as "length", since the model never finished it.
    """
    def frame(delta, finish=None):
        return "data: " + json.dumps({
            "id": completion_id, "object": "chat.completion.chunk",
            "created": created, "model": slot.model_name,
            "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
        }) + "\n\n"

    cancel = threading.Event()  # this request's token — see stream_tokens
    usage = {}  # filled by the seam's worker; complete once `tokens` is exhausted
    if vlm is not None:
        # vlm = (text_prompt, images, raw_prompt): a pre-rendered no-think
        # prompt must not be templated again; the LLM seam has no such case
        # because it reads the switch off raw_messages itself.
        raw_prompt = vlm[2] if len(vlm) > 2 else False
        tokens = slot.stream_vlm_tokens(vlm[0], vlm[1], gen, heartbeat=HEARTBEAT_SECS,
                                        cancel=cancel, raw_prompt=raw_prompt, usage=usage)
        preseeded = slot.preseeded_for(raw_prompt)
    elif native_prompt is not None:
        tokens = slot.stream_tokens(raw_messages, gen, heartbeat=HEARTBEAT_SECS,
                                    cancel=cancel, prompt=native_prompt, usage=usage)
        preseeded = native_prompt.rstrip().endswith("<think>")
    else:
        tokens = slot.stream_tokens(raw_messages, gen, heartbeat=HEARTBEAT_SECS,
                                    cancel=cancel, usage=usage)
        preseeded = getattr(slot, "think_preseeded", False)
    splitter, gate = _ThinkSplitter(preseeded), _ToolCallGate()
    token_count = 0
    was_cancelled = False
    done = False  # set only after [DONE]; False in finally means the client left
    junk_at = None  # where a runaway tail starts in gate.held, once seen (_junk_tail)
    checked = 0  # len(gate.held) at the last _junk_tail look
    tool_calls = []
    raw = []  # the unprocessed generation, kept only for --debug (_log_raw_tool_turn)

    content_sent = []  # truthy once any answer text has gone out

    def route(pieces):
        """Reasoning goes straight out; answer text goes through the gate."""
        for kind, text in pieces:
            if kind == "reasoning":
                yield frame({_DELTA_KEY[kind]: text})
            else:
                out = gate.feed(text)
                if out:
                    content_sent.append(True)
                    yield frame({"content": out})

    try:
        yield frame({"role": "assistant"})
        last_out = time.monotonic()
        for token in tokens:
            if token is None:
                yield frame({"content": ""})  # keep-alive during a long prefill
                last_out = time.monotonic()
                continue
            if token_count == 0:
                # Wall-clock TTFT: prefill is over when the first token lands.
                slot.last_ttft_ms = (time.perf_counter() - t0) * 1000
            token_count += 1
            if debug:
                raw.append(token)
            if junk_at is not None:
                continue  # stopping: drain the seam until the worker lets go
            sent = False
            for f in route(splitter.feed(token)):
                sent = True
                yield f
            if sent:
                last_out = time.monotonic()
            elif time.monotonic() - last_out >= HEARTBEAT_SECS:
                # Tokens are arriving but the gate is holding them (a long
                # call block, e.g. a whole file for a write tool), so the
                # seam's silence marker never fires. Without this the client
                # saw minutes of nothing, timed out and retried, and the dead
                # generation held the lock while the retry queued behind it;
                # the write also fails fast if the client has already left,
                # which stops the generation now instead of at the end (#51).
                yield frame({"content": ""})
                last_out = time.monotonic()
            if len(gate.held) - checked >= 500:
                checked = len(gate.held)
                junk_at = _junk_tail(gate.held)
                if junk_at is not None:
                    was_cancelled = cancel.is_set()  # a real cancel, before ours
                    cancel.set()
                    print(f"{datetime.now():%H:%M:%S} -- [{slot.device_name}] "
                          f"stopped a runaway run of closing tags after "
                          f"{token_count} tokens", flush=True)
        if junk_at is None:
            yield from route(splitter.close())
            # Capture state BEFORE the finally-block safety-net sets the token
            was_cancelled = cancel.is_set()
        held = gate.held if junk_at is None else gate.held[:junk_at]
        if slot._stream_error is not None:
            yield frame({"content": f"\n[error: {explain_genai_error(slot._stream_error, slot)}]"},
                        "error")
            yield "data: [DONE]\n\n"
            return
        # Only the held text can contain a call: the gate released nothing
        # past an opener, and the bare-JSON case held the whole answer.
        leftover, tool_calls = parse_tool_calls(held, tools)
        # A turn that ENDED inside <think> never reached the gate at all.
        # Qwen3-14B does exactly this: three well-formed calls inside a
        # <think> it never closed, streamed out as reasoning, and the turn
        # ended with no call and no answer [OBSERVED 2026-09-24, B60, --debug].
        # A closed block is deliberate reasoning and stays untouched.
        if not tool_calls and splitter.ended_inside:
            _, tool_calls = parse_tool_calls(splitter.unclosed_text, tools)
            if tool_calls:
                leftover = ""
                print(f"{datetime.now():%H:%M:%S} -- [{slot.device_name}] "
                      f"{len(tool_calls)} tool call(s) recovered from an unclosed <think>",
                      flush=True)
        _log_raw_tool_turn(slot, "".join(raw), tool_calls)
        hit_cap = _hit_token_cap(usage, token_count, getattr(gen, "max_new_tokens", None))
        if tool_calls:
            if leftover.strip():
                yield frame({"content": leftover})
            for i, tc in enumerate(tool_calls):
                yield frame({"tool_calls": [{"index": i, "id": tc["id"], "type": "function",
                                             "function": tc["function"]}]})
            yield frame({}, "length" if hit_cap else "tool_calls")
        else:
            salvaged = _strip_tool_markup(held)
            if junk_at is not None and not _ANY_TAG_RE.sub("", salvaged).strip():
                salvaged = ""  # the run was all there was
            if salvaged.strip():
                yield frame({"content": salvaged})  # opener that never became a call
            elif not content_sent and splitter.ended_inside and splitter.unclosed_text.strip():
                # The whole reply sat inside an unclosed <think>: send it as
                # the answer too, or an agent sees an empty turn and stops.
                yield frame({"content": _strip_tool_markup(splitter.unclosed_text).strip()})
            yield frame({}, "cancelled" if was_cancelled else
                        ("length" if hit_cap or junk_at is not None else "stop"))
        if include_usage:
            yield _usage_frame(completion_id, created, slot.model_name, usage)
        yield "data: [DONE]\n\n"
        done = True
    finally:
        # Safety net: if client disconnects, stop OUR generation (own token)
        cancel.set()
        if not done:
            # See _sse_stream: GeneratorExit skips the log line below, so say
            # something here or the request vanishes from the log entirely.
            print(f"{datetime.now():%H:%M:%S} -> [{slot.device_name}] client gone after "
                  f"{time.perf_counter() - t0:.1f}s, {token_count} tokens sent "
                  f"(generation stops at its next token)", flush=True)

    elapsed = time.perf_counter() - t0
    token_count = usage.get("completion_tokens", token_count)
    tps = token_count / elapsed if elapsed > 0 else 0
    err_tag = " (cancelled)" if was_cancelled else (" (error)" if slot._stream_error else "")
    ttft = (f", TTFT {slot.last_ttft_ms:.0f}ms" if token_count and
            slot.last_ttft_ms is not None else "")
    print(f"{datetime.now():%H:%M:%S} -> [{slot.device_name}] "
          f"{'VLM ' if vlm is not None else ''}{token_count} tokens in {elapsed:.1f}s "
          f"({tps:.1f} tok/s{ttft}){err_tag}", flush=True)
    if tool_calls:
        print(f"{datetime.now():%H:%M:%S} -> [{slot.device_name}] "
              f"{len(tool_calls)} tool call(s): "
              f"{', '.join(tc['function']['name'] for tc in tool_calls)}", flush=True)


def _slot_serviceable(slot):
    """A slot can serve requests if loaded or just idle-unloaded (will reload)."""
    return slot and slot.status in ("ready", "idle_unloaded")


def _route_request(has_images, requested_model):
    """Pick which DeviceSlot handles this request."""
    # Explicit model@device selection overrides routing
    if requested_model:
        for slot in (primary, secondary):
            if not _slot_serviceable(slot):
                continue
            # Match "model@DEVICE" or just "model"
            slot_full = f"{slot.model_name}@{slot.device_name}"
            if requested_model in (slot_full, slot.model_name):
                return slot

    # Dual mode routing
    if _slot_serviceable(secondary):
        if has_images:
            # Images → whichever slot is a VLM
            for slot in (secondary, primary):
                if _slot_serviceable(slot) and slot.model_type == "vlm":
                    return slot
            return None  # no VLM loaded
        else:
            # Text → prefer the better/primary model
            # If GPU has a big LLM, use GPU. Otherwise use primary (NPU).
            if secondary.model_type == "llm":
                return secondary  # GPU has a big LLM — use it
            return primary  # GPU has VLM, text goes to NPU

    # Single mode — everything goes to primary
    return primary if _slot_serviceable(primary) else None


def _tools_supported(slot):
    """Tool calling runs on GPU/iGPU and CPU, but not the NPU.

    The NPU has a hard prompt cap (MAX_PROMPT_LEN) and small NPU-class models
    can't reliably drive multi-step agent loops, so we never honor `tools` there
    — that request is answered as plain chat. A capable coder LLM on the GPU, or
    on a strong desktop CPU (e.g. Core Ultra 9 with many cores), drives tool
    loops fine; tool turns are buffered with SSE keep-alive (see
    _sse_tool_stream) so a slow prefill doesn't trip the client's watchdog.
    """
    return bool(slot) and slot.device_name in ("GPU", "CPU")


PREFIX_NOTE_KEEP = 6   # request texts remembered per slot for _prefix_note


def _common_prefix_len(a, b):
    """Length of the common prefix of two strings.

    Why a binary search over str.startswith and not a character loop: agent
    prompts run to hundreds of thousands of characters and this is on the
    request path; startswith compares in C.
    In: two strings. Out: the number of leading characters they share.
    """
    lo, hi = 0, min(len(a), len(b))
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if a.startswith(b[:mid]):
            lo = mid
        else:
            hi = mid - 1
    return lo


def _prefix_note(slot, text_prompt):
    """Say how much of this request's text an earlier request on the slot already had.

    Why: genai reports no cached-token count on LLMPipeline/VLMPipeline
    [OBSERVED 2026-11-27, genai 2026.4.1.0-3408: get_metrics exists only on
    ContinuousBatchingPipeline], so a long TTFT cannot be told apart as "much
    new text" or "the prefix cache did not hit" from the log alone. With the
    new-character count beside the TTFT, a hit shows as TTFT in proportion to
    `new`, a miss as TTFT in proportion to the whole prompt. `best` differs
    from `prev` when another agent's request came in between.
    The text is the messages' content joined, not the rendered chat template:
    tool schemas and tool-call arguments are not in it, so the counts are a
    proxy for the token prefix, not the runtime's own figure [INFERRED].

    In: the slot and the request text. Out: a log fragment such as
    ", prev 96354 (61%), new 60929" (plus "best ..." when an older request
    matches further), or "" for the slot's first request. Remembers the text
    on the slot, newest last, PREFIX_NOTE_KEEP deep. Never raises.
    """
    try:
        recent = slot.recent_prompts
        note = ""
        if recent and text_prompt:
            prev = _common_prefix_len(text_prompt, recent[-1])
            best = max(_common_prefix_len(text_prompt, old) for old in recent)
            size = len(text_prompt)
            note = f", prev {prev} ({100 * prev // size}%)"
            if best > prev:
                note += f", best {best} ({100 * best // size}%)"
            note += f", new {size - best}"
        recent.append(text_prompt)
        del recent[:-PREFIX_NOTE_KEEP]
        return note
    except Exception:
        return ""


def _maybe_capture_prewarm(raw_messages):
    """Save a big (agent) prompt to PREWARM_FILE so the next startup can warm
    the prefix cache. Debounced on the system prompt — written once per distinct
    system prompt, not every turn. Stale-safe: if the agent's prompt later
    changes, a fresh request overwrites the file; a mismatch only costs a cold
    first turn, never a wrong answer.
    """
    if not PREWARM_FILE or not raw_messages:
        return
    sys_text = "".join(str(m.get("content", "")) for m in raw_messages
                       if m.get("role") == "system")
    if len(sys_text) < PREWARM_MIN_CHARS:
        return
    global _prewarm_hash
    # sha256, not builtin hash(): hash() is PYTHONHASHSEED-salted per process,
    # which forced one redundant rewrite after every restart.
    h = hashlib.sha256(sys_text.encode("utf-8")).hexdigest()
    if h == _prewarm_hash:
        return
    # Save system + the first user turn — enough to cache the shared prefix.
    to_save = []
    for m in raw_messages:
        to_save.append({"role": m.get("role", "user"), "content": m.get("content", "")})
        if m.get("role") == "user":
            break
    try:
        with open(PREWARM_FILE, "w", encoding="utf-8") as f:
            json.dump(to_save, f)
        _prewarm_hash = h
    except OSError:
        pass


def _prewarm_slot(slot):
    """Prefill the saved prompt at startup so the first real (cold) turn is a
    cache hit. Only meaningful on a GPU/CPU slot with prefix caching live —
    LLM and VLM slots both prefix-cache (see DeviceSlot.load).
    """
    if not (PREWARM_FILE and PROMPT_CACHE
            and slot.device_name in ("GPU", "CPU")
            and getattr(slot, "supports_prefix_cache", False)
            and getattr(slot, "kv_pool_gb", 0)):
        # No live cache pool — a prewarm prefill would burn a full 30B-scale
        # prefill at startup for nothing (slots whose runtime rejected the
        # scheduler config and fell back to the plain pipeline, which zero
        # kv_pool_gb at load).
        return
    # Only the slot plain text routes to. In dual mode the OTHER slot exists
    # for an agent's SIDE requests — OpenCode's small_model, which sends short
    # titles and never the big system prompt the prewarm file holds. Warming
    # it there is worse than useless: it caches a prefix that can never hit,
    # and the prefill BLOCKS that slot's queue while it runs. [OBSERVED
    # 2026-09-13, B60 dual mode] Phi-3.5-mini on CPU spent 233.1s prewarming
    # the coder's 8k-token prompt, and a title request that arrived 5s after
    # startup was answered 157s later, having sat behind it the whole time.
    #
    # PREWARM_SLOT is resolved from topology in main(), NOT from
    # _route_request: routing consults _slot_serviceable, and slots finish
    # loading at wildly different times (B60: CPU 2s, GPU 44s), so asking mid
    # startup returns whichever happens to be ready and re-introduces the bug.
    if PREWARM_SLOT is not None and slot is not PREWARM_SLOT:
        return
    if not os.path.isfile(PREWARM_FILE):
        return
    try:
        with open(PREWARM_FILE, encoding="utf-8") as f:
            raw_messages = json.load(f)
    except (OSError, ValueError):
        return
    if not raw_messages:
        return
    try:
        gen = ovg.GenerationConfig()
        gen.max_new_tokens = 1
        gen.do_sample = False
        t0 = time.perf_counter()
        if slot.model_type == "vlm":
            # Replay through the same flattening the serving path uses, so
            # the cached token prefix matches real requests (VLMPipeline
            # takes a flattened string, not ChatHistory). A slot whose tool
            # turns render the roles is warmed with that shape instead: the
            # saved prompt is an agent's, and agents send tools every turn.
            text_prompt, _, raw = parse_messages(raw_messages, max_dim)
            rendered = (slot.render_roles_prompt(raw, always=True)
                        if slot.roles_for_tools else None)
            if rendered is not None:
                slot.generate_vlm(rendered, [], gen, raw_prompt="roles")
            else:
                slot.generate_vlm(text_prompt, [], gen)
        else:
            slot.generate_llm(raw_messages, gen)  # prefills -> populates prefix cache
        slot.prewarmed = True
        print(f"  [{slot.device_name}] pre-warmed prompt cache from "
              f"{os.path.basename(PREWARM_FILE)} ({time.perf_counter() - t0:.1f}s)",
              flush=True)
    except Exception as e:
        slot.prewarmed = False
        print(f"  [{slot.device_name}] pre-warm failed: {explain_genai_error(e, slot)}", flush=True)


# ---------------------------------------------------------------------------
# Debug logging
# ---------------------------------------------------------------------------

def _log_raw_tool_turn(slot, raw, tool_calls):
    """--debug dump of a tool turn's unprocessed output, and what it became.

    Why: a turn can end with no call and no content and leave nothing to
    diagnose. A B60 Qwen3-14B turn produced 382 tokens, OpenCode ended the
    run, and whether the text was all <think> or a call written inside
    <think> (where _ToolCallGate never looks) could not be told [OBSERVED
    2026-09-24]. The splitter and gate consume the stream as it arrives, so
    the raw text only exists if it is kept on purpose.

    It must never fail. Model text is arbitrary Unicode and stdout may not
    be: under a scheduled task's cmd redirect it is cp1252, and printing a
    model's '→' raised UnicodeEncodeError inside the stream, killed every
    turn at its last token, and OpenCode retried the same request forever
    [OBSERVED 2026-09-24, B60]. So each line is escaped into stdout's own
    encoding, and anything else that goes wrong is swallowed -- a debug aid
    that can break the thing it observes is worse than none.

    In: the slot, the full generated text (reasoning included, untouched),
    and the parsed calls. Out: nothing; prints only under --debug.
    """
    if not debug:
        return
    try:
        enc = getattr(sys.stdout, "encoding", None) or "utf-8"

        def safe(text):
            return text.encode(enc, "backslashreplace").decode(enc, "replace")

        outcome = f"{len(tool_calls)} call(s) parsed" if tool_calls else "NO call parsed"
        print(f"{datetime.now():%H:%M:%S} [DEBUG] [{slot.device_name}] raw tool-turn output "
              f"({len(raw)} chars, {outcome}):", flush=True)
        for line in raw.splitlines() or [""]:
            print(safe(f"  | {line}"), flush=True)
        print(f"{datetime.now():%H:%M:%S} [DEBUG] [{slot.device_name}] end raw output", flush=True)
    except Exception:
        pass


def _log_request(api_label):
    """--debug dump of an inbound request (method, path, UA, pretty body).

    Why the UA line: half of all client-compat bugs (#19, #24, Copilot picker)
    start with 'which client sent this shape?' — the body alone doesn't say.
    """
    if not debug:
        return
    body_raw = request.get_data(as_text=True)
    try:
        body_str = json.dumps(json.loads(body_raw), indent=2) if body_raw else ""
    except Exception:
        body_str = body_raw
    ua = request.headers.get("User-Agent", "")
    print(f"{datetime.now():%H:%M:%S} [DEBUG/{api_label}] {request.method} {request.path}"
          f"  UA={ua!r}", flush=True)
    if body_str:
        for line in body_str.splitlines():
            print(f"  {line}", flush=True)


@app.before_request
def _debug_openai():
    """Tag --debug dumps from the OpenAI-port app (see _log_request)."""
    _log_request("OpenAI")


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@app.route("/")
def gui():
    """The chat web UI (templates/index.html + static/)."""
    return render_template("index.html")


@app.route("/health", methods=["GET"])
def health():
    """Liveness + per-slot state. Contract notes are inline below; the
    field set is consumed by the web UI status dot and external launchers.
    ``provenance`` is the runtime/driver/flags block benchmark.py copies into
    every results file (build_provenance)."""
    devices = {}
    if primary and primary.status != "not_configured":
        devices[primary.device_name.lower()] = primary.info
    if secondary and secondary.status != "not_configured":
        devices[secondary.device_name.lower()] = secondary.info
    # prompt_cache stays a bare bool — launcher health checks truth-test
    # it; the details live in prompt_cache_info (per-slot TTFT
    # and prewarm state are in each device's info block).
    result = {"status": overall_status(), "version": __version__,
              "devices": devices,
              "provenance": PROVENANCE,
              "prompt_cache": PROMPT_CACHE,
              "prompt_cache_info": {
                  "enabled": PROMPT_CACHE,
                  # pinned --cache-size-gb value; null = auto-sized (the
                  # resolved size is per-slot: devices[*].kv_pool_gb)
                  "pool_gb": PROMPT_CACHE_GB,
                  "auto": PROMPT_CACHE_GB is None,
                  "prewarm_file": PREWARM_FILE,
              }}
    if whisper_slot and whisper_slot.status != "not_configured":
        result["whisper"] = whisper_slot.info
    if embed_slot and embed_slot.status != "not_configured":
        result["embed"] = embed_slot.info
    return jsonify(result)


@app.route("/v1/models", methods=["GET"])
def list_models():
    """OpenAI model list. Ids are "name@DEVICE" so a dual-mode setup exposes
    both slots distinctly; _route_request accepts either form back.

    Whisper ("whisper@DEVICE") and the embedder (bare name) are listed too,
    for API clients. The web UI's chat picker (loadModels) keeps only ids of
    the form f"{info['model']}@{info['device_name']}" from /health's
    `devices`, so a slot that cannot chat must report outside `devices`
    (as whisper and embed do), and these two id shapes must stay in step.
    """
    data = []
    for slot in (primary, secondary):
        if slot and slot.status == "ready":
            data.append({
                "id": f"{slot.model_name}@{slot.device_name}",
                "object": "model",
                "created": 0,
                "owned_by": f"local-{slot.device_name.lower()}",
            })
    if whisper_slot and whisper_slot.status == "ready":
        data.append({
            "id": f"whisper@{whisper_slot.device_name}",
            "object": "model",
            "created": 0,
            "owned_by": f"local-{whisper_slot.device_name.lower()}",
        })
    if embed_slot and embed_slot.status == "ready":
        # Bare name, no @DEVICE: unlike the generative slots this one is never
        # routed to by name (there is only one), and a RAG client looks its
        # embedding model up by the exact string it has hard-coded.
        data.append({
            "id": embed_slot.model_name,
            "object": "model",
            "created": 0,
            "owned_by": f"local-{embed_slot.device_name.lower()}",
        })
    return jsonify({"object": "list", "data": data})


def _embed_inputs(body):
    """Pull the texts out of whichever embedding request shape arrived.

    Why: the three clients that matter disagree. OpenAI sends `input` as a
    string or a list, current Ollama sends `input`, pre-0.3 Ollama sends
    `prompt` as a single string, and LangChain-shaped callers send `text`.
    Accepting all four costs four lines and removes a whole class of
    "returns 400 and the index stays empty" reports.

    In: the parsed JSON body. Out: a list of strings, empty when the body
    carries no recognizable input (the caller turns that into a 400).
    """
    value = body.get("input", body.get("prompt", body.get("text")))
    if value is None:
        return []
    if isinstance(value, str):
        return [value]
    if not isinstance(value, (list, tuple)):
        return [str(value)]
    return [v if isinstance(v, str) else str(v) for v in value]


def _embed_or_error(body):
    """Run one embedding request. Returns (vectors, None) or (None, response).

    Why a tuple rather than raising: both wire shapes (OpenAI and Ollama)
    need the same three failure replies with different success envelopes, and
    an exception here would surface to the client as a Flask HTML 500 page.

    In: the parsed body. Out: 503 when no embedding model is loaded, 400 on
    an empty input list, 500 with the reason when the pipeline itself fails.
    """
    if not embed_slot or embed_slot.status != "ready":
        return None, (jsonify({"error": {
            "message": "No embedding model loaded. Start NoLlama with --embed-model-dir.",
            "type": "server_error"}}), 503)
    texts = _embed_inputs(body)
    if not texts:
        return None, (jsonify({"error": {
            "message": "No input provided. Send `input` as a string or a list of strings.",
            "type": "invalid_request_error"}}), 400)
    print(f"{datetime.now():%H:%M:%S} <- [{embed_slot.device_name}] "
          f"{len(texts)} texts, {sum(len(t) for t in texts)} chars (embed)", flush=True)
    t0 = time.time()
    try:
        vectors = embed_slot.embed(texts)
    except Exception as e:
        print(f"{datetime.now():%H:%M:%S} !! [{embed_slot.device_name}] "
              f"embed error: {e}", flush=True)
        return None, (jsonify({"error": {
            "message": f"Embedding failed: {e}", "type": "server_error"}}), 500)
    print(f"{datetime.now():%H:%M:%S} -> [{embed_slot.device_name}] "
          f"{len(vectors)} embeddings in {time.time() - t0:.2f}s", flush=True)
    return vectors, None


def _embed_token_estimate(texts):
    """Rough prompt_tokens for an embedding usage block: ~4 chars per token.

    Why an estimate is honest here: the embedding pipeline does not report a
    token count, and clients use this field for logging rather than billing.
    Named so nobody mistakes it for a measurement.
    """
    return sum(len(t) for t in texts) // 4


@app.route("/v1/embeddings", methods=["POST"])
def openai_embeddings():
    """OpenAI-compatible embeddings. `data` is index-ordered, as clients assume."""
    body = request.get_json(silent=True) or {}
    vectors, err = _embed_or_error(body)
    if err:
        return err
    tokens = _embed_token_estimate(_embed_inputs(body))
    return jsonify({
        "object": "list",
        "model": body.get("model") or embed_slot.model_name,
        "data": [{"object": "embedding", "index": i, "embedding": v}
                 for i, v in enumerate(vectors)],
        "usage": {"prompt_tokens": tokens, "total_tokens": tokens},
    })


def _ollama_embed_body():
    """Ollama /api/embed response: the batch shape, `embeddings` plural."""
    body = request.get_json(silent=True) or {}
    t0 = time.time()
    vectors, err = _embed_or_error(body)
    if err:
        return err
    return jsonify({
        "model": body.get("model") or embed_slot.model_name,
        "embeddings": vectors,
        "total_duration": int((time.time() - t0) * 1e9),
        "load_duration": 0,
        "prompt_eval_count": _embed_token_estimate(_embed_inputs(body)),
    })


def _ollama_embeddings_legacy_body():
    """Ollama's pre-0.3 /api/embeddings: one vector, key `embedding` singular.

    Why keep it: it is the shape several RAG clients still send, and the two
    endpoints differ by one letter — a client on the old path against a
    server that only serves the new one gets a 404 and reports "embeddings
    are broken" with nothing else to go on.
    """
    body = request.get_json(silent=True) or {}
    vectors, err = _embed_or_error(body)
    if err:
        return err
    return jsonify({"embedding": vectors[0]})


# The Ollama-shaped embedding routes are served on BOTH ports. A RAG client is
# configured with ONE base URL for chat and embeddings, and with
# --ollama-port 0 the Ollama port does not exist at all — so without these the
# client silently gets no vectors. (Mirrors ollama_v1_chat_completions, which
# serves the OpenAI path on the Ollama port for the same reason.)
@app.route("/api/embed", methods=["POST"])
def openai_port_ollama_embed():
    """Ollama batch embeddings on the OpenAI port. See _ollama_embed_body."""
    return _ollama_embed_body()


@app.route("/api/embeddings", methods=["POST"])
def openai_port_ollama_embeddings_legacy():
    """Legacy single-vector embeddings on the OpenAI port."""
    return _ollama_embeddings_legacy_body()


@app.route("/v1/cancel", methods=["POST"])
def cancel_generation():
    """Stop any in-progress generation. Returns immediately."""
    for slot in (primary, secondary):
        if slot:
            slot.cancel()
    return jsonify({"status": "ok"})


@app.route("/v1/audio/transcriptions", methods=["POST"])
def audio_transcriptions():
    """OpenAI-compatible speech-to-text. Accepts multipart form with audio file.

    Why: the STT surface clients already speak. `json`/`text` give the
    transcript; `verbose_json` adds segment and word timestamps (T-057),
    which is what karaoke and subtitle tools are built on.

    In: multipart `file`, optional `language`, `response_format` (json,
    text, verbose_json), `timestamp_granularities[]` (segment, word;
    verbose_json only, default segment, as OpenAI). Out: JSON or text;
    400 for any other format or granularity, or granularities without
    verbose_json, rather than quietly answering in a shape nobody asked for.
    """
    if not whisper_slot or whisper_slot.status != "ready":
        return openai_error(
            "No speech-to-text model loaded. Use --whisper-dir.", "server_error", 503,
        )

    if "file" not in request.files:
        return openai_error("'file' is required (multipart form upload)")

    audio_file = request.files["file"]
    language = request.form.get("language")
    response_format = request.form.get("response_format", "json")
    if response_format not in ("json", "text", "verbose_json"):
        return openai_error(
            f"response_format '{response_format}' is not supported; "
            "use json, text or verbose_json")
    # The openai SDK sends the list as repeated `timestamp_granularities[]`
    # fields; curl users tend to drop the brackets. Accept both.
    granularities = (request.form.getlist("timestamp_granularities[]")
                     + request.form.getlist("timestamp_granularities"))
    unknown = [g for g in granularities if g not in ("segment", "word")]
    if unknown:
        return openai_error(
            f"timestamp_granularities {unknown} not supported; use segment and/or word")
    if granularities and response_format != "verbose_json":
        return openai_error("timestamp_granularities needs response_format=verbose_json")
    if response_format == "verbose_json" and not granularities:
        granularities = ["segment"]

    try:
        audio_samples = _load_audio(audio_file)
    except Exception as e:
        return openai_error(f"Failed to read audio: {e}")

    duration = len(audio_samples) / 16000
    lang_tag = f", lang={language}" if language else ""
    print(f"\n{datetime.now():%H:%M:%S} <- [{whisper_slot.device_name}] "
          f"Whisper {duration:.1f}s audio{lang_tag}", flush=True)

    if response_format == "verbose_json":
        want_words = "word" in granularities
        t0 = time.perf_counter()
        try:
            result = whisper_slot.transcribe_timed(
                audio_samples, language=language, want_words=want_words)
        except Exception as e:
            print(f"{datetime.now():%H:%M:%S} !! [{whisper_slot.device_name}] "
                  f"Whisper error: {e}", flush=True)
            return openai_error(f"Transcription failed: {e}", "server_error", 500)
        body = whisper_verbose_json(result, duration, language,
                                    "segment" in granularities, want_words)
        elapsed = time.perf_counter() - t0
        print(f"{datetime.now():%H:%M:%S} -> [{whisper_slot.device_name}] "
              f"Whisper {len(body['text'])} chars, "
              f"{len(body.get('segments', []))} segments, "
              f"{len(body.get('words', []))} words in {elapsed:.1f}s", flush=True)
        return jsonify(body)

    t0 = time.perf_counter()
    try:
        text = whisper_slot.transcribe(audio_samples, language=language)
    except Exception as e:
        print(f"{datetime.now():%H:%M:%S} !! [{whisper_slot.device_name}] "
              f"Whisper error: {e}", flush=True)
        return openai_error(f"Transcription failed: {e}", "server_error", 500)

    elapsed = time.perf_counter() - t0
    print(f"{datetime.now():%H:%M:%S} -> [{whisper_slot.device_name}] "
          f"Whisper {len(text)} chars in {elapsed:.1f}s", flush=True)

    if response_format == "text":
        return Response(text, mimetype="text/plain")

    return jsonify({"text": text})


@app.route("/v1/chat/completions", methods=["POST"])
def chat_completions():
    """The main OpenAI chat endpoint — parse, route, gate tools, then pick one
    of the generation paths. docs/request-flow.mmd is the map of this
    function; the inline comments below carry the per-branch why.
    """
    if overall_status() != "ready":
        return openai_error(
            f"Server not ready (status: {overall_status()}). "
            "Check GET /health.", "server_error", 503,
        )

    body = request.get_json(silent=True)
    if not body:
        return openai_error("Request body must be JSON")
    messages = body.get("messages")
    if not messages:
        return openai_error("'messages' is required")

    max_tokens = body.get("max_tokens", 4096)
    temperature = body.get("temperature", 0.0)
    top_p = body.get("top_p", 1.0)
    stream = body.get("stream", False)
    # Opt-in final usage chunk on a stream (OpenAI's stream_options); the
    # non-streaming reply always carries usage.
    include_usage = bool((body.get("stream_options") or {}).get("include_usage"))
    requested_model = body.get("model", "")
    tools = body.get("tools") or []
    usage = {}  # this request's token counts, filled by the generate call

    # Parse messages
    try:
        text_prompt, images, raw_messages = parse_messages(messages, max_dim)
    except FileNotFoundError as e:
        return openai_error(str(e))
    except ValueError as e:
        return openai_error(str(e))
    except Exception as e:
        return openai_error(f"Failed to parse request: {e}")

    # Route to device
    slot = _route_request(bool(images), requested_model)
    if slot is None:
        if images:
            return openai_error("No vision model loaded. Send text only, or load a VLM.")
        return openai_error("No model ready to handle this request.", "server_error", 503)

    # Tool calling is GPU/iGPU-only. Only when a GPU slot serves the turn do we
    # render tool specs into the prompt and (later) parse calls back out; on
    # NPU/CPU the request is answered as a plain chat turn.
    tools_active = bool(tools) and _tools_supported(slot)
    native_prompt = None
    if tools_active:
        try:
            text_prompt, images, raw_messages = parse_messages(
                prepare_messages_for_tools(
                    messages, tools, name_results=not getattr(slot, "bare_tool_tag", False)),
                max_dim)
        except Exception as e:
            return openai_error(f"Failed to parse request: {e}")
        # --tool-template native: LLM slots only. A VLM prompt carries
        # image tags the renderer does not know.
        if (TOOL_TEMPLATE == "native" and slot.model_type == "llm"
                and slot.model_dir):
            native_prompt = render_native_tool_prompt(slot.model_dir, messages, tools)
        elif TOOL_TEMPLATE == "native" and not getattr(slot, "_native_vlm_noted", False):
            # Said once per slot: the startup banner promised native, and a
            # VLM slot silently getting Qwen-XML instead cost an agent-probe
            # pass that measured the wrong dialect [OBSERVED 2026-12-08,
            # Muse Glimmer, byte-identical output under both settings].
            slot._native_vlm_noted = True
            print(f"{datetime.now():%H:%M:%S} -- [{slot.device_name}] --tool-template "
                  f"native has no effect on a {slot.model_type.upper()} slot; tool turns "
                  f"use our Qwen-XML rendering", flush=True)
    elif tools:
        print(f"{datetime.now():%H:%M:%S} -- [{slot.device_name}] "
              f"tools ignored (GPU-only feature)", flush=True)

    # Reject images on LLM
    if images and slot.model_type == "llm":
        return openai_error(
            f"Model '{slot.model_name}' on {slot.device_name} does not support images. "
            "Remove image content or load a VLM."
        )

    # Reload if the slot was idle-unloaded (blocks until ready)
    try:
        slot.ensure_loaded()
    except Exception as e:
        return openai_error(f"Failed to reload model: {e}", "server_error", 500)

    # Build generation config
    gen = ovg.GenerationConfig()
    gen.max_new_tokens = max_tokens
    if temperature and temperature > 0.01:
        gen.do_sample = True
        gen.temperature = temperature
        gen.top_p = top_p
    else:
        gen.do_sample = False
        gen.top_k = 1
    apply_penalties(gen,
                    repetition=body.get("repetition_penalty"),
                    frequency=body.get("frequency_penalty"),
                    presence=body.get("presence_penalty"))
    apply_seed(gen, body.get("seed"))

    completion_id = make_id()
    created = int(time.time())
    n_images = len(images)
    tag = f"{n_images} image{'s' if n_images != 1 else ''}, " if n_images else ""
    stream_tag = " (stream)" if stream else ""
    print(f"\n{datetime.now():%H:%M:%S} <- [{slot.device_name}] {tag}"
          f"{len(text_prompt)} chars{_prefix_note(slot, text_prompt)}, "
          f"max_tokens={max_tokens}{stream_tag}",
          flush=True)

    t0 = time.perf_counter()

    # Capture a big agent prompt so the next startup can pre-warm it (no-op
    # unless --prewarm is set). VLM slots prefix-cache too, so they capture too.
    _maybe_capture_prewarm(raw_messages)

    # --- VLM path ---
    if slot.model_type == "vlm":
        # The LLM path reads the no-think marker off raw_messages inside its
        # seam; the VLM seam gets a prompt string, so the switch is applied
        # here by rendering that string ourselves (render_nothink_prompt).
        # Earlier thinking the client sent back needs the roles rendered too,
        # or it has nowhere to go (render_roles_prompt), and Glimmer 1.5 needs
        # them on every tool turn (roles_for_tools). The no-think render
        # already renders the roles, so it carries the thinking as well.
        raw_prompt = False
        tool_roles = tools_active and slot.roles_for_tools
        if _no_think_requested(raw_messages):
            rendered = slot.render_nothink_prompt(raw_messages, images)
            if rendered is not None:
                text_prompt, raw_prompt = rendered, True
        elif tool_roles or any(m.get("reasoning_content") for m in raw_messages):
            rendered = slot.render_roles_prompt(raw_messages, always=tool_roles)
            if rendered is not None:
                text_prompt, raw_prompt = rendered, "roles"
        # Tool turns are buffered like the LLM path's (structured tool_calls
        # need the whole generation); images alongside tools are allowed — a
        # screenshot plus tool specs is a legitimate agent turn.
        if stream and tools_active:
            return Response(
                _sse_tool_stream(slot, raw_messages, gen, tools, completion_id,
                                 created, t0, vlm=(text_prompt, images, raw_prompt),
                                 include_usage=include_usage),
                mimetype="text/event-stream",
                headers={"X-Device": slot.device_name, "X-Model": slot.model_name},
            )
        if stream:
            return Response(
                slot.stream_vlm(text_prompt, images, gen, completion_id, created, t0,
                                raw_prompt=raw_prompt, include_usage=include_usage),
                mimetype="text/event-stream",
                headers={"X-Device": slot.device_name, "X-Model": slot.model_name},
            )

        try:
            text = slot.generate_vlm(text_prompt, images, gen, raw_prompt=raw_prompt,
                                     usage=usage)
        except Exception as e:
            err = explain_genai_error(e, slot)  # same hints as the LLM path
            print(f"{datetime.now():%H:%M:%S} !! [{slot.device_name}] VLM error: {err}", flush=True)
            return openai_error(f"Inference failed: {err}", "server_error", 500)

        elapsed = time.perf_counter() - t0
        print(f"{datetime.now():%H:%M:%S} -> [{slot.device_name}] "
              f"{len(text)} chars in {elapsed:.1f}s", flush=True)

        tool_calls = []
        if tools_active:
            raw_text = text
            text, tool_calls = parse_tool_calls(text, tools)
            _log_raw_tool_turn(slot, raw_text, tool_calls)
            if tool_calls:
                print(f"{datetime.now():%H:%M:%S} -> [{slot.device_name}] "
                      f"{len(tool_calls)} tool call(s): "
                      f"{', '.join(tc['function']['name'] for tc in tool_calls)}",
                      flush=True)
        message, finish_reason = _assistant_message(
            text, tool_calls, slot.preseeded_for(raw_prompt),
            _hit_token_cap(usage, 0, max_tokens))

        resp = jsonify({
            "id": completion_id, "object": "chat.completion",
            "created": created, "model": slot.model_name,
            "choices": [{"index": 0, "message": message, "finish_reason": finish_reason}],
            "usage": usage_block(usage),
        })
        resp.headers["X-Device"] = slot.device_name
        resp.headers["X-Model"] = slot.model_name
        return resp

    # --- LLM path ---
    if stream and not tools_active:
        return Response(
            slot.stream_llm(raw_messages, gen, completion_id, created, t0,
                            include_usage=include_usage),
            mimetype="text/event-stream",
            headers={"X-Device": slot.device_name, "X-Model": slot.model_name},
        )

    # Tool turns must be buffered (we need the whole generation before emitting a
    # structured tool_calls delta). When streaming, buffer in a background thread
    # and emit SSE keep-alive frames so a long prefill on a big agent prompt
    # doesn't trip the client's idle watchdog (see _sse_tool_stream).
    if stream and tools_active:
        return Response(
            _sse_tool_stream(slot, raw_messages, gen, tools, completion_id, created, t0,
                             native_prompt=native_prompt, include_usage=include_usage),
            mimetype="text/event-stream",
            headers={"X-Device": slot.device_name, "X-Model": slot.model_name},
        )

    # Non-streaming (with or without tools): one blocking generate + JSON reply.
    try:
        text = (slot.generate_llm(raw_messages, gen, prompt=native_prompt, usage=usage)
                if native_prompt is not None else slot.generate_llm(raw_messages, gen,
                                                                    usage=usage))
    except Exception as e:
        err = explain_genai_error(e, slot)
        print(f"{datetime.now():%H:%M:%S} !! [{slot.device_name}] LLM error: {err}", flush=True)
        return openai_error(f"Inference failed: {err}", "server_error", 500)

    elapsed = time.perf_counter() - t0
    # The runtime's count when it has one; the word count is the old estimate.
    n_tok = usage.get("completion_tokens")
    shown = f"{n_tok}" if n_tok is not None else f"~{len(text.split())}"
    n_tok = n_tok if n_tok is not None else len(text.split())
    ttft = (f", TTFT {slot.last_ttft_ms:.0f}ms"
            if slot.last_ttft_ms is not None else "")
    print(f"{datetime.now():%H:%M:%S} -> [{slot.device_name}] "
          f"{shown} tokens in {elapsed:.1f}s ({n_tok / max(elapsed, 1e-6):.1f} tok/s{ttft})",
          flush=True)

    tool_calls = []
    if tools_active:
        raw_text = text
        text, tool_calls = parse_tool_calls(text, tools)
        _log_raw_tool_turn(slot, raw_text, tool_calls)
        if tool_calls:
            print(f"{datetime.now():%H:%M:%S} -> [{slot.device_name}] "
                  f"{len(tool_calls)} tool call(s): "
                  f"{', '.join(tc['function']['name'] for tc in tool_calls)}",
                  flush=True)

    preseeded = (native_prompt.rstrip().endswith("<think>") if native_prompt is not None
                 else slot.think_preseeded)
    message, finish_reason = _assistant_message(text, tool_calls, preseeded,
                                                _hit_token_cap(usage, 0, max_tokens))

    resp = jsonify({
        "id": completion_id, "object": "chat.completion",
        "created": created, "model": slot.model_name,
        "choices": [{"index": 0, "message": message, "finish_reason": finish_reason}],
        "usage": usage_block(usage),
    })
    resp.headers["X-Device"] = slot.device_name
    resp.headers["X-Model"] = slot.model_name
    return resp


# ---------------------------------------------------------------------------
# Ollama-compatible API (port 11434)
# ---------------------------------------------------------------------------

ollama_app = Flask("NoLlama-Ollama")
ollama_app.config["MAX_CONTENT_LENGTH"] = MAX_REQUEST_BYTES


@ollama_app.before_request
def _debug_ollama():
    """Tag --debug dumps from the Ollama-port app (see _log_request)."""
    _log_request("Ollama")


@ollama_app.route("/")
def ollama_health():
    """The exact plain-text string Ollama serves at / — clients (and our own
    _identify_ollama) probe for it verbatim."""
    return "Ollama is running"


@ollama_app.route("/api/version", methods=["GET"])
def ollama_version():
    """Two callers, two answers. --vscode-compat gets a plausible Ollama
    version because VS Code validates the field (see VSCODE_OLLAMA_VERSION);
    everyone else gets our real version, prefixed so no client mistakes us
    for Ollama. It used to report a hardcoded "nollama-0.1.0" here, which
    stopped being true a long time ago.
    """
    version = VSCODE_OLLAMA_VERSION if vscode_compat else f"nollama-{__version__}"
    return jsonify({"version": version})


@ollama_app.route("/api/embed", methods=["POST"])
def ollama_embed():
    """Ollama batch embeddings. See _ollama_embed_body for the wire shape."""
    return _ollama_embed_body()


@ollama_app.route("/api/embeddings", methods=["POST"])
def ollama_embeddings_legacy():
    """Legacy single-vector embeddings. See _ollama_embeddings_legacy_body."""
    return _ollama_embeddings_legacy_body()


@ollama_app.route("/api/tags", methods=["GET"])
def ollama_tags():
    """Ollama's model list. Names are bare (no @DEVICE): Ollama clients echo
    the name straight back in requests, and Copilot's picker shows it."""
    models = []
    for slot in (primary, secondary):
        if slot and slot.status == "ready":
            models.append({
                "name": slot.model_name,
                "model": slot.model_name,
                "size": slot.info.get("size", 0),
                "details": {
                    "family": slot.model_name.split("-")[0],
                    "parameter_size": "",
                    "quantization_level": "int4",
                },
            })
    if embed_slot and embed_slot.status == "ready":
        # A RAG client looks its embedding model up in this list by a name it
        # has hard-coded, and downloads it from ollama.com when the name is
        # absent — so --embed-name exists to make that string match.
        models.append({
            "name": embed_slot.model_name,
            "model": embed_slot.model_name,
            "size": 0,
            "details": {
                "family": "bert",
                "parameter_size": "",
                "quantization_level": "",
            },
        })
    return jsonify({"models": models})


@ollama_app.route("/api/show", methods=["POST"])
def ollama_show():
    """Per-model metadata; the capabilities list is the load-bearing part —
    'tools' only on GPU/CPU slots so Copilot won't offer NPU models for
    agent mode (inline comments below carry the client quirks)."""
    body = request.get_json(silent=True) or {}
    model_name = body.get("model", "")

    model_info = {}
    # Copilot Chat uses `general.basename` to label models in the picker, but
    # it prefers the name returned by /api/tags. Echo back what we returned there
    # so the picker shows the same name the user sees in /api/tags.
    if request.headers.get("User-Agent", "").startswith("GitHubCopilotChat/"):
        model_info["general.basename"] = model_name

    for slot in (primary, secondary):
        if slot and slot.model_name == model_name:
            # Only advertise `tools` for GPU/iGPU slots — tool calling is a
            # GPU-only feature, so NPU/CPU models show as completion-only and
            # Copilot won't offer them for agent (tool) mode.
            caps = ["completion"] + (["tools"] if _tools_supported(slot) else [])
            return jsonify({
                "model": model_name,
                "details": {
                    "family": model_name.split("-")[0],
                    "parameter_size": "",
                    "quantization_level": "int4",
                },
                "model_info": model_info,
                "capabilities": caps,
            })
    if embed_slot and embed_slot.status == "ready" and embed_slot.model_name == model_name:
        # "embedding", never "completion": a client that reads this list
        # decides from it whether the model can answer a chat request, and
        # this one cannot. Ollama reports the same single capability.
        return jsonify({
            "model": model_name,
            "details": {"family": "bert", "parameter_size": "",
                        "quantization_level": ""},
            "model_info": model_info,
            "capabilities": ["embedding"],
        })
    # Unknown model — we can't confirm it's on a GPU, so don't claim tools.
    return jsonify({"model": model_name, "details": {}, "model_info": model_info,
                    "capabilities": ["completion"]})


@ollama_app.route("/api/chat", methods=["POST"])
def ollama_chat():
    """Ollama chat endpoint — translates Ollama message shape (images[] as
    bare base64, options.num_predict/temperature) into the internal one and
    mirrors chat_completions' flow; docs/request-flow.mmd maps both. Kept
    separate rather than adapted onto chat_completions: the response framing
    (ndjson vs SSE, arguments-as-object) differs at every exit point.
    """
    if overall_status() != "ready":
        return jsonify({"error": "model not ready"}), 503

    body = request.get_json(silent=True) or {}
    ollama_messages = body.get("messages", [])
    stream = body.get("stream", True)  # Ollama defaults to streaming
    requested_model = body.get("model", "")

    max_tokens = body.get("options", {}).get("num_predict", 2048)
    temperature = body.get("options", {}).get("temperature", 0.0)
    tools = body.get("tools") or []

    # Translate Ollama messages to internal format
    has_images = False
    internal_messages = []
    for msg in ollama_messages:
        role = msg.get("role", "user")
        content = msg.get("content") or ""  # explicit null is legal, see parse_messages
        msg_images = msg.get("images", [])

        if msg_images:
            has_images = True
            blocks = [{"type": "text", "text": content}]
            for img_b64 in msg_images:
                blocks.append({
                    "type": "image_url",
                    "image_url": {"url": f"data:image/jpeg;base64,{img_b64}"},
                })
            internal_messages.append({"role": role, "content": blocks})
        else:
            internal_messages.append({"role": role, "content": content})

    # Route to device
    slot = _route_request(has_images, requested_model)
    if slot is None:
        return jsonify({"error": "no model ready"}), 503

    # Tool calling is GPU/iGPU-only (see chat_completions). Only on a GPU slot do
    # we render tool specs into the prompt; on NPU/CPU we ignore `tools`.
    tools_active = bool(tools) and _tools_supported(slot)
    if tools_active:
        # Render tool specs + prior calls into the prompt. Images ride along
        # untouched — a screenshot plus tool specs is a legitimate agent turn
        # on a VLM slot.
        internal_messages = prepare_messages_for_tools(
            ollama_messages, tools, name_results=not getattr(slot, "bare_tool_tag", False))
    elif tools:
        print(f"{datetime.now():%H:%M:%S} -- [{slot.device_name}] [Ollama] "
              f"tools ignored (GPU-only feature)", flush=True)

    # Parse through same pipeline as OpenAI
    try:
        text_prompt, images, raw_messages = parse_messages(internal_messages, max_dim)
    except Exception as e:
        return jsonify({"error": str(e)}), 400

    if has_images and slot.model_type == "llm":
        return jsonify({"error": f"model '{slot.model_name}' does not support images"}), 400

    try:
        slot.ensure_loaded()
    except Exception as e:
        return jsonify({"error": f"Failed to reload model: {e}"}), 500

    # Capture a big agent prompt so the next startup can pre-warm it (no-op
    # unless --prewarm is set). Mirrors the OpenAI path at chat_completions —
    # clients on the plain Ollama API (pre-0.53 Copilot, Open WebUI, ...)
    # reach us through this handler, not /v1. VLM slots prefix-cache too.
    _maybe_capture_prewarm(raw_messages)

    # Build generation config
    gen = ovg.GenerationConfig()
    gen.max_new_tokens = max_tokens
    if temperature and temperature > 0.01:
        gen.do_sample = True
        gen.temperature = temperature
    else:
        gen.do_sample = False
        gen.top_k = 1
    _opts = body.get("options", {})
    apply_penalties(gen,
                    repetition=_opts.get("repeat_penalty"),
                    frequency=_opts.get("frequency_penalty"),
                    presence=_opts.get("presence_penalty"))
    apply_seed(gen, _opts.get("seed"))

    print(f"\n{datetime.now():%H:%M:%S} <- [{slot.device_name}] [Ollama] "
          f"{'image, ' if has_images else ''}{len(text_prompt)} chars"
          f"{' (stream)' if stream else ''}", flush=True)

    t0 = time.perf_counter()
    usage = {}  # filled by the generate call; see ollama_counts

    # VLM path (no streaming)
    if slot.model_type == "vlm":
        raw_prompt = False
        if tools_active and slot.roles_for_tools:  # Glimmer 1.5, as in chat_completions
            rendered = slot.render_roles_prompt(raw_messages, always=True)
            if rendered is not None:
                text_prompt, raw_prompt = rendered, "roles"
        try:
            text = slot.generate_vlm(text_prompt, images, gen, raw_prompt=raw_prompt,
                                     usage=usage)
        except Exception as e:
            return jsonify({"error": str(e)}), 500

        elapsed = time.perf_counter() - t0
        print(f"{datetime.now():%H:%M:%S} -> [{slot.device_name}] [Ollama] "
              f"{len(text)} chars in {elapsed:.1f}s", flush=True)

        message = {"role": "assistant", "content": text}
        if tools_active:
            raw_text = text
            text, tool_calls = parse_tool_calls(text, tools)
            _log_raw_tool_turn(slot, raw_text, tool_calls)
            message["content"] = text
            if tool_calls:
                # Ollama shape: arguments are an object, not a JSON string.
                message["tool_calls"] = [{
                    "function": {
                        "name": tc["function"]["name"],
                        "arguments": json.loads(tc["function"]["arguments"]),
                    }
                } for tc in tool_calls]
                print(f"{datetime.now():%H:%M:%S} -> [{slot.device_name}] [Ollama] "
                      f"{len(tool_calls)} tool call(s): "
                      f"{', '.join(tc['function']['name'] for tc in tool_calls)}",
                      flush=True)

        return jsonify({
            "model": slot.model_name,
            "message": message,
            "done": True,
            "total_duration": int(elapsed * 1e9),
            **ollama_counts(usage),
        })

    # LLM path. Tool turns are buffered (see chat_completions for why).
    if stream and not tools_active:
        return Response(
            _ollama_stream_chat(slot, raw_messages, gen, t0),
            mimetype="application/x-ndjson",
        )

    try:
        text = slot.generate_llm(raw_messages, gen, usage=usage)
    except Exception as e:
        return jsonify({"error": explain_genai_error(e, slot)}), 500

    elapsed = time.perf_counter() - t0
    ttft = (f", TTFT {slot.last_ttft_ms:.0f}ms"
            if slot.last_ttft_ms is not None else "")
    print(f"{datetime.now():%H:%M:%S} -> [{slot.device_name}] [Ollama] "
          f"~{len(text.split())} tokens in {elapsed:.1f}s{ttft}", flush=True)

    message = {"role": "assistant", "content": text}
    if tools_active:
        raw_text = text
        text, tool_calls = parse_tool_calls(text, tools)
        _log_raw_tool_turn(slot, raw_text, tool_calls)
        message["content"] = text
        if tool_calls:
            # Ollama shape: arguments are an object, not a JSON string.
            message["tool_calls"] = [{
                "function": {
                    "name": tc["function"]["name"],
                    "arguments": json.loads(tc["function"]["arguments"]),
                }
            } for tc in tool_calls]
            print(f"{datetime.now():%H:%M:%S} -> [{slot.device_name}] [Ollama] "
                  f"{len(tool_calls)} tool call(s): "
                  f"{', '.join(tc['function']['name'] for tc in tool_calls)}",
                  flush=True)

    final = {
        "model": slot.model_name,
        "message": message,
        "done": True,
        "total_duration": int(elapsed * 1e9),
        **ollama_counts(usage),
    }
    if stream:
        # tools + stream: emit the buffered result as a single ndjson line.
        return Response(json.dumps(final) + "\n", mimetype="application/x-ndjson")
    return jsonify(final)


def _ollama_stream_chat(slot, raw_messages, gen, t0):
    """Ollama streaming: newline-delimited JSON (not SSE). Protocol layer over
    slot.stream_tokens() — a None marker after 120 s of silence aborts the
    stream, preserving this path's historical no-token timeout. The final
    frame's counts come from the runtime (ollama_counts); an aborted stream
    never exhausts the seam, so it falls back to the chunk count."""
    token_count = 0
    usage = {}
    cancel = threading.Event()  # this request's token — see stream_tokens

    try:
        for token in slot.stream_tokens(raw_messages, gen, heartbeat=120,
                                        tag="[Ollama] ", cancel=cancel, usage=usage):
            if token is None:
                break
            if token_count == 0:
                # Wall-clock TTFT: prefill is over when the first token lands.
                slot.last_ttft_ms = (time.perf_counter() - t0) * 1000
            token_count += 1
            yield json.dumps({
                "model": slot.model_name,
                "message": {"role": "assistant", "content": token},
                "done": False,
            }) + "\n"

        elapsed = time.perf_counter() - t0
        counts = ollama_counts(usage, token_count)
        tps = counts["eval_count"] / elapsed if elapsed > 0 else 0

        yield json.dumps({
            "model": slot.model_name,
            "message": {"role": "assistant", "content": ""},
            "done": True,
            "total_duration": int(elapsed * 1e9),
            **counts,
        }) + "\n"
    finally:
        cancel.set()  # own token — see stream_tokens

    ttft = (f", TTFT {slot.last_ttft_ms:.0f}ms" if token_count and
            slot.last_ttft_ms is not None else "")
    print(f"{datetime.now():%H:%M:%S} -> [{slot.device_name}] [Ollama] "
          f"{counts['eval_count']} tokens in {elapsed:.1f}s ({tps:.1f} tok/s{ttft})",
          flush=True)


@ollama_app.route("/api/generate", methods=["POST"])
def ollama_generate():
    """Single-turn completion (no chat history)."""
    if overall_status() != "ready":
        return jsonify({"error": "model not ready"}), 503

    body = request.get_json(silent=True) or {}
    prompt = body.get("prompt", "")
    stream = body.get("stream", True)
    requested_model = body.get("model", "")
    max_tokens = body.get("options", {}).get("num_predict", 2048)
    temperature = body.get("options", {}).get("temperature", 0.0)

    # Images in generate endpoint
    images_b64 = body.get("images", [])
    has_images = bool(images_b64)

    slot = _route_request(has_images, requested_model)
    if slot is None:
        return jsonify({"error": "no model ready"}), 503

    try:
        slot.ensure_loaded()
    except Exception as e:
        return jsonify({"error": f"Failed to reload model: {e}"}), 500

    gen = ovg.GenerationConfig()
    gen.max_new_tokens = max_tokens
    if temperature and temperature > 0.01:
        gen.do_sample = True
        gen.temperature = temperature
    else:
        gen.do_sample = False
        gen.top_k = 1
    _opts = body.get("options", {})
    apply_penalties(gen,
                    repetition=_opts.get("repeat_penalty"),
                    frequency=_opts.get("frequency_penalty"),
                    presence=_opts.get("presence_penalty"))
    apply_seed(gen, _opts.get("seed"))

    t0 = time.perf_counter()
    usage = {}  # filled by the generate call; see ollama_counts

    # VLM with images
    if has_images and slot.model_type == "vlm":
        img_tensors = []
        for b64 in images_b64:
            img = load_image(f"data:image/jpeg;base64,{b64}", max_dim)
            img_tensors.append(pil_to_tensor(img, max_dim))
        try:
            text = slot.generate_vlm(prompt, img_tensors, gen, usage=usage)
        except Exception as e:
            return jsonify({"error": str(e)}), 500
        elapsed = time.perf_counter() - t0
        return jsonify({
            "model": slot.model_name,
            "response": text,
            "done": True,
            "total_duration": int(elapsed * 1e9),
            **ollama_counts(usage),
        })

    if has_images and slot.model_type == "llm":
        return jsonify({"error": "model does not support images"}), 400

    # Text-only generate → wrap as single-turn chat
    raw_messages = [{"role": "user", "content": prompt}]

    if stream and slot.model_type == "llm":
        return Response(
            _ollama_stream_generate(slot, raw_messages, gen, t0),
            mimetype="application/x-ndjson",
        )

    # Non-streaming
    if slot.model_type == "vlm":
        try:
            text = slot.generate_vlm(prompt, [], gen, usage=usage)
        except Exception as e:
            return jsonify({"error": str(e)}), 500
    else:
        try:
            text = slot.generate_llm(raw_messages, gen, usage=usage)
        except Exception as e:
            return jsonify({"error": str(e)}), 500

    elapsed = time.perf_counter() - t0
    return jsonify({
        "model": slot.model_name,
        "response": text,
        "done": True,
        "total_duration": int(elapsed * 1e9),
        **ollama_counts(usage),
    })


def _ollama_stream_generate(slot, raw_messages, gen, t0):
    """Ollama /api/generate streaming. Protocol layer over slot.stream_tokens();
    None after 120 s of silence aborts (historical behavior, no TTFT here).
    Counts as in _ollama_stream_chat: runtime's own, chunk count on abort."""
    token_count = 0
    usage = {}
    cancel = threading.Event()  # this request's token — see stream_tokens

    try:
        for token in slot.stream_tokens(raw_messages, gen, heartbeat=120,
                                        tag="[Ollama] ", cancel=cancel, usage=usage):
            if token is None:
                break
            token_count += 1
            yield json.dumps({
                "model": slot.model_name,
                "response": token,
                "done": False,
            }) + "\n"

        elapsed = time.perf_counter() - t0
        yield json.dumps({
            "model": slot.model_name,
            "response": "",
            "done": True,
            "total_duration": int(elapsed * 1e9),
            **ollama_counts(usage, token_count),
        }) + "\n"
    finally:
        cancel.set()  # own token — see stream_tokens


# Stubs — clients expect these to exist
@ollama_app.route("/api/pull", methods=["POST"])
def ollama_pull():
    """Stub: models are installed on disk, not pulled — claim success so
    clients that pull-before-chat don't refuse to proceed."""
    return jsonify({"status": "success"})


@ollama_app.route("/api/delete", methods=["DELETE"])
def ollama_delete():
    """Stub: never delete a model directory on an API call."""
    return "", 200


@ollama_app.route("/api/copy", methods=["POST"])
def ollama_copy():
    """Stub: model management is the filesystem's job here."""
    return "", 200


@ollama_app.route("/v1/chat/completions", methods=["POST"])
def ollama_v1_chat_completions():
    """Copilot Chat 0.53+ sends actual chat via /v1/chat/completions on the
    Ollama port rather than /api/chat — delegate to the same handler."""
    return chat_completions()


# ---------------------------------------------------------------------------
# Startup
# ---------------------------------------------------------------------------

class _ExclusiveThreadedWSGIServer(ThreadedWSGIServer):
    """Exclusive on the port, and listening on IPv4 *and* IPv6."""

    def server_bind(self):
        """Bind with SO_EXCLUSIVEADDRUSE and dual-stack IPv6 — each block
        below states the failure it prevents (port splitting; the ~2s
        localhost-IPv6 tax)."""
        if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
            # Werkzeug enables SO_REUSEADDR by default. On Windows that permits
            # a later, more-specific bind to split traffic on the same port.
            self.allow_reuse_address = False
            self.socket.setsockopt(
                socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1
            )
        if self.socket.family == socket.AF_INET6 and hasattr(socket, "IPV6_V6ONLY"):
            # Serve both families from one socket. This is not a nicety: on
            # Windows getaddrinfo("localhost") returns ::1 FIRST, so against an
            # IPv4-only listener every localhost client attempts IPv6, waits for
            # the connect to fail, and only then falls back to 127.0.0.1.
            # [OBSERVED 2026-08-18] Windows 11 + Python urllib (Arc B60 box):
            # 2.05 s per request via localhost vs 0.015 s via 127.0.0.1 — a
            # fixed ~2 s tax that looks exactly like slow prefill and hides in
            # TTFT. The startup banner hands out localhost URLs (and the old
            # agent launcher did too), so the agent path paid it on every turn.
            self.socket.setsockopt(socket.IPPROTO_IPV6, socket.IPV6_V6ONLY, 0)
        super().server_bind()


def _serve_app(flask_app, port):
    """Serve one Flask app forever on the exclusive dual-stack server.

    Why not app.run(): werkzeug's default server lacks the bind semantics
    _ExclusiveThreadedWSGIServer exists for (see its server_bind).
    """
    # "::" with V6ONLY off accepts IPv4 and IPv6 alike. Fall back to IPv4-only
    # where IPv6 is disabled outright, rather than failing to start.
    try:
        server = _ExclusiveThreadedWSGIServer("::", port, flask_app)
    except OSError as e:
        print(f"  [net] IPv6 bind failed ({e}); IPv4 only — clients using "
              f"'localhost' may see a ~2s per-request delay, use 127.0.0.1",
              flush=True)
        server = _ExclusiveThreadedWSGIServer("0.0.0.0", port, flask_app)
    try:
        server.serve_forever()
    finally:
        server.server_close()


def check_port(port):
    """True if nothing is serving on the port.

    Connect-test, NOT bind-test. A bind probe lies on Windows: a specific-
    address binding (Ollama's default is 127.0.0.1:11434) and a 0.0.0.0
    wildcard bind are treated as distinct, so bind("0.0.0.0", 11434)
    SUCCEEDS while real Ollama is running — and so does Flask's own bind
    right after. The result is two servers on one port: localhost clients
    reach Ollama (most-specific binding wins), LAN clients reach NoLlama,
    and which one answers depends on the caller's route. Asking "does
    anything accept a connection on any local address?" is the question we
    actually mean.
    """
    addresses = {"127.0.0.1"}
    try:
        addresses.update(
            info[4][0]
            for info in socket.getaddrinfo(
                socket.gethostname(), port, socket.AF_INET, socket.SOCK_STREAM
            )
            if info[4][0] != "0.0.0.0"
        )
    except socket.gaierror:
        pass  # loopback still catches wildcard and loopback-only listeners

    for address in addresses:
        try:
            with socket.create_connection((address, port), timeout=0.25):
                return False  # somebody answered
        except OSError:
            continue
    return True


def _identify_ollama(port):
    """Best-effort: is the process on <port> actually Ollama? Its root
    endpoint answers the plain-text 'Ollama is running'."""
    try:
        import urllib.request
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/", timeout=1) as r:
            return b"ollama" in r.read(200).lower()
    except OSError:
        return False


def detect_devices(npu_platform=None):
    """Return {kind: {"id": ov_id, "name": full_name}} of usable devices.

    kind is the canonical category ("NPU", "GPU", "CPU"). For "GPU", "id"
    may be "GPU.0", "GPU.1", etc. when OpenVINO enumerates multiple GPUs;
    callers must pass "id" to OpenVINO, not "kind".

    Non-Intel GPUs are filtered out: OpenVINO's intel_gpu plugin enumerates
    any OpenCL-capable GPU (NVIDIA, AMD), but its kernels only run on Intel
    hardware. Selecting a non-Intel GPU produces hundreds of compile errors
    and crashes at warmup with CL_INVALID_VALUE — better not to offer it.

    For NPU, the resolved architecture ("3720", "4000", "5010", …) is added
    to the dict as ``platform`` — from ``npu_platform`` when given, else read
    from ``DEVICE_ARCHITECTURE``. This is the value NoLlama pins as the
    ``NPU_PLATFORM`` constructor kwarg in DeviceSlot.load() so the NPU
    compiler never sees AUTO_DETECT; the [OBSERVED 2026-08-27] / 2026-08-30
    strides-failure provenance that originally motivated the pin lives next
    to the kwarg in load() (the in-process isolation it first suggested
    turned out to be unproven and was dropped — driver-correlated). Detection
    itself is in-process, as on main.

    Driver strings ride along for /health's provenance block, because every
    number this project records must name the driver: NPU_DRIVER_VERSION as
    ``driver`` on the NPU, GPU_UARCH_VERSION as ``uarch`` on the GPU (the
    GPU plugin exposes no driver property [OBSERVED 2026-10-02, OpenVINO
    2026.4, 140V]; the display driver comes from _gpu_driver_version).
    """
    devices = {}
    core = ov.Core()
    for d in core.get_available_devices():
        try:
            full_name = core.get_property(d, "FULL_DEVICE_NAME")
        except Exception:
            full_name = d
        if d.startswith("GPU"):
            if "intel" not in full_name.lower():
                continue
            if "GPU" not in devices:  # first Intel GPU wins
                devices["GPU"] = {"id": d, "name": full_name}
        elif d in ("NPU", "CPU"):
            devices[d] = {"id": d, "name": full_name}
    if "NPU" in devices:
        plat = str(npu_platform) if npu_platform else None
        if not plat:
            try:
                plat = core.get_property("NPU", "DEVICE_ARCHITECTURE")
            except Exception:
                plat = None
        if plat:
            devices["NPU"]["platform"] = plat
        try:
            devices["NPU"]["driver"] = str(core.get_property("NPU", "NPU_DRIVER_VERSION"))
        except Exception:
            pass
    if "GPU" in devices:
        try:
            devices["GPU"]["uarch"] = str(core.get_property(devices["GPU"]["id"], "GPU_UARCH_VERSION"))
        except Exception:
            pass
    return devices


def _gpu_driver_version():
    """The Intel GPU driver version the OS knows, or None when unreadable.

    Why: every measurement in this repo is recorded against a driver, because
    "update your driver" is the first thing Intel says to a report, and a
    number with no driver beside it cannot answer that. The GPU plugin has no
    driver property, so this asks the OS.

    Windows: the display driver from WMI. Vendor-matched, not "Arc"-matched:
    the 285K's iGPU enumerates as the bare "Intel(R) Graphics" [OBSERVED
    2026-09-16], and vendor-matching also keeps an RX 580, an RTX 5090 and
    TeamViewer's virtual adapter out. Twin of
    scripts/idle-residency-probe.py:gpu_driver_version, kept separate on
    purpose: the probe runs standalone outside the server's venv.

    Linux: the compute-runtime package, which is what Intel means by "driver"
    there; the kernel module version says nothing about it. Debian/Ubuntu:
    `intel-opencl-icd` is the name both the distro and Intel's own release
    .deb use (the Dockerfile installs exactly that), `libze-intel-gpu1` is
    its Level Zero sibling. Fedora: `intel-compute-runtime` [INFERRED from
    the Fedora package index, not run on a Fedora box]. The answer carries
    the package name so a reader knows which stack produced it.

    In: nothing. Out: "32.0.101.8991" on Windows, "intel-opencl-icd 25.35..."
    on Linux, None on any failure, a missing package, or another OS.
    """
    import platform
    import subprocess
    system = platform.system()
    try:
        if system == "Windows":
            out = subprocess.run(
                ["powershell", "-NoProfile", "-Command",
                 "(Get-CimInstance Win32_VideoController | "
                 "Where-Object { $_.Name -match 'Intel' } | "
                 "Select-Object -First 1 -ExpandProperty DriverVersion)"],
                capture_output=True, text=True, timeout=30)
            return (out.stdout or "").strip() or None
        if system == "Linux":
            queries = [("intel-opencl-icd", ["dpkg-query", "-W", "-f=${Version}", "intel-opencl-icd"]),
                       ("libze-intel-gpu1", ["dpkg-query", "-W", "-f=${Version}", "libze-intel-gpu1"]),
                       ("intel-compute-runtime", ["rpm", "-q", "--qf", "%{VERSION}-%{RELEASE}",
                                                  "intel-compute-runtime"])]
            for pkg, cmd in queries:
                try:
                    out = subprocess.run(cmd, capture_output=True, text=True, timeout=10)
                except (OSError, subprocess.SubprocessError):
                    continue  # dpkg on Fedora, rpm on Ubuntu: not an error
                ver = (out.stdout or "").strip()
                if out.returncode == 0 and ver:
                    return f"{pkg} {ver}"
    except Exception:
        pass
    return None


def build_provenance(devices):
    """The runtime-and-driver block /health publishes, computed once at start.

    Why: three reporters in one week (#24, #32, #33) sent benchmark numbers
    that named no OpenVINO version, no driver and no server flags, and each
    needed a follow-up question before the number could go upstream. The
    server is the only party that knows all of them, so it says them, and
    benchmark.py copies the block into every results file (T-008).

    Computed once because _gpu_driver_version shells out to PowerShell
    (about a second) and the web UI polls /health.

    In: the detect_devices dict. Out: a JSON-safe dict; a value that cannot
    be read is None, never an exception, because provenance must not stop
    a server from starting.
    """
    import platform
    try:
        genai_ver = ovg.__version__
    except Exception:
        genai_ver = None
    return {
        "nollama": __version__,
        "openvino": getattr(ov, "__version__", None),
        "openvino_genai": genai_ver,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "gpu_driver": _gpu_driver_version() if "GPU" in devices else None,
        "devices": {k: {kk: vv for kk, vv in v.items() if kk != "id"}
                    for k, v in devices.items()},
        "offload_ratio": OFFLOAD_RATIO,
        "cache_size_gb": PROMPT_CACHE_GB,
        "prompt_cache": PROMPT_CACHE,
        "random_seed": RANDOM_SEED,
    }


def _keepalive_eligible(slot):
    """True when this slot's allocation decays on idle and can be kept resident.

    Why only a discrete GPU: WDDM evicts a dGPU's VRAM to host RAM after a
    short idle and copies it back on next use. An integrated GPU's "VRAM" IS
    host RAM, so there is nowhere to evict to and nothing to copy — pinging it
    would burn power for no benefit. CPU slots have no residency to lose.

    [OBSERVED 2026-09-13] Arc Pro B60, model held with no traffic: evicted
    20.34 GB -> 0 at 80s, 80s and 79s after the last request (three for
    three), each time moving ~20.1 GB into host RAM, with 21.5 GB of host
    memory still free — so it is an idle timer, not memory pressure. The same
    model on a 140V iGPU over the same window: 15.90 -> 15.82 GB (0.5% drift),
    and a generate after 300s idle took 0.1s against 0.4s for the first one.

    In: a slot. Out: bool, from OpenVINO's FULL_DEVICE_NAME suffix, which ends
    in "(iGPU)" or "(dGPU)". An unknown or missing name reads as NOT eligible
    — a needless ping is worse than a missed optimisation.
    """
    return (slot is not None
            and getattr(slot, "device_name", None) == "GPU"
            and "(dGPU)" in (getattr(slot, "device_full", "") or ""))


def _gpu_keepalive(slots, interval, check_interval=15):
    """Background thread: touch idle dGPU slots so WDDM keeps them resident.

    Why: the eviction costs a full reload of the weights across PCIe on the
    next request — ~10s TTFT on a B60 against ~0.5s warm. Agent work is the
    worst case for it, because a human reading a turn before replying crosses
    the ~80s threshold constantly, so the reload is paid on most turns rather
    than once. A single-token generate is enough to mark the allocation in
    use.

    Deliberately mirrors _idle_watchdog's shape, including the non-blocking
    lock acquire: a keepalive that could ever sit in front of a real request
    would trade a 10s reload for an unbounded stall, which is a worse bargain
    than the one it is trying to fix.

    In: the slot list, the idle seconds after which a slot is pinged (must be
    under the platform's eviction threshold — 80s measured on the B60), and
    how often to look. Out: never returns; runs as a daemon. Failures are
    swallowed per slot: a keepalive that kills the server is worse than
    eviction — with one exception, `CL_OUT_OF_RESOURCES`, which is recorded
    via _note_poisoned before being swallowed. Swallowing that one leaves the
    slot "ready" for _idle_watchdog, and unloading a poisoned slot aborts the
    process (issue #38). This thread is the likeliest place to meet it
    unattended.
    """
    while True:
        time.sleep(check_interval)
        now = time.time()
        for slot in slots:
            if not _keepalive_eligible(slot) or slot.status != "ready":
                continue
            # Against the later of a real request and our own last ping —
            # last_used alone would re-fire every check_interval once the slot
            # went idle, since a keepalive deliberately does not touch it.
            last = getattr(slot, "last_used", None)
            if last is None:
                continue
            last = max(last, getattr(slot, "_last_keepalive", 0.0))
            if now - last < interval:
                continue
            if not slot.lock.acquire(blocking=False):
                continue   # a real request owns it; that IS the keepalive
            try:
                gen = ovg.GenerationConfig()
                gen.max_new_tokens = 1
                gen.do_sample = False
                history = ovg.ChatHistory()
                history.append({"role": "user", "content": "."})
                slot.pipe.generate(history, gen)
                # NOT last_used: that field drives the idle watchdog, and
                # moving it would let a keepalive hold a model resident
                # forever against an explicit --idle-timeout.
                slot._last_keepalive = now
            except Exception as e:
                # One class is not swallowable. A keepalive generate can be
                # what poisons the OpenCL context, and this thread is the
                # likeliest place for it to happen unattended: a dGPU, every
                # 60s, with no client watching. Left "ready", the slot then
                # reaches _idle_watchdog, whose unload() aborts the process
                # (issue #38). Everything else stays swallowed as designed.
                slot._note_poisoned(e)
                if debug:
                    print(f"  [{slot.device_name}] keepalive failed: {e}", flush=True)
            finally:
                slot.lock.release()


def _idle_watchdog(slots, idle_timeout, check_interval=30):
    """Background thread: unload slots that have been idle too long.

    Why the status check is not merely an optimisation: unloading a slot
    whose OpenCL context is poisoned kills the process outright, not the
    request [OBSERVED 2026-09-12, Arc 140T, issue #38 — `Fatal Python error:
    Aborted`, current thread _idle_watchdog inside unload()]. _note_poisoned
    sets status "error" on every generate path so that such a slot never
    reaches unload() here. Do not relax this to "unload whatever is loaded".

    In: the slot list, the --idle-timeout seconds. Out: never returns; runs
    as a daemon thread. A slot serving a request is skipped, not waited for.
    """
    while True:
        time.sleep(check_interval)
        now = time.time()
        for slot in slots:
            if not slot or slot.status != "ready":
                continue
            # WhisperSlot has no last_used/unload — never idle-unloaded
            if getattr(slot, "last_used", None) is None:
                continue
            if now - slot.last_used < idle_timeout:
                continue
            # Try non-blocking lock acquire — skip if a request is in progress
            if not slot.lock.acquire(blocking=False):
                continue
            try:
                slot.unload()
            finally:
                slot.lock.release()


def _stall_watchdog(slots, limit, check_interval=15):
    """Background thread: mark slots whose streamed generation has hung.

    Why a thread and not the waiting stream itself: the client may have given
    up long before the limit, and then nobody is reading the stream
    (_check_stall has the incident).

    In: the slot list and --stall-timeout. Out: never returns; daemon thread.
    """
    while True:
        time.sleep(check_interval)
        for slot in slots:
            if slot:
                slot._check_stall(limit)


_banner_lock = threading.Lock()
_banner_printed = False


def _load_in_background(slot, model_dir, devices, port, ollama_port, banner_slots):
    """Background thread: load model + warmup on one device."""
    global _banner_printed
    try:
        slot.device_full = devices.get(slot.device_name, {}).get("name", slot.device_name)
        slot.load(model_dir)
        slot.warmup()
        _prewarm_slot(slot)
    except Exception as e:
        slot.status = "error"
        print(f"\n  [{slot.device_name}] ERROR: Failed to load model: {explain_genai_error(e, slot)}")
        if not any(s in str(e) for s in ("Could not find a model", "is truncated",
                                         "Compilation failed", "dynamic shape",
                                         "exported with OpenVINO",
                                         "Unsupported property")):
            # Device-contention hint only where it's plausible — for a
            # missing/truncated model or a compiler failure it sends people
            # chasing ghosts (#17, #20 — the latter is literally titled
            # after this hint).
            print(f"  Is another process using the {slot.device_name}?", flush=True)

    # Print banner when all slots are done — only one thread wins
    with _banner_lock:
        if _banner_printed:
            return
        all_done = all(
            s.status in ("ready", "error", "not_configured")
            for s in banner_slots
        )
        if not all_done:
            return
        _banner_printed = True

    if any(s.status == "ready" for s in banner_slots):
        lines = []
        for s in banner_slots:
            if s.status == "ready":
                suffix = (f" (NPU platform: {s.npu_platform})"
                          if s.device_name == "NPU" and getattr(s, "npu_platform", "")
                          else "")
                lines.append(f"    {s.device_name:5s}: {s.model_name} ({s.model_type.upper()}) "
                             f"-- {s.device_full}{suffix}")
        url = f"http://localhost:{port}"
        api_lines = [f"    API  : {url}  (OpenAI)"]
        if ollama_port:
            api_lines.append(f"    API  : http://localhost:{ollama_port}  (Ollama)")
        print(f"""
================================================
  NoLlama ready
{chr(10).join(lines)}
{chr(10).join(api_lines)}
================================================
""", flush=True)



# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args():
    """CLI definition — the help strings are the user documentation for every
    flag, so behavior notes live there rather than here."""
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--version", action="version",
                   version=f"NoLlama {__version__}")
    default_model = str(Path(__file__).parent / "model")
    p.add_argument("--model-dir", default=default_model,
                   help="Primary model directory (default: model/)")
    p.add_argument("--device", default="auto",
                   help="Device for primary model: NPU, GPU, CPU, or auto (default: auto)")
    p.add_argument("--npu-platform", default=None,
                   help="Override the NPU_PLATFORM plugin value (e.g. 3720 for Meteor "
                        "Lake / Arrow Lake, 4000 for Lunar Lake) instead of reading "
                        "DEVICE_ARCHITECTURE. NoLlama pins the resolved architecture so "
                        "the NPU compiler never sees AUTO_DETECT.")
    p.add_argument("--gpu-model-dir", default=None,
                   help="Secondary GPU model (enables dual mode: NPU chat + GPU vision/LLM)")
    p.add_argument("--port", type=int, default=8000,
                   help="OpenAI API port (default: 8000)")
    # Note: the CLI flag is --ollama-port (dash), read back as args.ollama_port
    # (underscore) — argparse converts dashes to underscores in attribute names
    # by design, per Python convention. Same for every --two-word flag here.
    p.add_argument("--ollama-port", type=int, default=11434,
                   help="Ollama API port (default: 11434, 0 to disable)")
    p.add_argument("--max-dim", type=int, default=768,
                   help="Max image dimension before resize (default: 768)")
    p.add_argument("--embed-model-dir", default=None,
                   help="Text-embedding model dir (OpenVINO IR). Serves /v1/embeddings "
                        "and Ollama's /api/embed, so one base URL answers chat and RAG.")
    p.add_argument("--embed-device", default="CPU",
                   help="Device for the embedding model (default: CPU). It is small and "
                        "runs beside a loaded LLM; GPU is faster but shares the budget.")
    p.add_argument("--embed-name", default=None,
                   help="Name to advertise the embedding model under (default: its "
                        "directory name). Set this when a client has the name hard-coded "
                        "-- e.g. --embed-name nomic-embed-text:v1.5.")
    p.add_argument("--embed-max-length", type=int, default=0,
                   help="Truncate embedding inputs to this many tokens (default: 0, no "
                        "truncation). Bounds the worst case: attention is quadratic, so "
                        "one pathological chunk can hold the embed lock for tens of seconds.")
    p.add_argument("--embed-batch-size", type=int, default=16,
                   help="Texts per pipeline call (default: 16, 0 = no limit). A RAG"
                        " client sends its whole corpus in one request; slicing it is"
                        " faster AND far lighter (375 chunks: 431s and 18.5 GB in one"
                        " call, 224s and ~5 GB at 16). Raising it does not help"
                        " throughput and adds query latency during indexing.")
    p.add_argument("--embed-threads", type=int, default=0,
                   help="INFERENCE_NUM_THREADS for the embedding model (0 = OpenVINO's "
                        "default, which uses the P-cores only). Measured best at 12 on a "
                        "16-core Core Ultra 9 285H: +32%% throughput, 4 cores left free.")
    p.add_argument("--whisper-dir", default=None,
                   help="Whisper model directory for speech-to-text (enables /v1/audio/transcriptions)")
    p.add_argument("--whisper-device", default="CPU",
                   help="Device for Whisper: CPU, GPU or NPU (default: CPU). NPU "
                        "runs base and small; medium runs on NPU 3 (Arrow/Meteor "
                        "Lake) but crashes NPU 4 (Lunar Lake) (docs/MODELS.md)")
    p.add_argument("--whisper-min-spread", type=float, default=WHISPER_MIN_SPREAD_DB,
                   metavar="DB",
                   help="Skip Whisper on clips whose loud-to-quiet level spread is "
                        "under DB: silence and steady noise, which Whisper turns "
                        "into invented text (default: %(default)g, 0 disables)")
    p.add_argument("--idle-timeout", type=int, default=None,
                   help="Change idle-unload timeout in seconds "
                        "(default: 1800 = 30 min). Use 0 to disable unloading "
                        "(recommended for agent use; also auto-enables --prewarm). "
                        "--prewarm implies 0; an explicit nonzero timeout "
                        "combined with --prewarm is refused at startup.")
    p.add_argument("--stall-timeout", type=int, default=STALL_TIMEOUT, metavar="SEC",
                   help="Seconds a streamed generation may go without a single token "
                        "before the slot is reported as hung in /health and waiting "
                        "clients get an error (default: %(default)s; 0 disables). "
                        "Must be longer than your longest prefill.")
    p.add_argument("--gpu-keepalive", type=int, default=GPU_KEEPALIVE_SEC, metavar="SEC",
                   help="Seconds of idle after which a DISCRETE GPU slot gets a "
                        f"1-token ping to stay resident (default: {GPU_KEEPALIVE_SEC}; "
                        "0 disables). Windows evicts a dGPU's VRAM to host RAM after "
                        "~80s idle and copies it back on the next request (~10s TTFT "
                        "on an Arc Pro B60 against ~0.5s warm). Integrated GPUs do not "
                        "evict — their VRAM is host RAM — so this never arms on one.")
    p.add_argument("--log-file", default=None, metavar="PATH",
                   help="Also append the console output to this file (timings, "
                        "warnings, tracebacks). For runs whose window you do not "
                        "own — a scheduled task, an SSH session, a launcher — and "
                        "for keeping a benchmark's log beside its numbers.")
    p.add_argument("--debug", action="store_true",
                   help="Log every inbound API request (method, path, User-Agent, body), and the "
                        "raw model output of every tool turn before it is parsed")
    p.add_argument("--vscode-compat", action="store_true",
                   help=f"Report an Ollama-shaped version ({VSCODE_OLLAMA_VERSION}) on "
                        f"/api/version so VS Code's Ollama client accepts the server. "
                        f"Its check rejects anything non-numeric, so our own dated "
                        f"version will not pass it")
    p.add_argument("--vscode-ollama-version", default=VSCODE_OLLAMA_VERSION,
                   metavar="X.Y.Z",
                   help=f"Version to report under --vscode-compat (default "
                        f"{VSCODE_OLLAMA_VERSION}). Raise it if VS Code starts "
                        f"demanding a newer Ollama")
    p.add_argument("--no-prompt-cache", action="store_true",
                   help="Disable prefix (KV) caching on GPU/CPU LLM slots. Caching is "
                        "ON by default — it prefills a repeated prompt prefix (e.g. an "
                        "agent's fixed system prompt) once instead of every turn.")
    p.add_argument("--ignore-ir-version", action="store_true",
                   help="Load a model whose IR was exported by a newer OpenVINO than "
                        "the installed runtime. Refused by default: a newer IR takes "
                        "an older runtime down in native code with no error message. "
                        "The fix is 'pip install -U openvino openvino-genai "
                        "openvino-tokenizers'; this flag is for proving a case where "
                        "it loads anyway.")
    p.add_argument("--gpu-large-alloc", action="store_true",
                   help="Let one GPU buffer exceed the device per-allocation cap. "
                        "Needed only when a request dies with 'Exceeded max size "
                        "of memory object allocation' — a long prompt on a VLM whose "
                        "export cannot use prefix caching. Costs load time, so it is "
                        "off by default; weight-sized overruns are detected "
                        "automatically and need no flag.")
    p.add_argument("--cache-size-gb", type=int, default=None,
                   help=f"KV-cache pool size in GB when prefix caching is on. "
                        f"Default: auto — sized per device from its memory "
                        f"budget and the model's KV geometry (a third of what "
                        f"weights leave free, floor {AUTO_KV_MIN_GB} GB, cap "
                        f"~{AUTO_KV_TOKENS // 1024}k tokens). Pass a number "
                        f"to pin it.")
    p.add_argument("--random-seed", action="store_true",
                   help="A request that samples (temperature > 0) and sends no seed "
                        "gets a fresh random seed. Default off: the runtime then seeds "
                        "with 0, so the same request returns the same text. For "
                        "clients that cannot vary `seed` per request.")
    p.add_argument("--prewarm", default=None, metavar="FILE",
                   help="Prefill a saved agent prompt at startup so the first turn is a "
                        "cache hit (no cold-prefill stall). The file auto-populates from the "
                        "first big prompt served, so: run once, then restart with --prewarm. "
                        "Auto-enabled (as prewarm-<port>.json) when --idle-timeout is 0. "
                        "Implies --idle-timeout 0 (idle unload would discard the cache).")
    p.add_argument("--no-prewarm", action="store_true",
                   help="Disable the automatic prewarm that --idle-timeout 0 turns on.")
    p.add_argument("--think-in-content", action="store_true",
                   help="Legacy wire shape: keep <think>...</think> inside the assistant "
                        "content. By default reasoning streams as delta.reasoning_content "
                        "(what OpenAI-compatible agent clients render as live thinking) "
                        "and the answer as delta.content; the Ollama API is unaffected.")
    p.add_argument("--tool-template", choices=("ours", "native"), default="ours",
                   help="How tool turns are rendered on GPU/CPU LLM slots (OpenAI endpoint). "
                        "'ours' (default) speaks Qwen3-Coder XML to every model; 'native' "
                        "renders the model's own chat template with tools, its own call "
                        "syntax and the tool role. Experimental (T-036).")
    p.add_argument("--offload-ratio", type=int, default=0, metavar="PCT",
                   help="Stream PCT%% of MoE expert weights from disk instead of "
                        "keeping them GPU-resident (OpenVINO 2026.3+ disk offload). "
                        "Lets 30B-class MoE models run on 16 GB-class GPUs at the "
                        "cost of decode speed. Requires an XMX-capable Intel GPU "
                        "(Arc, Lunar Lake) — silently does nothing without one. "
                        "GPU slots only; 1-99.")
    p.add_argument("--scan", nargs="*", default=None, metavar="DIR",
                   help="Report what each model directory actually contains "
                        "(name, precision, architecture, integrity) and exit. "
                        "Searches the NoLlama directory and ~/models by "
                        "default; pass directories to search those instead.")
    return p.parse_args()


def main():
    """Startup sequence: flag policy, port checks, device detection, slot
    construction, background loads, then Flask on the main thread.
    docs/slot-lifecycle.mmd maps this; numbered comments below mark the steps.
    """
    global primary, secondary, whisper_slot, embed_slot, max_dim, debug, vscode_compat
    global PREWARM_SLOT
    global PROMPT_CACHE, PROMPT_CACHE_GB, PREWARM_FILE, OFFLOAD_RATIO, THINK_IN_CONTENT
    global GPU_LARGE_ALLOC, TOOL_TEMPLATE, IGNORE_IR_VERSION, PROVENANCE, RANDOM_SEED
    global VSCODE_OLLAMA_VERSION, WHISPER_MIN_SPREAD_DB

    args = parse_args()
    # Before anything prints: a log that starts after the device banner is
    # missing the half a bug report usually needs.
    if args.log_file:
        _start_log_file(args.log_file)

    # --scan is a report, not a server: no ports, no devices, no model load.
    if args.scan is not None:
        print(flush=True)
        scan_models(args.scan)
        return

    model_dir = os.path.expanduser(args.model_dir)
    max_dim = args.max_dim
    debug = args.debug
    vscode_compat = args.vscode_compat
    VSCODE_OLLAMA_VERSION = args.vscode_ollama_version
    PROMPT_CACHE = not args.no_prompt_cache
    PROMPT_CACHE_GB = args.cache_size_gb
    RANDOM_SEED = args.random_seed
    if RANDOM_SEED:
        print("  sampling: a fresh seed per request when none is sent (--random-seed)",
              flush=True)
    THINK_IN_CONTENT = args.think_in_content
    TOOL_TEMPLATE = args.tool_template
    if TOOL_TEMPLATE != "ours":
        print(f"  tool turns: {TOOL_TEMPLATE} chat template (--tool-template)", flush=True)
    GPU_LARGE_ALLOC = args.gpu_large_alloc
    IGNORE_IR_VERSION = args.ignore_ir_version
    WHISPER_MIN_SPREAD_DB = args.whisper_min_spread
    OFFLOAD_RATIO = max(0, min(99, args.offload_ratio))
    if OFFLOAD_RATIO:
        # Offload is a silent no-op without XMX — say so up front instead of
        # letting the user believe their model got smaller (see TODONT.md).
        try:
            caps = ov.Core().get_property("GPU", "OPTIMIZATION_CAPABILITIES")
            if "GPU_HW_MATMUL" not in caps:
                print("WARNING: --offload-ratio set, but this GPU has no XMX "
                      "(OPTIMIZATION_CAPABILITIES lacks GPU_HW_MATMUL). MoE disk "
                      "offload will silently do nothing — the model must fit in "
                      "GPU memory.", flush=True)
        except Exception:
            pass
    # --prewarm exists to keep a warmed cache alive; idle unload exists to
    # throw loaded state away. The first unload would silently discard the
    # cache and nothing rebuilds it until restart — so an explicit request
    # for both is refused rather than warned about, and --prewarm alone
    # implies --idle-timeout 0 (the bare default stays 1800).
    if args.idle_timeout is None:
        if args.prewarm:
            print("  --prewarm implies --idle-timeout 0 (idle unload would "
                  "discard the warmed cache)", flush=True)
            args.idle_timeout = 0
        else:
            args.idle_timeout = 1800
    elif args.prewarm and args.idle_timeout > 0:
        print("ERROR: --prewarm with a nonzero --idle-timeout: the first idle "
              "unload discards the warmed cache and nothing rebuilds it until "
              "restart. Drop --idle-timeout (--prewarm already implies 0), or "
              "drop --prewarm.")
        sys.exit(1)

    if args.prewarm:
        PREWARM_FILE = os.path.expanduser(args.prewarm)
    elif args.idle_timeout == 0 and not args.no_prewarm and PROMPT_CACHE:
        # Agent/server mode (--idle-timeout 0 keeps models loaded forever) is
        # exactly where prewarm pays off — and the idle unload that would
        # throw the warmed cache away can't happen, so turn it on. Port-scoped
        # filename so two instances on one install don't overwrite each other.
        PREWARM_FILE = os.path.join(SCRIPT_DIR, f"prewarm-{args.port}.json")
    else:
        PREWARM_FILE = None

    # Quiet Flask/Werkzeug startup noise: kills the "Serving Flask app" /
    # "Debug mode: off" / "Running on http://..." / "Press CTRL+C to quit"
    # block (printed twice — once per Flask app), the dev-server warning,
    # and per-request access logs that would otherwise flood the console
    # in normal use. nollama.py has its own app-level request logging.
    import logging
    import flask.cli
    logging.getLogger("werkzeug").setLevel(logging.ERROR)
    flask.cli.show_server_banner = lambda *a, **k: None

    print(flush=True)

    # 1. Check ports
    if not check_port(args.port):
        print(f"ERROR: Port {args.port} is already in use.")
        print(f"Use --port <number> to pick another port.")
        sys.exit(1)
    if args.ollama_port and not check_port(args.ollama_port):
        who = ("real Ollama is running there"
               if _identify_ollama(args.ollama_port)
               else "another process is using it")
        print(f"WARNING: Ollama port {args.ollama_port} is taken — {who}. "
              f"NoLlama's Ollama emulation disabled.")
        args.ollama_port = 0

    # 2. Detect devices
    devices = detect_devices(npu_platform=args.npu_platform)
    PROVENANCE = build_provenance(devices)
    print("  Devices:", flush=True)
    for kind, info in devices.items():
        suffix = f" [{info['id']}]" if info['id'] != kind else ""
        drv = info.get("driver") or (PROVENANCE["gpu_driver"] if kind == "GPU" else None)
        print(f"    {kind}{suffix}: {info['name']}" + (f"  driver {drv}" if drv else ""))
    print(f"  OpenVINO {PROVENANCE['openvino']}, genai {PROVENANCE['openvino_genai']}, "
          f"{PROVENANCE['platform']}", flush=True)
    print()

    def _id_of(kind):
        return devices.get(kind, {}).get("id", kind)

    # 3. Resolve primary device
    device = args.device.upper()
    if device == "AUTO":
        if args.gpu_model_dir:
            # Dual mode: primary goes on NPU (or CPU if no NPU)
            device = "NPU" if "NPU" in devices else "CPU"
        elif "NPU" in devices:
            device = "NPU"
        elif "GPU" in devices:
            device = "GPU"
        else:
            device = "CPU"

    if device not in devices and device != "CPU":
        print(f"ERROR: Device {device} not available. Found: {list(devices.keys())}")
        sys.exit(1)

    # 4. Verify model directories
    # An embeddings-only instance is a legitimate topology: the two-server
    # recipe in docs/AGENTS.md already splits work across processes, and an
    # embedder that outlives a restart of the chat model is the point. So
    # --embed-model-dir with no chat model is allowed, and the *absence* of a
    # usable --model-dir is the signal — no extra flag to discover.
    embed_only = bool(args.embed_model_dir) and not os.path.isdir(model_dir)
    if not embed_only and not os.path.isdir(model_dir):
        print(f"ERROR: Model directory not found: {model_dir}")
        sys.exit(1)
    if args.gpu_model_dir and not os.path.isdir(args.gpu_model_dir):
        print(f"ERROR: GPU model directory not found: {args.gpu_model_dir}")
        sys.exit(1)
    if args.whisper_dir and not os.path.isdir(args.whisper_dir):
        print(f"ERROR: Whisper model directory not found: {args.whisper_dir}")
        sys.exit(1)
    if args.embed_model_dir and not os.path.isdir(os.path.expanduser(args.embed_model_dir)):
        print(f"ERROR: Embedding model directory not found: {args.embed_model_dir}")
        sys.exit(1)

    # 5. Create device slots
    npu_plat = devices.get("NPU", {}).get("platform", "")
    if embed_only:
        primary = None
        all_slots = []
    else:
        primary = DeviceSlot(device, _id_of(device), npu_platform=npu_plat)
        all_slots = [primary]

    if args.gpu_model_dir:
        if "GPU" not in devices:
            print("WARNING: --gpu-model-dir given but no GPU detected. Ignoring.")
        else:
            secondary = DeviceSlot("GPU", _id_of("GPU"), npu_platform=npu_plat)
            all_slots.append(secondary)

    # Resolve the prewarm target now, from the topology, while nothing has
    # loaded yet — see _prewarm_slot for why this cannot be asked of
    # _route_request at load time. Plain text goes to the GPU slot when that
    # slot holds an LLM (the dual-mode agent shape: big coder on GPU, small
    # side-request model on NPU/CPU), and to the primary otherwise — a GPU VLM
    # takes images only, so text stays on the primary. is_vlm reads the
    # directory, so it needs no loaded pipeline.
    PREWARM_SLOT = primary
    if secondary is not None and not is_vlm(args.gpu_model_dir):
        PREWARM_SLOT = secondary

    if args.embed_model_dir:
        embed_device = args.embed_device.upper()
        if embed_device not in devices and embed_device != "CPU":
            print(f"WARNING: Embedding device {embed_device} not available, falling back to CPU.")
            embed_device = "CPU"
        embed_slot = EmbedSlot(embed_device, _id_of(embed_device),
                               alias=args.embed_name,
                               threads=args.embed_threads,
                               max_length=args.embed_max_length,
                               batch_size=args.embed_batch_size)
        all_slots.append(embed_slot)

    if args.whisper_dir:
        whisper_device = args.whisper_device.upper()
        if whisper_device not in devices and whisper_device != "CPU":
            print(f"WARNING: Whisper device {whisper_device} not available, falling back to CPU.")
            whisper_device = "CPU"
        whisper_slot = WhisperSlot(whisper_device, _id_of(whisper_device))
        all_slots.append(whisper_slot)

    # 6. Start Flask, load models in background
    ports_msg = f"port {args.port}"
    if args.ollama_port:
        ports_msg += f" + Ollama on {args.ollama_port}"
    print(f"  NoLlama {__version__} starting on {ports_msg}...", flush=True)
    # The same port serves both — people wiring up an agent read the API
    # lines, people who just installed need to be told the chat UI exists.
    print(f"  Web UI (chat):  http://localhost:{args.port}/", flush=True)
    print(f"  OpenAI API:     http://localhost:{args.port}/v1", flush=True)
    if args.ollama_port:
        print(f"  Ollama API:     http://localhost:{args.ollama_port}", flush=True)
    else:
        # Off for one of two reasons: --ollama-port 0, or the port was busy
        # (real Ollama running — the earlier WARNING says so). Print the state
        # either way: an omitted line is not information.
        print("  Ollama API:     disabled", flush=True)

    threads = []
    if primary:
        t = threading.Thread(
            target=_load_in_background,
            args=(primary, model_dir, devices, args.port, args.ollama_port, all_slots),
            daemon=True,
        )
        threads.append(t)

    if secondary:
        t2 = threading.Thread(
            target=_load_in_background,
            args=(secondary, args.gpu_model_dir, devices, args.port,
                  args.ollama_port, all_slots),
            daemon=True,
        )
        threads.append(t2)

    if embed_slot:
        te = threading.Thread(
            target=_load_in_background,
            args=(embed_slot, os.path.expanduser(args.embed_model_dir), devices,
                  args.port, args.ollama_port, all_slots),
            daemon=True,
        )
        threads.append(te)

    if whisper_slot:
        tw = threading.Thread(
            target=_load_in_background,
            args=(whisper_slot, args.whisper_dir, devices, args.port,
                  args.ollama_port, all_slots),
            daemon=True,
        )
        threads.append(tw)

    for t in threads:
        t.start()

    # Idle watchdog — unload models after inactivity. (PREWARM_FILE can't be
    # set here: --prewarm implies idle-timeout 0 and refuses an explicit
    # nonzero one, and the auto-prewarm only arms at idle-timeout 0.)
    # Keepalive for discrete GPUs only. Started even at --idle-timeout 0: the
    # two do opposite jobs (one unloads a stale model, the other stops the
    # PLATFORM evicting a live one), and agent setups run with idle-timeout 0,
    # which is exactly where the eviction hurts most.
    # Gate on the DEVICES dict, not the slots: slot.device_full is filled in by
    # _load_in_background, which is still starting up here, so asking the slots
    # would read empty and silently never arm. The thread itself re-checks per
    # slot on each pass, by which time the loaders have set it.
    if args.gpu_keepalive > 0 and "(dGPU)" in (devices.get("GPU", {}).get("name") or ""):
        print(f"  Discrete GPU keepalive: ping after {args.gpu_keepalive}s idle "
              f"(Windows evicts dGPU VRAM at ~80s)", flush=True)
        threading.Thread(target=_gpu_keepalive,
                         args=(all_slots, args.gpu_keepalive),
                         daemon=True).start()

    if args.stall_timeout > 0:
        threading.Thread(target=_stall_watchdog,
                         args=([primary, secondary], args.stall_timeout),
                         daemon=True).start()

    if args.idle_timeout > 0:
        print(f"  Idle unload after {args.idle_timeout}s of inactivity", flush=True)
        watchdog = threading.Thread(
            target=_idle_watchdog,
            args=(all_slots, args.idle_timeout),
            daemon=True,
        )
        watchdog.start()
    elif PREWARM_FILE and not args.prewarm:
        print(f"  Prewarm auto-enabled (--idle-timeout 0): "
              f"{os.path.basename(PREWARM_FILE)} (--no-prewarm to disable)",
              flush=True)

    # Suppress Flask's default "Serving Flask app" banner — we have our own
    import logging
    log = logging.getLogger("werkzeug")
    log.setLevel(logging.WARNING)

    # Start Ollama API on separate port in background thread
    if args.ollama_port:
        print(f"  Ollama API on port {args.ollama_port}", flush=True)
        def _run_ollama():
            try:
                _serve_app(ollama_app, args.ollama_port)
            except SystemExit:
                print(f"  WARNING: Ollama API failed to claim port "
                      f"{args.ollama_port}. NoLlama's Ollama emulation disabled.",
                      flush=True)
            except Exception as e:
                print(f"  WARNING: Ollama API failed to start: {e}", flush=True)
        ollama_thread = threading.Thread(target=_run_ollama, daemon=True)
        ollama_thread.start()

    # OpenAI API on main thread
    print(f"  OpenAI API on port {args.port}", flush=True)
    _serve_app(app, args.port)


if __name__ == "__main__":
    main()
