"""Damaged tool calls from the nl16 bench rounds, runaway markup, hung generations.

Each case was seen with Muse Glimmer on the B60, 2026-12-10 to 2026-12-12:
a call whose argument contains tool-call markup was cut at the inner
</parameter>; a bare call that never closed came through as the final
answer; one good call was followed by 2000 rounds of closing tags; and a
generation hung in native code while the heartbeat kept clients waiting.

Runs without a model.

    venv\\Scripts\\python tests\\test_tool_call_damage.py
"""
import json
import os
import sys
import threading
import time
from types import SimpleNamespace

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import nollama  # noqa: E402
from nollama import DeviceSlot, _junk_tail, _sse_tool_stream, parse_tool_calls  # noqa: E402
from test_stream_tools import FakeSlot, collect, joined  # noqa: E402


def _tool(name, props, required):
    return {"type": "function", "function": {"name": name, "parameters": {
        "type": "object", "properties": {p: {"type": "string"} for p in props},
        "required": required}}}


TOOLS = [_tool("bash", ["command"], ["command"]),
         _tool("write", ["filePath", "content"], ["filePath", "content"])]


def _p(name, value):
    return f"<parameter={name}>\n{value}\n</parameter>\n"


def _fn(name, *params):
    return f"<function={name}>\n{''.join(params)}</function>"


def _wrap(fn):
    return f"<tool_call>\n{fn}\n</tool_call>"


INNER = _wrap(_fn("get_weather", _p("city", "Oslo")))
JUNK = "</function>\n</code></parameter>\n" * 2000  # nl16c raw-client step 20, verbatim unit


def _parse(text):
    content, calls = parse_tool_calls(text, TOOLS)
    return content, [(c["function"]["name"], json.loads(c["function"]["arguments"])) for c in calls]


# --- where a parameter ends ---------------------------------------------------

def test_markup_inside_an_argument_is_kept_whole():
    source = f'CALL = """{INNER}"""\nprint(CALL)'
    for wrap in (_wrap, str):
        content, calls = _parse(wrap(_fn("write", _p("filePath", "t.py"), _p("content", source))))
        assert calls == [("write", {"filePath": "t.py", "content": source})], calls
        assert content == "", content


def test_two_calls_with_markup_inside_the_first():
    source = f"x = '{INNER}'"
    text = _wrap(_fn("write", _p("filePath", "a"), _p("content", source))) + "\n" + \
        _wrap(_fn("bash", _p("command", "ls")))
    _, calls = _parse(text)
    assert calls == [("write", {"filePath": "a", "content": source}), ("bash", {"command": "ls"})]


def test_argument_naming_only_one_of_the_tags():
    for command in ("grep -n '<parameter=city>' nollama.py",
                    "grep -n '</parameter>' nollama.py",
                    "grep -n '</function>' nollama.py",
                    "grep -n '<tool_call>' nollama.py"):
        text = _wrap(_fn("bash", _p("command", command)))
        assert _parse(text + "\n" + text)[1] == [("bash", {"command": command})] * 2, command


def test_unclosed_parameter_does_not_swallow_the_next_call():
    text = ("<tool_call>\n<function=bash>\n<parameter=command>\nls\n</function>\n</tool_call>\n"
            + _wrap(_fn("bash", _p("command", "pwd"))))
    assert _parse(text)[1][-1] == ("bash", {"command": "pwd"})


# --- calls with no closing tag --------------------------------------------------

def test_unclosed_finished_call_is_taken():
    for text in ("<function=bash>\n" + _p("command", "python3 - << 'PY'\nprint(1)\nPY"),
                 "<tool_call>\n<function=bash>\n" + _p("command", "python3 - << 'PY'\nprint(1)\nPY"),
                 "<function=bash>\n" + _p("command", "python3 - << 'PY'\nprint(1)\nPY") + "</func"):
        content, calls = _parse("Running it.\n" + text)
        assert calls == [("bash", {"command": "python3 - << 'PY'\nprint(1)\nPY"})], text
        assert content == "Running it.", content


def test_call_cut_mid_way_stays_text():
    for text in ("<function=bash>\n<parameter=command>\nrm -rf buil",
                 "<function=write>\n" + _p("filePath", "a.py"),                       # required missing
                 "<function=write>\n" + _p("filePath", "a.py") + "<parameter=content>\nhalf",
                 "<function=nosuch>\n" + _p("command", "ls"),                          # not declared
                 "<function=bash>\n" + _p("command", "ls") + "is how you would write it"):
        assert _parse(text)[1] == [], text


# --- runaway closing tags ---------------------------------------------------------

def test_junk_is_spotted_and_the_call_before_it_survives():
    for call in (_fn("bash", _p("command", "ls")), _wrap(_fn("bash", _p("command", "ls")))):
        for junk in (JUNK, "<tool_call>\n\n" + JUNK):
            text = call + "\n" + junk[:3000]
            at = _junk_tail(text)
            assert at is not None
            content, calls = _parse(text[:at])
            assert calls == [("bash", {"command": "ls"})], (calls, text[:at])
            assert content == "", content


def test_ordinary_closing_tags_are_not_junk():
    html = "<div>" * 80 + "x" + "</div>" * 80
    assert _junk_tail(_wrap(_fn("write", _p("filePath", "a"), _p("content", html)))) is None
    assert _junk_tail("\n".join([_wrap(_fn("bash", _p("command", "ls")))] * 40)) is None


def _stream(text, chunk=7, cap=None, counts=None):
    slot = FakeSlot([text[i:i + chunk] for i in range(0, len(text), chunk)], counts=counts)
    deltas, finish = collect(_sse_tool_stream(
        slot, [], SimpleNamespace(max_new_tokens=cap), TOOLS, "id", 0, time.perf_counter()))
    calls = [c["function"]["name"] for d in deltas for c in d.get("tool_calls") or []]
    return slot, joined(deltas, "content"), calls, finish


def test_stream_stops_junk_and_keeps_the_call():
    _, content, calls, finish = _stream(_wrap(_fn("bash", _p("command", "ls"))) + "\n" + JUNK)
    assert (content, calls, finish) == ("", ["bash"], "tool_calls")


def test_stream_stops_junk_early():
    cancelled_at = []
    text = "<tool_call>\n\n" + JUNK

    class Watching(FakeSlot):
        def stream_tokens(self, *a, cancel=None, **k):
            for i, t in enumerate(super().stream_tokens(*a, cancel=cancel, **k)):
                yield t
                if cancel.is_set() and not cancelled_at:
                    cancelled_at.append(i)
    list(_sse_tool_stream(Watching([text[i:i + 7] for i in range(0, len(text), 7)]), [],
                          SimpleNamespace(max_new_tokens=None), TOOLS, "id", 0, time.perf_counter()))
    assert cancelled_at and cancelled_at[0] * 7 < 3000, cancelled_at


def test_stream_of_only_junk_ends_as_length_with_no_text():
    _, content, calls, finish = _stream("<tool_call>\n\n" + JUNK)
    assert (content, calls, finish) == ("", [], "length")


def test_stream_reports_length_when_the_cap_cut_a_turn_with_a_call():
    call = _wrap(_fn("bash", _p("command", "ls")))
    assert _stream(call, cap=64, counts=(10, 64))[2:] == (["bash"], "length")
    assert _stream(call, cap=64, counts=(10, 20))[2:] == (["bash"], "tool_calls")


# --- hung generation ----------------------------------------------------------------

class HungPipe:
    """generate() blocks like a native hang until `release`, then sends one token."""

    def __init__(self):
        self.release, self.entered = threading.Event(), threading.Event()

    def generate(self, *a, streamer=None, **k):
        self.entered.set()
        self.release.wait(timeout=20)
        (streamer or a[2])("hi")


def _slot(pipe):
    slot = DeviceSlot("GPU")
    slot.pipe, slot.model_name, slot.status = pipe, "fake", "ready"
    return slot


def _hung(vlm):
    """Start a request that hangs and one queued behind it, then run one stall check."""
    pipe = HungPipe()
    slot = _slot(pipe)
    out = {}

    def run(key):
        gen = SimpleNamespace(repetition_penalty=1.0)
        seam = (slot.stream_vlm_tokens("p", [], gen, heartbeat=0.05) if vlm else
                slot.stream_tokens([{"role": "user", "content": "x"}], gen, heartbeat=0.05))
        out[key] = [t for t in seam if t is not None]
    threads = [threading.Thread(target=run, args=(k,), daemon=True) for k in ("hung", "queued")]
    threads[0].start()
    assert pipe.entered.wait(5)
    threads[1].start()
    return pipe, slot, out, threads


def test_hung_generation_ends_every_waiting_stream_and_marks_the_slot():
    for vlm in (False, True):
        pipe, slot, out, threads = _hung(vlm)
        assert slot._check_stall(60) is False and slot.status == "ready"
        time.sleep(0.2)
        assert slot._check_stall(0.1) is True
        for t in threads:
            t.join(5)
            assert not t.is_alive(), "a stream kept waiting on a hung slot"
        assert out == {"hung": [], "queued": []}
        assert slot.status == "error" and "hung" in slot.info["reason"]
        assert "hung" in str(slot._stream_error)
        # It was only slow after all: the slot goes back in service.
        pipe.release.set()
        for _ in range(100):
            if slot.status == "ready":
                break
            time.sleep(0.05)
        assert slot.status == "ready" and slot.info["reason"] is None and not slot.stalled


def test_idle_slot_never_stalls():
    slot = _slot(HungPipe())
    assert slot._check_stall(0) is False and slot.status == "ready"


if __name__ == "__main__":
    for s in (sys.stdout, sys.stderr):
        s.reconfigure(encoding="utf-8", errors="replace")
    fails = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn(); print("ok  ", name)
            except Exception as e:
                fails += 1; print("FAIL", name, type(e).__name__, str(e)[:600])
    raise SystemExit(1 if fails else 0)
