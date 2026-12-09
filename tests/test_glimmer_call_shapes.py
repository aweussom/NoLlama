"""Muse Glimmer's tool calls survive the shapes it really writes on the server's backend.

Mapped 2026-12-09 from four agent-probe runs under --debug
(scripts/tool-call-shapes.py). 64 of 71 tool turns parsed. The misses were
all ours, not the model's: replayed through bare VLMPipeline on the same CB
backend, the raw streamed chunks named the function in the channel header
and our filter dropped it.

- name only in the header: 'assistant to=read<parameter=filePath>...</function>
  </tool_call>'. The header was dropped, the call had no name, and both
  'fix' failures of a run came from it.
- a stray '>' after the header: 'assistant to=read>\\n<function=read>...'. The
  header was not recognised, so the calls stayed inside <think>.
- the tool's name as its own tag: '<tool_call>\\n<bash>\\n<parameter=command>...'.

The first two read the real chunk stream from
tests/fixtures/glimmer-cb-chunks-2026-12-09.json, cut where the streamer
cut it, so a change to how the filter holds a header across chunks is
tested on real boundaries. The fixture also keeps what the filter made of
them before this fix.

    venv\\Scripts\\python tests\\test_glimmer_call_shapes.py
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import nollama  # noqa: E402

FIX = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fixtures",
                   "glimmer-cb-chunks-2026-12-09.json")
CASES = json.load(open(FIX, encoding="utf-8"))["cases"]


def _filter(chunks):
    f = nollama._AtemPlainFilter()
    return "".join(f.feed(c) for c in chunks) + f.close()


def _answer(text):
    """The part after </think>, as the think splitter would hand it to the parser."""
    return text.split("</think>", 1)[1] if "</think>" in text else text


def _calls(case):
    text = _filter(case["chunks"])
    _, calls = nollama.parse_tool_calls(_answer(text), case["tools"])
    return text, [(c["function"]["name"], json.loads(c["function"]["arguments"])) for c in calls]


def test_fixture_still_shows_the_old_loss():
    # Guard on the fixture itself: before the fix these parsed to nothing.
    for case in CASES.values():
        _, calls = nollama.parse_tool_calls(_answer(case["server_filtered"]), case["tools"])
        assert calls == [], calls


def test_name_only_in_header_becomes_two_read_calls():
    text, calls = _calls(CASES["name_only_in_header"])
    assert [n for n, _ in calls] == ["read", "read"], (calls, text[-500:])
    assert calls[0][1]["filePath"].endswith("calc.py")
    assert calls[1][1]["filePath"].endswith("test_calc.py")


def test_stray_gt_header_closes_think_and_calls_leave_it():
    text, calls = _calls(CASES["stray_gt_after_header"])
    think = text.split("</think>", 1)[0]
    assert "<tool_call>" not in think and "<function=" not in think, think[-300:]
    assert [n for n, _ in calls] == ["read", "read"], calls


def test_every_cut_point_gives_the_same_result():
    # The streamer's chunking is one of many: re-cut the joined text at
    # every offset and the filter must say the same thing.
    case = CASES["name_only_in_header"]
    whole = "".join(case["chunks"])
    want = _filter([whole])
    start = whole.find("assistant to=read")
    for cut in range(max(0, start - 3), start + 40):
        assert _filter([whole[:cut], whole[cut:]]) == want, cut


def test_header_before_tool_call_still_dropped_not_doubled():
    # The common shape must not gain a second opener.
    text = ("to=selfplan.assistant to=glob<tool_call>\n<function=glob>\n"
            "<parameter=pattern>*.py</parameter>\n</function>\n</tool_call>")
    out = _filter([text])
    assert out.count("<tool_call>") == 1 and out.count("<function=glob>") == 1, out


def test_header_straight_from_the_start_keeps_its_name():
    # No reasoning first: the stream opens on the tool channel itself.
    out = _filter(["to=read<param", "eter=filePath>a.py</parameter>\n</function>\n</tool_call>"])
    _, calls = nollama.parse_tool_calls(out, CASES["name_only_in_header"]["tools"])
    assert [c["function"]["name"] for c in calls] == ["read"], out


def test_recipient_in_prose_stays_prose():
    out = _filter(["to=selfI will send it to the assistant to=read later, not now."])
    assert "<tool_call>" not in out and "assistant to=read" in out, out


def test_bare_tool_tag_is_that_tool():
    tools = CASES["name_only_in_header"]["tools"]
    text = "<tool_call>\n<bash>\n<parameter=command>\ncat calc.py\n</parameter>\n</function>\n</tool_call>"
    _, calls = nollama.parse_tool_calls(text, tools)
    assert [c["function"]["name"] for c in calls] == ["bash"], calls
    assert json.loads(calls[0]["function"]["arguments"])["command"].strip() == "cat calc.py"


def test_bare_tag_of_an_undeclared_name_is_not_a_call():
    tools = CASES["name_only_in_header"]["tools"]
    _, calls = nollama.parse_tool_calls("<tool_call>\n<b>\nbold\n</tool_call>", tools)
    assert calls == [], calls


if __name__ == "__main__":
    for s in (sys.stdout, sys.stderr):
        s.reconfigure(encoding="utf-8", errors="replace")
    fails = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn(); print("ok  ", name)
            except AssertionError as e:
                fails += 1; print("FAIL", name, str(e)[:500])
    raise SystemExit(1 if fails else 0)
