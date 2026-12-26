"""Muse Glimmer's tool-channel switch closes the think block, in either dialect.

Runs without a model. The input is the shape VLMPipeline really produced on
the B60 (2026-12-08, OpenCode agent probe, --debug raw dump): Glimmer opens
on 'to=self', reasons, then switches channel with 'assistant to=<tool>' glued
straight onto the call. Under our default Qwen-XML tool rendering the call is
a <tool_call>; under --tool-template native it is ATEM XML.

Before the fix _AtemPlainFilter closed the think block only at
'assistant to=user' or '<atem:function_calls>', so a Qwen-XML call stayed
inside <think>, became reasoning_content, and OpenCode saw an empty reply:
0/6 agent-probe tasks, every one labelled "never called a tool".

With that fixed, the one remaining loss was Glimmer's own slip: a Qwen-XML
call closed with </tool_call> before </function>, at the same step in two
runs. parse_tool_calls now takes it (the block is already delimited).

    venv\\Scripts\\python -m pytest tests\\test_atem_tool_channel.py -q
    venv\\Scripts\\python tests\\test_atem_tool_channel.py          # no pytest needed
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import nollama  # noqa: E402  (imports the module; no server starts)

TOOLS = [{"type": "function", "function": {
    "name": "glob", "description": "find files",
    "parameters": {"type": "object", "properties": {"pattern": {"type": "string"}},
                   "required": ["pattern"]}}}]

REASONING = ("Run 'python tests/test_calc.py'. Both tests fail. Fix calc.py so they "
             "pass, then run tests again to confirm.\n\nWe need to find calc.py. "
             "Let's explore workspace.")

QWEN_XML_TURN = (
    "to=self" + REASONING
    + "assistant to=glob<tool_call>\n<function=glob>\n"
      "<parameter=pattern>**/calc.py</parameter>\n</function>\n</tool_call>"
    + "assistant to=glob<tool_call>\n<function=glob>\n"
      "<parameter=pattern>**/test_calc.py</parameter>\n</function>\n</tool_call>")

ATEM_TURN = (
    "to=self" + REASONING
    + "assistant to=glob<atem:function_calls>\n<atem:invoke name=\"glob\">\n"
      "<atem:parameter name=\"pattern\">**/calc.py</atem:parameter>\n"
      "</atem:invoke>\n</atem:function_calls>")


def run_filter(text, cuts=()):
    """Feed text through a fresh filter, split at the given offsets."""
    f = nollama._AtemPlainFilter()
    out, last = [], 0
    for c in list(cuts) + [len(text)]:
        out.append(f.feed(text[last:c]))
        last = c
    out.append(f.close())
    return "".join(out)


def check_turn(text, want_patterns):
    filtered = run_filter(text)
    reasoning, content = nollama._split_think(filtered)
    assert "assistant to=" not in filtered, filtered
    assert "tool_call" not in reasoning and "atem:" not in reasoning, reasoning
    assert reasoning.strip() == REASONING.strip(), reasoning
    _, calls = nollama.parse_tool_calls(content, TOOLS)
    got = [c["function"]["arguments"] for c in calls]
    assert len(calls) == len(want_patterns), (content, calls)
    for g, w in zip(got, want_patterns):
        assert w in g, (g, w)
    return filtered


def test_qwen_xml_calls_leave_the_think_block():
    check_turn(QWEN_XML_TURN, ["**/calc.py", "**/test_calc.py"])


def test_atem_call_leaves_the_think_block_without_its_header():
    check_turn(ATEM_TURN, ["**/calc.py"])


def test_every_split_point_gives_the_same_output():
    for text in (QWEN_XML_TURN, ATEM_TURN):
        whole = run_filter(text)
        for i in range(1, len(text)):
            assert run_filter(text, [i]) == whole, i
        assert run_filter(text, range(1, len(text))) == whole  # char by char


def test_plain_answer_channel_is_unchanged():
    out = run_filter("to=self" + REASONING + "assistant to=userThe answer is 42.")
    assert out == "<think>" + REASONING + "</think>\nThe answer is 42.", out


def test_tool_channel_straight_from_header_is_unchanged():
    out = run_filter("to=glob<tool_call>\n<function=glob>\n</function>\n</tool_call>")
    assert out == "<tool_call>\n<function=glob>\n</function>\n</tool_call>", out


BASH_TOOLS = [{"type": "function", "function": {
    "name": "bash", "description": "run a command",
    "parameters": {"type": "object", "properties": {"command": {"type": "string"}},
                   "required": ["command"]}}}]

# Byte for byte what Glimmer emitted at the fix task's first bash call, twice
# (2026-12-08, B60): </tool_call> closes before </function>, then again.
MISNESTED = ("<tool_call>\n<function=bash>\n"
             "<parameter=command>python tests/test_calc.py</parameter>\n"
             "</tool_call>\n</function>\n</tool_call>")


def test_misnested_qwen_xml_call_is_still_a_call():
    content, calls = nollama.parse_tool_calls(MISNESTED, BASH_TOOLS)
    assert len(calls) == 1, (content, calls)
    assert calls[0]["function"]["name"] == "bash"
    assert "python tests/test_calc.py" in calls[0]["function"]["arguments"]
    assert content == "", repr(content)


def test_prose_naming_a_function_tag_is_not_a_call():
    content, calls = nollama.parse_tool_calls(
        "Use <function=bash> to run things.", BASH_TOOLS)
    assert calls == [], calls


def test_reasoning_that_mentions_a_recipient_without_a_call_stays_reasoning():
    # 'assistant to=foo' NOT glued onto '<' is prose, not a channel switch.
    text = "to=self" + "I could reply as assistant to=glob later." + "assistant to=userok"
    assert run_filter(text) == "<think>I could reply as assistant to=glob later.</think>\nok"


# Glimmer 1.5's commentary channel. The first turn is what the model wrote on the
# 285K iGPU (2026-12-26, genai 2027.0 nightly, --debug raw dump), shortened.
CALL = ("<tool_call>\n<function=glob>\n<parameter=pattern>notes.txt</parameter>\n"
        "</function>\n</tool_call>")
SAY = "I am about to read notes.txt to find the code inside it."


def split_at_every_offset(text):
    """The filter's output, asserted identical for every single split point."""
    whole = run_filter(text)
    for c in range(1, len(text)):
        assert run_filter(text, [c]) == whole, (c, run_filter(text, [c]))
    assert run_filter(text, range(1, len(text))) == whole
    return whole


def test_commentary_between_reasoning_is_content():
    out = split_at_every_offset(" to=selfUse commentary.assistant to=commentary" + SAY
                                + "assistant to=selfNow tool callassistant to=glob" + CALL)
    reasoning, rest = nollama._split_think(out)
    content, calls = nollama.parse_tool_calls(rest, TOOLS)
    assert "to=" not in out, out
    assert content.strip() == SAY, repr(content)
    assert "Use commentary." in reasoning and "Now tool call" in reasoning, reasoning
    assert SAY not in reasoning, reasoning
    assert [c["function"]["name"] for c in calls] == ["glob"], calls


def test_commentary_first_then_call():
    out = split_at_every_offset(" to=commentary" + SAY + "assistant to=glob" + CALL)
    content, calls = nollama.parse_tool_calls(out, TOOLS)
    assert content.strip() == SAY and len(calls) == 1, (content, calls)


def test_commentary_then_answer():
    out = split_at_every_offset("to=selfPlan.assistant to=commentaryWorking.assistant to=userDone.")
    assert out == "<think>Plan.</think>\nWorking.\n\nDone.", repr(out)


if __name__ == "__main__":
    fails = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            try:
                fn(); print("ok  ", name)
            except AssertionError as e:
                fails += 1; print("FAIL", name, str(e)[:300])
    raise SystemExit(1 if fails else 0)
