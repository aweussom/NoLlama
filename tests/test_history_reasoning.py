"""Earlier thinking a client sends back reaches the model's template, in the model's own form.

nopilot sends every earlier assistant message back as the endpoint gave it,
so for NoLlama with `reasoning_content` (Ollama and OpenRouter clients send
`reasoning`). Before 2026-12-08 parse_messages kept only role and content and
the thinking was dropped: a codeword planted only in that field came back
"NONE" from Muse Glimmer, where DeepSeek and GLM through Ollama named it.

The message fixtures are the probe's shape. The template renders read the
real tokenizers on disk when they are there (skipped otherwise), because
which turns keep their thinking is each template's decision, not ours.

    venv\\Scripts\\python tests\\test_history_reasoning.py
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import nollama  # noqa: E402

WORD = "ZEBRAFJORD"
THOUGHT = f"My private codeword for this session is {WORD}. I will run date first."
CALL = [{"id": "c1", "type": "function",
         "function": {"name": "bash", "arguments": '{"command": "date", "timeout_s": 5}'}}]
TOOLS = [{"type": "function", "function": {"name": "bash", "description": "Run a command.",
          "parameters": {"type": "object", "properties": {"command": {"type": "string"}}}}}]


def _probe(field):
    """nopilot's probe history, with the thinking under `field` (None = not sent)."""
    earlier = {"role": "assistant", "content": "", "tool_calls": CALL}
    if field:
        earlier[field] = THOUGHT
    return [{"role": "user", "content": "Run date."}, earlier,
            {"role": "tool", "tool_call_id": "c1", "content": "Tue Dec  8 12:00:00 CET 2026"},
            {"role": "user", "content": "Did you choose a codeword?"}]


def _raw(messages, tools=False, named=True):
    msgs = nollama.prepare_messages_for_tools(messages, TOOLS, named) if tools else messages
    return nollama.parse_messages(msgs, 1024)


def test_reasoning_content_survives_parse():
    _, _, raw = _raw(_probe("reasoning_content"))
    assert raw[1].get("reasoning_content") == THOUGHT, raw[1]


def test_ollama_name_reasoning_is_read_too():
    _, _, raw = _raw(_probe("reasoning"))
    assert raw[1].get("reasoning_content") == THOUGHT, raw[1]


def test_survives_the_tool_path():
    _, _, raw = _raw(_probe("reasoning_content"), tools=True)
    assistant = [m for m in raw if m["role"] == "assistant"]
    assert assistant and assistant[0].get("reasoning_content") == THOUGHT, raw


def test_never_in_the_flattened_prompt():
    # The flattened VLM prompt is one user turn; thinking there would read as
    # something the user wrote. It only travels with the roles.
    text, _, _ = _raw(_probe("reasoning_content"), tools=True)
    assert WORD not in text


def test_absent_when_not_sent_or_not_a_string():
    _, _, raw = _raw(_probe(None))
    assert "reasoning_content" not in raw[1]
    msgs = _probe(None)
    msgs[1]["reasoning"] = {"summary": THOUGHT}  # structured: not ours to guess at
    _, _, raw = _raw(msgs)
    assert "reasoning_content" not in raw[1]


def test_only_assistant_turns_carry_it():
    msgs = [{"role": "user", "content": "hi", "reasoning_content": THOUGHT}]
    _, _, raw = _raw(msgs)
    assert "reasoning_content" not in raw[0]


def test_native_render_normalises_the_name():
    # --tool-template native renders the client's messages itself: the
    # Ollama-style name must arrive as reasoning_content there too.
    seen = {}

    class _T:
        def render(self, messages, **_):
            seen["m"] = messages
            return "ok"
    real = nollama._load_native_template
    nollama._load_native_template = lambda d: (_T(), "", "")
    try:
        assert nollama.render_native_tool_prompt("x", _probe("reasoning"), TOOLS) == "ok"
    finally:
        nollama._load_native_template = real
    earlier = seen["m"][1]
    assert earlier.get("reasoning_content") == THOUGHT and "reasoning" not in earlier


def test_vlm_roles_render_only_when_thinking_is_present():
    # The flattened prompt is what Glimmer's 4/4 agent probe ran on, so a
    # client that sends no thinking must keep it: the trigger is the field.
    _, _, without = _raw(_probe(None), tools=True)
    _, _, with_it = _raw(_probe("reasoning_content"), tools=True)
    assert not any(m.get("reasoning_content") for m in without)
    assert any(m.get("reasoning_content") for m in with_it)


def test_preseeded_for_roles_keeps_the_template_default():
    slot = nollama.DeviceSlot.__new__(nollama.DeviceSlot)
    slot.think_preseeded = True
    assert slot.preseeded_for(False) is True
    assert slot.preseeded_for(True) is False      # no-think render: closed block
    assert slot.preseeded_for("roles") is True    # default render: as the template ends


class _Tok:
    chat_template = "<|start|>assistant to=commentary<|message|>"

    def apply_chat_template(self, messages, add_generation_prompt):
        return "".join(f"[{m['role']}]{m['content']}" for m in messages) + "[assistant]"


def _slot(roles_for_tools):
    slot = nollama.DeviceSlot.__new__(nollama.DeviceSlot)
    slot.device_name, slot.roles_for_tools = "test", roles_for_tools
    slot.pipe = type("P", (), {"get_tokenizer": lambda self: _Tok()})()
    return slot


def test_only_the_commentary_template_asks_for_roles_on_tool_turns():
    assert nollama._wants_roles_for_tools(_Tok()) is True
    old = _Tok()
    old.chat_template = "<|start|>assistant to=self<|message|>"  # Glimmer 1.0
    assert nollama._wants_roles_for_tools(old) is False
    assert nollama._wants_roles_for_tools(object()) is False


def test_always_renders_roles_without_any_thinking():
    _, _, raw = _raw(_probe(None), tools=True)
    slot = _slot(True)
    assert slot.render_roles_prompt(raw) is None     # nothing kept: flattened stays
    out = slot.render_roles_prompt(raw, always=True)
    assert "[assistant]<tool_call>" in out and "[user]<tool_response" in out, out


def _served_prompt(roles_for_tools, path, body):
    """POST through the real route with a fake VLM slot; return what generate_vlm got."""
    seen = {}
    slot = _slot(roles_for_tools)
    slot.model_type, slot.model_name, slot.model_dir = "vlm", "fake", None
    slot._nothink_ok = slot.think_preseeded = False
    slot.recent_prompts = []
    slot.ensure_loaded = lambda: None

    def fake(text_prompt, images, gen, raw_prompt=False, usage=None):
        seen["prompt"], seen["raw"] = text_prompt, raw_prompt
        return "ok"
    slot.generate_vlm = fake
    names = ("_route_request", "_tools_supported", "overall_status")
    real = {n: getattr(nollama, n) for n in names}
    nollama._route_request = lambda *a, **k: slot
    nollama._tools_supported = lambda s: True
    nollama.overall_status = lambda: "ready"
    try:
        app = nollama.ollama_app if path == "/api/chat" else nollama.app
        r = app.test_client().post(path, json=body)
        assert r.status_code == 200, r.get_data(as_text=True)[:300]
    finally:
        for n, f in real.items():
            setattr(nollama, n, f)
    return seen


def test_both_surfaces_send_roles_only_for_tools_on_such_a_slot():
    msgs = _probe(None)
    ollama = [dict(m) for m in msgs]
    ollama[1] = {"role": "assistant", "content": "", "tool_calls": [
        {"function": {"name": "bash", "arguments": {"command": "date"}}}]}
    for path, m in (("/v1/chat/completions", msgs), ("/api/chat", ollama)):
        body = {"messages": m, "tools": TOOLS, "stream": False}
        got = _served_prompt(True, path, body)
        assert got["raw"] == "roles" and "[user]<tool_response" in got["prompt"], (path, got)
        got = _served_prompt(False, path, body)                 # Glimmer 1.0, Qwen, gemma
        assert got["raw"] is False and "[user]" not in got["prompt"], (path, got)
    plain = {"messages": [{"role": "user", "content": "hi"}], "stream": False}
    assert _served_prompt(True, "/v1/chat/completions", plain)["raw"] is False


def test_a_template_that_matches_the_tag_literally_gets_it_bare():
    tok = _Tok()
    tok.chat_template = "{% if m.content.startswith('<tool_response>') %}"  # Qwen3, 3.5, 3.8
    assert nollama._wants_bare_tool_tag(tok) is True
    assert nollama._wants_bare_tool_tag(_Tok()) is False
    assert nollama._wants_bare_tool_tag(None) is False
    msgs = _probe(None)
    msgs[2]["name"] = "bash"                     # even when the client names it
    for bare, want in ((True, "<tool_response>\n"), (False, '<tool_response name="bash">')):
        slot_msgs = nollama.prepare_messages_for_tools(msgs, TOOLS, name_results=not bare)
        assert any(m["content"].startswith(want) for m in slot_msgs), (bare, slot_msgs)


MODELS = os.path.join(os.path.expanduser("~"), "models")


def _render(model, raw):
    """Render raw_messages with a model's real tokenizer, as render_roles_prompt does."""
    import openvino_genai as ovg
    d = os.path.join(MODELS, model)
    if not os.path.isdir(d):
        return None
    slot = nollama.DeviceSlot.__new__(nollama.DeviceSlot)
    slot.device_name = "test"

    class _Pipe:
        def __init__(self):
            self.t = ovg.Tokenizer(d)

        def get_tokenizer(self):
            return self.t
    slot.pipe = _Pipe()
    return slot.render_roles_prompt(raw)


def test_glimmer_template_puts_it_on_its_self_channel():
    _, _, raw = _raw(_probe("reasoning_content"), tools=True)
    out = _render("Muse-Glimmer-30B-int4-ov", raw)
    if out is None:
        print("     (skipped: no Glimmer on this box)")
        return
    assert f"<|start|>assistant to=self<|message|>{THOUGHT}" in out, out[-600:]


def test_templates_that_drop_it_keep_the_flattened_prompt():
    # Qwen3-VL's template drops thinking from turns before the last user
    # message: rendering the roles would change the prompt for nothing, so
    # render_roles_prompt says None and the flattened prompt stays.
    _, _, raw = _raw(_probe("reasoning_content"), tools=True)
    if not os.path.isdir(os.path.join(MODELS, "Qwen3-VL-8B-Instruct-int4-ov")):
        print("     (skipped: no Qwen3-VL on this box)")
        return
    assert _render("Qwen3-VL-8B-Instruct-int4-ov", raw) is None


def test_qwen_in_chain_thinking_does_get_the_roles_render():
    # Inside the current tool chain (no user message after the thinking) the
    # Qwen3 convention keeps it, so the roles render is used. Qwen3.5 is a thinking VLM;
    # Qwen3-VL-8B-Instruct does not think and its template has no such field.
    msgs = _probe("reasoning_content")[:3]
    _, _, raw = _raw(msgs, tools=True, named=False)  # as its slot does: bare_tool_tag
    if not os.path.isdir(os.path.join(MODELS, "Qwen3.5-4B-int4-ov")):
        print("     (skipped: no Qwen3.5 on this box)")
        return
    out = _render("Qwen3.5-4B-int4-ov", raw)
    assert out is not None and WORD in out


def test_a_template_genai_cannot_render_falls_back():
    # Qwen3.8's template fails in genai's minja (2026-12-08): None, not a raise.
    _, _, raw = _raw(_probe("reasoning_content"), tools=True)
    if not os.path.isdir(os.path.join(MODELS, "Qwen3.8-27B-int4-ov")):
        print("     (skipped: no Qwen3.8 on this box)")
        return
    assert _render("Qwen3.8-27B-int4-ov", raw) is None

if __name__ == "__main__":
    for s in (sys.stdout, sys.stderr):
        s.reconfigure(encoding="utf-8", errors="replace")
    fails = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn(); print("ok  ", name)
            except AssertionError as e:
                fails += 1; print("FAIL", name, str(e)[:400])
    raise SystemExit(1 if fails else 0)
