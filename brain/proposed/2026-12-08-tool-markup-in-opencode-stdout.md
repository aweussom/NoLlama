# Tool markup shows up as text in OpenCode's stdout (Glimmer, 2026-12-08)

**Not trusted.** Seen, not explained, not reproduced on purpose.

During the Glimmer agent probe, `opencode run`'s stdout in several runs
ended with call markup as plain text, e.g.

```
<function=read>
<parameter=filePath>C:\...\calc.py</parameter>
</function>
</tool_call>
Tests pass:
```

with no opening `<tool_call>`. It also appeared in runs that PASSED (the
17:41 feature run), and the server logged that same call as parsed
(`1 tool call(s): read`). Transcripts: `bench/agent-probe/20261208-174118-*`
and `-175940-*` (local, not in git).

Ruled out so far: the same turn's raw output (pre-filter shape) through
`_AtemPlainFilter` -> `_ThinkSplitter` -> `_ToolCallGate` at chunk sizes 1,
2, 3, 5 and 8 leaks nothing into content.

Not ruled out: OpenCode printing reasoning text, or a different turn than
the one that matched; whether Qwen3-Coder runs show the same thing (their
older stdout logs would say).

To settle it: capture the SSE frames the server actually sent for one such
turn (a `--debug` dump of outbound frames does not exist yet), and compare
with what OpenCode printed.
