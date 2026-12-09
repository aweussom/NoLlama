"""Catalogue the shapes of a model's raw tool turns from a --debug server log.

Why: a parser fixed one failure at a time chases the last transcript. Glimmer
has already shown three different malformations (calls inside <think>,
</tool_call> before </function>, and a call with no opener and no
</function>), each found by reading one failed run. This counts every shape
the model actually produces, with how often our parser caught it, so a fix
is aimed at the distribution and a regression shows up as a shape that used
to parse and no longer does.

    venv\\Scripts\\python scripts\\tool-call-shapes.py server-debug.log [more.log ...]
    venv\\Scripts\\python scripts\\tool-call-shapes.py --examples 2 server-debug.log

In: one or more logs written with --debug (and usually --log-file). Each tool
turn sits between "raw tool-turn output (N chars, ...):" and "end raw
output", one "  | " line per line of text. Out: a table of signatures, most
frequent first: the turn's markup with names, values and prose stripped,
split at </think> so a call inside the thinking reads differently from one
after it. "parsed" counts the turns where the server found at least one call.
"""
import argparse
import re
import sys
from collections import Counter, defaultdict

for s in (sys.stdout, sys.stderr):
    s.reconfigure(encoding="utf-8", errors="replace")

START = re.compile(r"\[DEBUG\] \[[^\]]+\] raw tool-turn output \((\d+) chars, (.+?)\):\s*$")
END = re.compile(r"\[DEBUG\] \[[^\]]+\] end raw output")
# Every tag-like token that matters for a call, in the order it appears.
# Glimmer's channel headers (`<|start|>assistant to=...`) are not
# tags but carry the recipient, so they are kept as `to=X`.
TOKEN = re.compile(
    r"</?think>"
    r"|<tool_call>|</tool_call>"
    r"|<function=[^>\n]*>|<function\s+name=\"[^\"]*\"\s*>|</function>"
    r"|<parameter=[^>\n]*>|</parameter>"
    r"|<\|[a-z_]+\|>"
    r"|\bto=[\w.\-]+"
    r"|\{\s*\"name\"\s*:"
)


def read_turns(paths):
    """Yield (raw_text, parsed_bool) for every raw tool turn in the logs.

    In: log paths. Out: the turn's text with the "  | " prefix removed;
    parsed is True when the server logged "N call(s) parsed". A turn cut
    off by the end of a file (server stopped mid-dump) is skipped.
    """
    for path in paths:
        cur, parsed = None, False
        with open(path, encoding="utf-8", errors="replace") as f:
            for line in f:
                line = line.rstrip("\n")
                m = START.search(line)
                if m:
                    cur, parsed = [], "NO call" not in m.group(2)
                    continue
                if cur is None:
                    continue
                if END.search(line):
                    yield "\n".join(cur), parsed
                    cur = None
                    continue
                cur.append(line[4:] if line.startswith("  | ") else line)


def signature(text):
    """The turn's call markup with names and values abstracted.

    Why abstracted: `<function=bash>` and `<function=read>` are the same shape.
    A different shape needs a different parser rule. In: raw turn text.
    Out: a string such as
    "think: ... | after: <tool_call> <function=> <parameter=> </parameter> </function> </tool_call>",
    where "..." means the part held no markup.
    """
    if "</think>" in text:
        before, after = text.split("</think>", 1)
        parts = [("think", before), ("after", after)]
    elif "<think>" in text:
        parts = [("think(unclosed)", text)]
    else:
        parts = [("plain", text)]
    out = []
    for label, chunk in parts:
        toks = []
        for t in TOKEN.findall(chunk):
            if t in ("<think>", "</think>"):
                continue
            t = re.sub(r"=[^>\n]*>", "=>", t)          # <function=bash> -> <function=>
            t = re.sub(r'name="[^"]*"', 'name=""', t)  # <function name="x"> -> name=""
            t = re.sub(r"\bto=[\w.\-]+", "to=X", t)
            t = re.sub(r"\{\s*\"name\"\s*:", '{"name":', t)
            toks.append(t)
        # Collapse runs of a repeated parameter pair, so 1 and 3 args look alike.
        sig = " ".join(toks)
        sig = re.sub(r"(<parameter=> </parameter> ?)+", "<parameter=> </parameter> ", sig).strip()
        sig = re.sub(r"(</tool_call> ?){2,}", "</tool_call>x2+ ", sig).strip()
        out.append(f"{label}: {sig or '...'}")
    return " | ".join(out)


def main():
    """Print the shape table, and optionally example turns per shape."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("logs", nargs="+")
    ap.add_argument("--examples", type=int, default=0,
                    help="print this many raw turns for every shape that failed to parse")
    a = ap.parse_args()
    count, ok, examples = Counter(), Counter(), defaultdict(list)
    for text, parsed in read_turns(a.logs):
        sig = signature(text)
        count[sig] += 1
        ok[sig] += parsed
        if not parsed and len(examples[sig]) < a.examples:
            examples[sig].append(text)
    total = sum(count.values())
    print(f"{total} tool turns, {sum(ok.values())} with a parsed call\n")
    print(f"{'turns':>5} {'parsed':>6}  signature")
    for sig, n in count.most_common():
        print(f"{n:>5} {ok[sig]:>6}  {sig}")
    for sig, texts in examples.items():
        for t in texts:
            print(f"\n=== unparsed example: {sig}\n{t[-1500:]}")


if __name__ == "__main__":
    main()
