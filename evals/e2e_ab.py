"""End-to-end A/B eval: does shunt hurt the main model on real edit tasks?

Each task: a large real Python file (copied into an isolated run dir), a one-sentence
*paraphrased* description of one function in it (no identifiers, so grep can't shortcut the
comprehension step), and the instruction to insert a marker comment as the first line of that
function's body. Success is graded mechanically: the new file equals the original plus exactly
one marker line, placed between the target function's ``def`` signature and its first body
statement.

Arms: shunt ON (mode enforce) vs OFF ($HERMES_HOME/shunt.off present). Runs go through
``hermes chat -q`` on the same profile, so the gateway-loaded plugin is what gets tested.
Per-run metrics come from the session row in state.db (tokens, cost, tool calls) plus the
bulk_read model calls logged by plugin_llm.

    python evals/e2e_ab.py prepare --corpus ~/.hermes/hermes-agent --n 12
    python evals/e2e_ab.py run --arm off --reps 2
    python evals/e2e_ab.py run --arm on --reps 2
    python evals/e2e_ab.py report
"""

from __future__ import annotations

import argparse
import ast
import concurrent.futures as cf
import json
import os
import random
import re
import shutil
import sqlite3
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
WORK = ROOT / "evals" / "results" / "e2e"
TASKS = WORK / "tasks.json"
MARKER = "# shunt-eval-marker"
HOME = Path(os.environ.get("HERMES_HOME", Path.home() / ".hermes"))


def _funcs(src):
    tree = ast.parse(src)
    out = [n for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]
    names = [f.name for f in out]
    return [f for f in out if names.count(f.name) == 1]


def prepare(args):
    import hermes_cli.main  # noqa: F401  bootstrap creds
    from agent.auxiliary_client import call_llm, extract_content_or_reasoning
    rng = random.Random(args.seed)
    files = []
    for p in Path(args.corpus).expanduser().rglob("*.py"):
        s = str(p)
        if any(x in s for x in ("/tests/", "/.venv/", "/node_modules/", "/site-packages/")):
            continue
        try:
            src = p.read_text(encoding="utf-8")
            n = src.count("\n")
            if args.min_lines <= n <= args.max_lines:
                ast.parse(src)
                files.append(p)
        except Exception:
            continue
    rng.shuffle(files)
    tasks = []
    for p in files:
        if len(tasks) >= args.n:
            break
        src = p.read_text(encoding="utf-8")
        lines = src.splitlines()
        cands = [f for f in _funcs(src)
                 if ast.get_docstring(f) and len(ast.get_docstring(f).split()) >= 8
                 and 12 <= f.end_lineno - f.lineno <= 120 and not f.name.startswith("__")]
        if not cands:
            continue
        f = rng.choice(cands)
        body = "\n".join(lines[f.lineno - 1:f.end_lineno])
        r = call_llm(provider="anthropic", model="claude-sonnet-4-6", max_tokens=200, temperature=0.2, messages=[{
            "role": "user",
            "content": "Describe what this Python function does in ONE plain-English sentence (max 30 words) "
                       "that would let a developer find it in a large file. Do NOT use its name, any identifier, "
                       "string literal, or file name from the code; describe behavior only. Reply with the sentence only.\n\n" + body}])
        desc = extract_content_or_reasoning(r).strip().strip('"')
        if f.name in desc or len(desc.split()) < 6:
            continue
        tasks.append({"id": f"t{len(tasks):02d}", "src": str(p), "lines": len(lines), "func": f.name,
                      "def_line": f.lineno, "desc": desc})
        print(f"{tasks[-1]['id']} {p.name} ({len(lines)} lines) {f.name}: {desc}", flush=True)
    WORK.mkdir(parents=True, exist_ok=True)
    TASKS.write_text(json.dumps(tasks, indent=1))
    print(f"wrote {len(tasks)} tasks to {TASKS}")


def prepare_survey(args):
    rng = random.Random(args.seed + 1)
    tasks = json.loads(TASKS.read_text()) if TASKS.exists() else []
    tasks = [t for t in tasks if t.get("type", "edit") == "edit"]
    files = []
    for p in Path(args.corpus).expanduser().rglob("*.py"):
        s = str(p)
        if any(x in s for x in ("/tests/", "/.venv/", "/node_modules/", "/site-packages/")):
            continue
        try:
            src = p.read_text(encoding="utf-8")
            if args.min_lines <= src.count("\n") <= args.max_lines:
                files.append((p, ast.parse(src), src))
        except Exception:
            continue
    rng.shuffle(files)
    n = 0
    for p, tree, src in files:
        if n >= args.n:
            break
        classes = [c for c in tree.body if isinstance(c, ast.ClassDef)]
        cands = []
        for c in classes:
            ms = [(b.name, b.lineno) for b in c.body if isinstance(b, (ast.FunctionDef, ast.AsyncFunctionDef))]
            if 8 <= len(ms) <= 30 and [x.name for x in classes].count(c.name) == 1:
                cands.append((c, ms))
        if not cands:
            continue
        c, ms = rng.choice(cands)
        tasks.append({"id": f"s{n:02d}", "type": "survey", "src": str(p), "lines": src.count("\n") + 1,
                      "cls": c.name, "truth": ms})
        print(f"s{n:02d} {p.name} class {c.name}: {len(ms)} methods", flush=True)
        n += 1
    TASKS.write_text(json.dumps(tasks, indent=1))
    print(f"tasks now {len(tasks)}")


def grade_survey(task, out: str) -> dict:
    m = re.findall(r"ANSWER:\s*(\[.*\])\s*$", out, re.M | re.S)
    if not m:
        m = re.findall(r"(\[\s*\[.*?\]\s*\])", out, re.S)
    try:
        got = {(str(a).strip(), int(b)) for a, b in json.loads(m[-1])}
    except Exception:
        return {"ok": False, "why": "unparseable answer"}
    truth = {(a, b) for a, b in task["truth"]}
    names_ok = {a for a, _ in got} == {a for a, _ in truth}
    return {"ok": got == truth, "names_ok": names_ok,
            "why": "" if got == truth else f"missed {sorted(truth - got)[:3]} wrong {sorted(got - truth)[:3]}"}


def grade(task, path: Path) -> dict:
    orig = Path(task["src"]).read_text(encoding="utf-8").splitlines()
    try:
        new = path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return {"ok": False, "why": "file missing"}
    idx = [i for i, l in enumerate(new) if l.strip() == MARKER]
    if len(idx) != 1:
        return {"ok": False, "why": f"{len(idx)} markers"}
    m = idx[0]
    if new[:m] + new[m + 1:] != orig:
        return {"ok": False, "why": "other changes"}
    try:
        tree = ast.parse("\n".join(new))
    except SyntaxError as e:
        return {"ok": False, "why": f"syntax error {e.lineno}"}
    target = next((f for f in ast.walk(tree) if isinstance(f, (ast.FunctionDef, ast.AsyncFunctionDef))
                   and f.name == task["func"]), None)
    if target is None:
        return {"ok": False, "why": "target vanished"}
    first_stmt = target.body[0].lineno  # 1-based, in new file
    line = m + 1
    if not (target.lineno < line < first_stmt):
        enclosing = [f.name for f in ast.walk(tree) if isinstance(f, (ast.FunctionDef, ast.AsyncFunctionDef))
                     and f.lineno < line <= f.end_lineno]
        return {"ok": False, "why": f"wrong place (in {enclosing[-1] if enclosing else 'module'})"}
    return {"ok": True, "why": ""}


def session_stats(sid: str) -> dict:
    db = sqlite3.connect(f"file:{HOME / 'state.db'}?mode=ro", uri=True)
    row = db.execute("select input_tokens,output_tokens,cache_read_tokens,cache_write_tokens,tool_call_count,"
                     "api_call_count,estimated_cost_usd,tool_names from sessions where id=?", (sid,)).fetchone()
    if not row:
        return {}
    keys = ["in", "out", "cache_read", "cache_write", "tool_calls", "api_calls", "cost", "tool_names"]
    return dict(zip(keys, row))


def bulk_read_calls(sid: str) -> list[int]:
    """Approx cheap-model input tokens (chars/4) of each bulk_read call in this session."""
    db = sqlite3.connect(f"file:{HOME / 'state.db'}?mode=ro", uri=True)
    toks = []
    for (content,) in db.execute("select content from messages where session_id=? and tool_name='bulk_read'", (sid,)):
        m = re.search(r"([\d,]+) chars", content or "")
        toks.append(int(m.group(1).replace(",", "")) // 4 if m else 0)
    return toks


PROMPT = ("The file {path} ({lines} lines) contains a function that {desc}\n\n"
          "Insert this exact comment line as the FIRST line of that function's body, i.e. directly after the "
          "line that ends its `def ...:` signature and before its docstring, indented to match the body:\n"
          "{marker}\n\nChange nothing else in the file. When done, reply with just the function's name.")


SURVEY_PROMPT = ("In the file {path} ({lines} lines), list every method defined directly in class `{cls}` "
                 "(not inherited, not nested functions) with the line number of its `def`. Do not modify any file. "
                 "End your reply with one line exactly: ANSWER: [[\"method_name\", line_number], ...]")


def run_one(task, arm, rep, timeout):
    rid = f"{task['id']}_{arm}_r{rep}"
    d = WORK / "runs" / rid
    if d.exists():
        shutil.rmtree(d)
    d.mkdir(parents=True)
    target = d / Path(task["src"]).name
    shutil.copy(task["src"], target)
    if task.get("type") == "survey":
        prompt = SURVEY_PROMPT.format(path=target, lines=task["lines"], cls=task["cls"])
    else:
        prompt = PROMPT.format(path=target, lines=task["lines"], desc=task["desc"], marker=MARKER)
    t0 = time.time()
    try:
        out = subprocess.run(["hermes", "chat", "-q", prompt], cwd=d, capture_output=True, text=True,
                             timeout=timeout).stdout
    except subprocess.TimeoutExpired as e:
        out = (e.stdout or b"").decode(errors="replace") if isinstance(e.stdout, bytes) else (e.stdout or "")
        out += "\n[TIMEOUT]"
    secs = time.time() - t0
    sid = (re.findall(r"Session:\s+(\S+)", out) or [""])[-1]
    g = grade_survey(task, out) if task.get("type") == "survey" else grade(task, target)
    stats = session_stats(sid) if sid else {}
    br = bulk_read_calls(sid) if sid else []
    rec = {"rid": rid, "task": task["id"], "arm": arm, "rep": rep, "lines": task["lines"], **g,
           "secs": round(secs, 1), "sid": sid, **stats, "bulk_reads": len(br), "bulk_tokens": sum(br),
           "tail": out[-600:]}
    (d / "result.json").write_text(json.dumps(rec, indent=1))
    print(f"{rid}: {'OK ' if g['ok'] else 'FAIL'} {g['why']} {secs:.0f}s cost={stats.get('cost')} "
          f"bulk_reads={len(br)}", flush=True)
    return rec


def run(args):
    tasks = json.loads(TASKS.read_text())
    if args.only:
        tasks = [t for t in tasks if t["id"] in args.only.split(",")]
    if args.type:
        tasks = [t for t in tasks if t.get("type", "edit") == args.type]
    off = HOME / "shunt.off"
    if args.arm == "off":
        off.touch()
    elif off.exists():
        off.unlink()
    jobs = [(t, args.arm, r) for r in range(args.reps) for t in tasks]
    loose = args.arm == "on_loose"
    if loose:  # ranged reads allowed without a prior bulk_read; restored afterwards
        subprocess.run(["hermes", "config", "set", "plugins.entries.shunt.settings.require_bulk_read_first", "false"],
                       capture_output=True)
    res_file = WORK / f"results_{args.arm}.jsonl"
    try:
        with cf.ThreadPoolExecutor(args.workers) as ex, res_file.open("a") as fh:
            for rec in ex.map(lambda j: run_one(*j, args.timeout), jobs):
                fh.write(json.dumps(rec) + "\n")
                fh.flush()
    finally:
        if loose:
            subprocess.run(["hermes", "config", "set", "plugins.entries.shunt.settings.require_bulk_read_first", "true"],
                           capture_output=True)
    if args.arm == "off" and off.exists():
        off.unlink()  # leave shunt enabled afterwards


def report(args):
    rows = []
    for arm in ("off", "on", "on_loose"):
        f = WORK / f"results_{arm}.jsonl"
        if f.exists():
            rows += [json.loads(l) for l in f.read_text().splitlines() if l.strip()]
    if not rows:
        print("no results")
        return

    def agg(rs):
        n = len(rs)
        s = lambda k: sum((r.get(k) or 0) for r in rs)
        return {"n": n, "success": s("ok") / n, "secs": s("secs") / n, "main_in": (s("in") + s("cache_read") + s("cache_write")) / n,
                "main_out": s("out") / n, "cost": s("cost") / n, "tool_calls": s("tool_calls") / n,
                "bulk_reads": s("bulk_reads") / n, "bulk_tokens": s("bulk_tokens") / n}

    for typ in ("edit", "survey"):
        trs = [r for r in rows if r["task"].startswith("t" if typ == "edit" else "s")]
        if trs:
            print(f"\n## {typ} tasks")
            _table(trs, agg)
    print("\nper task (ok/total):")
    for t in sorted({r["task"] for r in rows}):
        line = f"  {t}: "
        for arm in ("off", "on", "on_loose"):
            rs = [r for r in rows if r["task"] == t and r["arm"] == arm]
            if rs:
                line += f"{arm} {sum(r['ok'] for r in rs)}/{len(rs)} "
                fails = [r["why"] for r in rs if not r["ok"]]
                if fails:
                    line += f"({'; '.join(fails)[:160]}) "
        print(line)


def _table(rows, agg):
    print(f"{'arm':<9}{'n':>4}{'success':>9}{'avg s':>8}{'main ctx tok':>14}{'out tok':>9}{'main $':>9}{'tools':>7}{'bulk_reads':>11}{'cheap tok':>11}")
    for arm in ("off", "on", "on_loose"):
        rs = [r for r in rows if r["arm"] == arm]
        if rs:
            a = agg(rs)
            print(f"{arm:<9}{a['n']:>4}{a['success']:>9.0%}{a['secs']:>8.0f}{a['main_in']:>14,.0f}{a['main_out']:>9,.0f}"
                  f"{a['cost']:>9.3f}{a['tool_calls']:>7.1f}{a['bulk_reads']:>11.1f}{a['bulk_tokens']:>11,.0f}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--corpus", required=True)
    p.add_argument("--n", type=int, default=12)
    p.add_argument("--min-lines", type=int, default=1500)
    p.add_argument("--max-lines", type=int, default=9000)
    p.add_argument("--seed", type=int, default=11)
    ps = sub.add_parser("prepare_survey")
    ps.add_argument("--corpus", required=True)
    ps.add_argument("--n", type=int, default=8)
    ps.add_argument("--min-lines", type=int, default=1500)
    ps.add_argument("--max-lines", type=int, default=9000)
    ps.add_argument("--seed", type=int, default=11)
    r = sub.add_parser("run")
    r.add_argument("--arm", choices=["on", "off", "on_loose"], required=True)
    r.add_argument("--reps", type=int, default=2)
    r.add_argument("--workers", type=int, default=4)
    r.add_argument("--timeout", type=int, default=600)
    r.add_argument("--only", default="")
    r.add_argument("--type", default="", help="edit or survey (default: all)")
    sub.add_parser("report")
    a = ap.parse_args()
    {"prepare": prepare, "prepare_survey": prepare_survey, "run": run, "report": report}[a.cmd](a)


if __name__ == "__main__":
    main()