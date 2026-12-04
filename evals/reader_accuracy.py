"""Reader-accuracy eval for hermes-shunt's bulk_read.

Asks the cheap reader model questions about real Python files whose correct answers are
computed mechanically (ast / exact text), through the plugin's own ``_bulk_read`` code path
(same system prompt, line numbering, file wrapping). Scores every answer and writes JSONL.

Run from a Hermes checkout's venv (needs the CLI bootstrap for OAuth credentials):

    HERMES_HOME=~/.hermes ~/.hermes/hermes-agent/.venv/bin/python evals/reader_accuracy.py \
        --corpus ~/.hermes/hermes-agent --model claude-haiku-4-5 --provider anthropic

Question types (all mechanically graded):
  def_line   line a function's ``def`` is on
  span       first and last line of a function (what a ranged read needs)
  params     parameter names in order
  methods    every method defined directly in a class (precision/recall)
  callers    which functions in the file call a given function (precision/recall)
  quote      exact text of line N
  fake       a plausible function that does not exist (must answer NOT_FOUND)
"""

from __future__ import annotations

import argparse
import ast
import concurrent.futures as cf
import importlib.util
import json
import random
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def load_plugin(fmt: str = "pipe"):
    spec = importlib.util.spec_from_file_location("shunt_eval", ROOT / "__init__.py")
    mod = importlib.util.module_from_spec(spec)
    if fmt == "pipe":
        spec.loader.exec_module(mod)
        return mod
    # experiment: alternative line-number formats without touching the plugin file
    src = (ROOT / "__init__.py").read_text()
    repl = {"catn": 'f"{i:>6}\\t{line}"', "colon": 'f"L{i}: {line}"'}[fmt]
    assert 'f"{i}|{line}"' in src
    src = src.replace('f"{i}|{line}"', repl)
    exec(compile(src, str(ROOT / "__init__.py"), "exec"), mod.__dict__)
    return mod


# ------------------------------------------------------------------ ground truth

def _params(fn) -> list[str]:
    a = fn.args
    names = [x.arg for x in a.posonlyargs + a.args]
    if a.vararg:
        names.append("*" + a.vararg.arg)
    names += [x.arg for x in a.kwonlyargs]
    if a.kwarg:
        names.append("**" + a.kwarg.arg)
    return names


def analyze(path: Path):
    src = path.read_text(encoding="utf-8", errors="replace")
    tree = ast.parse(src)
    lines = src.splitlines()
    funcs, classes = [], []
    parents: dict[int, ast.AST] = {}
    for node in ast.walk(tree):
        for child in ast.iter_child_nodes(node):
            parents[id(child)] = node
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            funcs.append(node)
        elif isinstance(node, ast.ClassDef):
            classes.append(node)
    name_count = Counter(f.name for f in funcs)

    def enclosing_fn(node):
        cur = parents.get(id(node))
        while cur is not None and not isinstance(cur, (ast.FunctionDef, ast.AsyncFunctionDef)):
            cur = parents.get(id(cur))
        return cur

    callers: dict[str, set[str]] = defaultdict(set)
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            f = node.func
            name = f.id if isinstance(f, ast.Name) else f.attr if isinstance(f, ast.Attribute) else None
            if name:
                enc = enclosing_fn(node)
                if enc is not None and enc.name != name:
                    callers[name].add(enc.name)
    return src, lines, funcs, classes, name_count, callers


# ------------------------------------------------------------------ questions

FMT = {
    "int": "End your reply with one final line exactly `ANSWER: <number>`, or `ANSWER: NOT_FOUND` if it does not exist.",
    "span": "End your reply with one final line exactly `ANSWER: <first>-<last>` (line numbers).",
    "list": "End your reply with one final line exactly `ANSWER: [\"name1\", \"name2\", ...]` (a JSON list of names).",
    "text": "End your reply with one final line exactly `ANSWER: <the line's text, verbatim, without leading indentation>`.",
}


def make_questions(path: Path, rng: random.Random, per_file: dict[str, int]):
    src, lines, funcs, classes, name_count, callers = analyze(path)
    n = len(lines)
    uniq = [f for f in funcs if name_count[f.name] == 1 and not f.name.startswith("__")]
    qs = []

    def pos(line):
        r = line / max(n, 1)
        return "begin" if r < 1 / 3 else "middle" if r < 2 / 3 else "end"

    for f in rng.sample(uniq, min(per_file["def_line"], len(uniq))):
        dec = min([d.lineno for d in f.decorator_list] or [f.lineno])
        qs.append(dict(kind="def_line", q=f"On what line is the function `{f.name}` defined (its `def` line)? {FMT['int']}",
                       truth=f.lineno, accept=list(range(dec, f.lineno + 1)), pos=pos(f.lineno)))
    big = [f for f in uniq if f.end_lineno - f.lineno >= 8]
    for f in rng.sample(big, min(per_file["span"], len(big))):
        qs.append(dict(kind="span", q=f"What are the first and last line numbers of the function `{f.name}` (from its `def` line to its last line)? {FMT['span']}",
                       truth=[f.lineno, f.end_lineno], pos=pos(f.lineno)))
    withp = [f for f in uniq if 2 <= len(_params(f)) <= 9]
    for f in rng.sample(withp, min(per_file["params"], len(withp))):
        qs.append(dict(kind="params", q=f"List the parameter names of function `{f.name}`, in order, exactly as written (include self/cls, prefix *args with * and **kwargs with **). {FMT['list']}",
                       truth=_params(f), pos=pos(f.lineno)))
    cands = []
    for c in classes:
        ms = [b.name for b in c.body if isinstance(b, (ast.FunctionDef, ast.AsyncFunctionDef))]
        if 3 <= len(ms) <= 30 and sum(1 for x in classes if x.name == c.name) == 1:
            cands.append((c, ms))
    for c, ms in rng.sample(cands, min(per_file["methods"], len(cands))):
        qs.append(dict(kind="methods", q=f"List every method defined directly in class `{c.name}` (not inherited, not nested functions). {FMT['list']}",
                       truth=sorted(set(ms)), pos=pos(c.lineno)))
    known = {f.name for f in funcs}
    cc = [(k, v) for k, v in callers.items() if k in known and name_count[k] == 1 and 2 <= len(v) <= 10]
    for name, who in rng.sample(cc, min(per_file["callers"], len(cc))):
        qs.append(dict(kind="callers", q=f"Which functions/methods in this file call `{name}`? Give the names of the enclosing functions that contain a call to it. {FMT['list']}",
                       truth=sorted(who), pos="n/a"))
    good = [i for i, l in enumerate(lines, 1) if len(l.strip()) >= 25 and not l.strip().startswith("#")]
    for i in rng.sample(good, min(per_file["quote"], len(good))):
        qs.append(dict(kind="quote", q=f"What is the exact text of line {i}? {FMT['text']}",
                       truth=lines[i - 1].strip(), pos=pos(i)))
    words = [w for f in funcs for w in f.name.strip("_").split("_") if len(w) > 3]
    for _ in range(per_file["fake"]):
        for _try in range(50):
            fake = "_" + "_".join(rng.sample(words, 3)) if len(words) >= 3 else "_zz_nonexistent_handler"
            if fake not in src:
                break
        qs.append(dict(kind="fake", q=f"On what line is the function `{fake}` defined? {FMT['int']}",
                       truth="NOT_FOUND", pos="n/a"))
    for q in qs:
        q.update(file=str(path), lines=n)
    return qs


# ------------------------------------------------------------------ grading

ANS = re.compile(r"ANSWER:\s*(.+?)\s*$", re.M)


def parse_answer(text: str):
    m = ANS.findall(text or "")
    return m[-1].strip().strip("`") if m else None


def _list(raw):
    try:
        v = json.loads(raw)
        return [str(x).strip().strip("`") for x in v] if isinstance(v, list) else None
    except Exception:
        return [x.strip().strip("`'\" ") for x in raw.strip("[]").split(",") if x.strip()]


def grade(q, raw):
    out = {"parsed": raw}
    if raw is None:
        return {**out, "correct": False, "err": "no ANSWER line"}
    k, t = q["kind"], q["truth"]
    if k in ("def_line", "fake"):
        if raw.upper().startswith("NOT_FOUND"):
            return {**out, "correct": t == "NOT_FOUND"}
        m = re.search(r"\d+", raw)
        if not m:
            return {**out, "correct": False}
        v = int(m.group())
        if k == "fake":
            return {**out, "correct": False, "hallucinated": True}
        return {**out, "correct": v in q["accept"], "abs_err": abs(v - t), "within2": abs(v - t) <= 2}
    if k == "span":
        m = re.findall(r"\d+", raw)
        if len(m) < 2:
            return {**out, "correct": False}
        a, b = int(m[0]), int(m[1])
        return {**out, "correct": [a, b] == t, "start_ok": a == t[0], "end_ok": b == t[1],
                "within2": abs(a - t[0]) <= 2 and abs(b - t[1]) <= 2, "abs_err": abs(a - t[0]) + abs(b - t[1])}
    if k == "params":
        v = _list(raw) or []
        return {**out, "correct": v == t}
    if k in ("methods", "callers"):
        v = set(_list(raw) or [])
        tt = set(t)
        tp = len(v & tt)
        p = tp / len(v) if v else 0.0
        r = tp / len(tt) if tt else 0.0
        return {**out, "correct": v == tt, "precision": p, "recall": r, "invented": sorted(v - tt), "missed": sorted(tt - v)}
    if k == "quote":
        return {**out, "correct": raw.strip() == t, "loose": re.sub(r"\s+", "", raw) == re.sub(r"\s+", "", t)}
    return {**out, "correct": False}


# ------------------------------------------------------------------ run

class Ctx:
    def __init__(self, provider, model, line_numbers):
        self.settings = {"provider": provider, "model": model, "line_numbers": line_numbers,
                         "max_bulk_chars": 2_000_000, "max_tokens": 2000, "timeout": 300}
        self.llm = self

    def get_config(self, key, default=None):
        return self.settings.get(key, default)

    def complete(self, messages, **kw):
        from agent.auxiliary_client import call_llm, extract_content_or_reasoning
        r = call_llm(provider=kw.get("provider"), model=kw.get("model"), messages=messages,
                     temperature=kw.get("temperature"), max_tokens=kw.get("max_tokens"), timeout=kw.get("timeout"))

        class R:
            text = extract_content_or_reasoning(r)
            model = getattr(r, "model", "") or kw.get("model")
        return R()


def pick_files(corpus: Path, rng, buckets, per_bucket):
    files = []
    for p in corpus.rglob("*.py"):
        s = str(p)
        if any(x in s for x in ("/tests/", "/.venv/", "/node_modules/", "/test_", "/site-packages/")):
            continue
        try:
            n = sum(1 for _ in p.open(encoding="utf-8", errors="replace"))
            ast.parse(p.read_text(encoding="utf-8", errors="replace"))
        except Exception:
            continue
        files.append((p, n))
    chosen = {}
    for name, (lo, hi) in buckets.items():
        pool = sorted([p for p, n in files if lo <= n < hi])
        chosen[name] = rng.sample(pool, min(per_bucket, len(pool)))
    return chosen


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--provider", default="anthropic")
    ap.add_argument("--model", default="claude-haiku-4-5")
    ap.add_argument("--per-bucket", type=int, default=3)
    ap.add_argument("--buckets", default="S:400-1200,M:1200-3000,L:3000-20000")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--no-line-numbers", action="store_true")
    ap.add_argument("--kinds", default="")
    ap.add_argument("--out", default="")
    ap.add_argument("--fmt", choices=["pipe", "catn", "colon"], default="pipe")
    ap.add_argument("--per-file", default="", help="override counts, e.g. quote=6,def_line=0")
    args = ap.parse_args()

    import hermes_cli.main  # noqa: F401  CLI bootstrap: .env + credential pool
    shunt = load_plugin(args.fmt)
    shunt._ctx = Ctx(args.provider, args.model, not args.no_line_numbers)

    rng = random.Random(args.seed)
    buckets = {b.split(":")[0]: tuple(int(x) for x in b.split(":")[1].split("-")) for b in args.buckets.split(",")}
    per_file = dict(def_line=4, span=2, params=2, methods=1, callers=1, quote=2, fake=1)
    for kv in filter(None, args.per_file.split(",")):
        k, v = kv.split("=")
        per_file[k] = int(v)
    chosen = pick_files(Path(args.corpus).expanduser(), rng, buckets, args.per_bucket)
    questions = []
    for bucket, paths in chosen.items():
        for p in paths:
            for q in make_questions(p, random.Random(f"{args.seed}:{p}"), per_file):
                q["bucket"] = bucket
                questions.append(q)
    if args.kinds:
        keep = set(args.kinds.split(","))
        questions = [q for q in questions if q["kind"] in keep]
    print(f"{len(questions)} questions over {sum(len(v) for v in chosen.values())} files; model={args.model}", flush=True)
    for b, ps in chosen.items():
        for p in ps:
            print(f"  {b}: {p} ({sum(1 for _ in p.open(errors='replace'))} lines)", flush=True)

    tag = f"{args.model.replace('/', '_')}{'_nonum' if args.no_line_numbers else ''}{'' if args.fmt == 'pipe' else '_' + args.fmt}"
    out = Path(args.out or ROOT / "evals" / "results" / f"reader_{tag}.jsonl")
    out.parent.mkdir(parents=True, exist_ok=True)

    def run(q):
        t0 = time.time()
        try:
            text = shunt._bulk_read({"question": q["q"], "paths": [q["file"]]})
        except Exception as exc:
            text = f"ERROR {exc}"
        g = grade(q, parse_answer(text))
        return {**q, **g, "secs": round(time.time() - t0, 1), "reply_tail": (text or "")[-400:]}

    results = []
    with cf.ThreadPoolExecutor(args.workers) as ex, out.open("w") as fh:
        for i, r in enumerate(ex.map(run, questions), 1):
            results.append(r)
            fh.write(json.dumps(r) + "\n")
            fh.flush()
            if i % 10 == 0:
                print(f"  {i}/{len(questions)}", flush=True)
    print(f"wrote {out}")
    summarize(results)


def summarize(results):
    by = defaultdict(list)
    for r in results:
        by[("kind", r["kind"])].append(r)
        by[("bucket", r["bucket"])].append(r)
        if r["pos"] != "n/a":
            by[("pos", r["pos"])].append(r)
    print("\n== accuracy ==")
    for key in sorted(by):
        rs = by[key]
        acc = sum(r["correct"] for r in rs) / len(rs)
        extra = ""
        if key == ("kind", "def_line") or key == ("kind", "span"):
            extra = f"  within±2: {sum(bool(r.get('within2')) for r in rs) / len(rs):.0%}"
        if key[1] in ("methods", "callers"):
            p = sum(r.get("precision", 0) for r in rs) / len(rs)
            rc = sum(r.get("recall", 0) for r in rs) / len(rs)
            extra = f"  precision {p:.0%} recall {rc:.0%}"
        if key == ("kind", "quote"):
            extra = f"  whitespace-insensitive: {sum(bool(r.get('loose')) for r in rs) / len(rs):.0%}"
        print(f"{key[0]:>6} {key[1]:<9} n={len(rs):<4} exact {acc:.0%}{extra}")
    allacc = sum(r["correct"] for r in results) / len(results)
    print(f"overall n={len(results)} exact {allacc:.0%}; no-answer {sum(r['parsed'] is None for r in results)}")


if __name__ == "__main__":
    main()