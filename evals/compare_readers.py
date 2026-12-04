"""Compare reader_accuracy runs side by side, with lenient normalization of name formatting.

    python evals/compare_readers.py evals/results/reader_*.jsonl
"""
import json
import sys
from collections import defaultdict
from pathlib import Path


def norm(names):
    return {str(n).split(".")[-1].strip("`'\" ()") for n in (names or [])}


def lenient(r):
    k = r["kind"]
    if k in ("methods", "callers") and r["parsed"] is not None:
        from reader_accuracy import _list  # noqa
        got = norm(_list(r["parsed"]))
        return got == norm(r["truth"])
    if k == "params" and r["parsed"] is not None:
        from reader_accuracy import _list  # noqa
        got = [x for x in (_list(r["parsed"]) or [])]
        t = r["truth"]
        return got == t or (got[:1] in (["self"], ["cls"]) and got[1:] == t)
    return bool(r["correct"])


def main(paths):
    sys.path.insert(0, str(Path(__file__).parent))
    runs = {Path(p).stem.replace("reader_", ""): [json.loads(l) for l in open(p)] for p in paths}
    keys = sorted({(r["kind"]) for rs in runs.values() for r in rs})
    names = list(runs)
    print(f"{'':<12}" + "".join(f"{n:>22}" for n in names))
    rows = [("kind", k) for k in keys] + [("bucket", b) for b in ("S", "M", "L")] + [("pos", p) for p in ("begin", "middle", "end")]
    for field, val in rows:
        cells = []
        for n in names:
            rs = [r for r in runs[n] if r.get(field) == val]
            cells.append(f"{sum(lenient(r) for r in rs) / len(rs):>6.0%} (n={len(rs)})" if rs else "-")
        print(f"{field[:1]}:{val:<10}" + "".join(f"{c:>22}" for c in cells))
    print(f"{'OVERALL':<12}" + "".join(f"{sum(lenient(r) for r in runs[n]) / len(runs[n]):>22.0%}" for n in names))
    print("\nline-number errors (def_line/span), any run:")
    for n in names:
        bad = [r for r in runs[n] if r["kind"] in ("def_line", "span") and not r["correct"]]
        print(f"  {n}: " + "; ".join(f"{Path(r['file']).name} truth={r['truth']} got={r['parsed']}" for r in bad))


if __name__ == "__main__":
    main(sys.argv[1:])
