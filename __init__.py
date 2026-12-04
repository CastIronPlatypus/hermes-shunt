"""shunt: route large-file reads to a cheap model.

Hermes port of spotify/portal-ai-plugins ``shunt``. Three layers:

1. ``pre_tool_call`` gate: raw reads of files over ``min_lines`` are blocked across read_file,
   terminal readers (cat/less/sed/awk/python -c/redirects...) and execute_code literal paths.
2. ``bulk_read`` tool: sends the files + a question to a cheap model (the ``shunt`` auxiliary
   task, ``auxiliary.shunt.provider/model``) and returns only its answer.
3. Earned access: once bulk_read covered a file, ranged reads (<= ``max_range`` lines) are allowed
   so the agent can get exact text for edits.

Settings live under ``plugins.entries.shunt.settings`` (see plugin.yaml ``config_schema``; edit in
the Desktop Plugins hub or ``hermes plugins config shunt``). ``/shunt`` toggles it in-session.
Kill switches: ``SHUNT_DISABLE=1`` or the file ``$HERMES_HOME/shunt.off``.

Not a sandbox: terminal/execute_code are Turing-complete, so a determined model can get around it.
"""

from __future__ import annotations

import fnmatch
import json
import logging
import os
import re
import shlex
import threading
from pathlib import Path
from typing import Any, Optional

logger = logging.getLogger(__name__)

DEFAULTS: dict[str, Any] = {
    "mode": "enforce",
    "min_lines": 350,
    "max_range": 200,
    "require_bulk_read_first": True,
    "gate_read_file": True,
    "gate_terminal": True,
    "gate_execute_code": True,
    "gate_search": True,
    "max_search_context": 5,
    "exempt_paths": [],
    "provider": "",
    "model": "",
    "max_tokens": 4000,
    "temperature": 0.2,
    "timeout": 180,
    "max_bulk_chars": 600_000,
    "line_numbers": True,
    "analyst_instructions": "",
}

DEFAULT_SYSTEM = (
    "You are a precise code analyst. Read the provided files and answer the question concisely. "
    "Output structured bullets only. No greetings, no preambles, no summaries. Lead every bullet "
    "with the exact name, type, or line number (file:line). Use nested bullets for details. "
    "Quote code verbatim only when the question asks for exact text. Skip anything not asked for."
)

_ctx: Any = None
_earned: set[str] = set()  # resolved paths bulk_read has covered (this process)
_lock = threading.Lock()
_task = threading.local()  # task_id of the call being gated, for cwd resolution
_stats = {"blocked": 0, "warned": 0, "clamped": 0, "bulk_reads": 0, "bulk_chars": 0}


# ---------------------------------------------------------------- settings

def _cfg(key: str) -> Any:
    default = DEFAULTS[key]
    value = default
    if _ctx is not None:
        try:
            value = _ctx.get_config(key, default)
        except Exception:
            value = default
    if value is None or (isinstance(default, (int, float)) and not isinstance(default, bool)
                         and not isinstance(value, (int, float))):
        try:
            value = type(default)(value) if value is not None else default
        except (TypeError, ValueError):
            value = default
    if isinstance(default, bool) and not isinstance(value, bool):
        value = str(value).lower() in {"1", "true", "yes", "on"}
    return value


def _env_int(name: str) -> Optional[int]:
    try:
        return max(1, int(os.environ[name]))
    except (KeyError, ValueError):
        return None


def _min_lines() -> int:
    return _env_int("SHUNT_MIN_LINES") or max(1, int(_cfg("min_lines")))


def _max_range() -> int:
    return _env_int("SHUNT_MAX_RANGE") or max(1, int(_cfg("max_range")))


def _hermes_home() -> Path:
    try:
        from hermes_constants import get_hermes_home
        return Path(get_hermes_home())
    except Exception:
        return Path(os.environ.get("HERMES_HOME", Path.home() / ".hermes"))


def _mode() -> str:
    if os.environ.get("SHUNT_DISABLE", "").lower() in {"1", "true", "yes", "on"}:
        return "off"
    if (_hermes_home() / "shunt.off").exists():
        return "off"
    mode = str(_cfg("mode") or "enforce").lower()
    return mode if mode in {"enforce", "warn", "off"} else "enforce"


# ---------------------------------------------------------------- paths

def _resolve(path: str, cwd: Optional[str] = None) -> Optional[Path]:
    """Resolve like read_file: relative to the session's task cwd, not the process cwd."""
    if not path or not isinstance(path, str) or path.startswith("-") or "\x00" in path:
        return None
    try:
        p = Path(os.path.expandvars(os.path.expanduser(path)))
        if not p.is_absolute():
            if cwd:
                p = Path(os.path.expanduser(cwd)) / p
            else:
                p = Path(_session_cwd()) / p
        return p.resolve() if p.is_file() else None
    except (OSError, ValueError):
        return None


def _session_cwd() -> str:
    """The session's live working dir (follows `cd` in terminal), falling back to the public
    ctx.session_cwd() and finally the process cwd."""
    try:  # private seam, but the only one that tracks the live terminal cwd per task
        from tools.file_tools import _resolve_path_for_task
        return str(_resolve_path_for_task(".", getattr(_task, "id", None) or "default"))
    except Exception:
        pass
    try:
        if _ctx is not None:
            cwd = _ctx.session_cwd()
            if cwd:
                return cwd
    except Exception:
        pass
    return os.getcwd()


def _line_count(p: Path) -> int:
    try:
        with p.open("rb") as fh:
            return sum(chunk.count(b"\n") for chunk in iter(lambda: fh.read(1 << 20), b""))
    except OSError:
        return 0


def _exempt(p: Path) -> bool:
    globs = _cfg("exempt_paths") or []
    if isinstance(globs, str):
        globs = [g.strip() for g in globs.split(",") if g.strip()]
    full, name = str(p), p.name
    return any(fnmatch.fnmatch(full, g) or fnmatch.fnmatch(name, g) for g in globs if isinstance(g, str))


def _large(path: str, cwd: Optional[str] = None) -> Optional[tuple[Path, int]]:
    p = _resolve(path, cwd)
    if p is None or _exempt(p):
        return None
    n = _line_count(p)
    return (p, n) if n > _min_lines() else None


def _earned_ok(p: Path) -> bool:
    return not _cfg("require_bulk_read_first") or str(p) in _earned


# ---------------------------------------------------------------- verdicts

def _advice() -> str:
    return (
        "Use the `bulk_read` tool instead: bulk_read(question=\"what you need to know\", "
        "paths=[...]). A cheaper model reads the file(s) and answers. After bulk_read has covered "
        f"a file you may read it with offset+limit (max {_max_range()} lines) to get exact text "
        "for edits. search_files with a narrow pattern is also fine."
    )


def _block(reason: str) -> dict[str, str]:
    return {"action": "block", "message": f"shunt: {reason}\n\n{_advice()}"}


# warn mode: remember the reason per tool_call so transform_tool_result can append it
_pending_warn: dict[str, str] = {}


def _verdict(reason: str, tool_call_id: str) -> Optional[dict]:
    if _mode() == "warn":
        _stats["warned"] += 1
        if tool_call_id:
            _pending_warn[tool_call_id] = reason
        return None
    _stats["blocked"] += 1
    return _block(reason)


def _clamp(args: dict) -> dict:
    _stats["clamped"] += 1
    return {"action": "modify", "args": args}


# ---------------------------------------------------------------- read_file

def _gate_read_file(args: dict, tcid: str) -> Optional[dict]:
    hit = _large(args.get("path", ""))
    if not hit:
        return None
    p, n = hit
    offset, limit = args.get("offset"), args.get("limit")
    whole = offset in (None, "", 0, 1) and limit in (None, "")
    if not _earned_ok(p):
        return _verdict(f"{p} is {n} lines (threshold {_min_lines()}) and hasn't been bulk_read yet.", tcid)
    if whole:
        return _verdict(f"{p} is {n} lines. Read a specific range (offset + limit), not the whole file.", tcid)
    try:
        lim = int(limit) if limit not in (None, "") else _max_range() + 1
    except (TypeError, ValueError):
        lim = _max_range() + 1
    if lim > _max_range() and _mode() == "enforce":
        return _clamp({"limit": _max_range()})
    return None


# ---------------------------------------------------------------- search_files

def _gate_search_files(args: dict, tcid: str) -> Optional[dict]:
    try:
        ctx = int(args.get("context") or 0)
    except (TypeError, ValueError):
        return None
    cap = int(_cfg("max_search_context"))
    if ctx > cap and _mode() == "enforce":
        return _clamp({"context": cap})
    return None


# ---------------------------------------------------------------- terminal

_READER_CMDS = {
    "cat", "tac", "less", "more", "most", "bat", "batcat", "nl", "sed", "awk", "gawk", "mawk", "cut",
    "strings", "xxd", "od", "hexdump", "base64", "view", "vim", "vi", "nvim", "emacs", "nano",
    "python", "python3", "perl", "ruby", "node", "deno", "bun", "pr", "fold", "column", "paste",
    "rev", "tee", "jq", "yq", "sort", "uniq", "iconv", "dd", "cp", "install", "rsync", "diff",
}
_WRAPPERS = {"sudo", "command", "exec", "env", "nice", "time", "xargs", "nohup", "stdbuf", "timeout"}
_HEAD_TAIL = {"head", "tail"}
_SEARCH_CMDS = {"grep", "rg", "ag", "egrep", "fgrep", "ack"}
_CTX_FLAG = re.compile(r"^-(?:[ABC]|-context|-after-context|-before-context)=?(\d*)$")
_SEGMENT_SPLIT = re.compile(r"\|\||&&|[|;&\n]|\$\(|`")
_SED_RANGE = re.compile(r"^(\d+)\s*(?:,\s*(\d+|\+\d+))?\s*p$")


def _head_tail_n(tokens: list[str]) -> Optional[int]:
    """Explicit line count of a head/tail invocation, or None (default 10 lines)."""
    for i, t in enumerate(tokens):
        m = re.match(r"^-(?:n)?(\d+)$", t) or re.match(r"^--lines=\+?(\d+)$", t) or re.match(r"^-n\+?(\d+)$", t)
        if m:
            return int(m.group(1))
        if t in ("-n", "--lines", "-c", "--bytes") and i + 1 < len(tokens):
            v = tokens[i + 1].lstrip("+-")
            return int(v) if v.isdigit() else 10**9
    return None


def _sed_range_len(tokens: list[str]) -> Optional[int]:
    """Line count of a plain `sed -n 'A,Bp'` print, else None."""
    if "-n" not in tokens and "--quiet" not in tokens:
        return None
    for t in tokens:
        m = _SED_RANGE.match(t.strip())
        if m:
            a, b = int(m.group(1)), m.group(2)
            if b is None:
                return 1
            return int(b[1:]) + 1 if b.startswith("+") else max(0, int(b) - a + 1)
    return None


def _files_in(tokens: list[str], cwd: Optional[str]) -> Optional[tuple[Path, int]]:
    candidates = list(tokens)
    for t in tokens:  # inline code: python -c "open('x')" etc.
        candidates += re.findall(r"""['"]([^'"\s]+)['"]""", t)
    for t in candidates:
        hit = _large(t, cwd)
        if hit:
            return hit
    return None


def _gate_terminal(args: dict, tcid: str) -> Optional[dict]:
    cmd = args.get("command")
    if not isinstance(cmd, str) or not cmd.strip():
        return None
    cwd = args.get("workdir") or None
    for m in re.finditer(r"(?<![<\d])<\s*([^\s<>|;&()]+)", cmd):  # input redirect: tool < big.py
        hit = _large(m.group(1).strip("'\""), cwd)
        if hit:
            return _verdict(f"input redirect from {hit[0]} ({hit[1]} lines).", tcid)
    gate_search = _cfg("gate_search")
    max_ctx = int(_cfg("max_search_context"))
    for seg in _SEGMENT_SPLIT.split(cmd):
        try:
            tokens = shlex.split(seg, posix=True)
        except ValueError:
            tokens = seg.split()
        while tokens and (re.match(r"^\w+=", tokens[0]) or os.path.basename(tokens[0]) in _WRAPPERS):
            tokens.pop(0)
        if not tokens:
            continue
        prog, rest = os.path.basename(tokens[0]), tokens[1:]
        if prog in _SEARCH_CMDS:
            if not gate_search:
                continue
            for i, t in enumerate(rest):
                m = _CTX_FLAG.match(t)
                if m:
                    val = m.group(1) or (rest[i + 1] if i + 1 < len(rest) else "0")
                    if val.isdigit() and int(val) > max_ctx:
                        return _verdict(f"`{prog}` with {val} lines of context is a bulk read in disguise.", tcid)
            continue
        ranged: Optional[int] = None
        if prog in _HEAD_TAIL:
            ranged = _head_tail_n(rest)
            ranged = 10 if ranged is None else ranged
        elif prog == "sed":
            ranged = _sed_range_len(rest)
        elif prog not in _READER_CMDS:
            continue
        hit = _files_in(rest, cwd)
        if not hit:
            continue
        p, n = hit
        if ranged is not None and ranged <= _max_range():
            if prog in _HEAD_TAIL and ranged <= 50:
                continue  # a peek at the top/bottom is always fine
            if _earned_ok(p):
                continue
            return _verdict(f"ranged `{prog}` on {p} ({n} lines) before bulk_read.", tcid)
        return _verdict(f"`{prog}` on {p} ({n} lines).", tcid)
    return None


# ---------------------------------------------------------------- execute_code

_PY_READ = re.compile(r"\b(open|read_text|read_bytes|read_file|readlines|loadtxt|read_csv|io\.open|codecs\.open)\s*\(")
_PY_STR = re.compile(r"""(?:[rbfu]{0,2})(['"])([^'"\n]{1,512})\1""")


def _gate_execute_code(args: dict, tcid: str) -> Optional[dict]:
    code = args.get("code")
    if not isinstance(code, str) or not _PY_READ.search(code):
        return None
    for m in _PY_STR.finditer(code):
        hit = _large(m.group(2))
        if hit:
            return _verdict(f"execute_code reads {hit[0]} ({hit[1]} lines).", tcid)
    return None


_GATES = {
    "read_file": ("gate_read_file", _gate_read_file),
    "search_files": ("gate_search", _gate_search_files),
    "terminal": ("gate_terminal", _gate_terminal),
    "execute_code": ("gate_execute_code", _gate_execute_code),
}


def _on_pre_tool_call(tool_name: str = "", args: Any = None, task_id: str = "",
                      tool_call_id: str = "", **_: Any) -> Optional[dict]:
    spec = _GATES.get(tool_name)
    if spec is None or not isinstance(args, dict):
        return None
    try:
        if _mode() == "off" or not _cfg(spec[0]):
            return None
        _task.id = task_id
        return spec[1](args, tool_call_id)
    except Exception:  # a heuristic must never break the agent loop
        logger.debug("shunt gate %s failed", tool_name, exc_info=True)
        return None


def _on_transform_tool_result(tool_name: str = "", result: Any = None, tool_call_id: str = "",
                              **_: Any) -> Optional[str]:
    reason = _pending_warn.pop(tool_call_id, None) if tool_call_id else None
    if not reason or not isinstance(result, str):
        return None
    return f"{result}\n\n---\n⚠️ shunt (warn mode): {reason} This read was expensive. {_advice()}"


# ---------------------------------------------------------------- bulk_read tool

def _schema() -> dict:
    return {
        "name": "bulk_read",
        "description": (
            "Read one or more (large) files with a cheaper model and get back only its answer to "
            "your question. Use this instead of read_file/cat for any file over a few hundred "
            "lines, or to survey several files at once. Ask specific questions (e.g. 'list every "
            "exported function with its line number', 'where is X validated, give file:line'). "
            "After bulk_read covers a file you may read_file it with offset+limit for exact edit text."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "question": {"type": "string", "description": "What you need to know from the files."},
                "paths": {"type": "array", "items": {"type": "string"}, "description": "File paths to read."},
            },
            "required": ["question", "paths"],
        },
    }


def _bulk_read(args: dict, task_id: str = "", **_: Any) -> str:
    _task.id = task_id
    question = str((args or {}).get("question") or "")
    paths = (args or {}).get("paths") or []
    if isinstance(paths, str):
        paths = [paths]
    if not question.strip() or not paths:
        return json.dumps({"error": "question and paths are required"})
    cap = int(_cfg("max_bulk_chars"))
    numbered = _cfg("line_numbers")
    resolved, parts, total = [], [], 0
    for raw in paths:
        p = _resolve(str(raw))
        if p is None:
            return json.dumps({"error": f"file not found or unreadable: {raw}"})
        try:
            text = p.read_text(encoding="utf-8", errors="replace")
        except OSError as exc:
            return json.dumps({"error": f"cannot read {raw}: {exc}"})
        body = "\n".join(f"{i}|{line}" for i, line in enumerate(text.splitlines(), 1)) if numbered else text
        total += len(body)
        if total > cap:
            return json.dumps({"error": f"files exceed {cap} chars; split into smaller bulk_read calls"})
        parts.append(f'<file path="{p}">\n{body}\n</file>')
        resolved.append(p)
    if _ctx is None:
        return json.dumps({"error": "shunt plugin context unavailable"})
    messages = [
        {"role": "system", "content": str(_cfg("analyst_instructions") or "").strip() or DEFAULT_SYSTEM},
        {"role": "user", "content": "\n\n".join(parts) + f"\n\nQuestion: {question}"},
    ]
    call = dict(task="shunt", purpose="shunt bulk_read", temperature=float(_cfg("temperature")),
                max_tokens=int(_cfg("max_tokens")), timeout=float(_cfg("timeout")))
    override = {k: str(_cfg(k) or "").strip() for k in ("provider", "model")}
    override = {k: v for k, v in override.items() if v}
    note = ""
    try:
        try:
            resp = _ctx.llm.complete(messages, **call, **override)
        except PermissionError as exc:  # PluginLlmTrustError: override not opted in
            if not override:
                raise
            note = f" (model/provider setting ignored: {exc} Fell back to auxiliary.shunt.)"
            logger.warning("shunt: %s", exc)
            resp = _ctx.llm.complete(messages, **call)
        answer = (resp.text or "").strip()
    except Exception as exc:
        logger.warning("shunt bulk_read failed: %s", exc)
        return json.dumps({"error": f"bulk_read model call failed: {exc}. Fall back to ranged read_file."})
    with _lock:
        _earned.update(str(p) for p in resolved)
        _stats["bulk_reads"] += 1
        _stats["bulk_chars"] += total
    model = getattr(resp, "model", "") or "auxiliary.shunt"
    return f"[bulk_read via {model}{note} over {len(resolved)} file(s), {total:,} chars sent to the cheap model instead of the main context]\n{answer}"


# ---------------------------------------------------------------- /shunt command

def _status() -> str:
    s = _stats
    return (
        f"shunt: mode={_mode()} threshold={_min_lines()} lines, max range={_max_range()}, "
        f"require bulk_read first={_cfg('require_bulk_read_first')}, "
        f"model={_cfg('model') or 'auxiliary.shunt'}\n"
        f"this process: {s['blocked']} blocked, {s['warned']} warned, {s['clamped']} clamped, "
        f"{s['bulk_reads']} bulk_reads ({s['bulk_chars']:,} chars, ~{s['bulk_chars'] // 4:,} tokens "
        f"kept out of the main model), {len(_earned)} files unlocked"
    )


def _command(raw_args: str = "", **_: Any) -> str:
    arg = (raw_args or "").strip().lower()
    if arg in {"", "status", "stats"}:
        return _status()
    if arg in {"on", "enforce", "warn", "off"}:
        mode = "enforce" if arg == "on" else arg
        if _ctx is None:
            return "shunt: plugin context unavailable"
        _ctx.set_config("mode", mode)
        return f"shunt: mode set to {mode}" + (
            " (note: $HERMES_HOME/shunt.off or SHUNT_DISABLE still forces off)" if _mode() != mode else "")
    if arg == "reset":
        with _lock:
            _earned.clear()
        return "shunt: cleared unlocked files"
    return "usage: /shunt [status|on|warn|off|reset]"


def register(ctx) -> None:
    global _ctx
    _ctx = ctx
    ctx.register_hook("pre_tool_call", _on_pre_tool_call)
    ctx.register_hook("transform_tool_result", _on_transform_tool_result)
    try:
        ctx.register_auxiliary_task(
            "shunt", display_name="Shunt bulk reader",
            description="Cheap model that reads large files for the bulk_read tool and answers questions about them.",
        )
    except Exception:
        logger.debug("shunt: aux task registration failed", exc_info=True)
    schema = _schema()
    ctx.register_tool(
        name="bulk_read", toolset="shunt", schema=schema, handler=_bulk_read,
        description=schema["description"], emoji="🔀",
    )
    ctx.register_command("shunt", _command, description="Shunt status / mode (on|warn|off|reset)",
                         args_hint="[status|on|warn|off|reset]")