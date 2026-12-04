"""Gate tests for hermes-shunt. Runs without Hermes installed (settings via a fake ctx)."""

import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("shunt", ROOT / "__init__.py")
shunt = importlib.util.module_from_spec(spec)
sys.modules["shunt"] = shunt
spec.loader.exec_module(shunt)


class FakeCtx:
    def __init__(self, **settings):
        self.settings = settings

    def get_config(self, key, default=None):
        return self.settings.get(key, default)

    def set_config(self, key, value):
        self.settings[key] = value


@pytest.fixture
def files(tmp_path, monkeypatch):
    big = tmp_path / "big.py"
    big.write_text("x = 1\n" * 1000)
    small = tmp_path / "small.py"
    small.write_text("x = 1\n" * 10)
    doc = tmp_path / "notes.md"
    doc.write_text("line\n" * 1000)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "home"))
    monkeypatch.delenv("SHUNT_DISABLE", raising=False)
    shunt._ctx = FakeCtx()
    shunt._earned.clear()
    return big, small, doc


def act(tool, args, tcid="t1"):
    r = shunt._on_pre_tool_call(tool, args, task_id="", tool_call_id=tcid)
    return (r or {}).get("action", "allow")


def test_read_file(files):
    big, small, _ = files
    assert act("read_file", {"path": str(big)}) == "block"
    assert act("read_file", {"path": "big.py"}) == "block"  # relative path
    assert act("read_file", {"path": str(small)}) == "allow"
    # Spotify's rule: a targeted read (offset/limit) goes straight through
    assert act("read_file", {"path": str(big), "offset": 100, "limit": 50}) == "allow"
    r = shunt._on_pre_tool_call("read_file", {"path": str(big), "offset": 1, "limit": 900})
    assert r == {"action": "modify", "args": {"limit": 200}}


def test_read_file_require_bulk_read_first(files):
    big, _, _ = files
    shunt._ctx = FakeCtx(require_bulk_read_first=True)
    assert act("read_file", {"path": str(big), "offset": 100, "limit": 50}) == "block"  # not earned
    shunt._earned.add(str(big.resolve()))
    assert act("read_file", {"path": str(big)}) == "block"  # whole file still blocked
    assert act("read_file", {"path": str(big), "offset": 100, "limit": 50}) == "allow"


@pytest.mark.parametrize("cmd,expected", [
    # Same rules as Spotify's check-bash-read
    ("cat big.py", "block"),
    ("cat -n big.py", "block"),
    ("head -20 big.py", "block"),
    ("tail big.py", "block"),
    ("less big.py", "block"),
    ("more big.py", "block"),
    ("cat small.py", "allow"),
    ("cat big.py | grep x", "allow"),  # piped = targeted
    ("cat big.py > out.txt", "allow"),  # redirect = not into context
    ("sed -n 1,9000p big.py", "allow"),  # not gated
    ("python3 -c \"print(open('big.py').read())\"", "allow"),  # not gated
    ("grep -C 50 x big.py", "allow"),  # not gated
    ("wc -l big.py", "allow"),
    ("ls -la", "allow"),
])
def test_terminal(files, cmd, expected):
    assert act("terminal", {"command": cmd}) == expected


def test_execute_code_and_search_not_gated(files):
    assert act("execute_code", {"code": "print(open('big.py').read())"}) == "allow"
    assert shunt._on_pre_tool_call("search_files", {"pattern": "x", "context": 40}) is None


def test_settings(files, tmp_path):
    big, _, doc = files
    shunt._ctx = FakeCtx(min_lines=5000)
    assert act("read_file", {"path": str(big)}) == "allow"
    shunt._ctx = FakeCtx(exempt_paths=["*.md"])
    assert act("read_file", {"path": str(doc)}) == "allow"
    assert act("read_file", {"path": str(big)}) == "block"
    shunt._ctx = FakeCtx(gate_terminal=False)
    assert act("terminal", {"command": "cat big.py"}) == "allow"
    shunt._ctx = FakeCtx(require_bulk_read_first=False)
    assert act("read_file", {"path": str(big), "offset": 10, "limit": 20}) == "allow"
    shunt._ctx = FakeCtx(mode="off")
    assert act("read_file", {"path": str(big)}) == "allow"


def test_warn_mode(files):
    big, _, _ = files
    shunt._ctx = FakeCtx(mode="warn")
    assert act("read_file", {"path": str(big)}, tcid="w1") == "allow"
    out = shunt._on_transform_tool_result("read_file", result="content", tool_call_id="w1")
    assert out.startswith("content") and "warn mode" in out
    assert shunt._on_transform_tool_result("read_file", result="content", tool_call_id="w1") is None


def test_kill_switches(files, tmp_path, monkeypatch):
    big, _, _ = files
    monkeypatch.setenv("SHUNT_DISABLE", "1")
    assert act("read_file", {"path": str(big)}) == "allow"
    monkeypatch.delenv("SHUNT_DISABLE")
    home = tmp_path / "home"
    home.mkdir()
    (home / "shunt.off").touch()
    assert act("read_file", {"path": str(big)}) == "allow"


def test_command(files):
    assert "mode=enforce" in shunt._command("")
    assert "warn" in shunt._command("warn")
    assert shunt._ctx.settings["mode"] == "warn"
    shunt._command("on")
    assert shunt._ctx.settings["mode"] == "enforce"
    assert "usage" in shunt._command("bogus")


def test_bulk_read_validation(files):
    assert "required" in shunt._bulk_read({"question": "", "paths": []})
    assert "not found" in shunt._bulk_read({"question": "q", "paths": ["nope.py"]})

class FakeResp:
    def __init__(self, model):
        self.text, self.model = "- answer", model


class FakeLlm:
    def __init__(self, trusted):
        self.trusted, self.calls = trusted, []

    def complete(self, messages, **kw):
        self.calls.append(kw)
        if ("model" in kw or "provider" in kw) and not self.trusted:
            raise PermissionError("not trusted")
        return FakeResp(kw.get("model", "aux-default"))


def test_bulk_read_model_setting(files):
    big, _, _ = files
    ctx = FakeCtx(model="cheap-1", provider="openrouter")
    ctx.llm = FakeLlm(trusted=True)
    shunt._ctx = ctx
    out = shunt._bulk_read({"question": "q", "paths": [str(big)]})
    assert out.startswith("[bulk_read via cheap-1 over")
    assert ctx.llm.calls[0]["provider"] == "openrouter" and ctx.llm.calls[0]["task"] == "shunt"
    assert str(big.resolve()) in shunt._earned


def test_bulk_read_model_setting_untrusted_falls_back(files):
    big, _, _ = files
    ctx = FakeCtx(model="cheap-1")
    ctx.llm = FakeLlm(trusted=False)
    shunt._ctx = ctx
    out = shunt._bulk_read({"question": "q", "paths": [str(big)]})
    assert "aux-default" in out and "ignored" in out
    assert "model" not in ctx.llm.calls[1]


def test_bulk_read_no_override(files):
    big, _, _ = files
    ctx = FakeCtx()
    ctx.llm = FakeLlm(trusted=False)
    shunt._ctx = ctx
    assert "aux-default" in shunt._bulk_read({"question": "q", "paths": [str(big)]})
    assert "model" not in ctx.llm.calls[0]