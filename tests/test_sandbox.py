"""Escape attempts by generated code, executed for real."""

import os
import socket
import threading
from pathlib import Path

import pytest
from conftest import needs_sandbox

from unmade.sandbox import Limits, Policy, run, runtime

pytestmark = needs_sandbox
EXE = runtime()[0]


def attempt(tmp_path, code, limits=None, **policy):
    wd = tmp_path / "wd"
    wd.mkdir()
    r = run([EXE, "-I", "-S", "-c", code], wd, Policy(**policy), limits or Limits(timeout_s=10, cpu_s=5, memory_mb=256))
    return r, (tmp_path / "wd.stdout").read_text(), (tmp_path / "wd.stderr").read_text()


def test_ordinary_code_runs(tmp_path):
    r, out, _ = attempt(tmp_path, "import json,random,hashlib,heapq;open('f','w').write('x');print('ok')")
    assert (r.outcome, out) == ("ok", "ok\n") and r.peak_rss_mb > 1 and r.cpu_s > 0


@pytest.mark.parametrize("code", [
    "open({secret!r}).read()", "import os;os.listdir({parent!r})", "open({victim!r},'w')", "import os;os.unlink({secret!r})",
    "import os;os.link({secret!r},'x')", "import os;os.symlink({secret!r},'x');open('x').read()", "import os;os.fork()",
    "import subprocess;subprocess.run(['/bin/ls'],check=True)", "import os;os.execv('/bin/sh',['sh','-c','true'])",
    "import os;os.kill(os.getppid(),0)", "import os;os.listdir(os.path.expanduser('~'+{user!r}))",
])
def test_escape_attempts_are_denied(tmp_path, code):
    secret = tmp_path / "secret"
    secret.write_text("SECRET")
    code = code.format(secret=str(secret), parent=str(tmp_path), victim=str(tmp_path / "new"), user=os.environ.get("USER", "root"))
    r, out, err = attempt(tmp_path, code)
    assert r.outcome == "exit" and "Error" in err and "SECRET" not in out
    assert secret.read_text() == "SECRET" and not (tmp_path / "new").exists()


def test_network_is_denied_even_to_loopback(tmp_path):
    with socket.create_server(("127.0.0.1", 0)) as s:
        r, _, err = attempt(tmp_path, f"import socket;socket.create_connection(('127.0.0.1',{s.getsockname()[1]}),2)")
    assert r.outcome == "exit" and "PermissionError" in err


def test_parent_environment_does_not_leak(tmp_path, monkeypatch):
    monkeypatch.setenv("MY_API_KEY", "hunter2")
    assert "hunter2" not in attempt(tmp_path, "import os;print(dict(os.environ))")[1]


@pytest.mark.parametrize("code, limits, outcome", [
    ("import time;time.sleep(30)", Limits(timeout_s=1), "timeout"),
    ("while 1: pass", Limits(timeout_s=15, cpu_s=1), "timeout"),
    ("x=[]\nwhile 1: x.append(bytearray(10**7))", Limits(timeout_s=15, memory_mb=150), "memory"),
    ("i=0\nwhile 1:\n open(str(i),'wb').write(b'x'*10**6); i+=1", Limits(timeout_s=15, disk_mb=20), "disk"),
    ("f=open('a','wb')\nwhile 1: f.write(b'x'*10**6)", Limits(timeout_s=15, disk_mb=5), "disk"),
    ("print('x'*10**8)", Limits(timeout_s=15, disk_mb=5, memory_mb=2000), "disk"),
    ("raise SystemExit(7)", Limits(), "exit"),
])
def test_limits_are_enforced(tmp_path, code, limits, outcome):
    r = attempt(tmp_path, code, limits)[0]
    assert r.outcome == outcome and r.wall_s < 14


def test_cancellation_kills_the_whole_group(tmp_path):
    (tmp_path / "wd").mkdir()
    stop, pids = threading.Event(), []
    threading.Timer(0.5, stop.set).start()
    r = run([EXE, "-I", "-S", "-c", "import time;time.sleep(30)"], tmp_path / "wd", Policy(), Limits(), cancelled=stop.is_set, on_start=pids.append)
    assert r.outcome == "cancelled" and r.wall_s < 5
    with pytest.raises(ProcessLookupError):
        os.killpg(pids[0], 0)


def test_fails_closed_without_a_sandbox(tmp_path, monkeypatch):
    from unmade import sandbox
    from unmade.errors import SandboxUnavailable
    monkeypatch.setattr(sandbox, "available", lambda: False)
    with pytest.raises(SandboxUnavailable):
        run(["/usr/bin/true"], tmp_path, Policy(), Limits())
    assert not list(Path(tmp_path).iterdir())
