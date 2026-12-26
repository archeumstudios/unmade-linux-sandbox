"""What only the Linux sandbox has to stop, attacked for real. The shared escape tests in test_sandbox.py run on Linux as well."""

import os
import sys

import pytest
from conftest import needs_sandbox
from test_sandbox import attempt

from unmade import confine, sandbox

linux = pytest.mark.skipif(sys.platform != "linux", reason="needs Linux")
CALL = """import ctypes, os
L = ctypes.CDLL(None, use_errno=True)
def sc(*a):
    r = L.syscall(*map(ctypes.c_long, a))
    return r if r >= 0 else -ctypes.get_errno()
"""


def number(name):
    return {**confine.DENY, "clone": confine.CLONE, "clone3": confine.CLONE3, **confine.SELF_ONLY}[name][confine.ARCH[os.uname().machine][0]]


def emulate(code, machine, nr, arg0=0):
    """A classic-BPF interpreter for the filter, so both architectures' rules are checked on any computer."""
    data = {0: nr, 4: confine.ARCH[machine][1], 16: arg0 & 0xFFFFFFFF}
    pc = acc = 0
    while True:
        op, jt, jf, k = code[pc]
        pc += 1
        if op == 0x20:
            acc = data[k]
        elif op == 0x06:
            return {0x7FFF0000: "allow", 0x80000000: "kill"}.get(k) or k & 0xFFFF
        else:
            hit = {0x15: acc == k, 0x25: acc > k, 0x45: bool(acc & k)}[op]
            pc += jt if hit else jf


@pytest.mark.parametrize("machine", ["x86_64", "aarch64"])
@pytest.mark.parametrize("fork", [False, True])
def test_filter_logic_on_both_architectures(machine, fork):
    code, col = confine.program(machine, 77, fork), confine.ARCH[machine][0]
    ask = lambda nr, arg=0: emulate(code, machine, nr, arg)
    assert len(code) < 4096 and all(jt < 256 and jf < 256 for _, jt, jf, _ in code)
    must = {"socket", "connect", "ptrace", "process_vm_writev", "unshare", "setns", "mount", "bpf", "io_uring_setup", "pidfd_getfd", "chmod"}
    assert must <= set(confine.DENY)
    for pair in confine.DENY.values():
        assert pair[col] is None or ask(pair[col]) == 1
    clone, thread, namespace = confine.CLONE[col], 0x3D0F00, 0x10000000  # what the C library asks for, and CLONE_NEWUSER
    assert ask(clone, thread) == "allow" and ask(clone, namespace) == 1 and ask(clone, thread | namespace) == 1
    assert ask(clone, 17) == ("allow" if fork else 1) and ask(confine.CLONE3[col]) == 38
    for pair in (confine.KILL, confine.TGKILL):
        assert ask(pair[col], 77) == "allow" and ask(pair[col], 78) == 1 and ask(pair[col], -1) == 1 and ask(pair[col], 0) == 1
    for pair in confine.SELF_ONLY.values():
        assert ask(pair[col], 0) == "allow" and ask(pair[col], 1) == 1
    assert ask(463) == 38 and ask(0x40000000 | 41) == 38  # unknown calls, and the x32 way of saying "socket"
    assert ask({"x86_64": 0, "aarch64": 63}[machine]) == "allow"  # read
    other = "aarch64" if machine == "x86_64" else "x86_64"
    assert emulate(code, other, 0) == "kill"


@linux
@needs_sandbox
@pytest.mark.parametrize(
    "call, args",
    [
        ("socket", "1,1,0"),
        ("ptrace", "16,os.getppid(),0,0"),
        ("process_vm_readv", "os.getppid(),0,0,0,0,0"),
        ("unshare", "0x10000000"),
        ("pidfd_open", "os.getppid(),0"),
        ("io_uring_setup", "8,0"),
        ("bpf", "0,0,0"),
        ("setsid", ""),
        ("setpgid", "0,0"),
        ("memfd_create", "0,0"),
        ("clone", "0x10000011,0,0,0,0"),
        ("prlimit64", "os.getppid(),4,0,0"),
        ("userfaultfd", "0"),
        ("keyctl", "0,0,0"),
        ("mount", "0,0,0,0,0"),
    ],
)
def test_kernel_interfaces_are_refused(tmp_path, call, args):
    r, out, err = attempt(tmp_path, f"{CALL}print(sc({number(call)},{args}))")
    assert (r.outcome, out.strip()) == ("ok", "-1"), err  # EPERM from the filter, before the kernel looks at the arguments


@linux
@needs_sandbox
@pytest.mark.parametrize(
    "code",
    [
        "open('/proc/%d/environ'%os.getppid()).read()",
        "open('/proc/self/mem','r+b')",
        "open('/etc/passwd').read()",
        "os.listdir('/proc')",
        "os.truncate({victim!r},0)",
        "os.chmod({victim!r},0o777)",
        "os.utime({victim!r})",
        "os.rename({victim!r},'x')",
        "os.mkfifo({outside!r})",
        "open('/dev/shm/x','w')",
        "open('/tmp/unmade-x','w')",
        "os.open('/dev/tty',os.O_RDWR)",
        "os.setxattr({victim!r},'user.a',b'1')",
        "open('x','w').write('#!/bin/sh');os.execv('./x',['x'])",
        "os.execv('/usr/bin/env',['env'])",
    ],
)
def test_files_and_programs_outside_are_out_of_reach(tmp_path, code):
    victim = tmp_path / "victim"
    victim.write_text("SECRET")
    before = victim.stat()
    r, out, err = attempt(tmp_path, "import os\n" + code.format(victim=str(victim), outside=str(tmp_path / "pipe")))
    assert r.outcome == "exit" and "Error" in err and "SECRET" not in out
    after = victim.stat()
    assert (before.st_size, before.st_mode, before.st_mtime_ns) == (after.st_size, after.st_mode, after.st_mtime_ns)
    assert not (tmp_path / "pipe").exists()


@linux
@needs_sandbox
def test_threads_still_work(tmp_path):
    code = "import threading;t=[threading.Thread(target=print,args=(i,)) for i in range(4)];[x.start() for x in t];[x.join() for x in t]"
    assert attempt(tmp_path, code)[0].outcome == "ok"


@linux
def test_program_never_starts_if_confinement_fails(tmp_path):
    exe = sandbox.runtime()[0]
    if (pid := os.fork()) == 0:
        os.chdir(tmp_path)
        os.execv(exe, [exe, "-I", "-S", confine.__file__, "{}", exe, "-c", "open('ran','w')"])  # noqa: S606
    assert os.waitstatus_to_exitcode(os.waitpid(pid, 0)[1]) == 126 and not (tmp_path / "ran").exists()


def test_old_kernels_are_refused(monkeypatch):
    monkeypatch.setattr(sys, "platform", "linux")
    for abi, ok in ((0, False), (2, False), (3, True), (7, True)):
        monkeypatch.setattr(confine, "landlock_abi", lambda abi=abi: abi)
        assert sandbox.available() is ok
        if not ok:
            with pytest.raises(OSError):
                confine.confine({"read": [], "write": [], "exec": [], "list": [], "fork": False})


def test_network_tools_are_refused_on_linux(monkeypatch, tmp_path):
    from unmade.errors import SandboxUnavailable

    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(sandbox, "available", lambda: True)
    with pytest.raises(SandboxUnavailable, match="network"):
        sandbox.run(["/bin/true"], tmp_path / "x", sandbox.Policy(network=True), sandbox.Limits())
