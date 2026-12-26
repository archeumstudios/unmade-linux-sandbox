"""Constrained process execution.

macOS: a deny-by-default Seatbelt profile applied through sandbox-exec, plus ulimits and a watchdog for
wall time, memory and disk (ADR-0004). Linux: Landlock and seccomp, applied by confine.py, with the same limits and watchdog (ADR-0012).
Other platforms, and Linux kernels before 6.2, have no sandbox here, so the engine fails closed.
Darwin does not enforce RLIMIT_AS, which is why memory is limited by sampling rather than by the kernel.
"""

import glob
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

from . import confine
from .errors import SandboxUnavailable

SANDBOX_EXEC = "/usr/bin/sandbox-exec"
_SYSTEM_READ = ["/usr/lib", "/usr/share", "/System", "/Library/Apple", "/private/var/db/dyld", "/private/etc/ssl"]
_POLL_S = 0.25


@dataclass(frozen=True)
class Limits:
    timeout_s: float = 60
    cpu_s: int = 60
    memory_mb: int = 512
    disk_mb: int = 64
    output_mb: int = 4


@dataclass(frozen=True)
class Policy:
    read: tuple[str, ...] = ()
    binaries: tuple[str, ...] = ()  # absolute paths this process may spawn; empty means it cannot fork at all
    network: bool = False
    list_dirs: tuple[str, ...] = ()  # the directory listing only, not the contents
    gpu: bool = False  # compute on the Mac's GPU, nothing else that a display program could do


@dataclass
class ExecResult:
    outcome: str  # ok | exit | signal | timeout | memory | disk | cancelled
    exit_code: int | None
    wall_s: float
    cpu_s: float
    peak_rss_mb: float
    limits: dict = field(default_factory=dict)


def runtime() -> tuple[str, list[str]]:
    """The base interpreter (never the virtualenv) and the directories it must be able to read."""
    exe = os.path.realpath(getattr(sys, "_base_executable", None) or sys.executable)
    return exe, sorted({os.path.realpath(sys.base_prefix), os.path.realpath(sys.base_exec_prefix)})


def _q(path) -> str:
    return '"' + str(path).replace("\\", "\\\\").replace('"', '\\"') + '"'


def _ancestors(paths):
    return sorted({str(p) for path in paths for p in Path(path).parents})


def profile(workdir: str, policy: Policy) -> str:
    exe, prefixes = runtime()
    reads = [*_SYSTEM_READ, *prefixes, workdir, *map(os.path.realpath, policy.read)]
    execs = [f"(literal {_q(exe)})", *(f"(subpath {_q(p)})" for p in prefixes)]
    if policy.binaries:
        execs += [f"(literal {_q(p)})" for b in policy.binaries for p in {b, os.path.realpath(b)}]
        # Package-manager binaries load shared libraries from their whole tree.
        reads += [p for p in ("/opt/homebrew", "/usr/local") if any(b.startswith(p) for b in policy.binaries)]
        reads += list(policy.binaries)
    lines = [
        "(version 1)", "(deny default)",
        "(allow sysctl-read)", "(allow signal (target self))", "(allow process-info* (target self))",
        "(allow file-read* " + " ".join(f"(subpath {_q(p)})" for p in dict.fromkeys(reads)) + ")",
        "(allow file-read-metadata (literal \"/\") (literal \"/tmp\") (literal \"/var\") (literal \"/etc\") "
        + " ".join(f"(literal {_q(p)})" for p in _ancestors(reads)) + ")",
        *(f"(allow file-read* (literal {_q(os.path.realpath(p))}))" for p in policy.list_dirs),
        '(allow file-read* (literal "/") (literal "/dev/null") (literal "/dev/urandom") (literal "/dev/random"))',
        '(allow file-write-data (literal "/dev/null"))',
        f"(allow file-write* (subpath {_q(workdir)}))",
        "(allow process-exec " + " ".join(execs) + ")",
    ]
    if policy.binaries:
        lines.append("(allow process-fork)")
    if policy.gpu:
        # The driver connection and the system's shader compiler. No window server, no network.
        lines += ['(allow iokit-open (iokit-user-client-class "AGXDeviceUserClient"))',
                  '(allow mach-lookup (global-name "com.apple.MTLCompilerService") (xpc-service-name "com.apple.MTLCompilerService"))']
    if policy.network:
        lines += ["(allow network-outbound (remote tcp \"*:443\"))", "(allow system-socket)",
                  '(allow network-outbound (literal "/private/var/run/mDNSResponder"))',
                  '(allow file-read* (subpath "/private/etc") (literal "/private/var/run/resolv.conf"))']
    return "\n".join(lines)


def rules(workdir: str, policy: Policy) -> dict:
    """The Linux counterpart of profile(). Landlock cannot hide that a file exists, only its contents (see the threat model)."""
    exe, prefixes = runtime()
    loaders = [p for pattern in ("/lib*/ld-*.so*", "/lib/*/ld-*.so*") for p in glob.glob(pattern)]
    execs = [exe, *loaders, *(p for b in policy.binaries for p in (b, os.path.realpath(b)))]
    return {"read": ["/usr/lib", "/usr/lib64", "/usr/share", "/lib", "/lib64", "/etc/ld.so.cache", "/etc/alternatives", "/etc/localtime",
                     *prefixes, *map(os.path.realpath, policy.read)],
            "write": [workdir], "exec": sorted(set(map(os.path.realpath, execs))), "list": [os.path.realpath(p) for p in policy.list_dirs],
            "fork": bool(policy.binaries)}


def available() -> bool:
    if sys.platform == "linux":
        return confine.landlock_abi() >= confine.MIN_ABI
    return sys.platform == "darwin" and os.path.exists(SANDBOX_EXEC)


def _command(workdir, policy, limits, argv):
    """The shell line that sets limits and starts the confined program."""
    file_blocks = int(limits.disk_mb * 2048) + 2048  # a little over, so that a file stopped here is also seen to exceed the disk limit
    shell = f"ulimit -c 0; ulimit -f {file_blocks}; ulimit -n 256; "
    cpu = max(1, int(limits.cpu_s))
    if sys.platform == "linux":
        # At the hard limit Linux kills without saying why, so the soft one comes first. Address space is a backstop for the sampled memory limit.
        shell += f'ulimit -S -t {cpu}; ulimit -H -t {cpu + 2}; ulimit -v {int(limits.memory_mb * 2 + 1024) * 1024}; exec "$0" "$@"'
        return ["/bin/sh", "-c", shell, runtime()[0], "-I", "-S", confine.__file__, json.dumps(rules(workdir, policy)), *argv]
    return ["/bin/sh", "-c", f'{shell}ulimit -t {cpu}; exec {SANDBOX_EXEC} -p "$0" "$@"', profile(workdir, policy), *argv]


def _proc_stats(pids="[0-9]*"):
    """Fields of /proc/PID/stat after the program name: state, parent, group, ... start time (19), memory pages (21)."""
    for path in glob.glob(f"/proc/{pids}/stat"):
        try:
            with open(path) as f:
                yield f.read().rpartition(")")[2].split()
        except OSError:
            pass


def _group_rss_mb(pgid: int) -> float:
    if sys.platform == "linux":
        pages = [int(f[21]) for f in _proc_stats() if int(f[2]) == pgid]
        return sum(pages) * os.sysconf("SC_PAGE_SIZE") / 1048576
    try:
        out = subprocess.run(["/bin/ps", "-axo", "pgid=,rss="], capture_output=True, text=True, timeout=5).stdout
    except (subprocess.TimeoutExpired, OSError):
        return 0.0
    rows = (line.split() for line in out.splitlines())
    return sum(int(r[1]) for r in rows if len(r) == 2 and r[0] == str(pgid)) / 1024


def _tree_mb(root: str) -> float:
    total = 0
    for base, _, files in os.walk(root):
        for f in files:
            try:
                total += os.lstat(os.path.join(base, f)).st_size
            except OSError:
                pass
    return total / 1048576


def _too_big(workdir: str, limits) -> bool:
    logs = sum(os.path.getsize(workdir + ext) for ext in (".stdout", ".stderr")) / 1048576
    return logs > limits.output_mb or _tree_mb(workdir) > limits.disk_mb


def process_start(pid: int) -> str | None:
    """Identifies a process beyond its (recyclable) pid."""
    if sys.platform == "linux":
        return next((f[19] for f in _proc_stats(pid)), None)
    try:
        out = subprocess.run(["/bin/ps", "-o", "lstart=", "-p", str(pid)], capture_output=True, text=True, timeout=5)
        return out.stdout.strip() or None
    except (subprocess.TimeoutExpired, OSError):
        return None


def kill_group(pgid: int):
    try:
        os.killpg(pgid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        pass


def run(argv, workdir, policy: Policy, limits: Limits, *, env=None, cancelled=lambda: False,
        on_start=lambda pid: None) -> ExecResult:
    """Run argv inside workdir. Never raises for child failures.

    stdout and stderr go to <workdir>.stdout and <workdir>.stderr: beside the directory, not in it, so the child
    cannot swap them for links that its unsandboxed parent would then follow.
    """
    if not available():
        raise SandboxUnavailable(f"no execution sandbox is available on this {sys.platform} system; refusing to run")
    if (policy.network or policy.gpu) and sys.platform != "darwin":
        raise SandboxUnavailable("network and GPU tools have no sandbox on this platform; refusing to run")
    workdir = os.path.realpath(workdir)
    os.makedirs(os.path.join(workdir, "tmp"), exist_ok=True)
    full_env = {"PATH": "/usr/bin:/bin", "HOME": workdir, "TMPDIR": os.path.join(workdir, "tmp"),
                "LANG": "en_US.UTF-8", "PYTHONDONTWRITEBYTECODE": "1", "PYTHONHASHSEED": "0", **(env or {})}
    # ulimit is set by a shell that then execs: preexec_fn is unsafe in a threaded parent.
    started = time.monotonic()
    with open(workdir + ".stdout", "wb") as out, open(workdir + ".stderr", "wb") as err:
        proc = subprocess.Popen(_command(workdir, policy, limits, argv), cwd=workdir, env=full_env,
                                stdin=subprocess.DEVNULL, stdout=out, stderr=err, start_new_session=True)
    outcome, peak, next_poll, pause = None, 0.0, started + _POLL_S, 0.005
    try:
        on_start(proc.pid)
        while True:
            pid, status, ru = os.wait4(proc.pid, os.WNOHANG)
            if pid:
                break
            now = time.monotonic()
            if outcome is None:
                if cancelled():
                    outcome = "cancelled"
                elif now - started > limits.timeout_s:
                    outcome = "timeout"
                elif now >= next_poll:
                    next_poll = now + _POLL_S
                    rss = _group_rss_mb(proc.pid)
                    peak = max(peak, rss)
                    if rss > limits.memory_mb:
                        outcome = "memory"
                    elif _too_big(workdir, limits):
                        outcome = "disk"
                if outcome:
                    kill_group(proc.pid)
            time.sleep(pause)
            pause = min(pause * 1.5, 0.05)
    except BaseException:
        kill_group(proc.pid)
        proc.wait()
        raise
    kill_group(proc.pid)  # stragglers the main process left behind
    code = os.waitstatus_to_exitcode(status)
    proc.returncode = code
    if outcome is None:
        if code == -signal.SIGXCPU:
            outcome = "timeout"
        elif code == -signal.SIGXFSZ or _too_big(workdir, limits):
            outcome = "disk"
        else:
            outcome = "ok" if code == 0 else ("signal" if code < 0 else "exit")
    unit = 1048576 if sys.platform == "darwin" else 1024
    return ExecResult(outcome, code, time.monotonic() - started, ru.ru_utime + ru.ru_stime,
                      max(peak, ru.ru_maxrss / unit), vars(limits).copy())


def which(name: str) -> str | None:
    return shutil.which(name, path="/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin")
