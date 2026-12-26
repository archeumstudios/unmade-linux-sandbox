"""Linux half of the sandbox: confine this process for good, then become the given program.

    python -I -S confine.py '{"read": [...], "write": [...], "exec": [...], "fork": false}' PROGRAM ARG...

Landlock denies every file that is not listed. A seccomp filter denies the network, other processes and the kernel interfaces that could undo this.
Both need no privileges, survive exec and cannot be lifted. It needs Landlock 3 (Linux 6.2), because earlier versions let a program empty files it
may not open. Any step that fails ends the process before the program starts.
"""

import ctypes
import errno
import json
import os
import struct
import sys

MIN_ABI = 3
EPERM, ENOSYS = 1, 38  # as Linux numbers them, wherever this file is read
_libc = ctypes.CDLL(None, use_errno=True) if sys.platform == "linux" else None

# landlock_access_fs
EXECUTE, WRITE_FILE, READ_FILE, READ_DIR, REMOVE_DIR, REMOVE_FILE, MAKE_CHAR, MAKE_DIR, MAKE_REG, MAKE_SOCK, MAKE_FIFO, MAKE_BLOCK, MAKE_SYM, REFER, \
    TRUNCATE, IOCTL_DEV = (1 << i for i in range(16))
FILE_ONLY = EXECUTE | WRITE_FILE | READ_FILE | TRUNCATE | IOCTL_DEV
READ = READ_FILE | READ_DIR
WRITE = WRITE_FILE | READ | REMOVE_DIR | REMOVE_FILE | MAKE_DIR | MAKE_REG | MAKE_FIFO | MAKE_SYM | REFER | TRUNCATE

# Numbers of the refused system calls: x86-64, arm64. None means the architecture does not have it.
DENY = {
    "socket": (41, 198), "connect": (42, 203), "bind": (49, 200), "listen": (50, 201), "accept": (43, 202), "accept4": (288, 242),
    "sendto": (44, 206),
    "ptrace": (101, 117), "process_vm_readv": (310, 270), "process_vm_writev": (311, 271), "kcmp": (312, 272), "process_madvise": (440, 440),
    "tkill": (200, 130), "rt_sigqueueinfo": (129, 138), "rt_tgsigqueueinfo": (297, 240), "pidfd_open": (434, 434), "pidfd_send_signal": (424, 424),
    "pidfd_getfd": (438, 438), "setsid": (112, 157), "setpgid": (109, 154), "setns": (308, 268), "unshare": (272, 97), "mount": (165, 40),
    "umount2": (166, 39), "pivot_root": (155, 41), "chroot": (161, 51), "move_mount": (429, 429), "open_tree": (428, 428), "fsopen": (430, 430),
    "fsconfig": (431, 431), "fsmount": (432, 432), "fspick": (433, 433), "mount_setattr": (442, 442), "bpf": (321, 280),
    "perf_event_open": (298, 241),
    "userfaultfd": (323, 282), "keyctl": (250, 219), "add_key": (248, 217), "request_key": (249, 218), "io_uring_setup": (425, 425),
    "io_uring_enter": (426, 426), "io_uring_register": (427, 427), "memfd_create": (319, 279), "memfd_secret": (447, 447), "execveat": (322, 281),
    "init_module": (175, 105), "finit_module": (313, 273), "delete_module": (176, 106), "kexec_load": (246, 104), "kexec_file_load": (320, 294),
    "reboot": (169, 142), "swapon": (167, 224), "swapoff": (168, 225), "acct": (163, 89), "quotactl": (179, 60), "open_by_handle_at": (304, 265),
    "name_to_handle_at": (303, 264), "personality": (135, 92), "syslog": (103, 116), "chmod": (90, None), "fchmodat": (268, 53),
    "fchmodat2": (452, 452),
    "fchmod": (91, 52), "fchown": (93, 55), "fsetxattr": (190, 7), "fremovexattr": (199, 16),
    "chown": (92, None), "lchown": (94, None), "fchownat": (260, 54), "setxattr": (188, 5), "lsetxattr": (189, 6), "utimensat": (280, 88),
    "utime": (132, None), "utimes": (235, None), "futimesat": (261, None), "removexattr": (197, 14), "lremovexattr": (198, 15),
    "mq_open": (240, 180), "msgget": (68, 186), "semget": (64, 190), "shmget": (29, 194), "shmat": (30, 196), "vhangup": (153, 58),
    "setpriority": (141, 140), "ioprio_set": (251, 30), "migrate_pages": (256, 238), "move_pages": (279, 239), "process_mrelease": (448, 448),
}
CLONE, CLONE3, FORK, VFORK, KILL, TGKILL = (56, 220), (435, 435), (57, None), (58, None), (62, 129), (234, 131)
SELF_ONLY = {"prlimit64": (302, 261), "sched_setaffinity": (203, 122), "sched_setscheduler": (144, 119), "sched_setparam": (142, 118),
             "sched_setattr": (314, 274)}
NAMESPACES, THREAD = 0x7E020080, 0x00010000
LAST_KNOWN = 462  # mseal, Linux 6.10. Newer calls answer "not implemented" until someone has looked at them
ARCH = {"x86_64": (0, 0xC000003E), "aarch64": (1, 0xC00000B7)}


def _call(number, *args):
    r = _libc.syscall(ctypes.c_long(number), *(ctypes.c_long(a) if isinstance(a, int) else a for a in args))
    if r < 0:
        e = ctypes.get_errno()
        raise OSError(e, os.strerror(e))
    return r


def landlock_abi() -> int:
    if sys.platform != "linux" or os.uname().machine not in ARCH:
        return 0
    try:
        return _call(444, 0, 0, 1)
    except OSError:
        return 0


def program(machine: str, pid: int, fork: bool) -> list[tuple]:
    """The seccomp filter as classic BPF. Loads: 4 = architecture, 0 = call number, 16 = low half of the first argument."""
    col, audit = ARCH[machine]
    allow, kill = 0x7FFF0000, 0x80000000
    no = lambda e: 0x00050000 | e
    code = [(0x20, 0, 0, 4), (0x15, 1, 0, audit), (0x06, 0, 0, kill), (0x20, 0, 0, 0),
            (0x25, 0, 1, LAST_KNOWN), (0x06, 0, 0, no(ENOSYS))]
    refuse = lambda n, e: [(0x15, 0, 1, n), (0x06, 0, 0, no(e))]
    for pair in DENY.values():
        if pair[col] is not None:
            code += refuse(pair[col], EPERM)
    code += refuse(CLONE3[col], ENOSYS)  # its flags are behind a pointer; the C library then uses clone, whose flags can be read here
    if not fork:
        for pair in (FORK, VFORK):
            if pair[col] is not None:
                code += refuse(pair[col], EPERM)
    # A new thread is fine, another process only if allowed, and nothing may enter a new namespace.
    code += [(0x15, 0, 4 if fork else 6, CLONE[col]), (0x20, 0, 0, 16), (0x45, 0, 1, NAMESPACES), (0x06, 0, 0, no(EPERM)),
             *([(0x06, 0, 0, allow)] if fork else [(0x45, 0, 1, THREAD), (0x06, 0, 0, allow), (0x06, 0, 0, no(EPERM))])]
    # Signals and limits only for itself: other processes of the same user are out of reach.
    for pair, target in [(KILL, pid), (TGKILL, pid), *((x, 0) for x in SELF_ONLY.values())]:
        code += [(0x15, 0, 4, pair[col]), (0x20, 0, 0, 16), (0x15, 0, 1, target), (0x06, 0, 0, allow), (0x06, 0, 0, no(EPERM))]
    return [*code, (0x06, 0, 0, allow)]


def confine(rules: dict):
    abi = landlock_abi()
    if abi < MIN_ABI:
        raise OSError(errno.ENOSYS, f"Landlock {MIN_ABI} is needed, this kernel offers {abi}")
    fs = (1 << (15 if abi < 5 else 16)) - 1
    attr = struct.pack("QQQ", fs, 0b11 if abi >= 4 else 0, 0b11 if abi >= 6 else 0)  # files, TCP, and signals and sockets of other processes
    size = 8 if abi < 4 else 16 if abi < 6 else 24
    ruleset = _call(444, ctypes.create_string_buffer(attr, 24), size, 0)
    for access, paths in ((READ, rules["read"]), (WRITE, rules["write"]), (EXECUTE | READ_FILE, rules["exec"]), (READ_DIR, rules["list"]),
                          (READ_FILE | WRITE_FILE, ["/dev/null"]), (READ_FILE, ["/dev/urandom", "/dev/random"])):
        for path in paths:
            try:
                fd = os.open(path, os.O_PATH | os.O_CLOEXEC)
            except FileNotFoundError:
                continue
            allowed = access if os.path.isdir(path) else access & FILE_ONLY
            _call(445, ruleset, 1, ctypes.create_string_buffer(struct.pack("=Qi", allowed & fs, fd), 12), 0)
            os.close(fd)
    if _libc.prctl(38, 1, 0, 0, 0):  # no new privileges, so setuid programs gain nothing
        raise OSError(ctypes.get_errno(), "no_new_privs")
    _call(446, ruleset, 0)
    os.close(ruleset)
    code = program(os.uname().machine, os.getpid(), rules["fork"])
    raw = ctypes.create_string_buffer(b"".join(struct.pack("HBBI", *line) for line in code))
    fprog = struct.pack("HxxxxxxP", len(code), ctypes.addressof(raw))
    if _libc.prctl(22, 2, ctypes.create_string_buffer(fprog, len(fprog)), 0, 0):
        e = ctypes.get_errno()
        raise OSError(e, f"seccomp: {os.strerror(e)}")


def main():
    rules, argv = json.loads(sys.argv[1]), sys.argv[2:]
    try:
        os.closerange(3, 256)
        confine(rules)
    except Exception as e:  # noqa: BLE001 - whatever went wrong, the program must not start
        print(f"sandbox: {e}", file=sys.stderr)
        os._exit(126)
    os.execv(argv[0], argv)  # noqa: S606 - no shell, on purpose


if __name__ == "__main__":
    main()
