"""Start the offline trainer with OS-level network restrictions or fail closed."""

import ctypes
import os
import sys
from pathlib import Path


def restrict_linux():
    lib = ctypes.CDLL("libseccomp.so.2")
    lib.seccomp_init.restype = ctypes.c_void_p
    ctx = ctypes.c_void_p(lib.seccomp_init(0x7FFF0000))
    if not ctx.value:
        raise SystemExit("Cannot create network filter")
    for syscall in (
        b"socket",
        b"connect",
        b"sendto",
        b"sendmsg",
        b"sendmmsg",
        b"io_uring_setup",
    ):
        num = lib.seccomp_syscall_resolve_name(syscall)
        if num < 0 or lib.seccomp_rule_add(ctx, 0x50001, num, 0):
            raise SystemExit("Cannot configure network filter")
    if lib.seccomp_load(ctx):
        raise SystemExit("Cannot apply network filter")
    lib.seccomp_release(ctx)


if __name__ == "__main__":
    args = [
        sys.executable,
        "-B",
        str(Path(__file__).resolve().with_name("run.py")),
        *sys.argv[1:],
    ]
    env = {
        k: v
        for k, v in os.environ.items()
        if k in {"HOME", "PATH", "LANG", "LC_ALL", "TMPDIR", "SYSTEMROOT"}
    }
    if sys.platform == "darwin":
        args = [
            "/usr/bin/sandbox-exec",
            "-p",
            "(version 1) (allow default) (deny network*)",
            *args,
        ]
    elif sys.platform == "linux":
        restrict_linux()
    else:
        raise SystemExit("Unsupported platform, stopping")
    os.execve(args[0], args, env)
