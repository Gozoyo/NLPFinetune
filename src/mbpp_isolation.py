"""Reuse the isolated Python subprocess from the first SFT comparison."""

import re
import shutil
import subprocess
import sys
from pathlib import Path

from inspect_ai.util._sandbox.local import LocalSandboxEnvironment

RUNNER = r'''
import ctypes
import errno
import os
import resource
import sys

source = sys.stdin.read()
seccomp = ctypes.CDLL("libseccomp.so.2", use_errno=True)
seccomp.seccomp_init.argtypes = [ctypes.c_uint32]
seccomp.seccomp_init.restype = ctypes.c_void_p
seccomp.seccomp_syscall_resolve_name.argtypes = [ctypes.c_char_p]
seccomp.seccomp_rule_add.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_int, ctypes.c_uint]
seccomp.seccomp_load.argtypes = [ctypes.c_void_p]
ctx = seccomp.seccomp_init(0x7FFF0000)
if not ctx:
    raise RuntimeError("Could not create the MBPP sandbox filter")
for syscall in (b"socket", b"socketpair", b"clone", b"clone3", b"fork", b"vfork", b"ptrace"):
    number = seccomp.seccomp_syscall_resolve_name(syscall)
    if number >= 0 and seccomp.seccomp_rule_add(ctx, 0x00050000 | errno.EPERM, number, 0) != 0:
        raise RuntimeError("Could not restrict MBPP subprocess operations")
root, interpreter = sys.argv[1:]
os.chroot(root)
os.chdir("/")
os.setgroups([])
os.setgid(65534)
os.setuid(65534)
resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
resource.setrlimit(resource.RLIMIT_FSIZE, (16 * 1024 * 1024, 16 * 1024 * 1024))
if seccomp.seccomp_load(ctx) != 0:
    raise RuntimeError("Could not load the MBPP sandbox filter")
os.execve(interpreter, [interpreter, "-c", source], {
    "PATH": "/python/bin", "HOME": "/tmp", "LANG": "C.UTF-8", "PYTHONIOENCODING": "utf-8",
})
'''


def make_scoring_command(work_dir):
    sandbox = work_dir / "python-sandbox"
    sandbox.mkdir()
    sandbox.chmod(0o755)
    prefix = Path(sys.base_prefix).resolve()
    executable = Path(sys.executable).resolve().relative_to(prefix)
    shutil.copytree(prefix, sandbox / "python", symlinks=True)
    (sandbox / "tmp").mkdir()
    sources = [prefix / executable, *prefix.glob("lib/python*/lib-dynload/*.so")]
    for library in sorted({path for source in sources for path in system_libraries(source)}):
        destination = sandbox / library.relative_to("/")
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(library, destination)
    wrapper = work_dir / "isolated_python.py"
    wrapper.write_text(RUNNER, encoding="utf-8")
    command = [sys.executable, str(wrapper), str(sandbox), str(Path("/python") / executable)]
    probe = """import errno, os, socket, sys
assert os.getuid() == 65534
assert 'TINKER_API_KEY' not in os.environ
assert not os.path.exists('/proc/self/environ')
assert not os.path.exists('/content/drive/MyDrive')
assert sys.version_info[:3] == %r
try:
    socket.socket()
except OSError as error:
    assert error.errno == errno.EPERM
else:
    raise AssertionError('network socket was available')
assert sum(n * n for n in range(4)) == 14
""" % (tuple(sys.version_info[:3]),)
    subprocess.run(command, input=probe, text=True, check=True, timeout=10)
    print("MBPP_SCORING_ENVIRONMENT_VERIFIED", flush=True)
    return command


def system_libraries(source):
    output = subprocess.run(["ldd", str(source)], capture_output=True, text=True, env={"PATH": "/usr/bin:/bin", "LC_ALL": "C"})
    if "not found" in output.stdout or output.returncode and "statically linked" not in output.stdout and "not a dynamic executable" not in output.stderr:
        raise RuntimeError(f"Could not resolve the interpreter libraries for {source.name}")
    for name in re.findall(r"(/[\w.+/-]+)\s+\(", output.stdout):
        yield Path(name)


def protect_code_scoring(command):
    original_exec = LocalSandboxEnvironment.exec

    async def score_in_isolation(self, cmd, *args, **kwargs):
        if len(cmd) != 3 or cmd[:2] != ["python", "-c"] or args or kwargs.get("input") is not None:
            raise ValueError("Unexpected MBPP scorer subprocess invocation")
        kwargs["input"] = cmd[2]
        return await original_exec(self, command, **kwargs)

    LocalSandboxEnvironment.exec = score_in_isolation
