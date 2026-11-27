"""Sandbox worker invoked only after the namespace/chroot setup."""
import ctypes
import json
import os
import resource
import sys


def restrict():
    cpu_seconds = int(os.environ.get('CODE_SANDBOX_CPU_SECONDS', '3'))
    memory_mb = int(os.environ.get('CODE_SANDBOX_MEMORY_MB', '768'))
    if not 1 <= cpu_seconds <= 15 or not 256 <= memory_mb <= 1536:
        raise ValueError('Sandbox limits out of range')
    resource.setrlimit(resource.RLIMIT_CPU, (cpu_seconds, cpu_seconds + 1))
    resource.setrlimit(resource.RLIMIT_AS, (memory_mb * 1024 * 1024, memory_mb * 1024 * 1024))
    resource.setrlimit(resource.RLIMIT_FSIZE, (1024 * 1024, 1024 * 1024))
    resource.setrlimit(resource.RLIMIT_NOFILE, (32, 32))
    lib = ctypes.CDLL('/lib/x86_64-linux-gnu/libseccomp.so.2', use_errno=True)
    lib.seccomp_init.argtypes = [ctypes.c_uint32]
    lib.seccomp_init.restype = ctypes.c_void_p
    lib.seccomp_syscall_resolve_name.argtypes = [ctypes.c_char_p]
    lib.seccomp_syscall_resolve_name.restype = ctypes.c_int
    lib.seccomp_rule_add.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_int, ctypes.c_uint]
    lib.seccomp_load.argtypes = [ctypes.c_void_p]
    context = lib.seccomp_init(0x7fff0000)  # SCMP_ACT_ALLOW
    if not context:
        raise RuntimeError('Cannot create seccomp context')
    for name in ('socket', 'socketpair', 'connect', 'clone', 'clone3', 'fork', 'vfork',
                 'execve', 'execveat', 'mount', 'umount2', 'unshare', 'setns', 'ptrace',
                 'bpf', 'keyctl', 'open_by_handle_at', 'chroot'):
        number = lib.seccomp_syscall_resolve_name(name.encode())
        if number >= 0 and lib.seccomp_rule_add(context, 0x00050001, number, 0) != 0:
            raise RuntimeError('Cannot apply seccomp rule for ' + name)
    if lib.seccomp_load(context) != 0:
        raise RuntimeError('Cannot apply seccomp filter')


payload = json.loads(sys.stdin.readline())
restrict()
completed_tests = 0
try:
    namespace = {'__name__': '__candidate__'}
    exec(compile(payload['code'], '<candidate>', 'exec'), namespace)
    for assertion in payload['tests']:
        exec(compile(assertion, '<test>', 'exec'), namespace)
        completed_tests += 1
    print(json.dumps({'status': 'passed', 'tests': len(payload['tests']), 'completed_tests': completed_tests}))
except BaseException as exc:
    try:
        print(json.dumps({'status': 'failed', 'exception': type(exc).__name__, 'message': str(exc)[:300],
                          'completed_tests': completed_tests}))
    except MemoryError:
        # The candidate may exhaust the address-space limit before JSON encoding.
        os.write(1, b'\n{"status":"failed","exception":"MemoryError","completed_tests":null}\n')
