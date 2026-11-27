"""Launch a Linux process tree with kernel-level destructive filesystem calls blocked.

This deliberately denies all renames; use only for a bounded compatibility experiment.
It is not a general security sandbox, and it does not permit Spark output commit by rename.
"""
import ctypes
import errno
import os
import sys


class ArgCompare(ctypes.Structure):
    _fields_ = [('arg', ctypes.c_uint), ('op', ctypes.c_int),
                ('datum_a', ctypes.c_uint64), ('datum_b', ctypes.c_uint64)]


def main():
    if len(sys.argv) < 2:
        raise SystemExit('Usage: no_delete_exec.py executable [arguments...]')
    lib = ctypes.CDLL('libseccomp.so.2', use_errno=True)
    lib.seccomp_init.argtypes = [ctypes.c_uint32]
    lib.seccomp_init.restype = ctypes.c_void_p
    lib.seccomp_syscall_resolve_name.argtypes = [ctypes.c_char_p]
    lib.seccomp_syscall_resolve_name.restype = ctypes.c_int
    lib.seccomp_rule_add_array.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_int,
                                           ctypes.c_uint, ctypes.POINTER(ArgCompare)]
    lib.seccomp_load.argtypes = [ctypes.c_void_p]
    context = lib.seccomp_init(0x7fff0000)
    if not context:
        raise RuntimeError('Cannot initialize seccomp')
    deny = 0x00050000 | errno.EPERM
    for name in ('unlink', 'unlinkat', 'rmdir', 'rename', 'renameat', 'renameat2',
                 'truncate', 'ftruncate', 'openat2'):
        syscall = lib.seccomp_syscall_resolve_name(name.encode())
        if syscall >= 0 and lib.seccomp_rule_add_array(context, deny, syscall, 0, None) != 0:
            raise RuntimeError(f'Cannot block {name}')
    for name, index in (('open', 1), ('openat', 2)):
        syscall = lib.seccomp_syscall_resolve_name(name.encode())
        condition = ArgCompare(index, 7, os.O_TRUNC, os.O_TRUNC)  # SCMP_CMP_MASKED_EQ
        if syscall >= 0 and lib.seccomp_rule_add_array(context, deny, syscall, 1, ctypes.byref(condition)) != 0:
            raise RuntimeError(f'Cannot block truncating {name}')
    if lib.seccomp_load(context) != 0:
        raise RuntimeError('Cannot load no-delete seccomp policy')
    os.execvp(sys.argv[1], sys.argv[1:])


if __name__ == '__main__':
    main()
