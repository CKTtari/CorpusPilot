#!/usr/bin/env bash
set -euo pipefail
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ROOT="$PROJECT_ROOT/.runtime/sandbox-mount-probe"
mkdir -p "$ROOT"
if [[ "${1:-}" != '--inside' ]]; then
  exec unshare --user --map-root-user --net --mount --pid --fork /bin/bash "$0" --inside "${1:-}"
fi
mount --make-rprivate /
mount -t tmpfs -o size=256m,nosuid,nodev tmpfs "$ROOT"
mkdir -p "$ROOT/usr/bin" "$ROOT/usr/lib" "$ROOT/lib/x86_64-linux-gnu" "$ROOT/lib64" "$ROOT/tmp" "$ROOT/proc"
chmod 1777 "$ROOT/tmp"
cp /usr/bin/python3.10 /usr/bin/setpriv "$ROOT/usr/bin/"
cp -a /usr/lib/python3.10 "$ROOT/usr/lib/"
cp -L /lib/x86_64-linux-gnu/libm.so.6 /lib/x86_64-linux-gnu/libexpat.so.1 \
  /lib/x86_64-linux-gnu/libz.so.1 /lib/x86_64-linux-gnu/libc.so.6 \
  /lib/x86_64-linux-gnu/libcap-ng.so.0 /lib/x86_64-linux-gnu/libffi.so.8 \
  /lib/x86_64-linux-gnu/libseccomp.so.2 "$ROOT/lib/x86_64-linux-gnu/"
cp -L /lib64/ld-linux-x86-64.so.2 "$ROOT/lib64/"
if [[ "${2:-}" == '--numpy' || "${2:-}" == '--ds1000' ]]; then
  NUMPY_SITE="$PROJECT_ROOT/data/engines/wsl-numpy-1.26.4/site-packages"
  NUMPY_TAR="$PROJECT_ROOT/data/engines/wsl-numpy-1.26.4/numpy-runtime.tar"
  [[ -d "$NUMPY_SITE/numpy" && -d "$NUMPY_SITE/numpy.libs" ]] || { echo 'Missing staged Linux NumPy' >&2; exit 1; }
  mkdir -p "$ROOT/usr/lib/python3/dist-packages"
  if [[ "${2:-}" == '--ds1000' ]]; then
    DS_SITE="$(realpath -- "${CODE_SANDBOX_DS1000_SITE:?Missing DS-1000 package path}")"
    [[ "$DS_SITE" == "$PROJECT_ROOT"/data/engines/*/site-packages && -d "$DS_SITE/pandas" ]] \
      || { echo 'Missing project-scoped DS-1000 packages' >&2; exit 1; }
    mkdir -p "$ROOT/usr/local/lib/python3.10/dist-packages"
    mount --bind "$NUMPY_SITE" "$ROOT/usr/lib/python3/dist-packages"
    mount -o remount,bind,ro "$ROOT/usr/lib/python3/dist-packages"
    mount --bind "$DS_SITE" "$ROOT/usr/local/lib/python3.10/dist-packages"
    mount -o remount,bind,ro "$ROOT/usr/local/lib/python3.10/dist-packages"
    cp -L /lib/x86_64-linux-gnu/libbz2.so.1.0 /lib/x86_64-linux-gnu/liblzma.so.5 \
      /lib/x86_64-linux-gnu/libssl.so.3 /lib/x86_64-linux-gnu/libcrypto.so.3 "$ROOT/lib/x86_64-linux-gnu/"
  elif [[ -f "$NUMPY_TAR" ]]; then
    tar -xf "$NUMPY_TAR" -C "$ROOT/usr/lib/python3/dist-packages/"
  else
    cp -a "$NUMPY_SITE/numpy" "$NUMPY_SITE/numpy.libs" "$ROOT/usr/lib/python3/dist-packages/"
  fi
  cp -L /lib/x86_64-linux-gnu/libstdc++.so.6 /lib/x86_64-linux-gnu/libgcc_s.so.1 \
    /lib/x86_64-linux-gnu/libpthread.so.0 /lib/x86_64-linux-gnu/libdl.so.2 "$ROOT/lib/x86_64-linux-gnu/"
  export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
fi
cp "$PROJECT_ROOT/scripts/code_sandbox_worker.py" "$ROOT/worker.py"
mount -t proc -o ro,nosuid,nodev,noexec proc "$ROOT/proc"
if [[ "${CODE_SANDBOX_NO_DELETE:-0}" == '1' ]]; then
  cp "$PROJECT_ROOT/scripts/no_delete_exec.py" "$ROOT/no_delete_exec.py"
  exec chroot "$ROOT" /usr/bin/setpriv --bounding-set=-all --no-new-privs \
    /usr/bin/python3.10 -I /no_delete_exec.py /usr/bin/python3.10 -I /worker.py
fi
exec chroot "$ROOT" /usr/bin/setpriv --bounding-set=-all --no-new-privs \
  /usr/bin/python3.10 -I /worker.py
