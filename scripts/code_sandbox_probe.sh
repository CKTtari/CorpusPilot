#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/.runtime/sandbox-mount-probe"
if [[ "${1:-}" != '--inside' ]]; then
  exec unshare --user --map-root-user --net --mount --pid --fork /bin/bash "$0" --inside
fi
mount --make-rprivate /
mount -t tmpfs -o size=256m,nosuid,nodev tmpfs "$ROOT"
mkdir -p "$ROOT/usr/bin" "$ROOT/usr/lib" "$ROOT/lib/x86_64-linux-gnu" "$ROOT/lib64" "$ROOT/tmp" "$ROOT/proc"
chmod 1777 "$ROOT/tmp"
cp /usr/bin/python3.10 /usr/bin/setpriv "$ROOT/usr/bin/"
cp -a /usr/lib/python3.10 "$ROOT/usr/lib/"
cp -L /lib/x86_64-linux-gnu/libm.so.6 /lib/x86_64-linux-gnu/libexpat.so.1 \
  /lib/x86_64-linux-gnu/libz.so.1 /lib/x86_64-linux-gnu/libc.so.6 \
  /lib/x86_64-linux-gnu/libcap-ng.so.0 "$ROOT/lib/x86_64-linux-gnu/"
cp -L /lib64/ld-linux-x86-64.so.2 "$ROOT/lib64/"
mount -t proc proc "$ROOT/proc"
exec chroot "$ROOT" /usr/bin/setpriv --bounding-set=-all --no-new-privs \
  /usr/bin/python3.10 -I -c 'import json,os,socket; s=socket.socket(); s.settimeout(1); result={"workspace_visible":os.path.exists("/mnt/d"),"network_connect_ex":s.connect_ex(("1.1.1.1",80))};
try: os.chroot("/"); result["can_chroot"]=True
except PermissionError: result["can_chroot"]=False
result["cap_eff"]=[x.strip() for x in open("/proc/self/status") if x.startswith("CapEff:")][0]; print(json.dumps(result))'
