"""Resolve model-proposed symbols against a Sphinx documentation inventory."""
from __future__ import annotations

import re
import zlib
from urllib.parse import urldefrag, urljoin, urlsplit


def parse_inventory(raw: bytes, base_url: str) -> dict[str, str]:
    base = urlsplit(base_url)
    if base.scheme != 'https' or not base.hostname or not base.path.endswith('/'):
        raise ValueError('Inventory base URL must be an HTTPS directory')
    lines = raw.split(b'\n', 4)
    if len(lines) != 5 or lines[0] != b'# Sphinx inventory version 2':
        raise ValueError('Unsupported Sphinx inventory')
    index = {}
    for entry in zlib.decompress(lines[4]).decode('utf-8').splitlines():
        match = re.match(r'(.+?)\s+(\S+:\S+)\s+(-?\d+)\s+(\S+)\s+(.*)', entry)
        if not match:
            continue
        name, role, _, relative, _ = match.groups()
        if not role.startswith('py:'):
            continue
        if relative.endswith('$'):
            relative = relative[:-1] + name
        url = urldefrag(urljoin(base_url, relative))[0]
        parsed = urlsplit(url)
        if parsed.scheme == 'https' and parsed.hostname == base.hostname and parsed.path.startswith(base.path):
            index.setdefault(name.casefold(), url)
    return index
