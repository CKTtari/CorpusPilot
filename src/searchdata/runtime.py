"""Keep development downloads and temporary files alongside the checkout."""
from __future__ import annotations

import os
import secrets
import tempfile
from pathlib import Path


def configure_runtime() -> Path:
    checkout = Path(__file__).resolve().parents[2]
    root = Path(os.environ.get("SEARCHDATA_RUNTIME_DIR", checkout / ".runtime")).resolve()
    directories = {
        "TEMP": root / "tmp",
        "TMP": root / "tmp",
        "TMPDIR": root / "tmp",
        "PIP_CACHE_DIR": root / "pip-cache",
        "CONDA_PKGS_DIRS": root / "conda-pkgs",
        "HF_HOME": root / "hf-cache",
        "HF_HUB_CACHE": root / "hf-cache" / "hub",
        "TRANSFORMERS_CACHE": root / "hf-cache" / "transformers",
        "RAY_TMPDIR": root / "ray",
        "RUFF_CACHE_DIR": root / "ruff-cache",
        "TORCH_HOME": root / "torch-cache",
        "XDG_CACHE_HOME": root / "cache",
        "TLDEXTRACT_CACHE": root / "cache/tldextract",
        "CUDA_CACHE_PATH": root / "cuda-cache",
        "TORCH_EXTENSIONS_DIR": root / "torch-extensions",
        "TRITON_CACHE_DIR": root / "triton-cache",
    }
    for name, directory in directories.items():
        directory.mkdir(parents=True, exist_ok=True)
        os.environ[name] = str(directory)
    tempfile.tempdir = str(directories["TEMP"])
    token_path = root / "ray" / "auth_token"
    if not token_path.exists():
        with token_path.open("x", encoding="utf-8") as stream:
            stream.write(secrets.token_hex(32))
    os.environ.setdefault("RAY_AUTH_TOKEN_PATH", str(token_path))
    return root
