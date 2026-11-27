"""Checks preventing silent fallback when local sentence-transformer modules are missing."""
import json
from pathlib import Path


def validate_cross_encoder_checkpoint(path: Path) -> None:
    manifest = path / 'modules.json'
    if not manifest.is_file():
        return
    modules = json.loads(manifest.read_text(encoding='utf-8'))
    for module in modules:
        relative = module.get('path', '')
        if relative and not (path / relative).exists():
            raise ValueError(f'Incomplete local cross-encoder checkpoint: missing module {relative}. '
                             'Do not fall back to an untrained classification head.')
