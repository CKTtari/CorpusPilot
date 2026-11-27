"""Retain test artifacts locally instead of pruning OS temporary folders."""
from uuid import uuid4

import pytest

from searchdata.runtime import configure_runtime

RUNTIME = configure_runtime()


@pytest.fixture
def tmp_path():
    path = RUNTIME.parent / "no-use" / "tests" / uuid4().hex
    path.mkdir(parents=True)
    return path
