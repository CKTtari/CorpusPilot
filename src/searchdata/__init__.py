"""Content collection, Spark curation, and search evaluation."""

import os

# Keep small retrieval jobs from creating a BLAS thread pool per CPU core.
# Explicit caller settings take precedence; Conda activation sets the same budget.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "4")

__version__ = "0.1.0"
