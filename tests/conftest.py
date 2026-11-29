import os
import tempfile

import pytest

# Offline and hermetic: no Hugging Face network calls, residual-norm caches in a temporary folder.
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("ASSAY_CACHE_DIR", tempfile.mkdtemp(prefix="assay-test-cache-"))


@pytest.fixture(autouse=True)
def _machine_independent(monkeypatch):
    """dtype="auto" depends on this machine's RAM; pin it so tests are reproducible."""
    monkeypatch.setenv("ASSAY_RAM_GB", "32")
