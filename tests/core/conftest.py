import pytest

from assay.core.testing import tiny_model


@pytest.fixture
def make_tiny():
    """Fresh tiny model (float64 by default) - each call returns an independent copy."""

    def _make(family, dtype="float64", **kw):
        return tiny_model(family, dtype=dtype, **kw)

    return _make
