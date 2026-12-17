"""Fixtures shared by the simulation tests."""

import pytest

from tests.systems import model_file


@pytest.fixture(scope="module")
def m4(tmp_path_factory) -> str:
    """A small order-4 model file."""
    return model_file(tmp_path_factory.mktemp("model") / "m4.pt", 4)
