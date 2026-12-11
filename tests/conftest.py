import pytest

from radar.sources.synthetic import generate


@pytest.fixture(scope="session")
def synthetic_small():
    return generate(n=4000, seed=7)
