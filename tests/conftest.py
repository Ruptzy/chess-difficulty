import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))


def pytest_configure(config):
    config.addinivalue_line("markers", "model: needs the trained model file and takes a few seconds")
    config.addinivalue_line("markers", "data: needs the saved test-set predictions")


@pytest.fixture(scope="session")
def scorer():
    from common import OUT
    if not (OUT / "maia.pt").exists():
        pytest.skip("trained model not found")
    import service
    return service.Scorer()
