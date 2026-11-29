"""Make the study's src package importable when pytest runs from the study folder (no outside paths)."""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


@pytest.fixture(scope="session")
def pilot_cfg():
    from src.common import load_config
    return load_config("configs/pilot.yaml")


@pytest.fixture(scope="session")
def main_cfg():
    from src.common import load_config
    return load_config("configs/main.yaml")


@pytest.fixture(scope="session")
def pilot_b_cfg():
    from src.common import load_config
    return load_config("configs/pilot_b.yaml")


@pytest.fixture(scope="session")
def pilot_c_cfg():
    from src.common import load_config
    return load_config("configs/pilot_c.yaml")


@pytest.fixture(scope="session")
def main_int8_cfg():
    from src.common import load_config
    return load_config("configs/main_int8.yaml")
