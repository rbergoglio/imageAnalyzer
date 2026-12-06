import os
from pathlib import Path

import pytest

# The provider modules create API clients at import time and refuse to start
# without keys. Tests never call the network, so dummy values are enough.
# setdefault keeps any real key you already have in the environment.
os.environ.setdefault("GEMINI_API_KEY", "test-key")
os.environ.setdefault("ANTHROPIC_API_KEY", "test-key")

FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture
def fixtures_dir() -> Path:
    return FIXTURES
