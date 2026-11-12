import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))

import pytest
from evoprivacy.scenarios import build_domains


@pytest.fixture(params=['healthcare', 'finance', 'legal', 'hr'])
def domain(request):
    return build_domains()[request.param]
