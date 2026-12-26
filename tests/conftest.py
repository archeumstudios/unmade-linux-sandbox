import sys

import pytest

from unmade import sandbox

needs_sandbox = pytest.mark.skipif(not sandbox.available(), reason=f"no execution sandbox on {sys.platform}")
