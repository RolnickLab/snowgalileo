"""Shared pytest configuration for the test suite.

**Slow-test scheduling under xdist.** The suite runs ``-n auto --dist loadgroup``
(see ``pyproject.toml``). The ``@pytest.mark.slow`` tests each GDAL-decode
multi-band real-archive rasters (S2/Landsat parity, lossless-clip checks). When
several are scheduled concurrently across all cores (16 on the dev/CI box) they
oversubscribe disk + GDAL I/O; on a loaded host a worker can stall long enough
that xdist reports the test as failed/crashed rather than merely slow. Observed: a
full suite at 7m51s reported two S2 parity tests "failed" while the identical
tests are deterministic (e.g. ``PR_20250423`` is 96.0 % bit-exact every run, well
above the 0.90 gate) and pass standalone, under ``-n 4``, and on a faster (3m49s)
full run.

**Fix.** Every ``slow`` test also carries
``@pytest.mark.xdist_group(SLOW_XDIST_GROUP)`` (paired statically at each test —
xdist's ``loadgroup`` scheduler reads the group from worker-side collection and
does **not** honour a group added dynamically in a collection hook, so the marker
must be on the test). ``loadgroup`` then runs all ``slow`` tests on a **single**
worker — serialized among themselves (no longer competing 16-wide for I/O) while
the fast suite still fans out across the remaining workers. ``SLOW_XDIST_GROUP``
is exported here so the pairing stays in sync from one constant.
"""

from __future__ import annotations

import os
import sys

# The developer's local .env must never reach the suite. Both switches flip here, at conftest
# import, because a fixture would run too late: snow_galileo.data.config calls load_dotenv()
# at import time (copying .env into os.environ), and local_sources/settings.py builds
# LocalPaths() at import time (pydantic-settings reads .env itself, ignoring the dotenv flag).
os.environ["PYTHON_DOTENV_DISABLED"] = "1"

from snow_galileo.data.local_sources.paths import LocalPaths  # noqa: E402

if "snow_galileo.data.local_sources.settings" in sys.modules:
    raise RuntimeError(
        "local_sources.settings was imported before LocalPaths' .env was disabled; "
        "its module-level LocalPaths() already read the developer's .env."
    )
LocalPaths.model_config["env_file"] = None

#: xdist group every ``@pytest.mark.slow`` test is pinned to (paired at each test
#: as ``@pytest.mark.xdist_group(SLOW_XDIST_GROUP)``). Runs them on one worker
#: under ``--dist loadgroup`` so heavy real-archive I/O is serialized.
SLOW_XDIST_GROUP = "slow_archive"
