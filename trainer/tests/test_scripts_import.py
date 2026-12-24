"""Every script must load from a bare interpreter, exactly as `dvc repro` starts it."""
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = sorted((REPO_ROOT / "trainer" / "scripts").glob("*.py"))
MAX_PARALLEL_IMPORTS = 4  # each one loads TensorFlow (~0.5 GB)


def _load_script(script: Path) -> subprocess.CompletedProcess:
    """Run the module body of a script (not its main()) without any PYTHONPATH."""
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    code = "import runpy, sys; runpy.run_path(sys.argv[1], run_name='loaded')"
    return subprocess.run(
        [sys.executable, "-c", code, str(script)],
        capture_output=True, text=True, env=env, cwd=REPO_ROOT, timeout=180, check=False,
    )


@pytest.fixture(scope="module")
def load_results() -> dict[str, subprocess.CompletedProcess]:
    """Load all scripts concurrently: they are independent processes."""
    with ThreadPoolExecutor(MAX_PARALLEL_IMPORTS) as pool:
        return dict(zip([s.name for s in SCRIPTS], pool.map(_load_script, SCRIPTS), strict=True))


@pytest.mark.parametrize("name", [s.name for s in SCRIPTS])
def test_script_loads_without_pythonpath(load_results, name):
    result = load_results[name]
    assert result.returncode == 0, result.stderr[-2000:]
