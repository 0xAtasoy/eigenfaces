"""Run notebooks/eigenfaces.ipynb from top to bottom without a browser.

Usage: ``uv run python scripts/run_notebook.py``. The executed copy (with all outputs) is written
to ``notebooks/eigenfaces.executed.ipynb``; the exit code is 0 on success and 1 on any error.
"""

import asyncio
import sys
import time

import nbformat
from nbclient import NotebookClient

from eigenfaces import config

NOTEBOOK = config.ROOT / "notebooks" / "eigenfaces.ipynb"
EXECUTED = NOTEBOOK.with_name("eigenfaces.executed.ipynb")
TIMEOUT_S = 1800  # per cell


def main() -> int:
    """Execute the notebook, save the executed copy and report the result."""
    if sys.platform == "win32":
        # The default Proactor event loop makes pyzmq print a warning on Windows.
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

    notebook = nbformat.read(NOTEBOOK, as_version=4)
    client = NotebookClient(
        notebook,
        kernel_name="python3",
        timeout=TIMEOUT_S,
        resources={"metadata": {"path": str(NOTEBOOK.parent)}},  # working dir = notebooks/
    )
    start = time.perf_counter()
    try:
        client.execute()
    except Exception as error:  # any failure (cell error, timeout, dead kernel) is a failure
        nbformat.write(notebook, EXECUTED)  # keep the outputs up to the failing cell
        print(f"ERROR after {time.perf_counter() - start:.0f} s:\n{error}", file=sys.stderr)
        return 1
    nbformat.write(notebook, EXECUTED)
    print(f"OK: notebook ran in {time.perf_counter() - start:.0f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
