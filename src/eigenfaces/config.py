"""Paths and constants shared by the notebook, the demo, the capture tool and the tests.

All paths are :class:`pathlib.Path` objects built from :data:`ROOT`, so the code runs unchanged on
Windows, macOS and Linux. Set the environment variable ``EIGENFACES_ROOT`` to use another project
folder (for example a copy of the data on an external drive).
"""

import os
from pathlib import Path

import numpy as np


def _repository_root() -> Path:
    """Return the repository root: the first parent of this file that holds pyproject.toml."""
    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / "pyproject.toml").is_file():
            return parent
    return here.parents[2]  # src/eigenfaces/config.py -> repository root


REPO_ROOT: Path = _repository_root()  # where the code lives, even if EIGENFACES_ROOT is set
_root_override = os.environ.get("EIGENFACES_ROOT", "").strip()
ROOT: Path = Path(_root_override).expanduser().resolve() if _root_override else REPO_ROOT

DATA_DIR: Path = ROOT / "data"
ATT_DIR: Path = DATA_DIR / "att_faces"
TEAM_DIR: Path = DATA_DIR / "team"

MODELS_DIR: Path = ROOT / "models"
YUNET_PATH: Path = MODELS_DIR / "face_detection_yunet_2023mar.onnx"

RESULTS_DIR: Path = ROOT / "results"
FIGURES_DIR: Path = RESULTS_DIR / "figures"
TABLES_DIR: Path = RESULTS_DIR / "tables"
CACHE_DIR: Path = RESULTS_DIR / "cache"

SEED: int = 0

CROP_SHAPE: tuple[int, int] = (112, 92)  # (height, width) of every face crop, as in AT&T

# (x, y) of the 5 YuNet landmarks in a 112 x 92 crop, in YuNet's order: right eye, left eye
# (of the person, so image left first), nose tip, right and left mouth corner. These are the
# mean YuNet landmarks of the AT&T faces, made symmetric about the vertical centre line.
TEMPLATE: np.ndarray = np.array(
    [[29.1, 52.2], [61.9, 52.2], [45.5, 70.7], [31.6, 84.2], [59.4, 84.2]]
)
TEMPLATE.setflags(write=False)


def ensure_dirs() -> None:
    """Create the output folders (results, figures, tables, cache, models, team) if missing."""
    for folder in (RESULTS_DIR, FIGURES_DIR, TABLES_DIR, CACHE_DIR, MODELS_DIR, TEAM_DIR):
        folder.mkdir(parents=True, exist_ok=True)
