# Project conventions (read by Claude Code)

INF605 final project, Group 17: Eigenfaces (Turk & Pentland, 1991) — notebook, experiments and a
live webcam demo. Python 3.12, managed with `uv` (`uv sync`, `uv run ...`).

- **Library rule (course brief):** the method itself — PCA with the small-matrix trick,
  projection, minimum-distance classification, distance from face space, the face map, thresholds
  and their calibration, cross-validation — is written with NumPy (SciPy only for general FFT
  convolution). scikit-learn / scikit-image / ONNX are allowed **only** in
  `src/eigenfaces/baselines.py` and in notebook comparison cells. OpenCV is used for image I/O,
  colour conversion, resizing, warping, the camera, drawing, and the YuNet helper
  (`cv2.FaceDetectorYN`, face location only). `src/eigenfaces/transforms.py` may use SciPy
  (`ndimage`) and scikit-image to *change test images*, and the notebook may use `skimage.data` as
  a source of non-face images; neither is part of the method.
- Code in `src/eigenfaces/` (imported by the notebook, the demo and the capture tool); English
  names, type hints, NumPy-style docstrings, PEP 8 with line length 100 (`uv run ruff check .`).
- Images are rows of a matrix `X` (n, D) everywhere except where the paper's column matrix `A`
  is shown explicitly. Crops are 112 x 92 (`config.CROP_SHAPE`), grey, values in [0, 1].
- Paths only via `eigenfaces.config` (pathlib) — the code must run on Windows, macOS and Linux.
- Fixed seed `config.SEED`. No network access at run time except the optional ArcFace download.
- Notebook `notebooks/eigenfaces.ipynb` must run top to bottom without a camera:
  `uv run python scripts/run_notebook.py`. Tests: `uv run pytest`.
- Team photos live in `data/team/` and are never committed.
