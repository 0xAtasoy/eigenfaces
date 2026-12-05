# Eigenfaces (Turk & Pentland, 1991) — INF605 Group 17

Our own Python implementation of M. Turk and A. Pentland, "Eigenfaces for Recognition",
*Journal of Cognitive Neuroscience* 3(1), 71–86, 1991: PCA with the paper's small-matrix trick,
face recognition by minimum distance in face space, and face detection by distance from face
space. The project has three parts:

- `notebooks/eigenfaces.ipynb` — the method step by step, a reproduced result from the paper,
  experiments on our own images and a comparison with `sklearn.decomposition.PCA`;
- `src/eigenfaces/` — the code imported by the notebook, the live webcam demo and the photo
  capture tool;
- `tests/` — unit tests (`uv run pytest`).

The method itself is written with NumPy. Libraries are used only for general tools (image I/O,
colour conversion, resizing and warping, plots), for the comparisons, and for YuNet
(`cv2.FaceDetectorYN`), a helper that only locates faces.

## Setup

The project uses Python 3.12 and [uv](https://docs.astral.sh/uv/), which installs the right
Python version and the exact package versions from `uv.lock`.

1. Install uv (once per machine):

   - **Windows** (PowerShell):
     `powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"`
   - **macOS / Linux**: `curl -LsSf https://astral.sh/uv/install.sh | sh`
     (or `brew install uv` on macOS)

2. In the repository folder, create the environment:

   ```
   uv sync
   ```

3. Check that everything works:

   ```
   uv run pytest
   uv run python scripts/run_notebook.py
   ```

Open the notebook with `uv run jupyter lab notebooks/eigenfaces.ipynb`.

Without uv: `pip install -r requirements.txt` followed by `pip install -e .` in a Python 3.12
virtual environment.

## Data

- **AT&T Database of Faces** (40 people × 10 grey images, 112 × 92 px) in
  `data/att_faces/s1 … s40/`. If the folder is empty, download the dataset from
  <https://www.kaggle.com/datasets/kasikrit/att-database-of-faces> and copy `s1/` … `s40/` into
  `data/att_faces/` so that `data/att_faces/s1/1.pgm` exists.
  Credit: AT&T Laboratories Cambridge,
  <https://www.cl.cam.ac.uk/research/dtg/attarchive/facedatabase.html>.
- **Our own photos** in `data/team/<name>/*.jpg` (optional `data/team/roles.json` with
  `{"enrolled": [...], "unknown": [...]}`). They are biometric data and are never committed.
- **YuNet face detector** (MIT licence, from the
  [OpenCV model zoo](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet))
  in `models/face_detection_yunet_2023mar.onnx`.
