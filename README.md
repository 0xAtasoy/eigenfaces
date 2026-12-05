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

## Team photos

Every member takes their own photos with the capture tool (a webcam is needed; the tool finds
it on Windows, macOS and Linux):

```
uv run eigenfaces-capture --name "Your Name"
```

Look into the camera and follow the yellow instruction (straight, left, right, up, down, smile,
closer, further, change the light, straight again). The tool saves a photo every 0.6 s while it
sees your face, 40 photos in total (`--count`, `--interval` and `--camera N` change this). The
small picture in the corner is the aligned crop that the method will see. SPACE pauses, Q or
ESC quits. **Run it twice, on different days or in different light** (window, ceiling lamp,
desk lamp): the numbering continues, and photos from a second session are what make the
recognition experiments honest. Without a camera, `--video clip.mp4` reads a recorded video.

- The photos are full camera frames, saved as `data/team/<name>/<name>_001.jpg`, … (the name
  is lower-cased, Turkish letters become ASCII: "Ozan Yiğit" → `ozan_yigit`).
- They are **never committed**: faces are biometric data, and `data/team/` is git-ignored. We
  share them as a zip in our Google Drive folder; unzip it into `data/team/`.
- `data/team/roles.json` says who is enrolled (known to the system) and who plays the unknown
  person. The unknown member is never enrolled, so we can test whether the system rejects a
  face it does not know:

  ```json
  {"enrolled": ["berke", "levent"], "unknown": ["ozan"]}
  ```

  Without this file every folder counts as enrolled.

**Synthetic team for tests (no camera).** `scripts/make_synthetic_session.py` builds a fake
team (alice and bob enrolled, carol unknown) from three AT&T faces, plus a video
`session.avi`, in a separate folder that the tools use when `EIGENFACES_ROOT` points to it:

- macOS / Linux:
  `EIGENFACES_ROOT=synthetic uv run python scripts/make_synthetic_session.py synthetic`
- Windows PowerShell:
  `$env:EIGENFACES_ROOT = "synthetic"; uv run python scripts/make_synthetic_session.py synthetic`
  (afterwards `Remove-Item Env:EIGENFACES_ROOT` to use the real data again).

The `synthetic/` folder is git-ignored.
