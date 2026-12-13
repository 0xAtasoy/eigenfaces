# Eigenfaces (Turk & Pentland, 1991) — INF605 Group 17

Our own Python implementation of M. Turk and A. Pentland, "Eigenfaces for Recognition",
*Journal of Cognitive Neuroscience* 3(1), 71–86, 1991: PCA with the paper's small-matrix trick,
face recognition by minimum distance in face space, and face detection by distance from face
space (the face map). The project has four parts:

- `notebooks/eigenfaces.ipynb` — the method step by step, results of the paper reproduced,
  Improved Eigenfaces, comparisons, experiments on our own photos and a summary;
- `eigenfaces-demo` — a live webcam demo that enrols people, recognises them and rejects
  strangers;
- `eigenfaces-capture` — the tool we took our own photos with;
- `src/eigenfaces/` — the code imported by all of them, with unit tests in `tests/`.

## Brief requirements

| Brief requirement | Where |
|---|---|
| 1. Our implementation of the method, step by step, with short explanations | Notebook **Section 1** (mean face, small-matrix trick, eigenfaces, projection, recognition, distance from face space, face map); code in `src/eigenfaces/eigenfaces.py`, `recognition.py`, `face_map.py` |
| 2. At least one result from the paper, reproduced | Notebook **Section 2** (Experiment 1: lighting, orientation, size; Experiment 2: threshold; Figure 4) |
| 3. Experiments on our own images, including the main parameters | Notebook **Sections 4–5** (Improved Eigenfaces, including the paper's Gaussian window in 4.6; our photos: $M'$, threshold, ablation, enrolment images, image size, our detector) |
| 4. Comparison with the library function `sklearn.decomposition.PCA` | Notebook **Section 3** (plus Fisherfaces, LBPH and optional ArcFace in 4.5) |
| Notebook runs from top to bottom | `uv run python scripts/run_notebook.py` (also without a camera and without our photos) |
| `requirements.txt` | in the repository root (exported from `uv.lock`) |
| Test images | AT&T faces in `data/att_faces/`; our photos via Google Drive (see *Data*) |
| Live demo | `uv run eigenfaces-demo` (see *Live demo*) |

## Setup

The project uses Python 3.12 and [uv](https://docs.astral.sh/uv/), which installs the right
Python version and the exact package versions from `uv.lock`.

1. Install uv (once per machine):

   - **Windows** (PowerShell):
     `powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"`
   - **macOS / Linux**: `curl -LsSf https://astral.sh/uv/install.sh | sh`
     (or `brew install uv` on macOS)

2. In the repository folder, create the environment (`.venv/`):

   ```
   uv sync
   ```

3. Check that everything works:

   ```
   uv run pytest
   uv run python scripts/run_notebook.py
   ```

**Without uv (pip).** Create a Python 3.12 virtual environment and install the pinned packages
and the project:

- Windows: `py -3.12 -m venv .venv`, then `.venv\Scripts\activate`
- macOS / Linux: `python3.12 -m venv .venv`, then `source .venv/bin/activate`

```
pip install -r requirements.txt
pip install -e .
```

The commands below then work without the `uv run` prefix.

## Live demo

```
uv run eigenfaces-demo --people <member1> <member2>
```

The window shows the camera picture with a corner-bracket face box, translucent label pill —
**green** for a known person, **red** "Unknown", **grey** "Not a face", **amber** while
enrolling — and bottom HUD bar (active detector, FPS, enrolment progress), next to a dark-slate
side dashboard with the input crop, its reconstruction from face space, live gauge bars for class
distance ($\varepsilon_k$ vs $\theta_\text{class}$) and distance from face space (DFFS vs
$\theta_\text{face}$), per-person distance bars, the face-map $\varepsilon$, enrolled people and
shortcut chips. The reconstruction shows the crop as the model sees it: after the Gaussian window
and weighted standardisation. When no face is found, the camera view shows a **no face** pill
(top left).

**Pipeline for every frame.** Locate the face (YuNet or our face map) → align it to a 112 × 92
grey crop → weighted-standardise it and multiply by the paper's **Gaussian window**
$\sigma = (40, 30)$ pixels, centred on the face ("eliminating the background"; notebook 4.6) →
project it into face space → nearest enrolled crop (cosine distance) → the two thresholds.

| Key | Action |
|---|---|
| **1 – 9** | enrol the person with that number (names from `--people`): follow the yellow instructions until 40 crops are collected (about 30 s) |
| **D** | switch the face locator: YuNet (helper) ↔ our face-map detector |
| **R** | reset: forget every enrolled person |
| **[** / **]** | $\theta_\text{face}$ × 0.9 / × 1.1 |
| **P** | screenshot to `results/demo_<time>.png` (git-ignored: it shows faces) |
| **Q** / **ESC** | quit |

**Guided enrolment.** The demo gives 10 instructions and keeps 4 crops for each: straight, left,
right, up, down, smile, closer, further, glasses off, straight again. After a new instruction it
waits 1.5 s (4 s for the glasses), then keeps a crop every 0.4 s; it pauses while no face is found
or the face runs off the picture. Keep your glasses on until the glasses step, so that you are
enrolled with and without them; without glasses just look straight. With our face-map detector
the face has to stay in the guide box, so "closer" and "further" become "straight".

The trackbar **theta x1000** shows the calibrated $\theta_\text{class}$ and lets you move it
by hand.

Options: `--from-photos` enrols the "enrolled" members of `data/team/roles.json` from their
photos; `--camera N` picks a camera; `--video FILE` reads a video instead of a camera;
`--no-mirror` (only for a video that is already mirrored); `--components 30` ($M'$);
`--far 0.01` (target false accept rate); `--face-map` starts with our detector; `--no-window`
switches the Gaussian window off; `--headless` and `--max-frames N` run without a window and print
one line per frame (used by the tests); `--log FILE` writes the same lines to a file (utf-8), also
in the live window, so that a live test can be evaluated afterwards:

```
frame   12: levent  d=0.036 dffs=23.9 theta=0.190 levent=0.036 ozan=0.311
frame   13: no face
```

(label, distance to the nearest enrolled crop, distance from face space, $\theta_\text{class}$ and
the distance to each enrolled person). To compare with and without the window:

```
uv run eigenfaces-demo --people <member1> <member2> --no-window
```

**How the thresholds are set.** After every enrolment the demo rebuilds face space from the
aligned AT&T faces plus the enrolled crops (Improved Eigenfaces: aligned crops multiplied by the
paper's Gaussian window, standardised, cosine distance, 1-NN, $M' = 30$). The window lowers the
accuracy on raw, uncentred images but costs nothing on aligned crops and helps strongly when the
background changes (notebook 4.6), so the demo uses it only on its aligned crops.

- $\theta_\text{class}$ accepts at most 1 % (`--far`) of the strangers it knows: the AT&T faces and
  the enrolled members mistaken for each other. Because the AT&T faces come from another camera
  and are far away, the threshold is pulled towards the distances of the enrolled members to
  their own other crops. Both thresholds are printed in the terminal. On our photos this
  calibration is still too loose for a stranger in the same room (notebook 5.2): use the
  trackbar to tighten it.
- $\theta_\text{face}$ is 1.45 × the larger 99th percentile of the distance from face space over
  the enrolled crops and the background AT&T faces.

**Our face-map detector.** Our face-map detector (key **D**) slides a tight 24 × 22 inner-face
window (eyes, nose, mouth — excluding hair, walls and shoulders) over the frame at 10 face sizes
scaled proportionally to the frame height. It scores every window in one FFT pass using the
window-normalised distance from face space (DFFS) plus the Mahalanobis distance *in* face space
(DIFS) with a positive mean-face correlation gate, and rejects windows above a threshold
calibrated from the training faces (so an empty white wall reports **no face**). Before anybody
is enrolled (and while enrolling) it shows a **guide box**: put the face in the box with the eyes
on the line and press 1. Afterwards it tracks the face near the previous box and searches the
whole frame every 15 frames, preferring moving regions (as the paper does). YuNet remains the
default because it also provides 5 landmarks for alignment and is faster and more reliable on
still photos (notebook 5.5).

**The room space (our extension, not in the paper).** Distance from face space alone often prefers
a piece of wall or furniture to the real face. While enrolling, the demo therefore also cuts
random windows *beside* the face out of the same frames and builds a second eigenspace from them,
the space of the room. The detector then looks for the smallest $\varepsilon^2 -
\varepsilon_\text{room}^2$ (near face space **and** far from the room space) and reports
**no face** if it is above a threshold halfway between the enrolled faces and the most face-like
room windows. So enrol in the room where the demo runs, with nobody else in the picture; after
moving to another room press **R** and enrol again. `--from-photos` learns the room of the
photos, not the one in front of the camera.

**Class script.**

1. `uv run eigenfaces-demo --people <member1> <member2>` on the instructor's camera.
2. Member 1 presses **1** and follows the instructions until the enrolment is done; then member 2
   presses **2**. Both are recognised (green).
3. The third member, never enrolled, steps in front of the camera: **Unknown** (red). With
   nobody in the picture the view says **no face**.
4. Key **D**: the same with our face-map detector.

**Camera troubleshooting.** The demo (and the capture tool) try the cameras 0–3 with the
back-ends of the operating system and keep the first one that delivers a real picture. If none
works, they stop with a hint:

- **Windows**: Settings → Privacy & security → Camera: turn on *Camera access* and *Let desktop
  apps access your camera*. Close Teams, Zoom or browser tabs that use the camera, and open a
  privacy shutter. Try `--camera 1` for an external camera.
- **macOS**: System Settings → Privacy & Security → Camera: allow the app you start the demo
  from (Terminal, iTerm, VS Code), then quit and restart that app.
- **Linux**: check `ls /dev/video*` and that your user is in the `video` group
  (`sudo usermod -aG video $USER`, then log out and in again).

**Without a camera** use a recorded video: `uv run eigenfaces-demo --video clip.mp4`. Frames are
mirrored like the camera picture (the enrolment photos are mirrored too); add `--no-mirror` only
for a video that is already mirrored.

## Notebook

- **JupyterLab**: `uv run jupyter lab notebooks/eigenfaces.ipynb`
- **VS Code**: open `notebooks/eigenfaces.ipynb` and choose the kernel of `.venv`
  (*Select Kernel → Python Environments → .venv*); run `uv sync` first.
- **From the command line**: `uv run python scripts/run_notebook.py` runs it from top to bottom
  and writes `notebooks/eigenfaces.executed.ipynb` with all outputs. Figures go to
  `results/figures/`, tables to `results/tables/`.

The notebook needs no camera. Section 5 (our photos) runs only if `data/team/` holds at least two
enrolled and one unknown member; otherwise it says what is missing and is skipped.
**ArcFace** (optional comparison in 4.5) is off by default: `uv sync --extra arcface` and set
`RUN_ARCFACE = True` in the first code cell; it downloads its model once into `models/`.

## Data

- **AT&T Database of Faces** (40 people × 10 grey images, 112 × 92 px) in
  `data/att_faces/s1 … s40/`. If the folder is empty, download the dataset from
  <https://www.kaggle.com/datasets/kasikrit/att-database-of-faces> and copy `s1/` … `s40/` into
  `data/att_faces/` so that `data/att_faces/s1/1.pgm` exists.
  Credit: AT&T Laboratories Cambridge,
  <https://www.cl.cam.ac.uk/research/dtg/attarchive/facedatabase.html>.
- **Our own photos** in `data/team/<name>/*.jpg` with `data/team/roles.json`. They are
  biometric data and are never committed: download the zip from our Google Drive folder and
  unzip it into `data/team/`. See *Team photos* below.
- **YuNet face detector** (MIT licence, from the
  [OpenCV model zoo](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet))
  in `models/face_detection_yunet_2023mar.onnx`.
- The aligned AT&T faces are cached in `results/cache/att_aligned.npz` (rebuilt automatically).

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
  {"enrolled": ["ozan", "levent"], "unknown": ["berke"]}
  ```

  Without this file every folder counts as enrolled.

**Synthetic team for tests (no camera).** `scripts/make_synthetic_session.py` builds a fake
team (alice and bob enrolled, carol unknown) from three AT&T faces, plus a video
`session.avi` (30 frames per person), in a separate folder that the tools use when
`EIGENFACES_ROOT` points to it:

- macOS / Linux:
  `EIGENFACES_ROOT=synthetic uv run python scripts/make_synthetic_session.py synthetic`
- Windows PowerShell:
  `$env:EIGENFACES_ROOT = "synthetic"; uv run python scripts/make_synthetic_session.py synthetic`
  (afterwards `Remove-Item Env:EIGENFACES_ROOT` to use the real data again).

Then, with the same `EIGENFACES_ROOT`:
`uv run eigenfaces-demo --from-photos --video synthetic/session.avi`. The `synthetic/` folder is
git-ignored.

## Repository layout

```
notebooks/eigenfaces.ipynb     the notebook (Sections 1-7)
src/eigenfaces/
  config.py                    paths (pathlib, EIGENFACES_ROOT), seed, crop size, template
  eigenfaces.py                face space: small-matrix trick, projection, distance from face space
  recognition.py               EigenfaceRecognizer: nearest class, four cases, calibration,
                               Gaussian window
  face_map.py                  face map (Eq. 15 corrected, normalised windows), FaceMapDetector,
                               room space
  evaluation.py                splits, cross-validation, one-SE rule, open-set rates, DET
  align.py                     grey conversion, similarity transform, alignment, standardisation
  data.py                      AT&T and team photo loading, roles.json
  transforms.py                image changes for the experiments (size, rotation, light, occlusion)
  baselines.py                 comparison methods only: Fisherfaces, LBPH, ArcFace
  yunet.py                     YuNet wrapper (helper: face location only)
  camera.py                    camera / video input for Windows, macOS, Linux
  hud.py                       shared OpenCV HUD and dashboard drawing primitives
  capture.py                   eigenfaces-capture
  demo.py                      eigenfaces-demo
  viz.py                       plot style and helpers
scripts/run_notebook.py        run the notebook without a browser
scripts/make_synthetic_session.py  fake team and video from AT&T faces
tests/                         pytest unit tests and a headless end-to-end test of the demo
data/att_faces/  data/team/    datasets (team photos never committed)
models/                        YuNet (and the optional ArcFace model)
results/                       figures, tables, cache (generated, git-ignored)
```

## Library rule

The method itself — PCA with the small-matrix trick, projection, minimum-distance
classification, distance from face space, the face map, the thresholds and their calibration,
cross-validation — is written with NumPy (SciPy only for general FFT convolution,
`scipy.signal.fftconvolve`). Libraries provide general tools only:

- **OpenCV**: image I/O, colour conversion, resizing, warping, the camera, drawing, and YuNet
  (`cv2.FaceDetectorYN`), a helper that only **locates** faces so that we can crop and align
  them;
- **Matplotlib** for plots, **pandas** for tables;
- **scikit-learn / scikit-image / ONNX Runtime** only in `src/eigenfaces/baselines.py` and in the
  notebook's comparison cells (`sklearn.decomposition.PCA`, Fisherfaces' LDA, LBP, ArcFace);
  `transforms.py` may use SciPy and scikit-image to change test images, and the notebook takes
  non-face images from `skimage.data`. None of these is part of the method.

## Checks

```
uv run pytest
uv run ruff check .
uv run python scripts/run_notebook.py
```

The 64 tests include `tests/test_demo_headless.py`, which runs the whole demo without a camera
on the synthetic video, `tests/test_enrolment.py` (guided 40-crop live enrolment),
`tests/test_room.py` (the room eigenspace), `tests/test_window.py` (the Gaussian window,
white-wall rejection, live-enrolment threshold stability, the per-frame line and "no face" on an
empty scene), and `tests/test_hud.py` (the shared OpenCV HUD and dashboard rendering for `demo.py`
and `capture.py`).

## AI tools

We used **Claude** (chat) to discuss the paper and plan the project, **Claude Code**
(Anthropic's coding assistant) to write the initial code, tests, notebook text and this README
step by step from our prompts, and **Google Antigravity (Gemini)** to audit the project,
diagnose and fix live webcam demo issues (white-wall rejection, weighted standardisation with
the Gaussian window, the inner-face DIFS + DFFS side-lighting-invariant face-map detector, and
live-enrolment threshold calibration), modernize the OpenCV HUD/dashboard UI in `demo.py` and
`capture.py` (`hud.py`), add regression tests, and align Section 5 of the notebook with the
executed results. Every number in the notebook comes from running the code; we checked the code
against the paper and course brief ourselves. All prompts are recorded in `PROMPTS.md`, and the
final report discloses the use in detail.

## References

1. M. Turk and A. Pentland, "Eigenfaces for Recognition," *Journal of Cognitive Neuroscience*,
   3(1), 71–86, 1991. doi:10.1162/jocn.1991.3.1.71
2. L. Sirovich and M. Kirby, "Low-dimensional procedure for the characterization of human
   faces," *J. Opt. Soc. Am. A*, 4(3), 519–524, 1987.
3. R. Everson and L. Sirovich, "Karhunen–Loève procedure for gappy data," *J. Opt. Soc. Am. A*,
   12(8), 1657–1664, 1995.
4. P. N. Belhumeur, J. P. Hespanha and D. J. Kriegman, "Eigenfaces vs. Fisherfaces," *IEEE
   TPAMI*, 19(7), 711–720, 1997.
5. T. Ahonen, A. Hadid and M. Pietikäinen, "Face Description with Local Binary Patterns,"
   *IEEE TPAMI*, 28(12), 2037–2041, 2006.
6. J. Deng, J. Guo, N. Xue and S. Zafeiriou, "ArcFace: Additive Angular Margin Loss for Deep
   Face Recognition," *CVPR*, 2019.
7. W. Wu, H. Peng and S. Yu, "YuNet: A Tiny Millisecond-level Face Detector," *Machine
   Intelligence Research*, 20, 656–665, 2023.

## Licences

- Our code: for the INF605 course project.
- **YuNet** model: MIT licence (OpenCV model zoo).
- **ArcFace** (InsightFace `buffalo_sc`, optional): the models are for **non-commercial
  research use only**; the model is downloaded at run time and not part of the repository.
- **AT&T Database of Faces**: AT&T Laboratories Cambridge; please credit them when using it.
