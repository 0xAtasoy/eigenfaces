<div align="center">

# Eigenfaces

**From-Scratch NumPy Implementation of Turk & Pentland (1991), Empirical Extensions, and Real-Time Webcam Recognition System**

[![Python 3.12](https://img.shields.io/badge/Python-3.12-222222?style=flat-square)](https://www.python.org/)
[![Core: Pure NumPy](https://img.shields.io/badge/Core-Pure%20NumPy-222222?style=flat-square)](#architecture--library-boundary)
[![Tests: 64 passing](https://img.shields.io/badge/Tests-64%20passing-2e7d32?style=flat-square)](#verification)
[![FaceMap: 40+ FPS](https://img.shields.io/badge/FaceMap-40%2B%20FPS-222222?style=flat-square)](#live-webcam-system)
[![License: MIT](https://img.shields.io/badge/License-MIT-222222?style=flat-square)](LICENSE)

[Technical Report (PDF)](report/INF605_Group17_Final_Report.pdf) · [Jupyter Notebook](notebooks/eigenfaces.ipynb) · [Quick Start](#quick-start) · [Live System](#live-webcam-system) · [AI Disclosure](PROMPTS.md)

<br>

<img src="docs/assets/demo.gif" alt="Eigenfaces live demo: known recognition, unknown rejection, pure-NumPy FaceMap detector with room eigenspace, and empty-wall rejection" width="820">

<sub>Real-time execution of <code>eigenfaces-demo</code> on held-out AT&amp;T probes (zero personal biometric data): enrolled recognition (<code>alice</code>, <code>bob</code>), unseen stranger rejection (<code>Unknown</code>), live switch to our pure-NumPy inner-face <code>FaceMapDetector</code> with room eigenspace, and zero empty-wall false positives.</sub>

</div>

<br>

<table>
  <tr>
    <td width="50%" align="center">
      <img src="docs/assets/demo_hud_known.png" alt="Case 1: Known person recognised in emerald green" width="100%"><br>
      <sub><b>Case 1 — Known Person:</b> <code>ε_k = 0.086 &lt; 0.197</code>, <code>DFFS = 29.6 &lt; 39.2</code></sub>
    </td>
    <td width="50%" align="center">
      <img src="docs/assets/demo_hud_unknown.png" alt="Case 2: Unknown stranger rejected in coral red" width="100%"><br>
      <sub><b>Case 2 — Unknown Stranger:</b> <code>ε_k = 0.412 ≥ 0.197</code>, <code>DFFS = 23.3 &lt; 39.2</code></sub>
    </td>
  </tr>
</table>

---

## Overview

This repository is a complete, reproducible from-scratch Python implementation and empirical study of M. Turk and A. Pentland's classic paper *"Eigenfaces for Recognition"* (*Journal of Cognitive Neuroscience*, 1991). Every core algorithmic step—PCA via the small-matrix trick, projection, reconstruction, distance from face space (DFFS), threshold calibration, cross-validation, visible-pixel occlusion recovery, and FFT face-map detection—is implemented directly in **NumPy** (with SciPy used solely for general 2-D FFT convolution). Third-party ML libraries (`scikit-learn`, `scikit-image`, `onnxruntime`) are strictly isolated to verification and baseline comparisons.

### Engineering Highlights

- **Machine-Precision PCA, 5.6× Faster:** Our small-matrix Gram solver (`L = A^T A`) agrees with `sklearn.decomposition.PCA` to `max |Δ|ω|| = 2.4 × 10⁻¹³` with **100% identical decisions (120/120)** while fitting in **43.3 ms** vs. 241.4 ms (full SVD) and 143.4 ms (randomized SVD).
- **1991 Paper Eq. 15 Erratum Verified & Corrected:** Exposes and experimentally verifies two printing errors in Turk & Pentland's Eq. 15 (a `+` sign instead of `−` and a missing square on projected weights), then derives an integral-image window-normalised face map lifting natural-scene detection from **57% → 86%**.
- **Principled Recognition & Occlusion Extensions:** 7-fold cross-validation with the one-standard-error rule (`94.2% → 98.3%` AT&T test accuracy), honest out-of-sample open-set calibration (`56.5% → 75.5%` DIR @ 1% FAR), visible-pixel least-squares projection for eye-band occlusion (**`28.3% → 95.8%`**), and aligned Gaussian windowing (**`+24.8 pp`** under background replacement).
- **Real-Time Webcam System (40+ FPS Pure-NumPy FaceMap):** Guided 40-crop live enrolment, shared zero-dependency OpenCV HUD (`src/eigenfaces/hud.py`), weighted pre-window standardisation + flat-crop rejection eliminating blank-wall false alarms, and a two-stage FFT + sparse BLAS + room-eigenspace detector running at **40.9–44.8 FPS** (`6.5×–24.7×` speedup) with **0/21** empty-wall false positives.

---

## Key Results

| Experiment / Benchmark | Paper Baseline | Ours (Improved) | Notes |
|---|---:|---:|---|
| Small-matrix trick vs. direct eigendecomposition ($D=644, M=200$) | 68.9 ms | **8.1 ms (8.5×)** | `max |Δλ/λ| = 6.4 × 10⁻¹⁴` |
| Verification vs. `sklearn.decomposition.PCA` ($M=280, M'=40$) | 241.4 ms (full SVD) | **43.3 ms (5.6×)** | `max |Δ|ω|| = 2.4 × 10⁻¹³`, 100% match |
| AT&T closed-set test accuracy (40 people, 7/3 split) | 94.2% | **98.3%** | Cosine 1-NN, $M'=30$, 0.2 ms/query |
| AT&T open-set DIR @ 1% target FAR (10 person splits) | 56.5% | **75.5%** | Calibrated & evaluated on disjoint strangers |
| Eye-band occlusion recovery (rows 38–59 masked) | 28.3% | **95.8%** | Visible-pixel least-squares projection |
| Face-map detection on 100 natural scenes (5 backgrounds) | 57.0% (printed) | **86.0%** | Corrected Eq. 15 (62%) → window-normalised |
| Gaussian window $\sigma=(40,30)$ under new background | 35.4% / 64.7% | **76.4% / 89.4%** | `+41.0 pp` (paper rule), `+24.8 pp` (ours) |
| Own webcam photos (`data/team`, 190 aligned crops) | 3.8% DIR | **100.0% Acc / 96.2% DIR** | Unseen team member held out as stranger |
| Live `FaceMapDetector` (640×480, room eigenspace on) | 6.9 FPS (145.5 ms) | **44.8 FPS (22.3 ms)** | 22.2 FPS full scan, **0/21** empty-wall FP |

---

## Visual Results

<table>
  <tr>
    <td width="50%" align="center">
      <img src="docs/assets/eigenfaces.png" alt="First eight eigenfaces and cumulative explained variance" width="100%"><br>
      <sub><b>Eigenfaces &amp; Variance (AT&amp;T):</b> 6 components capture 50% of variance; 111 capture 90%.</sub>
    </td>
    <td width="50%" align="center">
      <img src="docs/assets/face_map_erratum.png" alt="Eq. 15 corrected vs printed face map on coffee scene" width="100%"><br>
      <sub><b>Eq. 15 Erratum Proof:</b> Corrected map matches Eq. 9 to <code>7.1 × 10⁻¹²</code>; printed Eq. 15 diverges by up to 698.</sub>
    </td>
  </tr>
  <tr>
    <td width="50%" align="center">
      <img src="docs/assets/occlusion_recovery.png" alt="Eye-band occlusion reconstruction via visible-pixel projection" width="100%"><br>
      <sub><b>Occlusion Recovery:</b> Visible-pixel projection reconstructs masked eyes and lifts accuracy from 28.3% to 95.8%.</sub>
    </td>
    <td width="50%" align="center">
      <img src="docs/assets/open_set_det.png" alt="Open-set DET curves over 10 person splits" width="100%"><br>
      <sub><b>Open-Set DET Curves:</b> +19.0 pp DIR gain over the paper's rule at 1% target FAR.</sub>
    </td>
  </tr>
</table>

<p align="center">
  <img src="docs/assets/method_comparison.png" alt="AT&T benchmark heatmap comparing Eigenfaces, Fisherfaces, and LBPH" width="760"><br>
  <sub><b>Method Comparison on AT&amp;T:</b> Improved Eigenfaces achieves the highest closed-set accuracy (98.3%) and lowest latency (0.2 ms/query), while Fisherfaces and LBPH generalize better under strong illumination gradients and occlusion.</sub>
</p>

---

## Quick Start

Requires Python 3.12 and [uv](https://docs.astral.sh/uv/) (recommended; exact pinned dependencies from `uv.lock`).

```bash
# 1. Clone and create the virtual environment
git clone https://github.com/0xAtasoy/eigenfaces.git
cd eigenfaces
uv sync

# 2. Run the full test suite and execute the notebook end-to-end (no camera needed)
uv run pytest
uv run python scripts/run_notebook.py

# 3. Launch the live webcam demo
uv run eigenfaces-demo --people alice bob
```

<details>
<summary><strong>Alternative setup without uv (pip) &amp; JupyterLab</strong></summary>

```bash
# Windows: py -3.12 -m venv .venv && .venv\Scripts\activate
# macOS / Linux: python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install -e .

# Run notebook interactively in JupyterLab
uv run jupyter lab notebooks/eigenfaces.ipynb
```

For optional ArcFace baseline comparison in Notebook Section 4.5, run `uv sync --extra arcface` and set `RUN_ARCFACE = True` in cell 1.

</details>

---

## Live Webcam System

```text
Camera Frame ─► Face Locator (YuNet helper or D: Pure-NumPy FaceMap)
             ─► 5-Landmark Similarity Alignment (112×92 greyscale)
             ─► Weighted Pre-Window Standardisation + Flat-Crop Rejection
             ─► Centred Gaussian Window σ=(40,30) ─► Project onto M'=30 Eigenfaces
             ─► Cosine 1-NN + (θ_class, θ_face) 4-Case Decision + 7-Frame Majority Vote
```

### Interactive Controls

| Key | Action |
|---|---|
| `1` – `9` | Guided 40-crop live enrolment (10 pose/expression instructions × 4 crops + room background sampling) |
| `D` | Toggle face locator: **YuNet (helper)** ↔ **FaceMapDetector (our pure-NumPy + FFT detector)** |
| `R` | Reset enrolled people and room eigenspace |
| `[` / `]` | Tighten / loosen $\theta_\text{face}$ (`× 0.9` / `× 1.1`) |
| `theta x1000` | Live trackbar adjusting $\theta_\text{class}$ in real time |
| `P` / `Q` | Save screenshot (`results/`, git-ignored) / Quit |

### Pure-NumPy `FaceMapDetector` Real-Time Optimization

Running 17 face FFTs + 21 room FFTs per scale initially bottlenecked the detector at 6.9 FPS. Splitting `_score_map` into a **2-kernel FFT candidate gate** ($\tilde{\Psi}$, horizontal lighting ramp $g_x$) followed by exact `float64` BLAS scoring on surviving candidates (`≤ 2048` windows), tight tracking-ROI cropping, and single-pass prior+fallback scoring produces numerically identical scores at 40+ FPS:

| Live Scenario (640×480 / 640×360) | Unoptimised (Room On) | Pre-Room Baseline | Optimised (Room On) | Wall FP / Hits |
|---|---:|---:|---:|---:|
| Side-lit dark room (tracking) | 6.9 FPS (145.5 ms) | 13.6 FPS (73.4 ms) | **44.8 FPS (22.3 ms)** | 21/21 hits |
| Normal lighting (tracking) | 9.7 FPS (103.5 ms) | 17.4 FPS (57.6 ms) | **40.9 FPS (24.4 ms)** | 21/21 hits |
| Empty shaded wall (full scan) | 0.9 FPS (1086.8 ms) | 1.9 FPS (522.4 ms) | **22.2 FPS (45.0 ms)** | **0/21 false pos.** |

---

## Architecture & Library Boundary

```text
eigenfaces/
├── notebooks/eigenfaces.ipynb       # End-to-end analysis & experiments (Sections 1–7)
├── report/
│   └── INF605_Group17_Final_Report.pdf  # Full 11-page technical report
├── src/eigenfaces/
│   ├── eigenfaces.py                # [NumPy] Mean face, small-matrix PCA, projection, DFFS, visible-pixel LS
│   ├── recognition.py               # [NumPy] Cosine/Euclidean 1-NN & centroid, 4 cases, FAR calibration, Gaussian window
│   ├── face_map.py                  # [NumPy + fftconvolve] Eq. 15 corrected/normalised maps, FaceMapDetector, room space
│   ├── evaluation.py                # [NumPy] Stratified k-fold CV, one-SE rule, person splits, open-set DET
│   ├── align.py, yunet.py           # [NumPy + OpenCV] 5-landmark similarity transform; YuNet face-location helper only
│   ├── hud.py, camera.py            # [NumPy + OpenCV] Shared dark-slate OpenCV HUD & cross-platform camera I/O
│   ├── demo.py, capture.py          # CLIs: eigenfaces-demo & eigenfaces-capture
│   ├── baselines.py                 # [Comparison only] sklearn PCA, Fisherfaces (LDA), LBPH, optional ArcFace
│   └── config.py, data.py, transforms.py, viz.py
├── scripts/
│   ├── run_notebook.py              # Headless top-to-bottom notebook execution
│   └── make_synthetic_session.py    # Zero-biometric AT&T synthetic video & team generator
├── tests/                           # 64 pytest unit & headless end-to-end regression tests
├── data/att_faces/                  # AT&T Database of Faces (400 images, committed)
└── models/                          # YuNet ONNX locator (MIT)
```

---

## Verification

```bash
uv run pytest                             # 64 passed (PCA equivalence, Eq. 15, CV, enrolment, room space, HUD, headless demo)
uv run ruff check .                       # 0 lint warnings
uv run python scripts/run_notebook.py     # Executes Sections 1–7 top-to-bottom and saves figures/tables
```

---

## Technical Appendices & Course Reference

<details>
<summary><strong>INF605 Final Project Brief Checklist (Group 17)</strong></summary>

| Brief Requirement | Location |
|---|---|
| 1. Step-by-step from-scratch implementation | Notebook **Section 1** (`eigenfaces.py`, `recognition.py`, `face_map.py`) |
| 2. Reproduced paper results | Notebook **Section 2** (Experiment 1, Experiment 2, Figure 4, Eq. 15 erratum) |
| 3. Own-image experiments & parameter studies | Notebook **Sections 4–5** ($M'$, $\theta_\text{class}$, ablation, enrolment count, image size, Gaussian window, FaceMap) |
| 4. Comparison with `sklearn.decomposition.PCA` | Notebook **Section 3** (plus Fisherfaces, LBPH, optional ArcFace in Sec. 4.5) |
| Final Report PDF (method, results, contributions, AI disclosure) | [`report/INF605_Group17_Final_Report.pdf`](report/INF605_Group17_Final_Report.pdf) |
| Top-to-bottom executable notebook & pinned `requirements.txt` | `uv run python scripts/run_notebook.py`, [`requirements.txt`](requirements.txt) |
| Test images & biometric privacy | AT&T in `data/att_faces/`; team webcam photos excluded from Git and shared via Google Drive |
| Live webcam demo | `uv run eigenfaces-demo --people <member1> <member2>` |

</details>

<details>
<summary><strong>Demo CLI Options, Frame Logging &amp; Calibration Details</strong></summary>

```bash
# Enrol from data/team/ photos instead of live camera
uv run eigenfaces-demo --from-photos

# Run on a recorded video and log every frame
uv run eigenfaces-demo --people alice bob --video clip.mp4 --log run.log

# Start directly with our pure-NumPy face-map detector
uv run eigenfaces-demo --people alice bob --face-map

# Compare without the Gaussian window
uv run eigenfaces-demo --people alice bob --no-window
```

Available flags: `--people`, `--from-photos`, `--camera N`, `--video FILE`, `--no-mirror`, `--components 30`, `--far 0.01`, `--face-map`, `--no-window`, `--headless`, `--max-frames N`, `--log FILE`.

- **$\theta_\text{class}$ calibration:** Calibrated at target FAR (`--far`, default 1%) on aligned AT&T strangers and inter-member impostors, pulled toward genuine enrolled intra-class distances (with a single-person safety floor).
- **$\theta_\text{face}$ calibration:** `1.45 × max(99th percentile DFFS of enrolled crops, AT&T background)`, plus flat-crop rejection (`σ_w < s_min`).
- **Room eigenspace:** While enrolling, non-face windows beside the face are sampled into a 20-component room subspace; `FaceMapDetector` scores `score² − ε_room²` to suppress walls and furniture. Re-enrol (`R`) when moving to a new room.

</details>

<details>
<summary><strong>Data, Team Photo Capture &amp; Camera-Free Synthetic Session</strong></summary>

- **AT&T Database of Faces** (40 × 10 greyscale images, 112×92): included in `data/att_faces/s1..s40` (AT&T Laboratories Cambridge).
- **Team webcam dataset (`data/team/`):** Biometric data, git-ignored. Capture guided 40-frame sessions with:
  ```bash
  uv run eigenfaces-capture --name "Your Name"
  ```
  Run twice under different lighting; define roles in `data/team/roles.json` (`{"enrolled": ["ozan", "levent"], "unknown": ["berke"]}`).
- **Camera-free synthetic test session (AT&T `alice`, `bob`, `carol`):**
  ```powershell
  # Windows PowerShell
  $env:EIGENFACES_ROOT = "synthetic"
  uv run python scripts/make_synthetic_session.py synthetic
  uv run eigenfaces-demo --from-photos --video synthetic/session.avi
  Remove-Item Env:EIGENFACES_ROOT
  ```
  ```bash
  # macOS / Linux
  EIGENFACES_ROOT=synthetic uv run python scripts/make_synthetic_session.py synthetic
  EIGENFACES_ROOT=synthetic uv run eigenfaces-demo --from-photos --video synthetic/session.avi
  ```

</details>

<details>
<summary><strong>Camera Troubleshooting (Windows / macOS / Linux)</strong></summary>

`eigenfaces-demo` and `eigenfaces-capture` automatically probe camera indices `0–3` with OS-native backends.
- **Windows:** *Settings → Privacy & security → Camera* → enable *Camera access* and *Let desktop apps access your camera*; close Zoom/Teams/browser tabs holding the camera; try `--camera 1` for USB webcams.
- **macOS:** *System Settings → Privacy & Security → Camera* → grant permission to Terminal / VS Code and restart the app.
- **Linux:** Check `ls /dev/video*` and group membership (`sudo usermod -aG video $USER`).

</details>

<details>
<summary><strong>AI Tool Disclosure</strong></summary>

In accordance with the INF605 Final Project Brief, all AI tools and prompts used during development are logged in [`PROMPTS.md`](PROMPTS.md) and detailed in Section 7 of [`report/INF605_Group17_Final_Report.pdf`](report/INF605_Group17_Final_Report.pdf):
- **Claude (Anthropic, web chat):** Discussing paper derivations, verifying Eq. 10/13/15 typos, and planning implementation stages.
- **Claude Code:** Interactive scaffolding of modules, unit tests, notebook cells, baseline comparisons, guided 40-crop enrolment, and room eigenspace (Prompts 1–12).
- **Google Antigravity (Gemini):** Live-demo failure audit, weighted standardisation & flat-crop rejection, inner-face DIFS+DFFS + side-lighting ramp correlation, 40+ FPS two-stage FFT/BLAS optimization, shared OpenCV HUD (`hud.py`), Git merge resolution, technical report typesetting, and README/demo asset packaging (Prompt 13).

All reported metrics come directly from executing our code, and all equations and library boundaries were independently verified by the group.

</details>

---

## Authors

**INF605 Image Processing — Group 17**

- **Ozan Yiğit Atasoy** — Core PCA (`eigenfaces.py`), alignment & capture pipeline, live demo audit & debugging, 40+ FPS `FaceMapDetector` optimization, OpenCV HUD (`hud.py`)
- **Berke Küçük** — Recognition engine & 4 decision cases (`recognition.py`), paper reproductions, 7-fold CV / open-set DET / occlusion recovery (`evaluation.py`), baselines (`baselines.py`)
- **Levent Berk Karataş** — FFT face map & Eq. 15 erratum (`face_map.py`), live demo architecture & tracking (`demo.py`), Gaussian window study, guided 40-crop enrolment & room eigenspace

## References

1. M. Turk and A. Pentland, *"Eigenfaces for Recognition,"* **Journal of Cognitive Neuroscience**, 3(1):71–86, 1991.
2. L. Sirovich and M. Kirby, *"Low-dimensional procedure for the characterization of human faces,"* **J. Opt. Soc. Am. A**, 4(3):519–524, 1987.
3. R. Everson and L. Sirovich, *"Karhunen–Loève procedure for gappy data,"* **J. Opt. Soc. Am. A**, 12(8):1657–1664, 1995.
4. B. Moghaddam and A. Pentland, *"Probabilistic visual learning for object representation,"* **IEEE TPAMI**, 19(7):696–710, 1997.
5. P. N. Belhumeur, J. P. Hespanha, and D. J. Kriegman, *"Eigenfaces vs. Fisherfaces,"* **IEEE TPAMI**, 19(7):711–720, 1997.
6. T. Ahonen, A. Hadid, and M. Pietikäinen, *"Face Description with Local Binary Patterns,"* **IEEE TPAMI**, 28(12):2037–2041, 2006.
7. J. Deng, J. Guo, N. Xue, and S. Zafeiriou, *"ArcFace: Additive Angular Margin Loss for Deep Face Recognition,"* **CVPR**, 2019.
8. W. Wu, H. Peng, and S. Yu, *"YuNet: A Tiny Millisecond-level Face Detector,"* **Machine Intelligence Research**, 20:656–665, 2023.

## Licences

- **Project code:** [MIT License](LICENSE).
- **YuNet ONNX model:** MIT License ([OpenCV Model Zoo](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet)).
- **AT&T Database of Faces:** AT&T Laboratories Cambridge.
- **ArcFace (optional, not bundled):** Non-commercial research use only (downloaded at runtime if enabled).
