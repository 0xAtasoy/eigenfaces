"""Make a fake team (alice, bob, carol) from AT&T faces, to test everything without a camera.

Usage (run it with EIGENFACES_ROOT set to the same folder, so that the other tools use it):

- macOS / Linux:
  ``EIGENFACES_ROOT=synthetic uv run python scripts/make_synthetic_session.py synthetic``
- Windows PowerShell: ``$env:EIGENFACES_ROOT = "synthetic"`` and then
  ``uv run python scripts/make_synthetic_session.py synthetic``

The people are AT&T subjects s1, s2 and s3. Each face is enlarged 2.6x and placed on a noisy
640 x 480 background, like a webcam frame. The script writes into ``<root>``:

- ``data/team/{alice,bob,carol}/<name>_001.jpg ... _010.jpg``: 10 photos each, saved mirrored
  (``cv2.flip(..., 1)``) as the capture tool does;
- ``data/team/roles.json``: alice and bob enrolled, carol unknown;
- ``session.avi``: an MJPG video (as an ordinary camera records it, not mirrored) of images 6-10
  of each person, 6 frames (0.6 s) per image: 30 frames per person.

The AT&T images and the YuNet model are copied from the repository into ``<root>`` if they are
missing, so that ``<root>`` is a complete project folder.
"""

import json
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np

from eigenfaces import config
from eigenfaces.data import natural_key, read_image, write_image

PEOPLE = {"alice": "s1", "bob": "s2", "carol": "s3"}  # name -> AT&T folder
ROLES = {"enrolled": ["alice", "bob"], "unknown": ["carol"]}
FRAME_SIZE = (640, 480)  # width, height
FACE_SCALE = 2.6
NOISE_STD = 25.0
VIDEO_IMAGES = range(6, 11)  # AT&T images 6..10 of each person
VIDEO_FPS = 10
FRAMES_PER_IMAGE = 6  # 5 images x 6 frames = 30 frames per person


def compose(face: np.ndarray, offset: tuple[int, int], rng: np.random.Generator) -> np.ndarray:
    """Place an enlarged AT&T image on a noisy background, like an (unmirrored) camera frame.

    Parameters
    ----------
    face : np.ndarray
        Grey ``uint8`` AT&T image.
    offset : tuple of int
        ``(dx, dy)`` shift of the face from the centre of the frame in pixels.
    rng : np.random.Generator
        Source of the background noise.

    Returns
    -------
    np.ndarray
        BGR ``uint8`` frame of 640 x 480 pixels.
    """
    width, height = FRAME_SIZE
    big = cv2.resize(face, None, fx=FACE_SCALE, fy=FACE_SCALE, interpolation=cv2.INTER_CUBIC)
    frame = rng.normal(120.0, NOISE_STD, (height, width))
    h, w = big.shape
    x = (width - w) // 2 + offset[0]
    y = (height - h) // 2 + offset[1]
    frame[y:y + h, x:x + w] = big
    return cv2.cvtColor(np.clip(frame, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)


def make_session(root: Path) -> None:
    """Write the fake team, its roles and the session video into ``root``.

    Parameters
    ----------
    root : Path
        Project folder to fill (used as ``EIGENFACES_ROOT``).
    """
    root = Path(root).expanduser().resolve()
    team = root / "data" / "team"
    folders = team.iterdir() if team.is_dir() else []
    others = sorted(d.name for d in folders if d.is_dir() and d.name not in PEOPLE)
    if others:
        raise SystemExit(
            f"Refusing to write the synthetic team into {team}: it holds real people "
            f"({', '.join(others)}). Use an empty folder, for example 'synthetic'."
        )

    # make root a complete project folder: AT&T faces and the YuNet model
    model = Path("models") / config.YUNET_PATH.name
    for relative in (Path("data") / "att_faces", model):
        source, target = config.REPO_ROOT / relative, root / relative
        if not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            if source.is_dir():
                shutil.copytree(source, target)
            else:
                shutil.copy2(source, target)

    rng = np.random.default_rng(config.SEED)
    att = root / "data" / "att_faces"
    width, height = FRAME_SIZE
    writer = cv2.VideoWriter(
        str(root / "session.avi"), cv2.VideoWriter_fourcc(*"MJPG"), VIDEO_FPS, FRAME_SIZE
    )
    if not writer.isOpened():
        raise SystemExit(f"cannot write {root / 'session.avi'}")
    try:
        for name, subject in PEOPLE.items():
            folder = team / name
            folder.mkdir(parents=True, exist_ok=True)
            for old in folder.glob(f"{name}_*.jpg"):  # a re-run replaces the old photos
                old.unlink()
            paths = sorted((att / subject).glob("*.pgm"), key=natural_key)
            for number, path in enumerate(paths, start=1):
                face = read_image(path, cv2.IMREAD_GRAYSCALE)
                offset = (int(rng.integers(-80, 81)), int(rng.integers(-40, 41)))
                frame = compose(face, offset, rng)
                write_image(folder / f"{name}_{number:03d}.jpg", cv2.flip(frame, 1))
                if number in VIDEO_IMAGES:
                    for _ in range(FRAMES_PER_IMAGE):  # fresh noise in every video frame
                        writer.write(compose(face, offset, rng))
    finally:
        writer.release()
    (team / "roles.json").write_text(json.dumps(ROLES, indent=2) + "\n", encoding="utf-8")

    print(f"Synthetic team in {team}: " + ", ".join(f"{n} (10 photos)" for n in PEOPLE))
    print(f"Roles: {ROLES}; video: {root / 'session.avi'} ({width}x{height}, MJPG)")
    if config.ROOT != root:
        print(f"Note: set EIGENFACES_ROOT={root} so that the other tools use this folder.")


def main(argv: list[str] | None = None) -> int:
    """Command line entry point: ``make_synthetic_session.py <root>``."""
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 1:
        print(__doc__.splitlines()[0], "\nusage: make_synthetic_session.py <root>", file=sys.stderr)
        return 2
    make_session(Path(argv[0]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
