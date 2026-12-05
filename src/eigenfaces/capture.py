"""Capture face photos of one person: ``eigenfaces-capture --name NAME``.

The tool shows the mirrored camera picture and saves a FULL frame (not a crop) every
``--interval`` seconds while YuNet sees a face, until ``--count`` photos are saved. A yellow
instruction (straight, left, right, up, down, smile, closer, further, change the light, straight
again) changes every ``count / 10`` photos, so the photos cover the usual variations. After each
new instruction the tool waits a moment, so that no photo is taken while the head is moving.
Frames where the face runs off the picture are not saved. The aligned crop that the method will
see is shown in a corner. SPACE pauses, Q or ESC quits.

Photos go to ``data/team/<name>/<name>_<NNN>.jpg``; the numbering continues after the files
already there, so the tool can be run several times (for example in different light).
"""

import argparse
import re
import sys
import time
from pathlib import Path

import cv2
import numpy as np

from eigenfaces import config
from eigenfaces.align import align_face, outside_fraction
from eigenfaces.camera import CameraError, FrameSource
from eigenfaces.data import PHOTO_SUFFIXES, write_image
from eigenfaces.yunet import YuNet

INSTRUCTIONS = (
    "Look straight into the camera",
    "Turn your head a bit LEFT",
    "Turn your head a bit RIGHT",
    "Look a bit UP",
    "Look a bit DOWN",
    "Smile",
    "Come a bit CLOSER",
    "Move a bit FURTHER away",
    "Change the light (lamp, window)",
    "Look straight again",
)
SETTLE_S = 1.5  # wait after a new instruction before the next photo (no motion blur)
MAX_OUTSIDE = 0.05  # skip frames where more of the aligned crop lies outside the picture
PREVIEW_SCALE = 1.5

_TURKISH = str.maketrans("çğıöşüÇĞİÖŞÜ", "cgiosucgiosu")
_FONT = cv2.FONT_HERSHEY_SIMPLEX
_YELLOW = (0, 255, 255)  # BGR
_GREEN = (0, 200, 0)
_RED = (0, 0, 255)
_WHITE = (255, 255, 255)
_BLACK = (0, 0, 0)


def safe_name(name: str) -> str:
    """Turn a person's name into a folder and file name that is safe on every OS.

    Turkish letters become their ASCII base letter (``ç ğ ı ö ş ü`` -> ``c g i o s u``), the
    result is lower-cased, and every run of other characters becomes one ``_``.

    Parameters
    ----------
    name : str
        Name as typed, for example ``"Ozan Yiğit"``.

    Returns
    -------
    str
        Safe name, for example ``"ozan_yigit"``.

    Raises
    ------
    ValueError
        If nothing usable is left (empty name or only special characters).
    """
    safe = re.sub(r"[^a-z0-9]+", "_", name.translate(_TURKISH).lower()).strip("_")
    if not safe:
        raise ValueError(f"the name {name!r} has no letters or digits")
    return safe


def next_index(folder: Path) -> int:
    """Return the next photo number in a folder: one more than the highest ``*_<NNN>.jpg``.

    Parameters
    ----------
    folder : Path
        Folder of one person (it may not exist yet).

    Returns
    -------
    int
        1 for an empty or missing folder.
    """
    folder = Path(folder)
    if not folder.is_dir():
        return 1
    numbers = [
        int(match.group(1))
        for path in folder.iterdir()
        if path.suffix.lower() in PHOTO_SUFFIXES
        and (match := re.search(r"_(\d+)$", path.stem)) is not None
    ]
    return max(numbers, default=0) + 1


def _text(image: np.ndarray, text: str, origin: tuple[int, int], color: tuple[int, ...],
          scale: float = 0.65) -> None:
    """Draw text with a dark outline so that it is readable on any background."""
    cv2.putText(image, text, origin, _FONT, scale, _BLACK, 5, cv2.LINE_AA)
    cv2.putText(image, text, origin, _FONT, scale, color, 2, cv2.LINE_AA)


def _paste_preview(view: np.ndarray, crop: np.ndarray) -> None:
    """Show the aligned crop (what the method sees) in the top-right corner."""
    preview = cv2.resize((crop * 255).round().astype(np.uint8), None, fx=PREVIEW_SCALE,
                         fy=PREVIEW_SCALE, interpolation=cv2.INTER_LINEAR)
    h, w = preview.shape
    x, y = view.shape[1] - w - 10, 10
    view[y:y + h, x:x + w] = cv2.cvtColor(preview, cv2.COLOR_GRAY2BGR)
    cv2.rectangle(view, (x - 1, y - 1), (x + w, y + h), _WHITE, 1)


def run(name: str, count: int = 40, interval: float = 0.6, source: FrameSource | None = None,
        detector: YuNet | None = None) -> list[Path]:
    """Show the capture window and save ``count`` photos of one person.

    Parameters
    ----------
    name : str
        Safe person name (see :func:`safe_name`).
    count : int
        Number of photos to save.
    interval : float
        Minimum time between two photos in seconds.
    source : FrameSource, optional
        Camera or video; the first working camera by default. It is released at the end.
    detector : YuNet, optional
        Face locator; a new :class:`YuNet` by default.

    Returns
    -------
    list of Path
        The saved photos (fewer than ``count`` if the user quit early).
    """
    detector = detector or YuNet()
    source = source or FrameSource()
    folder = config.TEAM_DIR / name
    folder.mkdir(parents=True, exist_ok=True)
    index = next_index(folder)
    window = f"eigenfaces-capture: {name}  (SPACE pause, Q/ESC quit)"
    saved: list[Path] = []
    paused, last_shot, step, step_start = False, 0.0, -1, 0.0
    try:
        while len(saved) < count:
            frame = source.read()  # mirrored selfie view; saved as it is
            now = time.monotonic()
            new_step = min(len(saved) * len(INSTRUCTIONS) // count, len(INSTRUCTIONS) - 1)
            if new_step != step:
                step, step_start = new_step, now

            faces = detector.detect(frame)
            face = faces[0] if faces else None
            off_frame = (
                face is not None
                and outside_fraction(face.landmarks, frame.shape) > MAX_OUTSIDE
            )
            waiting = now - step_start < SETTLE_S
            ready = face is not None and not off_frame and not paused and not waiting
            if ready and now - last_shot >= interval:
                path = folder / f"{name}_{index:03d}.jpg"
                write_image(path, frame)
                saved.append(path)
                index, last_shot = index + 1, now

            view = frame.copy()
            if face is not None:
                x, y, w, h = (int(round(v)) for v in face.box)
                cv2.rectangle(view, (x, y), (x + w, y + h), _GREEN if ready else _RED, 2)
                for px, py in face.landmarks:
                    cv2.circle(view, (int(round(px)), int(round(py))), 3, _GREEN, -1)
                _paste_preview(view, align_face(frame, face.landmarks))
            if paused:
                status, color = "PAUSED - press SPACE to continue", _RED
            elif face is None:
                status, color = "No face - look into the camera", _RED
            elif off_frame:
                status, color = "Too close or at the edge - move to the centre", _RED
            elif waiting:
                status, color = f"Get ready ... {SETTLE_S - (now - step_start):.1f} s", _YELLOW
            else:
                status, color = "Capturing", _GREEN
            _text(view, INSTRUCTIONS[step], (10, 30), _YELLOW, 0.75)
            _text(view, status, (10, view.shape[0] - 45), color)
            _text(view, f"Photo {len(saved)}/{count}   SPACE pause   Q/ESC quit",
                  (10, view.shape[0] - 15), _WHITE, 0.55)
            cv2.imshow(window, view)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q"), 27):
                break
            if key == ord(" "):
                paused = not paused
            if cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:  # window closed
                break
    finally:
        source.release()
        cv2.destroyAllWindows()
    return saved


def main(argv: list[str] | None = None) -> int:
    """Command line entry point of ``eigenfaces-capture``."""
    parser = argparse.ArgumentParser(
        prog="eigenfaces-capture",
        description="Capture face photos of one person into data/team/<name>/.",
    )
    parser.add_argument("--name", required=True, help='person name, e.g. "Ozan Yiğit"')
    parser.add_argument("--count", type=int, default=40, help="number of photos (default 40)")
    parser.add_argument("--interval", type=float, default=0.6,
                        help="seconds between photos (default 0.6)")
    parser.add_argument("--camera", type=int, default=None,
                        help="camera index (default: first working camera)")
    parser.add_argument("--video", type=Path, default=None,
                        help="read frames from a video file instead of a camera")
    parser.add_argument("--no-mirror", action="store_true",
                        help="do not mirror the frames (only for an already mirrored video)")
    args = parser.parse_args(argv)
    if args.count < 1 or args.interval < 0:
        parser.error("--count must be at least 1 and --interval not negative")
    try:
        name = safe_name(args.name)
    except ValueError as error:
        parser.error(str(error))

    try:
        detector = YuNet()
        source = FrameSource(camera=args.camera, video=args.video, mirror=not args.no_mirror)
    except (CameraError, FileNotFoundError) as error:
        print(f"eigenfaces-capture: {error}", file=sys.stderr)
        return 1
    saved = run(name, args.count, args.interval, source, detector)
    folder = config.TEAM_DIR / name
    if len(saved) < args.count:
        print(f"Stopped: saved {len(saved)} of {args.count} photos in {folder}")
    else:
        print(f"Saved {len(saved)} photos in {folder}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
