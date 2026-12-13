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

from eigenfaces import config, hud
from eigenfaces.align import align_face, outside_fraction
from eigenfaces.camera import CameraError, FrameSource
from eigenfaces.data import PHOTO_SUFFIXES, write_image
from eigenfaces.yunet import Face, YuNet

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
PREVIEW_SCALE = 1.25

_TURKISH = str.maketrans("çğıöşüÇĞİÖŞÜ", "cgiosucgiosu")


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


def draw_capture_view(
    frame: np.ndarray,
    face: Face | None,
    crop: np.ndarray | None,
    step: int,
    saved_count: int,
    target_count: int,
    status: str,
    status_color: tuple[int, int, int],
) -> np.ndarray:
    """Draw the modern HUD overlay for ``eigenfaces-capture``."""
    view = frame.copy()
    fh, fw = view.shape[:2]

    # Face corner-bracket box and landmark dots
    if face is not None:
        hud.draw_corners(view, face.box, status_color, thickness=3)
        for px, py in face.landmarks:
            cv2.circle(view, (int(round(px)), int(round(py))), 3, status_color, -1, cv2.LINE_AA)

    # Top translucent instruction banner with step pill and progress bar
    top_h = 56
    hud.blend_rect(view, 0, 0, fw, top_h, hud.BG, alpha=0.84)
    cv2.line(view, (0, top_h), (fw, top_h), hud.BORDER, 1)
    pw, _ = hud.draw_pill(
        view,
        f"STEP {step + 1}/{len(INSTRUCTIONS)}",
        (12, 10),
        fill=hud.CARD,
        text_color=hud.AMBER,
        border_color=hud.AMBER,
        scale=0.44,
        thickness=1,
        pad_x=8,
        pad_y=5,
    )
    counter = f"{saved_count}/{target_count}"
    cw, _ = hud.text_size(counter, 0.56, 1, bold=True)
    hud.draw_text(view, counter, (fw - cw - 14, 29), hud.TEXT, 0.56, 1, bold=True)
    avail_w = fw - (22 + pw) - cw - 28
    instr = INSTRUCTIONS[step]
    instr_scale = 0.56
    while instr_scale > 0.36 and hud.text_size(instr, instr_scale, 1, bold=True)[0] > avail_w:
        instr_scale -= 0.04
    hud.draw_text(view, instr, (22 + pw, 29), hud.WHITE, instr_scale, 1, bold=True)
    hud.draw_progress(
        view, 12, top_h - 12, fw - 24, 6, saved_count / max(target_count, 1), hud.GREEN
    )

    # Top-right framed aligned crop preview card
    crop_w = int(round(config.CROP_SHAPE[1] * PREVIEW_SCALE))
    crop_h = int(round(config.CROP_SHAPE[0] * PREVIEW_SCALE))
    card_w, card_h = crop_w + 16, crop_h + 28
    card_x, card_y = fw - card_w - 12, top_h + 10
    if card_x > 0 and card_y + card_h < fh - 44:
        hud.blend_rect(view, card_x, card_y, card_x + card_w, card_y + card_h, hud.CARD, 0.86)
        cv2.rectangle(view, (card_x, card_y), (card_x + card_w, card_y + card_h), hud.BORDER, 1)
        hud.draw_text(view, "ALIGNED CROP", (card_x + 8, card_y + 15), hud.MUTED, 0.38, 1)
        hud.paste_grey_card(
            view, crop, card_x + 8, card_y + 21, crop_w, crop_h, placeholder="no face"
        )

    # Bottom translucent status strip with status pill and key chips
    bar_h = 40
    bar_y = max(0, fh - bar_h)
    hud.blend_rect(view, 0, bar_y, fw, fh, hud.BG, alpha=0.84)
    cv2.line(view, (0, bar_y), (fw, bar_y), hud.BORDER, 1)
    hud.draw_pill(
        view,
        status,
        (12, bar_y + 8),
        fill=hud.CARD,
        text_color=hud.WHITE,
        border_color=status_color,
        dot_color=status_color,
        scale=0.46,
        thickness=1,
        pad_x=8,
        pad_y=5,
    )
    if fw >= 420:
        nx = hud.draw_key_chip(view, "SPACE", "Pause", fw - 196, bar_y + 11)
        hud.draw_key_chip(view, "Q", "Quit", nx, bar_y + 11)
    return view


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

            crop = align_face(frame, face.landmarks) if face is not None else None
            if paused:
                status, color = "PAUSED", hud.RED
            elif face is None:
                status, color = "NO FACE - LOOK AT CAMERA", hud.RED
            elif off_frame:
                status, color = "MOVE TO CENTRE", hud.RED
            elif waiting:
                status, color = f"GET READY {SETTLE_S - (now - step_start):.1f}s", hud.AMBER
            else:
                status, color = "CAPTURING", hud.GREEN
            view = draw_capture_view(
                frame, face, crop, step, len(saved), count, status, color
            )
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
