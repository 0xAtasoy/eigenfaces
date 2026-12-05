"""Webcam and video input that works on Windows, macOS and Linux.

OpenCV talks to cameras through different back-ends per operating system, and not every
back-end works with every camera. :func:`open_camera` therefore tries several camera indices and
back-ends and keeps the first one that delivers a real (non-black) picture. :class:`FrameSource`
gives the camera and a video file the same interface, so the capture tool and the demo can also
run without a camera.
"""

import sys
from pathlib import Path
from types import TracebackType
from typing import Self

import cv2
import numpy as np

CAMERA_INDICES = (0, 1, 2, 3)
WARMUP_READS = 20  # a camera must deliver a non-black frame within this many reads
BLACK_LEVEL = 5.0  # frames with a lower mean grey value count as black (closed shutter, no access)


class CameraError(RuntimeError):
    """No usable camera (or video) could be opened."""


def _backends() -> list[tuple[str, int]]:
    """Return the OpenCV capture back-ends to try on this operating system, best first."""
    if sys.platform.startswith("win"):
        return [("DSHOW", cv2.CAP_DSHOW), ("MSMF", cv2.CAP_MSMF), ("ANY", cv2.CAP_ANY)]
    if sys.platform == "darwin":
        return [("AVFOUNDATION", cv2.CAP_AVFOUNDATION), ("ANY", cv2.CAP_ANY)]
    return [("V4L2", cv2.CAP_V4L2), ("ANY", cv2.CAP_ANY)]


def _privacy_hint() -> str:
    """Return the usual reason why a camera is blocked on this operating system."""
    if sys.platform.startswith("win"):
        return (
            "Windows: Settings > Privacy & security > Camera: turn on 'Camera access' and "
            "'Let desktop apps access your camera'. Close other apps that use the camera "
            "(Teams, Zoom, a browser tab) and open any privacy shutter on the laptop."
        )
    if sys.platform == "darwin":
        return (
            "macOS: System Settings > Privacy & Security > Camera: allow the app you run this "
            "from (Terminal, iTerm, VS Code), then quit and restart that app."
        )
    return (
        "Linux: check that /dev/video0 exists (ls /dev/video*) and that your user is in the "
        "'video' group (sudo usermod -aG video $USER, then log out and in again)."
    )


def _delivers_frames(capture: cv2.VideoCapture, reads: int = WARMUP_READS) -> bool:
    """Return True if the capture delivers a non-black frame within ``reads`` reads."""
    for _ in range(reads):
        ok, frame = capture.read()
        if ok and frame is not None and frame.size and frame.mean() > BLACK_LEVEL:
            return True
    return False


def open_camera(
    index: int | None = None, width: int = 640, height: int = 480
) -> cv2.VideoCapture:
    """Open the first camera that delivers a real picture.

    Parameters
    ----------
    index : int, optional
        Camera index to use. By default the indices 0 to 3 are tried in turn.
    width, height : int
        Requested frame size; the camera may choose the nearest size it supports.

    Returns
    -------
    cv2.VideoCapture
        An opened capture that has already delivered a non-black frame.

    Raises
    ------
    CameraError
        If no index / back-end combination works. The message says what was tried, how to
        allow camera access on this operating system and how to use a video instead.
    """
    indices = CAMERA_INDICES if index is None else (index,)
    tried = []
    log_level = cv2.getLogLevel()
    cv2.setLogLevel(2)  # errors only: probing missing cameras prints harmless warnings
    try:
        for i in indices:
            for name, api in _backends():
                capture = cv2.VideoCapture(i, api)
                if not capture.isOpened():
                    capture.release()
                    tried.append(f"{i}/{name}: cannot open")
                    continue
                capture.set(cv2.CAP_PROP_FRAME_WIDTH, width)
                capture.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
                if _delivers_frames(capture):
                    return capture
                capture.release()
                tried.append(f"{i}/{name}: no picture (black or no frames)")
    finally:
        cv2.setLogLevel(log_level)
    raise CameraError(
        "No working camera found (tried " + "; ".join(tried) + ").\n"
        + _privacy_hint()
        + "\nWithout a camera, use a recorded video instead: --video path/to/video.mp4"
    )


class FrameSource:
    """Frames from a camera or a video file, shown as a mirrored selfie view.

    Frames are mirrored (flipped left-right) for cameras AND videos. The capture tool saves the
    mirrored frames, so the enrolment photos are mirrored; a video from an ordinary camera app
    is not, and must be mirrored too, otherwise its faces are the mirror images of the
    enrolment photos. Use ``mirror=False`` for a video that is already mirrored. A video starts
    again from the beginning when it reaches its end.

    Parameters
    ----------
    camera : int, optional
        Camera index; by default the first working camera (see :func:`open_camera`).
    video : Path or str, optional
        Video file to read instead of a camera.
    mirror : bool
        Flip every frame left-right.
    width, height : int
        Requested camera frame size (ignored for videos).
    """

    def __init__(
        self,
        camera: int | None = None,
        video: Path | str | None = None,
        mirror: bool = True,
        width: int = 640,
        height: int = 480,
    ) -> None:
        self.mirror = mirror
        self.video = None if video is None else Path(video)
        if self.video is not None:
            if not self.video.is_file():
                raise FileNotFoundError(f"video not found: {self.video}")
            self._capture = self._open_video()
        else:
            self._capture = open_camera(camera, width, height)

    def _open_video(self) -> cv2.VideoCapture:
        """Open the video file (again)."""
        capture = cv2.VideoCapture(str(self.video))
        if not capture.isOpened():
            raise CameraError(f"cannot open video {self.video}")
        return capture

    def read(self) -> np.ndarray:
        """Return the next BGR ``uint8`` frame (mirrored if ``mirror`` is True).

        Raises
        ------
        CameraError
            If the camera stops delivering frames or the video is empty.
        """
        ok, frame = self._capture.read()
        if not ok and self.video is not None:  # end of the video: start again
            self._capture.release()
            self._capture = self._open_video()
            ok, frame = self._capture.read()
        if not ok or frame is None:
            raise CameraError("the camera or video stopped delivering frames")
        return cv2.flip(frame, 1) if self.mirror else frame

    def release(self) -> None:
        """Close the camera or video."""
        self._capture.release()

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.release()
