"""YuNet face locator (OpenCV model zoo, MIT licence).

YuNet is a helper that only LOCATES faces: it returns a box and 5 landmarks per face so that we
can crop and align the face. It is **not** our method. Recognition (eigenfaces, projection,
minimum-distance classification) and our own detector (distance from face space, the face map)
are written with NumPy in this package.
"""

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from eigenfaces import config


@dataclass(frozen=True, eq=False)
class Face:
    """One face found by YuNet, in the coordinates of the image passed to :meth:`YuNet.detect`.

    Attributes
    ----------
    box : tuple of float
        ``(x, y, w, h)`` of the face box in pixels.
    landmarks : np.ndarray
        Read-only ``(5, 2)`` array of ``(x, y)``: right eye, left eye (of the person), nose tip,
        right and left mouth corner.
    score : float
        Detection confidence in [0, 1].
    """

    box: tuple[float, float, float, float]
    landmarks: np.ndarray
    score: float

    def __post_init__(self) -> None:
        landmarks = np.array(self.landmarks, dtype=np.float64).reshape(5, 2)
        landmarks.setflags(write=False)
        object.__setattr__(self, "box", tuple(float(v) for v in self.box))
        object.__setattr__(self, "landmarks", landmarks)
        object.__setattr__(self, "score", float(self.score))


class YuNet:
    """Wrapper around :class:`cv2.FaceDetectorYN`.

    YuNet is a helper that only LOCATES faces (box + 5 landmarks); it is not our method.

    Parameters
    ----------
    model_path : Path or str
        ONNX model file, by default :data:`eigenfaces.config.YUNET_PATH`.
    score_threshold : float
        Faces with a lower confidence are dropped.
    nms_threshold : float
        Overlap threshold of the non-maximum suppression inside YuNet.
    top_k : int
        Number of candidate boxes kept before non-maximum suppression.
    """

    def __init__(
        self,
        model_path: Path | str = config.YUNET_PATH,
        score_threshold: float = 0.7,
        nms_threshold: float = 0.3,
        top_k: int = 5000,
    ) -> None:
        path = Path(model_path)
        if not path.is_file():
            raise FileNotFoundError(
                f"YuNet model not found at {path}. Download face_detection_yunet_2023mar.onnx "
                "from the OpenCV model zoo into the models/ folder (see README.md)."
            )
        self.model_path = path
        self.score_threshold = score_threshold
        # Load from bytes: cv2 cannot open file names with non-ASCII characters on Windows.
        model = np.fromfile(path, dtype=np.uint8)
        self._detector = cv2.FaceDetectorYN.create(
            "onnx", model, np.empty(0, np.uint8), (320, 320), score_threshold, nms_threshold, top_k
        )

    def detect(self, image: np.ndarray, upscale: float = 1.0) -> list[Face]:
        """Find the faces in an image.

        Parameters
        ----------
        image : np.ndarray
            BGR ``uint8`` image, or grey ``uint8`` / float image (floats in [0, 1]).
        upscale : float
            The image is resized by this factor before detection (``> 1`` helps with small
            faces such as the AT&T images, ``< 1`` speeds up large images).

        Returns
        -------
        list of Face
            Faces sorted from the highest to the lowest score, with coordinates in the original
            ``image``.
        """
        bgr = _as_bgr_uint8(image)
        height, width = bgr.shape[:2]
        if upscale != 1.0:
            new_size = (max(1, round(width * upscale)), max(1, round(height * upscale)))
            bgr = cv2.resize(bgr, new_size, interpolation=cv2.INTER_LINEAR)
        scale = np.array([bgr.shape[1] / width, bgr.shape[0] / height])  # exact per-axis factor

        self._detector.setInputSize((bgr.shape[1], bgr.shape[0]))
        _, rows = self._detector.detect(bgr)
        if rows is None:
            return []
        faces = [
            Face(
                box=tuple(row[:4] / np.tile(scale, 2)),
                landmarks=row[4:14].reshape(5, 2) / scale,
                score=row[14],
            )
            for row in rows
        ]
        return sorted(faces, key=lambda face: face.score, reverse=True)


def _as_bgr_uint8(image: np.ndarray) -> np.ndarray:
    """Convert a grey or colour image of any supported dtype to a BGR ``uint8`` image."""
    image = np.asarray(image)
    if np.issubdtype(image.dtype, np.floating):
        image = (np.clip(image, 0.0, 1.0) * 255.0).round().astype(np.uint8)
    elif image.dtype != np.uint8:
        raise TypeError(f"expected a uint8 or float image, got {image.dtype}")
    if image.ndim == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    if image.ndim == 3 and image.shape[2] == 1:
        return cv2.cvtColor(image[:, :, 0], cv2.COLOR_GRAY2BGR)
    if image.ndim == 3 and image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
    if image.ndim == 3 and image.shape[2] == 3:
        return image
    raise ValueError(f"expected a grey or BGR image, got shape {image.shape}")
