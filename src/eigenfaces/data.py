"""Loading the AT&T faces and our own team photos as grey 112 x 92 crops in [0, 1]."""

import json
import re
import warnings
from pathlib import Path

import cv2
import numpy as np

from eigenfaces.align import align_face, to_grey
from eigenfaces.config import ATT_DIR, CACHE_DIR, CROP_SHAPE, TEAM_DIR
from eigenfaces.yunet import YuNet

ATT_PADDING = 16  # px of edge padding around an AT&T image before detection
ATT_UPSCALE = 2.0  # the AT&T faces are small for YuNet: detect on a 2x larger image
PHOTO_SUFFIXES = {".jpg", ".jpeg"}


def natural_key(path: Path) -> tuple[str | int, ...]:
    """Sort key that orders numbers by value, so ``s2`` comes before ``s10``."""
    parts = re.split(r"(\d+)", path.name)
    return tuple(int(part) if part.isdigit() else part.lower() for part in parts)


def read_image(path: Path, flags: int = cv2.IMREAD_COLOR) -> np.ndarray:
    """Read an image file with OpenCV (also for non-ASCII paths on Windows).

    Parameters
    ----------
    path : Path
        Image file.
    flags : int
        OpenCV read flags, for example ``cv2.IMREAD_GRAYSCALE``.

    Returns
    -------
    np.ndarray
        The decoded image (BGR ``uint8`` for the default flags).
    """
    image = cv2.imdecode(np.fromfile(path, dtype=np.uint8), flags)
    if image is None:
        raise OSError(f"cannot read image {path}")
    return image


def write_image(path: Path, image: np.ndarray, quality: int = 95) -> None:
    """Write an image file with OpenCV (also for non-ASCII paths on Windows).

    Parameters
    ----------
    path : Path
        Target file; its suffix (``.jpg``, ``.png``, ...) selects the format.
    image : np.ndarray
        BGR or grey ``uint8`` image.
    quality : int
        JPEG quality (0-100), used for ``.jpg`` / ``.jpeg`` files.
    """
    path = Path(path)
    params = [cv2.IMWRITE_JPEG_QUALITY, quality] if path.suffix.lower() in PHOTO_SUFFIXES else []
    ok, encoded = cv2.imencode(path.suffix, image, params)
    if not ok:
        raise OSError(f"cannot encode image for {path}")
    encoded.tofile(path)


def load_att(
    root: Path = ATT_DIR, aligned: bool = False, detector: YuNet | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Load the AT&T Database of Faces (40 people x 10 images).

    Folders ``s1 ... s40`` and files ``1.pgm ... 10.pgm`` are sorted numerically, so image
    ``10 * p + i`` is image ``i + 1`` of person ``p`` (label ``p``).

    Parameters
    ----------
    root : Path
        Folder with the subfolders ``s1 ... s40``.
    aligned : bool
        If False, return the original images. If True, pad each image by 16 px (edge values),
        find the face with YuNet on a 2x upscaled copy and warp it onto
        :data:`~eigenfaces.config.TEMPLATE`. Images without a detected face keep their
        original crop (a warning reports how many).
    detector : YuNet, optional
        Detector to use when ``aligned`` is True; a new :class:`YuNet` by default.

    Returns
    -------
    images : np.ndarray
        ``(400, 112, 92)`` float64 images in [0, 1].
    labels : np.ndarray
        ``(400,)`` int labels ``0 ... 39``.
    """
    root = Path(root)
    subfolders = sorted(root.iterdir(), key=natural_key) if root.is_dir() else []
    folders = [d for d in subfolders if d.is_dir() and any(d.glob("*.pgm"))]
    if not folders:
        raise FileNotFoundError(
            f"no AT&T images in {root}. Copy the folders s1 ... s40 there (see README.md)."
        )
    if aligned and detector is None:
        detector = YuNet()

    images, labels, missed = [], [], 0
    for label, folder in enumerate(folders):
        for path in sorted(folder.glob("*.pgm"), key=natural_key):
            grey = to_grey(read_image(path, cv2.IMREAD_GRAYSCALE))
            if grey.shape != CROP_SHAPE:
                grey = cv2.resize(grey, CROP_SHAPE[::-1], interpolation=cv2.INTER_AREA)
            if aligned:
                padded = np.pad(grey, ATT_PADDING, mode="edge")
                faces = detector.detect(padded, upscale=ATT_UPSCALE)
                if faces:
                    grey = align_face(padded, faces[0].landmarks)
                else:
                    missed += 1
            images.append(grey)
            labels.append(label)
    if missed:
        warnings.warn(
            f"YuNet found no face in {missed} AT&T images; they are kept unaligned.",
            stacklevel=2,
        )
    return np.stack(images), np.array(labels)


def load_att_aligned_cached(
    root: Path = ATT_DIR, detector: YuNet | None = None, refresh: bool = False
) -> tuple[np.ndarray, np.ndarray]:
    """Return :func:`load_att` with ``aligned=True``, cached in ``results/cache/att_aligned.npz``.

    Parameters
    ----------
    root : Path
        Folder with the subfolders ``s1 ... s40``.
    detector : YuNet, optional
        Detector used when the cache has to be built.
    refresh : bool
        Rebuild the cache even if it exists.

    Returns
    -------
    images : np.ndarray
        ``(400, 112, 92)`` aligned float64 images in [0, 1].
    labels : np.ndarray
        ``(400,)`` int labels ``0 ... 39``.
    """
    cache = CACHE_DIR / "att_aligned.npz"
    if cache.is_file() and not refresh:
        with np.load(cache) as stored:
            return stored["images"], stored["labels"]
    images, labels = load_att(root, aligned=True, detector=detector)
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache, images=images, labels=labels)
    return images, labels


def read_roles(root: Path = TEAM_DIR) -> dict[str, list[str]]:
    """Read who is enrolled and who plays an unknown person from ``roles.json``.

    Parameters
    ----------
    root : Path
        Team folder with one subfolder of photos per person and optionally ``roles.json``
        of the form ``{"enrolled": [...], "unknown": [...]}``.

    Returns
    -------
    dict
        ``{"enrolled": [folder names], "unknown": [folder names]}``. Without ``roles.json``
        every subfolder is enrolled and nobody is unknown.
    """
    root = Path(root)
    roles_file = root / "roles.json"
    if roles_file.is_file():
        roles = json.loads(roles_file.read_text(encoding="utf-8"))
        return {key: [str(name) for name in roles.get(key, [])] for key in ("enrolled", "unknown")}
    if not root.is_dir():
        return {"enrolled": [], "unknown": []}
    folders = sorted(
        (d for d in root.iterdir() if d.is_dir() and not d.name.startswith(".")), key=natural_key
    )
    return {"enrolled": [d.name for d in folders], "unknown": []}


def load_person_photos(folder: Path, detector: YuNet) -> tuple[np.ndarray, list[Path]]:
    """Find, align and crop the face in every ``.jpg`` photo of one person.

    Parameters
    ----------
    folder : Path
        Folder with the photos (``*.jpg`` / ``*.jpeg``, any letter case).
    detector : YuNet
        Detector that locates the face; the best face of each photo is used.

    Returns
    -------
    crops : np.ndarray
        ``(n, 112, 92)`` float64 aligned crops in [0, 1] (``n = 0`` if no face was found).
    paths : list of Path
        The photos the crops come from; photos without a face are skipped.
    """
    folder = Path(folder)
    photos = sorted(
        (p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in PHOTO_SUFFIXES),
        key=natural_key,
    )
    crops, used = [], []
    for path in photos:
        bgr = read_image(path)
        faces = detector.detect(bgr)
        if faces:
            crops.append(align_face(bgr, faces[0].landmarks))
            used.append(path)
    if not crops:
        return np.empty((0, *CROP_SHAPE)), used
    return np.stack(crops), used


def load_team(root: Path = TEAM_DIR, detector: YuNet | None = None) -> dict[str, np.ndarray]:
    """Load the aligned face crops of every person in the team folder.

    Parameters
    ----------
    root : Path
        Team folder (``data/team``) with one subfolder per person.
    detector : YuNet, optional
        Detector that locates the faces; a new :class:`YuNet` by default.

    Returns
    -------
    dict
        ``{folder name: (n, 112, 92) crops}`` for the enrolled and unknown people (see
        :func:`read_roles`) with at least one face; ``{}`` if there are none.
    """
    root = Path(root)
    roles = read_roles(root)
    folders = [root / name for name in roles["enrolled"] + roles["unknown"]]
    folders = [folder for folder in folders if folder.is_dir()]
    if not folders:
        return {}
    if detector is None:
        detector = YuNet()
    team = {}
    for folder in folders:
        crops, _ = load_person_photos(folder, detector)
        if len(crops):
            team[folder.name] = crops
    return team
