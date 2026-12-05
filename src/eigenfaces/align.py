"""Grey conversion, face alignment and per-image standardisation.

The geometry (the similarity transform that maps the 5 landmarks of a face onto
:data:`eigenfaces.config.TEMPLATE`) is solved here with NumPy least squares. OpenCV is used only
for colour conversion, the final warp of the pixels and resizing.
"""

import cv2
import numpy as np

from eigenfaces.config import CROP_SHAPE, TEMPLATE

_FLAT_STD = 1e-8  # rows with a smaller standard deviation count as flat


def to_grey(image: np.ndarray) -> np.ndarray:
    """Convert an image to a grey float image with values in [0, 1].

    Parameters
    ----------
    image : np.ndarray
        Grey ``(H, W)`` or OpenCV colour ``(H, W, 3)`` BGR / ``(H, W, 4)`` BGRA image. ``uint8``
        is divided by 255, ``uint16`` by 65535; float images are taken to be in [0, 1].

    Returns
    -------
    np.ndarray
        ``(H, W)`` float64 image, clipped to [0, 1].
    """
    image = np.asarray(image)
    if image.ndim == 3 and image.shape[2] == 1:
        image = image[:, :, 0]
    if image.ndim == 3:
        if image.shape[2] not in (3, 4):
            raise ValueError(f"expected 1, 3 or 4 channels, got shape {image.shape}")
        code = cv2.COLOR_BGR2GRAY if image.shape[2] == 3 else cv2.COLOR_BGRA2GRAY
        if image.dtype not in (np.uint8, np.uint16):
            image = image.astype(np.float32)  # cv2.cvtColor has no float64 version
        image = cv2.cvtColor(image, code)
    elif image.ndim != 2:
        raise ValueError(f"expected a 2-D or 3-D image, got shape {image.shape}")

    if image.dtype == np.uint8:
        grey = image / 255.0
    elif image.dtype == np.uint16:
        grey = image / 65535.0
    else:
        grey = image.astype(np.float64)
    return np.clip(grey, 0.0, 1.0)


def similarity_transform(source: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Find the similarity transform (rotation, uniform scale, shift) that maps source to target.

    A similarity transform maps a point ``(x, y)`` to ``(u, v)`` with

    ``u = a x - b y + tx`` and ``v = b x + a y + ty``,

    where ``a = s cos(theta)`` and ``b = s sin(theta)``. Every point pair gives two equations
    that are linear in the unknowns ``(a, b, tx, ty)``:

    ``[x, -y, 1, 0] . (a, b, tx, ty) = u`` and ``[y, x, 0, 1] . (a, b, tx, ty) = v``.

    Stacking them for all pairs gives an over-determined system ``A p = r`` that we solve in the
    least-squares sense with :func:`numpy.linalg.lstsq`.

    Parameters
    ----------
    source : np.ndarray
        ``(n, 2)`` points ``(x, y)``, ``n >= 2``.
    target : np.ndarray
        ``(n, 2)`` points the source points should land on.

    Returns
    -------
    np.ndarray
        ``2 x 3`` matrix ``[[a, -b, tx], [b, a, ty]]`` as used by :func:`cv2.warpAffine`.
    """
    source = np.asarray(source, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    if source.shape != target.shape or source.ndim != 2 or source.shape[1] != 2:
        raise ValueError(f"expected two (n, 2) arrays, got {source.shape} and {target.shape}")
    if len(source) < 2:
        raise ValueError("a similarity transform needs at least 2 point pairs")

    x, y = source[:, 0], source[:, 1]
    ones, zeros = np.ones_like(x), np.zeros_like(x)
    A = np.empty((2 * len(source), 4))
    A[0::2] = np.column_stack([x, -y, ones, zeros])  # equations for u
    A[1::2] = np.column_stack([y, x, zeros, ones])  # equations for v
    r = target.reshape(-1)  # u0, v0, u1, v1, ...

    a, b, tx, ty = np.linalg.lstsq(A, r, rcond=None)[0]
    return np.array([[a, -b, tx], [b, a, ty]])


def align_face(
    grey: np.ndarray, landmarks: np.ndarray, shape: tuple[int, int] = CROP_SHAPE
) -> np.ndarray:
    """Warp a face so that its 5 landmarks land on the template positions.

    Parameters
    ----------
    grey : np.ndarray
        Image that contains the face (grey or BGR; converted with :func:`to_grey`).
    landmarks : np.ndarray
        ``(5, 2)`` landmark positions ``(x, y)`` in ``grey``, in YuNet's order.
    shape : tuple of int
        ``(height, width)`` of the crop. :data:`~eigenfaces.config.TEMPLATE` is defined for
        112 x 92 and is scaled to this shape.

    Returns
    -------
    np.ndarray
        Aligned float64 crop of the given shape, values in [0, 1]. Pixels outside the image take
        the value of the nearest border pixel.
    """
    height, width = shape
    template = TEMPLATE * np.array([width / CROP_SHAPE[1], height / CROP_SHAPE[0]])
    M = similarity_transform(np.asarray(landmarks, dtype=np.float64).reshape(-1, 2), template)
    crop = cv2.warpAffine(
        to_grey(grey),
        M,
        (width, height),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )
    return np.clip(crop, 0.0, 1.0)


def outside_fraction(
    landmarks: np.ndarray, image_shape: tuple[int, ...], shape: tuple[int, int] = CROP_SHAPE
) -> float:
    """Return the fraction of the aligned crop that would lie outside the image.

    :func:`align_face` fills such pixels by repeating the border, which smears the crop. This
    happens when a face is too close to the camera or at the edge of the picture.

    Parameters
    ----------
    landmarks : np.ndarray
        ``(5, 2)`` landmark positions ``(x, y)`` in the image.
    image_shape : tuple of int
        Shape of the image (``(H, W)`` or ``(H, W, channels)``).
    shape : tuple of int
        ``(height, width)`` of the crop.

    Returns
    -------
    float
        Value in [0, 1]; 0 means the whole crop comes from inside the image.
    """
    height, width = shape
    template = TEMPLATE * np.array([width / CROP_SHAPE[1], height / CROP_SHAPE[0]])
    M = similarity_transform(np.asarray(landmarks, dtype=np.float64).reshape(-1, 2), template)
    # invert x' = A x + t to find where every crop pixel comes from in the image
    A, t = M[:, :2], M[:, 2]
    rows, cols = np.mgrid[0:height, 0:width]
    crop_points = np.column_stack([cols.ravel(), rows.ravel()]).astype(np.float64)
    source = (crop_points - t) @ np.linalg.inv(A).T
    image_h, image_w = image_shape[:2]
    outside = (
        (source[:, 0] < 0)
        | (source[:, 0] > image_w - 1)
        | (source[:, 1] < 0)
        | (source[:, 1] > image_h - 1)
    )
    return float(outside.mean())


def crop_box(
    grey: np.ndarray, box: tuple[float, float, float, float], shape: tuple[int, int] = CROP_SHAPE
) -> np.ndarray:
    """Cut a box out of an image and resize it; parts outside the image repeat the edge pixels.

    Parameters
    ----------
    grey : np.ndarray
        Image (grey or BGR; converted with :func:`to_grey`).
    box : tuple of float
        ``(x, y, w, h)`` of the box in pixels; it may reach outside the image.
    shape : tuple of int
        ``(height, width)`` of the result.

    Returns
    -------
    np.ndarray
        Float64 crop of the given shape, values in [0, 1].
    """
    grey = to_grey(grey)
    x, y, w, h = (int(round(v)) for v in box)
    if w < 1 or h < 1:
        raise ValueError(f"box must have a positive size, got {box}")
    rows = np.clip(np.arange(y, y + h), 0, grey.shape[0] - 1)  # clamped indices = edge padding
    cols = np.clip(np.arange(x, x + w), 0, grey.shape[1] - 1)
    crop = grey[np.ix_(rows, cols)]
    shrinking = h > shape[0] or w > shape[1]
    interpolation = cv2.INTER_AREA if shrinking else cv2.INTER_LINEAR
    return cv2.resize(crop, (shape[1], shape[0]), interpolation=interpolation)


def standardize(X: np.ndarray) -> np.ndarray:
    """Give every row (image) zero mean and unit standard deviation.

    This removes the overall brightness and contrast of each image. Flat rows (standard deviation
    below 1e-8) become all zeros.

    Parameters
    ----------
    X : np.ndarray
        One image as a 1-D row of length ``D``, or ``(n, D)`` images as rows.

    Returns
    -------
    np.ndarray
        Float64 array of the same shape as ``X``.
    """
    X = np.asarray(X, dtype=np.float64)
    if X.ndim not in (1, 2):
        raise ValueError(f"expected a 1-D or 2-D array, got shape {X.shape}")
    rows = np.atleast_2d(X)
    centred = rows - rows.mean(axis=1, keepdims=True)
    std = rows.std(axis=1, keepdims=True)
    Z = np.divide(centred, std, out=np.zeros_like(centred), where=std > _FLAT_STD)
    return Z[0] if X.ndim == 1 else Z
