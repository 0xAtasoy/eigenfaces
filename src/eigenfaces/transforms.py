"""Image changes for the robustness experiments: shift, zoom, rotation, lighting, occlusion.

These functions only CHANGE test images, to create the conditions of the experiments (the
paper's lighting, head orientation and head size); they are not part of the method. Every
function takes one grey image ``(H, W)`` with values in [0, 1] and returns a new image of the
same shape. Pixels that come from outside the image repeat the nearest border pixel.
"""

import numpy as np
from scipy import ndimage
from skimage import transform as sk_transform


def shift(image: np.ndarray, dx: float, dy: float = 0.0) -> np.ndarray:
    """Move the image content by ``dx`` pixels to the right and ``dy`` pixels down.

    Parameters
    ----------
    image : np.ndarray
        Grey ``(H, W)`` image.
    dx, dy : float
        Shift in pixels (may be fractional; bilinear interpolation).

    Returns
    -------
    np.ndarray
        Shifted image.
    """
    return ndimage.shift(np.asarray(image, dtype=np.float64), (dy, dx), order=1, mode="nearest")


def zoom(image: np.ndarray, factor: float) -> np.ndarray:
    """Scale the image content about its centre (``factor < 1``: the face gets smaller).

    Parameters
    ----------
    image : np.ndarray
        Grey ``(H, W)`` image.
    factor : float
        Scale factor, for example 0.85.

    Returns
    -------
    np.ndarray
        Zoomed image of the same size.
    """
    image = np.asarray(image, dtype=np.float64)
    centre = (np.array(image.shape[::-1]) - 1) / 2.0  # (x, y)
    # forward map x -> factor * (x - c) + c; warp needs the inverse (output -> input)
    forward = sk_transform.AffineTransform(
        scale=(factor, factor), translation=centre * (1 - factor)
    )
    return sk_transform.warp(image, forward.inverse, order=1, mode="edge", preserve_range=True)


def rotate(image: np.ndarray, degrees: float) -> np.ndarray:
    """Rotate the image content about its centre, counter-clockwise for positive angles.

    Parameters
    ----------
    image : np.ndarray
        Grey ``(H, W)`` image.
    degrees : float
        Rotation angle in degrees.

    Returns
    -------
    np.ndarray
        Rotated image of the same size.
    """
    image = np.asarray(image, dtype=np.float64)
    return sk_transform.rotate(image, degrees, order=1, mode="edge", preserve_range=True)


def light_gradient(image: np.ndarray, strength: float) -> np.ndarray:
    """Light the image unevenly: multiply by a left-to-right ramp ``1 − s … 1 + s``.

    Parameters
    ----------
    image : np.ndarray
        Grey ``(H, W)`` image in [0, 1].
    strength : float
        ``s``, for example 0.3 for ±30 %.

    Returns
    -------
    np.ndarray
        Image clipped to [0, 1].
    """
    image = np.asarray(image, dtype=np.float64)
    ramp = np.linspace(1.0 - strength, 1.0 + strength, image.shape[1])
    return np.clip(image * ramp[None, :], 0.0, 1.0)


def occlude_rows(image: np.ndarray, rows: slice | np.ndarray, value: float = 0.0) -> np.ndarray:
    """Cover rows of the image (for example the eyes or the mouth) with a constant value.

    Parameters
    ----------
    image : np.ndarray
        Grey ``(H, W)`` image.
    rows : slice or np.ndarray
        Rows to cover, for example ``slice(40, 60)``.
    value : float
        Grey value of the cover.

    Returns
    -------
    np.ndarray
        Image with the rows covered.
    """
    covered = np.array(image, dtype=np.float64)
    covered[rows] = value
    return covered
