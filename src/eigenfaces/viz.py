"""Plot helpers: one style and one colour per method for every figure of the project."""

import inspect
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure

from eigenfaces import config

METHOD_COLORS: dict[str, str] = {
    "Eigenfaces (paper)": "#257de0",
    "Improved Eigenfaces": "#f47230",
    "Fisherfaces": "#00b894",
    "LBPH": "#ee7fac",
    "ArcFace": "#008a17",
    "sklearn PCA": "#f2a600",
}

# Colours for data groups (not methods), always taken in this fixed order: slots 1-6 of the
# same validated categorical palette (blue, orange, aqua, yellow, magenta, green).
CATEGORICAL: tuple[str, ...] = ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17")

CROP_PIXELS = config.CROP_SHAPE[0] * config.CROP_SHAPE[1]  # length D of a flat image row


def setup() -> None:
    """Set the Matplotlib style used by all figures of the notebook."""
    plt.rcParams.update(
        {
            "figure.dpi": 100,
            "savefig.dpi": 150,
            "savefig.bbox": "tight",
            "font.size": 10,
            "axes.titlesize": 10,
            "axes.labelsize": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.3,
            "legend.frameon": False,
            "image.cmap": "gray",
        }
    )


def save(fig: Figure, name: str) -> Path:
    """Save a figure as ``results/figures/<name>.png`` and return the path."""
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    path = config.FIGURES_DIR / f"{name}.png"
    fig.savefig(path)
    return path


def show_source(obj: object) -> None:
    """Display the source code of a function or class in the notebook, with syntax colours."""
    from IPython.display import Code, display  # imported here: only needed inside Jupyter

    display(Code(inspect.getsource(obj), language="python"))


def show_images(
    images: np.ndarray,
    titles: list[str] | None = None,
    ncols: int = 8,
    size: float = 1.5,
    vmin: float | None = None,
    vmax: float | None = None,
) -> Figure:
    """Show images in a grid.

    Parameters
    ----------
    images : np.ndarray
        ``(n, H, W)`` images, one ``(H, W)`` image, or flat rows of length ``112 * 92`` (one
        1-D row or ``(n, D)``), which are reshaped to :data:`~eigenfaces.config.CROP_SHAPE`.
    titles : list of str, optional
        One title per image.
    ncols : int
        Maximum number of columns.
    size : float
        Width of one image in inches.
    vmin, vmax : float, optional
        Grey range shared by all images. By default each image is scaled to its own range,
        which suits eigenfaces with negative values.

    Returns
    -------
    Figure
        The Matplotlib figure.
    """
    images = np.asarray(images)
    if images.ndim == 1 and images.size == CROP_PIXELS:
        images = images.reshape(1, *config.CROP_SHAPE)
    elif images.ndim == 2 and images.shape[1] == CROP_PIXELS:
        images = images.reshape(-1, *config.CROP_SHAPE)
    elif images.ndim == 2:
        images = images[None]
    if images.ndim != 3:
        raise ValueError(f"cannot show images of shape {images.shape}")
    if titles is not None and len(titles) != len(images):
        raise ValueError(f"got {len(titles)} titles for {len(images)} images")

    n = len(images)
    ncols = max(1, min(ncols, n))
    nrows = math.ceil(n / ncols)
    aspect = images.shape[1] / images.shape[2]
    title_space = 0.3 if titles is not None else 0.0
    fig, axes = plt.subplots(
        nrows,
        ncols,
        figsize=(ncols * size, nrows * (size * aspect + title_space)),
        squeeze=False,
    )
    for i, ax in enumerate(axes.flat):
        ax.axis("off")
        if i < n:
            ax.imshow(images[i], cmap="gray", vmin=vmin, vmax=vmax)
            if titles is not None:
                ax.set_title(titles[i], fontsize=8)
    fig.tight_layout()
    return fig
