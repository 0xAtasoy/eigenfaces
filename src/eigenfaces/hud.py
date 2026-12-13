"""Shared OpenCV HUD and dashboard drawing primitives for ``demo.py`` and ``capture.py``.

Uses only OpenCV drawing primitives and NumPy (no extra GUI dependencies) so the live tools
remain fast, portable across Windows, macOS and Linux, and compliant with the course library
rule.
"""

import unicodedata

import cv2
import numpy as np

# Modern dark-slate palette (OpenCV BGR order)
BG: tuple[int, int, int] = (30, 24, 20)  # #14181E deep slate background
CARD: tuple[int, int, int] = (46, 36, 30)  # #1E242E elevated card surface
BORDER: tuple[int, int, int] = (74, 60, 50)  # #323C4A subtle hairline border
TRACK: tuple[int, int, int] = (64, 52, 44)  # #2C3440 gauge / progress track
TEXT: tuple[int, int, int] = (242, 240, 236)  # crisp near-white text
MUTED: tuple[int, int, int] = (168, 158, 148)  # secondary labels
ACCENT: tuple[int, int, int] = (235, 165, 60)  # #3CA5EB sky-blue accent
GREEN: tuple[int, int, int] = (115, 210, 65)  # #41D273 emerald (known / capturing)
RED: tuple[int, int, int] = (85, 85, 240)  # #F05555 coral red (Unknown / error)
AMBER: tuple[int, int, int] = (65, 200, 245)  # #F5C841 warm amber (enrolling / guide)
GREY: tuple[int, int, int] = (155, 150, 145)  # neutral grey (Not a face / idle)
WHITE: tuple[int, int, int] = (255, 255, 255)
BLACK: tuple[int, int, int] = (0, 0, 0)

FONT = cv2.FONT_HERSHEY_SIMPLEX
FONT_BOLD = cv2.FONT_HERSHEY_DUPLEX
_TURKISH = str.maketrans("çğıöşüÇĞİÖŞÜ", "cgiosuCGIOSU")


def ascii_text(text: str) -> str:
    """Convert text to OpenCV-safe ASCII, mapping Turkish letters to their base letters."""
    normalised = unicodedata.normalize("NFKD", text.translate(_TURKISH))
    return normalised.encode("ascii", "ignore").decode("ascii")


def text_size(
    text: str, scale: float = 0.5, thickness: int = 1, bold: bool = False
) -> tuple[int, int]:
    """Return ``(width, height)`` in pixels of rendered ASCII text."""
    font = FONT_BOLD if bold else FONT
    (w, h), _ = cv2.getTextSize(ascii_text(text), font, scale, thickness)
    return w, h


def draw_text(
    image: np.ndarray,
    text: str,
    origin: tuple[int, int],
    color: tuple[int, int, int] = TEXT,
    scale: float = 0.5,
    thickness: int = 1,
    outline: bool = False,
    bold: bool = False,
) -> None:
    """Draw anti-aliased ASCII text, optionally with a dark shadow outline."""
    clean = ascii_text(text)
    font = FONT_BOLD if bold else FONT
    if outline:
        cv2.putText(image, clean, origin, font, scale, BLACK, thickness + 3, cv2.LINE_AA)
    cv2.putText(image, clean, origin, font, scale, color, thickness, cv2.LINE_AA)


def blend_rect(
    image: np.ndarray,
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    color: tuple[int, int, int],
    alpha: float = 0.72,
) -> None:
    """Fill a rectangle blended with the underlying pixels (clamped safely to image bounds)."""
    h, w = image.shape[:2]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w, x2), min(h, y2)
    if x2 <= x1 or y2 <= y1:
        return
    roi = image[y1:y2, x1:x2]
    overlay = np.empty_like(roi)
    overlay[:] = color
    cv2.addWeighted(overlay, alpha, roi, 1.0 - alpha, 0.0, dst=roi)


def draw_card(
    image: np.ndarray,
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    fill: tuple[int, int, int] = CARD,
    border: tuple[int, int, int] = BORDER,
) -> None:
    """Draw an opaque dark-slate dashboard card with a 1 px hairline border."""
    cv2.rectangle(image, (x1, y1), (x2, y2), fill, -1)
    cv2.rectangle(image, (x1, y1), (x2, y2), border, 1, cv2.LINE_AA)


def draw_corners(
    image: np.ndarray,
    box: tuple[float, float, float, float],
    color: tuple[int, int, int],
    thickness: int = 3,
    length_ratio: float = 0.18,
    fill_alpha: float = 0.06,
) -> None:
    """Draw a modern corner-bracket bounding box with a subtle translucent tint."""
    x, y, bw, bh = (int(round(v)) for v in box)
    x2, y2 = x + bw, y + bh
    if fill_alpha > 0:
        blend_rect(image, x, y, x2, y2, color, fill_alpha)
    # Subtle full hairline outline
    cv2.rectangle(image, (x, y), (x2, y2), color, 1, cv2.LINE_AA)
    # Bold L-shaped corner brackets
    arm = max(12, min(32, int(round(min(bw, bh) * length_ratio))))
    for cx, cy, dx, dy in (
        (x, y, arm, arm),
        (x2, y, -arm, arm),
        (x, y2, arm, -arm),
        (x2, y2, -arm, -arm),
    ):
        cv2.line(image, (cx, cy), (cx + dx, cy), color, thickness, cv2.LINE_AA)
        cv2.line(image, (cx, cy), (cx, cy + dy), color, thickness, cv2.LINE_AA)


def draw_dashed_line(
    image: np.ndarray,
    x1: int,
    x2: int,
    y: int,
    color: tuple[int, int, int],
    dash: int = 8,
    gap: int = 6,
    thickness: int = 1,
) -> None:
    """Draw a horizontal dashed line from ``x1`` to ``x2`` at row ``y``."""
    step = dash + gap
    for start in range(x1, x2, step):
        end = min(start + dash, x2)
        cv2.line(image, (start, y), (end, y), color, thickness, cv2.LINE_AA)


def draw_pill(
    image: np.ndarray,
    text: str,
    origin: tuple[int, int],
    fill: tuple[int, int, int] = BG,
    text_color: tuple[int, int, int] = WHITE,
    border_color: tuple[int, int, int] | None = None,
    dot_color: tuple[int, int, int] | None = None,
    alpha: float = 0.84,
    scale: float = 0.52,
    thickness: int = 1,
    pad_x: int = 10,
    pad_y: int = 6,
    bold: bool = False,
) -> tuple[int, int]:
    """Draw a translucent pill badge at top-left ``origin`` and return ``(width, height)``."""
    clean = ascii_text(text)
    tw, th = text_size(clean, scale, thickness, bold=bold)
    dot_space = 14 if dot_color is not None else 0
    pw = tw + dot_space + 2 * pad_x
    ph = th + 2 * pad_y
    x, y = origin
    blend_rect(image, x, y, x + pw, y + ph, fill, alpha)
    if border_color is not None:
        cv2.rectangle(image, (x, y), (x + pw, y + ph), border_color, 1, cv2.LINE_AA)
    if dot_color is not None:
        cv2.circle(image, (x + pad_x + 4, y + ph // 2), 4, dot_color, -1, cv2.LINE_AA)
    draw_text(
        image, clean, (x + pad_x + dot_space, y + pad_y + th - 1), text_color,
        scale, thickness, bold=bold,
    )
    return pw, ph


def draw_progress(
    image: np.ndarray,
    x: int,
    y: int,
    width: int,
    height: int,
    fraction: float,
    fill_color: tuple[int, int, int] = AMBER,
    track_color: tuple[int, int, int] = TRACK,
) -> None:
    """Draw a horizontal progress bar for ``fraction`` clamped to [0, 1]."""
    cv2.rectangle(image, (x, y), (x + width, y + height), track_color, -1)
    fill_w = int(round(width * float(np.clip(fraction, 0.0, 1.0))))
    if fill_w > 0:
        cv2.rectangle(image, (x, y), (x + fill_w, y + height), fill_color, -1)
    cv2.rectangle(image, (x, y), (x + width, y + height), BORDER, 1)


def draw_gauge(
    image: np.ndarray,
    x: int,
    y: int,
    width: int,
    height: int,
    value: float | None,
    limit: float,
    threshold: float | None,
    fill_color: tuple[int, int, int],
    track_color: tuple[int, int, int] = TRACK,
) -> None:
    """Draw a live metric gauge bar with a crisp white vertical threshold tick mark."""
    cv2.rectangle(image, (x, y), (x + width, y + height), track_color, -1)
    if value is not None and limit > 0:
        if np.isposinf(value):
            ratio = 1.0
        elif np.isfinite(value):
            ratio = float(np.clip(value / limit, 0.0, 1.0))
        else:
            ratio = 0.0
        fill_w = int(round(width * ratio))
        if fill_w > 0:
            cv2.rectangle(image, (x, y), (x + fill_w, y + height), fill_color, -1)
    cv2.rectangle(image, (x, y), (x + width, y + height), BORDER, 1)
    if threshold is not None and np.isfinite(threshold) and limit > 0:
        tx = x + int(round(width * float(np.clip(threshold / limit, 0.0, 1.0))))
        cv2.line(image, (tx, y - 2), (tx, y + height + 2), WHITE, 2, cv2.LINE_AA)


def draw_key_chip(
    image: np.ndarray,
    key_label: str,
    desc: str,
    x: int,
    y: int,
    scale: float = 0.42,
) -> int:
    """Draw a compact ``[KEY] action`` chip and return the next ``x`` coordinate."""
    kw, kh = text_size(key_label, scale, 1)
    dw, _ = text_size(desc, scale, 1)
    box_w = kw + 10
    box_h = kh + 8
    cv2.rectangle(image, (x, y), (x + box_w, y + box_h), BG, -1)
    cv2.rectangle(image, (x, y), (x + box_w, y + box_h), BORDER, 1)
    draw_text(image, key_label, (x + 5, y + kh + 3), AMBER, scale, 1)
    draw_text(image, desc, (x + box_w + 5, y + kh + 3), TEXT, scale, 1)
    return x + box_w + dw + 16


def paste_grey_card(
    panel: np.ndarray,
    image: np.ndarray | None,
    x: int,
    y: int,
    target_w: int,
    target_h: int,
    placeholder: str = "-",
) -> None:
    """Paste a grey [0, 1] image inside a framed dark slot, or show a centred placeholder."""
    cv2.rectangle(panel, (x - 1, y - 1), (x + target_w, y + target_h), BG, -1)
    if image is not None:
        uint8 = (np.clip(image, 0.0, 1.0) * 255.0).round().astype(np.uint8)
        resized = cv2.resize(uint8, (target_w, target_h), interpolation=cv2.INTER_LINEAR)
        panel[y:y + target_h, x:x + target_w] = cv2.cvtColor(resized, cv2.COLOR_GRAY2BGR)
    else:
        tw, th = text_size(placeholder, 0.44, 1)
        draw_text(panel, placeholder, (x + (target_w - tw) // 2, y + (target_h + th) // 2),
                  MUTED, 0.44, 1)
    cv2.rectangle(panel, (x - 1, y - 1), (x + target_w, y + target_h), BORDER, 1)
