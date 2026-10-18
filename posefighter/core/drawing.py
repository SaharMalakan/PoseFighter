"""Gemeinsame Zeichenroutinen (Skelett, Text) für Overlay (GALY), Snapshot und Review-Tool.

Die Funktionen rufen nur ``line``/``circle``/``putText``/``rectangle`` auf einem
„Canvas“-Objekt auf. Das kann ein SignalHub-GALY-Objekt sein (Overlay) oder
:class:`CvCanvas`, das direkt mit OpenCV auf ein numpy-Bild zeichnet – so bleibt
``core`` framework-frei und das Skelett sieht überall gleich aus.
"""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np

from posefighter.core.landmarks import EDGES, LEFT_WRIST, RIGHT_WRIST, VIS, is_left, is_right

FONT = cv2.FONT_HERSHEY_SIMPLEX
WHITE = (255, 255, 255)
BLACK = (0, 0, 0)
GREEN = (80, 220, 80)
YELLOW = (0, 220, 255)
RED = (60, 60, 240)
ORANGE = (0, 150, 255)
CYAN = (230, 200, 40)
GREY = (150, 150, 150)
# Seitenfarben (anatomisch): rechts orange, links cyan – hilft beim Rechte-Hand-Test
RIGHT_COLOR, LEFT_COLOR, CENTER_COLOR = ORANGE, CYAN, WHITE


def _ipt(pt: Any) -> tuple[int, int]:
    return round(float(pt[0])), round(float(pt[1]))


class CvCanvas:
    """Zeichnet mit denselben Methoden wie GALY direkt in ein BGR-Bild (uint8)."""

    def __init__(self, image: np.ndarray) -> None:
        self.image = image

    def line(self, pt1, pt2, color, thickness=1, **kwargs) -> None:
        cv2.line(self.image, _ipt(pt1), _ipt(pt2), color, int(thickness), **kwargs)

    def circle(self, org, radius, color, thickness=1, **kwargs) -> None:
        cv2.circle(self.image, _ipt(org), int(radius), color, int(thickness), **kwargs)

    def putText(self, text, org, fontFace=FONT, fontScale=1.0, color=WHITE, thickness=1, **kwargs):
        """Gleiche Signatur wie ``GALY.putText``."""
        cv2.putText(
            self.image, text, _ipt(org), fontFace, fontScale, color, int(thickness), **kwargs
        )

    def rectangle(self, pt1, pt2, color, thickness=-1, alpha=1.0) -> None:
        if alpha >= 1.0:
            cv2.rectangle(self.image, _ipt(pt1), _ipt(pt2), color, int(thickness))
            return
        layer = self.image.copy()
        cv2.rectangle(layer, _ipt(pt1), _ipt(pt2), color, int(thickness))
        cv2.addWeighted(layer, alpha, self.image, 1.0 - alpha, 0.0, dst=self.image)


def text_size(text: str, scale: float, thickness: int) -> tuple[int, int]:
    (w, h), _ = cv2.getTextSize(text, FONT, scale, thickness)
    return w, h


def draw_text(canvas, text: str, org, scale: float, color=WHITE, thickness: int = 2, outline=True):
    """Text mit Schlagschatten, damit er über jedem Kamerabild lesbar bleibt.

    OpenCV 5 rendert mit einer TrueType-Schrift: ``thickness`` 1 = normal, ≥ 2 = fett (alle
    fetten Stufen gleich breit). Eine Kontur über größere ``thickness`` verrutscht daher;
    stattdessen eine um ~2 px versetzte schwarze Kopie in gleicher Stärke.
    """
    if outline:
        off = max(1.0, 2.0 * scale)
        shadow = (float(org[0]) + off, float(org[1]) + off)
        canvas.putText(text, shadow, FONT, scale, BLACK, thickness, lineType=cv2.LINE_AA)
    canvas.putText(text, org, FONT, scale, color, thickness, lineType=cv2.LINE_AA)


def draw_text_centered(
    canvas, text: str, center_x: float, baseline_y: float, scale: float, color=WHITE, thickness=2
) -> None:
    w, _ = text_size(text, scale, thickness)
    draw_text(canvas, text, (center_x - w / 2, baseline_y), scale, color, thickness)


def side_color(index: int) -> tuple[int, int, int]:
    if is_right(index):
        return RIGHT_COLOR
    if is_left(index):
        return LEFT_COLOR
    return CENTER_COLOR


def to_pixels(lm_img: np.ndarray, size: tuple[int, int], mirror: bool) -> np.ndarray:
    """Normierte Landmarks → Pixel im (ggf. gespiegelten) Anzeigebild. ``[33, 2]``."""
    w, h = size
    x = lm_img[:, 0]
    x = 1.0 - x if mirror else x
    return np.stack([x * w, lm_img[:, 1] * h], axis=1)


def draw_skeleton(
    canvas,
    lm_img: np.ndarray,
    size: tuple[int, int],
    mirror: bool,
    min_vis: float = 0.5,
    scale: float | None = None,
    labels: bool = True,
) -> None:
    """Skelett: Seitenfarben, unsichere Gelenke grau, Handgelenke anatomisch mit L/R beschriftet."""
    s = scale if scale is not None else size[1] / 720.0
    px = to_pixels(lm_img, size, mirror)
    vis = np.nan_to_num(lm_img[:, VIS], nan=0.0) if lm_img.shape[1] > VIS else np.ones(len(px))
    thick = max(2, int(4 * s))
    for a, b in EDGES:
        if not (np.isfinite(px[a]).all() and np.isfinite(px[b]).all()):
            continue
        good = min(vis[a], vis[b]) >= min_vis
        if not good:
            color = GREY
        elif is_left(a) and is_left(b):
            color = LEFT_COLOR
        elif is_right(a) and is_right(b):
            color = RIGHT_COLOR
        else:
            color = CENTER_COLOR  # Querverbindungen (Schultern, Hüfte, Kopf)
        canvas.line(tuple(px[a]), tuple(px[b]), color, thick if good else 1, lineType=cv2.LINE_AA)
    for i in sorted({i for edge in EDGES for i in edge}):
        if not np.isfinite(px[i]).all():
            continue
        good = vis[i] >= min_vis
        radius = int((6 if good else 3) * s) + 1
        canvas.circle(tuple(px[i]), radius, side_color(i) if good else GREY, -1)
    if labels:
        for idx, label in ((RIGHT_WRIST, "R"), (LEFT_WRIST, "L")):
            if np.isfinite(px[idx]).all() and vis[idx] >= min_vis:
                org = (px[idx][0] + 10 * s, px[idx][1] - 10 * s)
                draw_text(canvas, label, org, 1.0 * s, side_color(idx), 2)
