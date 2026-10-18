"""Kleine Erweiterung der GALY-Zeichen-API: gefüllte Rechtecke und Polygone mit Transparenz.

GALY kennt nur Linie, Kreis, Text, Blit und Ellipse. Für lesbare HUD-Panels über dem
Kamerabild und für Pfeile brauchen wir halbtransparente Rechtecke bzw. gefüllte Polygone.
Die Befehle werden über SignalHubs eigene Dispatch-Tabelle (``galyCommandTable``)
registriert und respektieren Canvas, Layer-Sichtbarkeit und Layer-Mapping wie die
eingebauten Befehle. Es wird nichts am Framework ersetzt.
"""

from __future__ import annotations

import cv2
import numpy as np
import SignalHub.galy as _galy
from SignalHub import GALY

_RECT = "PF_RECTANGLE"
_POLY = "PF_POLYGON"


class GALYX(GALY):
    """GALY mit zusätzlichen Befehlen :meth:`rectangle` und :meth:`polygon`."""

    def rectangle(
        self,
        pt1: tuple[float, float],
        pt2: tuple[float, float],
        color: tuple[int, int, int],
        thickness: int = -1,
        alpha: float = 1.0,
    ) -> None:
        """Rechteck zwischen ``pt1`` und ``pt2``; ``thickness=-1`` füllt, ``alpha<1`` blendet."""
        self.commands.append(
            _galy.GALYBuffer(_RECT, pt1=pt1, pt2=pt2, color=color, thickness=thickness, alpha=alpha)
        )

    def polygon(
        self,
        points: list[tuple[float, float]] | np.ndarray,
        color: tuple[int, int, int],
        thickness: int = -1,
        alpha: float = 1.0,
    ) -> None:
        """Polygon (z. B. Pfeilspitze); ``thickness=-1`` füllt, ``alpha<1`` blendet."""
        pts = [tuple(map(float, p)) for p in np.asarray(points).reshape(-1, 2)]
        self.commands.append(
            _galy.GALYBuffer(_POLY, points=pts, color=color, thickness=thickness, alpha=alpha)
        )


def _blend_draw(image: np.ndarray, x0: int, y0: int, x1: int, y1: int, draw, alpha: float) -> None:
    """Zeichnet mit ``draw(roi, ox, oy)`` und blendet nur den betroffenen Ausschnitt."""
    h, w = image.shape[:2]
    x0, y0 = max(0, x0), max(0, y0)
    x1, y1 = min(w, x1), min(h, y1)
    if x1 <= x0 or y1 <= y0:
        return
    roi = image[y0:y1, x0:x1]
    if alpha >= 1.0:
        draw(roi, x0, y0)
        return
    layer = roi.copy()
    draw(layer, x0, y0)
    cv2.addWeighted(layer, float(alpha), roi, 1.0 - float(alpha), 0.0, dst=roi)


def _process_rectangle(kwargs: dict, other_data: dict) -> None:
    if _galy.currentCanvas is None or not _galy.currentVisibility:
        return
    p1 = _galy.apply_layer_mapping(kwargs["pt1"])
    p2 = _galy.apply_layer_mapping(kwargs["pt2"])
    t = int(kwargs["thickness"])
    pad = 0 if t < 0 else t
    x0, x1 = sorted((p1[0], p2[0]))
    y0, y1 = sorted((p1[1], p2[1]))

    def draw(roi: np.ndarray, ox: int, oy: int) -> None:
        cv2.rectangle(roi, (x0 - ox, y0 - oy), (x1 - ox, y1 - oy), kwargs["color"], t)

    _blend_draw(
        _galy.currentCanvas.image,
        x0 - pad,
        y0 - pad,
        x1 + pad + 1,
        y1 + pad + 1,
        draw,
        kwargs["alpha"],
    )


def _process_polygon(kwargs: dict, other_data: dict) -> None:
    if _galy.currentCanvas is None or not _galy.currentVisibility:
        return
    pts = np.array([_galy.apply_layer_mapping(p) for p in kwargs["points"]], dtype=np.int32)
    if len(pts) < 2:
        return
    t = int(kwargs["thickness"])
    pad = 0 if t < 0 else t
    x0, y0 = pts.min(axis=0)
    x1, y1 = pts.max(axis=0)

    def draw(roi: np.ndarray, ox: int, oy: int) -> None:
        local = (pts - np.array([ox, oy], np.int32)).reshape(-1, 1, 2)
        if t < 0:
            cv2.fillPoly(roi, [local], kwargs["color"], lineType=cv2.LINE_AA)
        else:
            cv2.polylines(roi, [local], True, kwargs["color"], t, lineType=cv2.LINE_AA)

    _blend_draw(
        _galy.currentCanvas.image,
        int(x0) - pad,
        int(y0) - pad,
        int(x1) + pad + 1,
        int(y1) + pad + 1,
        draw,
        kwargs["alpha"],
    )


_galy.galyCommandTable[_RECT] = _process_rectangle
_galy.galyCommandTable[_POLY] = _process_polygon
