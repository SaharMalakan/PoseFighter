"""Zeichenbausteine des Overlays: Laufsteuerung (Balken, Pfeile, Lot), Debug-Graph, Cues.

Alle Funktionen zeichnen über GALY-kompatible Methoden (``line``/``circle``/``putText``/
``rectangle``/``polygon``) und rechnen nichts, was andere Module brauchen.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np

from posefighter.core.drawing import (
    BLACK,
    GREEN,
    GREY,
    ORANGE,
    WHITE,
    YELLOW,
    draw_text,
    draw_text_centered,
    text_size,
    to_pixels,
)
from posefighter.core.landmarks import head_center, hip_mid

STATE_COLORS = {
    "neutral": WHITE,
    "pending": YELLOW,
    "hold": GREEN,
    "gated": GREY,
    "calibrating": GREY,
}
BAND_COLORS = {"pending": (0, 200, 255), "hold": (60, 200, 60), "gated": (120, 120, 120)}
DIM = (90, 90, 90)


# ------------------------------------------------------------------------------------------
# Main-Canvas: Laufsteuerung
# ------------------------------------------------------------------------------------------


def draw_lean_bar(
    g, loco: dict, size: tuple[int, int], ahead: int, value_range: float = 1.0
) -> None:
    """Horizontaler Lehnbalken unten: Schwellen ±enter/±exit, Marker für das aktuelle d.

    ``ahead`` = Bildrichtung von „vor“ (±1, aus :func:`screen_direction`): Der Balken zeigt
    dorthin, wohin die Person im Anzeigebild schaut.
    """
    w, h = size
    s = h / 720.0
    cx, cy = w / 2, h - 58 * s
    half = 260 * s
    bar_h = 14 * s
    enter = float(loco.get("enter_threshold", 0.3))
    exit_ = float(loco.get("exit_threshold", 0.18))

    def px(v: float) -> float:
        return cx + np.clip(ahead * v / value_range, -1.0, 1.0) * half

    g.rectangle(
        (cx - half - 70 * s, cy - 34 * s), (cx + half + 70 * s, cy + 30 * s), BLACK, -1, alpha=0.45
    )
    g.rectangle((px(-value_range), cy - bar_h), (px(value_range), cy + bar_h), (60, 60, 60), -1)
    g.rectangle((px(-exit_), cy - bar_h), (px(exit_), cy + bar_h), (70, 110, 70), -1)
    for v, color, t in (
        (enter, YELLOW, 3),
        (-enter, YELLOW, 3),
        (exit_, WHITE, 1),
        (-exit_, WHITE, 1),
    ):
        g.line((px(v), cy - bar_h - 6 * s), (px(v), cy + bar_h + 6 * s), color, max(1, int(t * s)))
    left, right = ("ZURÜCK", "VOR") if ahead > 0 else ("VOR", "ZURÜCK")
    left_w, _ = text_size(left, 0.6 * s, 2)
    draw_text(g, left, (cx - half - 8 * s - left_w, cy + 8 * s), 0.6 * s, WHITE, 2)
    draw_text(g, right, (cx + half + 8 * s, cy + 8 * s), 0.6 * s, WHITE, 2)
    d = loco.get("offset")
    if d is not None and np.isfinite(d):
        color = STATE_COLORS.get(loco.get("state", "neutral"), WHITE)
        g.circle((px(d), cy), int(13 * s) + 1, BLACK, -1)
        g.circle((px(d), cy), int(10 * s) + 1, color, -1)


def _arrow(cx: float, cy: float, s: float, direction: int) -> list[tuple[float, float]]:
    pts = [(-30, -16), (4, -16), (4, -34), (44, 0), (4, 34), (4, 16), (-30, 16)]
    return [(cx + direction * x * s, cy + y * s) for x, y in pts]


def draw_lean_arrows(g, loco: dict, size: tuple[int, int], ahead: int, flash_dir: int = 0) -> None:
    """Großer Pfeil ← ● → in Bildrichtung (vor = ``ahead``): gefüllt bei HOLD, aufblitzend bei
    Klick (``flash_dir`` schon in Bildrichtung), Umriss bei PENDING, gedimmt, solange das Netz
    das Lehnen noch nicht bestätigt hat."""
    w, h = size
    s = h / 720.0
    cx, cy = w / 2, h - 130 * s
    state = loco.get("state", "neutral")
    hold = int(loco.get("move_hold", 0)) * ahead
    direction = int(loco.get("direction", 0)) * ahead
    for d in (-1, 1):
        pts = _arrow(cx + d * 75 * s, cy, s, d)
        if hold == d:
            g.polygon(pts, GREEN, -1)
        elif flash_dir == d:
            g.polygon(pts, ORANGE, -1)
        elif direction == d and not loco.get("confirmed", True):
            g.polygon(pts, GREEN, -1, alpha=0.35)
        elif state == "pending" and direction == d:
            g.polygon(pts, YELLOW, max(2, int(4 * s)))
        else:
            g.polygon(pts, DIM, -1, alpha=0.6)
    center_color = GREY if state in ("gated", "calibrating") else WHITE
    g.circle((cx, cy), int(14 * s) + 1, center_color, -1)
    if state == "gated":
        draw_text_centered(g, "gesperrt", cx, cy + 50 * s, 0.6 * s, GREY, 2)


def draw_head_reference(
    g, lm_img: np.ndarray, loco: dict, size: tuple[int, int], mirror: bool
) -> None:
    """Lot von der Hüftmitte nach oben und waagerechter Versatz zur Kopfmitte am Skelett."""
    s = size[1] / 720.0
    px = to_pixels(lm_img, size, mirror)
    head = head_center(np.c_[px, np.zeros(len(px)), lm_img[:, 3]])  # Spalten x, y, z, vis
    ref = hip_mid(px)
    if not (np.isfinite(head).all() and np.isfinite(ref).all()):
        return
    color = STATE_COLORS.get(loco.get("state", "neutral"), WHITE)
    g.line((ref[0], ref[1]), (ref[0], head[1]), WHITE, max(1, int(2 * s)))
    g.line((ref[0], head[1]), (head[0], head[1]), color, max(2, int(4 * s)))
    g.circle((ref[0], ref[1]), int(7 * s) + 1, WHITE, -1)
    g.circle((head[0], head[1]), int(11 * s) + 1, color, max(2, int(3 * s)))


# ------------------------------------------------------------------------------------------
# Main-Canvas: Cues der Datenaufnahme
# ------------------------------------------------------------------------------------------

RED = (40, 40, 230)


def _panel_text(g, lines, cx: float, y: float, s: float) -> None:
    """Mehrere zentrierte Zeilen ``(text, scale, color, thickness)`` auf einem Panel.

    Zu lange Zeilen werden an Wortgrenzen umgebrochen (bei 640 px Breite sonst abgeschnitten)."""
    max_w = 2 * cx - 80 * s
    wrapped = []
    for text, sc, color, th in lines:
        line = ""
        for word in str(text).split(" "):
            test = f"{line} {word}".strip()
            if line and text_size(test, sc * s, th)[0] > max_w:
                wrapped.append((line, sc, color, th))
                line = word
            else:
                line = test
        wrapped.append((line, sc, color, th))
    lines = wrapped
    sizes = [text_size(t, sc * s, th) for t, sc, _, th in lines]
    width = max(w for w, _ in sizes) + 60 * s
    height = sum(h for _, h in sizes) + (len(lines) + 1) * 22 * s
    g.rectangle((cx - width / 2, y), (cx + width / 2, y + height), BLACK, -1, alpha=0.6)
    yy = y + 22 * s
    for (text, sc, color, th), (_, h) in zip(lines, sizes, strict=True):
        yy += h
        draw_text_centered(g, text, cx, yy, sc * s, color, th)
        yy += 22 * s


def draw_collector(g, col: dict, size: tuple[int, int]) -> None:
    """Große, aus 3 m lesbare Cues: Klasse/Variante, Countdown, „LOS!“, Fortschritt, Meldungen."""
    w, h = size
    s = h / 720.0
    cx = w / 2
    state = col.get("state")

    # Fortschritt oben mittig
    total, done = int(col.get("total", 0)), int(col.get("done", 0))
    if col.get("clip_text") and state != "done":
        bar_w, top = 520 * s, 128 * s
        g.rectangle(
            (cx - bar_w / 2, top), (cx + bar_w / 2, top + 12 * s), (70, 70, 70), -1, alpha=0.8
        )
        if total:
            g.rectangle(
                (cx - bar_w / 2, top),
                (cx - bar_w / 2 + bar_w * done / total, top + 12 * s),
                GREEN,
                -1,
            )
        draw_text_centered(g, col["clip_text"], cx, top - 8 * s, 0.55 * s, WHITE, 1)

    title = col.get("title", "")
    sub = col.get("subtitle", "")
    head = f"{title} – {sub}" if sub else title
    if head and col.get("mode") == "clips" and col.get("class_count"):
        head = f"{head} · {col['class_count']}"  # z. B. „SCHLAG – rechte Hand · 3/16“
    message = col.get("message", "")
    msg_color = GREEN if col.get("message_ok", True) else ORANGE

    if state == "calibrate":
        return  # Kalibrier-Panel zeichnet das HUD
    if col.get("gesture") and state != "done":
        # Start/Stopp-Geste: Fortschritt beim Halten, sonst kleiner Hinweis unten
        prog = float(col.get("gesture_progress", 0.0))
        if prog > 0:
            bar_w, top = 400 * s, h - 90 * s
            g.rectangle((cx - bar_w / 2, top), (cx + bar_w / 2, top + 16 * s), (70, 70, 70), -1)
            g.rectangle((cx - bar_w / 2, top), (cx - bar_w / 2 + bar_w * prog, top + 16 * s),
                        YELLOW, -1)  # fmt: skip
            draw_text_centered(g, "Hand oben halten …", cx, top - 10 * s, 0.8 * s, YELLOW, 2)
        elif state != "hold":
            draw_text_centered(g, "Stopp: Hand über den Kopf", cx, h - 60 * s, 0.6 * s, GREY, 1)
    if state == "hold":
        lines = [
            ("GESTOPPT" if message else "BEREIT", 2.2, YELLOW, 3),
            ("Hand über den Kopf heben und 1 s halten = START", 1.0, WHITE, 2),
        ]
        if head:
            lines.append((f"Als Nächstes: {head}", 0.9, WHITE, 2))
        _panel_text(g, lines, cx, h * 0.28, s)
    elif state == "wait_ready":
        lines = [("Bitte vollständig ins Bild stellen", 1.2, WHITE, 2)]
        if message:
            lines.insert(0, (message, 0.9, msg_color, 2))
        if head:
            lines.append((f"Als Nächstes: {head}", 0.9, YELLOW, 2))
        _panel_text(g, lines, cx, h * 0.33, s)
    elif state == "countdown" or (state == "record" and col.get("armed")):
        # Einzelclip: der unsichtbare Vorlauf sieht aus wie der Countdown – Start = „LOS!“
        lines = [(head, 2.0, YELLOW, 3)]
        if col.get("instruction"):
            lines.append((col["instruction"], 0.8, WHITE, 2))
        lines.append((str(col.get("countdown", "")), 3.2, WHITE, 3))
        _panel_text(g, lines, cx, h * 0.25, s)
    elif state == "record":
        g.circle((w - 60 * s, 170 * s), int(14 * s) + 1, RED, -1)
        draw_text(g, "REC", (w - 140 * s, 180 * s), 0.8 * s, RED, 2)
        prog = float(col.get("record_progress", 0.0))
        g.rectangle((w * 0.2, h - 12 * s), (w * 0.2 + w * 0.6 * prog, h - 4 * s), RED, -1)
        if col.get("go"):
            _panel_text(g, [("LOS!", 4.0, GREEN, 4)], cx, h * 0.3, s)
        if col.get("cue"):
            _panel_text(g, [(col["cue"], 2.4, YELLOW, 3)], cx, h * 0.3, s)
        if col.get("prompt"):
            _panel_text(
                g,
                [
                    (col["prompt"], 1.8, YELLOW, 3),
                    ("NICHT schlagen/treten/springen", 0.7, WHITE, 1),
                ],
                cx,
                h * 0.3,
                s,
            )
        if col.get("mode") != "clips":
            draw_text_centered(
                g, f"noch {col.get('remaining_s', 0):.0f} s", cx, h * 0.22, 0.9 * s, WHITE, 2
            )
        live = col.get("lean_live")
        if live is not None and col.get("mode") == "clips":
            text = f"Klicks erkannt: {live['taps']}   Halten: {live['hold_s']:.1f} s"
            draw_text_centered(g, text, cx, h - 200 * s, 0.9 * s, YELLOW, 2)
    elif state == "pause":
        if message:
            _panel_text(g, [(message, 1.4, msg_color, 3)], cx, h * 0.33, s)
    elif state == "round_break":
        remaining = col.get("break_remaining_s", 0.0)
        _panel_text(
            g,
            [("PAUSE", 2.4, YELLOW, 3), (f"Runde {col.get('round', '')} startet in", 1.0, WHITE, 2),
             (f"{remaining:.0f} s", 3.2, WHITE, 3), ("Stopp: Hand über den Kopf", 0.7, GREY, 1)],
            cx, h * 0.2, s,
        )  # fmt: skip
    elif state == "break":
        remaining = col.get("break_remaining_s", 0.0)
        _panel_text(
            g,
            [("PAUSE", 2.4, YELLOW, 3), (f"weiter in {remaining:.0f} s", 1.0, WHITE, 2),
             ("oder ruhig in die Mitte stellen", 0.8, WHITE, 1)],
            cx, h * 0.28, s,
        )  # fmt: skip
    elif state == "done":
        lines = [
            (t, 1.3 if i == 0 else 0.8, GREEN if i == 0 else WHITE, 2)
            for i, t in enumerate(col.get("summary", []))
        ]
        lines.append(("Fenster mit Esc schließen", 0.7, GREY, 1))
        _panel_text(g, lines, cx, h * 0.28, s)


def draw_check(g, chk: dict, size: tuple[int, int]) -> None:
    """Geführter Live-Check: Anweisung und Zähler groß, am Ende die Zusammenfassung."""
    w, h = size
    s = h / 720.0
    if chk.get("summary"):
        lines = [("CHECK FERTIG", 2.0, GREEN, 3)]
        lines += [(t, 1.2, WHITE, 2) for t in chk["summary"]]
        _panel_text(g, lines, w / 2, h * 0.28, s)
        return
    if chk.get("kind") == "calibrate":
        return  # das Kalibrier-Panel unten zeigt dieselbe Anweisung schon
    lines = [
        (f"Schritt {chk.get('step', 1)}/{chk.get('steps', 1)}", 0.8, WHITE, 2),
        (chk.get("text", ""), 1.6, YELLOW, 3),
    ]
    if chk.get("counter"):
        lines.append((chk["counter"], 2.6, WHITE, 3))
    if chk.get("false"):
        lines.append((f"Fehlauslösungen: {chk['false']}", 0.8, ORANGE, 2))
    _panel_text(g, lines, w / 2, h * 0.40, s)  # unter den roten Warnungen (ab 0,22 h)


def draw_action(g, act: dict, size: tuple[int, int], names: dict[str, str]) -> None:
    """Live-Test des Aktionsnetzes (ohne Tasten): erkannte Aktion groß rechts, darunter die
    Wahrscheinlichkeit je Klasse als Balken. Rechts unter dem Projektil-Hinweis (y ≥ 240)."""
    w, h = size
    s = h / 720.0
    action = act.get("action", "idle")
    probs = act.get("probs") or {}
    panel_w, row_h = 330 * s, 26 * s
    x0, y0 = w - panel_w - 16 * s, 240 * s
    y1 = y0 + 70 * s + row_h * len(probs)
    g.rectangle((x0, y0), (x0 + panel_w, y1), BLACK, -1, alpha=0.55)
    big = names.get(action, action.upper())
    color = GREY if action == "idle" else GREEN
    draw_text(g, big, (x0 + 12 * s, y0 + 50 * s), 1.5 * s, color, 3)
    for i, (c, p) in enumerate(probs.items()):
        y = y0 + 70 * s + row_h * i
        bar_x = x0 + 120 * s
        g.rectangle((bar_x, y + 4 * s), (bar_x + 190 * s, y + row_h - 4 * s), (60, 60, 60), -1)
        top = c == act.get("label")
        g.rectangle(
            (bar_x, y + 4 * s),
            (bar_x + 190 * s * float(p), y + row_h - 4 * s),
            YELLOW if top else (180, 180, 180),
            -1,
        )
        draw_text(g, f"{c} {p:.2f}", (x0 + 12 * s, y + row_h - 7 * s), 0.5 * s, WHITE, 1)


def draw_game(g, game: dict, size: tuple[int, int]) -> None:
    """``--app play``: Spielprofil, Spielerseite groß, Pause/aktiv, gedrückte Tasten, Latenz.
    Schmal unten links (über der Stufenzeile, links vom Kalibrier-Panel), damit es weder HUD
    noch die roten Warnungen in der Mitte verdeckt."""
    h = size[1]
    s = h / 720.0
    left = game.get("side") == "left"
    if game.get("paused"):
        state, color = "PAUSE (F9)", ORANGE
    elif game.get("active"):
        state, color = "TASTEN AN", GREEN
    else:
        state, color = "TASTEN AUS", GREY
    lat = game.get("latency_ms")
    front = (game.get("foreground") or "–")[:22]
    lines = [
        (f"ICH {'LINKS' if left else 'RECHTS'}", 1.1, YELLOW, 3),
        (f"vor = {'→' if left else '←'}   F8 Seite", 0.55, WHITE, 2),
        (state, 0.9, color, 3),
        ("Tasten: " + (" ".join(game.get("keys") or []) or "–"), 0.55, WHITE, 2),
        (f"letzte: {game.get('event') or '–'}", 0.55, WHITE, 2),
        (f"Capture→Taste {'–' if lat is None else f'{lat:.0f}'} ms", 0.55, WHITE, 2),
        (f"{game.get('label') or '–'} · vorne: {front}", 0.45, GREY, 1),
    ]
    if game.get("side_auto"):  # automatischer Seitenwechsel
        lines.insert(
            2, (game["side_auto"], 0.55, GREEN if "AUTO" in game["side_auto"] else GREY, 2)
        )
    prog = float(game.get("gesture_progress", 0.0))
    if prog > 0:
        lines.insert(0, ("Hände oben halten …", 0.55, YELLOW, 2))
    sizes = [text_size(t, sc * s, th) for t, sc, _, th in lines]
    pw = max(w for w, _ in sizes) + 24 * s
    hs = [th_ + 12 * s for _, th_ in sizes]
    x0, y1 = 12 * s, h - 44 * s
    y0 = y1 - sum(hs) - 14 * s
    g.rectangle((x0, y0), (x0 + pw, y1), BLACK, -1, alpha=0.55)
    if prog > 0:  # Pause-Geste: Fortschritt über dem Panel, wie bei der Aufnahme
        g.rectangle((x0, y0 - 16 * s), (x0 + pw, y0), (70, 70, 70), -1)
        g.rectangle((x0, y0 - 16 * s), (x0 + pw * prog, y0), YELLOW, -1)
    y = y0 + 4 * s
    for (t, sc, col, th), lh in zip(lines, hs, strict=True):
        y += lh
        draw_text(g, t, (x0 + 12 * s, y - 6 * s), sc * s, col, th)


# ------------------------------------------------------------------------------------------
# Nebencanvas „Locomotion“: Verlauf der letzten Sekunden
# ------------------------------------------------------------------------------------------


@dataclass
class _Sample:
    t: float
    offset: float
    state: str
    event: str | None


class LocoGraph:
    """Ringpuffer der Laufsteuerung und Zeichnen des Debug-Graphen (d über die Zeit)."""

    def __init__(self, seconds: float = 5.0) -> None:
        self.seconds = float(seconds)
        self.samples: deque[_Sample] = deque()

    def add(self, loco: dict) -> None:
        if not loco.get("new") or "ts_ns" not in loco:
            return
        t = loco["ts_ns"] / 1e9
        if self.samples and t < self.samples[-1].t:  # Replay neu gestartet
            self.samples.clear()
        self.samples.append(
            _Sample(t, loco.get("offset", np.nan), loco.get("state", "neutral"), loco.get("event"))
        )
        while self.samples and t - self.samples[0].t > self.seconds:
            self.samples.popleft()

    def draw(self, g, loco: dict, side: int = 720, value_range: float = 1.0) -> None:
        """Nebencanvas „Locomotion“ (quadratisch wegen des SignalHub-Bugs, siehe Doku)."""
        s = side / 720.0
        g.canvas("Locomotion", (side, side), (25, 25, 25), np.uint8)
        g.layer("graph")
        if not self.samples:
            draw_text(g, "Noch keine Daten", (20 * s, 40 * s), 0.8 * s, WHITE, 2)
            return
        enter = float(loco.get("enter_threshold", 0.3))
        exit_ = float(loco.get("exit_threshold", 0.18))
        t_end = self.samples[-1].t
        x0, y0, x1, y1 = 12 * s, 20 * s, side - 12 * s, side - 20 * s
        top = y0 + 34 * s  # Platz für die Überschrift
        g.rectangle((x0, y0), (x1, y1), (40, 40, 40), -1)

        def px(t: float) -> float:
            return x1 - (t_end - t) / self.seconds * (x1 - x0)

        def py(v: float) -> float:
            v = float(np.clip(v, -value_range, value_range))
            return (top + y1) / 2 - v / value_range * (y1 - top) / 2

        # Zustandsbänder (zusammenhängende Abschnitte)
        start, cur = None, None
        for smp in [*self.samples, None]:
            st = smp.state if smp else None
            if st != cur:
                if cur in BAND_COLORS and start is not None:
                    g.rectangle(
                        (px(start), top),
                        (px(smp.t if smp else t_end), y1),
                        BAND_COLORS[cur],
                        -1,
                        alpha=0.3,
                    )
                cur, start = st, (smp.t if smp else None)
        for v, color, t in (
            (0.0, DIM, 1),
            (enter, YELLOW, 2),
            (-enter, YELLOW, 2),
            (exit_, WHITE, 1),
            (-exit_, WHITE, 1),
        ):
            g.line((x0, py(v)), (x1, py(v)), color, max(1, int(t * s)))
        prev = None
        for smp in self.samples:
            v = smp.offset
            pt = (px(smp.t), py(v)) if v is not None and np.isfinite(v) else None
            if pt and prev:
                g.line(prev, pt, WHITE, max(2, int(2 * s)))
            prev = pt
            if smp.event == "tap":
                g.line((px(smp.t), top), (px(smp.t), y1), ORANGE, max(2, int(3 * s)))
                draw_text(g, "Klick", (px(smp.t) - 24 * s, top + 18 * s), 0.5 * s, ORANGE, 1)
            elif smp.event == "cancel":
                g.line((px(smp.t), top), (px(smp.t), y1), GREY, 1)
        last = self.samples[-1]
        value = f"{last.offset:+.2f}" if np.isfinite(last.offset) else "–"
        title = f"Kopfversatz d = {value} (+ vor, − zurück)   {last.state}"
        draw_text(g, title, (x0 + 8 * s, y0 + 24 * s), 0.6 * s, WHITE, 1)
        draw_text(g, "vor", (x0 + 6 * s, top + 22 * s), 0.5 * s, GREY, 1)
        draw_text(g, "zurück", (x0 + 6 * s, y1 - 24 * s), 0.5 * s, GREY, 1)
        draw_text(g, f"-{self.seconds:.0f} s", (x0 + 4 * s, y1 - 6 * s), 0.45 * s, GREY, 1)
