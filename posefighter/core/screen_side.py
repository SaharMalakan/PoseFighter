"""Automatischer Seitenwechsel aus dem Spielbild.

Liest NUR Pixel des Spielfensters (dxcam, Desktop Duplication), 8-mal pro Sekunde, verkleinert
auf 256 px. Kein Overlay, nie Fokus, kein Eingriff ins Spiel. Bestimmt, ob MEINE Figur links oder
rechts von der CPU-Figur steht:

1. Rundenstart (Anker): SF6 macht das Bild bei „ROUND n“ und „FIGHT“ kurz grau (Sättigung fällt
   stark). Kurz danach stehen beide Figuren an ihren Startplätzen → Seite = ``start_side``,
   Farbmodell neu lernen (3 Klassen: MEIN, CPU, HINTERGRUND, HSV-Histogramme, kein Netz).
2. Farbe: Pixel mit p_mein bzw. p_cpu > p_min → Schwerpunkt x je Figur → Farbseite.
3. Bewegung (Kontingenz): hält PoseFighter eine Bildschirmrichtung, muss sich x_mein − x_cpu in
   diese Richtung ändern; Stimmen mit Verfall. Widerspricht die Bewegung → UNSICHER.
4. Umschalten nur, wenn Farbe in ``confirm`` Prüfungen hintereinander die andere Seite zeigt,
   Kampfbild, nicht unsicher, Bewegung nicht dagegen. Im Zweifel nichts tun; F8 gilt als Wahrheit.

Aufrufe:
    uv run python -m posefighter.core.screen_side --eval ..\\Experimente\\E2_ergebnisse\\<Ordner>
    uv run python -m posefighter.core.screen_side --test [--seconds 120]
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import ctypes
import logging
import threading
import time
from collections import deque
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any

import cv2
import numpy as np

log = logging.getLogger(__name__)

FIGHT, TRANSITION = "fight", "transition"
WAIT, AUTO, UNSURE, OFF = "wait", "auto", "unsure", "off"
H_BINS, S_BINS = 30, 16
EPS = 1e-9


@dataclass
class SideConfig:
    """Alle Schwellen (config.yml ``side_auto``); Startwerte aus E2/E2b (20./21.12.2026)."""

    mode: str = "off"  # off | shadow | on
    window_title: str = "Street Fighter 6"
    start_side: str = "left"  # Tastatur = 1P links (E2)
    rate_hz: float = 8.0
    width: int = 256
    # Bildzustand
    dark_max: float = 3.0  # mittlere Helligkeit darunter = schwarz
    change_max: float = 0.16  # globaler Bildwechsel darüber = Übergang
    black_off_s: float = 2.0  # so lange schwarz → Status OFF (kein Bild)
    # Rundenstart: graues Bild (Sättigung < grey_rel × Median der letzten grey_window_s)
    grey_rel: float = 0.4
    grey_window_s: float = 5.0
    grey_min_bright: float = 20.0  # schwarze Ladebilder zählen nicht als „grau“
    learn_delay_s: float = 0.4  # nach dem grauen Bild so lange warten, dann lernen
    learn_max_s: float = 1.5  # … aber nur bis hierhin (danach läuft der Kampf schon)
    # Farbmodell (Startplätze an E2/E2b-Bildern geprüft)
    start_boxes: dict = field(default_factory=lambda: {"left": (0.06, 0.32),
                                                       "right": (0.68, 0.94)})  # fmt: skip
    band_y: tuple = (0.30, 0.90)
    p_min: float = 0.6
    min_mass: float = 0.004  # Anteil der Bandpixel je Figur
    compact_w: float = 0.10  # Figur = Masse in ±compact_w (Bildbreite) um den Median x …
    min_compact: float = 0.5  # … mindestens dieser Anteil, sonst verstreut (Effekt)
    min_gap: float = 0.08  # Figuren näher → Überlappung → unsicher
    color_min_dist: float = 0.2  # Bhattacharyya MEIN ↔ CPU darunter = Farben zu ähnlich
    # Umschalten
    confirm: int = 2
    switch_gap_s: float = 0.5
    # Bewegungsprüfung
    hold_min_s: float = 0.25
    move_noise: float = 0.02
    vote_half_life_s: float = 3.0
    vote_block: float = -1.0  # Summe darunter → nicht umschalten (eine Gegenstimme, z. B. Treffer
    # beim Vorlaufen, blockiert nicht; „≥ 0“ blockierte nach einer Stimme sekundenlang)
    vote_bad: float = -2.0  # darunter → unsicher bis zur nächsten Runde
    # Betrieb
    retry_s: float = 5.0
    retry_max_s: float = 30.0
    debug: bool = False
    debug_dir: str = "reports/side"

    @classmethod
    def from_dict(cls, d: Mapping[str, Any] | None) -> SideConfig:
        names = {f.name for f in fields(cls)}
        kw = {k: v for k, v in (d or {}).items() if k in names and v is not None}
        if isinstance(kw.get("mode"), bool):  # YAML liest on/off ohne Anführungszeichen so
            kw["mode"] = "on" if kw["mode"] else "off"
        if "band_y" in kw:
            kw["band_y"] = tuple(kw["band_y"])
        if "start_boxes" in kw:
            kw["start_boxes"] = {k: tuple(v) for k, v in kw["start_boxes"].items()}
        cfg = cls(**kw)
        if cfg.mode not in ("off", "shadow", "on"):
            raise ValueError(f"side_auto.mode muss off|shadow|on sein, nicht {cfg.mode!r}")
        if cfg.start_side not in ("left", "right"):
            raise ValueError("side_auto.start_side muss left|right sein")
        return cfg


def other(side: str) -> str:
    return "right" if side == "left" else "left"


def _hs_index(img_bgr: np.ndarray) -> np.ndarray:
    """Histogramm-Index je Pixel (H 30 × S 16, V ignoriert)."""
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    h = (hsv[..., 0].astype(np.int32) * H_BINS) // 180
    s = (hsv[..., 1].astype(np.int32) * S_BINS) // 256
    return np.minimum(h, H_BINS - 1) * S_BINS + s


def _hist(idx: np.ndarray) -> np.ndarray:
    h = np.bincount(idx.ravel(), minlength=H_BINS * S_BINS).astype(np.float64)
    return h / max(h.sum(), 1.0)


def _bhattacharyya(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.sqrt(max(0.0, 1.0 - np.sum(np.sqrt(a * b)))))


class SideTracker:
    """Reine Logik ohne Bildschirm (testbar, auch offline mit gespeicherten Bildern)."""

    def __init__(self, cfg: SideConfig | None = None) -> None:
        self.cfg = cfg or SideConfig()
        self.side = self.cfg.start_side
        self.model: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None
        self.colors_ok = False
        self.broken = False  # Bewegung widerspricht → bis zum nächsten Rundenstart unsicher
        self.votes = 0.0
        self._vote_t: float | None = None
        self._prev_gray: np.ndarray | None = None
        self._dark_since: float | None = None
        self._sat_hist: deque[tuple[float, float]] = deque()
        self._grey_t: float | None = None
        self._learned_for: float | None = None
        self._streak = 0
        self._last_switch = -np.inf
        self._hold_dir = 0
        self._hold: list[tuple[float, float]] = []
        self.switches = 0
        self.rounds = 0
        self.last: dict[str, Any] = {"status": WAIT, "reason": "warte auf Rundenstart"}

    # --- Außen ---------------------------------------------------------------------------
    def manual(self, side: str) -> None:
        """F8: gilt als Wahrheit; Bewegungsstimmen zurücksetzen."""
        self.side = side
        self.votes = 0.0
        self._streak = 0
        self._hold = []

    def step(
        self,
        t: float,
        img: np.ndarray | None,
        held_dir: int = 0,
        busy: bool = False,
        bright: float | None = None,
        change: float | None = None,
    ) -> dict[str, Any]:
        """Eine Prüfung. ``img`` = 256-px-BGR-Bild (oder None: nur Zustand/Tasten, offline).
        ``bright``/``change`` vorgeben (offline aus messwerte.csv), sonst aus ``img``."""
        c = self.cfg
        sat = None
        if img is not None:
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
            if bright is None:
                bright = float(gray.mean())
            if change is None and self._prev_gray is not None:
                change = float(np.abs(gray - self._prev_gray).mean() / 255.0)
            self._prev_gray = gray
            sat = float(cv2.cvtColor(img, cv2.COLOR_BGR2HSV)[..., 1].mean())
        bright = 0.0 if bright is None else float(bright)
        change = 0.0 if change is None or np.isnan(change) else float(change)
        dark = bright < c.dark_max
        state = TRANSITION if dark or change > c.change_max else FIGHT
        self._dark_since = (self._dark_since or t) if dark else None
        out: dict[str, Any] = {"t": t, "state": state, "bright": bright, "change": change}

        # Rundenstart: graues Bild merken, kurz danach lernen
        if sat is not None:
            self._sat_hist.append((t, sat))
            while self._sat_hist and self._sat_hist[0][0] < t - c.grey_window_s:
                self._sat_hist.popleft()
            med = float(np.median([s for _, s in self._sat_hist]))
            if bright > c.grey_min_bright and sat < c.grey_rel * med and len(self._sat_hist) > 3:
                self._grey_t = t
            out["sat"] = sat
        learned = False
        if (
            img is not None
            and self._grey_t is not None
            and self._learned_for != self._grey_t
            and c.learn_delay_s <= t - self._grey_t <= c.learn_max_s
            and state == FIGHT
            and sat is not None
            and sat >= c.grey_rel * float(np.median([s for _, s in self._sat_hist]))
        ):
            self._learn(img)
            self._learned_for = self._grey_t
            if self.side != c.start_side:
                self.switches += 1
            self.side = c.start_side
            self.rounds += 1
            learned = True

        if self._dark_since is not None and t - self._dark_since >= c.black_off_s:
            return self._finish(out, OFF, "kein Bild (schwarz)")
        if self.model is None:
            return self._finish(out, WAIT, "warte auf Rundenstart")
        if learned:
            reason = "Rundenstart: Farben gelernt" if self.colors_ok else "Farben zu ähnlich"
            return self._finish(out, AUTO if self.colors_ok else UNSURE, reason)
        if state == TRANSITION:
            self._hold = []
            return self._finish(out, self.last["status"], "Übergang (Pause)")
        if img is None:  # offline: Zeile ohne Bild → nur Tasten mitschreiben
            self._track_hold(t, held_dir, busy, None)
            return self._finish(out, self.last["status"], self.last["reason"])

        col = self._colors(img)
        out.update(col)
        d = col["x_mein"] - col["x_cpu"] if col["valid"] else None
        self._track_hold(t, held_dir, busy, d)
        out["votes"] = self._decayed(t)
        if not self.colors_ok:
            return self._finish(out, UNSURE, "Farben zu ähnlich")
        if self.broken:
            return self._finish(out, UNSURE, "Bewegung passt nicht zur Farbe")
        if not col["valid"]:
            self._streak = 0
            return self._finish(out, UNSURE, col["why"])
        if self.votes < c.vote_block:
            self._streak = 0
            return self._finish(out, UNSURE, "Bewegung widerspricht")
        color_side = "left" if col["x_mein"] < col["x_cpu"] else "right"
        out["color_side"] = color_side
        self._streak = self._streak + 1 if color_side != self.side else 0
        if self._streak >= c.confirm and t - self._last_switch >= c.switch_gap_s:
            self.side = color_side
            self._last_switch = t
            self._streak = 0
            self.switches += 1
            out["switched"] = True
            return self._finish(out, AUTO, "Farbe+Bewegung")
        return self._finish(out, AUTO, "Farbe+Bewegung")

    # --- Innen ---------------------------------------------------------------------------
    def _finish(self, out: dict[str, Any], status: str, reason: str) -> dict[str, Any]:
        out.update(status=status, reason=reason, side=self.side, switches=self.switches,
                   rounds=self.rounds, votes=out.get("votes", self.votes))  # fmt: skip
        self.last = out
        return out

    def _band(self, img: np.ndarray) -> np.ndarray:
        h = img.shape[0]
        y0, y1 = (round(v * h) for v in self.cfg.band_y)
        return img[y0:y1]

    def _learn(self, img: np.ndarray) -> None:
        c = self.cfg
        band = self._band(img)
        idx = _hs_index(band)
        w = band.shape[1]
        mine = c.start_side
        cols = {}
        for s in ("left", "right"):
            x0, x1 = (round(v * w) for v in c.start_boxes[s])
            cols[s] = (x0, x1)
        bg_mask = np.ones(w, bool)
        for x0, x1 in cols.values():
            bg_mask[x0:x1] = False
        m = _hist(idx[:, cols[mine][0] : cols[mine][1]])
        cpu = _hist(idx[:, cols[other(mine)][0] : cols[other(mine)][1]])
        bg = _hist(idx[:, bg_mask])
        self.model = (m, cpu, bg)
        self.colors_ok = _bhattacharyya(m, cpu) >= c.color_min_dist
        self.broken = False
        self.votes = 0.0
        self._streak = 0
        self._hold = []
        if not self.colors_ok:
            log.info(
                "Seitenwechsel: Farben zu ähnlich (Spiegelmatch?) – unsicher bis zur nächsten Runde"
            )

    def _colors(self, img: np.ndarray) -> dict[str, Any]:
        c = self.cfg
        m, cpu, bg = self.model
        idx = _hs_index(self._band(img))
        lm, lc, lb = m[idx], cpu[idx], bg[idx]
        tot = lm + lc + lb + EPS
        w = idx.shape[1]
        xs = (np.arange(w, dtype=np.float64) + 0.5) / w
        res: dict[str, Any] = {"valid": False, "why": ""}
        for name, p in (("mein", lm / tot), ("cpu", lc / tot)):
            sel = p > c.p_min
            mass = float(sel.mean())
            col_n = sel.sum(axis=0).astype(np.float64)
            n = col_n.sum()
            x, compact = np.nan, 0.0
            if n:  # robust: gewichteter Median, Anteil der Masse in ±compact_w um den Median
                x = float(xs[np.searchsorted(np.cumsum(col_n), n / 2)])
                compact = float(col_n[np.abs(xs - x) <= c.compact_w].sum() / n)
            res.update({f"x_{name}": x, f"mass_{name}": mass, f"compact_{name}": compact})
        if min(res["mass_mein"], res["mass_cpu"]) < c.min_mass:
            res["why"] = "Figur nicht gefunden"
        elif min(res["compact_mein"], res["compact_cpu"]) < c.min_compact:
            res["why"] = "Farbe verstreut (Effekt?)"
        elif abs(res["x_mein"] - res["x_cpu"]) < c.min_gap:
            res["why"] = "Überlappung"
        else:
            res["valid"] = True
        return res

    def _decayed(self, t: float) -> float:
        if self._vote_t is not None:
            self.votes *= 0.5 ** ((t - self._vote_t) / self.cfg.vote_half_life_s)
        self._vote_t = t
        return self.votes

    def _track_hold(self, t: float, held_dir: int, busy: bool, d: float | None) -> None:
        c = self.cfg
        if held_dir == 0 or busy:
            self._hold_dir, self._hold = 0, []
            return
        if held_dir != self._hold_dir:
            self._hold_dir, self._hold = held_dir, []
        if d is None:
            return
        self._hold.append((t, d))
        t0, d0 = self._hold[0]
        if t - t0 < c.hold_min_s:
            return
        delta = d - d0
        self._hold = [(t, d)]
        if abs(delta) < c.move_noise:
            return  # Treffer/Block/Ecke: Figur steht → keine Stimme
        self._decayed(t)
        self.votes += 1.0 if np.sign(delta) == held_dir else -1.0
        if self.votes < c.vote_bad and not self.broken:
            self.broken = True
            log.info(
                "Seitenwechsel: Bewegung widerspricht der Farbe – unsicher bis zur nächsten Runde"
            )


# ------------------------------------------------------------------------------------------
# Bild vom Bildschirm (dxcam), nur unter Windows
# ------------------------------------------------------------------------------------------


def find_window(title: str) -> tuple[int, str] | None:
    """Sichtbares Fenster mit ``title`` (exakt bevorzugt, sonst Teilstring, Groß/klein egal)."""
    from ctypes import wintypes as wt

    user32 = ctypes.windll.user32  # type: ignore[attr-defined]
    found: list[tuple[int, str]] = []
    proto = ctypes.WINFUNCTYPE(wt.BOOL, wt.HWND, wt.LPARAM)

    def cb(hwnd, _):
        if user32.IsWindowVisible(hwnd):
            n = user32.GetWindowTextLengthW(hwnd)
            if n:
                buf = ctypes.create_unicode_buffer(n + 1)
                user32.GetWindowTextW(hwnd, buf, n + 1)
                found.append((hwnd, buf.value))
        return True

    user32.EnumWindows(proto(cb), 0)
    t = title.lower()
    for hwnd, name in found:
        if name.lower() == t:
            return hwnd, name
    for hwnd, name in found:
        if t in name.lower():
            return hwnd, name
    return None


class ScreenGrabber:
    """Bild des Spielfensters per dxcam (wie ``Experimente/e2_spielbild_test.py``)."""

    def __init__(self, title: str, width: int = 256) -> None:
        from ctypes import wintypes as wt

        import dxcam

        self.width = width
        self._wt = wt
        self._user32 = ctypes.windll.user32  # type: ignore[attr-defined]
        self._dwm = ctypes.windll.dwmapi  # type: ignore[attr-defined]
        hit = find_window(title)
        if hit is None:
            raise RuntimeError(f"Spielfenster '{title}' nicht gefunden")
        self.hwnd, self.title = hit
        hmon = self._user32.MonitorFromWindow(self.hwnd, 2)
        self.mrect = self._monitor_rect(hmon)
        self.cam = None
        for dev in range(4):
            for out in range(6):
                try:
                    cam = dxcam.create(device_idx=dev, output_idx=out, output_color="BGRA")
                except Exception:
                    break
                if cam is None:
                    continue
                if int(cam._output.hmonitor or 0) == int(hmon or 0):
                    self.cam = cam
                    self.info = f"Grafik {dev} Ausgang {out}"
                    break
                cam.release()
            if self.cam is not None:
                break
        if self.cam is None:
            raise RuntimeError("kein dxcam-Ausgang für den Bildschirm des Spiels")
        self.last: np.ndarray | None = None

    def _monitor_rect(self, hmon) -> tuple[int, int, int, int]:
        wt = self._wt

        class MONITORINFO(ctypes.Structure):
            _fields_ = [("cbSize", wt.DWORD), ("rcMonitor", wt.RECT), ("rcWork", wt.RECT),
                        ("dwFlags", wt.DWORD)]  # fmt: skip

        mi = MONITORINFO()
        mi.cbSize = ctypes.sizeof(mi)
        self._user32.GetMonitorInfoW(hmon, ctypes.byref(mi))
        m = mi.rcMonitor
        return m.left, m.top, m.right, m.bottom

    def grab(self) -> tuple[np.ndarray | None, bool]:
        """(256-px-BGR-Bild, neu?). Kein neues Bild → letztes Bild, ``False``."""
        if not self._user32.IsWindow(self.hwnd):
            raise RuntimeError("Spielfenster geschlossen")
        r = self._wt.RECT()
        if self._dwm.DwmGetWindowAttribute(self._wt.HWND(self.hwnd), 9, ctypes.byref(r),
                                           ctypes.sizeof(r)) != 0:  # fmt: skip
            self._user32.GetWindowRect(self.hwnd, ctypes.byref(r))
        ml, mt, mr, mb = self.mrect
        reg = (max(r.left - ml, 0), max(r.top - mt, 0), min(r.right - ml, mr - ml),
               min(r.bottom - mt, mb - mt))  # fmt: skip
        if reg[2] <= reg[0] or reg[3] <= reg[1]:
            return self.last, False  # minimiert
        frame = self.cam.grab(region=reg)
        if frame is None:
            return self.last, False
        h, w = frame.shape[:2]
        step = max(1, w // (self.width * 2))  # erst grob ausdünnen (schnell), dann INTER_AREA
        small = frame[::step, ::step, :3]
        hh = max(1, round(self.width * h / w))
        self.last = cv2.resize(small, (self.width, hh), interpolation=cv2.INTER_AREA)
        return self.last, True

    def release(self) -> None:
        if self.cam is not None:
            with contextlib.suppress(Exception):
                self.cam.release()
            self.cam = None


class ScreenSide:
    """Eigener Daemon-Thread: Bild holen → :class:`SideTracker`. Der Hauptthread liefert die
    gehaltene Richtung (:meth:`set_input`) und holt den Stand (:meth:`poll`); umgeschaltet wird
    nur im Hauptthread (``GameController.set_side``)."""

    def __init__(
        self,
        cfg: SideConfig,
        grabber_factory: Callable[[], Any] | None = None,
        clock: Callable[[], float] = time.perf_counter,
    ) -> None:
        self.cfg = cfg
        self.tracker = SideTracker(cfg)
        self._factory = grabber_factory or (lambda: ScreenGrabber(cfg.window_title, cfg.width))
        self.clock = clock
        self._lock = threading.Lock()
        self._held, self._busy = 0, False
        self.state: dict[str, Any] = {"status": WAIT, "reason": "startet", "side": cfg.start_side,
                                      "switches": 0}  # fmt: skip
        self._grabber = None
        self._retry_at = 0.0
        self._retry_s = cfg.retry_s
        self._last_log = -np.inf
        self._last_auto_t = -np.inf
        self._running = False
        self._thread: threading.Thread | None = None
        self._last_png = -np.inf

    def set_input(self, held_dir: int, busy: bool) -> None:
        with self._lock:
            self._held, self._busy = int(held_dir), bool(busy)

    def poll(self) -> dict[str, Any]:
        with self._lock:
            return dict(self.state)

    def manual(self, side: str) -> None:
        """F8 im Hauptthread: Wahrheit. Loggt Vergleich mit der Automatik."""
        with self._lock:
            auto_side = self.tracker.side
            now = self.clock()
            if now - self._last_auto_t <= 3.0:
                log.info(
                    "F8 %.1f s nach Auto-Umschaltung → Fehlumschaltung?", now - self._last_auto_t
                )
            elif auto_side == side:
                log.info("F8 → %s: Automatik hatte schon %s (%s)", side, auto_side, self.cfg.mode)
            else:
                log.info("F8 → %s: Automatik verpasst (sagte %s, %s)", side, auto_side,
                         self.state.get("reason"))  # fmt: skip
            self.tracker.manual(side)
            self.state["side"] = side

    def start(self) -> None:
        self._running = True
        self._thread = threading.Thread(target=self._loop, name="screen_side", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._running = False
        if self._thread is not None and self._thread is not threading.current_thread():
            self._thread.join(timeout=1.0)
        if self._grabber is not None:
            self._grabber.release()

    def _off(self, reason: str) -> None:
        now = self.clock()
        if now - self._last_log >= 60.0:  # höchstens 1 Zeile pro Minute
            log.warning("Seitenwechsel aus: %s (neuer Versuch in %.0f s, F8 geht)", reason,
                        self._retry_s)  # fmt: skip
            self._last_log = now
        with self._lock:
            self.state.update(status=OFF, reason=reason)
        if self._grabber is not None:
            self._grabber.release()
            self._grabber = None
        self._retry_at = now + self._retry_s
        self._retry_s = min(self._retry_s * 2, self.cfg.retry_max_s)

    def step_once(self) -> dict[str, Any] | None:
        """Eine Prüfung (vom Thread oder von Tests aufgerufen)."""
        now = self.clock()
        if self._grabber is None:
            if now < self._retry_at:
                return None
            try:
                self._grabber = self._factory()
            except Exception as e:  # kein Fenster, kein Ausgang
                self._off(str(e) or type(e).__name__)
                return None
        t0 = time.perf_counter()
        try:
            img, _new = self._grabber.grab()
        except Exception as e:  # ACCESS_LOST, Fenster zu …
            self._off(f"{type(e).__name__}: {e}")
            return None
        if img is None:
            return None
        with self._lock:
            held, busy = self._held, self._busy
        with self._lock:
            out = self.tracker.step(now, img, held, busy)
            out["ms"] = (time.perf_counter() - t0) * 1000
            self.state = out
            if out.get("switched"):
                self._last_auto_t = now
        self._retry_s = self.cfg.retry_s
        if out["status"] == OFF:
            log.debug("Seitenwechsel: %s", out["reason"])
        if self.cfg.debug and now - self._last_png >= 1.0:
            self._last_png = now
            from posefighter.paths import resolve_path

            d = resolve_path(self.cfg.debug_dir)
            d.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(
                str(d / f"{time.strftime('%H%M%S')}_{out['side']}_{out['status']}.png"), img
            )
        return out

    def _loop(self) -> None:
        with contextlib.suppress(Exception):  # Thread „unter normal“, das Spiel hat Vorrang
            k32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
            k32.GetCurrentThread.restype = ctypes.c_void_p
            k32.SetThreadPriority(ctypes.c_void_p(k32.GetCurrentThread()), -1)
        period = 1.0 / self.cfg.rate_hz
        while self._running:
            t0 = time.perf_counter()
            try:
                self.step_once()
            except Exception:
                log.exception("Seitenwechsel")
                self._off("Fehler")
            time.sleep(max(0.0, period - (time.perf_counter() - t0)))


def status_text(st: Mapping[str, Any] | None, mode: str) -> str:
    """Zeile fürs Spiel-Panel (Englisch, ohne „!“)."""
    if not st or mode == "off":
        return ""
    status, side = st.get("status"), str(st.get("side", "")).upper()
    if status == OFF:
        return "SIDE OFF (NO IMAGE) – F8"
    if status == WAIT:
        return "SIDE WAIT"
    if status == UNSURE:
        return "SIDE UNSURE"
    return f"SIDE AUTO ON · {side}" if mode == "on" else f"SIDE SHADOW → {side}"


# ------------------------------------------------------------------------------------------
# Offline-Auswertung und Live-Diagnose
# ------------------------------------------------------------------------------------------


def _held_from_keys(keys: str) -> int:
    a, d = "A" in keys, "D" in keys
    return -1 if a and not d else (1 if d and not a else 0)


def _read_truth(path: Path) -> list[tuple[float, str]]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r.get("t")]
    return sorted((float(r["t"]), r["seite"].strip()) for r in rows)


def _truth_at(truth: list[tuple[float, str]], t: float) -> str:
    cur = ""
    for tt, s in truth:
        if tt > t:
            break
        cur = s
    return cur


def evaluate(folder: Path, cfg: SideConfig) -> dict[str, Any]:
    """Tracker über gespeicherte E2-Bilder (256 px, alle 0,5 s) + messwerte.csv (8 Hz)."""
    with (folder / "messwerte.csv").open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f, delimiter=";"))
    imgs = {round(float(p.stem), 2): p for p in (folder / "bilder").glob("0*.png")}
    img_ts = sorted(imgs)
    tracker = SideTracker(cfg)
    truth = _read_truth(folder / "wahrheit.csv")
    res: list[dict[str, Any]] = []
    j = 0
    for r in rows:
        t = float(r["t_s"])
        img = None
        while j < len(img_ts) and img_ts[j] < t - 0.06:
            j += 1
        if j < len(img_ts) and abs(img_ts[j] - t) <= 0.06:
            img = cv2.imread(str(imgs[img_ts[j]]))
            j += 1
        b = float(r["helligkeit"]) if r["helligkeit"] != "nan" else None
        ch = float(r["bildwechsel"]) if r["bildwechsel"] != "nan" else None
        out = tracker.step(t, img, _held_from_keys(r.get("tasten_wasd", "")), False, b, ch)
        if img is not None:
            out["truth"] = _truth_at(truth, t)
            out["img"] = img
            res.append(out)
    cols = ["t", "state", "status", "side", "color_side", "truth", "votes", "x_mein", "x_cpu",
            "mass_mein", "mass_cpu", "reason"]  # fmt: skip
    with (folder / "eval.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, delimiter=";")
        w.writerow(cols)
        for o in res:
            w.writerow([f"{o.get(k):.3f}" if isinstance(o.get(k), float) else o.get(k, "")
                        for k in cols])  # fmt: skip
    _contact_sheet(folder / "kontaktbogen.png", res)
    # bewertet ab dem ersten Rundenstart (live beginnt jedes Match mit einem; die Aufnahmen
    # starten teils mitten im Kampf)
    scored = [o for o in res if o["truth"] in ("left", "right") and o["rounds"] > 0]
    n = max(len(scored), 1)
    right = sum(o["status"] == AUTO and o["side"] == o["truth"] for o in scored)
    wrong = sum(o["status"] == AUTO and o["side"] != o["truth"] for o in scored)
    unsure = len(scored) - right - wrong
    side_wrong = sum(o["side"] != o["truth"] for o in scored)
    return {"ordner": folder.name, "bewertet": len(scored), "richtig_%": 100 * right / n,
            "falsch_%": 100 * wrong / n, "unsicher_%": 100 * unsure / n,
            "seite_falsch_gesamt_%": 100 * side_wrong / n, "runden": tracker.rounds,
            "umschaltungen": tracker.switches}  # fmt: skip


def _contact_sheet(path: Path, res: list[dict[str, Any]], every_s: float = 2.0) -> None:
    tiles, last = [], -np.inf
    for o in res:
        if o["t"] - last < every_s - 0.1:
            continue
        last = o["t"]
        im = o["img"].copy()
        h, w = im.shape[:2]
        ok = o["truth"] in ("", o["side"])
        col = {AUTO: (0, 200, 0), UNSURE: (0, 200, 255), WAIT: (200, 200, 200), OFF: (0, 0, 255)}
        cv2.rectangle(im, (0, 0), (w - 1, h - 1), col.get(o["status"], (255, 255, 255)), 2)
        txt = f"{o['t']:.0f}s {o['side'][0].upper()} {o['status']}"
        cv2.putText(im, txt, (4, 14), 0, 0.42, (0, 255, 255) if ok else (0, 0, 255), 1)
        if o["truth"]:
            cv2.putText(
                im, f"wahr {o['truth'][0].upper()}", (4, h - 6), 0, 0.42, (255, 255, 255), 1
            )
        for k, c in (("x_mein", (0, 255, 0)), ("x_cpu", (0, 0, 255))):
            x = o.get(k)
            if x is not None and not np.isnan(x):
                cv2.line(im, (int(x * w), int(0.3 * h)), (int(x * w), int(0.9 * h)), c, 2)
        tiles.append(im)
    if not tiles:
        return
    while len(tiles) % 6:
        tiles.append(np.zeros_like(tiles[0]))
    rows = [np.hstack(tiles[i : i + 6]) for i in range(0, len(tiles), 6)]
    cv2.imwrite(str(path), np.vstack(rows))


def _live_test(cfg: SideConfig, seconds: float) -> None:
    ss = ScreenSide(cfg)
    t_end = time.perf_counter() + seconds
    next_print = 0.0
    period = 1.0 / cfg.rate_hz
    while time.perf_counter() < t_end:
        t0 = time.perf_counter()
        out = ss.step_once() or ss.poll()
        if t0 >= next_print:
            next_print = t0 + 1.0
            g = ss._grabber
            print(f"{(g.title if g else '–')[:20]:20} {out.get('state', '–'):10} "
                  f"Farbe {out.get('color_side', '–'):5} Stimmen {out.get('votes', 0):+.1f} "
                  f"→ {out.get('side', '–'):5} {out.get('status', '–'):6} {out.get('reason', '')} "
                  f"({out.get('ms', 0):.1f} ms)")  # fmt: skip
        time.sleep(max(0.0, period - (time.perf_counter() - t0)))
    ss.stop()


def main(argv: list[str] | None = None) -> None:
    from posefighter.config import cfg_get, load_config

    ap = argparse.ArgumentParser(description="Seitenwechsel aus dem Spielbild")
    ap.add_argument("--eval", nargs="+", type=Path, help="E2-Ergebnisordner auswerten")
    ap.add_argument("--test", action="store_true", help="Live-Diagnose ohne Tasten")
    ap.add_argument("--seconds", type=float, default=120)
    ap.add_argument("--config", default=None)
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    cfg = SideConfig.from_dict(cfg_get(load_config(a.config), "side_auto", {}))
    if a.eval:
        for folder in a.eval:
            r = evaluate(folder, cfg)
            print(" | ".join(f"{k} {v:.1f}" if isinstance(v, float) else f"{k} {v}"
                             for k, v in r.items()))  # fmt: skip
    elif a.test:
        _live_test(cfg, a.seconds)
    else:
        ap.print_help()


if __name__ == "__main__":
    main()
