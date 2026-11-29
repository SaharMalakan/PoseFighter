"""Kamera-Capture mit eigenem Thread: immer das neueste Bild, Zeitstempel, Wiederverbindung.

Ersetzt das eingebaute SignalHub-``Webcam``-Modul (kein Windows-Backend, keine Prüfung von
``read()``, kein ``release()``). Gespiegelt wird hier **nicht** – das Bild bleibt im Original,
damit MediaPipes Links-rechts-Zuordnung anatomisch korrekt ist.

Nach dem Öffnen prüft ein ~1-s-Selbsttest Helligkeit und Bildrate. Schlägt er fehl (schwarzes
Bild oder ~1 FPS, z. B. weil ein anderes Programm die Kamera hält oder der Treiber MJPG nicht
liefert), wird die Kamera freigegeben und der Reihe nach :data:`FALLBACKS` versucht.
"""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import asdict, dataclass, fields, replace
from typing import Any

import cv2
import numpy as np

from posefighter.core.timing import RollingStats

log = logging.getLogger(__name__)

BACKENDS: dict[str, int] = {"dshow": cv2.CAP_DSHOW, "msmf": cv2.CAP_MSMF, "any": cv2.CAP_ANY}
# Ersatzvarianten nach der konfigurierten (msmf öffnet auf dem Laptop erst nach 30–35 s)
# 16:9-Modi (voller Bildwinkel; 640x480 ist bei der Laptop-Kamera ein Mittelausschnitt),
# YUY2 nur in 640x360 (YUY2 1280x720 liefert über USB 2.0 nur ~10 FPS)
FALLBACKS: tuple[dict[str, Any], ...] = (
    {"backend": "dshow", "mjpg": False, "width": 640, "height": 360},
    {"backend": "msmf", "mjpg": False, "width": 1280, "height": 720},
)
MIN_BRIGHTNESS = 10.0  # mittlere Helligkeit 0–255; darunter gilt das Bild als schwarz


class CameraError(RuntimeError):
    """Kamera konnte nicht geöffnet werden oder liefert keine Bilder."""


@dataclass
class CameraConfig:
    """Einstellungen der Kamera (Abschnitt ``camera`` in config.yml)."""

    device_index: int = 0
    backend: str = "dshow"
    width: int = 1280
    height: int = 720
    fps: int = 30
    mjpg: bool = True
    # None = Auto-Belichtung; Zahl = manuell (DSHOW: log2 Sekunden, z. B. -5)
    exposure: float | None = None
    # Testquelle statt Kamera: Standbild im Takt von fps (fps 0 = so schnell wie abgefragt)
    test_image: str | None = None
    threaded: bool = True
    frame_timeout_ms: int = 100
    lost_after_s: float = 1.0
    reconnect_s: float = 2.0
    self_test_s: float = 1.5  # Selbsttest nach dem Öffnen (0 = aus)
    # Fehlerbild „Kamera belegt“: ~1 FPS. Bei wenig Licht liefert die Kamera nur ~16 FPS
    # (Auto-Belichtung) – das ist kein Fehler, deshalb eine niedrige Schwelle.
    self_test_min_fps: float = 8.0

    @classmethod
    def from_dict(cls, d: dict[str, Any] | None) -> CameraConfig:
        known = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in (d or {}).items() if k in known and v is not None})


@dataclass
class CameraInfo:
    """Angefragte und tatsächlich gelieferte Kamera-Parameter."""

    device_index: int
    backend: str
    requested_size: tuple[int, int]
    requested_fps: float
    actual_size: tuple[int, int]
    actual_fps: float
    fourcc: str
    variant: str = ""  # z. B. "dshow MJPG 640x480"
    test_fps: float = float("nan")  # gemessen im Selbsttest
    test_brightness: float = float("nan")
    test_ok: bool = True  # False: auch die Ersatzvarianten lieferten kein brauchbares Bild

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["requested_size"] = list(self.requested_size)
        d["actual_size"] = list(self.actual_size)
        return d


@dataclass
class Frame:
    """Ein Kamerabild (BGR, uint8, ungespiegelt) mit Capture-Zeitstempel."""

    image: np.ndarray
    ts_ns: int
    idx: int


def _fourcc_str(value: float) -> str:
    code = int(value)
    return "".join(chr((code >> (8 * i)) & 0xFF) for i in range(4)).strip("\x00") or "?"


def open_capture(cfg: CameraConfig) -> tuple[cv2.VideoCapture, CameraInfo]:
    """Öffnet die Kamera, setzt MJPG/Auflösung/FPS und liest die tatsächlichen Werte zurück."""
    backend = BACKENDS.get(cfg.backend.lower())
    if backend is None:
        raise CameraError(f"Unbekanntes Backend {cfg.backend!r} (erlaubt: {list(BACKENDS)})")
    cap = cv2.VideoCapture(int(cfg.device_index), backend)
    if not cap.isOpened():
        cap.release()
        raise CameraError(f"Kamera {cfg.device_index} ({cfg.backend}) lässt sich nicht öffnen")
    # Reihenfolge empirisch für DirectShow: erst Auflösung und FPS, DANN FourCC.
    # FourCC zuerst ergibt YUY2 (720p nur ~10 FPS über USB 2.0), siehe docs/entscheidungen.md.
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, int(cfg.width))
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, int(cfg.height))
    cap.set(cv2.CAP_PROP_FPS, float(cfg.fps))
    if cfg.mjpg:
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # wird nicht von jedem Backend unterstützt
    if cfg.exposure is not None:
        # Auto-Belichtung senkt bei wenig Licht die Bildrate (gemessen: 16,5 statt 30 FPS).
        cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.25)
        cap.set(cv2.CAP_PROP_EXPOSURE, float(cfg.exposure))
    info = CameraInfo(
        device_index=int(cfg.device_index),
        backend=cfg.backend,
        requested_size=(int(cfg.width), int(cfg.height)),
        requested_fps=float(cfg.fps),
        actual_size=(
            int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        ),
        actual_fps=float(cap.get(cv2.CAP_PROP_FPS)),
        fourcc=_fourcc_str(cap.get(cv2.CAP_PROP_FOURCC)),
    )
    info.variant = f"{cfg.backend} {'MJPG' if cfg.mjpg else info.fourcc} {cfg.width}x{cfg.height}"
    return cap, info


def self_test(cap: cv2.VideoCapture, seconds: float) -> tuple[float, float]:
    """``(FPS, mittlere Helligkeit)``, beides aus der zweiten Hälfte von ``seconds``: Die
    Kamera läuft ~0,5 s an (gemessen 4 FPS) und regelt erst dann die Belichtung ein."""
    t0 = time.perf_counter()
    stamps: list[float] = []
    means: list[float] = []
    while time.perf_counter() - t0 < seconds:
        ok, image = cap.read()
        if ok and image is not None:
            stamps.append(time.perf_counter() - t0)
            means.append(float(image[::8, ::8].mean()))
    if not stamps:
        return 0.0, 0.0
    late = [m for s, m in zip(stamps, means, strict=True) if s >= seconds / 2]
    if not late:
        return 0.0, 0.0
    return len(late) / (seconds / 2), float(np.mean(late))


def open_with_fallback(cfg: CameraConfig) -> tuple[cv2.VideoCapture, CameraInfo, CameraConfig]:
    """Öffnet die konfigurierte Variante, bei fehlgeschlagenem Selbsttest die Ersatzvarianten.

    Liefert keine Variante ein brauchbares Bild, bleibt die mit der höchsten Bildrate offen und
    ``info.test_ok`` ist ``False`` (das HUD zeigt dann „Kamera belegt?“)."""
    variants = [cfg] + [
        replace(cfg, **fb) for fb in FALLBACKS if any(getattr(cfg, k) != v for k, v in fb.items())
    ]
    best: tuple[cv2.VideoCapture, CameraInfo, CameraConfig] | None = None
    errors = []
    for var in variants:
        try:
            cap, info = open_capture(var)
        except CameraError as exc:
            errors.append(str(exc))
            continue
        if cfg.self_test_s <= 0:
            return cap, info, var
        fps, bright = self_test(cap, cfg.self_test_s)
        info.test_fps, info.test_brightness = round(fps, 1), round(bright, 1)
        if bright > MIN_BRIGHTNESS and fps >= cfg.self_test_min_fps:
            if best is not None:
                best[0].release()  # gemerkte, fehlgeschlagene Variante freigeben
            if var is not cfg:
                log.warning("Kamera: Ersatzvariante %s gewählt", info.variant)
            return cap, info, var
        log.warning(
            "Kamera-Selbsttest %s fehlgeschlagen: %.1f FPS, Helligkeit %.0f – nächste Variante",
            info.variant, fps, bright,
        )  # fmt: skip
        if best is None or fps > best[1].test_fps:
            if best is not None:
                best[0].release()
            best = (cap, info, var)
        else:
            cap.release()
    if best is None:
        raise CameraError("; ".join(errors) or "Kamera lässt sich nicht öffnen")
    best[1].test_ok = False
    log.error("Kamera liefert kein brauchbares Bild – belegt ein anderes Programm die Kamera?")
    return best


class Camera:
    """Kamera mit optionalem Capture-Thread.

    Im Thread-Modus liest ein Hintergrund-Thread dauerhaft und hält nur das neueste Bild.
    :meth:`read` wartet auf ein **neues** Bild (nie dasselbe zweimal) und liefert ``None``
    bei Timeout. Der Zeitstempel wird direkt nach ``read()`` genommen: Bei DirectShow ist
    ``grab()`` ein No-Op, das Warten auf das neue Bild passiert erst in ``retrieve()``.
    """

    def __init__(self, cfg: CameraConfig) -> None:
        self.cfg = cfg
        self.info: CameraInfo | None = None
        self.active = cfg  # tatsächlich genutzte Variante (nach Selbsttest/Fallback)
        self.capture_interval_ms = RollingStats(120)
        self.captured = 0
        self.consumed = 0
        self._cap: cv2.VideoCapture | None = None
        self._cond = threading.Condition()
        self._frame: Frame | None = None
        self._last_read_idx = -1
        self._last_frame_ns = 0
        self._next_idx = 0
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._last_attempt = 0.0

    # ------------------------------------------------------------------ Lebenszyklus

    def open(self, raise_on_fail: bool = True) -> CameraInfo | None:
        """Öffnet die Kamera. Mit ``raise_on_fail=False`` versucht der Thread es weiter."""
        try:
            self._cap, self.info, self.active = open_with_fallback(self.cfg)
            log.info(
                "Kamera %s (%s): angefragt %sx%s@%s, geliefert %sx%s@%.1f, FourCC %s, "
                "Selbsttest %.1f FPS / Helligkeit %.0f",
                self.active.device_index,
                self.info.variant,
                *self.info.requested_size,
                self.active.fps,
                *self.info.actual_size,
                self.info.actual_fps,
                self.info.fourcc,
                self.info.test_fps,
                self.info.test_brightness,
            )
        except CameraError:
            if raise_on_fail:
                raise
            log.error(
                "Kamera %s nicht verfügbar – neuer Versuch im Hintergrund", self.cfg.device_index
            )
        self._last_frame_ns = time.perf_counter_ns()
        if self.cfg.threaded:
            self._stop.clear()
            self._thread = threading.Thread(target=self._run, name="camera-capture", daemon=True)
            self._thread.start()
        return self.info

    def close(self) -> None:
        """Beendet den Thread und gibt die Kamera frei (Auto-Belichtung wiederherstellen)."""
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        if self._cap is not None:
            if self.cfg.exposure is not None:  # Treiber merkt sich manuelle Belichtung sonst
                self._cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.75)
            self._cap.release()
            self._cap = None

    def __enter__(self) -> Camera:
        self.open()
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    # ------------------------------------------------------------------ Lesen

    @property
    def ok(self) -> bool:
        """``False``, wenn seit ``lost_after_s`` kein Bild mehr kam."""
        age_s = (time.perf_counter_ns() - self._last_frame_ns) / 1e9
        return self._cap is not None and age_s < self.cfg.lost_after_s

    def read(self, timeout_s: float | None = None) -> Frame | None:
        """Liefert das neueste, noch nicht gelesene Bild oder ``None`` (Timeout/Fehler)."""
        if timeout_s is None:
            timeout_s = self.cfg.frame_timeout_ms / 1000.0
        if not self.cfg.threaded:
            return self._read_direct()
        with self._cond:
            got = self._cond.wait_for(
                lambda: self._frame is not None and self._frame.idx > self._last_read_idx,
                timeout=timeout_s,
            )
            if not got or self._frame is None:
                return None
            self._last_read_idx = self._frame.idx
            self.consumed += 1
            return self._frame

    def _grab(self) -> Frame | None:
        cap = self._cap
        if cap is None:
            return None
        ok, image = cap.read()
        ts = time.perf_counter_ns()
        if not ok or image is None:
            return None
        if self._last_frame_ns and self.captured:
            self.capture_interval_ms.add((ts - self._last_frame_ns) / 1e6)
        self._last_frame_ns = ts
        frame = Frame(image=image, ts_ns=ts, idx=self._next_idx)
        self._next_idx += 1
        self.captured += 1
        return frame

    def _read_direct(self) -> Frame | None:
        frame = self._grab()
        if frame is not None:
            self.consumed += 1
        return frame

    def _run(self) -> None:
        while not self._stop.is_set():
            if self._cap is None:
                self._try_reconnect()
                self._stop.wait(0.05)
                continue
            frame = self._grab()
            if frame is None:
                age_s = (time.perf_counter_ns() - self._last_frame_ns) / 1e9
                if age_s > self.cfg.lost_after_s:
                    log.warning("Kamera liefert keine Bilder mehr – Verbindung wird neu aufgebaut")
                    self._cap.release()
                    self._cap = None
                self._stop.wait(0.01)
                continue
            with self._cond:
                self._frame = frame
                self._cond.notify_all()

    def _try_reconnect(self) -> None:
        now = time.monotonic()
        if now - self._last_attempt < self.cfg.reconnect_s:
            return
        self._last_attempt = now
        try:
            self._cap, info = open_capture(self.active)  # bewährte Variante, ohne Selbsttest
            info.variant = self.info.variant if self.info else info.variant
            self.info = info
            self._last_frame_ns = time.perf_counter_ns()
            log.info("Kamera %s wieder verbunden", self.cfg.device_index)
        except CameraError:
            pass

    @property
    def dropped(self) -> int:
        """Bilder, die erfasst, aber nie gelesen wurden (Pipeline langsamer als Kamera)."""
        return max(0, self.captured - self.consumed)


class ImageCamera:
    """Testquelle mit der Schnittstelle von :class:`Camera`: liefert ein Standbild wiederholt.

    Für Tests und Durchsatzmessungen ohne Person vor der Kamera (``camera.test_image``).
    ``fps > 0`` taktet wie eine Kamera, ``fps = 0`` liefert so schnell wie abgefragt.
    """

    def __init__(self, cfg: CameraConfig, image: np.ndarray | None = None) -> None:
        self.cfg = cfg
        if image is None:
            from posefighter.paths import resolve_path

            image = cv2.imread(str(resolve_path(cfg.test_image)))
            if image is None:
                raise CameraError(f"Testbild {cfg.test_image} nicht lesbar")
        self.image = image
        h, w = image.shape[:2]
        self.info = CameraInfo(-1, "image", (w, h), float(cfg.fps), (w, h), float(cfg.fps), "STILL")
        self.capture_interval_ms = RollingStats(120)
        self.captured = self.consumed = 0
        self._next_ns = 0
        self._last_ns = 0

    def open(self, raise_on_fail: bool = True) -> CameraInfo:
        return self.info

    def close(self) -> None:
        pass

    def __enter__(self) -> ImageCamera:
        return self

    def __exit__(self, *exc: object) -> None:
        pass

    @property
    def ok(self) -> bool:
        return True

    @property
    def dropped(self) -> int:
        return 0

    def read(self, timeout_s: float | None = None) -> Frame:
        if self.cfg.fps > 0:
            period = int(1e9 / self.cfg.fps)
            now = time.perf_counter_ns()
            if self._next_ns > now:
                time.sleep((self._next_ns - now) / 1e9)
            self._next_ns = max(self._next_ns, now) + period
        ts = time.perf_counter_ns()
        if self._last_ns:
            self.capture_interval_ms.add((ts - self._last_ns) / 1e6)
        self._last_ns = ts
        frame = Frame(image=self.image, ts_ns=ts, idx=self.captured)
        self.captured += 1
        self.consumed += 1
        return frame
