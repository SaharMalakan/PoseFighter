"""Normalisierung: Seitenverhältnis, Hüftzentrierung, Rumpfskalierung und Root-Motion.

Alle Funktionen sind vektorisiert (``[..., 33, C]``: ein Frame oder eine Sequenz) und werden
in Teil 2 offline auf ganzen Clips genutzt. :class:`FeatureExtractor` ist das Streaming-
Gegenstück für den Live-Betrieb und liefert für dieselben Eingaben dieselben Werte.

Einheiten und Achsen:
- „aspektkorrigiert“: ``x' = x · W/H``, ``y' = y`` – beide in Bildhöhen, Abstände sind isotrop.
- Rumpflänge ``L`` = Abstand Schultermitte–Hüftmitte (aspektkorrigiert, in Bildhöhen).
- ``joints_norm``: Ursprung Hüftmitte, Einheit Rumpflängen, **y nach oben positiv**,
  x in Bildrichtung des **ungespiegelten** Bildes (anatomisch konsistent mit MediaPipe).
- ``head_offset``: in Anzeige-Orientierung (gespiegelt, wenn ``mirror``): positiv =
  Kopf im Anzeigebild rechts von der Referenz.
"""

from __future__ import annotations

from dataclasses import dataclass, field, fields
from typing import Any

import numpy as np

from posefighter.core.filters import Ema, OneEuroFilter
from posefighter.core.landmarks import (
    HEAD,
    JOINT_SETS,
    LEFT_ANKLE,
    RIGHT_ANKLE,
    VIS,
    head_center,
    hip_mid,
    shoulder_mid,
)

REFERENCES = ("hip", "shoulder")


# ------------------------------------------------------------------------------------------
# Reine Funktionen (vektorisiert)
# ------------------------------------------------------------------------------------------


def aspect(image_size: tuple[int, int] | list[int]) -> float:
    """Seitenverhältnis W/H."""
    return float(image_size[0]) / float(image_size[1])


def aspect_xy(lm_img: np.ndarray, image_size: tuple[int, int] | list[int]) -> np.ndarray:
    """``[..., 33, 2]`` aspektkorrigierte Koordinaten (``x · W/H``, ``y``) in Bildhöhen."""
    xy = np.asarray(lm_img[..., :2], dtype=np.float64).copy()
    xy[..., 0] *= aspect(image_size)
    return xy


def torso_length(xy: np.ndarray) -> np.ndarray:
    """Rumpflänge ``[...]`` aus aspektkorrigierten Koordinaten ``[..., 33, 2]``."""
    return np.linalg.norm(shoulder_mid(xy) - hip_mid(xy), axis=-1)


def normalize_joints(
    lm_img: np.ndarray,
    image_size: tuple[int, int] | list[int],
    scale: float | np.ndarray,
    joints: tuple[int, ...] | list[int] = JOINT_SETS["body"],
) -> np.ndarray:
    """``[..., J, 2]``: hüftzentriert, in Rumpflängen ``scale``, y nach oben positiv."""
    xy = aspect_xy(lm_img, image_size)
    rel = xy[..., list(joints), :] - hip_mid(xy)[..., None, :]
    rel[..., 1] *= -1.0
    return rel / np.asarray(scale, dtype=np.float64)[..., None, None]


def head_offset(
    lm_img: np.ndarray,
    image_size: tuple[int, int] | list[int],
    scale: float | np.ndarray = 1.0,
    reference: str = "hip",
    mirror: bool = True,
    head_points: tuple[int, ...] | list[int] = HEAD,
) -> np.ndarray:
    """Seitlicher Kopfversatz ``[...]`` in Rumpflängen, Anzeige-Orientierung.

    ``d = (x_kopf_anzeige − x_ref_anzeige) · W/H / scale`` mit ``x_anzeige = 1 − x`` bei
    ``mirror``. ``reference``: ``hip`` (Kopf + Oberkörper) oder ``shoulder`` (nur Nacken).
    Ohne Baseline – die zieht die Laufsteuerung ab. Mit ``scale=1`` in Bildhöhen.
    """
    if reference not in REFERENCES:
        raise ValueError(f"reference muss einer von {REFERENCES} sein, nicht {reference!r}")
    lm = np.asarray(lm_img, dtype=np.float64)
    x_head = head_center(lm, head_points)[..., 0]
    x_ref = (hip_mid(lm) if reference == "hip" else shoulder_mid(lm))[..., 0]
    d = (x_head - x_ref) * aspect(image_size) / np.asarray(scale, dtype=np.float64)
    return -d if mirror else d


def ankle_lift(
    lm_img: np.ndarray, scale: float | np.ndarray, min_visibility: float = 0.0
) -> np.ndarray:
    """Höhenunterschied der Knöchel ``[...]`` in Rumpflängen (ein Tritt hebt einen Fuß)."""
    lm = np.asarray(lm_img, dtype=np.float64)
    diff = np.abs(lm[..., LEFT_ANKLE, 1] - lm[..., RIGHT_ANKLE, 1])
    if lm.shape[-1] > VIS and min_visibility > 0:
        vis = np.minimum(lm[..., LEFT_ANKLE, VIS], lm[..., RIGHT_ANKLE, VIS])
        diff = np.where(vis >= min_visibility, diff, np.nan)
    return diff / np.asarray(scale, dtype=np.float64)


def root_height(
    lm_img: np.ndarray, scale: float | np.ndarray, standing_hip_y: float | np.ndarray
) -> np.ndarray:
    """Hüfthöhe relativ zur Standhöhe ``[...]`` in Rumpflängen (positiv = höher = Sprung)."""
    hip_y = hip_mid(np.asarray(lm_img, dtype=np.float64))[..., 1]
    return (np.asarray(standing_hip_y) - hip_y) / np.asarray(scale, dtype=np.float64)


def root_velocity(
    lm_img: np.ndarray,
    t_s: np.ndarray,
    image_size: tuple[int, int] | list[int],
    scale: float | np.ndarray,
) -> np.ndarray:
    """Hüftgeschwindigkeit ``[T, 2]`` (dx, dy) in Rumpflängen/s, y nach oben positiv.

    Kausal (Rückwärtsdifferenz, wie im Live-Betrieb); erster Frame = 0, an Lücken NaN.
    """
    hips = hip_mid(aspect_xy(lm_img, image_size))
    t = np.asarray(t_s, dtype=np.float64)
    v = np.zeros_like(hips)
    if len(hips) > 1:
        dt = np.diff(t)[:, None]
        with np.errstate(invalid="ignore", divide="ignore"):
            v[1:] = np.where(dt > 0, np.diff(hips, axis=0) / dt, 0.0)
    v[..., 1] *= -1.0
    return v / np.asarray(scale, dtype=np.float64)[..., None]


def normalize_sequence(
    lm_img: np.ndarray,
    t_ms: np.ndarray,
    image_size: tuple[int, int] | list[int],
    scale: float | None = None,
    standing_hip_y: float | None = None,
    joints: tuple[int, ...] | list[int] = JOINT_SETS["body"],
    mirror: bool = True,
    head_points: tuple[int, ...] | list[int] = HEAD,
) -> dict[str, np.ndarray]:
    """Offline-Merkmale eines Clips ``lm_img [T, 33, 5]`` (für Teil 2 und die Visualisierung).

    ``scale``/``standing_hip_y`` stammen idealerweise aus der Kalibrierung (Clip-Metadaten);
    sonst Median über die gültigen Frames.
    """
    lm = np.asarray(lm_img, dtype=np.float64)
    torso = torso_length(aspect_xy(lm, image_size))
    if scale is None:
        scale = float(np.nanmedian(torso)) if np.isfinite(torso).any() else 1.0
    if standing_hip_y is None:
        hy = hip_mid(lm)[..., 1]
        standing_hip_y = float(np.nanmedian(hy)) if np.isfinite(hy).any() else 0.5
    t_s = np.asarray(t_ms, dtype=np.float64) / 1000.0
    return {
        "joints_norm": normalize_joints(lm, image_size, scale, joints),
        "vis": lm[..., list(joints), VIS],
        "root_vel": root_velocity(lm, t_s, image_size, scale),
        "root_height": root_height(lm, scale, standing_hip_y),
        "head_offset_hip": head_offset(lm, image_size, scale, "hip", mirror, head_points),
        "head_offset_shoulder": head_offset(lm, image_size, scale, "shoulder", mirror, head_points),
        "ankle_lift": ankle_lift(lm, scale),
        "torso_len": torso,
        "scale": np.asarray(scale),
    }


# ------------------------------------------------------------------------------------------
# Streaming (Live): ein Frame nach dem anderen
# ------------------------------------------------------------------------------------------


@dataclass
class FeatureConfig:
    """Abschnitt ``preprocessing`` (+ ``locomotion.reference/head_points``, ``camera.mirror``)."""

    joint_set: str = "body"
    min_visibility: float = 0.5
    scale_ema_alpha: float = 0.02
    upright_tolerance: float = 0.15
    calm_velocity: float = 0.5
    one_euro: dict[str, float] = field(
        default_factory=lambda: {"min_cutoff": 1.5, "beta": 0.05, "d_cutoff": 1.0}
    )
    reference: str = "hip"
    head_points: tuple[int, ...] = HEAD
    mirror: bool = True

    @classmethod
    def from_config(cls, cfg: dict[str, Any] | None) -> FeatureConfig:
        cfg = cfg or {}
        pre = dict(cfg.get("preprocessing") or {})
        loco = cfg.get("locomotion") or {}
        known = {f.name for f in fields(cls)}
        values = {k: v for k, v in pre.items() if k in known and v is not None}
        if loco.get("reference"):
            values["reference"] = loco["reference"]
        if loco.get("head_points"):
            values["head_points"] = tuple(loco["head_points"])
        if "mirror" in (cfg.get("camera") or {}):
            values["mirror"] = bool(cfg["camera"]["mirror"])
        return cls(**values)


@dataclass
class Calibration:
    """Ergebnis der Kalibrierung (siehe :mod:`posefighter.core.calibration`)."""

    torso_len: float  # L0 in Bildhöhen (aspektkorrigiert)
    hip_y: float  # Standhöhe der Hüftmitte (normierte Bild-y)
    head_baseline_hip: float = 0.0  # Kopfversatz im ruhigen Stand in L0, Referenz Hüfte
    head_baseline_shoulder: float = 0.0  # … Referenz Schulter
    ts_ns: int = 0
    n_frames: int = 0

    def to_dict(self) -> dict[str, float | int]:
        return {f.name: getattr(self, f.name) for f in fields(self)}

    def baseline(self, reference: str) -> float:
        return self.head_baseline_hip if reference == "hip" else self.head_baseline_shoulder


@dataclass
class Measurement:
    """Rohgrößen eines Frames, die Kalibrierung und Merkmale gemeinsam brauchen."""

    valid: bool
    ts_ns: int
    torso_len: float = float("nan")  # aktuelle Rumpflänge (Bildhöhen)
    hip: np.ndarray = field(default_factory=lambda: np.full(2, np.nan))  # aspektkorrigiert
    hip_y: float = float("nan")  # Hüftmitte, normierte Bild-y
    hip_vel: np.ndarray = field(default_factory=lambda: np.full(2, np.nan))  # Bildhöhen/s, y oben
    head_dx_hip: float = float("nan")  # Kopf − Hüfte (Anzeige-Orientierung), Bildhöhen
    head_dx_shoulder: float = float("nan")  # Kopf − Schultermitte, Bildhöhen
    upright: bool = False

    @property
    def t_s(self) -> float:
        return self.ts_ns / 1e9

    @property
    def speed(self) -> float:
        """Hüftgeschwindigkeit in aktuellen Rumpflängen/s (NaN ohne Vorframe)."""
        return float(np.linalg.norm(self.hip_vel) / self.torso_len)


class FeatureExtractor:
    """Streaming-Merkmale pro Frame (Preprocessor-Modul, später der Live-Loop in Teil 3)."""

    def __init__(self, cfg: FeatureConfig | None = None) -> None:
        self.cfg = cfg or FeatureConfig()
        self.joints = JOINT_SETS.get(self.cfg.joint_set, JOINT_SETS["body"])
        self.calibration: Calibration | None = None
        self._scale = Ema(self.cfg.scale_ema_alpha)
        self._hip_y0 = Ema(self.cfg.scale_ema_alpha)
        self._speed = Ema(0.3)  # geglättete Hüftgeschwindigkeit für „ruhig“ (Rohwert zittert)
        self._display_filter = OneEuroFilter.from_dict(self.cfg.one_euro)
        self._prev_hip: np.ndarray | None = None
        self._prev_t: float | None = None

    def set_calibration(self, cal: Calibration | None) -> None:
        """Neue Kalibrierung übernehmen (``None`` = unkalibriert, z. B. nach Abwesenheit)."""
        self.calibration = cal
        t_s = cal.ts_ns / 1e9 if cal and cal.ts_ns else None
        self._scale.reset(cal.torso_len if cal else None, t_s)
        self._hip_y0.reset(cal.hip_y if cal else None, t_s)

    @property
    def scale(self) -> float | None:
        """Aktuelle Skala L0 (nur mit Kalibrierung)."""
        return self._scale.value if self.calibration is not None else None

    def measure(self, lm_img: np.ndarray, valid: bool, ts_ns: int, image_size) -> Measurement:
        """Rohgrößen eines Frames (Geschwindigkeit per Rückwärtsdifferenz zum Vorframe)."""
        t_s = ts_ns / 1e9
        if not valid:
            self._prev_hip, self._prev_t = None, None
            return Measurement(False, int(ts_ns))
        xy = aspect_xy(lm_img, image_size)
        hip, sh = hip_mid(xy), shoulder_mid(xy)
        vec = sh - hip
        vel = np.full(2, np.nan)
        if self._prev_hip is not None and self._prev_t is not None and t_s > self._prev_t:
            vel = (hip - self._prev_hip) / (t_s - self._prev_t)
            vel[1] *= -1.0
        self._prev_hip, self._prev_t = hip, t_s
        mirror, pts = self.cfg.mirror, self.cfg.head_points
        return Measurement(
            valid=True,
            ts_ns=int(ts_ns),
            torso_len=float(np.linalg.norm(vec)),
            hip=hip,
            hip_y=float(hip_mid(np.asarray(lm_img, np.float64))[1]),
            hip_vel=vel,
            head_dx_hip=float(head_offset(lm_img, image_size, 1.0, "hip", mirror, pts)),
            head_dx_shoulder=float(head_offset(lm_img, image_size, 1.0, "shoulder", mirror, pts)),
            upright=bool(abs(vec[0]) <= self.cfg.upright_tolerance * abs(vec[1])),
        )

    def features(
        self, lm_img: np.ndarray, m: Measurement, frame_idx: int, image_size
    ) -> dict[str, Any]:
        """Merkmale eines Frames. Ohne Kalibrierung: vorläufige Skala = aktuelle Rumpflänge."""
        if not m.valid:
            self._display_filter.reset()
            self._speed.reset()
            return self._invalid(m, frame_idx)
        speed = self._speed.update(m.speed, m.t_s) if np.isfinite(m.speed) else float("nan")
        calibrated = self.calibration is not None
        if calibrated:
            # Rumpflänge/Standhöhe nur im ruhigen, aufrechten Stand langsam nachführen –
            # sonst würde z. B. Ducken „wegnormalisiert“.
            near = abs(m.torso_len / self._scale.value - 1.0) < self.cfg.upright_tolerance
            calm = np.isfinite(speed) and speed < self.cfg.calm_velocity
            if m.upright and calm and near:
                self._scale.update(m.torso_len, m.t_s)
                self._hip_y0.update(m.hip_y, m.t_s)
            scale, hip_y0 = self._scale.value, self._hip_y0.value
        else:
            scale, hip_y0 = m.torso_len, m.hip_y
        vel = np.nan_to_num(m.hip_vel) / scale
        off_hip, off_sh = m.head_dx_hip / scale, m.head_dx_shoulder / scale
        smooth = self._display_filter(np.asarray(lm_img[:, :2], np.float64), m.t_s)
        return {
            "valid": True,
            "calibrated": calibrated,
            "ts_ns": m.ts_ns,
            "frame_idx": int(frame_idx),
            "joints_norm": normalize_joints(lm_img, image_size, scale, self.joints).astype(
                np.float32
            ),
            "vis": np.asarray(lm_img[list(self.joints), VIS], np.float32),
            "root_vel": vel.astype(np.float32),
            "root_height": float(root_height(lm_img, scale, hip_y0)),
            "head_offset": off_hip if self.cfg.reference == "hip" else off_sh,
            "head_offset_hip": off_hip,
            "head_offset_shoulder": off_sh,
            "ankle_lift": float(ankle_lift(lm_img, scale, self.cfg.min_visibility)),
            "torso_len": m.torso_len,
            "torso_len_px": m.torso_len * float(image_size[1]),
            "scale": float(scale),
            "upright": m.upright,
            "lm_smooth": smooth.astype(np.float32),
        }

    def _invalid(self, m: Measurement, frame_idx: int) -> dict[str, Any]:
        n = len(self.joints)
        nan = float("nan")
        return {
            "valid": False,
            "calibrated": self.calibration is not None,
            "ts_ns": m.ts_ns,
            "frame_idx": int(frame_idx),
            "joints_norm": np.full((n, 2), np.nan, np.float32),
            "vis": np.zeros(n, np.float32),
            "root_vel": np.zeros(2, np.float32),
            "root_height": nan,
            "head_offset": nan,
            "head_offset_hip": nan,
            "head_offset_shoulder": nan,
            "ankle_lift": nan,
            "torso_len": nan,
            "torso_len_px": nan,
            "scale": self.scale if self.scale is not None else nan,
            "upright": False,
            "lm_smooth": None,
        }
