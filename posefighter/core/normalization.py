"""Normalisierung im Körperframe: Seitenverhältnis, Hüftzentrierung, Rumpfskala, Blickrichtung.

Die Kamera steht seitlich, die Person im Profil. Alle Merkmale liegen deshalb im
**Körperframe**: x zeigt in Blickrichtung (vorne positiv), y nach oben. Sie bedeuten dasselbe,
egal ob die Person im Bild nach links oder rechts schaut und ob die Anzeige gespiegelt ist.

Alle Funktionen sind vektorisiert (``[..., 33, C]``: ein Frame oder eine Sequenz) und werden
in Teil 2 offline auf ganzen Clips genutzt. :class:`FeatureExtractor` ist das Streaming-
Gegenstück für den Live-Betrieb und liefert für dieselben Eingaben dieselben Werte.

Einheiten und Achsen:
- „aspektkorrigiert“: ``x' = x · W/H``, ``y' = y`` – beide in Bildhöhen, Abstände sind isotrop.
- Rumpflänge ``L`` = Abstand Schultermitte–Hüftmitte (aspektkorrigiert, in Bildhöhen).
- ``facing``: Blickrichtung im **ungespiegelten** Bild, +1 = nach rechts (+x), −1 = nach links.
  Fest aus ``camera_side`` (:func:`camera_facing`, die Person schaut immer nach vorn zum TV);
  ohne ``camera_side`` aus Nase vor Ohren und Zehen vor Ferse (:func:`facing_score`) mit Hysterese.
- ``joints_norm``: Ursprung Hüftmitte, Einheit Rumpflängen, x = Bild-x · ``facing``
  (vorne positiv), y nach oben positiv.
- ``head_offset``: Kopfmitte minus Hüftmitte in Blickrichtung, positiv = vorgelehnt.
"""

from __future__ import annotations

from dataclasses import dataclass, field, fields
from typing import Any

import numpy as np

from posefighter.core.filters import Ema, OneEuroFilter
from posefighter.core.landmarks import (
    FACING_PAIRS,
    JOINT_SETS,
    LEFT_ANKLE,
    LEFT_SHOULDER,
    RIGHT_ANKLE,
    RIGHT_SHOULDER,
    VIS,
    head_center,
    hip_mid,
    shoulder_mid,
)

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


def facing_score(
    lm_img: np.ndarray,
    image_size: tuple[int, int] | list[int],
    min_visibility: float = 0.5,
    max_shoulder_width: float = 0.6,
) -> np.ndarray:
    """Blickrichtung ``[...]`` im ungespiegelten Bild: > 0 = nach rechts, < 0 = nach links.

    Nach Visibility gewichtetes Mittel der x-Abstände „vorne − hinten“ (``FACING_PAIRS``:
    Nase − Ohr, Zehen − Ferse) in Rumpflängen; echte Profile liegen bei etwa ±0,1…0,3.
    NaN, wenn kein Paar sichtbar ist oder die Person nicht seitlich steht: Schulterbreite im
    Bild über ``max_shoulder_width`` Rumpflängen (frontal 0,7–0,9, halbseitlich bis ~0,6).
    Frontal schwankt der Score sonst zufällig um ±0,1 und würde die Blickrichtung kippen lassen.
    """
    lm = np.asarray(lm_img, dtype=np.float64)
    front, back = (list(idx) for idx in zip(*FACING_PAIRS, strict=True))
    dx = lm[..., front, 0] - lm[..., back, 0]
    w = np.minimum(np.nan_to_num(lm[..., front, VIS]), np.nan_to_num(lm[..., back, VIS]))
    w = np.where((w >= min_visibility) & np.isfinite(dx), w, 0.0)
    wsum = w.sum(axis=-1)
    xy = aspect_xy(lm, image_size)
    torso = torso_length(xy)
    with np.errstate(invalid="ignore", divide="ignore"):
        score = (np.nan_to_num(dx) * w).sum(axis=-1) / wsum * aspect(image_size) / torso
        shoulders = np.abs(xy[..., LEFT_SHOULDER, 0] - xy[..., RIGHT_SHOULDER, 0]) / torso
    return np.where((wsum > 0) & (shoulders <= max_shoulder_width), score, np.nan)


# Kamera links/rechts von der Person, die nach vorn zum TV schaut → feste Blickrichtung im
# ungespiegelten Bild (Kamera links sieht die linke Körperseite, die Nase zeigt im Bild nach links)
CAMERA_SIDE_FACING: dict[str, int] = {"left": -1, "right": 1}


def camera_facing(camera_side: str | None) -> int | None:
    """Feste Blickrichtung aus ``camera_side`` (``None`` = automatisch aus der Pose)."""
    return CAMERA_SIDE_FACING.get(str(camera_side).lower()) if camera_side else None


def next_facing(facing: int, score: float, threshold: float) -> int:
    """Ein Schritt der Hysterese: Die Blickrichtung folgt dem Score erst ab ``|score| ≥
    threshold`` – beim Umdrehen (frontal, Score ≈ 0) bleibt die alte stehen."""
    if np.isfinite(score) and abs(score) >= threshold:
        return 1 if score > 0 else -1
    return facing


def track_facing(scores: np.ndarray, threshold: float, facing: int = 1) -> np.ndarray:
    """Blickrichtung je Frame ``int[T]`` – offline mit derselben Hysterese wie live."""
    out = np.empty(len(scores), dtype=np.int64)
    for i, score in enumerate(scores):
        facing = next_facing(facing, float(score), threshold)
        out[i] = facing
    return out


def normalize_joints(
    lm_img: np.ndarray,
    image_size: tuple[int, int] | list[int],
    scale: float | np.ndarray,
    joints: tuple[int, ...] | list[int] = JOINT_SETS["body"],
    facing: int | np.ndarray = 1,
) -> np.ndarray:
    """``[..., J, 2]``: hüftzentriert, in Rumpflängen ``scale``, x vorne und y oben positiv."""
    xy = aspect_xy(lm_img, image_size)
    rel = xy[..., list(joints), :] - hip_mid(xy)[..., None, :]
    rel[..., 0] *= np.asarray(facing, dtype=np.float64)[..., None]
    rel[..., 1] *= -1.0
    return rel / np.asarray(scale, dtype=np.float64)[..., None, None]


def head_offset(
    lm_img: np.ndarray,
    image_size: tuple[int, int] | list[int],
    scale: float | np.ndarray = 1.0,
    facing: int | np.ndarray = 1,
) -> np.ndarray:
    """Kopfversatz ``[...]`` in Rumpflängen: Kopfmitte (Ohren) minus Hüftmitte in Blickrichtung.

    Positiv = vorgelehnt, negativ = zurückgelehnt. Ohne Baseline – die zieht die Laufsteuerung
    ab. Mit ``scale=1`` in Bildhöhen.
    """
    lm = np.asarray(lm_img, dtype=np.float64)
    dx = head_center(lm)[..., 0] - hip_mid(lm)[..., 0]
    return dx * aspect(image_size) * np.asarray(facing) / np.asarray(scale, dtype=np.float64)


def ankle_lift(lm_img: np.ndarray, scale: float | np.ndarray) -> np.ndarray:
    """Höhenunterschied der Knöchel ``[...]`` in Rumpflängen (ein Tritt hebt einen Fuß).

    Ohne Visibility-Prüfung: Im Profil ist der abgewandte Knöchel oft verdeckt, seine
    Schätzung reicht aber für die Tritt-Sperre der Laufsteuerung.
    """
    lm = np.asarray(lm_img, dtype=np.float64)
    diff = np.abs(lm[..., LEFT_ANKLE, 1] - lm[..., RIGHT_ANKLE, 1])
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
    facing: int | np.ndarray = 1,
) -> np.ndarray:
    """Hüftgeschwindigkeit ``[T, 2]`` in Rumpflängen/s, x vorne und y oben positiv.

    Kausal (Rückwärtsdifferenz, wie im Live-Betrieb); erster Frame = 0, an Lücken NaN.
    """
    hips = hip_mid(aspect_xy(lm_img, image_size))
    t = np.asarray(t_s, dtype=np.float64)
    v = np.zeros_like(hips)
    if len(hips) > 1:
        dt = np.diff(t)[:, None]
        with np.errstate(invalid="ignore", divide="ignore"):
            v[1:] = np.where(dt > 0, np.diff(hips, axis=0) / dt, 0.0)
    v[..., 0] *= np.asarray(facing, dtype=np.float64)
    v[..., 1] *= -1.0
    return v / np.asarray(scale, dtype=np.float64)[..., None]


def normalize_sequence(
    lm_img: np.ndarray,
    t_ms: np.ndarray,
    image_size: tuple[int, int] | list[int],
    scale: float | None = None,
    standing_hip_y: float | None = None,
    joints: tuple[int, ...] | list[int] = JOINT_SETS["body"],
    facing: int | np.ndarray | None = None,
    facing_threshold: float = 0.1,
    min_visibility: float = 0.5,
    max_shoulder_width: float = 0.6,
) -> dict[str, np.ndarray]:
    """Offline-Merkmale eines Clips ``lm_img [T, 33, 5]`` (für Teil 2 und die Visualisierung).

    ``scale``/``standing_hip_y`` stammen idealerweise aus der Kalibrierung (Clip-Metadaten);
    sonst Median über die gültigen Frames. ``facing`` wird sonst wie live per Hysterese aus
    :func:`facing_score` verfolgt (dreht sich die Person im Clip um, wechselt es mit).
    """
    lm = np.asarray(lm_img, dtype=np.float64)
    torso = torso_length(aspect_xy(lm, image_size))
    if scale is None:
        scale = float(np.nanmedian(torso)) if np.isfinite(torso).any() else 1.0
    if standing_hip_y is None:
        hy = hip_mid(lm)[..., 1]
        standing_hip_y = float(np.nanmedian(hy)) if np.isfinite(hy).any() else 0.5
    if facing is None:
        score = facing_score(lm, image_size, min_visibility, max_shoulder_width)
        facing = track_facing(score, facing_threshold)
    t_s = np.asarray(t_ms, dtype=np.float64) / 1000.0
    return {
        "joints_norm": normalize_joints(lm, image_size, scale, joints, facing),
        "vis": lm[..., list(joints), VIS],
        "root_vel": root_velocity(lm, t_s, image_size, scale, facing),
        "root_height": root_height(lm, scale, standing_hip_y),
        "head_offset": head_offset(lm, image_size, scale, facing),
        "facing": np.broadcast_to(np.asarray(facing), torso.shape),
        "ankle_lift": ankle_lift(lm, scale),
        "torso_len": torso,
        "scale": np.asarray(scale),
    }


# ------------------------------------------------------------------------------------------
# Streaming (Live): ein Frame nach dem anderen
# ------------------------------------------------------------------------------------------


@dataclass
class FeatureConfig:
    """Abschnitt ``preprocessing`` in config.yml."""

    joint_set: str = "body"
    min_visibility: float = 0.5
    scale_ema_alpha: float = 0.02
    upright_tolerance: float = 0.15
    calm_velocity: float = 0.5
    facing_threshold: float = 0.1
    max_shoulder_width: float = 0.6
    fixed_facing: int | None = None  # aus camera_side; None = automatisch (Hysterese)
    one_euro: dict[str, float] = field(
        default_factory=lambda: {"min_cutoff": 1.5, "beta": 0.05, "d_cutoff": 1.0}
    )

    @classmethod
    def from_dict(cls, d: dict[str, Any] | None) -> FeatureConfig:
        known = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in (d or {}).items() if k in known and v is not None})


@dataclass
class Calibration:
    """Ergebnis der Kalibrierung (siehe :mod:`posefighter.core.calibration`)."""

    torso_len: float  # L0 in Bildhöhen (aspektkorrigiert)
    hip_y: float  # Standhöhe der Hüftmitte (normierte Bild-y)
    head_baseline: float = 0.0  # Kopfversatz im ruhigen Stand in L0 (+ = Kopf vor der Hüfte)
    facing: int = 1  # Blickrichtung beim Kalibrieren (ungespiegeltes Bild)
    ts_ns: int = 0
    n_frames: int = 0

    def to_dict(self) -> dict[str, float | int]:
        return {f.name: getattr(self, f.name) for f in fields(self)}


@dataclass
class Measurement:
    """Rohgrößen eines Frames, die Kalibrierung und Merkmale gemeinsam brauchen.

    Waagerechte Größen (``hip_vel``, ``head_dx``) liegen schon in Blickrichtung ``facing``.
    """

    valid: bool
    ts_ns: int
    facing: int = 1  # Blickrichtung nach Hysterese (ungespiegeltes Bild)
    facing_score: float = float("nan")
    torso_len: float = float("nan")  # aktuelle Rumpflänge (Bildhöhen)
    hip: np.ndarray = field(default_factory=lambda: np.full(2, np.nan))  # aspektkorrigiert
    hip_y: float = float("nan")  # Hüftmitte, normierte Bild-y
    hip_vel: np.ndarray = field(default_factory=lambda: np.full(2, np.nan))  # Bildhöhen/s
    head_dx: float = float("nan")  # Kopf − Hüfte in Blickrichtung, Bildhöhen
    tilt: float = float("nan")  # Rumpfneigung |dx/dy| Schulter−Hüfte (0 = aufrecht)
    profile: bool = False  # steht seitlich zur Kamera (Blickrichtung eindeutig)
    facing_mismatch_s: float = 0.0  # so lange widerspricht die Pose der festen Blickrichtung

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
        self.facing = self.cfg.fixed_facing or 1  # sonst 1, bis die Pose eindeutig ist
        self._auto_facing = 1  # aus der Pose (bei fester Blickrichtung nur zur Plausibilität)
        self._mismatch_since: float | None = None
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
            return Measurement(False, int(ts_ns), self.facing)
        cfg = self.cfg
        score = float(facing_score(lm_img, image_size, cfg.min_visibility, cfg.max_shoulder_width))
        self._auto_facing = next_facing(self._auto_facing, score, cfg.facing_threshold)
        self.facing = cfg.fixed_facing or self._auto_facing
        # Pose zeigt eindeutig in die andere Richtung → camera_side vermutlich falsch eingestellt
        wrong = bool(cfg.fixed_facing) and abs(score) >= cfg.facing_threshold
        wrong = wrong and int(np.sign(score)) != cfg.fixed_facing
        if wrong:
            self._mismatch_since = self._mismatch_since if self._mismatch_since else t_s
        else:
            self._mismatch_since = None
        xy = aspect_xy(lm_img, image_size)
        hip, sh = hip_mid(xy), shoulder_mid(xy)
        vec = sh - hip
        vel = np.full(2, np.nan)
        if self._prev_hip is not None and self._prev_t is not None and t_s > self._prev_t:
            vel = (hip - self._prev_hip) / (t_s - self._prev_t)
            vel *= (self.facing, -1.0)  # x in Blickrichtung, y nach oben
        self._prev_hip, self._prev_t = hip, t_s
        return Measurement(
            valid=True,
            ts_ns=int(ts_ns),
            facing=self.facing,
            facing_score=score,
            torso_len=float(np.linalg.norm(vec)),
            hip=hip,
            hip_y=float(hip_mid(np.asarray(lm_img, np.float64))[1]),
            hip_vel=vel,
            head_dx=float(head_offset(lm_img, image_size, 1.0, self.facing)),
            tilt=float(abs(vec[0]) / max(abs(vec[1]), 1e-9)),
            profile=bool(abs(score) >= cfg.facing_threshold),
            facing_mismatch_s=t_s - self._mismatch_since if self._mismatch_since else 0.0,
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
        upright = m.tilt <= self.cfg.upright_tolerance
        if calibrated:
            # Rumpflänge/Standhöhe nur im ruhigen, aufrechten Stand langsam nachführen –
            # sonst würde z. B. Ducken „wegnormalisiert“.
            near = abs(m.torso_len / self._scale.value - 1.0) < self.cfg.upright_tolerance
            calm = np.isfinite(speed) and speed < self.cfg.calm_velocity
            if upright and calm and near:
                self._scale.update(m.torso_len, m.t_s)
                self._hip_y0.update(m.hip_y, m.t_s)
            scale, hip_y0 = self._scale.value, self._hip_y0.value
        else:
            scale, hip_y0 = m.torso_len, m.hip_y
        joints = normalize_joints(lm_img, image_size, scale, self.joints, m.facing)
        smooth = self._display_filter(np.asarray(lm_img[:, :2], np.float64), m.t_s)
        return {
            "valid": True,
            "calibrated": calibrated,
            "ts_ns": m.ts_ns,
            "frame_idx": int(frame_idx),
            "facing": m.facing,
            "facing_score": m.facing_score,
            "facing_mismatch": m.facing_mismatch_s >= 1.0,
            "joints_norm": joints.astype(np.float32),
            "vis": np.asarray(lm_img[list(self.joints), VIS], np.float32),
            "root_vel": (np.nan_to_num(m.hip_vel) / scale).astype(np.float32),
            "root_height": float(root_height(lm_img, scale, hip_y0)),
            "head_offset": m.head_dx / scale,
            "ankle_lift": float(ankle_lift(lm_img, scale)),
            "torso_len": m.torso_len,
            "torso_len_px": m.torso_len * float(image_size[1]),
            "scale": float(scale),
            "upright": upright,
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
            "facing": m.facing,
            "facing_score": nan,
            "facing_mismatch": False,
            "joints_norm": np.full((n, 2), np.nan, np.float32),
            "vis": np.zeros(n, np.float32),
            "root_vel": np.zeros(2, np.float32),
            "root_height": nan,
            "head_offset": nan,
            "ankle_lift": nan,
            "torso_len": nan,
            "torso_len_px": nan,
            "scale": self.scale if self.scale is not None else nan,
            "upright": False,
            "lm_smooth": None,
        }
