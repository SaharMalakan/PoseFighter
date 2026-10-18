"""Automatische Onset/Offset-Schätzung über die Bewegungsenergie der klassenrelevanten Gelenke.

1. Energie = Geschwindigkeit der relevanten Gelenke in Rumpflängen/s (Gelenke hüftzentriert,
   damit Körperbewegung nicht als Armbewegung zählt); ``root`` = Hüftgeschwindigkeit,
   ``head`` = Änderungsrate des Kopfversatzes. Geglättet über ``smooth_frames``.
2. Schwelle = Median + ``k_mad`` · MAD aus dem Pre-Roll vor dem Cue (mind. ``min_threshold``).
3. Onset = erster Frame ab ``cue − search_before_cue_s``, ab dem die Energie mindestens
   ``min_active_frames`` Frames über der Schwelle liegt.
4. Offset = Ende des aktiven Abschnitts mit dem Energiemaximum; Lücken kürzer als
   ``merge_gap_s`` (je Klasse) werden überbrückt – z. B. „runter, halten, hoch“ beim Ducken.
5. Im Sequenz-Modus pro Cue (Fenster bis zum nächsten Cue, Baseline aus der Ruhe davor).
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from posefighter.core.clip_io import Clip
from posefighter.core.normalization import (
    aspect_xy,
    head_offset,
    normalize_joints,
    root_velocity,
    torso_length,
)

DEFAULT_JOINTS: list[int | str] = [13, 14, 15, 16, 25, 26, 27, 28]  # unbekannte Labels
RELEVANT_JOINTS: dict[str, list[int | str]] = {  # wie config.yml (Vorgabe)
    "punch": [13, 14, 15, 16],
    "block": [13, 14, 15, 16],
    "special": [15, 16],
    "kick": [25, 26, 27, 28, 31, 32],
    "jump": ["root"],
    "crouch": ["root"],
    "lean": ["head"],
    "idle": ["root"],
}


@dataclass
class SegmentationConfig:
    """Abschnitt ``segmentation`` in config.yml."""

    relevant_joints: dict[str, list[int | str]] = field(
        default_factory=lambda: dict(RELEVANT_JOINTS)
    )
    smooth_frames: int = 3
    k_mad: float = 4.0
    min_threshold: float = 0.2
    min_active_frames: int = 3
    search_before_cue_s: float = 0.3
    merge_gap_s: dict[str, float] = field(default_factory=lambda: {"default": 0.5})
    baseline_window_s: float = 1.0  # Sequenz: Ruhe vor dem Cue als Baseline
    reference: str = "hip"  # für "head"
    mirror: bool = True

    @classmethod
    def from_config(cls, cfg: dict[str, Any] | None) -> SegmentationConfig:
        cfg = cfg or {}
        seg = dict(cfg.get("segmentation") or {})
        merge = seg.get("merge_gap_s", {"default": 0.5})
        if not isinstance(merge, dict):
            merge = {"default": float(merge)}
        return cls(
            relevant_joints={**RELEVANT_JOINTS, **(seg.get("relevant_joints") or {})},
            smooth_frames=int(seg.get("smooth_frames", 3)),
            k_mad=float(seg.get("k_mad", 4.0)),
            min_threshold=float(seg.get("min_threshold", 0.2)),
            min_active_frames=int(seg.get("min_active_frames", 3)),
            search_before_cue_s=float(seg.get("search_before_cue_s", 0.3)),
            merge_gap_s={k: float(v) for k, v in merge.items()},
            baseline_window_s=float(seg.get("baseline_window_s", 1.0)),
            reference=str((cfg.get("locomotion") or {}).get("reference", "hip")),
            mirror=bool((cfg.get("camera") or {}).get("mirror", True)),
        )

    def joints_for(self, label: str) -> list[int | str]:
        return list(self.relevant_joints.get(label) or DEFAULT_JOINTS)

    def merge_gap(self, label: str) -> float:
        return float(self.merge_gap_s.get(label, self.merge_gap_s.get("default", 0.5)))


@dataclass
class Segment:
    """Geschätzter aktiver Abschnitt (Frame-Indizes im Clip, inklusive)."""

    onset: int
    offset: int
    peak: int
    threshold: float


def _smooth(x: np.ndarray, n: int) -> np.ndarray:
    if n <= 1 or len(x) < n:
        return x
    kernel = np.ones(n) / n
    pad = np.pad(x, (n // 2, n - 1 - n // 2), mode="edge")
    return np.convolve(pad, kernel, mode="valid")


def _speed(pos: np.ndarray, t_s: np.ndarray) -> np.ndarray:
    """Betrag der Geschwindigkeit ``[T, ...]`` (Rückwärtsdifferenz, erster Frame = 0)."""
    v = np.zeros(pos.shape[:-1])
    if len(pos) > 1:
        dt = np.diff(t_s).reshape((-1,) + (1,) * (pos.ndim - 2))
        with np.errstate(invalid="ignore", divide="ignore"):
            v[1:] = np.linalg.norm(np.diff(pos, axis=0), axis=-1) / np.where(dt > 0, dt, np.nan)
    return v


def clip_scale(clip: Clip) -> float:
    """Rumpflänge L0: aus der Kalibrierung (Metadaten), sonst Median über den Clip."""
    cal = clip.meta.get("calibration") or {}
    if cal.get("torso_len"):
        return float(cal["torso_len"])
    size = clip.meta.get("image_size") or [16, 9]
    torso = torso_length(aspect_xy(clip.lm_img, size))
    return float(np.nanmedian(torso)) if np.isfinite(torso).any() else 1.0


def motion_energy(
    lm_img: np.ndarray,
    t_ms: np.ndarray,
    image_size: tuple[int, int] | list[int],
    joints: list[int | str],
    scale: float,
    smooth_frames: int = 3,
    reference: str = "hip",
    mirror: bool = True,
) -> np.ndarray:
    """Energie ``[T]`` in Rumpflängen/s (NaN-sicher; ungültige Frames ergeben 0)."""
    t_s = np.asarray(t_ms, np.float64) / 1000.0
    lm = np.asarray(lm_img, np.float64)
    parts: list[np.ndarray] = []
    idx = [j for j in joints if isinstance(j, int | np.integer)]
    with warnings.catch_warnings():  # ganz ungültige Frames: „Mean of empty slice“ → NaN → 0
        warnings.simplefilter("ignore", RuntimeWarning)
        if idx:
            pos = normalize_joints(lm, image_size, scale, joints=[int(j) for j in idx])
            parts.append(np.nanmean(_speed(pos, t_s), axis=1))
        if "root" in joints:
            parts.append(np.linalg.norm(root_velocity(lm, t_s, image_size, scale), axis=-1))
        if "head" in joints:
            off = head_offset(lm, image_size, scale, reference, mirror)[:, None]
            parts.append(_speed(off, t_s))
        if not parts:
            return np.zeros(len(lm))
        energy = np.nanmean(np.stack(parts), axis=0)
    return _smooth(np.nan_to_num(energy, nan=0.0, posinf=0.0), smooth_frames)


def threshold(energy: np.ndarray, baseline: slice, k_mad: float, min_threshold: float) -> float:
    """Median + k · MAD der Baseline-Frames, mindestens ``min_threshold``."""
    base = energy[baseline]
    if len(base) < 3:
        return float(min_threshold)
    med = float(np.median(base))
    mad = float(np.median(np.abs(base - med)))
    return max(med + k_mad * mad, float(min_threshold))


def segment(
    energy: np.ndarray,
    t_ms: np.ndarray,
    cue_frame: int,
    cfg: SegmentationConfig,
    label: str = "",
    start: int = 0,
    end: int | None = None,
    baseline: slice | None = None,
) -> Segment | None:
    """Onset/Offset im Fenster ``[start, end)`` relativ zu ``cue_frame``."""
    end = len(energy) if end is None else min(end, len(energy))
    t = np.asarray(t_ms, np.float64)
    if end - start < cfg.min_active_frames or cue_frame < 0:
        return None
    if baseline is None:
        cut = int(np.searchsorted(t, t[cue_frame] - 1000 * cfg.search_before_cue_s))
        baseline = slice(start, max(start + 3, min(cut, cue_frame)))
    thr = threshold(energy, baseline, cfg.k_mad, cfg.min_threshold)
    active = energy > thr
    search = max(start, int(np.searchsorted(t, t[cue_frame] - 1000 * cfg.search_before_cue_s)))
    k = cfg.min_active_frames
    onset = next((i for i in range(search, end - k + 1) if active[i : i + k].all()), None)
    if onset is None:
        return None
    peak = onset + int(np.argmax(energy[onset:end]))
    # aktive Abschnitte mit Lücken < merge_gap zusammenfassen; den mit dem Maximum wählen
    gap_ms = cfg.merge_gap(label) * 1000.0
    runs: list[list[int]] = []
    for i in range(onset, end):
        if not active[i]:
            continue
        if runs and t[i] - t[runs[-1][1]] <= gap_ms:
            runs[-1][1] = i
        else:
            runs.append([i, i])
    run = next((r for r in runs if r[0] <= peak <= r[1]), runs[0])
    return Segment(onset=int(onset), offset=int(max(run[1], onset)), peak=int(peak), threshold=thr)


@dataclass
class CueWindow:
    """Abschnitt eines Clips, der einzeln reviewt wird (Clip-Modus: ganzer Clip)."""

    cue_index: int  # -1 im Clip-Modus
    label: str
    variant: str | None
    cue_frame: int
    start: int
    end: int


def cue_windows(clip: Clip) -> list[CueWindow]:
    """Review-Einheiten: ein Fenster pro Clip bzw. pro Cue einer Sequenz."""
    meta, n = clip.meta, len(clip)
    if meta.get("mode") == "sequence":
        cues = meta.get("cues") or []
        out = []
        for i, cue in enumerate(cues):
            nxt = cues[i + 1]["frame_idx"] if i + 1 < len(cues) else n
            out.append(
                CueWindow(
                    i,
                    cue["label"],
                    cue.get("variant"),
                    int(cue["frame_idx"]),
                    int(cue["frame_idx"]),
                    int(nxt),
                )
            )
        return out
    cue = int(meta.get("cue_frame", -1) if meta.get("cue_frame") is not None else -1)
    return [CueWindow(-1, meta.get("label", ""), meta.get("variant"), cue, 0, n)]


def segment_window(
    clip: Clip, win: CueWindow, cfg: SegmentationConfig
) -> tuple[np.ndarray, Segment | None]:
    """Energie über den ganzen Clip und Segment für ein Fenster (Idle/Frei: kein Segment)."""
    size = clip.meta.get("image_size") or [1280, 720]
    energy = motion_energy(
        clip.lm_img,
        clip.t_ms,
        size,
        cfg.joints_for(win.label),
        clip_scale(clip),
        cfg.smooth_frames,
        cfg.reference,
        cfg.mirror,
    )
    if win.label == "idle" or clip.meta.get("mode") == "free" or win.cue_frame < 0:
        return energy, None
    if clip.meta.get("mode") == "sequence":
        t = clip.t_ms
        t_cue = t[win.cue_frame]
        before = 1000 * cfg.search_before_cue_s
        lo = int(np.searchsorted(t, t_cue - 1000 * cfg.baseline_window_s - before))
        hi = int(np.searchsorted(t, t_cue - before))
        base = slice(lo, max(hi, lo + 3))
        # Suche beginnt search_before_cue_s vor dem Cue (Antizipation), endet beim nächsten Cue
        seg = segment(energy, t, win.cue_frame, cfg, win.label, hi, win.end, base)
        return energy, seg
    return energy, segment(energy, clip.t_ms, win.cue_frame, cfg, win.label, win.start, win.end)
