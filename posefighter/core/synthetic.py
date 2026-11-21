"""Synthetische Posen und Bewegungsabläufe – für Tests und Replay-Demos ohne Kamera.

Ein einfaches Körpermodell im Körperframe (vor, links, oben; relativ zur Hüftmitte, in
Bildhöhen) wird mit einem Drehwinkel ins **ungespiegelte** Kamerabild projiziert (16:9,
Koordinaten wie MediaPipe):

- ``yaw_deg = 0``: Profil, Blick nach rechts (+x) – Standardansicht mit seitlicher Kamera
- ``yaw_deg = 180``: Profil, Blick nach links
- ``yaw_deg = 90``: frontal, Gesicht zur Kamera

Die Bewegungen sind grob, aber in den Größen realistisch, die Laufsteuerung, Gating und
Segmentierung betreffen (Kopfversatz, Knöchelhub, vertikale Hüftgeschwindigkeit).
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from posefighter.core import landmarks as L
from posefighter.core.clip_io import (
    Clip,
    check_quality,
    clip_path,
    make_clip_id,
    quality,
    save_clip,
)

ASPECT = 16 / 9
HIP = (0.5, 0.56)  # Hüftmitte im Bild (normiert)
TORSO_LEN = 0.28  # Rumpflänge in Bildhöhen (Schultern 0,28 über der Hüfte)
HEAD_HEIGHT, SHOULDER_HEIGHT = 0.38, 0.28

# Standpose im Körperframe: (vor, links, oben) relativ zur Hüftmitte, in Bildhöhen
_STAND: dict[int, tuple[float, float, float]] = {
    L.NOSE: (0.055, 0.0, 0.38),
    1: (0.045, 0.012, 0.392),  # Augen (innen, Mitte, außen)
    2: (0.042, 0.020, 0.392),
    3: (0.038, 0.028, 0.390),
    4: (0.045, -0.012, 0.392),
    5: (0.042, -0.020, 0.392),
    6: (0.038, -0.028, 0.390),
    L.LEFT_EAR: (0.0, 0.036, 0.38),
    L.RIGHT_EAR: (0.0, -0.036, 0.38),
    9: (0.045, 0.012, 0.36),  # Mund
    10: (0.045, -0.012, 0.36),
    L.LEFT_SHOULDER: (0.0, 0.11, 0.28),  # Schulterbreite frontal 0,79 Rumpflängen (echt 0,7–0,9)
    L.RIGHT_SHOULDER: (0.0, -0.11, 0.28),
    L.LEFT_ELBOW: (0.0, 0.13, 0.16),
    L.RIGHT_ELBOW: (0.0, -0.13, 0.16),
    L.LEFT_WRIST: (0.02, 0.14, 0.06),
    L.RIGHT_WRIST: (0.02, -0.14, 0.06),
    17: (0.025, 0.145, 0.04),  # Hand: kleiner Finger, Zeigefinger, Daumen
    18: (0.025, -0.145, 0.04),
    19: (0.03, 0.143, 0.035),
    20: (0.03, -0.143, 0.035),
    21: (0.03, 0.135, 0.045),
    22: (0.03, -0.135, 0.045),
    L.LEFT_HIP: (0.0, 0.053, 0.0),
    L.RIGHT_HIP: (0.0, -0.053, 0.0),
    L.LEFT_KNEE: (0.015, 0.059, -0.16),
    L.RIGHT_KNEE: (0.015, -0.059, -0.16),
    L.LEFT_ANKLE: (0.0, 0.062, -0.32),
    L.RIGHT_ANKLE: (0.0, -0.062, -0.32),
    L.LEFT_HEEL: (-0.03, 0.059, -0.34),
    L.RIGHT_HEEL: (-0.03, -0.059, -0.34),
    L.LEFT_FOOT: (0.09, 0.08, -0.35),
    L.RIGHT_FOOT: (0.09, -0.08, -0.35),
}
_BODY = np.array([_STAND[i] for i in range(L.NUM_LANDMARKS)])
FACE = list(range(0, 11))
ARMS = list(range(11, 23))  # Schultern, Ellbogen, Hände


def _lean(body: np.ndarray, amount: float) -> np.ndarray:
    """Oberkörper um die Hüfte kippen: Kopf um ``amount`` Rumpflängen vor (+) bzw. zurück (−),
    Schultern und Arme anteilig zu ihrer Höhe (die Arme hängen an den Schultern)."""
    out = body.copy()
    out[FACE, 0] += amount * TORSO_LEN
    out[ARMS, 0] += amount * TORSO_LEN * SHOULDER_HEIGHT / HEAD_HEIGHT
    return out


def project(
    body: np.ndarray,
    yaw_deg: float = 0.0,
    dx: float = 0.0,
    dy: float = 0.0,
    scale: float = 1.0,
    visibility: float = 0.95,
) -> np.ndarray:
    """``float32[33, 5]`` ungespiegelte Bildkoordinaten aus dem Körperframe ``[33, 3]``.

    ``yaw_deg`` siehe Moduldoku; ``dx``/``dy`` verschieben, ``scale`` skaliert um die Hüftmitte.
    """
    yaw = np.radians(yaw_deg)
    x = body[:, 0] * np.cos(yaw) + body[:, 1] * np.sin(yaw)  # in Bildhöhen
    lm = np.zeros((L.NUM_LANDMARKS, 5), np.float32)
    lm[:, 0] = HIP[0] + dx + scale * x / ASPECT
    lm[:, 1] = HIP[1] + dy - scale * body[:, 2]
    lm[:, 3] = visibility
    lm[:, 4] = visibility
    return lm


def standing_pose(
    dx: float = 0.0,
    dy: float = 0.0,
    scale: float = 1.0,
    visibility: float = 0.95,
    yaw_deg: float = 0.0,
    lean: float = 0.0,
) -> np.ndarray:
    """``float32[33, 5]`` Standpose, standardmäßig im Profil mit Blick nach rechts.

    ``lean``: Kopfversatz in Rumpflängen (+ vorgelehnt, − zurückgelehnt).
    """
    return project(_lean(_BODY, lean), yaw_deg, dx, dy, scale, visibility)


def _bump(u: float) -> float:
    """Glatte Rampe 0 → 1 → 0 über u ∈ [0, 1] mit Plateau (Anstieg/Abfall je 25 %)."""
    if u <= 0 or u >= 1:
        return 0.0
    if u < 0.25:
        return 0.5 - 0.5 * np.cos(np.pi * u / 0.25)
    if u > 0.75:
        return 0.5 - 0.5 * np.cos(np.pi * (1 - u) / 0.25)
    return 1.0


@dataclass
class Segment:
    """Abschnitt eines synthetischen Ablaufs."""

    kind: str  # stand | lean | punch | jump | kick | turn | absent
    duration_s: float
    direction: int = 1  # lean: +1 vor, −1 zurück
    amount: float = 0.5  # lean: Kopfversatz in Rumpflängen
    side: str = ""  # punch: Hand (Standard rechts), kick: Bein (Standard links)


def n_frames(duration_s: float, fps: float) -> int:
    """Frames eines Segments (wie in :func:`frames`)."""
    return max(1, round(duration_s * fps))


def frames(
    segments: list[Segment],
    fps: float = 30.0,
    noise: float = 0.0015,
    seed: int = 0,
    yaw_deg: float = 0.0,
    scale: float = 1.0,
    dx: float = 0.0,
) -> Iterator[tuple[str, np.ndarray | None]]:
    """Erzeugt ``(art, lm_img)`` pro Frame; bei Abwesenheit ist ``lm_img`` ``None``.

    ``turn`` dreht die Person um 180° (über frontal) – danach schaut sie in die Gegenrichtung.
    ``scale``/``dx``: Körpergröße bzw. Abstand zur Kamera und Position im Bild.
    """
    rng = np.random.default_rng(seed)
    for seg in segments:
        n = n_frames(seg.duration_s, fps)
        for i in range(n):
            u = (i + 0.5) / n
            if seg.kind == "absent":
                yield seg.kind, None
                continue
            body, yaw = _BODY.copy(), yaw_deg
            if seg.kind == "lean":
                body = _lean(body, seg.direction * seg.amount * _bump(u))
            elif seg.kind == "punch":  # Hand schnell nach vorne auf Schulterhöhe
                k = _bump(u)
                hand, elbow = (
                    ([L.LEFT_WRIST, 17, 19, 21], L.LEFT_ELBOW)
                    if seg.side == "left"
                    else ([L.RIGHT_WRIST, 18, 20, 22], L.RIGHT_ELBOW)
                )
                body[hand] += (0.20 * k, 0.0, 0.21 * k)
                body[elbow] += (0.10 * k, 0.0, 0.11 * k)
            elif seg.kind == "jump":  # Parabel nach oben
                body[:, 2] += 0.10 * 4 * u * (1 - u)
            elif seg.kind == "kick":  # Bein nach vorne oben, Oberkörper kippt zurück
                k = _bump(u)
                knee, foot = (
                    (L.RIGHT_KNEE, [L.RIGHT_ANKLE, L.RIGHT_HEEL, L.RIGHT_FOOT])
                    if seg.side == "right"
                    else (L.LEFT_KNEE, [L.LEFT_ANKLE, L.LEFT_HEEL, L.LEFT_FOOT])
                )
                body[knee] += (0.12 * k, 0.0, 0.12 * k)
                body[foot] += (0.25 * k, 0.0, 0.22 * k)
                body = _lean(body, -0.45 * k)
            elif seg.kind == "turn":
                yaw += 180.0 * (0.5 - 0.5 * np.cos(np.pi * u))
            lm = project(body, yaw, dx, 0.0, scale)
            lm[:, :2] += rng.normal(0.0, noise, (L.NUM_LANDMARKS, 2)).astype(np.float32)
            yield seg.kind, lm
        if seg.kind == "turn":
            yaw_deg += 180.0


DEMO_SEGMENTS: list[Segment] = [
    Segment("stand", 3.0),  # Kalibrierung
    Segment("lean", 0.25, direction=+1),  # kurz vor → Klick
    Segment("stand", 1.0),
    Segment("lean", 1.6, direction=-1),  # lang zurück → Halten
    Segment("stand", 1.0),
    Segment("punch", 0.5),
    Segment("stand", 1.0),
    Segment("jump", 0.6),
    Segment("stand", 1.0),
    Segment("kick", 0.8),
    Segment("stand", 1.0),
    Segment("turn", 1.0),  # Seitenwechsel im Spiel → Person dreht sich mit um
    Segment("stand", 1.0),
    Segment("lean", 0.25, direction=+1),  # kurz vor – jetzt in die andere Bildrichtung
    Segment("stand", 1.0),
    Segment("absent", 4.0),  # Besucherwechsel → Neukalibrierung
    Segment("stand", 3.0),
    Segment("lean", 0.25, direction=-1),  # kurz zurück
    Segment("stand", 1.0),
]


# ------------------------------------------------------------------------------------------
# Synthetischer Datensatz (wie vom DataCollector gespeichert) – Teil 2 ohne echte Aufnahmen
# ------------------------------------------------------------------------------------------

# Klassen, die die Synthetik kann (crouch, block, special nicht): Wiederholungen, Varianten,
# Clipdauer wie protocols/basis.yml
SYNTH_BASIS: dict[str, tuple[int, list[str | None], float]] = {
    "punch": (16, ["left", "right"], 2.5),
    "kick": (16, ["left", "right"], 3.0),
    "jump": (10, [None], 3.0),
    "lean": (16, ["forward_tap", "back_tap", "forward_hold", "back_hold"], 3.5),
    "idle": (8, [None], 4.0),
}
# Personen unterscheiden sich in Blickrichtung, Größe, Position, Bildrate, Tempo, Rauschen
# und wie weit sie sich lehnen; S01 und S02 nehmen zusätzlich eine Sequenz auf.
SYNTH_PEOPLE: list[dict] = [
    {"participant": "S01", "yaw": 0.0, "scale": 1.0, "dx": 0.0, "fps": 30.0, "tempo": 1.0,
     "noise": 0.0015, "lean": 0.5, "sequence": True},
    {"participant": "S02", "yaw": 180.0, "scale": 0.85, "dx": 0.08, "fps": 16.7, "tempo": 0.85,
     "noise": 0.0025, "lean": 0.42, "sequence": True},
    {"participant": "S03", "yaw": 0.0, "scale": 1.12, "dx": -0.06, "fps": 25.0, "tempo": 1.2,
     "noise": 0.002, "lean": 0.6, "sequence": False},
]  # fmt: skip
SYNTH_SIZE = [1280, 720]


def _calm(duration_s: float, rng: np.random.Generator) -> list[Segment]:
    """Locker stehen und leicht wippen (kleiner Kopfversatz, unter der Lehnen-Schwelle)."""
    segs: list[Segment] = []
    left = duration_s
    while left > 0.05:
        if segs and segs[-1].kind == "stand" and rng.random() < 0.5:
            dur = min(left, rng.uniform(0.6, 1.2))
            amount = rng.uniform(0.04, 0.12)
            segs.append(Segment("lean", dur, direction=int(rng.choice([-1, 1])), amount=amount))
        else:
            segs.append(Segment("stand", min(left, rng.uniform(0.5, 1.5))))
        left -= segs[-1].duration_s
    return segs


def _action(label: str, variant: str | None, person: dict, rng: np.random.Generator) -> Segment:
    """Eine Aktion mit personen- und wiederholungsabhängigem Tempo."""
    tempo = person["tempo"] * rng.uniform(0.85, 1.15)
    if label == "lean":
        hold = variant is not None and variant.endswith("hold")
        direction = 1 if variant is not None and variant.startswith("forward") else -1
        amount = person["lean"] * rng.uniform(0.9, 1.1)
        return Segment("lean", (1.8 if hold else 0.5) / tempo, direction=direction, amount=amount)
    duration = {"punch": 0.45, "kick": 0.8, "jump": 0.6}[label]
    return Segment(label, duration / tempo, side=variant or "")


def _clip(segs: list[Segment], person: dict, seed: int, meta: dict) -> Clip:
    """Clip mit Qualitätsprüfung und Kalibrierung wie vom DataCollector."""
    fps = person["fps"]
    lms = [
        lm
        for _, lm in frames(
            segs, fps, person["noise"], seed, person["yaw"], person["scale"], person["dx"]
        )
    ]
    n = len(lms)
    clip = Clip(
        lm_img=np.stack(lms).astype(np.float32),
        lm_world=np.zeros((n, L.NUM_LANDMARKS, 3), np.float32),
        t_ms=np.arange(n) * 1000.0 / fps,
        valid=np.ones(n, bool),
        meta={},
    )
    q = quality(clip)
    ok, reason = check_quality(q)
    clip.meta = {
        **meta,
        "participant": person["participant"],
        "image_size": SYNTH_SIZE,
        "fps_measured": fps,
        "duration_recorded_s": float(clip.t_ms[-1] / 1000.0),
        "quality": q,
        "status": "ok" if ok else "auto_rejected",
        "reject_reason": reason,
        "calibration": {
            "count": 1,
            "torso_len": TORSO_LEN * person["scale"],
            "hip_y": HIP[1],
            "head_baseline": 0.0,
            "facing": 1 if person["yaw"] == 0 else -1,
        },
        "synthetic": True,
    }
    return clip


def make_dataset(raw_dir: Path, seed: int = 0) -> list[Path]:
    """Schreibt synthetische Clips für alle ``SYNTH_PEOPLE`` nach ``raw_dir`` (Layout wie
    ``data/raw``): basis (Einzelclips), frei (60 s, alles idle), sequenz (90 s mit Cues)."""
    rng = np.random.default_rng(seed)
    paths: list[Path] = []

    def write(person: dict, session: str, idx: int, label: str, variant, segs, meta) -> None:
        pid = person["participant"]
        clip_id = make_clip_id(pid, session, idx, label, variant)
        meta = {"clip_id": clip_id, "session_id": session, "label": label, "variant": variant,
                **meta}  # fmt: skip
        path = clip_path(raw_dir, pid, session, clip_id)
        save_clip(path, _clip(segs, person, int(rng.integers(1 << 31)), meta))
        paths.append(path)

    for k, person in enumerate(SYNTH_PEOPLE, start=1):
        # basis: Pre-Roll 1 s, Cue, Reaktion, Aktion, ruhig bis zum Clipende
        session = f"2026110{k}-100000_basis"
        specs = [
            (label, variants[rep % len(variants)], dur)
            for label, (reps, variants, dur) in SYNTH_BASIS.items()
            for rep in range(reps)
        ]
        rng.shuffle(specs)
        for idx, (label, variant, dur) in enumerate(specs):
            pre = 1.0
            if label == "idle":
                segs = _calm(pre + dur, rng)
            else:
                act = _action(label, variant, person, rng)
                react = rng.uniform(0.2, 0.4)
                rest = max(0.5, dur - react - act.duration_s)
                segs = [Segment("stand", pre), Segment("stand", react), act, *_calm(rest, rng)]
            meta = {"mode": "clip", "protocol": "basis", "cue_frame": n_frames(pre, person["fps"])}
            write(person, session, idx, label, variant, segs, meta)

        # frei: ruhig stehen, wippen, umdrehen – alles idle
        segs, t = [], 0.0
        while t < 60.0:
            part = [Segment("turn", 1.0)] if rng.random() < 0.15 else _calm(2.0, rng)
            segs += part
            t += sum(s.duration_s for s in part)
        meta = {"mode": "free", "protocol": "frei", "cue_frame": 0}
        write(person, f"2026110{k}-110000_frei", 0, "idle", None, segs, meta)

        if not person["sequence"]:
            continue
        # sequenz: Cues in zufälligen Abständen, Reaktion 0,2–0,4 s, dazwischen ruhig
        fps = person["fps"]
        segs, cues = [Segment("stand", 3.0)], []
        frame = n_frames(3.0, fps)
        while frame / fps < 90.0:
            label = str(rng.choice(["punch", "kick", "jump", "lean"]))
            variants = SYNTH_BASIS[label][1]
            variant = variants[int(rng.integers(len(variants)))]
            act = _action(label, variant, person, rng)
            react = Segment("stand", rng.uniform(0.2, 0.4))
            gap = max(rng.uniform(1.5, 3.5), react.duration_s + act.duration_s + 0.8)
            part = [react, act, *_calm(gap - react.duration_s - act.duration_s, rng)]
            cues.append({"frame_idx": frame, "t_ms": frame * 1000.0 / fps, "label": label,
                         "variant": variant})  # fmt: skip
            segs += part
            frame += sum(n_frames(s.duration_s, fps) for s in part)
        meta = {"mode": "sequence", "protocol": "sequenz", "cue_frame": -1, "cues": cues}
        write(person, f"2026110{k}-120000_sequenz", 0, "sequence", None, segs, meta)
    return paths
