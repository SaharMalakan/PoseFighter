"""Freihändige Datenaufnahme nach Protokoll – framework-frei (das SignalHub-Modul ist dünn).

Die aufgenommene Person steht 2–3 m vom Laptop entfernt und drückt keine Tasten: Der Ablauf
läuft nach Protokoll mit großen Cues und Piepton. Zustände::

    CALIBRATE → WAIT_READY → COUNTDOWN → RECORD → (Speichern) → PAUSE → COUNTDOWN …
                                                              → BREAK (alle break_every Clips)
                                                              → DONE

Verlässt die Person das Bild, pausiert der Ablauf; ein laufender Clip wird verworfen und neu
eingereiht. Mit ``gesture`` ist **Hand über den Kopf (1 s halten)** Start/Stopp: Nach der
Kalibrierung wartet der Ablauf in HOLD auf die Geste; die Geste in einem anderen Zustand stoppt
(→ HOLD). Ein laufender Einzelclip wird dabei verworfen; in Sequenz/frei zählt die Geste während
der Aufnahme nicht (dort gehören z. B. Strecken und Winken dazu).
Jeder Clip wird sofort beim Speichern geschrieben (Esc verliert keine Daten).
Alle Zeiten kommen aus den Capture-Zeitstempeln der Posen.
"""

from __future__ import annotations

import csv
import json
import logging
import sys
import threading
from collections import Counter, deque
from dataclasses import dataclass, fields
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

from posefighter.core.clip_io import (
    Clip,
    check_quality,
    clip_path,
    make_clip_id,
    make_session_id,
    provenance,
    quality,
    save_clip,
)
from posefighter.core.landmarks import (
    LEFT_WRIST,
    NOSE,
    RIGHT_WRIST,
    VIS,
    hip_mid,
    shoulder_mid,
)
from posefighter.core.protocol import (
    ClipSpec,
    Protocol,
    build_cues,
    build_plan,
    build_prompts,
)
from posefighter.paths import resolve_path

log = logging.getLogger(__name__)

CALIBRATE, WAIT_READY, COUNTDOWN, RECORD, PAUSE, BREAK, DONE, HOLD, ROUND_BREAK = (
    "calibrate",
    "wait_ready",
    "countdown",
    "record",
    "pause",
    "break",
    "done",
    "hold",
    "round_break",
)
CLIP_MODE_NAMES = {"clips": "clip", "sequence": "sequence", "free": "free"}


@dataclass
class CollectorConfig:
    """Abschnitt ``collect`` in config.yml."""

    participant: str = "P00"
    protocol: str = "protocols/basis.yml"
    out_dir: str = "data/raw"
    notes: str = ""
    beep: bool = True
    reps_override: int | None = None
    ready_s: float = 1.0
    done_hold_s: float = 5.0
    leave_after_s: float = 0.5  # so lange „keine Person“ = hat das Bild verlassen
    go_show_s: float = 0.8  # „LOS!“ so lange groß zeigen
    min_valid_ratio: float = 0.9
    min_key_visibility: float = 0.5
    max_gap_ms: float = 200.0
    max_retries: int = 2
    break_resume_min_s: float = 5.0  # Pause frühestens nach so vielen Sekunden vorzeitig beenden
    participants_file: str = "data/participants.csv"
    rounds: int = 1  # so viele Runden am Stück, jede Runde = neue Session
    round_break_s: float = 60.0  # Pause zwischen den Runden
    gesture: bool = False  # Hand über den Kopf = Start/Stopp (config.yml: an)
    gesture_hold_s: float = 1.0  # so lange halten
    gesture_margin: float = 0.4  # Handgelenk so viele Rumpflängen über der Nase

    @classmethod
    def from_dict(cls, d: dict[str, Any] | None) -> CollectorConfig:
        known = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in (d or {}).items() if k in known and v is not None})


class Beeper:
    """Piepton in eigenem Thread (``winsound.Beep`` blockiert), nur unter Windows."""

    def __init__(self, enabled: bool) -> None:
        self.enabled = bool(enabled) and sys.platform == "win32"

    def beep(self, freq: int = 1000, ms: int = 150, times: int = 1) -> None:
        if self.enabled:
            threading.Thread(target=self._run, args=(freq, ms, times), daemon=True).start()

    @staticmethod
    def _run(freq: int, ms: int, times: int) -> None:
        import winsound

        for _ in range(times):
            winsound.Beep(int(freq), int(ms))


def hand_raised(lm_img: np.ndarray, margin: float = 0.4, min_visibility: float = 0.5) -> int:
    """Zahl der erhobenen Hände (0–2): Ein Handgelenk muss sichtbar mindestens ``margin``
    Rumpflängen über der Nase liegen. Dann zählt das andere schon, wenn es über der Nase ist,
    auch verdeckt: Von der Seite gilt die hintere Hand für MediaPipe fast immer als unsichtbar
    und wird schräg zu tief geschätzt.

    Block (Unterarme vor dem Gesicht) und Schlag (Schulterhöhe) bleiben deutlich darunter."""
    lm = np.asarray(lm_img, np.float64)
    torso = abs(shoulder_mid(lm)[1] - hip_mid(lm)[1])
    if not np.isfinite(torso) or torso <= 0:
        return 0
    wrists = lm[[LEFT_WRIST, RIGHT_WRIST]]
    height = (lm[NOSE, 1] - wrists[:, 1]) / torso
    if not ((height >= margin) & (wrists[:, VIS] >= min_visibility)).any():
        return 0
    return int((height > 0).sum())


def ensure_participant(path: Path, participant: str) -> bool:
    """Legt die pseudonyme ID in ``participants.csv`` an (``True``, wenn neu)."""
    header = ["id", "handedness", "height_cm", "notes"]
    if path.exists():
        with path.open(newline="", encoding="utf-8") as f:
            if any(row.get("id") == participant for row in csv.DictReader(f)):
                return False
    new_file = not path.exists()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if new_file:
            writer.writerow(header)
        writer.writerow([participant, "", "", ""])
    return True


class Collector:
    """Zustandsautomat der Aufnahme. :meth:`update` einmal pro neuer Pose aufrufen."""

    def __init__(
        self,
        cfg: CollectorConfig,
        labels: list[str],
        display: dict[str, Any] | None = None,
        context: dict[str, Any] | None = None,
    ) -> None:
        self.cfg = cfg
        self.display = display or {}
        self.context = dict(context or {})  # camera, pose_model, num_poses, mirrored, config
        self.protocol = Protocol.load(cfg.protocol)
        self.protocol.validate(labels)
        self.mode = self.protocol.mode
        self.out_dir = resolve_path(cfg.out_dir)
        self.beeper = Beeper(cfg.beep)
        self.round = 1
        self._base_seed = self.protocol.get("seed", 0)
        self.calibration: dict[str, Any] | None = None
        self.finished = False
        self.state = CALIBRATE
        self._t = 0.0
        self._t_state = 0.0
        self._ok_since: float | None = None
        self._none_since: float | None = None
        self._message = ("", True)
        self._last_tick = -1
        self._hips: deque[tuple[float, float, float]] = deque()
        self._hand_since: float | None = None  # Hand seit wann oben (Geste)
        self._hand_latched = False  # Geste ausgelöst, erst nach dem Senken wieder scharf
        self._new_session()
        if ensure_participant(resolve_path(cfg.participants_file), cfg.participant):
            log.info(
                "Neue Person %s in participants.csv angelegt – Händigkeit/Größe ergänzen",
                cfg.participant,
            )

    def _new_session(self) -> None:
        """Neue Session (Runde): eigene session_id/Ordner, Plan (je Runde neu gemischt), Zähler."""
        if self.round > 1 and self._base_seed is not None:
            self.protocol.raw["seed"] = int(self._base_seed) + self.round - 1
        self.session_id = make_session_id(self.protocol.name)
        if (self.out_dir / self.cfg.participant / self.session_id).exists():
            self.session_id += f"-{self.round}"  # gleiche Sekunde: nie in eine alte Session
        self.session_dir = self.out_dir / self.cfg.participant / self.session_id
        self.started_at = datetime.now().isoformat(timespec="seconds")
        cfg = self.cfg
        if self.mode == "clips":
            self.queue: list[ClipSpec] = build_plan(self.protocol, cfg.reps_override)
        else:
            label = "sequence" if self.mode == "sequence" else self.protocol.get("label", "idle")
            self.queue = [
                ClipSpec(
                    0,
                    label,
                    None,
                    1,
                    0.0,
                    float(self.protocol.get("duration_s", 60)),
                    str(self.protocol.get("instruction", "")),
                )
            ]
        self.cues = build_cues(self.protocol) if self.mode == "sequence" else []
        self.prompts = build_prompts(self.protocol) if self.mode == "free" else []
        self.total = len(self.queue)
        self.label_total = Counter(spec.label for spec in self.queue)  # Zähler pro Klasse
        self.label_done: Counter[str] = Counter()
        self.finished_items = 0
        self.saved: list[dict[str, Any]] = []
        self.counts = {"ok": 0, "auto_rejected": 0, "discarded": 0}
        self.calibrations: list[dict[str, Any]] = []
        self._file_idx = 0
        self._since_break = 0
        self._reset_buffers()
        log.info(
            "Session %s (Runde %d/%d): %d Einträge, Modus %s",
            self.session_id, self.round, self.cfg.rounds, self.total, self.mode,
        )  # fmt: skip

    # ------------------------------------------------------------------ Hauptschleife

    def update(
        self,
        t_s: float,
        pose: dict[str, Any] | None,
        pose_status: str | None,
        calibration: dict[str, Any] | None,
        locomotion: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Ein neuer Frame (Capture-Zeit ``t_s``). Gibt das Statussignal fürs Overlay zurück."""
        self._t = t_s
        status = pose_status or "none"
        if status == "none":
            self._none_since = self._none_since if self._none_since is not None else t_s
        else:
            self._none_since = None
        left = self._none_since is not None and t_s - self._none_since >= self.cfg.leave_after_s
        if calibration and calibration.get("result"):
            if calibration.get("count") != (self.calibration or {}).get("count"):
                self.calibrations.append({"count": calibration["count"], **calibration["result"]})
            self.calibration = {"count": calibration["count"], **calibration["result"]}
        cal_done = bool(calibration) and calibration.get("state") == "done"
        if pose is not None and pose.get("valid"):
            hip = hip_mid(np.asarray(pose["lm_img"]))
            self._hips.append((t_s, float(hip[0]), float(hip[1])))
            while self._hips and t_s - self._hips[0][0] > 2.0:
                self._hips.popleft()

        if self._gesture(t_s, pose):
            self._on_gesture()
        handler = getattr(self, f"_on_{self.state}")
        handler(t_s, pose, status, cal_done, left, locomotion or {})
        return self.status()

    def _gesture(self, t: float, pose: dict[str, Any] | None) -> bool:
        """``True`` genau einmal, wenn die Hand ``gesture_hold_s`` über dem Kopf ist."""
        if not self.cfg.gesture:
            return False
        up = (
            pose is not None
            and bool(pose.get("valid"))
            and hand_raised(pose["lm_img"], self.cfg.gesture_margin) > 0
        )
        if not up:
            self._hand_since, self._hand_latched = None, False
            return False
        if self._hand_latched:
            return False
        self._hand_since = self._hand_since if self._hand_since is not None else t
        if t - self._hand_since >= self.cfg.gesture_hold_s:
            self._hand_latched = True
            return True
        return False

    def _on_gesture(self) -> None:
        """Start (aus HOLD) bzw. Stopp (→ HOLD)."""
        if self.state == HOLD:
            self.beeper.beep(1000, 100, times=2)
            self._message = ("Start ✓", True)
            self._enter(WAIT_READY)
            return
        if self.state in (CALIBRATE, DONE) or (self.state == RECORD and self.mode != "clips"):
            return
        if self.state == RECORD:
            self.counts["discarded"] += 1
            log.info("Clip verworfen (Stopp-Geste): %s", self.current.label)
            self._reset_buffers()
        self.beeper.beep(400, 300)
        self._message = ("Gestoppt", False)
        self._enter(HOLD)

    def _enter(self, state: str) -> None:
        self.state = state
        self._t_state = self._t
        self._ok_since = None
        self._last_tick = -1

    # ------------------------------------------------------------------ Zustände

    def _on_calibrate(self, t, pose, status, cal_done, left, loco) -> None:
        if cal_done:
            self._enter(HOLD if self.cfg.gesture else WAIT_READY)

    def _on_hold(self, t, pose, status, cal_done, left, loco) -> None:
        pass  # wartet auf die Start-Geste (siehe _on_gesture)

    def _on_wait_ready(self, t, pose, status, cal_done, left, loco) -> None:
        if not cal_done:
            self._enter(CALIBRATE)
            return
        if status != "ok":
            self._ok_since = None
            return
        self._ok_since = self._ok_since if self._ok_since is not None else t
        if t - self._ok_since >= self.cfg.ready_s:
            self._message = ("", True)
            self._enter(COUNTDOWN)

    def _on_countdown(self, t, pose, status, cal_done, left, loco) -> None:
        if left:
            self._message = ("Pausiert – bitte zurück ins Bild", False)
            self._enter(WAIT_READY)
            return
        duration = float(self.protocol.get("countdown_s", 2.0))
        remaining = duration - (t - self._t_state)  # Zeit bis „LOS!“
        tick = int(np.ceil(remaining))
        if tick != self._last_tick and tick > 0:
            self._last_tick = tick
            self.beeper.beep(600, 60)
        # Clips: die Aufnahme beginnt unsichtbar schon pre_roll_s vor „LOS!“ (Ruhe vor der
        # Bewegung); im Bild läuft der Countdown weiter, roter Balken + Piep erst bei „LOS!“
        if remaining <= self._pre_roll():
            self._reset_buffers()
            self._enter(RECORD)
            self._append(pose, t, loco)

    def _on_record(self, t, pose, status, cal_done, left, loco) -> None:
        if left and self.mode == "clips":
            self.counts["discarded"] += 1
            self._message = ("Clip verworfen – Person hat das Bild verlassen", False)
            log.info("Clip verworfen (Person weg): %s", self.current.label)
            self._reset_buffers()
            self._enter(WAIT_READY)
            return
        self._append(pose, t, loco)
        elapsed = t - self._t0
        spec = self.current
        if self.mode == "clips" and self._go_frame < 0 and elapsed >= spec.pre_roll_s:
            self._go_frame = len(self._ts) - 1
            self._go_t = t
            self.beeper.beep(1200, 300)  # „LOS!“: deutlich länger/höher als die Countdown-Ticks
        if self.mode == "sequence":
            while self._cue_i < len(self.cues) and self.cues[self._cue_i].t_s <= elapsed:
                cue = self.cues[self._cue_i]
                self._fired.append((len(self._ts) - 1, cue))
                self._cue_i += 1
                self.beeper.beep(1000, 120)
            if left:  # Sequenz: bisherige Daten behalten, als abgelehnt markieren
                self._save(reason_override="Person hat das Bild verlassen")
                return
        if self.mode == "free":
            while (
                self._prompt_i < len(self.prompts) and self.prompts[self._prompt_i].t_s <= elapsed
            ):
                self._fired.append((len(self._ts) - 1, self.prompts[self._prompt_i]))
                self._prompt_i += 1
                self.beeper.beep(800, 80)
        if elapsed >= spec.duration_s:
            self._save()

    def _pre_roll(self) -> float:
        """Unsichtbarer Vorlauf vor „LOS!“ (nur Einzelclips)."""
        return self.current.pre_roll_s if self.mode == "clips" and self.current else 0.0

    def _on_pause(self, t, pose, status, cal_done, left, loco) -> None:
        if t - self._t_state >= float(self.protocol.get("pause_between_s", 1.0)):
            self._enter(COUNTDOWN if status == "ok" else WAIT_READY)

    def _on_break(self, t, pose, status, cal_done, left, loco) -> None:
        elapsed = t - self._t_state
        if elapsed >= float(self.protocol.get("break_s", 30)):
            self._enter(WAIT_READY)
            return
        if elapsed >= self.cfg.break_resume_min_s and status == "ok" and self._calm_center():
            self._enter(WAIT_READY)

    def _on_done(self, t, pose, status, cal_done, left, loco) -> None:
        if t - self._t_state < self.cfg.done_hold_s:
            return
        if self.round < self.cfg.rounds:  # nächste Runde = neue Session, vorher Pause
            self._write_session(final=True)
            self.round += 1
            self._new_session()
            self._message = ("", True)
            self._enter(ROUND_BREAK)
            return
        self.finished = True

    def _on_round_break(self, t, pose, status, cal_done, left, loco) -> None:
        if t - self._t_state >= self.cfg.round_break_s:
            self.beeper.beep(1000, 100, times=2)
            self._enter(WAIT_READY)  # Kalibrierung läuft bei Bedarf neu (WAIT_READY prüft sie)

    # ------------------------------------------------------------------ Aufnahme

    @property
    def current(self) -> ClipSpec | None:
        return self.queue[0] if self.queue else None

    def _reset_buffers(self) -> None:
        self._lm: list[np.ndarray] = []
        self._world: list[np.ndarray] = []
        self._ts: list[int] = []
        self._valid: list[bool] = []
        self._frames: list[int] = []
        self._t0 = 0.0
        self._go_frame = -1
        self._go_t = -1.0
        self._cue_i = 0
        self._prompt_i = 0
        self._fired: list[tuple[int, Any]] = []
        self._taps = 0
        self._hold_s = 0.0
        self._image_size: list[int] | None = None

    def _append(self, pose: dict | None, t: float, loco: dict) -> None:
        if pose is None:
            return
        if not self._ts:
            self._t0 = t
        elif loco.get("new"):
            dt = (int(pose["ts_ns"]) - self._ts[-1]) / 1e9
            if self._go_frame >= 0 or self.mode != "clips":
                if loco.get("event") == "tap":
                    self._taps += 1
                if loco.get("state") == "hold":
                    self._hold_s += dt
        self._lm.append(np.asarray(pose["lm_img"], np.float32))
        self._world.append(np.asarray(pose["lm_world"], np.float32))
        self._ts.append(int(pose["ts_ns"]))
        self._valid.append(bool(pose["valid"]))
        self._frames.append(int(pose.get("frame_idx", -1)))
        self._image_size = list(pose.get("image_size", [0, 0]))

    def _save(self, reason_override: str | None = None) -> None:
        spec = self.current
        ts = np.asarray(self._ts, np.int64)
        t_ms = (ts - ts[0]) / 1e6 if len(ts) else np.zeros(0)
        clip = Clip(
            lm_img=np.stack(self._lm) if self._lm else np.zeros((0, 33, 5), np.float32),
            lm_world=np.stack(self._world) if self._world else np.zeros((0, 33, 3), np.float32),
            t_ms=t_ms,
            valid=np.asarray(self._valid, bool),
            meta={},
        )
        q = quality(clip, self.cfg.min_key_visibility)
        if self.mode == "clips":
            ok, reason = check_quality(
                q, self.cfg.min_valid_ratio, self.cfg.min_key_visibility, self.cfg.max_gap_ms
            )
        else:  # lange Aufnahmen: nur grobe Prüfung, Lücken/Teilsicht gehören dazu
            ok = q["valid_ratio"] >= 0.5
            reason = "" if ok else "Person zu selten erkannt"
        if reason_override:
            ok, reason = False, reason_override
        status = "ok" if ok else "auto_rejected"
        clip_id = make_clip_id(
            self.cfg.participant, self.session_id, self._file_idx, spec.label, spec.variant
        )
        self._file_idx += 1
        clip.meta = self._meta(spec, clip_id, clip, q, status, reason)
        path = clip_path(self.out_dir, self.cfg.participant, self.session_id, clip_id)
        save_clip(path, clip)
        self.counts[status] += 1
        self.saved.append(
            {
                "clip_id": clip_id,
                "label": spec.label,
                "variant": spec.variant,
                "status": status,
                "reject_reason": reason,
                "file": path.name,
                "n_frames": len(clip),
            }
        )
        log.info("Gespeichert %s (%s%s)", clip_id, status, f": {reason}" if reason else "")
        self.queue.pop(0)
        if ok:
            self.finished_items += 1
            self.label_done[spec.label] += 1
            self._message = ("Gespeichert ✓", True)
        elif spec.retry < self.cfg.max_retries:
            spec.retry += 1
            self.queue.insert(0, spec)
            self._message = (f"Wiederholen: {reason}", False)
        else:
            self.finished_items += 1
            self.label_done[spec.label] += 1
            self._message = (f"Abgelehnt: {reason}", False)
        self._write_session()
        self._reset_buffers()
        self._since_break += 1
        if not self.queue:
            self._enter(DONE)
            self.beeper.beep(1200, 120, times=3)
        elif self.mode == "clips" and self._since_break >= int(
            self.protocol.get("break_every", 10**9)
        ):
            self._since_break = 0
            self._enter(BREAK)
        else:
            self._enter(PAUSE)

    def _meta(self, spec, clip_id, clip, q, status, reason) -> dict[str, Any]:
        n = len(clip)
        dur = float(clip.t_ms[-1] / 1000.0) if n > 1 else 0.0
        meta: dict[str, Any] = {
            "clip_id": clip_id,
            "participant": self.cfg.participant,
            "session_id": self.session_id,
            "protocol": self.protocol.name,
            "protocol_path": self.protocol.path,
            "mode": CLIP_MODE_NAMES[self.mode],
            "label": spec.label,
            "variant": spec.variant,
            "rep": spec.rep,
            "retry": spec.retry,
            "instruction": spec.instruction,
            **spec.extra,
            "cue_frame": self._go_frame,
            "cue_t_ms": float(clip.t_ms[self._go_frame]) if self._go_frame >= 0 else None,
            "pre_roll_s": spec.pre_roll_s,
            "duration_s": spec.duration_s,
            "duration_recorded_s": dur,
            "fps_measured": (n - 1) / dur if dur > 0 else 0.0,
            "image_size": self._image_size if n else None,
            "mirrored_display": bool(self.context.get("mirrored", True)),
            "camera_side": self.context.get("camera_side"),
            "camera": self.context.get("camera"),
            "pose_model": self.context.get("pose_model"),
            "num_poses": self.context.get("num_poses"),
            "frame_idx_range": [self._frames[0], self._frames[-1]] if n else None,
            "created_at": datetime.now().isoformat(timespec="seconds"),
            "notes": self.cfg.notes,
            "quality": q,
            "status": status,
            "reject_reason": reason,
            "calibration": self.calibration,
            **provenance(),
        }
        if spec.label == "lean" or self.mode == "sequence":
            meta["detected_taps"] = self._taps
            meta["detected_hold_s"] = round(self._hold_s, 3)
        if self.mode == "sequence":
            meta["cues"] = [
                {
                    "frame_idx": fi,
                    "t_ms": float(clip.t_ms[fi]),
                    "label": c.label,
                    "variant": c.variant,
                }
                for fi, c in self._fired
            ]
        if self.mode == "free":
            meta["prompts"] = [
                {"frame_idx": fi, "t_ms": float(clip.t_ms[fi]), "text": p.text}
                for fi, p in self._fired
            ]
        return meta

    def _calm_center(self) -> bool:
        """Person steht ruhig in der Spielflächenmitte (letzte 2 s)."""
        if len(self._hips) < 10 or self._hips[-1][0] - self._hips[0][0] < 1.5:
            return False
        xs = np.array([h[1] for h in self._hips])
        ys = np.array([h[2] for h in self._hips])
        return abs(xs[-1] - 0.5) < 0.12 and np.ptp(xs) < 0.04 and np.ptp(ys) < 0.04

    # ------------------------------------------------------------------ Session-Datei

    def _write_session(self, aborted: bool = False, final: bool = False) -> None:
        self.session_dir.mkdir(parents=True, exist_ok=True)
        data = {
            "schema_version": 1,
            "session_id": self.session_id,
            "participant": self.cfg.participant,
            "protocol": {
                "name": self.protocol.name,
                "mode": self.mode,
                "path": self.protocol.path,
                "content": self.protocol.raw,
            },
            "reps_override": self.cfg.reps_override,
            "notes": self.cfg.notes,
            "started_at": self.started_at,
            "ended_at": datetime.now().isoformat(timespec="seconds") if final else None,
            "aborted": aborted,
            "planned": self.total,
            "finished_items": self.finished_items,
            "counts": self.counts,
            "context": self.context,
            "calibrations": self.calibrations,
            "clips": self.saved,
            **provenance(),
        }
        tmp = self.session_dir / "session.json.tmp"
        tmp.write_text(
            json.dumps(data, ensure_ascii=False, indent=2, default=str), encoding="utf-8"
        )
        tmp.replace(self.session_dir / "session.json")

    def finish(self) -> None:
        """Beim Beenden (auch per Esc): session.json abschließen."""
        aborted = not self.finished and self.state != DONE
        if self.saved:  # ohne gespeicherten Clip keinen leeren Session-Ordner anlegen
            self._write_session(aborted=aborted, final=True)

    # ------------------------------------------------------------------ Anzeige

    def _label_text(self, label: str) -> str:
        return str((self.display.get("labels") or {}).get(label, label.upper()))

    def _variant_text(self, label: str, variant: str | None) -> str:
        if not variant:
            return ""
        by_label = (self.display.get("variants_by_label") or {}).get(label) or {}
        return str(
            by_label.get(variant) or (self.display.get("variants") or {}).get(variant, variant)
        )

    def status(self) -> dict[str, Any]:
        """Signal ``collector`` für das Overlay (Cues, Fortschritt, Meldungen)."""
        spec = self.current
        t, st = self._t, self.state
        out: dict[str, Any] = {
            "state": st,
            "mode": self.mode,
            "participant": self.cfg.participant,
            "session_id": self.session_id,
            "done": self.finished_items,
            "total": self.total,
            "message": self._message[0],
            "message_ok": self._message[1],
            "counts": dict(self.counts),
            "gesture": self.cfg.gesture,
            "gesture_progress": (
                min(1.0, (t - self._hand_since) / max(self.cfg.gesture_hold_s, 1e-6))
                if self._hand_since is not None and not self._hand_latched
                else 0.0
            ),
        }
        if spec is not None:
            variant = self._variant_text(spec.label, spec.variant)
            out.update(
                class_count=f"{min(self.label_done[spec.label] + 1, self.label_total[spec.label])}"
                f"/{self.label_total[spec.label]}",
                title=self._label_text(spec.label)
                if self.mode == "clips"
                else self.protocol.name.upper(),
                subtitle=variant,
                instruction=spec.instruction,
                clip_text=(
                    f"Clip {min(self.finished_items + 1, self.total)}/{self.total} · {spec.label}"
                    + (f" ({spec.variant})" if spec.variant else "")
                    + (f" · Wiederholung {spec.retry}" if spec.retry else "")
                    + (f" · Runde {self.round}/{self.cfg.rounds}" if self.cfg.rounds > 1 else "")
                    + f" · {self.cfg.participant} · {self.session_id}"
                ),
            )
        if st == COUNTDOWN:
            out["countdown"] = max(
                1, int(np.ceil(float(self.protocol.get("countdown_s", 2.0)) - (t - self._t_state)))
            )
        if st == RECORD and spec is not None and self._ts:
            pre = self._pre_roll()
            elapsed = t - self._t0 - pre  # ab „LOS!“ (Sequenz/frei: ab Start)
            out["recording"] = True
            out["record_progress"] = float(
                np.clip(elapsed / max(spec.duration_s - pre, 1e-6), 0.0, 1.0)
            )
            out["remaining_s"] = max(0.0, spec.duration_s - pre - elapsed)
            if self.mode == "clips":
                out["go"] = self._go_frame >= 0 and t - self._go_t < self.cfg.go_show_s
                out["armed"] = self._go_frame < 0  # Vorlauf: im Bild läuft der Countdown weiter
                if out["armed"]:
                    out["countdown"] = max(1, int(np.ceil(-elapsed)))
            if self.mode == "sequence" and self._fired:
                cue = self._fired[-1][1]
                if t - (self._t0 + cue.t_s) < float(self.protocol.get("cue_show_s", 1.0)):
                    out["cue"] = " – ".join(
                        x
                        for x in (
                            self._label_text(cue.label),
                            self._variant_text(cue.label, cue.variant),
                        )
                        if x
                    )
            if self.mode == "free" and self._fired:
                out["prompt"] = self._fired[-1][1].text
            if spec.label == "lean" or self.mode == "sequence":
                out["lean_live"] = {"taps": self._taps, "hold_s": round(self._hold_s, 2)}
        out["round"] = f"{self.round}/{self.cfg.rounds}"
        if st == ROUND_BREAK:
            out["break_remaining_s"] = max(0.0, self.cfg.round_break_s - (t - self._t_state))
        if st == BREAK:
            out["break_remaining_s"] = max(
                0.0, float(self.protocol.get("break_s", 30)) - (t - self._t_state)
            )
        if st == DONE:
            c = self.counts
            out["summary"] = [
                f"Fertig! {c['ok']} Clips gespeichert",
                f"{c['auto_rejected']} automatisch abgelehnt, {c['discarded']} verworfen",
                f"Session {self.session_id}",
            ]
        return out
