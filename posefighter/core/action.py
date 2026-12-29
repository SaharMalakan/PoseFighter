"""Eingabe des Aktionsnetzes: Merkmalsvektor pro Frame und Zeitfenster (Teil 2 und Teil 3).

Training (:mod:`posefighter.train`) und die spätere Live-Erkennung nutzen dieselben
Funktionen: :func:`frame_features` auf den Ausgaben von ``normalize_sequence`` (offline, ``[T]``)
bzw. ``FeatureExtractor.features`` (live, ein Frame), dann :func:`make_window` am aktuellen
Zeitpunkt. Das Fenster wird über die Capture-Zeitstempel auf feste Zeitpunkte interpoliert –
das Netz sieht dasselbe, egal ob die Kamera 16 oder 30 FPS liefert.

Tastentest im Spiel (Teil C, ohne Kamera):
    uv run python -m posefighter.core.action --keytest [--game sf6] [--table]
"""

from __future__ import annotations

import argparse
import ctypes
import json
import logging
import sys
import threading
import time
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar

import numpy as np
import torch
from torch import nn

from posefighter.core.landmarks import JOINT_SETS, NAMES

log = logging.getLogger(__name__)

WINDOW_S = 0.5  # Länge des Fensters vor dem aktuellen Frame
WINDOW_POINTS = 16  # Stützstellen im Fenster (gleichabständig, letzte = aktueller Zeitpunkt)

SCALAR_FEATURES = ("root_vel_x", "root_vel_y", "root_height", "head_offset", "ankle_lift")


def feature_names(joints: Sequence[int] = JOINT_SETS["body"]) -> list[str]:
    """Namen der Spalten von :func:`frame_features`."""
    return [f"{NAMES[j]}_{ax}" for j in joints for ax in ("x", "y")] + list(SCALAR_FEATURES)


def frame_features(feats: Mapping[str, Any], head_baseline: float = 0.0) -> np.ndarray:
    """``float32[..., F]``: Gelenke im Körperframe, Hüftgeschwindigkeit, Hüfthöhe, Kopfversatz
    (minus Kalibrierungs-Baseline) und Knöchelhub – alles in Rumpflängen, NaN bleibt NaN."""
    joints = np.asarray(feats["joints_norm"], np.float64)
    head = np.asarray(feats["head_offset"], np.float64) - float(head_baseline or 0.0)
    parts = [
        joints.reshape(*joints.shape[:-2], -1),
        np.asarray(feats["root_vel"], np.float64),
        np.asarray(feats["root_height"], np.float64)[..., None],
        head[..., None],
        np.asarray(feats["ankle_lift"], np.float64)[..., None],
    ]
    return np.concatenate(parts, axis=-1).astype(np.float32)


def make_window(
    t_ms: np.ndarray,
    feats: np.ndarray,
    t_end: float | np.ndarray,
    window_s: float = WINDOW_S,
    n_points: int = WINDOW_POINTS,
    n_vel: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Die letzten ``window_s`` vor ``t_end`` per ``np.interp`` auf ``n_points`` Zeitpunkte.

    ``t_ms [T]`` (aufsteigend), ``feats [T, F]``. ``t_end`` als Zahl ergibt
    ``(float32[n_points, F], bool[n_points])``, als Array ``[N]`` entsprechend ``[N, …]``
    (offline ein Fenster an jedem Frame). Die Maske ist ``False`` vor dem ersten Frame und
    überall, wo ein Merkmal NaN ist (ungültige Frames, Lücken); dort steht 0.

    ``n_vel > 0``: zusätzlich die Geschwindigkeit der ersten ``n_vel`` Merkmale (die Gelenke)
    als kausale Differenz zur vorigen Stützstelle pro Sekunde → ``F + n_vel`` Spalten; gültig
    nur, wenn beide Stützstellen gültig sind. Live und offline dieselbe Funktion.
    """
    t = np.asarray(t_ms, np.float64)
    x = np.asarray(feats, np.float64)
    offs = np.linspace(-1000.0 * window_s, 0.0, n_points)
    step = offs[1] - offs[0] if n_points > 1 else 1000.0 * window_s
    if n_vel:
        offs = np.r_[offs[0] - step, offs]  # eine Stützstelle davor für die erste Differenz
    tq = np.asarray(t_end, np.float64)[..., None] + offs
    out = np.stack([np.interp(tq, t, x[:, f]) for f in range(x.shape[1])], axis=-1)
    mask = np.isfinite(out).all(axis=-1) & (tq >= t[0] - 1e-6) & (tq <= t[-1] + 1e-6)
    if n_vel:
        vel = np.diff(out[..., :n_vel], axis=-2) / (step / 1000.0)
        out = np.concatenate([out[..., 1:, :], vel], axis=-1)
        mask = mask[..., 1:] & mask[..., :-1]
    out = np.where(mask[..., None], out, 0.0)
    return out.astype(np.float32), mask


def resolve_action(label: str, turned: bool, push: bool = False) -> str:
    """Live-Entscheidung (Teil C): Netz-Klasse + Regel „gedreht“ + Regel-Stoß Richtung TV.

    Projektil (``special``) nur in gedrehter Haltung: dort wird auch ``punch`` (und ein per Regel
    erkannter Stoß) zum Projektil. Im Profil gibt es nie ein Projektil (``special`` → ``idle``).
    """
    if turned:
        return "special" if label in ("special", "punch") or push else label
    return "idle" if label == "special" else label


class ActionNet(nn.Module):
    """Kleines kausales 1D-CNN: 3 Conv-Schichten (64 Kanäle, Kernel 3, links aufgefüllt), dann
    linear auf den letzten Zeitschritt (= aktueller Frame)."""

    def __init__(
        self,
        n_in: int,
        n_classes: int,
        channels: int = 64,
        kernel: int = 3,
        dilations: tuple[int, ...] = (1, 2, 4),
    ) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        c = n_in
        for d in dilations:
            layers += [
                nn.ConstantPad1d(((kernel - 1) * d, 0), 0.0),
                nn.Conv1d(c, channels, kernel, dilation=d),
                nn.ReLU(),
            ]
            c = channels
        self.body = nn.Sequential(*layers)
        self.head = nn.Linear(channels, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # [B, C, P] → [B, K]
        return self.head(self.body(x)[:, :, -1])


class ActionClassifier:
    """Live-Erkennung (Teil 3): Merkmale je Frame puffern, Fenster wie im Training
    (:func:`make_window` auf den standardisierten Merkmalen + Maskenkanal), Netz, Softmax.
    Modell aus ``model.json`` + ``model.pt`` (:mod:`posefighter.train`)."""

    def __init__(self, model_dir: str | Path) -> None:
        model_dir = Path(model_dir)
        meta = json.loads((model_dir / "model.json").read_text(encoding="utf-8"))
        self.classes: list[str] = list(meta["classes"])
        win = meta["window"]
        self.window_s = float(win["window_s"])
        self.n_points = int(win["n_points"])
        self.n_vel = int(win.get("n_vel", 0))
        self.mean = np.asarray(meta["mean"], np.float32)
        self.std = np.asarray(meta["std"], np.float32)
        m = meta["model"]
        self.net = ActionNet(
            len(self.mean) + self.n_vel + 1,
            len(self.classes),
            m["channels"],
            m["kernel"],
            tuple(m["dilations"]),
        )
        state = torch.load(model_dir / "model.pt", map_location="cpu", weights_only=True)
        self.net.load_state_dict(state)
        self.net.eval()
        self._t: deque[float] = deque()
        self._f: deque[np.ndarray] = deque()

    def reset(self) -> None:
        self._t.clear()
        self._f.clear()

    def update(
        self, t_ms: float, feats: Mapping[str, Any], head_baseline: float = 0.0
    ) -> dict[str, Any]:
        """Ein Frame (``FeatureExtractor.features``) → Klasse und Wahrscheinlichkeiten."""
        self._t.append(float(t_ms))
        self._f.append(frame_features(feats, head_baseline))
        keep_ms = 1000.0 * self.window_s * (1 + 1 / max(self.n_points - 1, 1)) + 200.0
        while self._t and self._t[0] < t_ms - keep_ms:
            self._t.popleft()
            self._f.popleft()
        f = (np.stack(self._f) - self.mean) / self.std
        w, m = make_window(
            np.fromiter(self._t, np.float64), f, float(t_ms), self.window_s, self.n_points,
            self.n_vel,
        )  # fmt: skip
        x = np.concatenate([w, m[:, None].astype(np.float32)], axis=-1).T[None]
        with torch.no_grad():
            p = torch.softmax(self.net(torch.from_numpy(np.ascontiguousarray(x))), 1)[0].numpy()
        i = int(p.argmax())
        return {
            "label": self.classes[i],
            "prob": float(p[i]),
            "probs": {c: float(v) for c, v in zip(self.classes, p, strict=True)},
            "valid_ratio": float(m.mean()),
        }


# ------------------------------------------------------------------------------------------
# Teil C: Spielsteuerung per Tastatur (SendInput mit Scancodes), nur --app play
# ------------------------------------------------------------------------------------------

IMPULSE_ACTIONS = ("punch", "kick", "jump", "special")  # einmal auslösen, dann Sperre
HOLD_ACTIONS = ("crouch", "block")  # halten, solange erkannt
BUTTONS = ("punch", "kick", "sp", "heavy")  # je Spielprofil; fehlt eine, ist sie nicht belegt
LOGICAL_KEYS = ("up", "down", "forward", "back", *BUTTONS)
EVENT_NAMES = {"special": "HADOUKEN", "super": "SUPER"}  # Anzeige „letzte Aktion“
GESTURE_LOCK_S = 2.0  # so lange nach einer Pause-Geste zählt keine neue
GESTURE_GAP_S = 0.2  # so lange darf die Pose beide Hände verlieren (hintere Hand verdeckt)

_LETTER_ROWS = (("qwertyuiop", 0x10), ("asdfghjkl", 0x1E), ("zxcvbnm", 0x2C))
_NUMPAD = (0x52, 0x4F, 0x50, 0x51, 0x4B, 0x4C, 0x4D, 0x47, 0x48, 0x49)  # num0 … num9
# Scancode-Set 1 nach US-Position (auf deutscher Tastatur sind y und z vertauscht → meiden)
SCANCODES: dict[str, tuple[int, bool]] = {
    **{ch: (base + i, False) for row, base in _LETTER_ROWS for i, ch in enumerate(row)},
    **{d: (0x02 + i, False) for i, d in enumerate("1234567890")},
    **{f"num{d}": (sc, False) for d, sc in zip("0123456789", _NUMPAD, strict=True)},
    "up": (0x48, True),
    "down": (0x50, True),
    "left": (0x4B, True),
    "right": (0x4D, True),
    "space": (0x39, False),
    "enter": (0x1C, False),
    "lshift": (0x2A, False),
    "rshift": (0x36, False),
    "lctrl": (0x1D, False),
    "lalt": (0x38, False),
    "comma": (0x33, False),
    "period": (0x34, False),
}
DEFAULT_KEYS = {"up": "up", "down": "down", "left": "left", "right": "right"}


class _KeybdInput(ctypes.Structure):
    _fields_ = [
        ("wVk", ctypes.c_ushort),
        ("wScan", ctypes.c_ushort),
        ("dwFlags", ctypes.c_ulong),
        ("time", ctypes.c_ulong),
        ("dwExtraInfo", ctypes.c_size_t),
    ]


class _MouseInput(ctypes.Structure):  # nur für die Größe der Union (INPUT = 40 Byte auf x64)
    _fields_ = [
        ("dx", ctypes.c_long),
        ("dy", ctypes.c_long),
        ("mouseData", ctypes.c_ulong),
        ("dwFlags", ctypes.c_ulong),
        ("time", ctypes.c_ulong),
        ("dwExtraInfo", ctypes.c_size_t),
    ]


class _InputUnion(ctypes.Union):
    _fields_ = [("ki", _KeybdInput), ("mi", _MouseInput)]


class _Input(ctypes.Structure):
    _anonymous_ = ("u",)
    _fields_ = [("type", ctypes.c_ulong), ("u", _InputUnion)]


class KeyboardSender:
    """Echte Tastendrücke per ``SendInput`` mit Scancodes (DirectInput-Spiele lesen Scancodes).
    Gehen an das Fenster im Vordergrund; die echte Tastatur bleibt nutzbar."""

    def __init__(self) -> None:
        self._user32 = ctypes.windll.user32  # type: ignore[attr-defined]
        self._warned = False

    def send(self, changes: Sequence[tuple[str, bool]]) -> None:
        arr = (_Input * len(changes))()
        for item, (name, down) in zip(arr, changes, strict=True):
            scan, ext = SCANCODES[name]
            item.type = 1  # INPUT_KEYBOARD
            item.ki.wScan = scan
            item.ki.dwFlags = 0x0008 | (0x0001 if ext else 0) | (0 if down else 0x0002)
        sent = self._user32.SendInput(len(changes), arr, ctypes.sizeof(_Input))
        if sent != len(changes) and not self._warned:
            self._warned = True
            log.warning(
                "SendInput: %d von %d Tasten gesendet (Spiel als Admin?)", sent, len(changes)
            )


class KeyOutput:
    """Gewünschte Tasten → Drücken/Loslassen: Halte-Tasten (:meth:`set_hold`) plus ablaufende
    Folgen (:meth:`play`: Tippen, Hadouken). Ein Thread ruft :meth:`tick` alle ~2 ms auf; jeder
    Schritt einer Folge steht mindestens seine Dauer an (auch wenn ein Tick spät kommt).
    Wachhund: ``watchdog_s`` ohne ``set_hold`` (Kamera/Pipeline steht) → alles los.
    Tests rufen ``tick`` selbst mit einer Test-Uhr auf."""

    def __init__(self, sender: Any, watchdog_s: float = 0.4, clock=time.perf_counter) -> None:
        self.sender = sender
        self.watchdog_s = float(watchdog_s)
        self.clock = clock
        self.pressed: set[str] = set()
        self.latency_ms: float | None = None  # Capture → erste gesendete Taste (letztes Ereignis)
        self._hold: set[str] = set()
        self._seqs: list[dict[str, Any]] = []
        self._fed = -np.inf
        self._src: int | None = None
        self._lock = threading.Lock()
        self._running = False
        self._thread: threading.Thread | None = None

    def set_hold(self, keys: set[str], src_ts_ns: int | None = None) -> None:
        with self._lock:
            if src_ts_ns and set(keys) - self.pressed:
                self._src = src_ts_ns
            self._hold = set(keys)
            self._fed = self.clock()
            self._apply(self._target(self._fed))

    def play(
        self,
        steps: Sequence[tuple[float, set[str]]],
        exclusive: bool = False,
        src_ts_ns: int | None = None,
    ) -> bool:
        """Folge ``[(Dauer_ms, Tasten), …]``; ``exclusive``: läuft allein (Halte-Tasten ruhen,
        andere Folgen enden). Solange sie läuft, startet keine andere → ``False``."""
        with self._lock:
            if any(seq["exclusive"] for seq in self._seqs):
                return False
            if exclusive:
                self._seqs.clear()
            now = self.clock()
            seq: dict[str, Any] = {
                "steps": [(d / 1000.0, frozenset(k)) for d, k in steps],
                "i": 0,
                "exclusive": exclusive,
            }
            seq["t_next"] = now + seq["steps"][0][0]
            self._seqs.append(seq)
            self._src = src_ts_ns or self._src
            self._apply(self._target(now))
            return True

    def tick(self, now: float | None = None) -> None:
        with self._lock:
            self._apply(self._target(self.clock() if now is None else now))

    def clear(self) -> None:
        """Alle Tasten sofort los (Fokusverlust, Pause, Seitenwechsel, keine Person)."""
        with self._lock:
            self._hold.clear()
            self._seqs.clear()
            self._apply(set())

    def _target(self, now: float) -> set[str]:
        if now - self._fed > self.watchdog_s:
            self._hold.clear()
            self._seqs.clear()
        keys: set[str] = set()
        exclusive = False
        alive = []
        for seq in self._seqs:
            if now >= seq["t_next"]:  # höchstens ein Schritt pro Tick weiter
                seq["i"] += 1
                if seq["i"] >= len(seq["steps"]):
                    continue
                seq["t_next"] = now + seq["steps"][seq["i"]][0]
            alive.append(seq)
            keys |= seq["steps"][seq["i"]][1]
            exclusive |= seq["exclusive"]
        self._seqs = alive
        return keys if exclusive else keys | self._hold

    def _apply(self, target: set[str]) -> None:
        down, up = sorted(target - self.pressed), sorted(self.pressed - target)
        if not down and not up:
            return
        try:
            self.sender.send([(k, False) for k in up] + [(k, True) for k in down])
        finally:
            self.pressed = set(target)
        if down and self._src:
            self.latency_ms = (time.perf_counter_ns() - self._src) / 1e6
            self._src = None

    def start(self) -> None:
        self._running = True
        self._thread = threading.Thread(target=self._loop, name="keys", daemon=True)
        self._thread.start()

    def _loop(self) -> None:
        while self._running:
            try:
                self.tick()
            except Exception:
                log.exception("Tastenausgabe")
            time.sleep(0.002)

    def close(self) -> None:
        self._running = False
        if self._thread is not None and self._thread is not threading.current_thread():
            self._thread.join(timeout=0.5)
        self.clear()


@dataclass
class ActionEventConfig:
    impulse_threshold: float = 0.7  # Impuls: p über der Schwelle …
    impulse_frames: int = 2  # … so viele Frames hintereinander → einmal auslösen
    lock_s: float = 0.3  # danach Sperre pro Klasse
    hold_on: float = 0.5  # Halten an über hold_on, aus erst unter hold_off (Hysterese)
    hold_off: float = 0.35

    @classmethod
    def from_dict(cls, d: Mapping[str, Any] | None) -> ActionEventConfig:
        return cls(**{k: v for k, v in (d or {}).items() if k in cls.__dataclass_fields__})


class ActionEvents:
    """Netz-Ausgabe pro Frame (nach :func:`resolve_action`) → Impulse und Halte-Aktionen.

    Impuls (punch, kick, jump, special): aufgelöste Aktion mit ``p > impulse_threshold`` in
    ``impulse_frames`` Frames hintereinander → einmal; erneut erst, wenn die Aktion abgerissen
    ist und ``lock_s`` vorbei sind. Halten (crouch, block): Wahrscheinlichkeit der Klasse mit
    Hysterese. idle/lean: nichts (Laufen kommt aus der Lean-Regel)."""

    def __init__(self, cfg: ActionEventConfig | None = None) -> None:
        self.cfg = cfg or ActionEventConfig()
        self.reset()

    def reset(self) -> None:
        self._count = dict.fromkeys(IMPULSE_ACTIONS, 0)
        self._armed = dict.fromkeys(IMPULSE_ACTIONS, True)
        self._lock_until = dict.fromkeys(IMPULSE_ACTIONS, -np.inf)
        self.holds: set[str] = set()

    def update(self, t_s: float, act: Mapping[str, Any]) -> list[str]:
        c = self.cfg
        action = act.get("action", act.get("label"))
        p = float(act.get("prob", 0.0))
        if action == "special" and act.get("label") not in ("special", "punch"):
            p = 1.0  # Regel-Stoß in gedrehter Haltung (resolve_action mit push)
        fired = []
        for a in IMPULSE_ACTIONS:
            if action == a and p > c.impulse_threshold:
                self._count[a] += 1
                ready = self._armed[a] and t_s >= self._lock_until[a]
                if self._count[a] >= c.impulse_frames and ready:
                    fired.append(a)
                    self._armed[a] = False
                    self._lock_until[a] = t_s + c.lock_s
            else:
                self._count[a] = 0
                self._armed[a] = True
        probs = act.get("probs") or {}
        for a in HOLD_ACTIONS:
            pa = float(probs.get(a, 0.0))
            if a in self.holds and pa <= c.hold_off:
                self.holds.discard(a)
            elif a not in self.holds and pa > c.hold_on:
                self.holds.add(a)
        return fired


class GameController:
    """Aktionen + Laufen → Spieltasten. „vor“ = zum Gegner: Spielerseite links → vor = rechts
    (F8 schaltet um); Block = zurück halten, Ducken = runter halten (beides = runter+zurück).
    Projektil: Hadouken, nach ``charge_s`` in gedrehter Haltung die Super.
    Tasten nur, wenn nicht pausiert (F9 oder Pause-Geste), das Spiel vorne ist und eine
    kalibrierte Person im Bild steht – sonst sofort alles los."""

    def __init__(
        self,
        keys_cfg: Mapping[str, Any] | None,
        actions_cfg: Mapping[str, Any] | None,
        output,
        projectile_cfg: Mapping[str, Any] | None = None,
    ) -> None:
        k = dict(keys_cfg or {})
        self.keys = {name: str(k.get(name, d)).lower() for name, d in DEFAULT_KEYS.items()}
        self.keys |= {name: str(k[name]).lower() for name in BUTTONS if k.get(name) is not None}
        bad = [v for v in self.keys.values() if v not in SCANCODES]
        if bad:
            raise ValueError(f"Unbekannte Tasten in keys: {bad} (erlaubt: {sorted(SCANCODES)})")
        self.side = str(k.get("player_side", "left"))
        self.tap_ms = float(k.get("tap_ms", 60))
        self.jump_ms = float(k.get("jump_ms", 100))
        self.step_ms = float(k.get("step_ms", 33))
        default_steps = [["down"], ["down", "forward"], ["forward", "punch"]]
        self.hadouken_steps = [list(x) for x in k.get("hadouken_steps", default_steps)]
        self.super_steps = [list(x) for x in k.get("super_steps", self.hadouken_steps)]
        known = {"forward", "back", *self.keys} & set(LOGICAL_KEYS)
        for name in ("hadouken_steps", "super_steps"):
            bad = sorted({n for step in getattr(self, name) for n in step} - known)
            if bad:
                raise ValueError(f"keys.{name}: keine Taste für {bad} (belegt: {sorted(known)})")
        self.label = str(k.get("label", ""))  # Name des Spielprofils
        self.key_labels = {n: str(k.get(f"label_{n}", n)) for n in BUTTONS}  # Namen im Spiel
        pc = projectile_cfg or {}
        self.use_super = bool(pc.get("super", True))
        self.charge_s = float(pc.get("charge_s", 0.8))
        self._turned_t: float | None = None  # Beginn des Aufladens (gedrehte Haltung)
        self.events = ActionEvents(ActionEventConfig.from_dict(actions_cfg))
        ac = actions_cfg or {}
        self.pause_gesture = bool(ac.get("pause_gesture", True))
        self.pause_gesture_hold_s = float(ac.get("pause_gesture_hold_s", 1.5))
        self._hands_t: float | None = None  # Beginn der Pause-Geste
        self._hands_seen = -np.inf  # zuletzt beide Hände oben
        self._hands_used = False  # schon umgeschaltet: erst wieder, wenn die Hände unten waren
        self._hands_lock = -np.inf
        self.output = output
        self.paused = False
        self.last_event: str | None = None

    def phys(self, logical: str) -> str:
        if logical in ("forward", "back"):
            right = (logical == "forward") == (self.side == "left")
            logical = "right" if right else "left"
        return self.keys[logical]

    def toggle_side(self) -> None:
        self.side = "right" if self.side == "left" else "left"
        self.release()

    def set_side(self, side: str) -> None:
        """Seite direkt setzen (automatischer Seitenwechsel); loslassen nur bei echter Änderung."""
        if side not in ("left", "right"):
            raise ValueError(f"Seite muss left|right sein, nicht {side!r}")
        if side != self.side:
            self.side = side
            self.release()

    def held_screen_dir(self) -> int:
        """Gerade gehaltene Bildschirmrichtung aus den physischen Tasten: −1 links, 0, +1 rechts."""
        p = self.output.pressed
        return int(self.keys["right"] in p) - int(self.keys["left"] in p)

    @property
    def busy(self) -> bool:
        """Läuft gerade eine Tastenfolge (Impuls, Projektil)?"""
        return bool(self.output._seqs)

    def toggle_pause(self) -> None:
        self.paused = not self.paused
        self.release()

    def update_gesture(self, t_s: float, hands: int) -> bool:
        """Pause-Geste: beide Hände ``pause_gesture_hold_s`` über dem Kopf → :meth:`toggle_pause`
        wie F9, auch zum Weiterspielen (``True`` genau im Bild des Umschaltens)."""
        if t_s - self._hands_seen > GESTURE_GAP_S:
            self._hands_t, self._hands_used = None, False
        if hands < 2 or not self.pause_gesture:
            return False
        self._hands_seen = t_s
        if not self._hands_used and t_s >= self._hands_lock:
            self._hands_t = t_s if self._hands_t is None else self._hands_t
            if t_s - self._hands_t >= self.pause_gesture_hold_s:
                self._hands_t, self._hands_used = None, True
                self._hands_lock = t_s + GESTURE_LOCK_S
                self.toggle_pause()
                return True
        return False

    def release(self) -> None:
        self.events.reset()
        self.output.clear()

    def sequence(self, action: str) -> list[tuple[float, set[str]]]:
        """Tastenfolge eines Impulses (leer, wenn die Taste nicht belegt ist); bei Hadouken
        (``special``) und ``super`` jeder Schritt ``step_ms``, der letzte ``tap_ms``."""
        if action in ("special", "super"):
            steps = self.hadouken_steps if action == "special" else self.super_steps
            n = len(steps)
            return [
                (self.tap_ms if i == n - 1 else self.step_ms, {self.phys(x) for x in s})
                for i, s in enumerate(steps)
            ]
        if action == "jump":
            return [(self.jump_ms, {self.phys("up")})]
        return [(self.tap_ms, {self.phys(action)})] if action in self.keys else []

    def _charge(self, t_s: float, turned: bool) -> float | None:
        """Aufladen der Super 0…1 seit Beginn der gedrehten Haltung; ``None`` = nicht gedreht
        oder ``projectile.super: false``."""
        if not turned:
            self._turned_t = None
        elif self._turned_t is None:
            self._turned_t = t_s
        if self._turned_t is None or not self.use_super:
            return None
        held = t_s - self._turned_t
        return 1.0 if held >= self.charge_s else held / self.charge_s

    def update(
        self,
        t_s: float,
        act: Mapping[str, Any] | None,
        move_hold: int,
        person_ok: bool,
        focused: bool,
        src_ts_ns: int | None = None,
        turned: bool = False,
    ) -> dict[str, Any]:
        active = not self.paused and focused and person_ok and act is not None
        charge = self._charge(t_s, turned)
        if not active:
            self.release()
        else:
            fired = self.events.update(t_s, act)
            holds = self.events.holds
            logical = set()
            if "block" in holds or move_hold < 0:
                logical.add("back")  # Block hat Vorrang vor „vor“
            elif move_hold > 0:
                logical.add("forward")
            if "crouch" in holds:
                logical.add("down")
            self.output.set_hold({self.phys(x) for x in logical}, src_ts_ns)
            for a in fired:
                if a == "special":
                    a = "super" if charge == 1.0 else a
                    self._turned_t = t_s if turned else None  # danach neu aufladen
                steps = self.sequence(a)
                exclusive = a in ("special", "super")
                if steps and self.output.play(steps, exclusive, src_ts_ns):
                    self.last_event = EVENT_NAMES.get(a, a)
        return {
            "label": self.label,
            "charge": charge,
            "side": self.side,
            "paused": self.paused,
            "focused": focused,
            "active": active,
            "keys": sorted(self.output.pressed),
            "event": self.last_event,
            "latency_ms": self.output.latency_ms,
            "gesture_progress": (
                min(1.0, (t_s - self._hands_t) / max(self.pause_gesture_hold_s, 1e-6))
                if self._hands_t is not None
                else 0.0
            ),
        }


class Hotkeys:
    """Globale Tasten per ``RegisterHotKey`` (wirken auch, wenn das Spiel vorne ist; das Spiel
    sieht sie nicht): F8 Seite, F9 Pause. Eigener Thread mit Nachrichtenschleife."""

    VK: ClassVar[dict[str, int]] = {"f8": 0x77, "f9": 0x78}

    def __init__(self, names: Sequence[str] = ("f8", "f9")) -> None:
        self.names = list(names)
        self._hits: deque[str] = deque()
        self._tid: int | None = None
        self._thread = threading.Thread(target=self._run, name="hotkeys", daemon=True)
        self._thread.start()

    def _run(self) -> None:
        from ctypes import wintypes

        user32 = ctypes.windll.user32  # type: ignore[attr-defined]
        self._tid = ctypes.windll.kernel32.GetCurrentThreadId()  # type: ignore[attr-defined]
        for i, name in enumerate(self.names, 1):
            if not user32.RegisterHotKey(None, i, 0x4000, self.VK[name]):  # MOD_NOREPEAT
                log.warning("Hotkey %s ist schon belegt (anderes Programm)", name.upper())
        msg = wintypes.MSG()
        while user32.GetMessageW(ctypes.byref(msg), None, 0, 0) > 0:
            if msg.message == 0x0312:  # WM_HOTKEY
                self._hits.append(self.names[msg.wParam - 1])
        for i in range(1, len(self.names) + 1):
            user32.UnregisterHotKey(None, i)

    def poll(self) -> list[str]:
        out = []
        while self._hits:
            out.append(self._hits.popleft())
        return out

    def stop(self) -> None:
        if self._tid:
            user32 = ctypes.windll.user32  # type: ignore[attr-defined]
            user32.PostThreadMessageW(self._tid, 0x0012, 0, 0)  # WM_QUIT


def foreground_title() -> str:
    """Titel des Fensters im Vordergrund (dorthin gehen die Tasten)."""
    user32 = ctypes.windll.user32  # type: ignore[attr-defined]
    user32.GetForegroundWindow.restype = ctypes.c_void_p
    user32.GetWindowTextW.argtypes = (ctypes.c_void_p, ctypes.c_wchar_p, ctypes.c_int)
    hwnd = user32.GetForegroundWindow()
    if not hwnd:
        return ""
    buf = ctypes.create_unicode_buffer(256)
    user32.GetWindowTextW(hwnd, buf, 256)
    return buf.value


# ------------------------------------------------------------------------------------------
# Tastentest: jede Aktion einmal ans Spiel, mit Ansage (--keytest)
# ------------------------------------------------------------------------------------------

KEYTEST_ACTIONS = {
    "forward": "VOR",
    "back": "ZURÜCK",
    "crouch": "DUCKEN",
    "jump": "SPRINGEN",
    "punch": "SCHLAG",
    "kick": "TRITT",
    "special": "HADOUKEN",
    "super": "SUPER",
    "block": "BLOCK",
}


def key_table(game: GameController) -> list[tuple[str, str, str]]:
    """``(Aktion, Taste, Name im Spiel)`` des Profils; Schritte einer Folge mit Komma getrennt."""
    names = {"up": "hoch", "down": "runter", "forward": "vor", "back": "zurück", **game.key_labels}
    steps = {"crouch": [["down"]], "jump": [["up"]], "block": [["back"]],
             "special": game.hadouken_steps, "super": game.super_steps}  # fmt: skip
    rows = []
    for action, title in KEYTEST_ACTIONS.items():
        seq = steps.get(action, [[action]])
        if all(n in ("forward", "back") or n in game.keys for step in seq for n in step):
            keys = ", ".join("+".join(game.phys(n) for n in step) for step in seq)
            rows.append((title, keys, ", ".join("+".join(names[n] for n in step) for step in seq)))
        else:
            rows.append((title, "–", "nicht belegt"))
    return rows


def format_key_table(game: GameController) -> str:
    """Tabelle als Markdown (Konsole und README)."""
    rows = [("Aktion", "Taste", "Name im Spiel"), ("---",) * 3, *key_table(game)]
    return "\n".join(f"| {' | '.join(row)} |" for row in rows)


def run_keytest(
    game: GameController,
    window_title: str,
    foreground: Callable[[], str] = foreground_title,
    say: Callable[[str], None] = print,
    clock: Callable[[], float] = time.perf_counter,
    sleep: Callable[[float], None] = time.sleep,
) -> bool:
    """Jede Aktion einmal über denselben Weg wie im Spiel, alle 1,5 s eine, vorher angesagt.
    Bricht ab (``False``), sobald das Fenster des Profils nicht vorne ist."""
    say(f"In 5 s geht es los: jetzt ins Spiel klicken (Fenster „{window_title}“).")
    sleep(5.0)
    for action, (title, keys, name) in zip(KEYTEST_ACTIONS, key_table(game), strict=True):
        act = {"label": action, "prob": 1.0, "probs": {action: 1.0}}
        idle = {"label": "idle", "prob": 1.0}
        move = {"forward": 1, "back": -1}.get(action, 0)
        said = played = False
        t0 = clock()
        while clock() - t0 < 1.5:
            title_now = foreground()
            if not window_title or window_title.lower() not in title_now.lower():
                game.release()
                say(f"Abbruch: „{window_title}“ ist nicht vorne, sondern „{title_now}“.")
                return False
            if not said:
                say(f"jetzt: {title} → {keys} = {name}")
                said = True
            on = clock() - t0 < 0.5  # halten bzw. auslösen, danach 1 s Ruhe
            sequence = action in ("special", "super")
            game.update(
                clock(), act if on and not sequence else idle, move if on else 0, True, True
            )
            if sequence and not played:
                game.output.play(game.sequence(action), exclusive=True)
                played = True
            sleep(0.02)
    game.release()
    say("Fertig, alle Tasten los.")
    return True


def main(argv: Sequence[str] | None = None) -> int:
    from posefighter.config import load_config, profile_overrides, set_nested

    p = argparse.ArgumentParser("posefighter.core.action", description="Tastentest im Spiel")
    p.add_argument("--keytest", action="store_true", required=True)
    p.add_argument("--game", help="Spielprofil aus config.yml (Standard: game)")
    p.add_argument("--table", action="store_true", help="nur die Tastentabelle ausgeben")
    args = p.parse_args(argv)
    cfg = load_config()
    try:
        overrides = profile_overrides(cfg, "game_profiles", args.game or cfg.get("game"))
    except ValueError as exc:
        p.error(str(exc))
    for key, value in overrides.items():
        set_nested(cfg, key, value)
    keys = cfg["keys"]
    output = KeyOutput(None if args.table else KeyboardSender(), float(keys["watchdog_s"]))
    game = GameController(keys, cfg.get("actions"), output)
    if args.table:
        print(format_key_table(game))
        return 0
    output.start()
    try:
        return 0 if run_keytest(game, str(keys.get("window_title", ""))) else 1
    finally:
        output.close()


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")  # „→“ auch bei Umleitung in eine Datei
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    sys.exit(main())
