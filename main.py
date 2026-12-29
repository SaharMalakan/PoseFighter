"""PoseFighter – SignalHub-Einstieg.

Beispiele:
    uv run python main.py                                   # --app live
    uv run python main.py --app play --camera_side left     # Spiel per Pose (Tasten), SF6
    uv run python main.py --app play --camera_side left --game sfa3
    uv run python main.py --app collect --collect.participant P01 \
        --collect.protocol protocols/basis.yml
    uv run python main.py --mode record --recorder.file record/test.pickle
    uv run python main.py --mode replay --recorder.file record/test.pickle
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
from typing import Any

os.environ.setdefault("GLOG_minloglevel", "2")  # MediaPipe-Logspam auf stderr reduzieren

from SignalHub import ConfigParser, Engine

from posefighter.config import load_config, profile_overrides, set_nested
from posefighter.modules.camera_module import CameraModule
from posefighter.modules.data_collector import DataCollector
from posefighter.modules.locomotion import LocomotionModule
from posefighter.modules.overlay import Overlay
from posefighter.modules.pose_detector import PoseDetector
from posefighter.modules.preprocessor import Preprocessor
from posefighter.paths import PROJECT_ROOT

log = logging.getLogger("posefighter")


def str2bool(value: str) -> bool:
    """argparse-Typ für true/false (``store_true`` würde die Config immer überschreiben)."""
    v = str(value).strip().lower()
    if v in ("1", "true", "yes", "ja", "on"):
        return True
    if v in ("0", "false", "no", "nein", "off"):
        return False
    raise argparse.ArgumentTypeError(f"Wahrheitswert erwartet, nicht {value!r}")


def build_parser() -> argparse.ArgumentParser:
    """Alle CLI-Argumente in Punktnotation. Default ist immer ``None`` = Wert aus config.yml."""
    p = argparse.ArgumentParser("PoseFighter", description=__doc__)
    p.add_argument("--app", choices=["live", "collect", "play"])
    p.add_argument("--game", help="Spielprofil aus config.yml: sf6 | sf6_classic | sfa3")
    p.add_argument("--mode", choices=["none", "record", "replay"])
    p.add_argument("--camera_side", choices=["left", "right"], help="Kamera links/rechts von mir")
    p.add_argument("--recorder.file")
    p.add_argument("--engine.speed", type=int, choices=range(0, 6))
    p.add_argument("--engine.history", type=int)
    p.add_argument("--engine.autoclose", type=str2bool)
    p.add_argument("--camera.device_index", type=int)
    p.add_argument("--camera.backend", choices=["dshow", "msmf", "any"])
    p.add_argument("--camera.width", type=int)
    p.add_argument("--camera.height", type=int)
    p.add_argument("--camera.fps", type=int)
    p.add_argument("--camera.mjpg", type=str2bool)
    p.add_argument("--camera.exposure", type=float)
    p.add_argument("--camera.mirror", type=str2bool)
    p.add_argument("--camera.threaded", type=str2bool)
    p.add_argument("--camera.test_image", help="Standbild statt Kamera (Tests ohne Person)")
    p.add_argument("--pose.model", choices=["lite", "full", "heavy"])
    p.add_argument("--pose.num_poses", type=int)
    p.add_argument("--pose.inference_width", type=int)
    p.add_argument("--pose.roi_x", type=float, nargs=2, metavar=("X0", "X1"))
    p.add_argument("--locomotion.mode", choices=["head_lean", "off"])
    p.add_argument("--locomotion.early_press", type=str2bool)
    p.add_argument("--locomotion.enter_threshold", type=float)
    p.add_argument("--locomotion.exit_threshold", type=float)
    p.add_argument("--locomotion.hold_after_s", type=float)
    p.add_argument("--overlay.replay_realtime", type=str2bool)
    p.add_argument("--side_auto.mode", choices=["off", "shadow", "on"], help="Seitenwechsel")
    p.add_argument("--side_auto.debug", type=str2bool, help="1 Spielbild/s nach reports/side/")
    p.add_argument("--collect.participant", help="pseudonyme ID, z. B. P01")
    p.add_argument("--collect.protocol", help="z. B. protocols/basis.yml")
    p.add_argument("--collect.notes", help='z. B. "Raum A, Tageslicht, Hoodie, 3 m"')
    p.add_argument("--collect.reps_override", type=int, help="Wiederholungen pro Klasse (Test)")
    p.add_argument("--collect.beep", type=str2bool)
    p.add_argument("--collect.rounds", type=int, help="Runden am Stück, je eine Session")
    p.add_argument("--collect.gesture", type=str2bool, help="Hand über den Kopf = Start/Stopp")
    p.add_argument("--collect.out_dir")
    p.add_argument("--collect.participants_file")
    p.add_argument("--perf.log")
    return p


def apply_game_profile(parser: argparse.ArgumentParser) -> None:
    """Werte des Spielprofils (``--game``, sonst ``game`` aus config.yml) als Parser-Defaults.

    So gelten sie hier und im SignalHub-ConfigParser, und CLI-Argumente haben weiter Vorrang.
    """
    args = vars(parser.parse_args())
    cfg = load_config(args["cfg"])
    name = args["game"] or cfg.get("game")
    if not name:
        return
    try:
        parser.set_defaults(**profile_overrides(cfg, "game_profiles", name))
    except ValueError as exc:
        parser.error(str(exc))


def resolve_config(parser: argparse.ArgumentParser) -> dict[str, Any]:
    """Lädt config.yml + CLI-Overrides genau wie SignalHubs ConfigParser (für die Modulauswahl)."""
    args = vars(parser.parse_args())
    cfg = load_config(args["cfg"])
    for key, value in args.items():
        if value is not None:
            set_nested(cfg, key, value)
    return cfg


def build_modules(cfg: dict[str, Any], config_parser: ConfigParser) -> list:
    """Modulreihenfolge je nach ``app`` und ``mode`` (siehe README).

    Im Replay fehlt das ``CameraModule``; der ``PoseDetector`` bleibt in der Liste, weil
    SignalHub ihn durch ``Replay`` ersetzt (sein ``start()`` – Modell laden – entfällt dann).
    """
    mode = cfg.get("mode", "none")
    modules: list = [config_parser]
    if mode != "replay":
        modules.append(CameraModule())
    modules.append(PoseDetector())
    modules.append(Preprocessor())
    modules.append(LocomotionModule())
    if cfg.get("app") == "collect":
        modules.append(DataCollector())
    modules.append(Overlay())
    return modules


def main() -> int:
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s", force=True
    )
    # SignalHub löst relative Pfade (z. B. recorder.file) ab dem Arbeitsverzeichnis auf,
    # PoseFighter ab dem Projektordner – beides gleichziehen.
    os.chdir(PROJECT_ROOT)
    parser = build_parser()
    config_parser = ConfigParser(parser)  # registriert --cfg
    parser.set_defaults(cfg=str(PROJECT_ROOT / "config.yml"))
    apply_game_profile(parser)
    cfg = resolve_config(parser)
    log.info("Starte app=%s mode=%s game=%s", cfg.get("app"), cfg.get("mode"), cfg.get("game"))
    modules = build_modules(cfg, config_parser)
    Engine(modules=modules, signals={}).run({})
    return 0


if __name__ == "__main__":
    sys.exit(main())
