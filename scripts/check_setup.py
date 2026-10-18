"""Setup-Check und Benchmark für PoseFighter.

Aufrufe:
    uv run python scripts/check_setup.py --no-camera        # Importe, Versionen, Modelle, Rechte
"""

from __future__ import annotations

import argparse
import contextlib
import importlib
import importlib.metadata as md
import platform
import sys
import tempfile
from collections.abc import Callable
from pathlib import Path

import numpy as np
from download_models import MODELS, check_model, model_path

from posefighter.config import load_config
from posefighter.paths import PROJECT_ROOT, resolve_path

# --------------------------------------------------------------------------------------
# Hilfen für die Ausgabe
# --------------------------------------------------------------------------------------


class Report:
    """Sammelt Prüfergebnisse und gibt sie als Tabelle aus."""

    def __init__(self) -> None:
        self.failed = 0

    def check(self, name: str, fn: Callable[[], str]) -> None:
        try:
            detail = fn()
            print(f"  OK      {name:<28} {detail}")
        except Exception as exc:  # jeder Fehler soll im Bericht landen, nicht abbrechen
            self.failed += 1
            print(f"  FEHLER  {name:<28} {type(exc).__name__}: {exc}")


# --------------------------------------------------------------------------------------
# --no-camera
# --------------------------------------------------------------------------------------


def _arch() -> str:
    machine = platform.machine()
    if machine.upper() not in ("AMD64", "X86_64"):
        raise RuntimeError(f"{machine}: MediaPipe hat keine Wheels für diese Architektur")
    return f"{machine}, Python {platform.python_version()} ({sys.executable})"


def _project_location() -> str:
    if any("onedrive" in part.lower() for part in PROJECT_ROOT.parts):
        raise RuntimeError(f"{PROJECT_ROOT} liegt auf OneDrive (Sync-Konflikte mit .venv/data)")
    return str(PROJECT_ROOT)


def _version(module: str, attr: str = "__version__") -> Callable[[], str]:
    def fn() -> str:
        mod = importlib.import_module(module)
        version = getattr(mod, attr, None)
        if version is None:
            version = md.version(module)
        return f"{version}  ({Path(mod.__file__).parent})"

    return fn


def _qt() -> str:
    from PyQt5.QtCore import PYQT_VERSION_STR, QT_VERSION_STR

    return f"PyQt {PYQT_VERSION_STR}, Qt {QT_VERSION_STR}"


def _signalhub() -> str:
    import SignalHub

    return f"{md.version('signalhub')}  ({Path(SignalHub.__file__).parent})"


def _opencv_single() -> str:
    dists = []
    for name in ("opencv-python", "opencv-contrib-python", "opencv-python-headless"):
        with contextlib.suppress(md.PackageNotFoundError):
            dists.append(f"{name}=={md.version(name)}")
    if len(dists) != 1:
        raise RuntimeError(f"genau eine OpenCV-Distribution erwartet, gefunden: {dists}")
    return dists[0]


def _model(name: str, min_size: int) -> Callable[[], str]:
    def fn() -> str:
        cfg = load_config()
        path = model_path(name, resolve_path(cfg.get("pose", {}).get("model_dir", "models")))
        problem = check_model(path, min_size)
        if problem:
            raise RuntimeError(f"{path.name} {problem} – scripts/download_models.py ausführen")
        return f"{path.name}  {path.stat().st_size / 1e6:.2f} MB"

    return fn


def _config() -> str:
    cfg = load_config()
    labels = cfg.get("labels") or []
    if not labels:
        raise RuntimeError("config.yml enthält keine labels")
    return f"config.yml geladen, {len(labels)} Labels: {', '.join(labels)}"


def _data_writable() -> str:
    cfg = load_config()
    out_dir = resolve_path(cfg.get("collect", {}).get("out_dir", "data/raw"))
    out_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=out_dir, prefix=".write_test_", delete=True) as f:
        f.write(b"ok")
    return f"{out_dir} beschreibbar"


def _mediapipe_smoke() -> str:
    """Erzeugt den PoseLandmarker (full) und rechnet ein schwarzes Bild – prüft die C-Bibliothek."""
    import time

    import mediapipe as mp
    from mediapipe.tasks.python import BaseOptions, vision

    path = model_path("full", PROJECT_ROOT / "models")
    options = vision.PoseLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(path)),
        running_mode=vision.RunningMode.VIDEO,
        num_poses=1,
    )
    t0 = time.perf_counter()
    with vision.PoseLandmarker.create_from_options(options) as landmarker:
        t1 = time.perf_counter()
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.zeros((360, 640, 3), np.uint8))
        result = landmarker.detect_for_video(image, 0)
        t2 = time.perf_counter()
    return (
        f"Laden {1000 * (t1 - t0):.0f} ms, Inferenz {1000 * (t2 - t1):.0f} ms, "
        f"{len(result.pose_landmarks)} Posen (schwarzes Bild)"
    )


def run_no_camera() -> int:
    report = Report()
    print("Systemprüfung ohne Kamera:")
    report.check("Architektur/Python", _arch)
    report.check("Projektordner", _project_location)
    report.check("mediapipe", _version("mediapipe"))
    report.check("cv2", _version("cv2"))
    report.check("OpenCV-Distribution", _opencv_single)
    report.check("numpy", _version("numpy"))
    report.check("PyYAML", _version("yaml"))
    report.check("SignalHub", _signalhub)
    report.check("PyQt5", _qt)
    report.check("matplotlib", _version("matplotlib"))
    report.check("pandas", _version("pandas"))
    for name, min_size in MODELS.items():
        report.check(f"Modell {name}", _model(name, min_size))
    report.check("Konfiguration", _config)
    report.check("Schreibrechte data/", _data_writable)
    report.check("MediaPipe-Rauchtest", _mediapipe_smoke)
    print(
        f"\n{'Alles OK.' if report.failed == 0 else f'{report.failed} Prüfung(en) fehlgeschlagen.'}"
    )
    return 0 if report.failed == 0 else 1


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("--no-camera", action="store_true", help="Prüfungen ohne Kamera")
    args = parser.parse_args()

    if args.no_camera:
        return run_no_camera()
    parser.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
