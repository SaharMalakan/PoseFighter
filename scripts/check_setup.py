"""Setup-Check und Benchmark für PoseFighter.

Aufrufe:
    uv run python scripts/check_setup.py --no-camera        # Importe, Versionen, Modelle, Rechte
    uv run python scripts/check_setup.py --list-cameras     # Indizes 0..5 (DSHOW), Auflösung, FPS
    uv run python scripts/check_setup.py --snapshot         # debug/snapshot.png mit Skelett
    uv run python scripts/check_setup.py --benchmark [--frames 200] [--static bild.png]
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


# --------------------------------------------------------------------------------------
# --list-cameras
# --------------------------------------------------------------------------------------


def run_list_cameras(max_index: int, backend: str) -> int:
    """Testet die Indizes 0..max_index und misst die tatsächlich gelieferte Bildrate."""
    import time

    from posefighter.core.camera import CameraConfig, CameraError, open_capture

    cfg = load_config()
    want = cfg.get("camera", {})
    print(
        f"Kameras ({backend}, angefragt {want.get('width')}x{want.get('height')}"
        f"@{want.get('fps')}, MJPG={want.get('mjpg')}):"
    )
    found = 0
    for index in range(max_index + 1):
        cam_cfg = CameraConfig.from_dict({**want, "device_index": index, "backend": backend})
        try:
            cap, info = open_capture(cam_cfg)
        except CameraError:
            print(f"  [{index}] –")
            continue
        try:
            # read() statt grab(): bei DirectShow kehrt grab() sofort zurück (No-Op).
            n, t0, t_first, t_last, image = 0, time.perf_counter(), None, None, None
            while time.perf_counter() - t0 < 2.5:
                ok, img = cap.read()
                if ok:
                    n, image, t_last = n + 1, img, time.perf_counter()
                    t_first = t_first or t_last
            measured = (n - 1) / (t_last - t_first) if n > 2 else 0.0
            shape = f"{image.shape[1]}x{image.shape[0]}" if image is not None else "kein Bild"
        finally:
            cap.release()
        found += 1
        print(
            f"  [{index}] gemeldet {info.actual_size[0]}x{info.actual_size[1]}"
            f"@{info.actual_fps:.0f} FourCC {info.fourcc}  |  Bild {shape}, "
            f"gemessen {measured:.1f} FPS"
        )
    return 0 if found else 1


# --------------------------------------------------------------------------------------
# --snapshot
# --------------------------------------------------------------------------------------


def run_snapshot(out: Path, warmup_s: float) -> int:
    """Gespiegeltes Kamerabild mit Skelett und Statuszeile nach ``out`` (zum Selbstansehen)."""
    import time

    import cv2

    from posefighter.core.camera import Camera, CameraConfig
    from posefighter.core.drawing import CvCanvas, draw_skeleton
    from posefighter.core.person_select import PersonSelector, PersonSelectorConfig
    from posefighter.core.pose_estimator import PoseEstimator, PoseEstimatorConfig, classify_status

    cfg = load_config()
    cam_cfg = CameraConfig.from_dict(cfg.get("camera"))
    mirror = bool(cfg.get("camera", {}).get("mirror", True))
    min_vis = float(cfg.get("preprocessing", {}).get("min_visibility", 0.5))
    estimator = PoseEstimator(
        PoseEstimatorConfig.from_dict(cfg.get("pose")),
        PersonSelector(PersonSelectorConfig.from_dict(cfg.get("person"))),
    )
    frame, pose = None, None
    with Camera(cam_cfg) as cam:
        t0 = time.perf_counter()
        # Belichtung einschwingen lassen und das Pose-Tracking „anlaufen“ lassen
        while time.perf_counter() - t0 < warmup_s or frame is None:
            new = cam.read(1.0)
            if new is not None:
                frame = new
                pose = estimator.process(frame.image, frame.ts_ns, frame.idx)
            elif time.perf_counter() - t0 > warmup_s + 3:
                print("FEHLER: Kamera liefert keine Bilder")
                return 1
        info = cam.info
    estimator.close()

    status, missing = classify_status(pose, min_vis)
    view = cv2.flip(frame.image, 1) if mirror else frame.image.copy()
    h, w = view.shape[:2]
    if pose.valid:
        draw_skeleton(CvCanvas(view), pose.lm_img, (w, h), mirror, min_vis)
    body = {
        "ok": "ganzer Körper im Bild",
        "partial": f"NICHT ganz im Bild (fehlt: {', '.join(missing)})",
        "none": "KEINE Person erkannt",
    }[status]
    fourcc = info.fourcc if info else "?"
    status_line = (
        f"{body} | Personen {pose.num_poses} | Inferenz {pose.inference_ms:.0f} ms | "
        f"{w}x{h} {fourcc} | gespiegelt={mirror} | {time.strftime('%H:%M:%S')}"
    )
    cv2.rectangle(view, (0, h - 40), (w, h), (0, 0, 0), -1)
    cv2.putText(view, status_line, (10, h - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), view)
    print(f"Snapshot gespeichert: {out}\n  {status_line}")
    return 0


# --------------------------------------------------------------------------------------
# --benchmark
# --------------------------------------------------------------------------------------


def run_benchmark(frames: int, models: list[str], static: Path | None) -> int:
    """Headless: Kamera + Pose je Modell; Mittelwert/p95 von Intervall, Inferenz, Latenz."""
    import time

    import cv2

    from posefighter.core.camera import Camera, CameraConfig, Frame
    from posefighter.core.person_select import PersonSelector, PersonSelectorConfig
    from posefighter.core.pose_estimator import PoseEstimator, PoseEstimatorConfig
    from posefighter.core.timing import RollingStats

    cfg = load_config()
    cam = None
    still = None
    if static is not None:
        still = cv2.imread(str(static))
        if still is None:
            print(f"FEHLER: Bild {static} nicht lesbar")
            return 1
        source = f"Standbild {static.name} {still.shape[1]}x{still.shape[0]}"
    else:
        cam = Camera(CameraConfig.from_dict(cfg.get("camera")))
        info = cam.open()
        source = f"Kamera {info.actual_size[0]}x{info.actual_size[1]} {info.fourcc}"
    num_poses = cfg["pose"]["num_poses"]
    print(f"Benchmark: {frames} Bilder pro Modell, Quelle: {source}, num_poses={num_poses}")

    def next_frame(i: int) -> Frame | None:
        if still is not None:
            return Frame(still, time.perf_counter_ns(), i)
        return cam.read(1.0)

    rows = []
    try:
        for model in models:
            est = PoseEstimator(
                PoseEstimatorConfig.from_dict({**cfg["pose"], "model": model}),
                PersonSelector(PersonSelectorConfig.from_dict(cfg.get("person"))),
            )
            for i in range(20):  # Aufwärmen
                f = next_frame(i)
                if f is not None:
                    est.process(f.image, f.ts_ns, f.idx)
            interval, inference, latency = (
                RollingStats(frames),
                RollingStats(frames),
                RollingStats(frames),
            )
            n, valid, prev_ts = 0, 0, None
            t_start = time.perf_counter()
            for i in range(frames):
                f = next_frame(1000 + i)
                if f is None:
                    continue
                pose = est.process(f.image, f.ts_ns, f.idx)
                done = time.perf_counter_ns()
                latency.add((done - f.ts_ns) / 1e6)
                inference.add(pose.inference_ms)
                if prev_ts is not None and still is None:
                    interval.add((f.ts_ns - prev_ts) / 1e6)
                prev_ts = f.ts_ns
                n += 1
                valid += int(pose.valid)
            fps = n / (time.perf_counter() - t_start)
            est.close()
            rows.append((model, fps, interval, inference, latency, valid / max(n, 1)))
    finally:
        if cam is not None:
            cam.close()

    print(
        f"\n{'Modell':<7} {'FPS':>6} | {'Intervall ms':>15} | {'Inferenz ms':>15} | "
        f"{'Latenz ms':>15} | Person"
    )
    print(f"{'':<7} {'':>6} | {'mean    p95':>15} | {'mean    p95':>15} | {'mean    p95':>15} |")
    print("-" * 78)
    for model, fps, itv, inf, lat, det in rows:
        print(
            f"{model:<7} {fps:6.1f} | {itv.mean:7.1f} {itv.p95:7.1f} | "
            f"{inf.mean:7.1f} {inf.p95:7.1f} | {lat.mean:7.1f} {lat.p95:7.1f} | {100 * det:5.0f} %"
        )
    print(
        "\nLatenz = Capture-Zeitstempel (nach read()) bis Pose fertig. Intervall = Abstand der "
        "Kamerabilder\n(begrenzt die FPS, wenn die Kamera langsamer als die Inferenz ist)."
    )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("--no-camera", action="store_true", help="Prüfungen ohne Kamera")
    parser.add_argument("--list-cameras", action="store_true", help="Kamera-Indizes 0..5 testen")
    parser.add_argument(
        "--max-index", type=int, default=5, help="höchster Index für --list-cameras"
    )
    parser.add_argument("--backend", default="dshow", help="Backend für --list-cameras")
    parser.add_argument("--snapshot", action="store_true", help="debug/snapshot.png speichern")
    parser.add_argument("--out", type=Path, default=PROJECT_ROOT / "debug" / "snapshot.png")
    parser.add_argument("--warmup", type=float, default=2.0, help="Sekunden Einschwingzeit")
    parser.add_argument("--benchmark", action="store_true", help="Kamera + Pose je Modell messen")
    parser.add_argument("--frames", type=int, default=200, help="Bilder pro Modell (--benchmark)")
    parser.add_argument("--models", default="lite,full,heavy", help="Modelle für --benchmark")
    parser.add_argument("--static", type=Path, help="Standbild statt Kamera (reine Inferenz)")
    args = parser.parse_args()

    if args.no_camera:
        return run_no_camera()
    if args.list_cameras:
        return run_list_cameras(args.max_index, args.backend)
    if args.snapshot:
        return run_snapshot(args.out, args.warmup)
    if args.benchmark:
        return run_benchmark(args.frames, args.models.split(","), args.static)
    parser.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
