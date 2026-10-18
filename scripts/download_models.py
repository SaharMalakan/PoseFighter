"""Lädt die MediaPipe-Pose-Landmarker-Modelle nach models/ (nur fehlende) und prüft sie.

Aufruf: ``uv run python scripts/download_models.py [--force]``
"""

from __future__ import annotations

import argparse
import hashlib
import ssl
import sys
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

from posefighter.paths import PROJECT_ROOT

BASE_URL = "https://storage.googleapis.com/mediapipe-models/pose_landmarker"

# Mindestgrößen (Bytes) als Plausibilitätsprüfung gegen abgebrochene Downloads/HTML-Fehlerseiten.
MODELS: dict[str, int] = {
    "lite": 3_000_000,
    "full": 6_000_000,
    "heavy": 20_000_000,
}


def model_url(name: str) -> str:
    """URL des float16-Modells ``pose_landmarker_<name>.task``."""
    return f"{BASE_URL}/pose_landmarker_{name}/float16/latest/pose_landmarker_{name}.task"


def model_path(name: str, model_dir: Path | None = None) -> Path:
    """Lokaler Pfad eines Modells."""
    return (model_dir or PROJECT_ROOT / "models") / f"pose_landmarker_{name}.task"


def check_model(path: Path, min_size: int) -> str | None:
    """Gibt eine Fehlermeldung zurück oder ``None``, wenn die Datei plausibel ist."""
    if not path.exists():
        return "fehlt"
    size = path.stat().st_size
    if size < min_size:
        return f"zu klein ({size} Bytes, erwartet >= {min_size})"
    if not zipfile.is_zipfile(path):  # .task-Bundles sind ZIP-Archive mit TFLite-Modellen
        return "kein gültiges .task-Bundle (ZIP)"
    return None


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _open(url: str):
    """Öffnet die URL; scheitert die Zertifikatsprüfung am Windows-Speicher, dann mit certifi.

    Windows lädt Root-Zertifikate erst bei Bedarf nach, die uv-Python (OpenSSL) löst das
    nicht aus. certifi kommt als Abhängigkeit von MediaPipe mit.
    """
    try:
        return urllib.request.urlopen(url, timeout=60)
    except urllib.error.URLError as exc:
        if not isinstance(exc.reason, ssl.SSLCertVerificationError):
            raise
        import certifi

        ctx = ssl.create_default_context(cafile=certifi.where())
        return urllib.request.urlopen(url, timeout=60, context=ctx)


def download(url: str, dest: Path) -> None:
    """Lädt atomar herunter (erst .part, dann umbenennen)."""
    tmp = dest.with_suffix(dest.suffix + ".part")
    with _open(url) as resp, tmp.open("wb") as f:
        while chunk := resp.read(1 << 20):
            f.write(chunk)
    tmp.replace(dest)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true", help="vorhandene Modelle neu laden")
    args = parser.parse_args()

    model_dir = PROJECT_ROOT / "models"
    model_dir.mkdir(exist_ok=True)
    lines = []
    ok = True
    for name, min_size in MODELS.items():
        path = model_path(name, model_dir)
        if args.force or check_model(path, min_size) is not None:
            print(f"[{name}] lade {model_url(name)} ...")
            try:
                download(model_url(name), path)
            except OSError as exc:
                print(f"[{name}] FEHLER beim Download: {exc}")
                ok = False
                continue
        else:
            print(f"[{name}] vorhanden, übersprungen")
        problem = check_model(path, min_size)
        if problem:
            print(f"[{name}] FEHLER: {path.name} {problem}")
            ok = False
            continue
        size = path.stat().st_size
        digest = sha256(path)
        print(f"[{name}] OK  {size / 1e6:6.2f} MB  sha256={digest[:16]}…")
        lines.append(f"{path.name}  {size}  {digest}")

    if lines:
        (model_dir / "checksums.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
