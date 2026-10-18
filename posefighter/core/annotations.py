"""Review-Ergebnisse in ``data/annotations.csv`` (die Rohdaten bleiben unverändert).

Eine Zeile pro Clip (``cue_index = -1``) bzw. pro Cue einer Sequenz. Spalten:
``clip_id, cue_index, status (pending|accepted|rejected), auto_onset, auto_offset,
onset_frame, offset_frame, comment, updated_at``. Frames sind Indizes im Clip, -1 = leer.
"""

from __future__ import annotations

import csv
import os
from dataclasses import asdict, dataclass, fields
from datetime import datetime
from pathlib import Path

from posefighter.paths import PROJECT_ROOT

DEFAULT_PATH = PROJECT_ROOT / "data" / "annotations.csv"
STATUSES = ("pending", "accepted", "rejected")


@dataclass
class Annotation:
    clip_id: str
    cue_index: int = -1
    status: str = "pending"
    auto_onset: int = -1
    auto_offset: int = -1
    onset_frame: int = -1
    offset_frame: int = -1
    comment: str = ""
    updated_at: str = ""

    @property
    def key(self) -> tuple[str, int]:
        return self.clip_id, self.cue_index


FIELDS = [f.name for f in fields(Annotation)]


def load_annotations(path: Path | None = None) -> dict[tuple[str, int], Annotation]:
    """Alle Annotationen, Schlüssel ``(clip_id, cue_index)``."""
    path = Path(path or DEFAULT_PATH)
    if not path.exists():
        return {}
    out: dict[tuple[str, int], Annotation] = {}
    with path.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            ann = Annotation(
                clip_id=row["clip_id"],
                cue_index=int(row.get("cue_index") or -1),
                status=row.get("status") or "pending",
                auto_onset=int(row.get("auto_onset") or -1),
                auto_offset=int(row.get("auto_offset") or -1),
                onset_frame=int(row.get("onset_frame") or -1),
                offset_frame=int(row.get("offset_frame") or -1),
                comment=row.get("comment") or "",
                updated_at=row.get("updated_at") or "",
            )
            out[ann.key] = ann
    return out


def save_annotations(anns: dict[tuple[str, int], Annotation], path: Path | None = None) -> None:
    """Schreibt atomar (temporäre Datei + Umbenennen) – nach jeder Änderung aufrufen."""
    path = Path(path or DEFAULT_PATH)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".csv.tmp")
    with tmp.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        for key in sorted(anns):
            writer.writerow(asdict(anns[key]))
    os.replace(tmp, path)


def touch(ann: Annotation) -> Annotation:
    ann.updated_at = datetime.now().isoformat(timespec="seconds")
    return ann


def review_status(anns: dict[tuple[str, int], Annotation], clip_id: str) -> str:
    """Zusammengefasster Review-Status eines Clips (über alle Cues)."""
    states = [a.status for (cid, _), a in anns.items() if cid == clip_id]
    if not states or "pending" in states:
        return "pending"
    if all(s == "accepted" for s in states):
        return "accepted"
    if all(s == "rejected" for s in states):
        return "rejected"
    return "mixed"
