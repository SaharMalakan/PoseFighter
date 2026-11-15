"""CLI: Clips ansehen, annehmen/ablehnen, Onset/Offset korrigieren (OpenCV-Fenster, ohne SignalHub).

    uv run python -m posefighter.review [--participant P01] [--label punch] [--only-pending]
    uv run python -m posefighter.review --list data/suspicious.csv   # nur auffällige

Tasten:
    Leertaste      Play/Pause
    ← / →  (a/d)   Frame zurück/vor   (A/D: 10 Frames)
    [ / ]  (i/o)   Onset/Offset auf aktuellen Frame setzen
    Enter / y      annehmen (ohne gesetzte Werte: automatische übernehmen) → nächster
    x              ablehnen → nächster
    n / p          nächster/vorheriger Clip bzw. Cue
    u              automatische Werte übernehmen
    q / Esc        speichern und beenden
Klick in den Streifen springt zu diesem Frame. Jede Änderung wird sofort gespeichert.
"""

from __future__ import annotations

import argparse
import logging
import sys
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from posefighter.config import cfg_get, load_config
from posefighter.core.annotations import (
    DEFAULT_PATH,
    Annotation,
    load_annotations,
    save_annotations,
    touch,
)
from posefighter.core.clip_io import Clip, load_clip, load_meta
from posefighter.core.drawing import (
    CYAN,
    GREEN,
    GREY,
    ORANGE,
    RED,
    WHITE,
    YELLOW,
    CvCanvas,
    draw_skeleton,
    draw_text,
)
from posefighter.core.segmentation import CueWindow, Segment, SegmentationConfig, segment_window
from posefighter.paths import resolve_path

log = logging.getLogger(__name__)

KEY_LEFT, KEY_RIGHT = 2424832, 2555904  # cv2.waitKeyEx unter Windows
KEY_ENTER, KEY_ESC, KEY_SPACE = 13, 27, 32
WINDOW = "PoseFighter Review"
STATUS_COLORS = {"pending": GREY, "accepted": GREEN, "rejected": RED}


@dataclass
class Item:
    """Eine Review-Einheit: ganzer Clip oder ein Cue einer Sequenz."""

    path: Path
    clip_id: str
    win: CueWindow


def collect_items(
    raw_dir: Path,
    participant: str | None = None,
    label: str | None = None,
    only_pending: bool = False,
    annotations: dict | None = None,
) -> list[Item]:
    """Alle Review-Einheiten unter ``raw_dir`` (gefiltert)."""
    annotations = annotations or {}
    items: list[Item] = []
    for path in sorted(Path(raw_dir).rglob("*.npz")):
        try:
            meta = load_meta(path)
        except (ValueError, OSError, KeyError) as exc:
            log.warning("Übersprungen: %s (%s)", path.name, exc)
            continue
        if participant and meta.get("participant") != participant:
            continue
        # Fensterende (-1) wird beim Laden aufgelöst: Clipende bzw. nächster Cue
        if meta.get("mode") == "sequence":
            wins = [
                CueWindow(
                    i, c["label"], c.get("variant"), int(c["frame_idx"]), int(c["frame_idx"]), -1
                )
                for i, c in enumerate(meta.get("cues") or [])
            ]
        else:
            cue = meta.get("cue_frame")
            cue = int(cue) if cue is not None else -1
            wins = [CueWindow(-1, meta.get("label", ""), meta.get("variant"), cue, 0, -1)]
        for win in wins:
            if label and win.label != label:
                continue
            ann = annotations.get((meta["clip_id"], win.cue_index))
            if only_pending and ann is not None and ann.status != "pending":
                continue
            items.append(Item(path, meta["clip_id"], win))
    return items


class ReviewApp:
    """Zustand und Darstellung des Review-Tools (ohne Fenster testbar: render/handle_key)."""

    W, H, VIEW_H = 1280, 800, 560

    def __init__(
        self,
        items: list[Item],
        annotations_path: Path | None = None,
        seg_cfg: SegmentationConfig | None = None,
        mirror: bool = True,
        min_vis: float = 0.5,
    ) -> None:
        self.items = items
        self.annotations_path = Path(annotations_path or DEFAULT_PATH)
        self.anns = load_annotations(self.annotations_path)
        self.seg_cfg = seg_cfg or SegmentationConfig()
        self.mirror = mirror
        self.min_vis = min_vis
        self.index = 0
        self.frame = 0
        self.playing = False
        self._clip_cache: tuple[Path, Clip] | None = None
        self.clip: Clip | None = None
        self.win: CueWindow | None = None
        self.energy = np.zeros(0)
        self.seg: Segment | None = None
        if items:
            self.load(0)

    # ------------------------------------------------------------------ Laden

    def load(self, index: int) -> None:
        self.index = int(np.clip(index, 0, len(self.items) - 1))
        item = self.items[self.index]
        if self._clip_cache is None or self._clip_cache[0] != item.path:
            self._clip_cache = (item.path, load_clip(item.path))
        self.clip = self._clip_cache[1]
        n = len(self.clip)
        win = item.win
        if win.end < 0 or win.end > n:  # Ende = nächster Cue (Sequenz) bzw. Clipende
            cues = self.clip.meta.get("cues") or []
            has_next = win.cue_index >= 0 and win.cue_index + 1 < len(cues)
            end = int(cues[win.cue_index + 1]["frame_idx"]) if has_next else n
            win = CueWindow(win.cue_index, win.label, win.variant, win.cue_frame, win.start, end)
            item.win = win
        self.win = win
        self.energy, self.seg = segment_window(self.clip, win, self.seg_cfg)
        lo, _ = self.view_range()
        self.frame = lo
        self.playing = False

    def view_range(self) -> tuple[int, int]:
        """Angezeigter Frame-Bereich (Sequenz: ab 1,5 s vor dem Cue bis zum nächsten Cue)."""
        n = len(self.clip)
        if self.win.cue_index < 0:
            return 0, n
        t = self.clip.t_ms
        lo = int(np.searchsorted(t, t[self.win.cue_frame] - 1500))
        return lo, min(self.win.end, n)

    def annotation(self) -> Annotation:
        key = (self.items[self.index].clip_id, self.win.cue_index)
        ann = self.anns.get(key)
        if ann is None:
            ann = Annotation(clip_id=key[0], cue_index=key[1])
            self.anns[key] = ann
        ann.auto_onset = self.seg.onset if self.seg else -1
        ann.auto_offset = self.seg.offset if self.seg else -1
        return ann

    def save(self) -> None:
        save_annotations(self.anns, self.annotations_path)

    # ------------------------------------------------------------------ Tasten

    def handle_key(self, key: int) -> bool:
        """Verarbeitet eine Taste. ``False`` = beenden."""
        if key < 0:
            return True
        ch = chr(key) if 0 <= key < 256 else ""
        lo, hi = self.view_range()
        ann = self.annotation()
        if key in (KEY_ESC,) or ch == "q":
            self.save()
            return False
        if key == KEY_SPACE:
            self.playing = not self.playing
        elif key == KEY_LEFT or ch in ("a", "A"):
            self.playing = False
            self.frame = max(lo, self.frame - (10 if ch == "A" else 1))
        elif key == KEY_RIGHT or ch in ("d", "D"):
            self.playing = False
            self.frame = min(hi - 1, self.frame + (10 if ch == "D" else 1))
        elif ch in ("[", "i"):
            ann.onset_frame = self.frame
            self.save_change(ann)
        elif ch in ("]", "o"):
            ann.offset_frame = self.frame
            self.save_change(ann)
        elif ch == "u":
            ann.onset_frame, ann.offset_frame = ann.auto_onset, ann.auto_offset
            self.save_change(ann)
        elif key == KEY_ENTER or ch == "y":
            if ann.onset_frame < 0 and ann.offset_frame < 0:
                ann.onset_frame, ann.offset_frame = ann.auto_onset, ann.auto_offset
            ann.status = "accepted"
            self.save_change(ann)
            self.next()
        elif ch == "x":
            ann.status = "rejected"
            self.save_change(ann)
            self.next()
        elif ch == "n":
            self.next()
        elif ch == "p":
            self.load(self.index - 1)
        return True

    def save_change(self, ann: Annotation) -> None:
        touch(ann)
        self.save()

    def next(self) -> None:
        if self.index + 1 < len(self.items):
            self.load(self.index + 1)

    def tick(self) -> None:
        """Ein Wiedergabeschritt (Endlosschleife im Anzeigebereich)."""
        if self.playing:
            lo, hi = self.view_range()
            self.frame = lo if self.frame + 1 >= hi else self.frame + 1

    def click(self, x: int, y: int) -> None:
        """Klick in den Streifen → Frame wählen."""
        if y < self.VIEW_H:
            return
        lo, hi = self.view_range()
        x0, x1 = 60, self.W - 20
        frac = (np.clip(x, x0, x1) - x0) / (x1 - x0)
        self.frame = round(float(lo + frac * (hi - 1 - lo)))
        self.playing = False

    # ------------------------------------------------------------------ Darstellung

    def render(self) -> np.ndarray:
        img = np.full((self.H, self.W, 3), 28, np.uint8)
        if not self.items:
            draw_text(CvCanvas(img), "Keine Clips gefunden.", (40, 80), 1.2, WHITE, 2)
            return img
        self._render_view(img[: self.VIEW_H])
        self._render_strip(img[self.VIEW_H :])
        return img

    def _render_view(self, view: np.ndarray) -> None:
        clip, f = self.clip, self.frame
        meta = clip.meta
        size = meta.get("image_size") or [1280, 720]
        scale = min(self.W / size[0], (self.VIEW_H - 70) / size[1])
        w, h = int(size[0] * scale), int(size[1] * scale)
        x0, y0 = (self.W - w) // 2, 60
        sub = view[y0 : y0 + h, x0 : x0 + w]
        sub[:] = 15
        canvas = CvCanvas(view)
        if clip.valid[f]:
            draw_skeleton(
                CvCanvas(sub), clip.lm_img[f], (w, h), self.mirror, self.min_vis, scale=h / 720
            )
        else:
            draw_text(CvCanvas(sub), "keine Pose", (20, 40), 1.0, ORANGE, 2)
        ann = self.annotation()
        win = self.win
        head = f"{self.index + 1}/{len(self.items)}   {meta['clip_id']}"
        if win.cue_index >= 0:
            head += f"   Cue {win.cue_index + 1}/{len(meta.get('cues') or [])}"
        draw_text(canvas, head, (12, 24), 0.6, WHITE, 1, False)
        label = win.label + (f" ({win.variant})" if win.variant else "")
        draw_text(canvas, label, (12, 52), 0.9, YELLOW, 2, False)
        status = ann.status.upper()
        draw_text(
            canvas, status, (self.W - 200, 52), 0.9, STATUS_COLORS.get(ann.status, GREY), 2, False
        )
        info = f"Frame {f}/{len(clip) - 1}   t = {clip.t_ms[f] / 1000:.2f} s"
        draw_text(canvas, info, (self.W - 330, 24), 0.6, WHITE, 1, False)
        if meta.get("status") == "auto_rejected":
            draw_text(
                canvas,
                f"automatisch abgelehnt: {meta.get('reject_reason', '')}",
                (x0 + 10, y0 + h - 14),
                0.6,
                ORANGE,
                1,
            )
        if f == win.cue_frame:
            draw_text(canvas, "CUE", (x0 + w - 80, y0 + 34), 0.9, YELLOW, 2)

    def _render_strip(self, strip: np.ndarray) -> None:
        canvas = CvCanvas(strip)
        lo, hi = self.view_range()
        x0, x1, top, bottom = 60, self.W - 20, 20, strip.shape[0] - 46
        energy = self.energy[lo:hi]
        thr = self.seg.threshold if self.seg else self.seg_cfg.min_threshold
        ymax = max(float(np.max(energy)) if len(energy) else 1.0, thr * 1.5, 0.5)

        def px(frame: int) -> int:
            return int(x0 + (frame - lo) / max(1, hi - 1 - lo) * (x1 - x0))

        def py(v: float) -> int:
            return int(bottom - min(v, ymax) / ymax * (bottom - top))

        cv2.rectangle(strip, (x0, top), (x1, bottom), (45, 45, 45), -1)
        ann = self.annotation()
        on = ann.onset_frame if ann.onset_frame >= 0 else ann.auto_onset
        off = ann.offset_frame if ann.offset_frame >= 0 else ann.auto_offset
        if on >= 0 and off >= on:
            cv2.rectangle(strip, (px(on), top), (px(off), bottom), (40, 70, 40), -1)
        pts = np.array([(px(lo + i), py(v)) for i, v in enumerate(energy)], np.int32)
        if len(pts) > 1:
            cv2.polylines(strip, [pts], False, WHITE, 2, cv2.LINE_AA)
        cv2.line(strip, (x0, py(thr)), (x1, py(thr)), GREY, 1)
        if self.win.cue_frame >= lo:
            cv2.line(
                strip, (px(self.win.cue_frame), top), (px(self.win.cue_frame), bottom), YELLOW, 2
            )
        for frame, color, thick in (
            (ann.auto_onset, CYAN, 1),
            (ann.auto_offset, CYAN, 1),
            (ann.onset_frame, GREEN, 3),
            (ann.offset_frame, GREEN, 3),
        ):
            if frame >= lo:
                cv2.line(strip, (px(frame), top), (px(frame), bottom), color, thick)
        cv2.line(strip, (px(self.frame), top - 6), (px(self.frame), bottom + 6), (255, 255, 255), 1)
        draw_text(canvas, f"{ymax:.1f}", (6, top + 12), 0.45, GREY, 1, False)
        draw_text(canvas, "Energie (Rumpflängen/s)", (x0 + 6, top + 16), 0.5, GREY, 1, False)
        legend = "Cue gelb · Auto cyan · gesetzt grün · Schwelle grau"
        draw_text(canvas, legend, (x1 - 430, top + 16), 0.5, GREY, 1, False)
        keys = (
            "Leer Play · ←/→ Frame · [ ] / i o Onset/Offset · Enter/y annehmen · x ablehnen · "
            "n/p · u Auto · q Ende"
        )
        draw_text(canvas, keys, (x0, strip.shape[0] - 14), 0.55, WHITE, 1, False)

    # ------------------------------------------------------------------ Fenster

    def run(self) -> None:
        cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)
        cv2.setMouseCallback(
            WINDOW, lambda ev, x, y, *_: self.click(x, y) if ev == cv2.EVENT_LBUTTONDOWN else None
        )
        fps = float(self.clip.meta.get("fps_measured") or 30.0) if self.items else 30.0
        delay = max(1, int(1000 / fps))
        try:
            while True:
                cv2.imshow(WINDOW, self.render())
                key = cv2.waitKeyEx(delay if self.playing else 30)
                if not self.handle_key(key):
                    break
                self.tick()
                if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:  # Fenster geschlossen
                    self.save()
                    break
        finally:
            cv2.destroyAllWindows()


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("--participant", help="nur diese Person, z. B. P01")
    parser.add_argument("--label", help="nur diese Klasse, z. B. punch")
    parser.add_argument("--only-pending", action="store_true", help="nur noch nicht bewertete")
    parser.add_argument("--raw", default=None, help="Rohdatenordner (Standard: collect.out_dir)")
    parser.add_argument("--annotations", default=None, help="annotations.csv (Standard: data/)")
    parser.add_argument("--list", default=None, help="nur diese Einheiten, z. B. suspicious.csv")
    args = parser.parse_args(argv)

    cfg = load_config()
    raw = resolve_path(args.raw or cfg_get(cfg, "collect.out_dir", "data/raw"))
    ann_path = resolve_path(args.annotations) if args.annotations else DEFAULT_PATH
    items = collect_items(
        raw, args.participant, args.label, args.only_pending, load_annotations(ann_path)
    )
    if args.list:
        keep = pd.read_csv(resolve_path(args.list))
        keys = set(zip(keep["clip_id"], keep["cue_index"].astype(int), strict=True))
        items = [it for it in items if (it.clip_id, it.win.cue_index) in keys]
    print(f"{len(items)} Einheiten zum Review in {raw}")
    if not items:
        return 0
    app = ReviewApp(
        items,
        ann_path,
        SegmentationConfig.from_config(cfg),
        mirror=bool(cfg_get(cfg, "camera.mirror", True)),
        min_vis=float(cfg_get(cfg, "preprocessing.min_visibility", 0.5)),
    )
    app.run()
    done = sum(1 for a in app.anns.values() if a.status != "pending")
    print(f"Gespeichert: {ann_path} ({done} bewertet)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
