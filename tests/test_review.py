"""Review-Tool ohne Fenster: Darstellung und Tastenlogik."""

from synthetic_clips import make_clip, write_clip

from posefighter.core.annotations import load_annotations
from posefighter.core.segmentation import SegmentationConfig
from posefighter.dataset_index import suspicious
from posefighter.review import KEY_ENTER, KEY_LEFT, KEY_RIGHT, ReviewApp, collect_items


def _app(tmp_path):
    raw = tmp_path / "raw"
    write_clip(raw, make_clip("punch"), 0)
    write_clip(raw, make_clip("jump", act_s=0.6), 1)
    items = collect_items(raw)
    return ReviewApp(items, tmp_path / "annotations.csv"), raw


def test_render_and_navigation(tmp_path):
    app, _ = _app(tmp_path)
    assert len(app.items) == 2
    img = app.render()
    assert img.shape == (800, 1280, 3)
    app.handle_key(KEY_RIGHT)
    app.handle_key(ord("D"))
    assert app.frame == 11
    app.handle_key(KEY_LEFT)
    assert app.frame == 10
    app.handle_key(ord(" "))
    assert app.playing
    app.tick()
    assert app.frame == 11


def test_set_onset_offset_accept_and_reject(tmp_path):
    app, _ = _app(tmp_path)
    ann_path = tmp_path / "annotations.csv"
    app.handle_key(ord("u"))  # automatische Werte übernehmen → sofort gespeichert
    anns = load_annotations(ann_path)
    (ann,) = anns.values()
    assert ann.onset_frame == ann.auto_onset >= 0 and ann.status == "pending"
    app.frame = 33
    app.handle_key(ord("i"))
    app.frame = 47
    app.handle_key(ord("]"))
    app.handle_key(KEY_ENTER)  # annehmen → nächster Clip
    assert app.index == 1
    app.handle_key(ord("x"))  # ablehnen
    anns = load_annotations(ann_path)
    first, second = sorted(anns.values(), key=lambda a: a.clip_id)
    assert (first.status, first.onset_frame, first.offset_frame) == ("accepted", 33, 47)
    assert second.status == "rejected" and second.auto_onset >= 0
    assert first.updated_at
    assert app.handle_key(ord("q")) is False


def test_accept_without_edits_uses_auto(tmp_path):
    app, _ = _app(tmp_path)
    app.handle_key(ord("y"))
    (ann,) = [a for a in load_annotations(tmp_path / "annotations.csv").values()]
    assert ann.status == "accepted" and ann.onset_frame == ann.auto_onset >= 0


def test_suspicious_lists_missing_onset_and_odd_duration(tmp_path):
    raw = tmp_path / "raw"
    for i in range(5):
        write_clip(raw, make_clip("lean"), i)
    write_clip(raw, make_clip("lean", act_s=2.0), 5)
    write_clip(raw, make_clip("stand"), 6)  # keine Bewegung → kein Onset
    df = suspicious(raw, SegmentationConfig(), tmp_path / "annotations.csv")
    reasons = dict(zip(df["clip_id"], df["reason"], strict=True))
    assert set(reasons) == {"P98_s_0005_lean", "P98_s_0006_stand"}
    assert "Dauer untypisch" in reasons["P98_s_0005_lean"]
    assert reasons["P98_s_0006_stand"] == "kein Onset"


def test_only_pending_filter(tmp_path):
    app, raw = _app(tmp_path)
    app.handle_key(ord("y"))
    anns = load_annotations(tmp_path / "annotations.csv")
    pending = collect_items(raw, only_pending=True, annotations=anns)
    assert len(pending) == 1 and "jump" in pending[0].clip_id
    assert len(collect_items(raw, label="punch")) == 1
