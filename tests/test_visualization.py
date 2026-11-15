"""Rauchtest: Visualisierung auf einem kleinen synthetischen Datensatz (Agg, ohne Fenster)."""

from synthetic_clips import make_clip, write_clip

from posefighter.visualization import main


def test_visualization_writes_figures(tmp_path):
    raw = tmp_path / "raw"
    idx = 0
    for action, n in (("punch", 3), ("kick", 2), ("jump", 2)):
        for _ in range(n):
            write_clip(raw, make_clip(action), idx)
            idx += 1
    for direction, variant in ((1, "forward_tap"), (-1, "back_hold")):
        clip = make_clip("lean", act_s=0.25 if "tap" in variant else 1.5, direction=direction)
        clip.meta.update(
            variant=variant, lean_dir=variant.split("_")[0], lean_type=variant.split("_")[1]
        )
        write_clip(raw, clip, idx)
        idx += 1
    out = tmp_path / "figures"
    assert (
        main(["--raw", str(raw), "--out", str(out), "--annotations", str(tmp_path / "a.csv")]) == 0
    )
    names = {p.name for p in out.glob("*.png")}
    assert {"dataset_stats.png", "class_punch_timeseries.png", "class_punch_montage.png"} <= names
    assert {
        "locomotion_offsets.png",
        "locomotion_lean.png",
        "locomotion_false_triggers.png",
    } <= names
