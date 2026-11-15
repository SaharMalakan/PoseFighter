# Datenformat (schema_version 1)

Gespeichert werden **nur Skelettkoordinaten, keine Bilder**. Personen sind pseudonym (P01, P02, …).
Rohdaten sind **unveränderlich**; Review-Ergebnisse stehen getrennt in `data/annotations.csv`.

## Verzeichnisse

```
data/
├─ raw/<participant>/<session_id>/<clip_id>.npz     ein Clip (Einzelaktion, Sequenz oder Frei-Aufnahme)
├─ raw/<participant>/<session_id>/session.json      Ablauf und Kontext der Session
├─ participants.csv                                 id, handedness, height_cm, notes (pseudonym)
├─ manifest.csv                                     Index aller Clips (wird neu erzeugt)
└─ annotations.csv                                  Review: Onset/Offset, angenommen/abgelehnt
```

- `session_id` = `YYYYMMDD-HHMMSS_<protocol>`, z. B. `20261019-143005_basis`
- `clip_id` = `<participant>_<session_id>_<idx:04d>_<label>[_<variant>]`, z. B. `P01_20261019-143005_basis_0007_lean_forward_tap`. `idx` zählt die Dateien der Session (Wiederholungen bekommen eine neue Nummer).

## NPZ-Datei

Laden mit `np.load(path, allow_pickle=False)` oder `posefighter.core.clip_io.load_clip(path)`.

| Feld | Typ | Inhalt |
|---|---|---|
| `lm_img` | `float32[T, 33, 5]` | x, y, z, visibility, presence. x/y normiert auf das **ungespiegelte** Kamerabild (0…1, kann bei Teilsicht außerhalb liegen), z in etwa im Maßstab von x (MediaPipe) |
| `lm_world` | `float32[T, 33, 3]` | Weltkoordinaten in Metern, Ursprung Hüftmitte (MediaPipe) |
| `t_ms` | `float64[T]` | Zeit relativ zum Clipstart, aus den Capture-Zeitstempeln (Abstände schwanken mit der Kamera-FPS) |
| `valid` | `bool[T]` | Person erkannt; sonst sind `lm_img`/`lm_world` NaN |
| `meta` | `str` (JSON) | Metadaten, siehe unten |

Landmark-Indizes: MediaPipe Pose (0 Nase, 7/8 Ohren, 11/12 Schultern, 13/14 Ellbogen, 15/16 Handgelenke, 23/24 Hüften, 25/26 Knie, 27/28 Knöchel, 29/30 Fersen, 31/32 Fußspitzen; ungerade = links, gerade = rechts, **anatomisch** aus Sicht der Person). Namen, Kanten und Links-rechts-Paare: `posefighter/core/landmarks.py`. Die Kamera steht seitlich (Profil): Die abgewandte Körperseite ist oft verdeckt (niedrige `visibility`), ihre Koordinaten sind von MediaPipe geschätzt.

### Metadaten (`meta`)

| Schlüssel | Bedeutung |
|---|---|
| `schema_version` | 1 (wird beim Laden geprüft) |
| `clip_id`, `participant`, `session_id`, `protocol`, `protocol_path` | Herkunft |
| `mode` | `clip` (Einzelaktion), `sequence` (lange Aufnahme mit Cues), `free` (Negativdaten) |
| `label`, `variant`, `rep`, `retry` | Klasse (`sequence` im Sequenz-Modus), Variante (z. B. `left`, `back_hold`), Wiederholung, Wiederholungsversuch nach Ablehnung |
| `lean_dir`, `lean_type` | nur Lehnen: `forward`/`back`, `tap`/`hold` |
| `instruction` | gezeigte Anweisung |
| `cue_frame`, `cue_t_ms` | Frame/Zeit des GO-Cues (Clip-Modus): davor Pre-Roll = Ruhe-Referenz |
| `cues` | Sequenz: Liste `{frame_idx, t_ms, label, variant}` |
| `prompts` | Frei-Modus: Liste `{frame_idx, t_ms, text}` |
| `pre_roll_s`, `duration_s`, `duration_recorded_s`, `fps_measured` | Soll- und Ist-Dauer, gemessene FPS |
| `image_size` | `[W, H]` des Kamerabilds (für die Aspektkorrektur nötig) |
| `mirrored_display` | Anzeige war gespiegelt (Daten sind immer ungespiegelt) |
| `camera` | Index, Backend, angefragte und tatsächliche Auflösung/FPS, FourCC |
| `pose_model`, `num_poses`, `mediapipe_version` | Pose-Modell |
| `calibration` | Kalibrierung der Session: `torso_len` (L0), `hip_y` (Standhöhe), `head_baseline` (Kopfversatz in der Kampfhaltung beim Kalibrieren, in Blickrichtung), `facing` (Blickrichtung beim Kalibrieren), `count` |
| `quality` | `valid_ratio`, `mean_key_visibility`, `max_gap_ms`, `feet_/hands_/torso_visibility` – je Links-rechts-Paar zählt die besser sichtbare Seite |
| `status`, `reject_reason` | `ok` oder `auto_rejected` (Grund, z. B. „Füße nicht im Bild“) |
| `detected_taps`, `detected_hold_s` | Lehnen/Sequenz: was die Laufsteuerung live erkannt hat (nach dem GO-Cue) |
| `frame_idx_range` | Kamera-Frame-Nummern (erster, letzter) |
| `created_at`, `git_commit`, `python_version`, `notes` | Reproduzierbarkeit, Notizen der Aufnahmeleitung |

## Koordinaten und Merkmale

Die Merkmale werden **nicht** gespeichert, sondern mit `posefighter.core.normalization.normalize_sequence()` aus den Rohdaten berechnet – live und offline mit denselben Funktionen:

- **Aspektkorrektur:** `x' = x · W/H`, `y' = y` (beide in Bildhöhen).
- **Rumpflänge L:** Abstand Schultermitte–Hüftmitte (aspektkorrigiert). Skala `L0` aus `meta.calibration.torso_len`.
- **Körperframe:** x zeigt in **Blickrichtung** der Person (vorne positiv), y nach oben. Dieselbe Bewegung ergibt dieselben Werte, egal ob die Person im Bild nach links oder rechts schaut; die Spiegelung der Anzeige spielt keine Rolle.
- `facing [T]`: Blickrichtung im ungespiegelten Bild (+1 = nach rechts, −1 = nach links), aus Nase vor Ohren und Zehen vor Ferse, mit Hysterese (`preprocessing.facing_threshold`) – wie live. Steht die Person nicht seitlich (Schulterbreite im Bild > `preprocessing.max_shoulder_width`), gilt die letzte eindeutige Richtung weiter.
- `joints_norm [T, J, 2]`: hüftzentriert, in Rumpflängen, x = Bild-x · `facing`, **y nach oben positiv**.
- `root_vel [T, 2]`: Hüftgeschwindigkeit in Rumpflängen/s (kausal, x vorwärts positiv, y nach oben positiv).
- `root_height [T]`: Hüfthöhe relativ zur Standhöhe in Rumpflängen (positiv = Sprung, negativ = Ducken).
- `head_offset [T]`: Kopfmitte (Ohren) minus Hüftmitte in Blickrichtung, in Rumpflängen (positiv = vorgelehnt), ohne Baseline.
- `ankle_lift [T]`: Höhenunterschied der Knöchel in Rumpflängen.

```python
from posefighter.core.clip_io import load_clip
from posefighter.core.normalization import normalize_sequence

clip = load_clip("data/raw/P01/…/P01_…_0003_punch_right.npz")
cal = clip.meta["calibration"]
f = normalize_sequence(
    clip.lm_img,
    clip.t_ms,
    clip.meta["image_size"],
    scale=cal["torso_len"],
    standing_hip_y=cal["hip_y"],
)
f["joints_norm"].shape  # (T, 23, 2)
```

## annotations.csv

Eine Zeile pro Clip (`cue_index = -1`) bzw. pro Cue einer Sequenz (`cue_index = 0, 1, …`).

| Spalte | Bedeutung |
|---|---|
| `clip_id`, `cue_index` | Schlüssel |
| `status` | `pending`, `accepted`, `rejected` |
| `auto_onset`, `auto_offset` | automatische Segmentierung (Frame-Index im Clip, -1 = keine) |
| `onset_frame`, `offset_frame` | im Review gesetzt (bei „annehmen“ ohne Änderung = automatisch) |
| `comment`, `updated_at` | Freitext, Zeitstempel der letzten Änderung |

## manifest.csv

Erzeugt von `uv run python -m posefighter.dataset_index` (und am Ende jeder Aufnahme):
`path, clip_id, participant, session_id, mode, label, variant, n_frames, duration_s, fps, valid_ratio, mean_key_visibility, status, review_status`.

## session.json

Protokoll (Name, Modus, vollständiger YAML-Inhalt), `reps_override`, Notizen, Start/Ende, `aborted`, Anzahl geplant/fertig, Zähler (`ok`, `auto_rejected`, `discarded` = verworfen, weil die Person das Bild verlassen hat), Kontext (Kamera, Pose-Modell, Konfigurationsauszug), alle Kalibrierungen und die Liste der Clips mit Status. Wird nach jedem Clip aktualisiert.

## Versionierung

Ändert sich das Format inkompatibel, wird `SCHEMA_VERSION` in `posefighter/core/clip_io.py` erhöht; `load_clip()` lehnt fremde Versionen ab.
