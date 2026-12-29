# PoseFighter

Ganzkörper-Steuerung für Kampfspiele mit Pose-Erkennung und neuronalen Netzen (HSD, Data Science & AI).
Eine normale Webcam steht seitlich zur Person (Profil) und erkennt per MediaPipe 33 Körperpunkte. Schlag, Tritt, Sprung, Ducken und Block erkennt später (Teil 2) ein neuronales Netz für Zeitreihen. Das Laufen vor/zurück steuert regelbasiert ein Vor-/Zurücklehnen des Oberkörpers („Head Lean“).
Teil 1 (dieses Repository) liefert Pose-Pipeline, Laufsteuerung, freihändige Datenaufnahme, Review und Visualisierung.

**Stand:** Teil 1 umgesetzt (M0–M7). Teil 2: Aktionsnetz mit echten Daten (P00, 2 Runden basis) trainiert; live zeigt es die erkannte Aktion groß im Bild. Teil C: `--app play` steuert Street Fighter 6 (Steuerung Modern, Standard) per Tastendruck, Street Fighter Alpha 3 (Capcom Arcade 2nd Stadium) mit `--game sfa3`; die SF6-Tasten sind im Spiel noch mit dem Tastentest zu prüfen. Im Spiel bestätigt das Netz das Laufen, und beide Hände über dem Kopf (1,5 s) schalten die Pause. Das Laufen ist mit aufgenommenen Clips geprüft, die Pause-Geste bisher nur an einer gezeichneten Figur, beides noch nicht im Spiel. Demo auf der KI-Con am 11.01.2027.

## Kurzanleitung

```powershell
# Live mit geführtem Check im Bild (Anweisung + Zähler) und erkannter Aktion rechts (Netz aus models/action/);
# Kamera links von dir: left, rechts: right
uv run python main.py --camera_side left
uv run python main.py --mode record --recorder.file record/lehnen.pickle   # mit Aufzeichnung
uv run python main.py --mode replay --recorder.file record/lehnen.pickle   # Replay (Menü Canvas → Locomotion)

# Aufnehmen: 3 Runden basis am Stück (je Runde eine Session, dazwischen 60 s Pause; Start/Stopp: Hand über den Kopf)
uv run python main.py --app collect --collect.participant P00 --collect.protocol protocols/basis.yml --collect.rounds 3 --camera_side left
uv run python main.py --app collect --collect.participant P01 --collect.protocol protocols/sequenz.yml --camera_side left --collect.notes "..."
uv run python main.py --app collect --collect.participant P01 --collect.protocol protocols/frei.yml --camera_side left --collect.notes "..."

# Review: nur auffällige Clips
uv run python -m posefighter.dataset_index --suspicious
uv run python -m posefighter.review --list data/suspicious.csv

# Training (Aktionsnetz → models/action/; Kennzahlen, Confusion Matrix, Klassen-Atlas → reports/action/)
# --compare: Fenster 0,5/0,8 s × Augmentation an/aus, je Session als Test; das beste lernt dann auf allen Daten
uv run python -m posefighter.dataset_index
uv run python -m posefighter.train --compare --atlas

# Training ohne echte Daten testen (synthetische Clips in data_synth/, Modell in models/action_synth/)
uv run python scripts/make_synthetic_recording.py --dataset data_synth
uv run python -m posefighter.dataset_index --raw data_synth/raw
uv run python -m posefighter.train --data data_synth --eval
```

## Spielen (Teil C)

```powershell
uv run python main.py --app play --camera_side left                # Street Fighter 6 (Standard)
uv run python main.py --app play --camera_side left --game sfa3    # Street Fighter Alpha 3 im Stadium
```

- **Street Fighter 6 einstellen:** Steuerung **Modern**, Tastatur auf Standard, **Keyboard Only Mode AN**. Für Steuerung Classic: `--game sf6_classic`.
- **Tastentest** (ohne Kamera, am besten im Trainingsmodus mit Eingabeanzeige): Befehl starten, innerhalb von 5 s ins Spiel klicken. Jede Aktion wird in der Konsole angesagt und einmal gesendet, alle 1,5 s eine. Ist das Spiel nicht vorne, bricht er ab. Andere Fenster mit dem Spielnamen im Titel (z. B. Browser-Tabs) vorher schließen.

```powershell
uv run python -m posefighter.core.action --keytest --game sf6
uv run python -m posefighter.core.action --keytest --table --game sf6    # nur die Tabelle, sendet nichts
```

- **Bildschirme** (Windows „Erweitern“, Win+P): Spiel auf den TV – Spielfenster anklicken, dann Win+Umschalt+Pfeil verschiebt es auf den anderen Bildschirm; danach im Spiel Vollbild/randlos. PoseFighter-Fenster auf den Laptop ziehen (die Position bleibt gespeichert).
- **Spiel anklicken**, damit es im Vordergrund ist – nur dann gehen Tasten raus (sonst rote Warnung „SPIEL NICHT IM VORDERGRUND“). Die echte Tastatur bleibt nutzbar (Menüs, Figurenwahl).
- **Belegung** je Spiel in `config.yml` unter `game_profiles:` (Tasten, Folgen, Fenstertitel, Seitenwechsel), Gemeinsames unter `keys:`. Das Profil gewinnt gegen gleichnamige Werte weiter oben in der Datei, CLI-Argumente gewinnen gegen das Profil. Schwellen unter `actions:`, Projektil-Timing: `keys.step_ms`.
- **F8** Spielerseite links/rechts („vor“ = zum Gegner), **F9** oder **beide Hände 1,5 s senkrecht über den Kopf** Pose-Eingabe Pause/weiter (Menüs; Balken über dem Spiel-Panel, danach 2 s Sperre). Bei Fokusverlust, ohne Person, F8, Pause und Beenden lässt PoseFighter alle Tasten los.
- Schlag/Tritt antippen, Sprung = hoch antippen, Ducken = runter halten, Block = zurück halten, Lehnen = laufen (sobald das Netz es bestätigt, bis dahin ist der Pfeil gedimmt), gedreht + Stoß = Hadouken.
- **Super:** gedreht bleiben, bis der Balken im Projektil-Hinweis voll ist („SUPER READY“, `projectile.charge_s` 0,8 s), dann stoßen. Danach lädt sie neu auf. `projectile.super: false` → immer Hadouken. Hadouken und Super laufen allein: Solange ist nur gedrückt, was in der Folge steht.

### Tasten je Spiel

Figur links, „vor“ = rechts. Schritte einer Folge sind mit Komma getrennt, `+` heißt gleichzeitig.

**Street Fighter 6, Modern** (`--game sf6`, Standard)

| Aktion | Taste | Name im Spiel |
| --- | --- | --- |
| VOR | d | vor |
| ZURÜCK | a | zurück |
| DUCKEN | s | runter |
| SPRINGEN | w | hoch |
| SCHLAG | j | Mittel |
| TRITT | k | Schwer |
| HADOUKEN | i | Spezial |
| SUPER | i+k | Spezial+Schwer |
| BLOCK | a | zurück |

**Street Fighter 6, Classic** (`--game sf6_classic`)

| Aktion | Taste | Name im Spiel |
| --- | --- | --- |
| VOR | d | vor |
| ZURÜCK | a | zurück |
| DUCKEN | s | runter |
| SPRINGEN | w | hoch |
| SCHLAG | i | Mittlerer Schlag |
| TRITT | k | Mittlerer Tritt |
| HADOUKEN | s, s+d, d+i | runter, runter+vor, vor+Mittlerer Schlag |
| SUPER | s, s+d, d, s, s+d, d+i | runter, runter+vor, vor, runter, runter+vor, vor+Mittlerer Schlag |
| BLOCK | a | zurück |

**Street Fighter Alpha 3 im Capcom Arcade 2nd Stadium** (`--game sfa3`)

| Aktion | Taste | Name im Spiel |
| --- | --- | --- |
| VOR | d | vor |
| ZURÜCK | a | zurück |
| DUCKEN | s | runter |
| SPRINGEN | w | hoch |
| SCHLAG | k | Mittlerer Schlag |
| TRITT | space | Mittlerer Tritt |
| HADOUKEN | s, s+d, d+k | runter, runter+vor, vor+Mittlerer Schlag |
| SUPER | s, s+d, d, s, s+d, d+k | runter, runter+vor, vor, runter, runter+vor, vor+Mittlerer Schlag |
| BLOCK | a | zurück |

### Automatischer Seitenwechsel (SF6)

PoseFighter liest das Spielbild klein mit (nur Pixel, nie Fokus, kein Overlay) und erkennt, ob **deine Figur** links oder rechts von der CPU steht: Farben deiner Figur (an jedem Rundenstart neu gelernt) + Bewegung (deine Figur bewegt sich mit den gesendeten Tasten). Laufen und Block drehen dann von selbst mit. Einstellungen in `config.yml` unter `side_auto:`, **der Schalter `side_auto.mode` steht aber im Spielprofil** (`game_profiles:`, SF6: `shadow`, SFA3: `off`).

```powershell
uv run python main.py --app play --camera_side left --side_auto.mode shadow   # nur anzeigen/loggen
uv run python main.py --app play --camera_side left --side_auto.mode on       # umschalten
uv run python -m posefighter.core.screen_side --test                          # Diagnose ohne Tasten
uv run python -m posefighter.core.screen_side --eval ..\Experimente\E2_ergebnisse\<Ordner>
```

Anzeige im Spiel-Panel: `SIDE AUTO ON · RIGHT` | `SIDE SHADOW → RIGHT` | `SIDE UNSURE` | `SIDE WAIT` (vor dem ersten Rundenstart) | `SIDE OFF (NO IMAGE) – F8`.

**Betreuer-Regeln:** Versus gegen CPU · Bühne **Training Stage** (bunte Bühnen → meist „unsicher“) · CPU-Figur mit anderer Farbe als die des Besuchers, nie dieselbe Figur · Tastatur = Spieler 1 · HDR aus · **F8 = Notknopf** (gilt immer als richtig).

---

## Installation (Windows 11, PowerShell)

```powershell
winget install --id=astral-sh.uv -e        # Python-/Paketmanager (danach neues Terminal öffnen)
winget install --id=Git.Git -e
uv python install 3.12
git clone <repo> C:\Users\<name>\PoseFighter  # NICHT auf OneDrive ablegen
cd C:\Users\<name>\PoseFighter
uv sync                                     # .venv mit allen Paketen (uv.lock)
uv run python scripts/download_models.py    # MediaPipe-Modelle nach models/
uv run python scripts/check_setup.py --no-camera
```

Hinweise: Nur Windows/AMD64 (MediaPipe hat keine ARM-Wheels). `pyproject.toml` erzwingt Windows-Wheels für PyQt5 und schließt `opencv-python` zugunsten von `opencv-contrib-python` aus (siehe `docs/entscheidungen.md`).

## Befehle

| Zweck | Befehl |
|---|---|
| Live-Ansicht (Skelett, HUD, Laufsteuerung) | `uv run python main.py` |
| Spielen (Tasten ans Spiel) | `uv run python main.py --app play --camera_side left [--game sf6\|sf6_classic\|sfa3]` |
| Tastentest im Spiel / nur Tabelle | `uv run python -m posefighter.core.action --keytest [--game sf6] [--table]` |
| Aufnahme Einzelclips | `uv run python main.py --app collect --collect.participant P01 --collect.protocol protocols/basis.yml --collect.notes "Raum A, Tageslicht, Hoodie, 3 m"` |
| Kurze Test-Aufnahme | `… --app collect --collect.participant P00 --collect.reps_override 2` |
| Aufnahme Sequenz (90 s, Cues) | `uv run python main.py --app collect --collect.participant P01 --collect.protocol protocols/sequenz.yml` |
| Aufnahme Negativdaten (60 s, frei) | `uv run python main.py --app collect --collect.participant P01 --collect.protocol protocols/frei.yml` |
| Pose aufzeichnen (für Replay) | `uv run python main.py --mode record --recorder.file record/test.pickle` |
| Replay ohne Kamera | `uv run python main.py --mode replay --recorder.file record/test.pickle` |
| Synthetische Demo-Aufnahme | `uv run python scripts/make_synthetic_recording.py` → dann Replay mit `record/synthetic.pickle` |
| Review (Onset/Offset, annehmen/ablehnen) | `uv run python -m posefighter.review [--participant P01] [--label punch] [--only-pending]` |
| Manifest + Übersicht | `uv run python -m posefighter.dataset_index` |
| Plots nach `reports/figures/` | `uv run python -m posefighter.visualization [--participant P01] [--status accepted]` |
| Setup-Check | `uv run python scripts/check_setup.py --no-camera` · `--list-cameras` · `--snapshot` · `--benchmark` |
| Tests / Lint | `uv run pytest` · `uv run ruff check .` · `uv run ruff format .` |

Häufige Optionen (Punktnotation überschreibt `config.yml`): `--camera.device_index 1`, `--camera.exposure -5`, `--pose.model lite|full|heavy`, `--pose.num_poses 2`, `--pose.roi_x 0.2 0.8`, `--locomotion.early_press true`, `--locomotion.enter_threshold 0.3` (ohne Netz-Bestätigung, sonst gilt `locomotion.net_confirm`), `--engine.speed 4`, `--overlay.replay_realtime false`.

## Tasten

**SignalHub-Fenster** (Live, Aufnahme, Replay):

| Taste | Funktion |
|---|---|
| Enter | Play/Pause |
| Leertaste / + | Einzelschritt (pausiert) |
| − | Schritt zurück (History, ca. 5 s) |
| 1 – 5 | Geschwindigkeit (5 = Echtzeit, Standard) |
| Esc | Beenden (Aufnahmen gehen nicht verloren) |

Menü **Layer**: camera, skeleton, locomotion, hud, debug, collector einzeln ein-/ausblenden (bleibt gespeichert). Menü **Canvas**: Fenster „Locomotion“ (Verlauf des Kopfversatzes d mit Schwellen und Klicks).

**Review-Tool:**

| Taste | Funktion |
|---|---|
| Leertaste | Play/Pause |
| ← / → (a/d), A/D | Frame zurück/vor, 10 Frames |
| [ / ] oder i / o | Onset / Offset auf aktuellen Frame |
| Enter / y | annehmen (ohne gesetzte Werte: automatische) → nächster |
| x | ablehnen → nächster |
| n / p | nächster / vorheriger Clip bzw. Cue |
| u | automatische Werte übernehmen |
| q / Esc | speichern und beenden |

## Projektil

Fernangriff (Klasse intern `special`, Anzeige „PROJEKTIL“): Körper um 90° drehen – **Brust zur Kamera**, Füße mit (Rücken zur Kamera gilt nicht: die Hände sind von hinten verdeckt) – und die Hände Richtung TV stoßen. „Gedreht“ erkennt eine Regel aus Schulter-, Hüftbreite und Fußlänge im Bild (2 von 3, `projectile:` in config.yml); dann ist das Laufen gesperrt und das HUD zeigt „PROJEKTIL BEREIT“, im Spiel nach 0,8 s „SUPER READY“. Im Profil gibt es nie ein Projektil, gedreht wird ein Schlag zum Projektil (`core.action.resolve_action`).

## Spielfläche und Kamera

- Laptop auf **Brusthöhe**, **seitlich** zur Person: Sie steht im Profil zur Kamera, **2,5–3,5 m** entfernt, **ganzer Körper von Kopf bis Fuß im Bild** (das HUD warnt „FÜSSE NICHT IM BILD“). Den Kopf zum Bildschirm drehen ist erlaubt.
- Mitte der Spielfläche (ca. 2 × 2 m) am Boden markieren; die Person bleibt zum Laufen in der Mitte und lehnt nur den Oberkörper.
- Helles, gleichmäßiges Licht auf die der Kamera zugewandte Seite. Bei wenig Licht senkt die Auto-Belichtung die Bildrate (gemessen 16,7 statt 30 FPS) – dann mehr Licht oder `--camera.exposure -5`.
- Zuschauer seitlich ausblenden: `--pose.roi_x 0.2 0.8` (nur der mittlere Bildstreifen wird ausgewertet).
- Laufen: Oberkörper kurz nach vorne bzw. hinten lehnen und zurück = ein Schritt (Klick), gelehnt halten = laufen. Nach dem Betreten 1 s seitlich zur Kamera in Kampfhaltung ruhig stehen (Kalibrierung, auch automatisch nach Besucherwechsel); diese Haltung ist der Nullpunkt fürs Lehnen.
- Die Person schaut **immer nach vorn zum TV** und dreht sich nie um; die Kamera steht seitlich (`camera_side: left|right` in config.yml bzw. `--camera_side`). Daraus folgt die feste Blickrichtung; passt die Pose nicht dazu, warnt das HUD „Kameraseite falsch eingestellt?“. Zurücklehnen = zurück = Blocken. Empfohlen: Steuerungsart „Modern“ (siehe `docs/entscheidungen.md`).

## Aufbau

```
main.py                 SignalHub-Einstieg (--app live|collect, --mode none|record|replay)
config.yml              zentrale Konfiguration (alles dokumentiert)
protocols/              Aufnahmeprotokolle: basis (Einzelclips), sequenz (Cues), frei (Negativdaten)
posefighter/core/       framework-freie Kernlogik: Kamera, Pose, Personenauswahl, Filter,
                        Normalisierung, Kalibrierung, Laufsteuerung, Protokolle, Clips, Segmentierung
posefighter/modules/    dünne SignalHub-Module (Kamera, Pose, Preprocessor, Laufen, Aufnahme, Overlay)
posefighter/review.py   Review-Tool · dataset_index.py · visualization.py
scripts/                Modelle laden, Setup-Check/Benchmark, synthetische Aufnahme
data/                   raw/ (Rohdaten, nicht im Repo), manifest.csv, annotations.csv, participants.csv
docs/                   entscheidungen.md, datenformat.md, aufnahmeanleitung.md
```

Mehr: `docs/datenformat.md` (Dateiformat), `docs/aufnahmeanleitung.md` (Ablauf mit Probanden), `docs/entscheidungen.md` (Entscheidungsprotokoll).

## Lizenz

Copyright (C) 2026 Saharr Malakan

PoseFighter ist freie Software unter der **GNU General Public License v3.0** (siehe `LICENSE`).
Du darfst den Code nutzen, verändern und weitergeben, auch kommerziell, aber nur, wenn abgeleitete Werke ebenfalls unter der GPL-3.0 mit offenem Quellcode veröffentlicht werden.
Für eine Nutzung unter anderen Bedingungen (z. B. in geschlossener Software) ist eine separate Lizenz beim Urheber anzufragen.

Abhängigkeiten stehen unter ihren eigenen Lizenzen, u. a. MediaPipe und OpenCV (Apache 2.0), PyTorch (BSD-artig), PyQt5 (GPL v3).
