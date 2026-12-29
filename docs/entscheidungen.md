# Entscheidungsprotokoll

Format: Datum – Entscheidung – Begründung – verworfene Alternativen.

---

## 2026-10-18 – Laufen über seitliche Kopfneigung („Head Lean“) statt Hüftposition

> **Ersetzt am 2026-10-25:** Kamera seitlich, Laufen vor/zurück per Vor-/Zurücklehnen (siehe dort). Die Gründe gegen das Laufen über die Hüftposition gelten weiter.

**Abweichung vom Exposé** (dort: „Laufen aus der Hüftposition“). Vorgabe für Teil 1.

**Entscheidung:** Laufen links/rechts wird regelbasiert über eine seitliche Kopfneigung gesteuert.
Kurz neigen und zurück = Tastenklick (kleiner Schritt), geneigt halten = durchgehend laufen.
Der Körper bleibt in der Mitte der Spielfläche.

**Begründung:**
- Die Person muss sich nicht über die Spielfläche bewegen: weniger anstrengend und auf der KI-Con mit Publikum sicherer.
- Hände bleiben frei für Schlag und Block, Beine für Tritte.
- Die x-Koordinate ist MediaPipes stabilstes Signal; Kopfpunkte (Nase, Ohren) sind fast immer gut sichtbar.
- Tippen und Halten bilden ab, wie man im Spiel tatsächlich steuert: kurze Korrekturschritte und längeres Laufen.

**Verworfen:**
- *Laufen über die Hüftposition:* braucht viel Platz, ist anstrengend und langsamer (erst ein Schritt nötig).
- *Tiefe/Vorlehnen zur Kamera:* MediaPipes `z` ist keine absolute Tiefe, die Rumpfgröße als Tiefenersatz ist verrauscht, und „zur Kamera hin“ hat im 2D-Kampfspiel keine natürliche Entsprechung.
- *Gegenstand in der Hand:* Die Hände werden für Angriffe gebraucht.

---

## 2026-10-18 – Projektort und Werkzeuge

- **Projektordner `C:\Users\localUser\PoseFighter`**, nicht auf OneDrive (Desktop/Dokumente sind dort per OneDrive umgeleitet). Grund: Sync-Konflikte mit `.venv`, Daten und Cloud-only-Dateien.
- **uv 0.13.1** per `winget`, **Git 2.55** per `winget` (trotz `--scope user` maschinenweit installiert, UAC-Abfrage).
- **Python 3.12.15 über uv** (`uv python install 3.12`). Ein python.org-Python 3.12.10 war bereits installiert; das uv-verwaltete wird bevorzugt, damit die Umgebung reproduzierbar ist.
- **Build-Backend `uv_build`** mit `module-root = ""` (flaches Layout wie im Vorprojekt). Das Paket wird editierbar installiert; dadurch funktionieren `import posefighter` in `scripts/` und `tests/` ohne `sys.path`-Tricks.
- **Git-Identität** nur lokal im Repository gesetzt (`user.name`, `user.email`), keine globale Änderung.

## 2026-10-18 – Abhängigkeiten

- **MediaPipe 1.1.1** (neueste für Python 3.12/Windows). Neu in 1.x: Die Tasks-API läuft über eine C-Bibliothek (ctypes); `mp.solutions` gibt es nicht mehr. Wir nutzen ausschließlich `mediapipe.tasks.python.vision.PoseLandmarker` im `RunningMode.VIDEO`.
  Achtung: `mp.Image` liest den Rohzeiger des numpy-Arrays → nur C-kontiguierliche Arrays übergeben (keine gespiegelten Views).
- **PyQt5-Wheels:** Ohne Zusatzangabe löst uv `pyqt5-qt5==5.15.19` auf, das keine Windows-Wheels hat. Lösung: `[tool.uv] required-environments = ["sys_platform == 'win32' and platform_machine == 'AMD64'"]` → uv wählt `pyqt5-qt5==5.15.2`.
  Verworfen: Version hart pinnen (bricht bei künftigen Updates still).
- **OpenCV-Konflikt:** MediaPipe zieht `opencv-contrib-python`, SignalHub `opencv-python`; beide schreiben in `cv2/` und überschreiben sich (Deinstallation des einen beschädigt das andere). Lösung: `override-dependencies = ["opencv-python; sys_platform == 'never'"]`; `opencv-contrib-python` (Obermenge) bleibt. Installiert ist OpenCV 5.0.0.
- **Zertifikate beim Modell-Download:** Die uv-Python (OpenSSL) findet die Google-Root-CA nicht im Windows-Speicher (Windows lädt Roots erst bei Bedarf). `download_models.py` versucht erst den Systemspeicher und fällt dann auf `certifi` zurück (kommt mit MediaPipe).
- Noch **nicht** installiert: `torch`, `scikit-learn` (Teil 2), `vgamepad` + ViGEmBus (Teil 3).

## 2026-10-18 – Vorprojekt (Semester 4) als Referenz

Die lokale, ausimplementierte Version auf OneDrive ließ sich nicht lesen („Der Clouddateianbieter wird nicht ausgeführt“ – OneDrive läuft, das Hochschulkonto ist offenbar nicht angemeldet). Gelesen wurde stattdessen das öffentliche Repo `jaboll-ai/GestureRecognitionMPT` (`main` = Vorlage mit TODO-Docstrings, nur Struktur). Übernommen: kurze Modulnamen für `recorder.replay`, `--mode` als registriertes Argument, Zeichnen in normierten Koordinaten. Sobald OneDrive verfügbar ist, `labeling.py`/`visualization.py`/`DOKUMENTATION.md` nachlesen.

## 2026-10-18 – SignalHub: am Quellcode und empirisch verifiziert

Quellcode gelesen (`engine.py`, `module.py`, `configparser.py`, `recorder.py`, `webcam.py`, `galy.py`, `galyQT.py`, `engineSpeed.py`, `mode.py`, `misc.py`, `OpenCVWindow.py`); GALY-Details offscreen geprüft (`QT_QPA_PLATFORM=offscreen`, `window.grab()` → PNG).

**Bestätigt:**
- Module laufen sequenziell über ein gemeinsames Dict; jedes Modul bekommt nur seine `inputSignals` (fehlende Keys → `None`, kein Fehler). Ohne `inputSignals` (auch `[]`) kommt `None` statt eines Dicts.
- Rückgabe `dict` oder `(dict, EngineMode.TERMINATE)`; Ausgaben werden gegen `outputSchema` validiert (JSON Schema Draft 2020-12, auf oberster Ebene `additionalProperties: False`). Bei `TERMINATE` wird nicht validiert.
- `ConfigParser` als erstes Modul, `--cfg` + CLI-Overrides in Punktnotation; Argumente müssen registriert sein, ohne `type=` bleiben sie Strings.
- Record/Replay über `recorder.record`/`recorder.replay`; das Pickle wird in `Recorder.stop()` geschrieben (nur bei sauberem Beenden).
- Tasten: Enter = Play/Pause, Leertaste/+ = Einzelschritt, − = zurück, 1–5 = Geschwindigkeit, Esc = Beenden. Stufe 5 = QTimer 1 ms („Realtime“); da `CameraModule.step()` auf das nächste Bild wartet, taktet die Kamera die Pipeline.
- History-Puffer `engine.history` (Standard 600). Einträge sind flache Dict-Kopien: Arrays werden referenziert, nicht kopiert.

**Abweichungen von den Annahmen:**
- **Modulnamen:** `camelCase()` nutzt `str.title()` → `"PoseDetector"` wird zu **`posedetector`**. `poseDetector` entsteht nur aus `name="Pose Detector"`. Wir geben daher explizite Namen mit Leerzeichen an (`"Pose Detector"` → `poseDetector`). Doppelte Namen bekommen `_2`, `_3` (globaler Zähler).
- **`applicationame`** wird gelesen, aber nur als QSettings-Name (Fensterpositionen, Layer-Sichtbarkeit in der Registry) genutzt. Der **Fenstertitel ist immer „Main“**; das Overlay setzt ihn selbst über `SignalHub.galyQT.window`.
- **Engine startet nicht pausiert**, sondern sofort (außer `engine.speed: 0` oder `engine.singlestep: true`). `engine.speed` muss ein `int` sein, sonst `KeyError` (daher `type=int` für `--engine.speed`).
- **`stop(data)` bekommt das volle Daten-Dict**, nicht nur die `inputSignals`.
- **Signale bleiben stehen:** Ein Schritt startet mit allen Signalen des Vorschritts (ohne GALY). Gibt ein Modul einen Key nicht aus, bleibt der alte Wert sichtbar. Unsere Module erkennen neue Daten am `frame_idx`/`ts_ns`.
- **`config.mode` muss gesetzt sein** (sonst `"replay" in None` → `TypeError`); die Prüfung ist ein Teilstring-Test. `ConfigParser.start()` läuft zweimal.
- **`store_true`-Argumente** (Default `False`) überschreiben die Config immer → wir nutzen `type=str2bool` mit Default `None`.
- **GALY-Farben/dtype:** Canvas-Default ist `float64` (Werte 0–1, beim Anzeigen ×255). Für Kamerabilder Canvas `np.uint8`, Farben 0–255 in **BGR** (empirisch: Blit und Zeichenbefehle). Der GALY-Key muss nicht `galy` heißen und nicht im Schema stehen: GALY-Objekte werden vor der Validierung entfernt und bekommen UUID-Keys.
- **Bug Nebencanvas:** Für Canvases außer dem ersten werden Breite und Höhe beim Fenster vertauscht (`add_canvas_entry` → `OpenCVWindow(shape=(H, W, 3))`). Ein 400×200-Canvas wird als 200×400 angezeigt (gemessen). → Nebencanvases (Locomotion-Graph) sind **quadratisch**.
- Layer sind global über ihren Namen (nicht pro Canvas), einzeln im Menü „Layer“ schaltbar, Sichtbarkeit wird in QSettings gespeichert. `currentVisibility` wird zu Beginn eines GALY-Streams nicht zurückgesetzt → jeder Stream beginnt mit `canvas()` + `layer()`.
- GALY hat keine Rechtecke/Polygone → kleine Erweiterung `posefighter/modules/galy_ext.py` über SignalHubs Dispatch-Tabelle `galyCommandTable` (halbtransparente HUD-Panels, Pfeile). `circle()` verlangt `int`-Radius (kein numpy-int).
- `Replay` spielt so schnell ab, wie der Timer erlaubt (kein Echtzeit-Takt), und beendet mit `TERMINATE` beim letzten Eintrag. Echtzeit-Takt im Replay übernimmt das Overlay anhand der aufgezeichneten Zeitstempel (`overlay.replay_realtime`).
- Eingebautes `Webcam`-Modul: hat zwar `webcam.flip`, spiegelt dann aber auch das Bild für die Inferenz; dazu kein Prüfen von `read()`, kein `release()`, kein Backend, Resize in jedem Schritt und ein `NameError` im float32-Pfad. → eigenes `CameraModule`.
- Fehler wie „Modul überschreibt exklusives Signal“ beenden per `exit()`; jedes Signal darf pro Schritt nur ein Modul schreiben (außer `"exclusive": False` im Schema).

## 2026-10-18 – Kamera (Integrated Camera, DirectShow) – Messungen

- **FourCC-Reihenfolge:** Bei DSHOW muss `CAP_PROP_FOURCC = MJPG` **nach** Breite/Höhe/FPS gesetzt werden. Vorher gesetzt meldet die Kamera YUY2 und liefert 720p nur mit 10 FPS (USB-2.0-Bandbreite).
- **`grab()` ist bei DSHOW ein No-Op** (kehrt sofort zurück, gemessen „500 000 FPS“); gewartet wird in `retrieve()`. Der Zeitstempel wird daher **direkt nach `read()`** genommen (wie vorgegeben), nicht nach `grab()`.
- **MSMF** braucht ~24 s zum Öffnen (DSHOW ~2 s), liefert sonst dasselbe → Standard bleibt `dshow`.
- **Bildrate durch Belichtung begrenzt:** Im abends beleuchteten Raum liefert die Kamera mit Auto-Belichtung **16,5–16,7 FPS** (auch bei 640×360 und mit MSMF). Manuelle Belichtung (`exposure` −5…−7) ergibt 30 FPS, das Bild ist dann aber fast schwarz (mittlere Helligkeit 14 statt 105). → Option `camera.exposure` (Standard `null` = Auto); bei manueller Belichtung wird beim Schließen Auto wiederhergestellt, weil der Treiber die Einstellung sonst behält. Für 30 FPS braucht es helles Licht (Tageslicht/Messehalle) oder ein manuelles Exposure mit genug Licht.
- Kamera-Verlust: Der Capture-Thread meldet nach `lost_after_s` keine Bilder → `camera_ok = false`, Wiederverbindung alle `reconnect_s`.

## 2026-10-18 – Overlay: gespiegeltes Bild per `cv2.flip` statt numpy-View

Idee war, nur **eine** Vollbildkopie pro Schritt im History-Puffer zu halten: Das Overlay gibt die View `frame[:, ::-1]` aus, erst der GALY-Blit kopiert. Gemessen (cProfile, 720p): Der Blit kopiert die View mit negativem Stride pixelweise und braucht **8,7 ms**; `cv2.flip` + Blit zusammen ~2,5 ms. Entscheidung: `cv2.flip`. Kosten: zweite Kopie im History-Puffer (150 × 2,7 MB ≈ 415 MB zusätzlich, bei 32 GB RAM unkritisch; bei Bedarf `engine.history` senken).
Feste GUI-Kosten von SignalHub pro Bild (720p): Canvas-Reset ~1,8 ms, BGR→RGB + QImage/QPixmap ~5 ms.

## 2026-10-18 – `pose.num_poses: 1` statt 2 (Leistung), Zuschauer per Spielflächen-Zuschnitt

**Messung** (i5-10310U, 4 Kerne/8 Threads, Netzteil, Energieplan „Ausbalanciert“):
- MediaPipe 1.1.1 rechnet **einkernig** (CPU-Zeit/Wanduhr ≈ 1,2). Die Tasks-/C-API bietet keinen Thread-Parameter (`MpBaseOptionsC` kennt nur Modellpfad/Delegate). Auf dem Desktop nutzt MediaPipe XNNPACK standardmäßig mit 1 Thread.
- Mit `num_poses: 2` läuft der Personendetektor in **jedem** Bild (er sucht die zweite Person), sonst nur bei Tracking-Verlust.

Komplette GUI-Pipeline (Testbild statt Kamera, also ohne Kamera-Limit):

| Konfiguration | FPS | Latenz Capture→Overlay mean / p95 | Inferenz mean |
|---|---|---|---|
| full, num_poses 2 | **19,7** | 42,7 / 50,1 ms | 41,6 ms |
| full, num_poses 1 | **29,9** | 29,0 / 32,7 ms | 27,7 ms |
| lite, num_poses 1 | **41,0** | 18,1 / 22,0 ms | 17,1 ms |

**Entscheidung:** Standard `num_poses: 1` – nur so erreicht `full` das Ziel ≥ 25 FPS. Die Vorgabe „> 1, damit Zuschauer aussortiert werden können“ wird anders erfüllt:
1. **Spielflächen-Zuschnitt `pose.roi_x`** (z. B. `[0.2, 0.8]` auf der KI-Con): Inferenz nur auf dem Bildstreifen der Spielfläche; Landmarks werden aufs volle Bild zurückgerechnet. Zuschauer seitlich sind damit unsichtbar; nebenbei ist die Person im Detektor größer.
2. Die `PersonSelector`-Logik bleibt aktiv: Springt die einzelne Pose plötzlich (> `max_jump` Rumpflängen), wird sie bis `max_lost_frames` verworfen.

Zurückschalten jederzeit mit `--pose.num_poses 2`. **Offen für Teil 3:** Pose-Inferenz in einem eigenen Thread parallel zur Anzeige (Pipelining) würde den Durchsatz erhöhen, nicht aber die Latenz senken.
Verworfen: `lite` als Standard (schneller, aber ungenauere Landmarks – für die Klassifikation ist `full` vorzuziehen); `heavy` (72 ms, < 15 FPS).

## 2026-10-18 – Benchmark (scripts/check_setup.py --benchmark)

Live-Kamera, 1280×720 MJPG, `num_poses: 1`, abends bei Raumlicht (Kamera zeigte zur Decke, keine Person):

| Modell | FPS | Intervall mean/p95 | Inferenz mean/p95 | Latenz mean/p95 |
|---|---|---|---|---|
| lite | 16,6 | 60,0 / 66,5 ms | 22,8 / 37,6 ms | 23,9 / 38,7 ms |
| full | 16,6 | 59,9 / 66,1 ms | 30,2 / 50,8 ms | 31,3 / 51,8 ms |
| heavy | 11,6 | 86,6 / 175 ms | 72,5 / 162 ms | 87,9 / 183 ms |

Die FPS sind hier durch die Belichtung begrenzt (16,6 FPS), nicht durch die Inferenz. Mit Person im Bild und gutem Licht neu messen.

## 2026-10-19 – Vorverarbeitung (M3)

- **Kalibrierung als eigenes Kernmodul `core/calibration.py`** (Dateiplan sah sie in `locomotion.py` vor): L0 und Standhöhe braucht der Preprocessor, die Kopf-Baseline die Laufsteuerung. Der Preprocessor besitzt den `Calibrator` und gibt das Signal `calibration` aus; die Laufsteuerung liest es. Die Konfiguration steht deshalb im eigenen Abschnitt `calibration:` (statt `locomotion.calibration_seconds`/`recalibrate_after_absence_s`).
- **Ruhe-Kriterium der Kalibrierung:** Die Bild-zu-Bild-Hüftgeschwindigkeit ist durch Landmark-Zittern stark verrauscht (σ ≈ 0,002 → Spitzen > 0,6 Rumpflängen/s); ein synthetischer Test mit realistischem Zittern kalibrierte damit nie. Jetzt zweistufig: grobe Bewegung `max_velocity` (1,5 Rumpflängen/s pro Bild) bricht ab, Ruhe wird über die Drift der Hüfte gegenüber dem Median der Sammlung geprüft (`max_drift` 0,2 Rumpflängen), Kopf ruhig über die MAD des Kopfversatzes (`max_head_spread`). Für die L0-Nachführung („ruhig“) wird die Geschwindigkeit geglättet (EMA).
- **Achsen der Merkmale:** `joints_norm` hüftzentriert in Rumpflängen, **y nach oben positiv** (Plots lesen sich natürlich: Sprung = nach oben), x in Richtung des ungespiegelten Bildes (anatomisch konsistent). `root_height` positiv = höher, `root_vel` y positiv = nach oben. `head_offset` in Anzeige-Orientierung (positiv = Kopf im gespiegelten Bild rechts). Details in `docs/datenformat.md`. *Seit 2026-10-25: x in Blickrichtung (Körperframe), siehe dort.*
- **Rumpfskala L0** aus der Kalibrierung, danach EMA (`scale_ema_alpha` pro Bild bei 30 FPS, auf den echten Bildabstand umgerechnet) nur bei aufrechtem Oberkörper (Neigung < `upright_tolerance`), ruhiger Hüfte und |L/L0 − 1| < `upright_tolerance`; die Standhöhe der Hüfte wird unter denselben Bedingungen nachgeführt (Abstand zur Kamera kann sich ändern). Vor der Kalibrierung: vorläufige Skala = aktuelle Rumpflänge (Flag `calibrated: false`).
- **Streaming = Offline:** `FeatureExtractor` (live) und `normalize_sequence` (offline, Teil 2) liefern für dieselben Eingaben dieselben Werte (Test). Root-Geschwindigkeit in beiden kausal (Rückwärtsdifferenz).
- **One-Euro** (`preprocessing.one_euro`) nur für die Anzeige (`features.lm_smooth`); gespeichert werden Rohdaten, die Merkmale sind ungefiltert.
- **Synthetische Aufnahme** `scripts/make_synthetic_recording.py` (Posen aus `core/synthetic.py`): 20 s Stehen/Neigen/Schlag/Sprung/Tritt/Abwesenheit als `poseDetector`-Pickle. Damit lassen sich Replay, Kalibrierung und Laufsteuerung ohne Kamera Ende-zu-Ende prüfen.

## 2026-10-19 – Laufsteuerung (M4): Präzisierungen der Vorgabe

Umgesetzt wie in 5.6 beschrieben (`core/locomotion.py`, `HeadLeanController`). Wo die Vorgabe offen war:
- **Laufendes PENDING wird beim Gating abgebrochen** (Ereignis `cancel`, kein Klick, kein Halten). Vorgabe: „keine neuen PENDING-Zustände“. Grund: Ein Tritt kippt den Oberkörper oft *bevor* der Knöchel hoch genug ist; ohne Abbruch würde aus dem schon gestarteten PENDING nach 0,3 s ein HOLD. Ein laufendes HOLD endet weiterhin normal durch Rückkehr.
- **Nachlaufzeit der Sperre** `gate.release_s` (0,25 s): Nach Landung/Tritt schwingt der Kopf nach; ohne Nachlauf gäbe es Fehlklicks.
- **Direkter Wechsel über die Mitte** aus PENDING: Der alte, kurze Neiger zählt als Klick (der Kopf ist ja zurückgekommen), danach startet PENDING in die neue Richtung. Aus HOLD: nur Ende des Haltens, kein Klick.
- **Entprellung** `min_tap_gap_s` misst ab dem letzten *ausgelösten* Klick.
- **Baseline-Nachführung** nur im Zustand NEUTRAL, zusätzlich nur bei |d| < `exit_threshold` und ohne Sperre – sonst würde eine leichte, gehaltene Neigung unter der Eintrittsschwelle langsam „wegkalibriert“. EMA zeitnormiert (FPS-unabhängig).
- **`early_press`:** `move_hold` sofort beim Übergang nach PENDING; Rückkehr vor `hold_after_s` lässt frühestens nach `tap_press_ms` los. `move_tap` ist in diesem Modus immer 0 (der Druck selbst ist der Klick), das Ereignis `tap` wird aber für Statistik/HUD weiter gemeldet.
- **Beide Referenzen vergleichbar:** Das Modul führt einen zweiten Automaten für die jeweils andere Referenz als „Schatten“ (Felder `*_alt`), der Debug-Canvas zeigt beide Verläufe mit Schwellen, Zustandsbändern und Klickmarken. Gesteuert wird nur mit `locomotion.reference`. *Am 2026-10-25 entfernt (nur noch Referenz Hüfte).*
- **Gating-Signale ungeglättet:** `ankle_lift` und die vertikale Hüftgeschwindigkeit kommen roh aus dem Preprocessor; die Schwelle 1,5 Rumpflängen/s liegt weit über dem Zittern (≈ 0,3).
- **Latenz Capture→Entscheidung** wird im Modul gemessen (`latency_ms`) und im HUD als Mittel/p95 gezeigt (Ziel p95 ≤ 60 ms).
- **Anzeige:** Neigungsbalken unten (±enter gelb, ±exit weiß, Marker in Zustandsfarbe), großer Pfeil ← ● → (gefüllt bei HOLD, 0,3 s Aufblitzen bei Klick), Lot von der Referenz zur Kopfmitte am Skelett. Nebencanvas „Locomotion“ 720×720 (quadratisch wegen des SignalHub-Bugs).
- **Replay im Originaltempo:** Das Overlay taktet anhand der aufgezeichneten Zeitstempel (`overlay.replay_realtime`, abschaltbar); die Berechnung selbst hängt nur an den Zeitstempeln und ist damit im Replay identisch.
- **Text in OpenCV 5:** `thickness` 1 = normal, ≥ 2 = fett (gleich breit) – Konturen über dickere Striche verrutschen. Text steht auf halbtransparenten Panels oder bekommt einen Schlagschatten.

**Vormerken für Teil 3:** In Street Fighter bedeutet „vom Gegner weg halten“ Blocken. Das Steuerungsmodul braucht dafür die Blickrichtung (`facing`) der Spielfigur, um `move_hold` in „vor/zurück“ zu übersetzen. *Gelöst am 2026-10-25: Die Blickrichtung der Person ersetzt die der Figur (Spiegelprinzip).*

## 2026-10-19 – Datenaufnahme (M5)

- **Aufnahmelogik framework-frei in `core/collector.py`**, das SignalHub-Modul `DataCollector` ist eine dünne Hülle. Grund: Eine komplette Sitzung (Speichern, Verwerfen, Wiederholen, Sequenz, Frei) lässt sich so per pytest mit synthetischen Posen prüfen – ohne Kamera und Qt.
- **Qualitätsprüfung verschärft:** Neben der mittleren Visibility der KEY_JOINTS (Vorgabe, wird gespeichert) muss jede Gruppe – Füße, Hände, Rumpf – im Mittel ≥ `min_key_visibility` sein. Grund (Test gefunden): Abgeschnittene Füße (6 × 0,95 und 2 × 0,1) ergeben im Mittel 0,74 und wären durchgerutscht. Die Ablehnungsgründe sind für Probanden formuliert („Füße nicht im Bild“). *Seit 2026-10-25 zählt je Links-rechts-Paar die besser sichtbare Seite (Profil).*
- **Bild verlassen:** Im Clip-Modus erst nach `leave_after_s` (0,5 s) ohne Person – einzelne Aussetzer verwerfen keinen Clip. Sequenz: bisherige Daten werden als `auto_rejected` gespeichert (Grund „Person hat das Bild verlassen“) und die Sequenz neu eingereiht (max. `max_retries`). Frei-Modus: kein Abbruch – kurz aus dem Bild gehen gehört dazu („Zur Seite gehen“); dort gilt nur die grobe Prüfung `valid_ratio ≥ 0,5`.
- **Wiederholungen** abgelehnter Clips kommen sofort als nächster Clip (die Person kann das Problem direkt beheben), jeweils mit neuer Dateinummer und `retry` in den Metadaten.
- **Pause (`break_every`)** endet nach `break_s` oder vorzeitig (frühestens nach `break_resume_min_s`), wenn die Person 2 s ruhig in der Mitte steht (Hüfte im Mittelstreifen, Bewegung < 4 % der Bildgröße).
- **session.json** wird nach jedem Clip aktualisiert (Absturzsicherheit) und in `stop()` abgeschlossen (`ended_at`, `aborted`). Ohne gespeicherten Clip entsteht kein Session-Ordner.
- **participants.csv:** Neue pseudonyme IDs werden automatisch angelegt (Händigkeit/Größe leer → von Hand ergänzen).
- **manifest.csv** liegt neben dem Rohdatenordner (`data/raw` → `data/manifest.csv`), auch bei abweichendem `collect.out_dir`.
- **Zusätzliche Metadaten** (über die Vorgabe hinaus): `retry`, `instruction`, `duration_recorded_s`, `frame_idx_range`, `calibration` (L0, Standhöhe, Baselines – damit Teil 2 die Live-Merkmale exakt reproduzieren kann), Sichtbarkeit je Gruppe in `quality`, `python_version`.
- **Anzeigenamen** je Klasse/Variante in `config.yml` (`display.variants_by_label`, z. B. „SCHLAG – rechte Hand“), damit neue Labels ohne Codeänderung lesbar angezeigt werden.
- **Töne:** Countdown-Ticks 600 Hz, GO/Cue 1000 Hz, Frei-Anweisung 800 Hz, Ende 3 × 1200 Hz (jeweils in eigenem Thread).

## 2026-10-19 – Segmentierung und Review (M6)

- **Energie der Gliedmaßen hüftzentriert:** Für Gelenkindizes wird die Geschwindigkeit der *hüftzentrierten* Positionen (in Rumpflängen/s) verwendet, damit ein Schritt oder Wippen nicht als Arm-/Beinbewegung zählt; `root` (Sprung/Ducken) nutzt die globale Hüftgeschwindigkeit, `head` (Neigen) die Änderungsrate des Kopfversatzes. Skala L0 aus der Kalibrierung in den Clip-Metadaten.
- **Untergrenze der Schwelle** `min_threshold` (0,2 Rumpflängen/s): Bei sehr ruhigem Pre-Roll ist die MAD ≈ 0 und schon Zittern würde als Onset zählen.
- **Offset mit Überbrückung** `merge_gap_s` je Klasse: Halte-Aktionen (Ducken, Block, Neigen-Halten) bestehen aus „hin – halten – zurück“; die Geschwindigkeit ist in der Haltephase klein. Aktive Abschnitte mit kürzerer Lücke werden zusammengefasst (Standard 0,5 s; Ducken 1,0; Block 1,5; Neigen 2,0).
- **Sequenzen:** Suche ab `search_before_cue_s` vor dem Cue (Antizipation) bis zum nächsten Cue, Baseline aus `baseline_window_s` Ruhe davor. `idle`-Clips und der Frei-Modus werden nicht segmentiert (alles Ruhe).
- **Review-Tool** (`posefighter/review.py`, reines OpenCV-Fenster): Darstellung (`render`) und Tastenlogik (`handle_key`) sind vom Fenster getrennt und per pytest geprüft. Zusätzlich zu `[`/`]` funktionieren **`i`/`o`** für Onset/Offset (auf deutschen Tastaturen liegen `[`/`]` auf AltGr+8/9). Großbuchstaben `A`/`D` springen 10 Frames, ein Klick in den Streifen springt zum Frame.
- **Annehmen ohne Korrektur** übernimmt die automatischen Werte als `onset_frame`/`offset_frame`; `auto_onset`/`auto_offset` werden immer mitgeschrieben (Vergleich manuell vs. automatisch in Teil 2). `annotations.csv` wird nach jeder Änderung atomar geschrieben.

## 2026-10-19 – Visualisierung und Doku (M7)

- **Laufsteuerungs-Analyse offline mit dem echten Automaten:** `visualization.py` rechnet den `HeadLeanController` mit den *aktuellen* Schwellen über jeden Clip nach (beide Referenzen, inkl. Gating). So lassen sich `enter_threshold`, `exit_threshold` und `hold_after_s` datenbasiert einstellen, ohne neu aufzunehmen: max. |d| je Klasse (würden Angriffe auslösen?), Trefferquote Klick/Halten gegen das Soll je Neige-Variante, Histogramm der Neigedauern (Trennung kurz/gehalten an `hold_after_s`), Fehlauslösungen in Nicht-Neige-Clips.
- **Ausrichtung der Zeitverläufe:** am Onset aus dem Review (`annotations.csv`), sonst automatisch, sonst am Cue; die Quelle steht im Titel. Mittelwert/Standardabweichung nur, wo ≥ 3 Clips beitragen.
- **Strichmännchen** in Spiegelansicht (x gespiegelt, wie sich die Person sieht); rot = mittlere Pose. *Seit 2026-10-25 im Körperframe (Blick nach rechts).*
- **Farben:** Okabe-Ito-Palette (farbenblindfreundlich), Schwellen gestrichelt eingezeichnet, Balken mit Werten (auch 0 %).
- Geprüft auf einem **synthetischen Datensatz** (3 Personen, 99 Clips); echte Abbildungen entstehen nach den ersten Aufnahmen. Hinweis: Die synthetischen Bewegungen bewegen die Schultern mit dem Kopf mit, deshalb ist dort die Referenz `shoulder` deutlich schwächer – bei echten Daten neu bewerten.
- **Einwilligungsvorlage** in `docs/aufnahmeanleitung.md` mit Platzhaltern für Löschfrist und Kontakt (mit der HSD abstimmen).

## 2026-10-18 – Kleinkram aus M2

- **OpenCV 5 rendert `putText` mit einer eingebauten TrueType-Schrift und kann UTF-8** (Umlaute, ß, „–“, „±“ getestet). HUD-Texte und Cues stehen daher in korrektem Deutsch.
- Skelettfarben: anatomisch **rechts orange, links cyan**, Handgelenke mit „R“/„L“ beschriftet (für den Rechte-Hand-Test und spätere Kontrollen).
- Zeichenroutinen liegen framework-frei in `core/drawing.py` (GALY-kompatible Methoden; `CvCanvas` zeichnet direkt per OpenCV für Snapshot und Review-Tool).
- `camera.test_image`: Standbild als Testquelle (Integrationstests, Durchsatzmessung ohne Kamera); Beispielbild mit Person: `grace_hopper.jpg` aus den matplotlib-Beispieldaten.

## 2026-10-25 – Kamera seitlich (Profil): Laufen per Vor-/Zurücklehnen

**Planänderung** gegenüber dem 2026-10-18 (Kamera von vorne, seitliche Kopfneigung).

**Entscheidung:** Die Kamera steht seitlich zur Person, die Person steht im Profil. Vorlehnen = vorwärts laufen, Zurücklehnen = rückwärts laufen (Klick/Halten wie bisher). Gemessen wird weiter der waagerechte Versatz der Kopfmitte zur Hüftmitte: Im Profil liegt Vor-/Zurücklehnen in der Bildebene.

**Begründung:** Schläge und Tritte gehen im Profil quer durchs Bild statt auf die Kamera zu. Das ist genau die Richtung, die MediaPipe gut misst (x/y statt z).

**Folgen im Code:**
- **Körperframe statt Bildrichtung.** Ob „vor“ im Bild links oder rechts liegt, hängt davon ab, wohin die Person schaut. Neu ist `facing`, die Blickrichtung im ungespiegelten Bild. Sie wird aus „Nase vor den Ohren“ und „Zehen vor der Ferse“ geschätzt (`facing_score`, nach Visibility gewichtet) und hat eine Hysterese (`preprocessing.facing_threshold`, 0,1 Rumpflängen). Beim Umdrehen ist die Person kurz frontal (Score ≈ 0); dann bleibt die alte Richtung stehen, bis die neue eindeutig ist. `joints_norm`, `root_vel` und `head_offset` liegen in Blickrichtung (x vorne positiv). Dieselbe Bewegung ergibt also dieselben Werte, egal wohin die Person schaut. Für das Netz in Teil 2 halbiert das die Variation. Offline verfolgt `normalize_sequence` die Blickrichtung mit derselben Hysterese wie live.
- **Kalibrierung** verlangt das Profil („Bitte seitlich zur Kamera stellen“) und speichert `head_baseline` (in Blickrichtung) und `facing`. Die Baseline bleibt nach dem Umdrehen gültig.
- **Kopfmitte = Mitte der Ohren** (vorher Nase und Ohren). Steht die Kamera neben dem Bildschirm, dreht die Person den Kopf zum Bildschirm. Die Nase wandert dabei um bis zu ~0,2 Rumpflängen, die Ohren kaum.
- **Verdeckte Seite:** Im Profil verdeckt der Körper die abgewandte Seite (Visibility < 0,5). Der Status „ganz im Bild“ und die Clip-Qualität werten deshalb je Links-rechts-Paar die besser sichtbare Seite (`KEY_PAIRS`). Sonst würde die Kalibrierung nie starten. `ankle_lift` (Tritt-Sperre) nutzt beide Knöchel ohne Visibility-Prüfung, live wie offline.
- **Gelöscht:** die Referenz `shoulder` mit Schatten-Automat und zweitem Graphen (im Profil misst sie nur Nicken, und nach vorne ist der Nacken kaum beweglich), außerdem `locomotion.reference`, `locomotion.head_points`, `locomotion.invert` und `mirror` in Normalisierung und Segmentierung. Die Merkmale hängen nicht mehr von der Spiegelung ab; gespiegelt wird nur die Anzeige.
- **Synthetik:** Ein Körpermodell im Körperframe mit Drehwinkel (Profil links/rechts, frontal, Umdrehen) ersetzt die frontale Tabelle.
- **Varianten** von `lean`: `forward_tap`, `back_tap`, `forward_hold`, `back_hold` (`lean_dir` = `forward`/`back`). Das Frei-Protokoll enthält zusätzlich „Umdrehen“; das darf kein Laufen auslösen.

**Street Fighter (Teil 3): Muss sich die Verarbeitung ändern, wenn sich die Figur dreht? Nein.**
- Das Steuerkreuz kennt nur links/rechts. Street Fighter wertet das relativ zur Seite der Figur aus: zum Gegner = vor, vom Gegner weg = zurück **und Blocken**. Das gilt in allen Steuerungsarten (Classic, Modern) und lässt sich nicht umstellen.
- Wir liefern vor/zurück im Körperframe plus `facing`. Teil 3 drückt `screen_direction(move, facing)`, also die Richtung, in die die Person in der gespiegelten Ansicht schaut. Steht die Kamera neben dem Spielbildschirm, entspricht die gespiegelte Ansicht den Bildschirmrichtungen.
- **Spiegelprinzip:** Die Person steht wie ihre Figur, mit Blick zum Gegner. Springt die Figur über den Gegner (Seitenwechsel), dreht sich die Person mit um. Die Blickrichtung wird aus der Pose neu erkannt; Messung, Kalibrierung und Automat bleiben gleich. Dreht sich die Person nicht mit, sind vor/zurück vertauscht, bis sie sich umdreht.
- Zurücklehnen = zurück halten = Blocken bei einem Angriff. Die Klasse `block` (Deckung) drückt in Teil 3 ebenfalls „zurück“ (`screen_direction(-1, facing)`); Ducken + zurück = tiefer Block. Die Vormerkung vom 2026-10-19 ist damit gelöst: Die Blickrichtung der Person ersetzt die der Figur.
- Empfehlung: Steuerungsart **Modern** in SF6. Spezialangriffe laufen dort über die SP-Taste statt über Bewegungseingaben wie ↓↘→, die ebenfalls von der Seite abhängen.

**Verworfen:**
- *Seite der Figur aus dem Spiel auslesen* (Bildschirmanalyse oder Speicher), damit vor/zurück auch ohne Mitdrehen stimmt: aufwendig, spielabhängig und mit dem Spiegelprinzip nicht nötig.
- *Bildschirm vor der Person, Kamera seitlich daneben:* Bei einem Seitenwechsel kann sich die Person nicht mitdrehen, ohne vom Bildschirm wegzuschauen. Vor/zurück wären danach vertauscht.

**Risiken, bei der Abnahme prüfen:** MediaPipe verwechselt im Profil manchmal links und rechts und schätzt die verdeckte Seite ungenau. Das betrifft die Varianten „linke/rechte Hand“ und „linkes/rechtes Bein“ (in Teil 2 prüfen). `facing_threshold` und die Lehnschwellen mit echten Personen einstellen: beide Blickrichtungen, Kopf zum Bildschirm gedreht, Kampfhaltung leicht vorgebeugt.

## 2026-10-25 – Profilansicht mit echten Aufnahmen geprüft

Ohne Person vor der Kamera wurden die Profil-Risiken mit **echten Fotos und Videos** geprüft: 21 frei lizenzierte Fotos (Openverse/Wikimedia, CC/gemeinfrei; Boxen, Fechten, Karate, Taekwondo; in 16 erkennt MediaPipe eine Person) jeweils im Original und gespiegelt, außerdem 2 Videos (Fechten in Seitenansicht, Boxtraining mit Interviews). Ausgewertet wurde mit MediaPipe `full` und der Live-Kette (Status, Merkmale, Kalibrierung, Laufsteuerung).

**Ergebnisse:**
- **Links/rechts:** In allen 17 Ansichten mit eindeutiger Blickrichtung (9 Fotos, original und gespiegelt) passt die sichtbare Seite zur Blickrichtung. Eine Verwechslung trat nicht auf, nur in frontalen und halbfrontalen Bildern; dort ist die Blickrichtung ohnehin unbestimmt.
- **Verdeckte Seite:** Die abgewandte Seite hat oft eine Visibility von 0,3–0,6. Mit der alten Regel (alle Schlüsselgelenke ≥ 0,5) galten **alle** echten Profile als „nicht ganz im Bild“, die Kalibrierung wäre nie gestartet. Die Paar-Regel (`KEY_PAIRS`) ist also nötig.
- **Blickrichtungs-Score:** Echte Profile liegen bei ±0,12–0,26 (Synthetik: 0,31), frontale Personen meist bei |0,01–0,09|. Ausreißer gibt es aber bis 0,15 (Sprung auf eine Kiste mit Füßen zur Kamera). Im Interview-Video wechselte die Blickrichtung dadurch 21-mal ohne Grund.
- **Kampfhaltung:** In echten Grundstellungen liegt der Kopf 0,1–0,45 Rumpflängen vor der Hüfte, bei einer Rumpfneigung |dx/dy| bis ~0,25 (Fechten im Ausfall 0,46). Bei aufrechter Kalibrierung stünde ein Spieler in Kampfhaltung also schon kurz vor der Schwelle 0,30 und liefe beim leichtesten Vorbeugen los.

**Änderungen:**
- `facing_score` ist NaN (unbestimmt), wenn die Schultern im Bild breiter als `preprocessing.max_shoulder_width` sind (0,6 Rumpflängen; frontal 0,7–0,9, halbseitliche Kampfhaltung wie beim Fechter bis ~0,6). Die letzte Blickrichtung bleibt dann stehen. Ergebnis: Frontale Fotos sind alle unbestimmt, alle Profile werden erkannt. Im Fechtvideo wechselt die Blickrichtung nur an den 3 Szenenschnitten, im Interview-Video 13-mal statt 21-mal (der Rest sind echte Schnitte zwischen verschiedenen Personen).
- **Kalibrierung in Kampfhaltung:** statt „aufrecht“ (Neigung ≤ 0,15) jetzt `calibration.max_tilt` 0,35 (Kampfhaltung ja, Vorbeugen wie beim Schuhebinden nein). Die Baseline enthält damit die Spielhaltung. Hinweis im HUD: „Seitlich zur Kamera in Kampfhaltung ruhig stehen“. Die Nachführung von L0 verlangt weiterhin aufrechten Stand.
- **Profil-Prüfung der Kalibrierung über die Mehrheit der Frames** im 2-s-Fenster statt Neustart bei jedem einzelnen Frame unter der Schwelle (echte Scores liegen oft knapp darüber).
- Synthetik: Schulterbreite realistisch (frontal 0,79 statt 0,57 Rumpflängen).

**Weiter offen (nur mit Person prüfbar):** wie weit Menschen sich bequem **zurücklehnen** (vermutlich weniger als vor), also ob `enter_threshold` 0,30 rückwärts erreichbar ist; Schnelltest siehe README/Aufnahmeanleitung.

## 2026-11-15 – Minimalumfang bis zur KI-Con, Review nur auffälliger Clips

**Entscheidung:** Bis zur Demo (11.01.2027) nur noch, was Demo und Exposé-Auswertung brauchen. Aufnahmeplan: P01 2× basis + sequenz + frei, P02–P05 je basis + frei (+ sequenz), `special` entfällt. Kein komplettes Review: `dataset_index --suspicious` listet gültige Clips/Cues ohne automatischen Onset, mit aktiver Dauer außerhalb Median/2 … 2·Median der Klasse (ab 5 Einheiten je Klasse) oder Sichtbarkeit < 0,6 (Gesamt bzw. Hände/Füße je Klasse; Ablehnung erst unter 0,5). Nur diese werden per `review --list` angesehen; für alle anderen gelten in Teil 2 die automatischen Onset/Offset-Werte.

**Begründung:** Ein Review aller ca. 500 Clips kostet Stunden; die automatische Segmentierung ist für saubere Clips zuverlässig, Fehler häufen sich bei genau diesen drei Mustern.

**Verworfen:** eigenes Skript für die Liste (Regel: vorhandene CLI erweitern); komplettes Review.

## 2026-11-21 – Teil 2: Training gebaut, mit Synthetik geprüft

**Installation:** `uv add torch` → 2.15.0+cpu (das PyPI-Wheel für Windows ist CPU-only). Die Smart App Control blockiert es nicht. torch läuft im selben Prozess mit PyQt5, MediaPipe und OpenCV (Test mit Fenster und Backprop), und `main.py` startet unverändert (Replay). Im Lock ändern sich mediapipe, opencv-contrib-python und numpy nicht, es kommen nur Pakete hinzu (die Linux-CUDA-Pakete stehen nur als Marker darin). Der Fallback auf sklearn war nicht nötig.

**Eingabe:** `core/action.py`. `frame_features` ergibt 51 Merkmale pro Frame im Körperframe: 23 Gelenke (x, y), Hüftgeschwindigkeit (x, y), Hüfthöhe, Kopfversatz minus `head_baseline` der Kalibrierung und Knöchelhub. `make_window` interpoliert die letzten 0,5 s per `np.interp` auf 16 Zeitpunkte. Vor dem ersten Frame und bei NaN steht 0 und die Maske ist false; die Maske geht als zusätzlicher Kanal ins Netz. Zwischen 16 und 30 FPS weichen die Fenster höchstens um 0,06 Rumpflängen voneinander ab (Test). Live und offline nutzen dieselben Funktionen.

**Labels:** [Onset, Offset] trägt die Klasse, der Rest ist idle. Onset und Offset kommen aus `annotations.csv`, sonst aus der automatischen Segmentierung. Ein Clip-Modus-Clip ohne Onset, mit abgelehntem Review oder mit einer Klasse außerhalb der Liste entfällt; in einer Sequenz wird stattdessen nur das Fenster dieses Cues ignoriert. Je 2 Frames um Onset und Offset zählen nicht im Loss. Klassen ohne einen einzigen Frame (in der Synthetik crouch, block) lässt das Modell mit einer Warnung weg. lean ist eine eigene Klasse und steht in `model.json` unter `passive_classes`.

**Modell:** kausales 1D-CNN mit 3 Conv-Schichten (64 Kanäle, Kernel 3, Dilatation 1/2/4, damit der letzte Zeitschritt 15 der 16 Punkte sieht), danach linear auf den letzten Zeitschritt: 35 k Parameter. AdamW, Klassengewichte (inverse Häufigkeit), früher Abbruch auf das Macro-F1 der Validierung (Geduld 6, höchstens 40 Epochen), 4 Threads, Seed 0. Augmentierung: Links-rechts-Tausch, Tempo ×0,85/×1,15, Rauschen σ = 0,002.

**Split:** ab 3 Personen ist die letzte Person der Test, sonst die Session mit den meisten Klassen. Die Validierung ist eine weitere Person, wenn mindestens 3 Trainingspersonen bleiben, sonst 20 % der Clips (zufällig, nach Clip, nicht nach Frame). `--eval` macht Leave-one-person-out.

**Synthetik:** `make_synthetic_recording.py --dataset data_synth` erzeugt 3 Personen (S01–S03) mit unterschiedlicher Blickrichtung, Größe, Position, Bildrate (30/16,7/25 FPS), Tempo und Lehnweite: basis, frei (Wippen, Umdrehen) und 2× sequenz, 203 Clips. Die Synthetik kann nur idle, lean, jump, punch und kick. Ergebnis: LOPO Accuracy 0,88, Macro-F1 0,78 (Zufall 0,20); die meisten Fehler sind lean ↔ idle an den Segmentgrenzen. Laufzeit ~2 min auf der CPU. Die Zahlen sagen nichts über echte Daten aus, sie zeigen nur, dass die Pipeline funktioniert.

## 2026-11-28 – Start/Stopp der Aufnahme per Geste

**Entscheidung:** `collect.gesture: true`: Hand über den Kopf (Handgelenk ≥ 0,4 Rumpflängen über der Nase, sichtbar, 1 s gehalten) startet bzw. stoppt die Aufnahme. Nach der Kalibrierung (auch nach einem Besucherwechsel) wartet der Ablauf im neuen Zustand `hold` auf den Start. Stopp während eines Einzelclips verwirft den Clip (er wird wiederholt, nichts Halbes landet in den Daten). In `sequenz`/`frei` wird die Geste während der Aufnahme ignoriert, weil dort Strecken/Winken vorkommen.

**Begründung:** Gäste sollen ohne Tastatur starten und pausieren können. MediaPipe Pose liefert keine Finger, eine offene Handfläche ist nicht zuverlässig erkennbar; „Hand über den Kopf“ ist robust und kommt in keiner Klasse vor (Block: Hände vor dem Gesicht, Sprung: kürzer als 1 s). Im Code ist der Standard `False` (alte Tests und Abläufe unverändert), in `config.yml` an.

## 2026-11-29 – Feste Kameraseite statt Umdrehen

**Planänderung:** Der TV steht vor der Person, die Kamera seitlich. Die Person schaut beim Aufnehmen und Spielen immer nach vorn zum TV und dreht sich nie um. Das ersetzt das Spiegelprinzip vom 2026-10-25 (Person dreht sich mit der Figur um).

**Umsetzung:** `camera_side: left|right` in config.yml (Standard `left`) und `--camera_side`. Daraus folgt die feste Blickrichtung im ungespiegelten Bild: Kamera links → `facing` −1 (die Kamera sieht die linke Körperseite, die Nase zeigt im Bild nach links), Kamera rechts → +1. Hergeleitet aus der Geometrie, beim Live-Check mit Person zu bestätigen. Die Erkennung aus der Pose (`facing_score`) überschreibt nichts mehr; widerspricht sie länger als 1 s eindeutig, zeigt das HUD „Kameraseite falsch eingestellt?“. Clips speichern `camera_side` in den Metadaten, `train.py` nutzt es für die Merkmale (alte Clips ohne Angabe: automatisch wie bisher). Aufnahmen mit Kamera links und rechts sind im Körperframe gleichwertig und werden gemeinsam trainiert (Test: derselbe Clip horizontal gespiegelt, Gelenknamen unverändert, ergibt dieselben Merkmale).

**Entfernt:** Mischen der Blickrichtung im Aufnahmeplan, „Umdrehen“ im Frei-Protokoll, Test in beiden Blickrichtungen im Live-Check.

**Offen für Teil C:** Seitenwechsel der Figuren im Spiel per Umschalter (Taste, später evtl. automatisch); kehrt nur die Gamepad-Richtung um, Daten und Modell bleiben gleich.

## 2026-11-29 – Kamera ohne MJPG

Mit `camera.mjpg: true` (DSHOW) lieferte die integrierte Kamera YUY2 mit ~1 FPS und schwarzem Bild („KEINE PERSON“). `--camera.mjpg false` und `--camera.backend msmf` liefern beide ein Bild mit ~30 FPS. Standard jetzt `mjpg: false` (DSHOW bleibt, 1280×720 YUY2 @ 30 FPS gemessen). Unabhängig von `camera_side`.

**Nachtrag:** Auch ohne MJPG fiel DSHOW später wieder auf ~1 FPS/schwarz zurück, MSMF lief. Standard jetzt `camera.backend: msmf` (Befehle brauchen nur noch `--camera_side left|right`).

## 2026-11-29 – Geführter Live-Check, Zähler pro Klasse

`--app check` zeigt Schritt für Schritt aus `protocols/check.yml` (kalibrieren, 3× kurz vor, 3× kurz zurück, je 1× 2 s halten, 5 s Ruhe) groß die Anweisung und einen Zähler, piept bei Erreichen und fasst am Ende zusammen (erkannt / Fehlauslösungen). Keine neue Erkennung: `LeanCheck` (in `core/locomotion.py`) zählt nur die Ereignisse des `HeadLeanController` (`tap`, `hold_start` + `lean_duration_s`); andere Klicks/Halte-Starts nach der Kalibrierung zählen als Fehlauslösung. Läuft im vorhandenen `LocomotionModule` statt in einem neuen Modul (weniger Code). Aufnahme-HUD: Anweisung und Gesamtfortschritt gab es schon, ergänzt ist nur der Zähler pro Klasse („SCHLAG – rechte Hand · 3/16“). Alle Startbefehle per Replay und die Kamera (MSMF, 29,7 FPS) geprüft.

**Nachtrag (Aufnahme `record/check.pickle` ausgewertet):** Kameraseite links → `facing` −1 bestätigt (Score zu 93 % negativ, Vorlehnen ergibt d > 0). Vorlehnen in Kampfhaltung hob `ankle_lift` auf ~0,5 (Ferse hebt sich) und löste die Tritt-Sperre (0,35) aus → `gate.ankle_lift` 0,6. Die „kurzen“ Lehnungen dauerten 0,9–2 s und wurden korrekt zu Halten (`hold_after_s` 0,3); der Check zählte Halten in der richtigen Richtung im Klick-Schritt fälschlich als Fehlauslösung → jetzt Hinweis „zu lange gelehnt“, keine Fehlauslösung. Mit der Aufnahme nachgespielt: alle 6 Vorlehnungen erkannt (vorher 2 gesperrt).

**Nachtrag:** Kein eigenes `--app check` mehr – der geführte Check läuft automatisch in der Live-Ansicht (`uv run python main.py --camera_side left|right`), die Zusammenfassung bleibt 8 s stehen, danach normale Live-Ansicht. Ein Befehl statt zwei.

**Nachtrag (Entscheidung der Person):** Echte Lehnungen dauerten 1,1–2 s; ein Klick verlangt Rückkehr nach `hold_after_s` 0,3 s, erst ab ~1,3 s wäre die Hälfte ein Klick (Laufen beim Halten dann zu träge). Daher zählt im Check-Schritt `lean` („3× nach vorne lehnen“) jedes Lehnen in die richtige Richtung, ob Klick oder Halten – im Spiel bewegt beides die Figur. Steuerung unverändert; Hinweis „zu lange gelehnt“ wieder entfernt.

## 2026-11-29 – Aufnahme langsamer

`basis.yml`: `countdown_s` 2 → 5 s (Anweisung groß im Bild), `pause_between_s` 1 → 2 s. Bei der ersten echten Test-Aufnahme reichte die Zeit nicht zum Lesen. Eine volle basis-Session (86 Clips) dauert dadurch ca. 6 min länger.

## 2026-11-29 – Kamera 640x480, Projektil, Runden

**Kamera:** dshow + MJPG 640x480 (öffnet in ~3 s; msmf braucht 30–35 s). Das frühere Schwarzbild/1 FPS kam von einem zweiten Prozess an der Kamera (Camo, zweites Fenster). Neu: Selbsttest nach dem Öffnen (1,5 s, ausgewertet wird nur die 2. Hälfte, weil die Kamera ~0,5 s mit 4 FPS anläuft): Helligkeit > 10 und ≥ 8 FPS, sonst dshow YUY2 640x480, dann msmf 640x480; gewählte Variante im HUD und in den Clip-Metadaten (`camera.variant`), bleibt alles schlecht → HUD „KAMERA BELEGT?“. Die Schwelle 8 statt 15 FPS: Bei Abendlicht liefert die Kamera wegen der Auto-Belichtung nur 16–18 FPS – das ist kein Fehler; manuelle Belichtung (−5) gibt 30 FPS, aber ein fast schwarzes Bild (Helligkeit 11).
**FPS mit GUI** (gemessen, Akku 7 %, Abendlicht): 16,1 FPS, begrenzt durch die Kamera (17 FPS); Pose 40 ms, Zeichnen 3,3 ms (640x480, Verlaufsgraph bei der Aufnahme aus). `lite` statt `full` brachte nur ~1 FPS (Inferenz 42 vs. 50 ms am Testbild) → **`full` bleibt**, Abweichung von der Vorgabe „lite, wenn < 20 FPS“, weil lite das Problem (Licht/Akku) nicht löst und schlechtere Landmarks liefert. Für ≥ 20 FPS: Netzteil + helles Licht.
**Projektil** (`special`): gedreht = 2 von 3 (Schulterbreite > 0,6, Hüftbreite > 0,30, Fußlänge < 0,20 Rumpflängen; Hysterese 0,5/0,25/0,25; 0,15 s). Begründung: 1922 echte Profil-Frames (P00): Schulter P95 0,47, Hüfte P95 0,26, Fuß P5 0,26; gedreht ~0,8/0,4/0,1 (Synthetik, Fotos). Auf allen Profil-Daten nur ein Fehlalarm (Block-Clip, 3 Frames); echte Drehungen (Beinahe-Sturz, Weg zum Laptop) erkannt – dort war die Fußlänge nur 0,21–0,29, Schultern/Hüfte tragen. Stoß: schnellere Hand > 3 Rumpflängen/s Richtung TV und danach > 0,6 vor der Schultermitte (TV-Richtung = feste Blickrichtung aus camera_side; links/rechts der Hand egal). Gedreht: Laufen gesperrt, Blickrichtung bleibt fest, keine Neukalibrierung (die startet nur nach Abwesenheit), HUD „PROJEKTIL BEREIT“. Training ohne Ausschluss von special. Live: `resolve_action` – gedreht wird punch/Stoß zu Projektil, im Profil special → idle. Schwellen nach den ersten echten Projektil-Clips prüfen.
**Runden:** `collect.rounds` – nach jeder Runde neue Session (eigene session_id, Plan mit anderem Seed), 60 s Pause mit Countdown, Esc speichert alles. `_panel_text` bricht lange Anweisungen um (640 px).

**Korrektur (gleicher Tag):** 640x480 ist bei der Laptop-Kamera ein 4:3-**Mittelausschnitt** (gemessen: Ähnlichkeit mit dem Mittelausschnitt des 720p-Bildes 0,90, mit dem ganzen Bildwinkel 0,79) – man sah nur den Kopf, Fenster und Schrift waren zu klein. Zurück auf **1280x720 dshow MJPG** (voller 16:9-Winkel, Selbsttest 32 FPS). Ersatzvarianten jetzt 16:9: dshow YUY2 640x360, msmf 1280x720. Gemessen mit GUI und Netzteil: 22,8–25,4 FPS, Pose 23–28 ms, Zeichnen 2,7 ms. Die frühere Annahme „720p zeichnen ist zu teuer“ war falsch: Die 6–11 FPS kamen von YUY2 (720p nur ~10 FPS) und dem gedrosselten Akkubetrieb.

**Nachtrag (Live-Test mit Person):** 16,7 FPS kommen von der Kamera (Intervall 60 ms, Auto-Belichtung bei Zimmerlicht); Pose 23 ms, Zeichnen 2,5 ms. Gain wird nicht unterstützt, Belichtung −5 gibt 30 FPS aber Helligkeit 12 → nur mehr Licht hilft. Für die Aufnahme unkritisch (Lücken 60 ms < 200 ms, `make_window` rechnet auf feste Zeitpunkte um). HUD: „PROJEKTIL BEREIT“ nur bei Status ok + kalibriert, als grüner Hinweis rechts (frontal vor dem Laptop sitzend sah wie „gedreht“ aus, und die rote Warnung überdeckte die Anleitung); Check-Panel ab 0,40 h unter den Warnungen; Schritt „kalibrieren“ ohne eigenes Panel (das Kalibrier-Panel zeigt es).

## 2026-11-29 – Startsignal, längere Clips, Projektil nur Brust zur Kamera

**Startsignal:** Bisher begann der rote Balken (Aufnahme) mit dem Vorlauf 1 s *vor* „LOS!“ – die Person hat sich in Runde 1 (Session 20261129-213205) am roten Balken orientiert und ist damit ~1 s vor LOS gestartet. Neu: „LOS!“, langer hoher Piep (1200 Hz, 0,3 s) und roter Balken kommen gleichzeitig; der Vorlauf (`pre_roll_s` 1 s, Ruhe vor der Bewegung fürs Training) läuft unsichtbar im Countdown mit. `countdown_s` = Zeit bis „LOS!“ (5 → 4 s). Labels/Segmentierung unverändert (`cue_frame` = LOS); für Runde 1 die Onsets beim Training prüfen.
**Längere Clips:** `duration_s` je Klasse +0,5 s (punch 3,0, kick/jump/crouch/block 3,5, lean 4,0, special 4,5; idle 4,0) – Wunsch der Person, die Bewegungszeit war zu knapp.
**Projektil nur Brust zur Kamera:** Mit dem Rücken zur Kamera sind die Hände verdeckt, der Stoß wird nicht erkannt. Absprache: Projektil nur mit Brust zur Kamera. `weg_von_kamera` aus basis.yml/config.yml entfernt; die 9 vorhandenen Clips in `data/annotations.csv` als `rejected` markiert (Rohdaten bleiben, Person will keine Daten löschen). Die Regel „gedreht“ selbst bleibt symmetrisch (Merkmale vorn/hinten gleich).

## 2026-11-29 – Teil B2: Labels am Höhepunkt, Geschwindigkeit, Augmentation, Cross-Session, flüssiges Laufen

**Alte Sessions:** `train.min_fps: 15` (config.yml) – die drei Test-Sessions mit 6–10 FPS (25 Clips) fallen beim Training weg, bleiben aber gespeichert.
**Labels am Höhepunkt statt Segment:** Gemessen (2 Runden P00): die Segmente der Bewegungsenergie waren viel zu lang (punch Median 1,3 s, special 2,6 s), und der Start lag je Session anders – Runde 1 Höhepunkt im Median 0,5 s nach LOS (Person startete beim roten Balken), Runde 2 1,1 s. Neu (`train.peak_core`): Signal je Klasse im Körperframe (punch/special: vordere Hand vor der Schultermitte, special nur während „gedreht“; kick: Fuß hoch/vorn; jump/crouch: Hüfthöhe; block: Handgelenke über der Nase; lean: |Kopfversatz − Baseline|), 5 Frames geglättet (sonst war beim Block ein Ausreißer-Frame der Höhepunkt). Gesucht wird im alten Segment. Impuls-Klassen: Kernfenster [Höhepunkt − 0,30 s, + 0,10 s]; Halte-Klassen: zusammenhängende Phase > 50 % der Spitze über der Ruhe (25-%-Quantil), lean > `enter_threshold`. 0,15 s davor/danach ohne Loss, Rest idle. Ohne Höhepunkt (Mindesthub `MIN_PEAK`) wird der Clip ausgelassen (1 Clip). Ergebnis Kernfenster: Impulse 0,35–0,37 s, crouch 1,1 s, block 1,1 s, lean 1,25 s (vorher 1,3–2,6 s). Kontrolle: Klassen-Atlas `reports/action/atlas_<klasse>.png` (alle Clips am Höhepunkt ausgerichtet, Mittel ± Streuung, Strichfiguren).
**Merkmale:** zusätzlich die Geschwindigkeit der Gelenke, berechnet in `make_window` (kausale Differenz zur vorigen Stützstelle, pro Sekunde, `n_vel`) – dadurch live und offline automatisch dieselbe Rechnung (Test: `ActionClassifier` Frame für Frame = ganzer Clip). Netz: 98 Eingangskanäle, ~45 k Parameter.
**Augmentation** (nur Training, jede Epoche neu): Tempo 0,7–1,4×, Skalierung ±10 %, Drehung ±8° um die Hüfte, Rauschen 0,02 Rumpflängen, Gelenk-Dropout 5 %, Zeitversatz ±0,1 s, dazu Links-rechts-Tausch.
**Evaluation:** mit einer Person jede Session einmal als Test (beide Richtungen), Mittelwert; ab 2 Personen Leave-one-person-out. Das finale Modell lernt auf ALLEN Daten mit der mittleren besten Epochenzahl der Evaluation. Ersetzt den alten Einzel-Split.
**Laufen flüssig:** `early_press: true` (Taste an, solange gelehnt; kurzes Lehnen = kurzer Schritt), `release_delay_s: 0.08`. Während einer Sperre (Tritt, Sprung, Ducken, Projektil) bleibt die Ausgabe eingefroren statt loszulassen (vorher: laufendes Lehnen wurde abgebrochen). Ereignisse tragen jetzt `event_dir`, damit der Live-Check auch mit early_press zählt.
**Live-Test:** `--app live` lädt `models/action` (`action:` in config.yml) im LocomotionModule (`ActionClassifier`, torch 1 Thread) und zeigt rechts die erkannte Aktion (`resolve_action`) groß plus die Wahrscheinlichkeiten – noch ohne Tasten.
**Vergleich (Cross-Session P00, 213205 ↔ 221605, Mittel Macro-F1):** 0,5 s + Aug 0,837 | 0,5 s ohne 0,861 | **0,8 s + Aug 0,848** | 0,8 s ohne 0,878. **Fenster 0,8 s** ist in beiden Fällen besser → Standard (`TrainConfig.window_s`). **Augmentation bleibt an**, obwohl ohne das Macro-F1 höher ist: ohne Augmentation übersieht das Netz echte Aktionen (jump→idle 0,20, punch→idle 0,12, lean→idle 0,24), mit Augmentation höchstens 0,04–0,08; der Hauptfehler mit Augmentation, special→punch 0,15, wird live durch `resolve_action` aufgefangen (gedreht: punch = Projektil). Außerdem soll das Modell auf der KI-Con fremde Körper verallgemeinern – das misst eine Person nicht. `--compare` wählt deshalb nicht automatisch das höchste Macro-F1, sondern trainiert final die eingestellte Variante. Finales Modell: alle 195 Clips, 16 Epochen, 44 104 Parameter; live 1,3 ms pro Frame.

## 2026-11-30 – Teil C: Spielsteuerung per Tastatur (`--app play`)

**Spiel:** Capcom Arcade 2nd Stadium (Steam) + Street Fighter Alpha 3, Ryu/Ken. TV = Spiel im Vordergrund, Laptop = PoseFighter-Fenster (SignalHub merkt sich die Fensterposition, keine eigene Option nötig; das Fenster holt sich beim Zeichnen nie den Fokus).
**Ausgabe:** `SendInput` mit Scancodes per ctypes (kein neues Paket), Code in `core/action.py` (`KeyboardSender`, `KeyOutput`, `ActionEvents`, `GameController`, `Hotkeys`, `foreground_title`), Anbindung im `LocomotionModule`. `--app live` bleibt ohne Tasten. Belegung in `keys:`, Schwellen in `actions:` (config.yml).
**Richtung:** „vor“ = zum Gegner, nur aus der Spielerseite (`keys.player_side`, F8 schaltet um); `camera_side` wirkt nur auf den Körperframe. Block = zurück halten (Vorrang vor Laufen), Ducken = runter halten, beides = runter+zurück.
**Ereignisse:** Impulse (punch, kick, jump, special) nach `resolve_action`: p > 0,7 in 2 Frames → einmal, erneut erst nach Abreißen und 0,3 s Sperre (sonst doppelt, weil das Netz einen Schlag länger als 0,3 s sieht). Halten (crouch, block) mit Hysterese 0,5/0,35. Projektil = Folge ↓, ↓+vor, vor+Schlag (`keys.special_steps`, Schritt 33 ms, letzter `tap_ms`); während der Folge ruhen die Halte-Tasten. Jeder Schritt steht mindestens seine Dauer an (Ausgabe-Thread, 2-ms-Takt), auch wenn ein Tick spät kommt.
**Sicherheit:** Tasten nur bei Spiel im Vordergrund (`keys.window_title` im Fenstertitel), kalibrierter Person, nicht pausiert (F9). Sonst sowie bei F8, Beenden, Fehler (atexit) sofort alles los; Wachhund 0,4 s ohne neues Bild (Kamera weg) → alles los. F8/F9 per `RegisterHotKey` (global, das Spiel sieht sie nicht). Die echte Tastatur bleibt nutzbar.
**Plan B** (falls das Spiel SendInput ignoriert): virtuelles Xbox-Pad (vgamepad/ViGEmBus) – nur falls nötig.
**Nachtrag 2026-11-30:** Fenstertitel des Spiels ist `CapcomArcade2ndStadium` (ohne Leerzeichen). Projektil-Bewegung sendet die Super-Eingabe ↓↘→↓↘→ + Schlag: voller Balken → Max-Attacke, sonst Hadouken (Person entschieden; ca. 0,1 s später als nur ↓↘→). Seitenwechsel bleibt manuell per F8 (Person entschieden; automatisch ginge nur über Spielbild/Speicher). Erster Spieltest: nur ~4 FPS, CPU gedrosselt (~1,2–1,6 GHz unter Last, Spiel ~1,4 Kerne) → Verzögerung kommt von der Bildrate, nicht von den Tasten.
**Leistung 2026-11-30:** Windows-Energiemodus auf „Beste Leistung“ gestellt (`powercfg /overlaysetactive ded574b5-…`): CPU unter Last 2,6–2,8 statt 1,2–1,6 GHz. Locomotion-Graph im Spiel aus (Zeichenzeit). Im Spiel setzt sich PoseFighter auf Priorität „höher als normal“ (nicht „hoch“, sonst ruckelt das Spiel); danach 12 statt 4 FPS gemeldet (vor der Priorität). Pose-Modell bleibt `full`: unter Spiel-Last lite 51 ms vs. full 58 ms Inferenz – kaum Gewinn, und das Netz ist mit full-Landmarks trainiert. Startbefehl bleibt kurz: `uv run python main.py --app play --camera_side left|right`.
**Leistung, zweiter Schritt (2026-11-30):** Mit Spiel und Person: Kamera 16,7 FPS (Auto-Belichtung), Pose 45–59 ms (ohne Spiel 24 ms), Schleife ~85 ms → ~12 FPS; Capture→Taste 73 ms. Pose-Inferenz im eigenen Thread getestet (MediaPipe gibt den GIL frei) und **verworfen**: die Hauptschleife zeichnet dann 30×/s und bremst die Inferenz (55 → 72 ms), 10,5 statt 12 FPS; Code wieder entfernt. `engine.history` 10 statt 150 bringt nur ~6 ms. Grenze ist die CPU mit dem Spiel daneben (iGPU und CPU teilen sich 15 W). Deshalb Impuls schon nach 1 Frame mit p > 0,8 (statt 2 Frames mit p > 0,7; spart ~85 ms). Overlay: Spiel-Panel unten links, Warnungen im Spiel tiefer (verdeckten HUD und Panel).

## 2026-12-21 – Seitenwechsel automatisch aus dem Spielbild (`core/screen_side.py`)

**Warum Spielbild:** kein Speicher-Auslesen, kein Overlay, kein HUD (HUD-Farben in SF6 unzuverlässig, Entscheidung 20.12.). Nur Pixel lesen, nie Fokus. **dxcam** (Desktop Duplication, MIT, neues Paket) statt mss: E2 am Gaming-PC (20.12.) im Vollbild 3,7 ms Aufnahme, 0 Fehler, 0 schwarze Bilder, 11 % eines Kerns (mss am Laptop 33 ms). Eigener Daemon-Thread „unter normal“, 8 Prüfungen/s, Bild sofort auf 256 px; live gemessen 5–8 ms je Prüfung.
**Verfahren (kein Netz, kein Training):** 3-Klassen-Farbmodell (HSV-Histogramm H 30 × S 16 für MEIN, CPU, HINTERGRUND), gelernt an jedem Rundenstart an den Startplätzen; je Pixel p = M/(M+C+H) > 0,6 → Figur. Lage = gewichteter Median x; gültig nur bei genug Masse, kompakt (≥ 50 % der Masse in ±0,1 Bildbreite), ohne Überlappung. Zweite, unabhängige Dimension **Bewegung (Kontingenz):** hält PoseFighter eine Bildschirmrichtung ≥ 0,25 s, muss sich x_mein − x_cpu in diese Richtung ändern (Stimmen mit Verfall, Halbwertszeit 3 s). Umschalten nur bei 2 Prüfungen hintereinander mit anderer Farbseite, Kampfbild, nicht unsicher, Bewegung nicht dagegen. `side_auto.mode` off | shadow | on; F8 bleibt Notknopf und gilt als Wahrheit (Log: „Fehlumschaltung?“ / „verpasst“).
**Abweichungen vom ersten Entwurf (aus den E2b-Daten 21.12.):**
- **Rundenstart:** Rundenwechsel dauern nur 0,4–0,7 s Übergang (nicht ≥ 1 s), dunkle Bilder kommen auch bei Drive Impact/Critical Art. Zuverlässig ist: SF6 macht das Bild bei „ROUND n“ und „FIGHT“ kurz **grau** (Sättigung < 0,4 × Median der letzten 5 s); danach stehen beide Figuren ~2 s an den Startplätzen → 0,4–1,5 s nach dem grauen Bild lernen und Seite = `start_side`. Kein 8-s-Abstand (ROUND und FIGHT liegen 1,5 s auseinander, beide dürfen lernen).
- **Startplätze** x 0,06–0,32 / 0,68–0,94, Band y 0,30–0,90 (an E2b-Bildern gemessen; die ersten Startwerte lagen zu weit innen).
- **Streuung → Kompaktheit:** Standardabweichung war durch einzelne Hintergrundpixel fast immer > 0,15; robuster Median + Anteil in ±0,1.
- **Bewegungs-Sperre** erst bei Summe < −1 (erster Entwurf: < 0). Eine einzelne Gegenstimme (getroffen beim Vorlaufen) blockierte sonst sekundenlang, weil die Summe nur asymptotisch gegen 0 verfällt.
**Auswertung** (`--eval`, offline über die E2-Bilder alle 0,5 s, Tasten aus messwerte.csv; Wahrheit von Hand in `wahrheit.csv`, Überlappungen/Sprünge/Zwischensequenzen nicht bewertet; bewertet ab dem ersten Rundenstart): Training Stage A (Chun-Li/Ryu) richtig 77,9 %, falsch 0,8 %, unsicher 21,3 %; B (Juri/Cammy) 57,1 / 2,4 / 40,5 %; C (JP/Ken) 76,8 / 4,3 / 18,8 %. Chinatown (E2 Lauf 2) 2,1 / 0,0 / 97,9 %; Genbu Temple 20,0 / 0,0 / 80,0 %. Die „falsch“-Fälle sind fast alle Umschalt-Verzögerung direkt nach einem Seitenwechsel: offline 2 Bilder/s → `confirm` 2 = 1 s, live 8/s = 0,25 s. Bunte Bühnen: Farben streuen über den Hintergrund → fast immer „unsicher“, aber nie falsch (gewollt: im Zweifel nichts tun). **Ergebnis: Kriterium (Training falsch ≤ 2 %, unsicher ≤ 30 %) nur von Lauf A erfüllt → `mode` bleibt `shadow` bis zum Test im Spiel.**
**Verworfen:** MediaPipe Pose aufs Spielbild (nur ~1/3 der Bilder mit genau 2 Figuren, 36 ms; Test vom 20.12.), Farbsuche ohne Hintergrund-Klasse (Chinatown meist falsch), HUD jeder Art, Kreuzung als eigene Dimension.
**Betreuer-Regeln:** Versus gegen CPU, Bühne **Training Stage**, CPU-Figur mit anderer Farbe als die des Besuchers (nie dieselbe Figur), Tastatur = 1P, HDR aus, F8 = Notknopf.

## 2026-12-29 – Spielprofile: Street Fighter 6 als Standard, aufgeladene Super

**Profile:** `game_profiles` in config.yml, je Spiel eine flache Liste „Punktschlüssel: Wert“ (`sf6` = Modern, `sf6_classic`, `sfa3`), Auswahl über `game` bzw. `--game`. Die Werte werden vor dem Start als Parser-Defaults gesetzt (`parser.set_defaults`), weil SignalHub die config.yml selbst noch einmal liest: So gelten sie an beiden Stellen, und CLI-Argumente gewinnen weiter. Schlag, Tritt, Folgen und Fenstertitel stehen damit im Profil, die gemeinsamen Bewegungstasten (w/a/s/d) und Zeiten unter `keys:`; ein zweiter Code je Spiel entfällt. `keys.hadouken_steps` und `keys.super_steps` ersetzen `keys.special_steps`. Profile ändern keine Schwellen der Erkennung.
**SF6 Modern:** Hadouken = Spezial ohne Richtung, Super = Spezial + Schwer ohne Richtung. Mit Richtung wäre Spezial ein anderer Angriff, mit einem gleichzeitigen Tritt (Schwer) die Super. Deshalb laufen beide Folgen allein: Sie beenden beim Start laufende Folgen (Sprung hält „hoch“ sonst noch 100 ms), die Halte-Tasten ruhen, und solange sie laufen, startet keine andere. Ein Schlag in diesen 60–230 ms fällt weg.
**Block** bleibt zurück halten, vor und zurück nie gleichzeitig (in SF6 neutral).
**Super aufladen:** Die Zeit in gedrehter Haltung entscheidet (`projectile.charge_s` 0,8 s, Zeitbasis Aufnahme-Zeitstempel): kurz → Hadouken, lang → Super, danach neu aufladen. Gilt für alle Spiele. In Alpha 3 ändert sich damit das Verhalten vom 30.11.: Dort ging bisher immer die Super-Folge raus.
**Tastentest** (`python -m posefighter.core.action --keytest`): derselbe Weg wie im Spiel (GameController + KeyOutput), bricht ab, sobald das Spielfenster nicht vorne ist.
**`side_auto.mode`:** on/off ohne Anführungszeichen liest YAML als Wahrheitswert, das brach den Start ab → wird jetzt übersetzt. Der Schalter steht im Spielprofil.
**config.yml** liest SignalHub mit der Windows-Codepage; einzelne Zeichen (Pfeil nach links, gerades Schlusszeichen) brechen den Start ab → Test.
**Im Spiel noch zu prüfen:** jede SF6-Taste in der Eingabeanzeige des Trainingsmodus, ob Spezial allein ein Hadouken ist, ob Spezial + Schwer mit vollem Balken die Super ist und was ohne Balken passiert.

## 2026-12-29 – Laufen vom Netz bestätigt, Pause-Geste, Kalibrierung 1 s

**Laufen (`locomotion.net_confirm`):** Der Kopfversatz allein läuft auch beim Ducken los. Jetzt läuft die Figur erst, wenn das Netz das Lehnen einmal mit P(lean) ≥ 0,5 bestätigt hat (`LeanConfirm`), danach frei bis zur Ausgangsposition. Weil das Netz die Fehlstarts abfängt, darf die Schwelle tiefer liegen (0,22/0,13). `enter_threshold`/`exit_threshold` bleiben 0,30/0,18, daraus macht `train.py` die Labels; sie gelten ohne Netz, bei `enabled: false` und bei der Aufnahme. Der HeadLeanController ist unverändert. Klick- und Halte-Ereignisse warten mit, damit der geführte Check nur zählt, was auch läuft; `latency_ms` enthält jetzt das Netz.
Gemessen mit 195 Clips (P00, Netz kennt die Test-Session nicht, `LocomotionModule` Bild für Bild): Laufen beim Ducken 19/20 → 0/20, falsches Laufen 3,1 → 0,1 s pro Minute, Lehnen erkannt 32/32 → 31/32, Start im Median 480 → 384 ms.
**Pause-Geste:** beide Hände 1,5 s über dem Kopf (`hand_raised`, Schwelle wie bei der Aufnahme) = F9, auch zurück ins Spiel. Danach 2 s Sperre und erst wieder, wenn die Hände unten waren. Aussetzer bis 0,2 s zählen nicht als Senken, eine längere Lücke ohne Bild beginnt neu. **Zweite Hand:** Von der Seite gilt das hintere Handgelenk für MediaPipe fast immer als unsichtbar (Median 0,1) und wird schräg zu tief geschätzt. Deshalb muss eine Hand sichtbar mindestens 0,4 Rumpflängen über der Nase liegen, die andere zählt schon, wenn sie über der Nase ist. Für die Start-Geste der Aufnahme (eine Hand) ändert sich nichts.
Geprüft: 245 Clips ohne Fehlauslösung (nie lag eine sichtbare Hand über der Schwelle). Das Auslösen ist nur an einer gezeichneten Figur geprüft, weil kein Clip beide Hände oben zeigt: Arme senkrecht 4 von 4 bei 0°, 17°, 20° und 45° (mit „beide sichtbar“ bei 0° nie), leichtes V (25°) bei 17° nur 2 von 4, weites V (45°) bei 17° und 20° nie, nur eine Hand nie. Regel für Besucher: Arme senkrecht.
**Kalibrierung 1 s** statt 2 s (schneller Besucherwechsel): 64/64 Starts in Ruhe-Clips fertig, längstens 1,13 s, auch bei halber Bildrate (mindestens 11 Bilder, `min_frames` 10). Der Nullpunkt weicht im Median 0,050 statt 0,041 Rumpflängen von der Session-Kalibrierung ab. `max_head_spread` bleibt.
**Im Spiel noch zu prüfen:** Pause-Geste mit echter Person, Laufen und Ducken in SF6, Zurücklehnen im Block direkt vor dem Ducken.
