# Entscheidungsprotokoll

Format: Datum – Entscheidung – Begründung – verworfene Alternativen.

---

## 2026-10-18 – Laufen über seitliche Kopfneigung („Head Lean“) statt Hüftposition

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
