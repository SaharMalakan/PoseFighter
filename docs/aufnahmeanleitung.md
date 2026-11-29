# Aufnahmeanleitung

Für die **Aufnahmeleitung** (bedient den Laptop) und die **Probandinnen und Probanden** (stehen vor der Kamera). Ziel: etwa 5 Personen nehmen jede Bewegung mehrfach auf, mit wechselndem Raum, Licht, Kleidung und Abstand. Gespeichert werden nur Skelettpunkte – keine Bilder, keine Namen.

## Checkliste vor jeder Session

- [ ] **Einwilligung** unterschrieben, Pseudonym vergeben (Name nur auf dem Papier)
- [ ] **Seitlich** zur Kamera (Profil), Laptop auf Brusthöhe
- [ ] **Abstand** 2,5–3,5 m, ganzer Körper von Kopf bis Fuß im Bild
- [ ] **Licht** auf die der Kamera zugewandte Seite, kein Gegenlicht; HUD zeigt **≥ 25 FPS**
- [ ] **Kameraseite** stimmt: `--camera_side left` (Kamera links von der Person) bzw. `right`. Die Person schaut **immer nach vorn zum TV** und dreht sich nie um
- [ ] `--collect.notes` mit Raum, Licht, Kleidung, Abstand

## Vorbereitung (Aufnahmeleitung, ca. 10 min)

1. Laptop auf **Brusthöhe** (Tisch + Kiste), Kamera leicht nach unten geneigt, Netzteil angeschlossen.
2. **Die Kamera steht seitlich zur Person:** Die Person steht im Profil, Bildschirm und Kamera sind seitlich von ihr (zum Bildschirm darf sie den Kopf drehen). Spielfläche ca. 2 × 2 m frei räumen, Mitte am Boden markieren (Klebeband), Abstand zur Kamera **2,5–3,5 m**.
3. Licht auf die der Kamera zugewandte Körperseite, keine starke Gegenlicht-Quelle (Fenster hinter der Person vermeiden).
4. Kontrolle:
   ```
   uv run python scripts/check_setup.py --snapshot
   ```
   `debug/snapshot.png` ansehen: ganzer Körper von Kopf bis Fuß im Bild, Skelett passt, Statuszeile „ganzer Körper im Bild“. Die Live-Ansicht (`uv run python main.py`) zeigt FPS – unter ~25 FPS mehr Licht schaffen.
5. Pseudonym vergeben (P01, P02, …) und in `data/participants.csv` Händigkeit (`left`/`right`) und optional Körpergröße eintragen. **Keine Namen** in Dateien oder Notizen.

## Einwilligung (Vorlage)

*Vorlage – vor der ersten Aufnahme mit den Datenschutzvorgaben der HSD bzw. der Betreuung abstimmen (Löschfrist, Verantwortliche, Kontakt).*

> **Einwilligung zur Aufnahme von Bewegungsdaten – Projekt „PoseFighter“ (HSD)**
>
> Ich nehme freiwillig an Bewegungsaufnahmen für ein studentisches Projekt der Hochschule Düsseldorf teil. Aufgezeichnet werden ausschließlich **Koordinaten von Körperpunkten** (Skelettdaten), die eine Software aus dem Kamerabild berechnet. **Es werden keine Fotos, Videos oder Tonaufnahmen gespeichert.** Die Daten werden unter einem Pseudonym (z. B. „P03“) abgelegt; die Zuordnung Pseudonym ↔ Name wird nur auf diesem Blatt geführt und nicht digital gespeichert.
>
> Zweck: Training und Bewertung eines Erkennungsmodells für Kampfspiel-Bewegungen; Darstellung in der Projektdokumentation und auf der KI-Con (nur Diagramme/Skelette, keine Bilder von mir).
>
> Ich kann die Aufnahme jederzeit ohne Angabe von Gründen abbrechen und die Löschung meiner Daten verlangen (Pseudonym nennen, Kontakt: ______________). Die Daten werden nach Projektende, spätestens am __________, gelöscht oder nur anonym weiterverwendet.
>
> Pseudonym: ______  Datum: __________  Unterschrift: ______________________

## Ablauf mit der Person (ca. 25–30 min pro Session)

1. **Erklären (2 min):** „Du musst nichts drücken. Der Bildschirm zeigt groß, was du tun sollst, es piept beim Start. Wenn du aus dem Bild gehst, pausiert alles. Du kannst jederzeit aufhören.“
2. **Kleidung:** Bequem; Hände und Füße sollen sichtbar sein (keine sehr weiten Ärmel/Mäntel). Schuhe dürfen anbleiben. Notieren, was getragen wird (z. B. „schwarzer Hoodie“).
3. **Protokoll basis** starten (Einzelclips, ca. 86 Clips, alle 25 Clips eine Pause):
   ```
   uv run python main.py --app collect --collect.participant P01 --collect.protocol protocols/basis.yml --camera_side left --collect.notes "Raum A, Tageslicht, Hoodie, 3 m"
   ```
   - Erst **2 s seitlich zur Kamera in Kampfhaltung ruhig stehen**, so wie danach aufgenommen bzw. gespielt wird (Kalibrierung, Fortschrittsbalken). Diese Haltung wird der Nullpunkt fürs Lehnen. Steht die Person frontal, erscheint „Bitte seitlich zur Kamera stellen“.
   - **Start/Stopp per Geste:** Danach zeigt der Bildschirm „BEREIT“. Die Person hebt **eine Hand über den Kopf und hält sie 1 s** (gelber Balken, Doppelpiep) → es geht los. Dieselbe Geste stoppt jederzeit (tiefer Piep, „GESTOPPT“; ein laufender Einzelclip wird verworfen und wiederholt), noch einmal = weiter. In `sequenz`/`frei` zählt die Geste während der Aufnahme nicht, dort beendet Esc. Ohne Geste: `--collect.gesture false`.
   - Dann je Clip: Anzeige der Bewegung („SCHLAG – rechte Hand“) mit Countdown 4 s, still stehen → **„LOS!“ + langer Piep + roter Balken** = jetzt die Bewegung einmal ausführen → zurück in die Grundstellung und ruhig stehen, bis der Balken voll ist („Gespeichert ✓“). Die Aufnahme beginnt unsichtbar 1 s vor „LOS!“ (Ruhe vor der Bewegung), das muss die Person nicht wissen.
   - Projektil nur mit **Brust zur Kamera** (Rücken zur Kamera entfällt).
   - Bei „Wiederholen: Füße nicht im Bild“ o. Ä. weiter nach hinten gehen bzw. Position korrigieren; der Clip kommt sofort noch einmal.
   - **Pause** nach 25 Clips (30 s, oder früher weiter, wenn die Person ruhig in der Mitte steht).
4. **Protokoll sequenz** (90 s): Die Person reagiert auf zufällige Cues; dazwischen locker stehen oder zum „Laufen“ vor- oder zurücklehnen.
   ```
   uv run python main.py --app collect --collect.participant P01 --collect.protocol protocols/sequenz.yml --camera_side left
   ```
5. **Protokoll frei** (60 s): Alltagsbewegungen nach Anweisung (Winken, Reden, Strecken, zur Seite gehen …) – **nicht** schlagen/treten/springen. Diese Daten sind entscheidend gegen Fehlauslösungen.
   ```
   uv run python main.py --app collect --collect.participant P01 --collect.protocol protocols/frei.yml --camera_side left
   ```
6. Fenster mit **Esc** schließen, wenn die Zusammenfassung erscheint. Jeder Clip ist sofort gespeichert – auch ein Abbruch mit Esc verliert nichts.

Eine **kurze Probe-Session** (2 Clips je Klasse) zum Kennenlernen: `--collect.participant P00 --collect.reps_override 2`.

## Hinweise für die Bewegungen

| Bewegung | So ausführen |
|---|---|
| Schlag (links/rechts) | Aus der Kampfhaltung schnell nach vorne schlagen, sofort zurück |
| Tritt (links/rechts) | Nach vorne treten, zurück in die Grundstellung |
| Sprung | Einmal hochspringen, ruhig landen |
| Ducken | Schnell in die Knie, kurz halten, wieder hoch |
| Block | Unterarme vors Gesicht, kurz halten, lösen |
| Lehnen kurz (vor/zurück) | Oberkörper kurz nach vorne bzw. hinten lehnen und sofort zurück (ein Schritt) |
| Lehnen halten (vor/zurück) | Nach vorne bzw. hinten lehnen, ca. 1,5 s halten, zurück (Laufen) |
| Ruhe | Locker in Kampfhaltung stehen, wippen, Gewicht verlagern – nicht angreifen |

Links/rechts (Hand, Bein) ist immer **anatomisch aus Sicht der Person** gemeint, vor/zurück immer **in Blickrichtung**.

## Aufnahmeplan

| Person | basis | sequenz | frei |
|---|---|---|---|
| P01 | 2× an verschiedenen Tagen, andere Kleidung und anderes Licht | 1× | 1× |
| P02–P05 | 1× | 1×, wenn möglich | 1× |

- `special` wird nicht aufgenommen.
- Reihenfolge je Termin: `basis` → `sequenz` → `frei` (die Person ist dann aufgewärmt und kennt die Bewegungen).
- In `--collect.notes` immer Raum, Licht, Kleidung und Abstand notieren – Teil 2 braucht das für die Auswertung der Generalisierung.

## Danach (Aufnahmeleitung)

Kein komplettes Review: Nur auffällige Clips ansehen (kein automatischer Onset, Dauer untypisch für die Klasse, schlechte Sichtbarkeit).

```
uv run python -m posefighter.dataset_index                  # Übersicht: Clips pro Klasse × Person
uv run python -m posefighter.dataset_index --suspicious     # Liste → data/suspicious.csv
uv run python -m posefighter.review --list data/suspicious.csv
```

Im Review den Onset prüfen (gelb = Cue, cyan = automatisch, grün = gesetzt), ggf. mit `[`/`]` korrigieren, annehmen (Enter) oder ablehnen (x). Nicht reviewte Clips gelten mit den automatischen Werten.

## Fehlerbehebung

| Problem | Lösung |
|---|---|
| „KEINE PERSON“ | Ganz ins Bild treten, Licht verbessern |
| „FÜSSE NICHT IM BILD“ | Weiter weg stellen oder Kamera tiefer/neigen |
| Kalibrierung startet immer neu | Ruhig in Kampfhaltung stehen, Kopf nicht bewegen; „nicht vorbeugen“ = Oberkörper zu weit vorne |
| „Bitte seitlich zur Kamera stellen“ | Im Profil zur Kamera stehen (Zehen zeigen in Blickrichtung), Füße im Bild |
| FPS unter 20 | Mehr Licht (Auto-Belichtung), `--pose.model lite`, andere Programme schließen |
| Kamera nicht gefunden | `uv run python scripts/check_setup.py --list-cameras`, dann `--camera.device_index N` |
| „Mehrere Personen erkannt“ | Zuschauer aus dem Bild; ggf. `--pose.roi_x 0.2 0.8` |
