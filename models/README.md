# Modelle

Die `*.task`-Dateien werden nicht eingecheckt. Laden mit:

```
uv run python scripts/download_models.py
```

| Datei | Quelle | Verwendung |
|---|---|---|
| `pose_landmarker_lite.task` | https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task | `pose.model: lite` |
| `pose_landmarker_full.task` | https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/latest/pose_landmarker_full.task | `pose.model: full` (Standard) |
| `pose_landmarker_heavy.task` | https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_heavy/float16/latest/pose_landmarker_heavy.task | `pose.model: heavy` |

Alle drei sind MediaPipe Pose Landmarker (BlazePose GHUM 3D, 33 Landmarks), float16, Lizenz Apache 2.0.
Die beim Download gemessenen Größen und SHA-256-Prüfsummen stehen in `models/checksums.txt`.
