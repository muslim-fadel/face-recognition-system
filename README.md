# 🎯 Face Recognition System

> Real-time face detection and recognition system built with **Clean Architecture** principles — detects known persons, triggers audio alerts for wanted individuals, and logs all events to a local database.

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=flat&logo=python&logoColor=white)
![InsightFace](https://img.shields.io/badge/InsightFace-ArcFace-orange?style=flat)
![OpenCV](https://img.shields.io/badge/OpenCV-4.8+-5C3EE8?style=flat&logo=opencv&logoColor=white)
![Architecture](https://img.shields.io/badge/Architecture-Clean%20Architecture-green?style=flat)
![License](https://img.shields.io/badge/License-MIT-blue?style=flat)

---

## 📸 Overview

This is my **graduation project** — a real-time face recognition system that:

- Detects and identifies faces from a live camera feed
- Matches faces against a database of known persons using **ArcFace embeddings**
- Triggers an **audio alert** when a wanted person is detected
- Logs all recognition events to a **SQLite database** with cooldown management
- Runs recognition in a **background thread** to keep the UI responsive

---

## 🎬 Demo

![Demo](assets/demo.png)

> Real-time recognition on a video feed — color-coded bounding boxes per person, with facial landmarks displayed.

---

## ✨ Features

| Feature | Description |
|---|---|
| 🔍 Real-time Detection | Processes live camera frames using InsightFace |
| 🧠 ArcFace Recognition | High-accuracy face embedding comparison |
| ⚡ Face Memory Cache | Fast-path cache to avoid redundant embedding lookups |
| 🚨 Wanted Person Alerts | Audio alert with 30-second cooldown per person |
| 🗄️ Event Logging | SQLite persistence for all recognition events |
| 🎨 Visual Overlay | Color-coded bounding boxes (green = known, red = wanted) |
| 🔄 Multi-Camera Support | Switchable camera sources via keyboard shortcut |
| 🏗️ Clean Architecture | Strict dependency rule: Domain ← Application ← Infrastructure |

---

## 🏛️ Architecture

This project follows **Clean Architecture** — each layer only depends on the layer below it, keeping business logic completely isolated from frameworks and external tools.

```
face_recognition_system/
│
├── main.py                          ← Composition Root (wires everything)
│
├── domain/                          ← Pure business logic, zero dependencies
│   └── entities/
│       ├── face.py                  ← BoundingBox, DetectedFace, RecognizedFace
│       └── known_person.py          ← KnownPerson (name + embedding)
│
├── application/                     ← Use cases: orchestrate domain + infra
│   └── use_cases/
│       ├── recognize_face.py        ← Identity resolution + face memory cache
│       ├── log_face.py              ← DB logging with cooldown
│       └── alert_wanted.py          ← Wanted-person detection + audio trigger
│
├── infrastructure/                  ← External systems / adapters
│   ├── vision/insightface_adapter.py
│   ├── database/sqlite_logger.py
│   └── audio/alert_player.py
│
└── presentation/                    ← Camera loop + UI rendering
    ├── recognition_worker.py        ← Background thread
    └── frame_renderer.py            ← OpenCV overlay drawing
```

### Dependency Rule

```
Presentation → Application → Domain   ✓
Infrastructure → Domain               ✓
Domain has NO imports from other layers ✓
```

---

## 🚀 Getting Started

### Prerequisites

- Python 3.10+
- Webcam or IP camera
- CUDA-capable GPU *(optional but recommended)*

### Installation

```bash
# 1. Clone the repository
git clone https://github.com/YOUR_USERNAME/face_recognition_system.git
cd face_recognition_system

# 2. Install dependencies
pip install -r requirements.txt

# For CPU-only (no GPU):
# Replace onnxruntime-gpu with onnxruntime in requirements.txt
```

### Add Known Persons

Create one folder per person inside `faces/`, and add their photos:

```
faces/
├── Alice/
│   ├── photo1.jpg
│   └── photo2.jpg
└── Bob/
    └── photo1.jpg
```

### Configure Wanted Persons

Edit `WANTED_PERSONS` in `main.py`:

```python
WANTED_PERSONS = [
    "Alice",
    "Bob",
]
```

### Run

```bash
python main.py
```

**Controls:**
- `ESC` — Quit
- `C` — Switch camera source

---

## 🛠️ Tech Stack

- **[InsightFace](https://github.com/deepinsight/insightface)** — Face detection & ArcFace recognition model
- **[OpenCV](https://opencv.org/)** — Camera capture & frame rendering
- **[NumPy](https://numpy.org/)** — Embedding vector operations
- **[SQLite](https://www.sqlite.org/)** — Lightweight local event logging
- **[pygame](https://www.pygame.org/)** — Audio alert playback

---

## 🔮 Extending the System

| Feature | Where to add |
|---|---|
| REST API | New file in `presentation/` |
| Push notifications | New adapter in `infrastructure/` |
| Multiple cameras | Multiple `RecognitionWorker` instances in `main.py` |
| PostgreSQL support | New adapter in `infrastructure/database/` |
| Emotion/age analysis | Extend `DetectedFace` in `domain/` |

---

## 📄 License

This project is licensed under the MIT License.
