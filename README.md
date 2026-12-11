# SignSense AI

**SignSense AI** is a real-time American Sign Language (ASL) learning and posture-coaching platform that combines computer vision landmark extraction, sequence modeling with attention, and low-latency WebSocket streaming to give learners immediate visual and form feedback.

---

## Key Capabilities

* **138-Dimensional Landmark Pipeline (`MediaPipe` + `OpenCV`)**
  * Extracts 21 3D landmarks per hand (left and right = 42 points) plus 4 upper-body pose landmarks (shoulders and elbows), producing a normalized 138-feature vector per frame.
  * Resamples variable-length video clips into standardized **30-frame × 138-feature** temporal sequences.
* **Sequence Classification (`SignBiLSTM` + Attention)**
  * Projects frame features through a `LayerNorm` + `ReLU` + `Dropout` layer before feeding a 2-layer bidirectional LSTM (`hidden_dim=128`).
  * Uses a learned attention layer to weight informative frames across the 30-frame window and classify signs over WLASL glosses.
* **Real-Time Form & Posture Coaching (`FastAPI` + `WebSockets`)**
  * Streams live landmark frames from the browser to the backend over WebSockets and returns real-time scoring and coaching cues across **Shoulder Posture**, **Signing Zone**, **Hand Clarity**, and **Motion Smoothness**, alongside practice/test progression and custom sign recording.
* **Interactive Learning Interface (`HTML` / `CSS` / `JavaScript`)**
  * Supports curriculum sign selection, live canvas/ghost-target rendering, voice hints, and a **Show Demo Picture** reference panel with automatic sign-specific visual guides and custom image fallbacks (`assets/demos/<sign>.jpg`).

---

## System Architecture

```text
[Webcam / WLASL Videos]
          │
          ▼
[MediaPipe Hands & Pose] ──▶ 138-dim Frame Vector ──▶ normalize_landmarks()
                                                                │
                         ┌──────────────────────────────────────┴──────────────────────────────────────┐
                         ▼                                                                             ▼
              [30-Frame Buffer / .npy]                                                    [Live WebSocket Stream]
                         │                                                                             │
                         ▼                                                                             ▼
             [SignBiLSTM + Attention]                                                   [SessionEvaluator (engine.py)]
              (wlasl_bilstm.pt)                                                       (Form Metrics + Coaching Hints)
                                                                                                       │
                                                                                                       ▼
                                                                                     [Frontend UI @ localhost:5500]
                                                                                   (Scores, Ghost Target & Demo Guide)
```

---

## Repository Structure

```text
signsense-ai/
├── .gitignore
├── README.md
├── backend/
│   ├── engine.py            # Landmark normalization, reference matching & session evaluation
│   ├── main.py              # FastAPI app, REST routes & WebSocket evaluation loop
│   ├── extract_wlasl.py     # WLASL dataset parser, MediaPipe extractor & 30-frame resampler
│   ├── train_wlasl.py       # WLASLLandmarkDataset, SignBiLSTM model & training loop
│   ├── wlasl_bilstm.pt      # Saved PyTorch model weights
│   ├── requirements.txt     # Pinned backend dependencies
│   └── data/
│       ├── X_wlasl.npy      # Extracted feature tensor (N, 30, 138)
│       ├── y_wlasl.npy      # Integer class labels (N,)
│       └── wlasl_labels.json# Gloss-to-index mapping
└── frontend/
    ├── index.html           # Curriculum sidebar, live stage, demo toggle & feedback panels
    ├── style.css            # Dark theme, HUD overlay & responsive layout styles
    ├── app.js               # Webcam loop, WebSocket client, custom sign recorder & demo guide
    └── assets/demos/        # Optional custom reference images (e.g., hello.jpg, help.jpg)
```

---

## Getting Started

### 1. Clone and Set Up the Backend
```bash
git clone [https://github.com/](https://github.com/)<your-username>/signsense-ai.git
cd signsense-ai/backend

python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Start the FastAPI backend server:
```bash
uvicorn main:app --reload --port 8000
```

### 2. Run the Frontend
In a separate terminal, serve the `frontend/` directory on port `5500`:
```bash
cd signsense-ai/frontend
python3 -m http.server 5500
```
Then open **`http://localhost:5500`** in your browser.

### 3. Extract WLASL Landmarks & Train `SignBiLSTM`
Place the WLASL dataset (`WLASL_v0.3.json` and `videos/`) inside `backend/data/wlasl_raw/`, then run from `backend/` with `.venv` active:
```bash
python extract_wlasl.py
python train_wlasl.py
```

---

## Technical Notes & Future Improvements

* **Dataset Scaling:** Expanding beyond the initial top-K WLASL subset and balancing class sample counts will improve multi-class generalization.
* **Custom Sign Library:** Users can record 30-frame samples directly in the UI to test personalized signs alongside the WLASL model.
* **Visual Assets:** Adding dedicated sign reference photos/diagrams under `frontend/assets/demos/` automatically replaces the built-in form guide card when **Show Demo Picture** is enabled.