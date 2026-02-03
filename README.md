# Universal AI Platform

**Six Engines. One Interface. Infinite Intelligence.**

A full-stack AI platform that unifies multiple ML models behind a single chat UI: F1 race prediction, sports betting (soccer, NBA, tennis), student retention (LSTM), idea validation (NLP), vision (YOLO), and a generic LLM chat (Groq). The frontend is a Next.js app; the backend is FastAPI; models are trained offline and loaded at runtime.

---

## Table of Contents

1. [What This Project Is](#what-this-project-is)
2. [Prerequisites](#prerequisites)
3. [Installation (Step by Step)](#installation-step-by-step)
4. [Environment & API Keys](#environment--api-keys)
5. [Training Models (Optional)](#training-models-optional)
6. [How to Run (Order Matters)](#how-to-run-order-matters)
7. [Project Structure](#project-structure)
8. [Troubleshooting](#troubleshooting)

---

## What This Project Is

- **Frontend (Next.js 16 + React 19):** Landing page and chat interface. You pick a “model” (F1, Sports Betting, Student Success, Vision, Idea Validator, Graph Network) and send messages or upload images. The UI calls the backend API.
- **Backend (FastAPI):** Single endpoint `POST /chat-multimodal`. It loads all trained models at startup from `backend/app/models/`, then routes each request by selected model: runs inference (XGBoost, Keras, YOLO), calls Groq for summaries/JSON extraction, or uses DuckDuckGo for live sports search.
- **ML Engine (offline):** Python scripts under `ml_engine/` that train models on datasets in `ml_engine/datasets/` and save `.pkl` / `.keras` / `.h5` files into `backend/app/models/`. You run these once (or when you want to retrain); the backend only loads the artifacts.

So: **install dependencies → (optionally) train models → start backend → start frontend → use the app.**

---

## Prerequisites

- **Python 3.11** (recommended; 3.10+ may work)
- **Node.js 18+** and **npm** (or yarn/pnpm)
- **Git** (optional; for cloning)

---

## Installation (Step by Step)

Do these in order. Run all commands from the **project root**: `Universal_AI_Platform/`.

### Step 1: Clone or open the project

```bash
cd Universal_AI_Platform
```

(If you already have the folder, just `cd` into it.)

### Step 2: Backend — Python virtual environment and dependencies

1. Create and activate a virtual environment (recommended):

   ```bash
   python3.11 -m venv .venv
   source .venv/bin/activate   # On Windows: .venv\Scripts\activate
   ```

2. Install backend Python packages:

   ```bash
   pip install -r backend/requirements.txt
   ```

   This installs: FastAPI, uvicorn, python-dotenv, groq, pandas, numpy, scikit-learn, xgboost, fastf1, requests, joblib, pydantic, python-multipart, duckduckgo-search/ddgs, tensorflow, ultralytics, beautifulsoup4, lxml.

   **Note:** If you see errors about packages like `gsap` or `react-leaflet`, those belong in the frontend (npm), not in `backend/requirements.txt`. Remove any such lines from `requirements.txt` and run `pip install -r backend/requirements.txt` again.

3. (Optional) Install **TensorFlow** separately if it fails (e.g. on Apple Silicon):

   ```bash
   pip install tensorflow
   # or, on Mac M1/M2: pip install tensorflow-macos tensorflow-metal
   ```

### Step 3: Frontend — Node dependencies

1. Go to the frontend folder:

   ```bash
   cd frontend
   ```

2. Install npm packages:

   ```bash
   npm install
   ```

   This installs: Next.js, React, axios, framer-motion, gsap, leaflet, react-leaflet, lucide-react, sass, Tailwind, TypeScript, ESLint, etc.

3. Go back to project root:

   ```bash
   cd ..
   ```

### Step 4: Environment variables (backend)

The backend needs a **Groq API key** for LLM chat, sports summaries, and tennis match extraction.

1. Create a file named `.env` inside the **backend** folder:

   ```bash
   touch backend/.env
   ```

2. Add (replace with your own key):

   ```env
   GROQ_API_KEY=your_groq_api_key_here
   ```

   Get a free key at [console.groq.com](https://console.groq.com). Without it, generic chat and some sports/tennis flows will say “API Key” missing; other models (student, idea, vision if YOLO is present) can still work.

Optional:

```env
LOG_LEVEL=INFO
```

---

## Environment & API Keys

| Variable       | Where        | Required | Purpose |
|----------------|--------------|----------|---------|
| `GROQ_API_KEY`| `backend/.env` | Yes (for full experience) | Groq LLM (chat, summaries, tennis JSON extraction) |

Create `backend/.env` and set `GROQ_API_KEY=...`. The backend loads it via `python-dotenv`.

---

## Training Models (Optional)

Models are **pre-trained** if you have `.pkl` / `.keras` / `.h5` files in `backend/app/models/`. To **retrain or train from scratch**, use the scripts below. Run them from the project root with the **same virtualenv activated** that you use for the backend.

**Training dependencies** are already in `backend/requirements.txt` (pandas, numpy, scikit-learn, xgboost, tensorflow, fastf1, etc.). No separate “training” install—use the same `.venv`.

### Data location

All training data lives under **`ml_engine/datasets/`**:

- `kaggle_f1/` — F1 results, races, drivers, weather, etc.
- `nba/` — e.g. `games.csv`
- `oulad/` — studentInfo.csv, studentVle.csv (student retention)
- `product_hunt/` — Product Hunt CSVs (e.g. 2020.csv, 2021.csv, 2022.csv)
- `soccer/` — database.sqlite (European soccer)
- `tennis/` — ATP match CSVs

Ensure the datasets you need are present; otherwise the corresponding training script will exit with a “not found” message.

### Training scripts (run from project root, with `.venv` active)

```bash
source .venv/bin/activate   # if not already active
```

| What | Command | Saves to `backend/app/models/` |
|------|--------|--------------------------------|
| Soccer + NBA + Tennis (XGBoost) | `python ml_engine/betting_predictor/train_betting.py` | `soccer_xgboost.pkl`, `nba_xgboost.pkl`, `tennis_xgboost.pkl` |
| Idea Validator (TF-IDF + XGBoost) | `python ml_engine/idea_predictor/train_idea.py` | `idea_xgboost.pkl` |
| Student Retention (LSTM + demographics) | `python ml_engine/student_predictor/train_student_ltsm.py` | `student_hybrid.keras`, `student_artifacts.pkl` |
| F1 (Kaggle CSVs + weather) | `python ml_engine/f1_predictor/train_f1.py` | `f1_xgboost.pkl` |
| F1 (FastF1 live API) | `python ml_engine/f1_predictor/train_f1_pro.py` | `f1_xgboost.pkl` |
| YOLO (download/copy model) | `python ml_engine/vision_predictor/setup_yolo.py` | `yolov8n.pt` (or loads from default path) |

Run in any order. The backend loads whatever is present in `backend/app/models/` at startup; missing models are skipped (e.g. “Tennis model not loaded”).

---

## How to Run (Order Matters)

Always start the **backend first**, then the **frontend**. The frontend calls `http://localhost:8000`.

### 1. Start the backend

From **project root** (`Universal_AI_Platform/`), with virtualenv activated:

```bash
source .venv/bin/activate
uvicorn backend.app.main:app --reload --host 0.0.0.0 --port 8000
```

Or from inside `backend/`:

```bash
cd backend
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

You should see “Loading models…” and then the app listening on port 8000. Leave this terminal open.

### 2. Start the frontend

Open a **second terminal**. From project root:

```bash
cd frontend
npm run dev
```

Or from project root without `cd`:

```bash
npm run dev --prefix frontend
```

Frontend runs at **http://localhost:3000** by default.

### 3. Use the app

1. Open **http://localhost:3000** in your browser.
2. Click **“Initialize Platform”** to open the chat.
3. Choose a model in the left sidebar (F1 Performance, Sports Betting, Student Success, Vision, Idea Validator, Graph Network).
4. Type a message and send (or upload an image for Vision). The frontend sends requests to the backend at `http://localhost:8000/chat-multimodal`.

**Order summary:** Backend (port 8000) → Frontend (port 3000) → Use UI.

---

## Project Structure

```
Universal_AI_Platform/
├── README.md                 ← You are here (project-wide guide)
├── ARCHITECTURE_AND_FILES.md  ← Detailed architecture & file reference
├── .venv/                     ← Python virtual environment
├── backend/
│   ├── .env                   ← GROQ_API_KEY (create this)
│   ├── requirements.txt       ← Python dependencies (backend + training)
│   └── app/
│       ├── main.py            ← FastAPI app, /chat-multimodal, model loading
│       └── models/            ← Trained artifacts (.pkl, .keras, .h5, yolov8n.pt)
├── frontend/
│   ├── package.json           ← Node dependencies (Next, React, etc.)
│   ├── src/app/
│   │   ├── page.tsx            ← Landing + chat UI
│   │   ├── layout.tsx          ← Root layout
│   │   └── globals.css         ← Tailwind + theme
│   └── public/                ← Static assets
└── ml_engine/
    ├── datasets/              ← kaggle_f1, nba, oulad, product_hunt, soccer, tennis
    ├── betting_predictor/      ← train_betting.py (soccer, NBA, tennis)
    ├── idea_predictor/        ← train_idea.py
    ├── student_predictor/     ← train_student_ltsm.py
    ├── vision_predictor/      ← setup_yolo.py
    └── f1_predictor/          ← train_f1.py, train_f1_pro.py
```

---

## Troubleshooting

- **“System Offline” or network errors in UI**  
  Backend must be running on port 8000. Start it with `uvicorn backend.app.main:app --reload --port 8000` from project root (with `.venv` active).

- **“No matching distribution found for gsap/react-leaflet”**  
  Those are **npm** packages. Remove them from `backend/requirements.txt` and install frontend deps with `npm install` in `frontend/`.

- **“ModuleNotFoundError: tensorflow”**  
  Install with `pip install tensorflow` (or `tensorflow-macos` / `tensorflow-metal` on Mac). Use the same `.venv` you use for the backend.

- **“Product Hunt CSV not found” / “OULAD files missing” / “DB not found”**  
  Training scripts expect data in `ml_engine/datasets/`. Add the right CSVs or SQLite DBs (see [Training Models](#training-models-optional) and dataset list).

- **“Student model not loaded” / “Idea model not loaded”**  
  Train the corresponding model (see training commands above) so that `backend/app/models/` contains the expected files.

- **CORS errors in browser**  
  Backend already allows all origins in code. Ensure the frontend is calling `http://localhost:8000` (not a different host/port).

- **Groq “API Key” or “LLM not configured”**  
  Create `backend/.env` with `GROQ_API_KEY=your_key`. Restart the backend after changing `.env`.

For a full list of what each file and folder does, see **ARCHITECTURE_AND_FILES.md**.
