# Universal AI Platform — Architecture & File Reference

## 1. Directory Architecture

```
Universal_AI_Platform/
├── .venv/                          # Python virtual environment (pip packages)
├── backend/                        # FastAPI backend (API + inference)
│   ├── .env                        # Environment variables (e.g. GROQ_API_KEY)
│   ├── requirements.txt            # Python dependencies
│   └── app/
│       ├── main.py                 # FastAPI app, routes, model loading & inference
│       └── models/                 # Trained model artifacts (loaded at runtime)
│           ├── f1_xgboost.pkl
│           ├── idea_xgboost.pkl
│           ├── nba_xgboost.pkl
│           ├── soccer_xgboost.pkl
│           ├── student_artifacts.pkl
│           ├── student_hybrid.keras
│           ├── student_lstm.h5
│           ├── student_lstm.keras
│           ├── student_scaler.pkl
│           └── tennis_xgboost.pkl
├── frontend/                       # Next.js 16 + React 19 SPA
│   ├── .gitignore
│   ├── eslint.config.mjs
│   ├── next.config.ts
│   ├── package.json
│   ├── package-lock.json
│   ├── postcss.config.mjs
│   ├── README.md
│   ├── requirements.txt            # (Legacy; frontend uses npm)
│   ├── tsconfig.json
│   ├── next-env.d.ts
│   ├── public/                     # Static assets
│   │   ├── file.svg
│   │   ├── globe.svg
│   │   ├── next.svg
│   │   ├── vercel.svg
│   │   └── window.svg
│   └── src/app/
│       ├── favicon.ico
│       ├── globals.css
│       ├── layout.tsx
│       └── page.tsx
├── ml_engine/                      # Training pipelines (run offline)
│   ├── betting_predictor/
│   │   └── train_betting.py        # Soccer, NBA, Tennis XGBoost trainers
│   ├── idea_predictor/
│   │   └── train_idea.py           # Product Hunt “viral” idea validator (XGBoost + TF-IDF)
│   ├── student_predictor/
│   │   └── train_student_ltsm.py   # OULAD student retention (LSTM + demographics)
│   ├── vision_predictor/
│   │   └── setup_yolo.py           # Download/copy YOLOv8n for backend
│   ├── f1_predictor/
│   │   ├── train_f1.py            # F1 race prediction from Kaggle CSV + weather
│   │   ├── train_f1_pro.py        # F1 from FastF1 live API (session/weather)
│   │   ├── train_f1_mega.py       # (Empty placeholder)
│   │   └── f1_cache/              # FastF1 cache (.ff1pkl files)
│   ├── datasets/                   # All training data
│   │   ├── kaggle_f1/             # F1 results, races, drivers, weather, etc.
│   │   ├── nba/                   # NBA games, players, teams, etc.
│   │   ├── oulad/                 # Open University learning analytics
│   │   ├── product_hunt/         # Product Hunt CSVs (2020–2022)
│   │   ├── soccer/                # European soccer DB + CSVs
│   │   └── tennis/               # ATP match CSVs (singles, doubles, futures)
│   ├── f1_cache/                  # (Optional) Top-level F1 cache
│   └── runs/                      # YOLO detection outputs (e.g. predict/bus.jpg)
└── f1_cache/                       # (Optional) Another F1 cache location
```

---

## 2. What Each Component Does

### 2.1 Backend (`backend/`)

| File / Folder | Purpose |
|---------------|--------|
| **`.env`** | Holds secrets (e.g. `GROQ_API_KEY`). Loaded by `python-dotenv` in `main.py`. |
| **`requirements.txt`** | Python dependencies: FastAPI, uvicorn, groq, pandas, numpy, scikit-learn, xgboost, fastf1, duckduckgo-search/ddgs, tensorflow, ultralytics, beautifulsoup4, lxml, etc. |
| **`app/main.py`** | **Orchestrator:** FastAPI app (v3.2.0), CORS, logging. Defines **model profiles** (F1, tennis, NBA, soccer, student, vision, idea, GNN, generic). **Scope rules**: which model handles which message (sport keywords, file upload for vision). **Live search**: DuckDuckGo (ddgs) for schedules/odds. **LLM**: Groq (`llama-3.3-70b-versatile`) for summaries and JSON extraction (e.g. tennis match stats). **ModelManager** loads all artifacts from `app/models/` at startup; exposes `predict_student`, `predict_idea`, `predict_vision`, `predict_tennis_betting`. **Single endpoint**: `POST /chat-multimodal` (message, selected_model, optional file). Dispatches by domain (vision → YOLO, student → hybrid, idea → XGBoost+TF-IDF, sports → live search + tennis model or Groq, GNN → Groq placeholder, generic → Groq). |
| **`app/models/`** | Serialized models and artifacts: XGBoost `.pkl` for F1, idea, NBA, soccer, tennis; Keras/h5 for student LSTM/hybrid; `student_artifacts.pkl` (encoders, scaler); YOLO loaded from `yolov8n.pt` (downloaded at runtime if missing). |

---

### 2.2 Frontend (`frontend/`)

| File / Folder | Purpose |
|---------------|--------|
| **`package.json`** | Next 16, React 19, axios, framer-motion, gsap, leaflet, react-leaflet, lucide-react, sass. Scripts: `dev`, `build`, `start`, `lint`. |
| **`next.config.ts`** | Next.js config (default empty object). |
| **`tsconfig.json`** | TypeScript: ES2017, strict, path `@/*` → project root, Next plugin. |
| **`eslint.config.mjs`** | ESLint with `eslint-config-next` (core-web-vitals + TypeScript). |
| **`postcss.config.mjs`** | PostCSS (used by Tailwind). |
| **`next-env.d.ts`** | Next.js TypeScript declarations. |
| **`README.md`** | Standard Next.js “getting started” (run `npm run dev`, open localhost:3000). |
| **`requirements.txt`** | Redundant here; frontend is Node/npm, not pip. |
| **`public/*.svg`** | Static SVGs (file, globe, next, vercel, window). |
| **`src/app/layout.tsx`** | Root layout: Geist + Geist Mono fonts, `globals.css`, metadata “Create Next App”. |
| **`src/app/globals.css`** | Tailwind import, CSS variables (foreground/background), `@theme` blob animation, body gradient, utilities (clean-card, clean-input, black-btn, animation-delay). |
| **`src/app/page.tsx`** | **UI:** Two views — (1) **Landing**: “Universal AI.”, “Six Engines. One Interface.”, “Initialize Platform” button. (2) **App**: Left sidebar with 6 models (F1 Performance, Sports Betting, Student Success, Vision YOLO, Idea Validator, Graph Network); main area = chat history + input; file upload for images; Enter to send. Calls `POST http://localhost:8000/chat-multimodal` with `message`, `selected_model`, optional `file`. Renders markdown-like (bold, newlines) in replies. |
| **`src/app/favicon.ico`** | App favicon. |

---

### 2.3 ML Engine — Training Scripts (`ml_engine/`)

| File | Purpose |
|------|--------|
| **`betting_predictor/train_betting.py`** | Trains three XGBoost models from historical data; saves to `backend/app/models/`. **Soccer**: European DB (`datasets/soccer/database.sqlite`), Elo + bookmaker odds (B365), outcome Home/Draw/Away (3-class). **NBA**: `datasets/nba/games.csv`, rest days + rolling PPG, binary home win. **Tennis**: ATP CSVs in `datasets/tennis/`, surface-specific Elo, binary winner; time-series split, early stopping. Uses helper `EloTracker` and `train_and_save()`. |
| **`idea_predictor/train_idea.py`** | Loads any CSV from `datasets/product_hunt/` (e.g. 2020–2022). Smart column finder for votes, name, tagline/description. Target = “viral” (e.g. high votes). TF-IDF on text + launch hour/day; XGBoost classifier; saves `idea_xgboost.pkl` (model + TF-IDF) to `backend/app/models/`. |
| **`student_predictor/train_student_ltsm.py`** | **Hybrid model:** OULAD `studentInfo.csv` + `studentVle.csv`. Time series: first 10 weeks of clicks + sessions per week → LSTM input. Demographics (gender, education, imd_band, age_band, disability, prev_attempts) → dense input. Target: Fail/Withdrawn vs Pass/Distinction. StandardScaler on time-series; LabelEncoders on categoricals; Keras model (LSTM + dense branch), saves `student_hybrid.keras` + `student_artifacts.pkl` (encoders, scaler) to `backend/app/models/`. |
| **`vision_predictor/setup_yolo.py`** | Downloads YOLOv8n via `ultralytics`, then moves or saves `yolov8n.pt` into `backend/app/models/` so the backend can load it for object detection (e.g. “smart fridge”). |
| **`f1_predictor/train_f1.py`** | Uses **Kaggle** CSVs in `datasets/kaggle_f1/` (results, races, drivers, constructors, weather). Merges weather (rain) with race results; builds features (grid, constructor, rain, etc.), trains XGBoost regressor for position/outcome; saves `f1_xgboost.pkl` to `backend/app/models/`. Uses FastF1 cache under `f1_predictor/f1_cache/`. |
| **`f1_predictor/train_f1_pro.py`** | Uses **FastF1 API** (live sessions): loads race sessions with weather, builds DataFrame (driver, grid, team, position, track/air temp, rain), trains XGBoost; same cache folder. For when you want live F1 data instead of Kaggle CSVs. |
| **`f1_predictor/train_f1_mega.py`** | Empty placeholder (no logic yet). |
| **`f1_predictor/f1_cache/`** | FastF1 cache (`.ff1pkl`, `.sqlite`) so repeated runs don’t re-download. |

---

### 2.4 Datasets (`ml_engine/datasets/`)

| Folder | Contents | Used By |
|--------|----------|--------|
| **`kaggle_f1/`** | circuits, constructor_results/standings, constructors, driver_standings, drivers, lap_times, pit_stops, qualifying, races, results, seasons, sprint_results, status, weather. | `train_f1.py` |
| **`nba/`** | games.csv, games_details, players, teams, ranking, game summaries, play_by_play, etc. | `train_betting.py` (NBA) |
| **`oulad/`** | studentInfo, studentVle, assessments, courses, studentAssessment, studentRegistration, vle. | `train_student_ltsm.py` |
| **`product_hunt/`** | 2020.csv, 2021.csv, 2022.csv (Product Hunt-style columns). | `train_idea.py` |
| **`soccer/`** | database.sqlite (Match table with B365 odds, goals), goalscorers, results, shootouts. | `train_betting.py` (soccer) |
| **`tennis/`** | Many ATP CSVs: atp_matches_YYYY (singles), doubles, futures, qual_chall, atp_players, atp_rankings_*. | `train_betting.py` (tennis) |

---

### 2.5 Other Directories

| Path | Purpose |
|------|--------|
| **`.venv/`** | Python 3.11 virtualenv; all `pip install -r backend/requirements.txt` packages live here. |
| **`f1_cache/`** (root) | Optional FastF1 cache at project root. |
| **`ml_engine/runs/`** | Default output folder for YOLO detection runs (e.g. `runs/detect/predict/bus.jpg`). |

---

## 3. Data Flow Summary

1. **User** selects a model on the frontend and sends a message (and optionally an image).
2. **Frontend** (`page.tsx`) POSTs to `http://localhost:8000/chat-multimodal`.
3. **Backend** (`main.py`) resolves profile from `selected_model`, enforces scope, then:
   - **Vision**: saves upload to temp file → YOLO inference → returns object counts.
   - **Student**: uses hardcoded demo profile + activity → hybrid model → risk label.
   - **Idea**: TF-IDF + XGBoost on message text → viral/flop + probability.
   - **Sports (e.g. tennis)**: DuckDuckGo search → Groq extracts match stats → TennisMatchStats → XGBoost → winner + confidence.
   - **Sports (schedule / other)**: DuckDuckGo + Groq summarization.
   - **GNN**: Groq placeholder.
   - **Generic**: Groq chat.
4. **Models** are loaded once at startup from `backend/app/models/`; training is done offline by running the scripts under `ml_engine/`.

This document is the single reference for the **architecture** and **what each file and directory does** in the Universal AI Platform.
