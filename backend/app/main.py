from __future__ import annotations

import os
import re
import json
import time
import logging
import shutil
from typing import Any, Dict, Optional, List, Tuple

import numpy as np
import pandas as pd
import joblib
import tensorflow as tf

# Vision
try:
    from ultralytics import YOLO
    HAS_YOLO = True
except ImportError:
    HAS_YOLO = False

from fastapi import FastAPI, Form, Request, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, ValidationError, field_validator
from dotenv import load_dotenv

# --- IMPORTANT: use ddgs (new package) ---
try:
    from ddgs import DDGS
except Exception:
    DDGS = None

# Groq (LLM)
from groq import Groq


# =========================================================
# CONFIG / LOGGING
# =========================================================
load_dotenv()

LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO").upper()
logging.basicConfig(
    level=LOG_LEVEL,
    format="%(asctime)s | %(levelname)s | %(message)s"
)
logger = logging.getLogger("universal_orchestrator")

GROQ_API_KEY = os.environ.get("GROQ_API_KEY", "").strip()
groq_client = Groq(api_key=GROQ_API_KEY) if GROQ_API_KEY else None


# =========================================================
# FASTAPI APP
# =========================================================
app = FastAPI(title="Universal AI Platform", version="3.2.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# =========================================================
# SCOPE RULES & PROFILES
# =========================================================
def norm(s: str) -> str:
    return (s or "").strip().lower()

MODEL_PROFILES = [
    # --- Sports ---
    {"match_any": ["f1 performance", "formula 1", "f1"], "domain": "sports", "sport": "f1"},
    {"match_any": ["tennis betting", "tennis"], "domain": "sports", "sport": "tennis"},
    {"match_any": ["nba betting", "nba", "basketball"], "domain": "sports", "sport": "nba"},
    {"match_any": ["soccer betting", "soccer", "football"], "domain": "sports", "sport": "soccer"},
    {"match_any": ["sports betting"], "domain": "sports", "sport": "auto"},

    # --- Student ---
    {"match_any": ["student", "retention"], "domain": "student", "sport": None},

    # --- Vision (YOLO) ---
    {"match_any": ["vision", "yolo", "smart fridge", "image"], "domain": "vision", "sport": None},

    # --- Idea ---
    {"match_any": ["idea", "startup", "validator"], "domain": "idea", "sport": None},
    
    # --- GNN (Placeholder) ---
    {"match_any": ["graph", "gnn", "network"], "domain": "gnn", "sport": None},

    # --- Generic ---
    {"match_any": ["general", "chat", "assistant"], "domain": "generic", "sport": None},
]

SPORT_KEYWORDS = [
    "tennis", "nba", "basketball", "soccer", "football", "match", "game", "tournament",
    "odds", "bet", "predict", "winner", "vs", "schedule", "when", "time", "date", "race",
    "grand slam", "atp", "wta", "f1", "formula"
]

def resolve_profile(selected_model: str) -> dict:
    sm = norm(selected_model)
    for p in MODEL_PROFILES:
        if any(k in sm for k in p["match_any"]):
            return p
    return {"domain": "generic", "sport": None}

def detect_sport_from_message(message: str) -> Optional[str]:
    m = norm(message)
    if "f1" in m or "formula" in m: return "f1"
    if "tennis" in m or "atp" in m or "wta" in m: return "tennis"
    if "nba" in m or "basketball" in m or "lakers" in m: return "nba"
    if "soccer" in m or "football" in m or "premier" in m: return "soccer"
    return None

def detect_sports_intent(message: str) -> str:
    m = norm(message)
    if any(k in m for k in ["predict", "winner", "odds", "bet", "who wins", "vs"]):
        return "prediction"
    return "schedule"

def enforce_scope(profile: dict, message: str, has_file: bool) -> Tuple[bool, str]:
    domain = profile["domain"]
    sport = profile.get("sport")
    m = norm(message)

    # Vision domain
    if domain == "vision":
        if has_file: return True, ""
        if "analyze" in m or "see" in m or "image" in m or "fridge" in m: return True, ""
        return True, "" 

    # Student
    if domain == "student":
        if any(k in m for k in SPORT_KEYWORDS):
            return False, "Out of scope for **Student**. Please switch models."
        return True, ""

    # Idea
    if domain == "idea":
        if any(k in m for k in SPORT_KEYWORDS):
            return False, "Out of scope for **Idea Validator**."
        return True, ""

    # Sports
    if domain == "sports":
        msg_sport = detect_sport_from_message(message)
        if sport in ["f1", "tennis", "nba", "soccer"]:
            if msg_sport and msg_sport != sport:
                return False, f"Out of scope for **{sport.upper()}**. Please switch to **{msg_sport.upper()}**."
            return True, ""
        if sport == "auto":
            if not any(k in m for k in SPORT_KEYWORDS):
                return False, "Please ask a sports-related question."
            return True, ""

    return True, ""


# =========================================================
# LIVE SEARCH
# =========================================================
def _ddgs_text(query: str, max_results: int = 5) -> List[dict]:
    if DDGS is None: return []
    try:
        with DDGS() as ddgs:
            # Safely fetch text results
            return list(ddgs.text(query, max_results=max_results, safesearch="moderate", region="wt-wt"))
    except Exception as e:
        logger.error(f"DDGS Text Error: {e}")
        return []

def search_live(query: str) -> str:
    query = (query or "").strip()
    if not query or DDGS is None: return ""

    logger.info(f"🔎 Searching: {query}")
    res = _ddgs_text(query)
    
    if not res:
        # Fallback: simpler query
        simple_q = query.replace("odds", "").replace("predictions", "").strip()
        logger.info(f"🔎 Retry Searching: {simple_q}")
        res = _ddgs_text(simple_q)

    if res:
        lines = []
        for r in res:
            title = r.get("title", "No Title")
            body = r.get("body", "No Body")
            lines.append(f"Title: {title}\nSummary: {body}")
        return "\n---\n".join(lines).strip()
    
    return ""


# =========================================================
# LLM HELPERS
# =========================================================
def groq_chat(system: str, user: str) -> str:
    if groq_client is None: return "LLM not configured."
    try:
        resp = groq_client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
            temperature=0.1, # Lower temp for more factual/json outputs
        )
        return (resp.choices[0].message.content or "").strip()
    except Exception as e:
        logger.error(f"Groq error: {e}")
        return f"LLM Error: {e}"

def extract_first_json(text: str) -> Optional[dict]:
    if not text: return None
    try:
        # Look for JSON block
        m = re.search(r"\{.*\}", text, re.DOTALL)
        if m:
            return json.loads(m.group(0))
        return json.loads(text) 
    except:
        return None


# =========================================================
# DATA SCHEMAS (ROBUST)
# =========================================================
class TennisMatchStats(BaseModel):
    p1_name: str = Field(..., min_length=1)
    rank_1: float = Field(100) # Removed strict bounds to prevent crash
    p2_name: str = Field(..., min_length=1)
    rank_2: float = Field(100)
    surface: str = Field("hard")
    tournament: str = Field("Unknown")

    @field_validator('rank_1', 'rank_2', mode='before')
    def parse_rank(cls, v):
        # Handle "None", "Unknown", or string numbers
        if v is None or str(v).lower() in ['unknown', 'n/a', 'none']:
            return 100.0
        try:
            return float(v)
        except:
            return 100.0

# =========================================================
# MODEL MANAGER
# =========================================================
class ModelManager:
    def __init__(self, model_dir: str):
        self.model_dir = model_dir
        self.models: Dict[str, Any] = {}
        self.artifacts: Dict[str, Any] = {}

    def load_all(self):
        logger.info("🚀 Loading models...")

        # 1. Student
        try:
            m_path = os.path.join(self.model_dir, "student_hybrid.keras")
            a_path = os.path.join(self.model_dir, "student_artifacts.pkl")
            if os.path.exists(m_path) and os.path.exists(a_path):
                self.models["student"] = tf.keras.models.load_model(m_path)
                self.artifacts["student"] = joblib.load(a_path)
                logger.info("✅ Student model loaded")
        except Exception as e:
            logger.error(f"Student load failed: {e}")

        # 2. Idea
        try:
            p = os.path.join(self.model_dir, "idea_xgboost.pkl")
            if os.path.exists(p):
                data = joblib.load(p)
                self.models["idea"] = data.get("model")
                self.artifacts["idea_tfidf"] = data.get("tfidf")
                logger.info("✅ Idea model loaded")
        except Exception:
            pass

        # 3. Sports
        for sport in ["soccer", "nba", "tennis", "f1"]:
            try:
                p = os.path.join(self.model_dir, f"{sport}_xgboost.pkl")
                if os.path.exists(p):
                    data = joblib.load(p)
                    self.models[sport] = data.get("model", data)
                    logger.info(f"✅ {sport.upper()} model loaded")
            except Exception:
                pass

        # 4. Vision (YOLO)
        if HAS_YOLO:
            try:
                # Downloads yolov8n.pt if not present locally
                self.models["vision"] = YOLO("yolov8n.pt") 
                logger.info("✅ YOLOv8 Vision loaded")
            except Exception as e:
                logger.error(f"YOLO load error: {e}")

        logger.info("✅ Loading complete.")

    # --- Student Prediction (FIXED) ---
    def predict_student(self) -> str:
        if "student" not in self.models:
            return "Student model not loaded."
        
        artifacts = self.artifacts.get("student", {})
        encoders = artifacts.get("encoders", {})
        scaler = artifacts.get("scaler", None)
        
        if scaler is None: return "Scaler missing."

        # Demo Data - Hardcoded for now
        # Ideally, you'd parse this from the message using an LLM extractor too
        age_band = "0-35"
        gender = "M"
        education = "A Level or Equivalent"
        prev_attempts = 0
        
        # 10 weeks of activity (Clicks)
        clicks = np.array([50, 40, 60, 20, 10, 5, 0, 0, 0, 0], dtype="float32")
        # Sessions (Derived)
        sessions = clicks / 5.0

        # Encode Demographics
        def safe_encode(col, val):
            try: return float(encoders[col].transform([val])[0])
            except: return 0.0

        static_vec = np.array([[
            safe_encode("gender", gender),
            safe_encode("highest_education", education),
            2.0, # IMD Band
            safe_encode("age_band", age_band),
            0.0, # Disability
            float(prev_attempts),
        ]], dtype="float32")

        # --- FIX FOR SCALER ERROR ---
        # The scaler was fitted on 20 features (10 clicks + 10 sessions) flattened.
        # We must construct a (1, 20) array to scale, then reshape.
        
        flat_features = np.concatenate([clicks, sessions]) # Shape (20,)
        flat_input = flat_features.reshape(1, -1) # Shape (1, 20)
        
        try:
            scaled_flat = scaler.transform(flat_input) # Shape (1, 20)
            
            # Now reshape back to (1, 10, 2) for the LSTM
            # Since we concatenated [clicks, sessions], the first 10 are clicks, next 10 are sessions
            scaled_clicks = scaled_flat[0, :10]
            scaled_sessions = scaled_flat[0, 10:]
            
            ts_input = np.stack([scaled_clicks, scaled_sessions], axis=1).reshape(1, 10, 2)

            # Predict
            prob = float(self.models["student"].predict([ts_input, static_vec], verbose=0)[0][0])
            risk = "HIGH RISK" if prob > 0.5 else "SAFE"
            return f"**Student Risk:** {risk} ({prob:.1%} probability of dropout).\n*Note: Using demo student profile (Male, 0-35, decreasing activity).*"
            
        except Exception as e:
            return f"Student Inference Error: {e}"

    # --- Idea Prediction ---
    def predict_idea(self, text: str) -> str:
        if "idea" not in self.models: return "Idea model not loaded."
        tfidf = self.artifacts.get("idea_tfidf")
        model = self.models["idea"]
        
        hour = 12
        text_vec = tfidf.transform([text]).toarray()
        X = np.hstack((np.array([[hour]]), text_vec))
        prob = float(model.predict_proba(X)[0][1])
        verdict = "VIRAL 🔥" if prob > 0.5 else "Flop ❌"
        return f"**Idea Verdict:** {verdict} (Success Probability: {prob:.1%})"

    # --- Vision Prediction ---
    def predict_vision(self, image_path: str) -> str:
        if "vision" not in self.models: return "YOLO model not loaded."
        try:
            model = self.models["vision"]
            results = model(image_path)
            
            detections = []
            for r in results:
                for box in r.boxes:
                    cls = int(box.cls[0])
                    name = model.names[cls]
                    conf = float(box.conf[0])
                    if conf > 0.4: # Only high confidence
                        detections.append(f"{name}")
            
            if not detections:
                return "**Analysis:** No specific objects detected clearly."
            
            # Count items
            from collections import Counter
            counts = Counter(detections)
            summary = ", ".join([f"{v} {k}(s)" for k,v in counts.items()])
            
            return f"**Smart Fridge Analysis:**\nI see: {summary}."
            
        except Exception as e:
            return f"Vision Error: {e}"

    # --- Tennis Betting ---
    def predict_tennis_betting(self, stats: TennisMatchStats) -> str:
        if "tennis" not in self.models: return "Tennis model not loaded."
        
        model = self.models["tennis"]
        r1, r2 = float(stats.rank_1), float(stats.rank_2)
        
        elo1 = 2100 - (r1 * 5)
        elo2 = 2100 - (r2 * 5)
        elo_diff = elo1 - elo2
        
        surface = norm(stats.surface)
        if "clay" in surface: surf_code = 0
        elif "grass" in surface: surf_code = 1
        else: surf_code = 2 # hard
        
        X = pd.DataFrame([[elo_diff, surf_code]], columns=["elo_diff", "surface"])
        prob = float(model.predict_proba(X)[0][1])
        
        winner = stats.p1_name if prob > 0.5 else stats.p2_name
        conf = prob if prob > 0.5 else 1 - prob
        
        return f"**AI Prediction:** {winner} to win ({conf:.1%}).\n*Logic: Rank {int(r1)} vs {int(r2)} on {surface.title()}*"


ai_brain: Optional[ModelManager] = None

@app.on_event("startup")
def startup():
    global ai_brain
    base_dir = os.path.dirname(os.path.abspath(__file__))
    model_dir = os.path.join(base_dir, "models")
    ai_brain = ModelManager(model_dir=model_dir)
    ai_brain.load_all()


# =========================================================
# MAIN ENDPOINT
# =========================================================
@app.post("/chat-multimodal")
async def chat_multimodal(
    message: str = Form(...),
    selected_model: str = Form(...),
    file: UploadFile = File(None)
):
    global ai_brain
    if not ai_brain: return {"reply": "Server loading..."}

    msg = (message or "").strip()
    sm = (selected_model or "").strip()
    
    # Resolve profile
    profile = resolve_profile(sm)
    allowed, rejection = enforce_scope(profile, msg, has_file=(file is not None))
    
    if not allowed:
        return {"reply": rejection}

    domain = profile["domain"]

    # -------------------------
    # VISION DOMAIN
    # -------------------------
    if domain == "vision":
        if file:
            temp_path = f"temp_{int(time.time())}_{file.filename}"
            with open(temp_path, "wb") as buffer:
                shutil.copyfileobj(file.file, buffer)
            
            response = ai_brain.predict_vision(temp_path)
            
            if os.path.exists(temp_path):
                os.remove(temp_path)
                
            return {"reply": response}
        else:
            if "http" in msg:
                # Basic URL extraction
                url = [w for w in msg.split() if w.startswith("http")][0]
                return {"reply": ai_brain.predict_vision(url)}
            return {"reply": "Please upload an image (or provide a URL) for analysis."}

    # -------------------------
    # STUDENT
    # -------------------------
    if domain == "student":
        return {"reply": ai_brain.predict_student()}

    # -------------------------
    # IDEA
    # -------------------------
    if domain == "idea":
        return {"reply": ai_brain.predict_idea(msg)}

    # -------------------------
    # GNN (Placeholder)
    # -------------------------
    if domain == "gnn":
        if groq_client:
            return {"reply": groq_chat("You are a Graph Network expert.", f"Analyze relationships for: {msg}")}
        return {"reply": "GNN module active. (Connect Groq for details)"}

    # -------------------------
    # SPORTS
    # -------------------------
    if domain == "sports":
        selected_sport = profile.get("sport", "auto")
        msg_sport = detect_sport_from_message(msg)
        sport = msg_sport or (selected_sport if selected_sport != "auto" else "tennis")
        
        intent = detect_sports_intent(msg)
        
        # Build Query
        q = ""
        if sport == "f1": q = "next f1 race odds" if intent == "prediction" else "2026 formula 1 calendar next race date"
        elif sport == "tennis": q = "upcoming tennis matches odds" if intent == "prediction" else "next tennis tournament schedule 2026"
        elif sport == "nba": q = "nba games odds" if intent == "prediction" else "nba schedule today"
        else: q = "soccer matches odds" if intent == "prediction" else "soccer schedule today"
        
        search_data = search_live(q)
        
        if not search_data:
            return {"reply": f"Live search returned no results for {sport}. Try searching for a specific event explicitly."}

        # Schedule
        if intent == "schedule":
            if groq_client:
                return {"reply": groq_chat(f"Summarize {sport} schedule from text. Be specific about dates.", f"{search_data}\n\nQ: {msg}")}
            return {"reply": search_data[:1000]}

        # Prediction
        if intent == "prediction":
            if sport != "tennis":
                # Fallback for non-Tennis prediction requests
                if groq_client:
                    return {"reply": groq_chat("Summarize betting odds from text.", f"{search_data}\n\nQ: {msg}")}
                return {"reply": f"Prediction model only active for **Tennis**.\n\nLive Info:\n{search_data[:800]}"}
            
            if not groq_client: return {"reply": "Need API Key for extraction."}

            sys_p = "Extract match stats. JSON only keys: p1_name, rank_1, p2_name, rank_2, surface, tournament. If ranks missing, use 100."
            raw_json = groq_chat(sys_p, f"Context:\n{search_data}\n\nQ: {msg}")
            
            obj = extract_first_json(raw_json)
            if not obj: 
                # Fallback to simple summary if JSON fails
                return {"reply": groq_chat("Summarize odds.", f"{search_data}\n\nQ: {msg}")}
            
            try:
                stats = TennisMatchStats(**obj)
                return {"reply": ai_brain.predict_tennis_betting(stats)}
            except Exception as e:
                return {"reply": f"Invalid match data: {e}"}

    # -------------------------
    # GENERIC
    # -------------------------
    if groq_client:
        return {"reply": groq_chat("You are a helpful assistant.", msg)}
    
    return {"reply": "Generic chat not available (missing API Key)."}