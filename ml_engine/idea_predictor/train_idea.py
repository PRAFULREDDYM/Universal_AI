import pandas as pd
import numpy as np
import xgboost as xgb
import joblib
import os
import glob
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score

# ==========================================
# CONFIGURATION
# ==========================================
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
# Check both possible dataset locations
DATA_DIRS = [
    os.path.join(SCRIPT_DIR, "../datasets/product_hunt"),
    os.path.join(SCRIPT_DIR, "datasets/product_hunt")
]
MODEL_SAVE_DIR = os.path.join(SCRIPT_DIR, "../../backend/app/models")

if not os.path.exists(MODEL_SAVE_DIR): os.makedirs(MODEL_SAVE_DIR)

# ==========================================
# HELPER: SMART COLUMN FINDER
# ==========================================
def find_column(df, candidates):
    """
    Searches the dataframe for any of the candidate column names (case-insensitive).
    Returns the actual column name if found, else None.
    """
    # Create a map of {lowercase_name: actual_name}
    col_map = {c.lower(): c for c in df.columns}
    
    for cand in candidates:
        if cand.lower() in col_map:
            return col_map[cand.lower()]
    return None

# ==========================================
# MAIN TRAINING ENGINE
# ==========================================
def train_viral_engine():
    print("\n💡 Training Idea Validator (Viral Engine)...")
    
    # 1. FIND DATASET
    csv_file = None
    for d in DATA_DIRS:
        if os.path.exists(d):
            files = glob.glob(os.path.join(d, "*.csv"))
            if files:
                csv_file = files[0]
                break
    
    if not csv_file:
        print(f"❌ No CSV found in {DATA_DIRS}. Please download Product Hunt data.")
        return

    print(f"   Loading {csv_file}...")
    try:
        df = pd.read_csv(csv_file)
        print(f"   Columns found: {list(df.columns[:5])}...") # Debug print

        # 2. SMART COLUMN MAPPING
        # We look for common names used in different Kaggle datasets
        
        # A. Find Votes Column
        vote_col = find_column(df, ['votesCount', 'votes_count', 'upvotes', 'grid_3x3Upvotessort', 'Upvotes Count'])
        if not vote_col:
            print("❌ Error: Could not find an 'Upvotes' column.")
            print(f"   Available columns: {list(df.columns)}")
            return
        print(f"   ✅ Using '{vote_col}' as target.")

        # B. Find Text Columns
        name_col = find_column(df, ['name', 'productName', 'text_formatProductNamesort', 'title'])
        desc_col = find_column(df, ['tagline', 'description', 'text_formatTagLinesort', 'shortDescription'])
        
        if not name_col: name_col = df.columns[0] # Fallback
        if not desc_col: desc_col = df.columns[1] # Fallback

        # 3. FEATURE ENGINEERING
        # Target: Viral if votes > 300 (Adjust threshold as needed)
        # Clean the votes column (remove commas if string)
        if df[vote_col].dtype == object:
            df[vote_col] = pd.to_numeric(df[vote_col].astype(str).str.replace(',', ''), errors='coerce')
            
        df['is_viral'] = (df[vote_col].fillna(0) > 300).astype(int)
        
        # NLP: Combine Name + Tagline
        df['content'] = df[name_col].fillna('') + " " + df[desc_col].fillna('')
        
        print("   🧠 Vectorizing text patterns...")
        tfidf = TfidfVectorizer(max_features=1500, stop_words='english')
        text_features = tfidf.fit_transform(df['content']).toarray()
        
        # Metadata: Hour of Launch (if available)
        time_col = find_column(df, ['createdAt', 'created_at', 'calendar_todayDatesort', 'date'])
        if time_col:
            df[time_col] = pd.to_datetime(df[time_col], errors='coerce')
            df['hour'] = df[time_col].dt.hour.fillna(12)
        else:
            df['hour'] = 12 # Default if no date

        # 4. TRAIN MODEL
        X = np.hstack((df[['hour']].values, text_features))
        y = df['is_viral']
        
        print(f"   🔥 Training on {len(df)} ideas...")
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        
        model = xgb.XGBClassifier(n_estimators=200, max_depth=6, learning_rate=0.1)
        model.fit(X_train, y_train)
        
        acc = accuracy_score(y_test, model.predict(X_test))
        print(f"   🏆 Accuracy: {acc:.2%}")
        
        # 5. SAVE ARTIFACTS
        joblib.dump({
            "model": model, 
            "tfidf": tfidf,
            "threshold": 300
        }, os.path.join(MODEL_SAVE_DIR, "idea_xgboost.pkl"))
        print("   💾 Saved idea_xgboost.pkl")

    except Exception as e:
        print(f"❌ Critical Error: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    train_viral_engine()