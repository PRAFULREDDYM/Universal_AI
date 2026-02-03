import pandas as pd
import numpy as np
import xgboost as xgb
import fastf1
import os
import joblib
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error

# ==========================================
# CONFIGURATION
# ==========================================
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
KAGGLE_PATH = os.path.join(SCRIPT_DIR, "../datasets/kaggle_f1")
CACHE_DIR = os.path.join(SCRIPT_DIR, "f1_cache")
MODEL_SAVE_DIR = os.path.join(SCRIPT_DIR, "../../backend/app/models")

if not os.path.exists(CACHE_DIR): os.makedirs(CACHE_DIR)
fastf1.Cache.enable_cache(CACHE_DIR)

# ==========================================
# 1. DATA LOADER (Smart Weather Merge)
# ==========================================
def load_data():
    print("🚀 Loading combined data...")
    try:
        # Load Core Data
        results = pd.read_csv(os.path.join(KAGGLE_PATH, "results.csv"))
        races = pd.read_csv(os.path.join(KAGGLE_PATH, "races.csv"))
        drivers = pd.read_csv(os.path.join(KAGGLE_PATH, "drivers.csv"))
        constructors = pd.read_csv(os.path.join(KAGGLE_PATH, "constructors.csv"))
        
        # --- FIX: SMART WEATHER LOADING ---
        weather_path = os.path.join(KAGGLE_PATH, "weather.csv") 
        weather_df = None

        if os.path.exists(weather_path):
            print("   ☀️ Found weather dataset! Fixing columns...")
            raw_w = pd.read_csv(weather_path)
            
            # 1. Create 'Rain' column from 'precipitation'
            # Note: precipitation is usually > 0 if raining
            if 'precipitation' in raw_w.columns:
                 # Convert text "0.0" or similar to float
                raw_w['precipitation'] = pd.to_numeric(raw_w['precipitation'], errors='coerce').fillna(0)
                raw_w['Rain'] = (raw_w['precipitation'] > 0).astype(int)
            else:
                raw_w['Rain'] = 0 # Fallback
                
            # 2. Extract YEAR from 'datetime' to link with races
            if 'datetime' in raw_w.columns:
                raw_w['datetime'] = pd.to_datetime(raw_w['datetime'], errors='coerce')
                raw_w['year'] = raw_w['datetime'].dt.year
            
            # 3. Create a Key to Merge: Year + Round
            # We assume 'round' exists as per your logs
            if 'year' in raw_w.columns and 'round' in raw_w.columns:
                weather_df = raw_w[['year', 'round', 'Rain']].drop_duplicates(subset=['year', 'round'])
            else:
                print("   ⚠️ Weather file missing 'year' or 'round'. Cannot link.")

        # --- MERGING STRATEGY ---
        # 1. Merge Results with Races to get Year/Round for every result
        df = results.merge(races[['raceId', 'year', 'round', 'circuitId', 'name']], on='raceId', suffixes=('', '_race'))
        
        # 2. Merge Weather using (Year, Round) as the key
        if weather_df is not None:
            df = df.merge(weather_df, on=['year', 'round'], how='left')
            df['Rain'] = df['Rain'].fillna(0).astype(int)
            print(f"   ✅ Merged Weather Data! (Races with rain info: {df['Rain'].sum()})")
        else:
            df['Rain'] = 0
            
        # 3. Merge remaining details
        df = df.merge(drivers[['driverId', 'code']], on='driverId')
        df = df.merge(constructors[['constructorId', 'name']], on='constructorId', suffixes=('', '_team'))
        
        df = df.rename(columns={
            'grid': 'GridPosition', 
            'positionOrder': 'Position', 
            'code': 'Driver', 
            'name_team': 'Team',
            'year': 'Year',
            'name': 'Circuit'
        })
        
        # Filter for Modern Era (2010+)
        df = df[df['Year'] >= 2010].copy()
        print(f"   ✅ Loaded {len(df)} rows (2010+).")
        return df
    except Exception as e:
        print(f"❌ Critical Error loading data: {e}")
        import traceback
        traceback.print_exc()
        return pd.DataFrame()

# ==========================================
# 2. FEATURE ENGINEERING
# ==========================================
def engineer_features(df):
    print("🧠 Engineering Features...")
    df = df.sort_values(['Year', 'round'])

    # 1. Driver Form (Last 3 races)
    df['DriverForm'] = df.groupby('Driver')['Position'].transform(
        lambda x: x.shift(1).rolling(3, min_periods=1).mean().fillna(10)
    )

    # 2. Team Strength (Last 5 races)
    df['TeamStrength'] = df.groupby('Team')['Position'].transform(
        lambda x: x.shift(1).rolling(5, min_periods=1).mean().fillna(10)
    )

    # 3. Track Affinity (History at THIS circuit)
    df['TrackHistory'] = df.groupby(['Driver', 'Circuit'])['Position'].transform(
        lambda x: x.shift(1).expanding().mean().fillna(10)
    )
    
    # 4. Reliability (DNF Risk)
    df['IsDNF'] = (df['Position'] > 18).astype(int)
    df['Reliability'] = df.groupby('Team')['IsDNF'].transform(
        lambda x: x.shift(1).rolling(10, min_periods=3).mean().fillna(0.2)
    )

    # 5. Rain Interaction (CRITICAL: Grid matters LESS in rain)
    df['RainInteraction'] = df['GridPosition'] * df['Rain']

    return df

# ==========================================
# 3. TRAIN MODEL
# ==========================================
def train():
    df = load_data()
    if df.empty: return

    # 1. Add Engineering
    df = engineer_features(df)

    # 2. Encode IDs
    df['DriverID'] = df['Driver'].astype('category').cat.codes
    df['TeamID'] = df['Team'].astype('category').cat.codes
    df['CircuitID'] = df['Circuit'].astype('category').cat.codes

    # 3. Features List
    features = [
        'GridPosition', 
        'DriverID', 
        'TeamID', 
        'CircuitID',
        'DriverForm',
        'TeamStrength',
        'TrackHistory',
        'Reliability',
        'Rain',             
        'RainInteraction'   
    ]
    target = 'Position'
    
    # Remove DNFs for training
    train_df = df[df['Position'] <= 20].copy()

    X = train_df[features]
    y = train_df[target]
    
    # Time-Series Split
    split = int(len(X) * 0.85)
    X_train, X_test = X.iloc[:split], X.iloc[split:]
    y_train, y_test = y.iloc[:split], y.iloc[split:]
    
    print(f"🔥 Training on {len(X_train)} rows with Weather Data...")
    
    # Robust XGBoost config
    model = xgb.XGBRegressor(
        objective='reg:absoluteerror',
        n_estimators=1000,
        learning_rate=0.01,
        max_depth=5,
        subsample=0.7,
        colsample_bytree=0.7,
        early_stopping_rounds=50,
        random_state=42
    )
    
    model.fit(X_train, y_train, eval_set=[(X_test, y_test)], verbose=100)
    
    preds = model.predict(X_test)
    mae = mean_absolute_error(y_test, preds)
    print(f"🏆 Final MAE: {mae:.4f}")

    # Save
    if not os.path.exists(MODEL_SAVE_DIR): os.makedirs(MODEL_SAVE_DIR)
    
    joblib.dump({
        "model": model,
        "driver_map": {k:v for k,v in enumerate(df['Driver'].astype('category').cat.categories)},
        "circuit_map": {k:v for k,v in enumerate(df['Circuit'].astype('category').cat.categories)},
        "defaults": {
            "DriverForm": df['DriverForm'].mean(),
            "TeamStrength": df['TeamStrength'].mean(),
            "TrackHistory": df['TrackHistory'].mean(),
            "Reliability": 0.1,
            "Rain": 0
        }
    }, os.path.join(MODEL_SAVE_DIR, "f1_xgboost.pkl"))
    print("💾 Model saved.")

if __name__ == "__main__":
    train()