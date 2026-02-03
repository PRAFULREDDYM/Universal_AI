import fastf1
import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error
import joblib
import os

# 1. SETUP & CACHE
# Create a cache folder so we don't redownload data every time
if not os.path.exists('f1_cache'):
    os.makedirs('f1_cache')
fastf1.Cache.enable_cache('f1_cache') 

def get_race_data(years=[2023, 2024]):
    all_races = []
    
    for year in years:
        # Get the schedule for the year
        schedule = fastf1.get_event_schedule(year)
        # Filter for actual races (not testing)
        races = schedule[schedule['EventFormat'] == 'conventional']
        
        for _, race in races.iterrows():
            try:
                print(f"Processing: {year} - {race['EventName']}")
                session = fastf1.get_session(year, race['RoundNumber'], 'R')
                session.load(telemetry=False, weather=True) # Load weather for features
                
                # Get results and weather
                results = session.results
                weather = session.weather_data.iloc[0] # Take weather at start
                
                # Create a dataframe for this race
                df = pd.DataFrame()
                df['Driver'] = results['Abbreviation']
                df['GridPosition'] = results['GridPosition']
                df['Team'] = results['TeamName']
                df['Position'] = results['Position'] # Target
                
                # Features
                df['TrackTemp'] = weather['TrackTemp']
                df['AirTemp'] = weather['AirTemp']
                df['Rain'] = 1 if weather['Rainfall'] else 0
                df['Year'] = year
                df['Round'] = race['RoundNumber']
                
                all_races.append(df)
            except Exception as e:
                print(f"Skipped {race['EventName']}: {e}")
                
    return pd.concat(all_races)

# 2. TRAIN MODEL
def train_f1_model():
    print("Fetching data (this may take time)...")
    data = get_race_data()
    
    # Preprocessing
    # We need to encode 'Driver' and 'Team' to numbers for XGBoost
    data['DriverID'] = data['Driver'].astype('category').cat.codes
    data['TeamID'] = data['Team'].astype('category').cat.codes
    
    # Drop rows where Position is missing (DNFs)
    data = data.dropna(subset=['Position'])
    
    features = ['GridPosition', 'DriverID', 'TeamID', 'TrackTemp', 'Rain']
    target = 'Position'
    
    X = data[features]
    y = data[target]
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    print("Training XGBoost...")
    model = xgb.XGBRegressor(objective='reg:squarederror', n_estimators=100)
    model.fit(X_train, y_train)
    
    # Evaluate
    predictions = model.predict(X_test)
    mae = mean_absolute_error(y_test, predictions)
    print(f"Model MAE: {mae:.2f} positions (Average error in prediction)")
    
    # Save Model and Metadata
    driver_map = dict(enumerate(data['Driver'].astype('category').cat.categories))
    
    # Reverse map for lookup
    driver_lookup = {v: k for k, v in driver_map.items()}
    
    artifacts = {
        "model": model,
        "driver_lookup": driver_lookup
    }
    
    # --- FIX STARTS HERE ---
    # Get the directory where this script is located
    script_dir = os.path.dirname(os.path.abspath(__file__))
    
    # Navigate up to the project root, then down to backend/app/models
    # Logic: script_dir (f1_predictor) -> up (ml_engine) -> up (root) -> backend/app/models
    save_dir = os.path.join(script_dir, "../../backend/app/models")
    
    # Normalize path (removes ../..) to avoid errors
    save_dir = os.path.normpath(save_dir)
    
    # Create the directory if it doesn't exist (safety check)
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)
        
    save_path = os.path.join(save_dir, "f1_xgboost.pkl")
    
    joblib.dump(artifacts, save_path)
    print(f"Model successfully saved to: {save_path}")

if __name__ == "__main__":
    train_f1_model()