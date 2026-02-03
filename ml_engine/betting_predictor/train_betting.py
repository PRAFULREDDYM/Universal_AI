import pandas as pd
import numpy as np
import xgboost as xgb
import sqlite3
import os
import joblib
import glob
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# ==========================================
# CONFIGURATION
# ==========================================
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_ROOT = os.path.join(SCRIPT_DIR, "../datasets")
MODEL_SAVE_DIR = os.path.join(SCRIPT_DIR, "../../backend/app/models")

if not os.path.exists(MODEL_SAVE_DIR): os.makedirs(MODEL_SAVE_DIR)

# ==========================================
# HELPER: ELO ENGINE
# ==========================================
class EloTracker:
    def __init__(self, k=20, base=1500):
        self.ratings = {}
        self.k = k
        self.base = base

    def get(self, player_id):
        return self.ratings.get(player_id, self.base)

    def update(self, w_id, l_id):
        rw, rl = self.get(w_id), self.get(l_id)
        # Expected win probability
        ew = 1 / (1 + 10 ** ((rl - rw) / 400))
        # Update
        shift = self.k * (1 - ew)
        self.ratings[w_id] = rw + shift
        self.ratings[l_id] = rl - shift

# ==========================================
# 1. SOCCER: ELO + ODDS (Target: ~53-54%)
# ==========================================
def train_soccer():
    print("\n⚽ Training GOD-MODE SOCCER (Elo + Odds)...")
    db_path = os.path.join(DATA_ROOT, "soccer/database.sqlite")
    if not os.path.exists(db_path): return

    conn = sqlite3.connect(db_path)
    # Get matches sorted chronologically
    df = pd.read_sql("""
        SELECT date, home_team_api_id, away_team_api_id, home_team_goal, away_team_goal, B365H, B365D, B365A
        FROM Match WHERE B365H IS NOT NULL ORDER BY date ASC
    """, conn)
    df['date'] = pd.to_datetime(df['date'])

    # 1. Calculate Elo History
    elo = EloTracker(k=30)
    home_elo, away_elo = [], []
    
    # This loop is necessary for accurate historical ratings
    for _, row in df.iterrows():
        hid, aid = row['home_team_api_id'], row['away_team_api_id']
        home_elo.append(elo.get(hid))
        away_elo.append(elo.get(aid))
        
        if row['home_team_goal'] > row['away_team_goal']:
            elo.update(hid, aid)
        elif row['away_team_goal'] > row['home_team_goal']:
            elo.update(aid, hid)
        # Draws result in small Elo shifts, but we skip for speed here
            
    df['Home_Elo'] = home_elo
    df['Away_Elo'] = away_elo
    df['Elo_Diff'] = df['Home_Elo'] - df['Away_Elo']

    # 2. Implied Probabilities (Vig Removed)
    total = (1/df['B365H']) + (1/df['B365D']) + (1/df['B365A'])
    df['prob_H'] = (1/df['B365H']) / total
    df['prob_A'] = (1/df['B365A']) / total
    
    # 3. Target
    conditions = [
        (df['home_team_goal'] > df['away_team_goal']),
        (df['home_team_goal'] == df['away_team_goal']),
        (df['home_team_goal'] < df['away_team_goal'])
    ]
    df['outcome'] = np.select(conditions, [0, 1, 2])

    # Train
    features = ['prob_H', 'prob_A', 'Elo_Diff', 'Home_Elo', 'Away_Elo']
    train_and_save(df[features], df['outcome'], "soccer_xgboost.pkl", num_class=3)

# ==========================================
# 2. NBA: REST DAYS (Target: ~63%)
# ==========================================
def train_nba():
    print("\n🏀 Training GOD-MODE NBA (Rest Disadvantage)...")
    csv_path = os.path.join(DATA_ROOT, "nba/games.csv")
    if not os.path.exists(csv_path): return

    df = pd.read_csv(csv_path)
    df = df[['GAME_DATE_EST', 'HOME_TEAM_ID', 'VISITOR_TEAM_ID', 'PTS_home', 'PTS_away']].dropna()
    df['GAME_DATE_EST'] = pd.to_datetime(df['GAME_DATE_EST'])
    df = df.sort_values('GAME_DATE_EST')

    # 1. Calculate Rest Days
    # Stack all games to find previous game date for every team
    home = df[['GAME_DATE_EST', 'HOME_TEAM_ID']].rename(columns={'HOME_TEAM_ID': 'team'})
    away = df[['GAME_DATE_EST', 'VISITOR_TEAM_ID']].rename(columns={'VISITOR_TEAM_ID': 'team'})
    schedule = pd.concat([home, away]).sort_values(['team', 'GAME_DATE_EST'])
    
    schedule['prev_game'] = schedule.groupby('team')['GAME_DATE_EST'].shift(1)
    schedule['rest_days'] = (schedule['GAME_DATE_EST'] - schedule['prev_game']).dt.days.fillna(3)
    
    # Merge back
    df = df.merge(schedule[['GAME_DATE_EST', 'team', 'rest_days']], 
                  left_on=['GAME_DATE_EST', 'HOME_TEAM_ID'], right_on=['GAME_DATE_EST', 'team'], how='left').rename(columns={'rest_days': 'Home_Rest'})
    df = df.drop(columns=['team'])
    
    df = df.merge(schedule[['GAME_DATE_EST', 'team', 'rest_days']], 
                  left_on=['GAME_DATE_EST', 'VISITOR_TEAM_ID'], right_on=['GAME_DATE_EST', 'team'], how='left').rename(columns={'rest_days': 'Away_Rest'})
    df = df.drop(columns=['team'])

    # 2. Net Rest (Positive means Home is fresher)
    df['Net_Rest'] = df['Home_Rest'] - df['Away_Rest']
    
    # 3. Rolling Efficiency (PPG)
    # (Re-using simplified rolling logic for speed, combining with Rest is powerful)
    home_stats = df[['GAME_DATE_EST', 'HOME_TEAM_ID', 'PTS_home']].rename(columns={'HOME_TEAM_ID': 'team', 'PTS_home': 'pts'})
    away_stats = df[['GAME_DATE_EST', 'VISITOR_TEAM_ID', 'PTS_away']].rename(columns={'VISITOR_TEAM_ID': 'team', 'PTS_away': 'pts'})
    stats = pd.concat([home_stats, away_stats]).sort_values(['team', 'GAME_DATE_EST'])
    stats['avg_pts'] = stats.groupby('team')['pts'].transform(lambda x: x.shift(1).rolling(10, min_periods=5).mean())
    
    df = df.merge(stats, left_on=['GAME_DATE_EST', 'HOME_TEAM_ID'], right_on=['GAME_DATE_EST', 'team']).rename(columns={'avg_pts': 'Home_PPG'})
    df = df.drop(columns=['team', 'pts'])
    df = df.merge(stats, left_on=['GAME_DATE_EST', 'VISITOR_TEAM_ID'], right_on=['GAME_DATE_EST', 'team']).rename(columns={'avg_pts': 'Away_PPG'})
    df = df.drop(columns=['team', 'pts'])

    # Target
    df['target'] = (df['PTS_home'] > df['PTS_away']).astype(int)
    
    features = ['Net_Rest', 'Home_PPG', 'Away_PPG', 'Home_Rest', 'Away_Rest']
    train_and_save(df[features].fillna(0), df['target'], "nba_xgboost.pkl", num_class=None)

# ==========================================
# 3. TENNIS: SURFACE ELO (Target: ~68%)
# ==========================================
def train_tennis():
    print("\n🎾 Training GOD-MODE TENNIS (Surface Elo)...")
    files = glob.glob(os.path.join(DATA_ROOT, "tennis/atp_matches_*.csv"))
    if not files: return

    # Load & Sort
    df_list = []
    for f in files:
        try:
            t = pd.read_csv(f, usecols=['tourney_date', 'surface', 'winner_id', 'loser_id', 'tourney_level'], low_memory=False)
            df_list.append(t)
        except: pass
    
    df = pd.concat(df_list, ignore_index=True)
    df['tourney_date'] = pd.to_datetime(df['tourney_date'], format='%Y%m%d', errors='coerce')
    df = df.sort_values('tourney_date').dropna()
    df = df[df['tourney_level'].isin(['G', 'M', 'A'])] # Elite only

    # 1. Surface Elo
    elo_hard = EloTracker()
    elo_clay = EloTracker()
    elo_grass = EloTracker()

    w_elos, l_elos = [], []

    for _, row in df.iterrows():
        s = str(row['surface']).lower()
        w, l = row['winner_id'], row['loser_id']
        
        # Pick Tracker
        tracker = elo_clay if 'clay' in s else (elo_grass if 'grass' in s else elo_hard)
        
        w_elos.append(tracker.get(w))
        l_elos.append(tracker.get(l))
        tracker.update(w, l)

    df['W_Elo'] = w_elos
    df['L_Elo'] = l_elos

    # 2. Split Time-Series
    split = int(len(df) * 0.85)
    train = df.iloc[:split]
    test = df.iloc[split:]

    # 3. Augment (Create Win/Loss Rows)
    def augment(data):
        # A: Winner (Target 1)
        A = pd.DataFrame()
        A['elo_diff'] = data['W_Elo'] - data['L_Elo']
        A['surface'] = data['surface']
        A['target'] = 1
        
        # B: Loser (Target 0)
        B = pd.DataFrame()
        B['elo_diff'] = data['L_Elo'] - data['W_Elo']
        B['surface'] = data['surface']
        B['target'] = 0
        return pd.concat([A, B], ignore_index=True)

    train_aug = augment(train)
    test_aug = augment(test)

    # Encode Surface
    train_aug['surface'] = train_aug['surface'].astype('str').astype('category').cat.codes
    test_aug['surface'] = test_aug['surface'].astype('str').astype('category').cat.codes

    # Train
    features = ['elo_diff', 'surface']
    
    # Custom training call for pre-split data
    model = xgb.XGBClassifier(objective='binary:logistic', n_estimators=1000, learning_rate=0.01, max_depth=4, early_stopping_rounds=20)
    # Shuffle train only
    train_aug = train_aug.sample(frac=1, random_state=42)
    model.fit(train_aug[features], train_aug['target'], eval_set=[(test_aug[features], test_aug['target'])], verbose=False)
    
    acc = accuracy_score(test_aug['target'], model.predict(test_aug[features]))
    print(f"   🏆 Accuracy: {acc:.2%}")
    joblib.dump({"model": model}, os.path.join(MODEL_SAVE_DIR, "tennis_xgboost.pkl"))

# ==========================================
# HELPER: TRAIN & SAVE
# ==========================================
def train_and_save(X, y, filename, num_class=None):
    # Time Series Split (Shuffle=False)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, shuffle=False)
    
    if num_class:
        model = xgb.XGBClassifier(objective='multi:softprob', num_class=num_class, n_estimators=500, learning_rate=0.01, max_depth=5, early_stopping_rounds=20)
    else:
        model = xgb.XGBClassifier(objective='binary:logistic', n_estimators=500, learning_rate=0.01, max_depth=5, early_stopping_rounds=20)
        
    model.fit(X_train, y_train, eval_set=[(X_test, y_test)], verbose=False)
    
    acc = accuracy_score(y_test, model.predict(X_test))
    print(f"   🏆 Accuracy: {acc:.2%}")
    joblib.dump({"model": model}, os.path.join(MODEL_SAVE_DIR, filename))
    print(f"   💾 Saved {filename}")

if __name__ == "__main__":
    train_soccer()
    train_nba()
    train_tennis()