import pandas as pd
import numpy as np
import tensorflow as tf
import os
import joblib
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split

# ==========================================
# CONFIGURATION
# ==========================================
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(SCRIPT_DIR, "../datasets/oulad")
MODEL_SAVE_DIR = os.path.join(SCRIPT_DIR, "../../backend/app/models")

if not os.path.exists(MODEL_SAVE_DIR): os.makedirs(MODEL_SAVE_DIR)

def train_hybrid_model():
    print("\n🎓 Training HYBRID Student Model (LSTM + Demographics)...")
    
    # 1. LOAD DATA
    try:
        info = pd.read_csv(os.path.join(DATA_DIR, "studentInfo.csv"))
        vle = pd.read_csv(os.path.join(DATA_DIR, "studentVle.csv"))
    except FileNotFoundError:
        print("❌ OULAD files missing.")
        return

    # ==========================================
    # INPUT 1: BEHAVIOR (Time Series) -> LSTM
    # ==========================================
    print("   🧠 Engineering Time-Series Features...")
    vle['week'] = (vle['date'] // 7).clip(0, 20)
    
    # Feature A: Clicks per week
    clicks = vle.pivot_table(index='id_student', columns='week', values='sum_click', aggfunc='sum').fillna(0)
    clicks = clicks.iloc[:, :10] # First 10 weeks
    
    # Feature B: Sessions per week
    sessions = vle.pivot_table(index='id_student', columns='week', values='id_site', aggfunc='count').fillna(0)
    sessions = sessions.iloc[:, :10]
    
    # Combine Behavior
    behavior = clicks.join(sessions, lsuffix='_clicks', rsuffix='_sessions')

    # ==========================================
    # INPUT 2: DEMOGRAPHICS (Static) -> DENSE
    # ==========================================
    print("   🧠 Engineering Demographic Features...")
    # Select key columns
    demo_cols = ['id_student', 'gender', 'highest_education', 'imd_band', 'age_band', 'num_of_prev_attempts', 'disability', 'final_result']
    static_data = info[demo_cols].copy()
    
    # Encode Categoricals
    label_encoders = {}
    cat_cols = ['gender', 'highest_education', 'imd_band', 'age_band', 'disability']
    
    for col in cat_cols:
        le = LabelEncoder()
        static_data[col] = le.fit_transform(static_data[col].astype(str))
        label_encoders[col] = le

    # ==========================================
    # MERGE & ALIGN
    # ==========================================
    # We must ensure the LSTM input and Static input match perfectly by student ID
    merged = static_data.merge(behavior, on='id_student', how='inner')
    
    # Target: 1 = Fail/Withdraw, 0 = Pass/Distinction
    merged['target'] = merged['final_result'].apply(lambda x: 1 if x in ['Withdrawn', 'Fail'] else 0)
    
    # SPLIT INPUTS
    # 1. Static Features (N, 6)
    X_static = merged[cat_cols + ['num_of_prev_attempts']].values.astype('float32')
    
    # 2. Time Series Features (N, 10, 2)
    ts_cols = [c for c in merged.columns if '_clicks' in str(c) or '_sessions' in str(c)]
    X_ts_raw = merged[ts_cols].values
    
    # Scale Time Series
    scaler = StandardScaler()
    X_ts_scaled = scaler.fit_transform(X_ts_raw)
    
    # Reshape for LSTM (N, 10, 2)
    try:
        X_ts = X_ts_scaled.reshape((X_ts_scaled.shape[0], 10, 2))
    except:
        X_ts = X_ts_scaled.reshape((X_ts_scaled.shape[0], 10, -1))

    y = merged['target'].values

    # Train/Test Split
    # We need to split BOTH inputs consistently
    indices = np.arange(len(y))
    X_ts_train, X_ts_test, y_train, y_test, idx_train, idx_test = train_test_split(X_ts, y, indices, test_size=0.2, random_state=42)
    X_static_train = X_static[idx_train]
    X_static_test = X_static[idx_test]

    # ==========================================
    # MODEL ARCHITECTURE (The Hybrid)
    # ==========================================
    # Branch 1: LSTM for Behavior
    input_ts = tf.keras.layers.Input(shape=(10, 2), name='behavior_input')
    lstm_out = tf.keras.layers.LSTM(64, return_sequences=False)(input_ts)
    lstm_out = tf.keras.layers.Dropout(0.3)(lstm_out)

    # Branch 2: Dense for Demographics
    input_static = tf.keras.layers.Input(shape=(6,), name='static_input')
    static_out = tf.keras.layers.Dense(32, activation='relu')(input_static)
    
    # Merge Branches
    combined = tf.keras.layers.concatenate([lstm_out, static_out])
    
    # Interpretation Layers
    z = tf.keras.layers.Dense(64, activation='relu')(combined)
    z = tf.keras.layers.Dropout(0.2)(z)
    output = tf.keras.layers.Dense(1, activation='sigmoid')(z)
    
    model = tf.keras.models.Model(inputs=[input_ts, input_static], outputs=output)
    
    # TRAIN
    optimizer = tf.keras.optimizers.Adam(learning_rate=0.001)
    model.compile(optimizer=optimizer, loss='binary_crossentropy', metrics=['accuracy'])
    
    print("   🔥 Training Hybrid Network...")
    early_stop = tf.keras.callbacks.EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)
    
    history = model.fit(
        [X_ts_train, X_static_train], y_train,
        validation_data=([X_ts_test, X_static_test], y_test),
        epochs=25,
        batch_size=32,
        callbacks=[early_stop],
        verbose=1
    )
    
    final_acc = history.history['val_accuracy'][-1]
    print(f"   🏆 Final Accuracy: {final_acc:.2%}")
    
    # Save
    model.save(os.path.join(MODEL_SAVE_DIR, "student_hybrid.keras"))
    joblib.dump({"scaler": scaler, "encoders": label_encoders}, os.path.join(MODEL_SAVE_DIR, "student_artifacts.pkl"))
    print("   💾 Saved Hybrid Model & Artifacts")

if __name__ == "__main__":
    train_hybrid_model()