"""
=============================================================
  SmartCity AI — Model Training Pipeline
  train_models.py
=============================================================
  Trains all 10 ML models with hyperparameter tuning via
  GridSearchCV (3-fold CV) and saves to /models/

  Models trained:
    1.  Traffic Congestion      → Random Forest Classifier
    2.  Air Quality (AQI)       → Random Forest Regressor
    3.  Flood Risk              → Random Forest Classifier
    4.  Energy Demand           → Random Forest Regressor
    5.  Waste Overflow          → Logistic Regression
    6.  Emergency ETA           → Random Forest Regressor
    7.  Water Leakage           → Random Forest Classifier
    8.  Crime Rate              → Random Forest Regressor
    9.  Travel Comfort Score    → Random Forest Regressor
   10.  Area Risk Score         → Random Forest Regressor

Usage:
    python train_models.py
=============================================================
"""

import os, json, time, warnings
import pandas as pd
import numpy as np
import joblib

from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.metrics import (accuracy_score, r2_score, mean_absolute_error,
                              classification_report)
from sklearn.pipeline import Pipeline

warnings.filterwarnings('ignore')

# ─────────────────────────────────────────────
#  CONFIG
# ─────────────────────────────────────────────
DATASET_PATH = 'dataset/smart_city_master_dataset.csv'
MODELS_DIR   = 'models'
TEST_SIZE    = 0.20
RANDOM_STATE = 42
CV_FOLDS     = 3          # 3-fold for speed; increase to 5 for production
N_JOBS       = -1         # use all CPU cores

os.makedirs(MODELS_DIR, exist_ok=True)

# ─────────────────────────────────────────────
#  LOAD DATA
# ─────────────────────────────────────────────
print("=" * 60)
print("  SmartCity AI — Training Pipeline")
print("=" * 60)
print(f"\n📂 Loading dataset: {DATASET_PATH}")
df = pd.read_csv(DATASET_PATH)
print(f"   Rows: {len(df):,}   Columns: {len(df.columns)}")

metrics = {}
start_all = time.time()

# ─────────────────────────────────────────────
#  HELPER FUNCTIONS
# ─────────────────────────────────────────────
def split(X, y):
    return train_test_split(X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE)

def tune_clf(estimator, param_grid, X_tr, y_tr):
    gs = GridSearchCV(estimator, param_grid, cv=CV_FOLDS,
                      scoring='accuracy', n_jobs=N_JOBS, verbose=0)
    gs.fit(X_tr, y_tr)
    return gs.best_estimator_, gs.best_params_

def tune_reg(estimator, param_grid, X_tr, y_tr):
    gs = GridSearchCV(estimator, param_grid, cv=CV_FOLDS,
                      scoring='r2', n_jobs=N_JOBS, verbose=0)
    gs.fit(X_tr, y_tr)
    return gs.best_estimator_, gs.best_params_

def print_clf_result(name, acc, cv_mean, cv_std, best_params, classes):
    print(f"\n  ✓ {name}")
    print(f"    Accuracy   : {acc*100:.2f}%")
    print(f"    CV Mean    : {cv_mean*100:.2f}% ± {cv_std*100:.2f}%")
    print(f"    Best Params: {best_params}")
    print(f"    Classes    : {list(classes)}")

def print_reg_result(name, r2, mae, best_params):
    print(f"\n  ✓ {name}")
    print(f"    R² Score   : {r2*100:.2f}%")
    print(f"    MAE        : {mae:.3f}")
    print(f"    Best Params: {best_params}")

# ─────────────────────────────────────────────
#  1. TRAFFIC CONGESTION — Random Forest Clf
# ─────────────────────────────────────────────
print("\n[1/10] Training Traffic Congestion Model...")
t0 = time.time()

feats_traffic = ['vehicle_count','avg_speed_kmph','accident_count','signal_delay_sec',
                 'delay_minutes','temperature','humidity','rainfall_mm','hour','day_of_week']

X = df[feats_traffic].fillna(0)
y = df['traffic_level']
le_traffic = LabelEncoder()
y_enc = le_traffic.fit_transform(y)

X_tr, X_te, y_tr, y_te = split(X, y_enc)

param_grid = {
    'n_estimators': [100, 200],
    'max_depth':    [10, 20, None],
    'min_samples_split': [2, 5],
}
model_traffic, best_p = tune_clf(RandomForestClassifier(random_state=RANDOM_STATE),
                                  param_grid, X_tr, y_tr)
y_pred = model_traffic.predict(X_te)
acc    = accuracy_score(y_te, y_pred)
cv     = cross_val_score(model_traffic, X, y_enc, cv=CV_FOLDS)

print_clf_result("Traffic Congestion", acc, cv.mean(), cv.std(), best_p, le_traffic.classes_)
joblib.dump({'model': model_traffic, 'le': le_traffic, 'features': feats_traffic,
             'scaler': None}, f'{MODELS_DIR}/traffic_model.pkl')
metrics['traffic'] = {
    'type': 'classification', 'accuracy': round(acc*100, 2),
    'cv_mean': round(cv.mean()*100, 2), 'cv_std': round(cv.std()*100, 2),
    'best_params': best_p, 'classes': list(le_traffic.classes_),
    'feature_importance': dict(zip(feats_traffic,
                                   model_traffic.feature_importances_.round(4).tolist())),
    'train_time_s': round(time.time()-t0, 1)
}

# ─────────────────────────────────────────────
#  2. AIR QUALITY (AQI) — Random Forest Reg
# ─────────────────────────────────────────────
print("\n[2/10] Training Air Quality (AQI) Model...")
t0 = time.time()

feats_aqi = ['pm25','pm10','no2','so2','co_level','ozone_level',
             'temperature','humidity','wind_speed','vehicle_count']
X = df[feats_aqi].fillna(0)
y = df['aqi']
X_tr, X_te, y_tr, y_te = split(X, y)

model_aqi, best_p = tune_reg(RandomForestRegressor(random_state=RANDOM_STATE),
                              {'n_estimators':[100,200],'max_depth':[10,20,None]}, X_tr, y_tr)
y_pred = model_aqi.predict(X_te)
r2 = r2_score(y_te, y_pred); mae = mean_absolute_error(y_te, y_pred)

print_reg_result("Air Quality (AQI)", r2, mae, best_p)
joblib.dump({'model': model_aqi, 'features': feats_aqi}, f'{MODELS_DIR}/air_quality_model.pkl')
metrics['air_quality'] = {
    'type': 'regression', 'r2': round(r2*100, 2), 'mae': round(mae, 3),
    'best_params': best_p,
    'feature_importance': dict(zip(feats_aqi,
                                   model_aqi.feature_importances_.round(4).tolist())),
    'train_time_s': round(time.time()-t0, 1)
}

# ─────────────────────────────────────────────
#  3. FLOOD RISK — Random Forest Clf
# ─────────────────────────────────────────────
print("\n[3/10] Training Flood Risk Model...")
t0 = time.time()

feats_flood = ['rainfall_mm','river_level','drain_blockage_percent',
               'water_depth_cm','temperature','humidity','wind_speed']
X = df[feats_flood].fillna(0)
y = df['flood_risk']
le_flood = LabelEncoder()
y_enc = le_flood.fit_transform(y)
X_tr, X_te, y_tr, y_te = split(X, y_enc)

model_flood, best_p = tune_clf(RandomForestClassifier(random_state=RANDOM_STATE),
                                {'n_estimators':[100,200],'max_depth':[10,20]}, X_tr, y_tr)
y_pred = model_flood.predict(X_te)
acc = accuracy_score(y_te, y_pred)
cv  = cross_val_score(model_flood, X, y_enc, cv=CV_FOLDS)

print_clf_result("Flood Risk", acc, cv.mean(), cv.std(), best_p, le_flood.classes_)
joblib.dump({'model': model_flood, 'le': le_flood, 'features': feats_flood},
             f'{MODELS_DIR}/flood_model.pkl')
metrics['flood'] = {
    'type': 'classification', 'accuracy': round(acc*100, 2),
    'cv_mean': round(cv.mean()*100, 2), 'best_params': best_p,
    'classes': list(le_flood.classes_),
    'feature_importance': dict(zip(feats_flood,
                                   model_flood.feature_importances_.round(4).tolist())),
    'train_time_s': round(time.time()-t0, 1)
}

# ─────────────────────────────────────────────
#  4. ENERGY DEMAND — Random Forest Reg
# ─────────────────────────────────────────────
print("\n[4/10] Training Energy Demand Model...")
t0 = time.time()

feats_energy = ['temperature','humidity','hour','day_of_week','vehicle_count',
                'transformer_load_percent','renewable_energy_usage_percent']
X = df[feats_energy].fillna(0)
y = df['energy_demand_kw']
X_tr, X_te, y_tr, y_te = split(X, y)

model_energy, best_p = tune_reg(RandomForestRegressor(random_state=RANDOM_STATE),
                                 {'n_estimators':[100,200],'max_depth':[10,20]}, X_tr, y_tr)
y_pred = model_energy.predict(X_te)
r2 = r2_score(y_te, y_pred); mae = mean_absolute_error(y_te, y_pred)

print_reg_result("Energy Demand", r2, mae, best_p)
joblib.dump({'model': model_energy, 'features': feats_energy},
             f'{MODELS_DIR}/energy_model.pkl')
metrics['energy'] = {
    'type': 'regression', 'r2': round(r2*100, 2), 'mae': round(mae, 3),
    'best_params': best_p,
    'feature_importance': dict(zip(feats_energy,
                                   model_energy.feature_importances_.round(4).tolist())),
    'train_time_s': round(time.time()-t0, 1)
}

# ─────────────────────────────────────────────
#  5. WASTE OVERFLOW — Logistic Regression
# ─────────────────────────────────────────────
print("\n[5/10] Training Waste Overflow Model...")
t0 = time.time()

feats_waste = ['waste_bin_fill_percent','waste_collection_delay_hours',
               'waste_generation_kg','temperature','humidity','day_of_week']
X = df[feats_waste].fillna(0)
y = (df['waste_overflow_risk'] == 'Yes').astype(int)
X_tr, X_te, y_tr, y_te = split(X, y)

# Pipeline with scaler for Logistic Regression
pipe = Pipeline([
    ('scaler', StandardScaler()),
    ('clf', LogisticRegression(random_state=RANDOM_STATE))
])
param_grid = {'clf__C': [0.1, 1, 10], 'clf__max_iter': [300, 500]}
gs = GridSearchCV(pipe, param_grid, cv=CV_FOLDS, scoring='accuracy', n_jobs=N_JOBS)
gs.fit(X_tr, y_tr)
model_waste = gs.best_estimator_
y_pred = model_waste.predict(X_te)
acc = accuracy_score(y_te, y_pred)
cv  = cross_val_score(model_waste, X, y, cv=CV_FOLDS)

print(f"\n  ✓ Waste Overflow")
print(f"    Accuracy   : {acc*100:.2f}%")
print(f"    CV Mean    : {cv.mean()*100:.2f}% ± {cv.std()*100:.2f}%")
print(f"    Best Params: {gs.best_params_}")

joblib.dump({'model': model_waste, 'features': feats_waste, 'classes': ['No Overflow','Overflow']},
             f'{MODELS_DIR}/waste_model.pkl')
metrics['waste'] = {
    'type': 'classification', 'accuracy': round(acc*100, 2),
    'cv_mean': round(cv.mean()*100, 2), 'best_params': gs.best_params_,
    'classes': ['No Overflow', 'Overflow'], 'train_time_s': round(time.time()-t0, 1)
}

# ─────────────────────────────────────────────
#  6. EMERGENCY ETA — Random Forest Reg
# ─────────────────────────────────────────────
print("\n[6/10] Training Emergency ETA Model...")
t0 = time.time()

feats_emg = ['nearest_hospital_distance_km','nearest_fire_station_distance_km',
             'nearest_police_station_distance_km','active_incident_count',
             'vehicle_count','rainfall_mm','hour']
X = df[feats_emg].fillna(0)
y = df['emergency_eta_minutes']
X_tr, X_te, y_tr, y_te = split(X, y)

model_emg, best_p = tune_reg(RandomForestRegressor(random_state=RANDOM_STATE),
                              {'n_estimators':[100,200],'max_depth':[10,20]}, X_tr, y_tr)
y_pred = model_emg.predict(X_te)
r2 = r2_score(y_te, y_pred); mae = mean_absolute_error(y_te, y_pred)

print_reg_result("Emergency ETA", r2, mae, best_p)
joblib.dump({'model': model_emg, 'features': feats_emg},
             f'{MODELS_DIR}/emergency_model.pkl')
metrics['emergency'] = {
    'type': 'regression', 'r2': round(r2*100, 2), 'mae': round(mae, 3),
    'best_params': best_p,
    'feature_importance': dict(zip(feats_emg,
                                   model_emg.feature_importances_.round(4).tolist())),
    'train_time_s': round(time.time()-t0, 1)
}

# ─────────────────────────────────────────────
#  7. WATER LEAKAGE — Random Forest Clf
# ─────────────────────────────────────────────
print("\n[7/10] Training Water Leakage Model...")
t0 = time.time()

feats_water = ['water_pipe_age_years','water_pressure','maintenance_history_count',
               'rainfall_mm','temperature']
X = df[feats_water].fillna(0)
y = df['leak_risk']
le_water = LabelEncoder()
y_enc = le_water.fit_transform(y)
X_tr, X_te, y_tr, y_te = split(X, y_enc)

model_water, best_p = tune_clf(RandomForestClassifier(random_state=RANDOM_STATE),
                                {'n_estimators':[100,200],'max_depth':[10,20]}, X_tr, y_tr)
y_pred = model_water.predict(X_te)
acc = accuracy_score(y_te, y_pred)
cv  = cross_val_score(model_water, X, y_enc, cv=CV_FOLDS)

print_clf_result("Water Leakage", acc, cv.mean(), cv.std(), best_p, le_water.classes_)
joblib.dump({'model': model_water, 'le': le_water, 'features': feats_water},
             f'{MODELS_DIR}/water_leak_model.pkl')
metrics['water_leak'] = {
    'type': 'classification', 'accuracy': round(acc*100, 2),
    'cv_mean': round(cv.mean()*100, 2), 'best_params': best_p,
    'classes': list(le_water.classes_),
    'feature_importance': dict(zip(feats_water,
                                   model_water.feature_importances_.round(4).tolist())),
    'train_time_s': round(time.time()-t0, 1)
}

# ─────────────────────────────────────────────
#  8. CRIME RATE — Random Forest Reg
# ─────────────────────────────────────────────
print("\n[8/10] Training Crime Rate Model...")
t0 = time.time()

feats_crime = ['temperature','hour','day_of_week','cctv_coverage_percent',
               'vehicle_count','theft_count','assault_count']
X = df[feats_crime].fillna(0)
y = df['crime_rate']
X_tr, X_te, y_tr, y_te = split(X, y)

model_crime, best_p = tune_reg(RandomForestRegressor(random_state=RANDOM_STATE),
                                {'n_estimators':[100,200],'max_depth':[10,20]}, X_tr, y_tr)
y_pred = model_crime.predict(X_te)
r2 = r2_score(y_te, y_pred); mae = mean_absolute_error(y_te, y_pred)

print_reg_result("Crime Rate", r2, mae, best_p)
joblib.dump({'model': model_crime, 'features': feats_crime},
             f'{MODELS_DIR}/crime_model.pkl')
metrics['crime'] = {
    'type': 'regression', 'r2': round(r2*100, 2), 'mae': round(mae, 3),
    'best_params': best_p,
    'feature_importance': dict(zip(feats_crime,
                                   model_crime.feature_importances_.round(4).tolist())),
    'train_time_s': round(time.time()-t0, 1)
}

# ─────────────────────────────────────────────
#  9. TRAVEL COMFORT SCORE — Random Forest Reg
# ─────────────────────────────────────────────
print("\n[9/10] Training Travel Comfort Score Model...")
t0 = time.time()

feats_comfort = ['temperature','humidity','rainfall_mm','aqi','vehicle_count',
                 'accident_count','visibility_km','wind_speed']
X = df[feats_comfort].fillna(0)
y = df['travel_comfort_score']
X_tr, X_te, y_tr, y_te = split(X, y)

model_comfort, best_p = tune_reg(RandomForestRegressor(random_state=RANDOM_STATE),
                                  {'n_estimators':[100,200],'max_depth':[10,20]}, X_tr, y_tr)
y_pred = model_comfort.predict(X_te)
r2 = r2_score(y_te, y_pred); mae = mean_absolute_error(y_te, y_pred)

print_reg_result("Travel Comfort", r2, mae, best_p)
joblib.dump({'model': model_comfort, 'features': feats_comfort},
             f'{MODELS_DIR}/travel_comfort_model.pkl')
metrics['travel_comfort'] = {
    'type': 'regression', 'r2': round(r2*100, 2), 'mae': round(mae, 3),
    'best_params': best_p,
    'feature_importance': dict(zip(feats_comfort,
                                   model_comfort.feature_importances_.round(4).tolist())),
    'train_time_s': round(time.time()-t0, 1)
}

# ─────────────────────────────────────────────
# 10. AREA RISK SCORE — Random Forest Reg
# ─────────────────────────────────────────────
print("\n[10/10] Training Area Risk Score Model...")
t0 = time.time()

feats_risk = ['aqi','water_depth_cm','crime_rate','emergency_eta_minutes',
              'vehicle_count','rainfall_mm','accident_count']
X = df[feats_risk].fillna(0)
y = df['area_risk_score']
X_tr, X_te, y_tr, y_te = split(X, y)

model_risk, best_p = tune_reg(RandomForestRegressor(random_state=RANDOM_STATE),
                               {'n_estimators':[100,200],'max_depth':[10,20]}, X_tr, y_tr)
y_pred = model_risk.predict(X_te)
r2 = r2_score(y_te, y_pred); mae = mean_absolute_error(y_te, y_pred)

print_reg_result("Area Risk Score", r2, mae, best_p)
joblib.dump({'model': model_risk, 'features': feats_risk},
             f'{MODELS_DIR}/area_risk_model.pkl')
metrics['area_risk'] = {
    'type': 'regression', 'r2': round(r2*100, 2), 'mae': round(mae, 3),
    'best_params': best_p,
    'feature_importance': dict(zip(feats_risk,
                                   model_risk.feature_importances_.round(4).tolist())),
    'train_time_s': round(time.time()-t0, 1)
}

# ─────────────────────────────────────────────
#  SAVE METRICS
# ─────────────────────────────────────────────
with open(f'{MODELS_DIR}/metrics.json', 'w') as f:
    json.dump(metrics, f, indent=2)

total_time = round(time.time() - start_all, 1)

print("\n" + "=" * 60)
print("  TRAINING COMPLETE")
print("=" * 60)
print(f"\n  Total training time: {total_time}s")
print(f"\n  {'Module':<22} {'Type':<15} {'Score'}")
print(f"  {'-'*55}")
for k, v in metrics.items():
    if v['type'] == 'classification':
        score = f"Accuracy: {v['accuracy']}%"
    else:
        score = f"R²: {v['r2']}%  MAE: {v['mae']}"
    print(f"  {k:<22} {v['type']:<15} {score}")

print(f"\n  Models saved to: ./{MODELS_DIR}/")
print("=" * 60)
