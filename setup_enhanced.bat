@echo off
REM Heat Exchanger Fouling Prediction System - Enhanced Setup Script (Windows)
REM This script sets up the complete environment for the enhanced ML system

echo 🔥 Heat Exchanger Fouling Prediction System - Enhanced Setup
echo ============================================================

REM Create virtual environment
echo 📦 Creating virtual environment...
python -m venv venv

REM Activate virtual environment
echo 🔌 Activating virtual environment...
call venv\Scripts\activate.bat

REM Upgrade pip
echo ⬆️ Upgrading pip...
python -m pip install --upgrade pip

REM Install requirements
echo 📚 Installing requirements...
pip install -r requirements.txt

REM Create necessary directories
echo 📁 Creating project directories...
if not exist "models" mkdir models
if not exist "data" mkdir data
if not exist "logs" mkdir logs
if not exist "docs\screenshots" mkdir docs\screenshots
if not exist "src\interpretability" mkdir src\interpretability
if not exist "src\validation" mkdir src\validation
if not exist "src\maintenance" mkdir src\maintenance

REM Generate initial models and data
echo 🤖 Generating initial models and sample data...
python -c "
import numpy as np
import pandas as pd
import pickle
import os
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.svm import SVR, SVC
from sklearn.preprocessing import StandardScaler

# Create models directory
os.makedirs('models', exist_ok=True)
os.makedirs('data', exist_ok=True)

print('Creating enhanced models and sample data...')

# Create sample data with realistic heat exchanger parameters
np.random.seed(42)
n_samples = 300

sample_data = pd.DataFrame({
    'inlet_temp_hot': np.random.normal(120, 15, n_samples),
    'outlet_temp_hot': np.random.normal(95, 10, n_samples),
    'inlet_temp_cold': np.random.normal(25, 5, n_samples),
    'outlet_temp_cold': np.random.normal(35, 8, n_samples),
    'inlet_pressure_hot': np.random.normal(5.5, 1.2, n_samples),
    'outlet_pressure_hot': np.random.normal(5.2, 1.2, n_samples),
    'inlet_pressure_cold': np.random.normal(3.5, 0.8, n_samples),
    'outlet_pressure_cold': np.random.normal(3.3, 0.8, n_samples),
    'flow_rate_hot': np.random.normal(25, 8, n_samples),
    'flow_rate_cold': np.random.normal(35, 12, n_samples),
    'operating_time': np.random.uniform(100, 8000, n_samples),
})

# Calculate derived features
def calculate_derived_features(df):
    df = df.copy()
    cp_hot = 2500
    cp_cold = 4200
    
    Q_actual = df['flow_rate_hot'] * cp_hot * (df['inlet_temp_hot'] - df['outlet_temp_hot'])
    C_hot = df['flow_rate_hot'] * cp_hot
    C_cold = df['flow_rate_cold'] * cp_cold
    C_min = np.minimum(C_hot, C_cold)
    Q_max = C_min * (df['inlet_temp_hot'] - df['inlet_temp_cold'])
    
    df['thermal_efficiency'] = np.clip((Q_actual / Q_max) * 100, 0, 100)
    
    delta_T1 = df['inlet_temp_hot'] - df['outlet_temp_cold']
    delta_T2 = df['outlet_temp_hot'] - df['inlet_temp_cold']
    delta_T1 = np.maximum(delta_T1, 0.1)
    delta_T2 = np.maximum(delta_T2, 0.1)
    ratio = np.clip(delta_T1 / delta_T2, 0.01, 100)
    df['lmtd'] = np.abs((delta_T1 - delta_T2) / np.log(ratio))
    
    df['overall_htc'] = np.clip(Q_actual / (100 * df['lmtd']), 100, 2500)
    df['pressure_drop_cold'] = df['inlet_pressure_cold'] - df['outlet_pressure_cold']
    df['temp_drop_hot'] = df['inlet_temp_hot'] - df['outlet_temp_hot']
    df['flow_ratio'] = df['flow_rate_hot'] / df['flow_rate_cold']
    df['operating_time_sqrt'] = np.sqrt(df['operating_time'])
    
    return df

# Calculate derived features
sample_data_with_derived = calculate_derived_features(sample_data)

# Define model features
model_features = [
    'inlet_temp_cold', 'outlet_temp_cold', 'inlet_pressure_cold', 'outlet_pressure_cold',
    'flow_rate_cold', 'thermal_efficiency', 'lmtd', 'overall_htc',
    'pressure_drop_cold', 'temp_drop_hot', 'flow_ratio', 'operating_time_sqrt'
]

X = sample_data_with_derived[model_features].values

# Create realistic targets
y_reg = np.random.uniform(0.0001, 0.0008, n_samples)  # Fouling factor
y_clf = (y_reg > 0.0003).astype(int)  # Binary classification

# Train models
print('Training Random Forest models...')
rf_reg = RandomForestRegressor(n_estimators=100, random_state=42)
rf_reg.fit(X, y_reg)

rf_clf = RandomForestClassifier(n_estimators=100, random_state=42)
rf_clf.fit(X, y_clf)

# Train SVM models with scaling
print('Training SVM models...')
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

svm_reg = SVR(kernel='rbf', C=1.0, gamma='scale')
svm_reg.fit(X_scaled, y_reg)

svm_clf = SVC(kernel='rbf', C=1.0, gamma='scale', probability=True)
svm_clf.fit(X_scaled, y_clf)

# Save models with comprehensive metadata
models_to_save = [
    ('random_forest_regression', rf_reg, False),
    ('random_forest_classification', rf_clf, False),
    ('svm_regression', svm_reg, True),
    ('svm_classification', svm_clf, True)
]

for name, model, use_scaled in models_to_save:
    model_metadata = {
        'model': model,
        'use_scaled': use_scaled,
        'feature_names': model_features,
        'model_type': 'regression' if 'regression' in name else 'classification',
        'algorithm': name.split('_')[0] + '_' + name.split('_')[1],
        'version': '2.0_enhanced',
        'training_samples': n_samples,
        'feature_count': len(model_features)
    }
    
    with open(f'models/{name}.pkl', 'wb') as f:
        pickle.dump(model_metadata, f)
    print(f'✅ Saved: {name}.pkl')

# Save preprocessing artifacts
with open('models/preprocessing_artifacts.pkl', 'wb') as f:
    pickle.dump({
        'scaler': scaler,
        'feature_names_final': model_features,
        'n_features': len(model_features),
        'version': '2.0_enhanced'
    }, f)
print('✅ Saved: preprocessing_artifacts.pkl')

# Save sample data (basic features only)
sample_data.head(50).to_csv('data/test_sample_data.csv', index=False)
print('✅ Saved: test_sample_data.csv')

print('🎉 Models and data created successfully!')
print(f'📊 Features used: {len(model_features)}')
print(f'🎯 Training samples: {n_samples}')
"

REM Test installation
echo 🧪 Testing installation...
python -c "
import pandas as pd
import numpy as np
import sklearn
import streamlit

print('✅ Core libraries working')
print('🎉 Installation test complete!')
"

echo.
echo 🎉 Setup Complete!
echo ==================
echo.
echo 🚀 To start the enhanced dashboard:
echo    streamlit run app_enhanced.py
echo.
echo 📊 To run the original dashboard:
echo    streamlit run app.py
echo.
echo 📋 Key Features Available:
echo    ✅ SHAP Model Interpretability
echo    ✅ Cross-validation ^& Uncertainty Estimation
echo    ✅ Data Quality Validation
echo    ✅ Prediction Logging
echo    ✅ Maintenance Recommendations
echo    ✅ Advanced Visualizations
echo.
echo 📚 See README.md for detailed usage instructions

pause
