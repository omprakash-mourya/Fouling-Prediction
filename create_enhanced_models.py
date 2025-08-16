"""
Enhanced Model Creation Script
Creates all necessary models and data for the enhanced fouling prediction system.
"""

import numpy as np
import pandas as pd
import pickle
import os
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.svm import SVR, SVC
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

def calculate_derived_features(df):
    """Calculate derived features from basic heat exchanger parameters."""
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

def main():
    print("🔥 Creating Enhanced Heat Exchanger Fouling Prediction Models")
    print("=" * 60)
    
    # Create directories
    os.makedirs('models', exist_ok=True)
    os.makedirs('data', exist_ok=True)
    os.makedirs('logs', exist_ok=True)
    
    print("📊 Generating sample data...")
    
    # Set random seed for reproducibility
    np.random.seed(42)
    n_samples = 500
    
    # Generate realistic heat exchanger data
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
    
    # Ensure physical consistency
    sample_data['outlet_temp_hot'] = np.minimum(sample_data['outlet_temp_hot'], 
                                               sample_data['inlet_temp_hot'] - 5)
    sample_data['outlet_temp_cold'] = np.maximum(sample_data['outlet_temp_cold'], 
                                                sample_data['inlet_temp_cold'] + 2)
    sample_data['outlet_pressure_hot'] = np.minimum(sample_data['outlet_pressure_hot'], 
                                                   sample_data['inlet_pressure_hot'])
    sample_data['outlet_pressure_cold'] = np.minimum(sample_data['outlet_pressure_cold'], 
                                                    sample_data['inlet_pressure_cold'])
    
    print("🧮 Calculating derived features...")
    
    # Calculate derived features
    sample_data_with_derived = calculate_derived_features(sample_data)
    
    # Define model features
    model_features = [
        'inlet_temp_cold', 'outlet_temp_cold', 'inlet_pressure_cold', 'outlet_pressure_cold',
        'flow_rate_cold', 'thermal_efficiency', 'lmtd', 'overall_htc',
        'pressure_drop_cold', 'temp_drop_hot', 'flow_ratio', 'operating_time_sqrt'
    ]
    
    X = sample_data_with_derived[model_features].values
    
    print("🎯 Creating target variables...")
    
    # Create realistic fouling targets
    # Base fouling factor increases with operating time and decreases with efficiency
    base_fouling = 0.0001 + (sample_data_with_derived['operating_time'] / 10000) * 0.0005
    efficiency_factor = (100 - sample_data_with_derived['thermal_efficiency']) / 100 * 0.0003
    noise = np.random.normal(0, 0.00005, n_samples)
    
    y_reg = np.clip(base_fouling + efficiency_factor + noise, 0.0001, 0.001)
    y_clf = (y_reg > 0.0003).astype(int)  # Binary classification threshold
    
    print("🤖 Training models...")
    
    # Split data for training
    X_train, X_test, y_reg_train, y_reg_test = train_test_split(
        X, y_reg, test_size=0.2, random_state=42
    )
    X_train_clf, X_test_clf, y_clf_train, y_clf_test = train_test_split(
        X, y_clf, test_size=0.2, random_state=42, stratify=y_clf
    )
    
    # Train Random Forest models
    print("  🌲 Training Random Forest models...")
    rf_reg = RandomForestRegressor(n_estimators=100, random_state=42, max_depth=10)
    rf_reg.fit(X_train, y_reg_train)
    
    rf_clf = RandomForestClassifier(n_estimators=100, random_state=42, max_depth=10)
    rf_clf.fit(X_train_clf, y_clf_train)
    
    # Train SVM models with scaling
    print("  🎯 Training SVM models...")
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    svm_reg = SVR(kernel='rbf', C=1.0, gamma='scale')
    svm_reg.fit(X_train_scaled, y_reg_train)
    
    svm_clf = SVC(kernel='rbf', C=1.0, gamma='scale', probability=True)
    svm_clf.fit(X_train_scaled, y_clf_train)
    
    print("💾 Saving models...")
    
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
            'training_samples': len(X_train),
            'feature_count': len(model_features),
            'created_date': pd.Timestamp.now().isoformat()
        }
        
        with open(f'models/{name}.pkl', 'wb') as f:
            pickle.dump(model_metadata, f)
        print(f"  ✅ Saved: {name}.pkl")
    
    # Save preprocessing artifacts
    with open('models/preprocessing_artifacts.pkl', 'wb') as f:
        pickle.dump({
            'scaler': scaler,
            'feature_names_final': model_features,
            'n_features': len(model_features),
            'version': '2.0_enhanced',
            'created_date': pd.Timestamp.now().isoformat()
        }, f)
    print("  ✅ Saved: preprocessing_artifacts.pkl")
    
    print("📊 Saving sample data...")
    
    # Save sample data (basic features only)
    sample_data.head(50).to_csv('data/test_sample_data.csv', index=False)
    print("  ✅ Saved: test_sample_data.csv")
    
    # Save larger dataset for testing
    sample_data.to_csv('data/full_sample_data.csv', index=False)
    print("  ✅ Saved: full_sample_data.csv")
    
    print("\n🎉 Enhanced models and data created successfully!")
    print(f"📊 Features used: {len(model_features)}")
    print(f"🎯 Training samples: {len(X_train)}")
    print(f"🧪 Test samples: {len(X_test)}")
    
    # Quick model evaluation
    print("\n📈 Quick Model Evaluation:")
    print(f"  Random Forest Regression R²: {rf_reg.score(X_test, y_reg_test):.3f}")
    print(f"  Random Forest Classification Accuracy: {rf_clf.score(X_test_clf, y_clf_test):.3f}")
    print(f"  SVM Regression R²: {svm_reg.score(X_test_scaled, y_reg_test):.3f}")
    print(f"  SVM Classification Accuracy: {svm_clf.score(X_test_scaled, y_clf_test):.3f}")
    
    print("\n🚀 Ready to run enhanced dashboard:")
    print("   streamlit run app_enhanced.py")

if __name__ == "__main__":
    main()
