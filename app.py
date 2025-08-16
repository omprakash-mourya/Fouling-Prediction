"""
Heat Exchanger Fouling Prediction Dashboard

A Streamlit web application for real-time heat exchanger fouling prediction
and monitoring. Provides both regression and classification predictions with
detailed explanations and maintenance recommendations.

Author: Heat Exchanger ML System
"""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import pickle
import os
import warnings
warnings.filterwarnings('ignore')

# Configure page
st.set_page_config(
    page_title="Heat Exchanger Fouling Prediction",
    page_icon="🔥",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-container {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 0.5rem 0;
    }
    .critical { color: #ff4444; font-weight: bold; }
    .warning { color: #ff8800; font-weight: bold; }
    .caution { color: #ffaa00; font-weight: bold; }
    .normal { color: #44aa44; font-weight: bold; }
</style>
""", unsafe_allow_html=True)

@st.cache_data
def load_model(model_path):
    """Load a trained model from pickle file."""
    try:
        with open(model_path, 'rb') as f:
            return pickle.load(f)
    except FileNotFoundError:
        st.error(f"Model file not found: {model_path}")
        return None

@st.cache_data
def load_sample_data():
    """Load sample data for testing."""
    try:
        data = pd.read_csv('data/test_sample_data.csv')
        return data
    except FileNotFoundError:
        # Generate sample data if file not found
        return generate_sample_data()

def generate_sample_data():
    """Generate sample data for demonstration."""
    np.random.seed(42)
    n_samples = 50
    
    data = {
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
    }
    
    df = pd.DataFrame(data)
    return df

def calculate_derived_features(df):
    """Calculate derived features from basic process variables."""
    df = df.copy()
    
    # Physical constants
    cp_hot = 2500   # J/(kg·K)
    cp_cold = 4200  # J/(kg·K)
    
    # Calculate derived features
    Q_actual = df['flow_rate_hot'] * cp_hot * (df['inlet_temp_hot'] - df['outlet_temp_hot'])
    C_hot = df['flow_rate_hot'] * cp_hot
    C_cold = df['flow_rate_cold'] * cp_cold
    C_min = np.minimum(C_hot, C_cold)
    Q_max = C_min * (df['inlet_temp_hot'] - df['inlet_temp_cold'])
    
    df['thermal_efficiency'] = np.clip((Q_actual / Q_max) * 100, 0, 100)
    
    # LMTD calculation
    delta_T1 = df['inlet_temp_hot'] - df['outlet_temp_cold']
    delta_T2 = df['outlet_temp_hot'] - df['inlet_temp_cold']
    delta_T1 = np.maximum(delta_T1, 0.1)
    delta_T2 = np.maximum(delta_T2, 0.1)
    ratio = np.clip(delta_T1 / delta_T2, 0.01, 100)
    df['lmtd'] = np.abs((delta_T1 - delta_T2) / np.log(ratio))
    
    # Overall heat transfer coefficient (simplified)
    df['overall_htc'] = np.clip(Q_actual / (100 * df['lmtd']), 100, 2500)
    
    # Pressure drops
    df['pressure_drop_cold'] = df['inlet_pressure_cold'] - df['outlet_pressure_cold']
    
    # Temperature differences
    df['temp_drop_hot'] = df['inlet_temp_hot'] - df['outlet_temp_hot']
    
    # Flow and operational features
    df['flow_ratio'] = df['flow_rate_hot'] / df['flow_rate_cold']
    df['operating_time_sqrt'] = np.sqrt(df['operating_time'])
    
    # Average temperatures
    df['avg_temp_cold'] = (df['inlet_temp_cold'] + df['outlet_temp_cold']) / 2
    
    return df

def predict_fouling(input_data, model_type='regression', algorithm='random_forest'):
    """Predict fouling factor or status using trained models."""
    try:
        # Load model
        model_filename = f"models/{algorithm}_{model_type}.pkl"
        model_data = load_model(model_filename)
        
        if model_data is None:
            return None
        
        # Load preprocessing artifacts
        preprocessing = load_model("models/preprocessing_artifacts.pkl")
        
        if preprocessing is None:
            st.warning("Preprocessing artifacts not found. Using original features.")
            X = input_data
        else:
            # Ensure input has correct features
            required_features = model_data['feature_names']
            available_features = [f for f in required_features if f in input_data.columns]
            
            if len(available_features) < len(required_features):
                st.warning(f"Some features missing. Using {len(available_features)} out of {len(required_features)} features.")
                st.info(f"Missing features: {set(required_features) - set(available_features)}")
            
            # Select and order features - use only available features
            X = input_data[available_features]
            
            # Update feature names to match what we actually have
            model_data_copy = model_data.copy()
            model_data_copy['feature_names'] = available_features
            
            # Apply scaling if needed
            if model_data['use_scaled'] and preprocessing:
                scaler = preprocessing['scaler']
                try:
                    # Only scale the features that were used in training
                    X_processed = pd.DataFrame(scaler.transform(X), columns=X.columns, index=X.index)
                except Exception as e:
                    st.error(f"Scaling error: {str(e)}. Using unscaled features.")
                    X_processed = X
            else:
                X_processed = X
        
        # Make predictions
        predictions = model_data['model'].predict(X_processed)
        
        return predictions, model_data
        
    except Exception as e:
        st.error(f"Error making predictions: {str(e)}")
        return None, None

def get_maintenance_recommendation(fouling_factor, threshold=0.0002):
    """Generate maintenance recommendation based on fouling factor."""
    if fouling_factor > threshold * 1.5:
        status = "CRITICAL"
        message = "🚨 Immediate maintenance required. Heat exchanger severely fouled."
        color = "critical"
    elif fouling_factor > threshold:
        status = "WARNING"
        message = "⚠️ Maintenance recommended. Fouling above critical threshold."
        color = "warning"
    elif fouling_factor > threshold * 0.7:
        status = "CAUTION"
        message = "⚡ Monitor closely. Fouling approaching critical level."
        color = "caution"
    else:
        status = "NORMAL"
        message = "✅ Heat exchanger operating normally."
        color = "normal"
    
    return {
        'status': status,
        'message': message,
        'color': color,
        'fouling_factor': fouling_factor,
        'threshold': threshold,
        'percentage_of_threshold': (fouling_factor / threshold) * 100
    }

def main():
    # Header
    st.markdown('<h1 class="main-header">🔥 Heat Exchanger Fouling Prediction Dashboard</h1>', 
                unsafe_allow_html=True)
    
    st.markdown("""
    This dashboard predicts heat exchanger fouling using machine learning models trained on process sensor data.
    Upload your data or use sample data to get real-time fouling predictions and maintenance recommendations.
    """)
    
    # Sidebar
    st.sidebar.header("⚙️ Configuration")
    
    # Model selection
    model_algorithm = st.sidebar.selectbox(
        "Select Algorithm",
        ["random_forest", "svm", "xgboost"],
        help="Choose the machine learning algorithm for predictions"
    )
    
    prediction_type = st.sidebar.selectbox(
        "Prediction Type",
        ["Both", "Regression Only", "Classification Only"],
        help="Choose what to predict: continuous fouling factor, binary status, or both"
    )
    
    fouling_threshold = st.sidebar.number_input(
        "Fouling Threshold (m²K/W)",
        min_value=0.0001,
        max_value=0.001,
        value=0.0002,
        step=0.00001,
        format="%.6f",
        help="Critical fouling factor threshold for maintenance decisions"
    )
    
    # Data input section
    st.header("📊 Data Input")
    
    data_source = st.radio(
        "Choose data source:",
        ["Upload CSV File", "Use Sample Data", "Manual Input"]
    )
    
    if data_source == "Upload CSV File":
        uploaded_file = st.file_uploader("Choose a CSV file", type="csv")
        
        if uploaded_file is not None:
            try:
                input_data = pd.read_csv(uploaded_file)
                st.success(f"Data loaded successfully! Shape: {input_data.shape}")
                
                # Check if derived features need to be calculated
                required_basic_features = [
                    'inlet_temp_hot', 'outlet_temp_hot', 'inlet_temp_cold', 'outlet_temp_cold',
                    'inlet_pressure_hot', 'outlet_pressure_hot', 'inlet_pressure_cold', 'outlet_pressure_cold',
                    'flow_rate_hot', 'flow_rate_cold', 'operating_time'
                ]
                
                if all(feature in input_data.columns for feature in required_basic_features):
                    if st.button("Calculate Derived Features"):
                        input_data = calculate_derived_features(input_data)
                        st.success("Derived features calculated!")
                
            except Exception as e:
                st.error(f"Error loading file: {str(e)}")
                input_data = None
        else:
            input_data = None
            
    elif data_source == "Use Sample Data":
        input_data = load_sample_data()
        st.success(f"Sample data loaded! Shape: {input_data.shape}")
        
        # Check if derived features need to be calculated
        required_derived_features = ['thermal_efficiency', 'lmtd', 'overall_htc']
        if not all(feature in input_data.columns for feature in required_derived_features):
            with st.spinner("Calculating derived features..."):
                input_data = calculate_derived_features(input_data)
                st.success("Derived features calculated automatically!")
        
    else:  # Manual Input
        st.subheader("Enter Process Parameters")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.write("**Hot Fluid (Process Side)**")
            inlet_temp_hot = st.number_input("Inlet Temperature (°C)", value=120.0, min_value=50.0, max_value=200.0)
            outlet_temp_hot = st.number_input("Outlet Temperature (°C)", value=95.0, min_value=40.0, max_value=180.0)
            inlet_pressure_hot = st.number_input("Inlet Pressure (bar)", value=5.5, min_value=1.0, max_value=15.0)
            outlet_pressure_hot = st.number_input("Outlet Pressure (bar)", value=5.2, min_value=1.0, max_value=15.0)
            flow_rate_hot = st.number_input("Flow Rate (kg/s)", value=25.0, min_value=5.0, max_value=100.0)
            
        with col2:
            st.write("**Cold Fluid (Coolant Side)**")
            inlet_temp_cold = st.number_input("Inlet Temperature (°C)", value=25.0, min_value=5.0, max_value=50.0)
            outlet_temp_cold = st.number_input("Outlet Temperature (°C)", value=35.0, min_value=10.0, max_value=80.0)
            inlet_pressure_cold = st.number_input("Inlet Pressure (bar)", value=3.5, min_value=1.0, max_value=10.0)
            outlet_pressure_cold = st.number_input("Outlet Pressure (bar)", value=3.3, min_value=1.0, max_value=10.0)
            flow_rate_cold = st.number_input("Flow Rate (kg/s)", value=35.0, min_value=10.0, max_value=150.0)
        
        operating_time = st.number_input("Operating Time (hours)", value=2000.0, min_value=0.0, max_value=20000.0)
        
        # Add predict button for manual input
        predict_button = st.button("🔮 Predict Fouling", type="primary", help="Click to calculate fouling predictions")
        
        if predict_button:
            # Create dataframe from manual input
            manual_data = {
                'inlet_temp_hot': [inlet_temp_hot],
                'outlet_temp_hot': [outlet_temp_hot],
                'inlet_temp_cold': [inlet_temp_cold],
                'outlet_temp_cold': [outlet_temp_cold],
                'inlet_pressure_hot': [inlet_pressure_hot],
                'outlet_pressure_hot': [outlet_pressure_hot],
                'inlet_pressure_cold': [inlet_pressure_cold],
                'outlet_pressure_cold': [outlet_pressure_cold],
                'flow_rate_hot': [flow_rate_hot],
                'flow_rate_cold': [flow_rate_cold],
                'operating_time': [operating_time]
            }
            
            input_data = pd.DataFrame(manual_data)
            input_data = calculate_derived_features(input_data)
            st.success("✅ Process parameters processed and derived features calculated!")
        else:
            input_data = None
    
    # Predictions section
    if input_data is not None and not input_data.empty:
        st.header("🔮 Predictions")
        
        # Make predictions
        if prediction_type in ["Both", "Regression Only"]:
            with st.spinner("Making fouling factor predictions..."):
                reg_predictions, reg_model = predict_fouling(input_data, 'regression', model_algorithm)
            
            if reg_predictions is not None:
                st.subheader("Fouling Factor Prediction (Regression)")
                
                # Display predictions
                if len(reg_predictions) == 1:
                    # Single prediction
                    fouling_factor = reg_predictions[0]
                    recommendation = get_maintenance_recommendation(fouling_factor, fouling_threshold)
                    
                    col1, col2, col3 = st.columns(3)
                    
                    with col1:
                        st.metric(
                            "Predicted Fouling Factor",
                            f"{fouling_factor:.6f} m²K/W",
                            help="Higher values indicate more fouling"
                        )
                    
                    with col2:
                        st.metric(
                            "Threshold Percentage",
                            f"{recommendation['percentage_of_threshold']:.1f}%",
                            help="Percentage of critical threshold"
                        )
                    
                    with col3:
                        st.markdown(f"**Status:** <span class='{recommendation['color']}'>{recommendation['status']}</span>", 
                                  unsafe_allow_html=True)
                    
                    st.markdown(f"<div class='metric-container'><span class='{recommendation['color']}'>{recommendation['message']}</span></div>", 
                              unsafe_allow_html=True)
                    
                else:
                    # Multiple predictions
                    results_df = input_data.copy()
                    results_df['predicted_fouling_factor'] = reg_predictions
                    results_df['fouling_status_predicted'] = (reg_predictions > fouling_threshold).astype(int)
                    
                    st.write(f"**Predictions for {len(reg_predictions)} samples:**")
                    
                    # Summary statistics
                    col1, col2, col3, col4 = st.columns(4)
                    
                    with col1:
                        st.metric("Average Fouling", f"{reg_predictions.mean():.6f}")
                    with col2:
                        st.metric("Max Fouling", f"{reg_predictions.max():.6f}")
                    with col3:
                        st.metric("Above Threshold", f"{sum(reg_predictions > fouling_threshold)}")
                    with col4:
                        st.metric("Percentage Critical", f"{(sum(reg_predictions > fouling_threshold) / len(reg_predictions) * 100):.1f}%")
                    
                    # Plot predictions over time
                    fig = px.line(x=range(len(reg_predictions)), y=reg_predictions,
                                title="Fouling Factor Predictions Over Time",
                                labels={'x': 'Sample Index', 'y': 'Fouling Factor (m²K/W)'})
                    fig.add_hline(y=fouling_threshold, line_dash="dash", line_color="red",
                                annotation_text="Critical Threshold")
                    st.plotly_chart(fig, use_container_width=True)
                    
                    # Display detailed results
                    if st.checkbox("Show Detailed Results"):
                        display_columns = ['predicted_fouling_factor', 'fouling_status_predicted', 
                                         'thermal_efficiency', 'lmtd', 'operating_time']
                        available_columns = [col for col in display_columns if col in results_df.columns]
                        st.dataframe(results_df[available_columns])
        
        if prediction_type in ["Both", "Classification Only"]:
            with st.spinner("Making fouling status predictions..."):
                clf_predictions, clf_model = predict_fouling(input_data, 'classification', model_algorithm)
            
            if clf_predictions is not None:
                st.subheader("Fouling Status Prediction (Classification)")
                
                if len(clf_predictions) == 1:
                    # Single prediction
                    status = "FOULING DETECTED" if clf_predictions[0] == 1 else "NORMAL OPERATION"
                    color = "warning" if clf_predictions[0] == 1 else "normal"
                    
                    st.markdown(f"<div class='metric-container'><span class='{color}'>**Predicted Status:** {status}</span></div>", 
                              unsafe_allow_html=True)
                    
                else:
                    # Multiple predictions
                    fouling_detected = sum(clf_predictions)
                    normal_operation = len(clf_predictions) - fouling_detected
                    
                    col1, col2, col3 = st.columns(3)
                    
                    with col1:
                        st.metric("Fouling Detected", fouling_detected)
                    with col2:
                        st.metric("Normal Operation", normal_operation)
                    with col3:
                        st.metric("Detection Rate", f"{(fouling_detected / len(clf_predictions) * 100):.1f}%")
                    
                    # Status over time
                    fig = px.bar(x=range(len(clf_predictions)), y=clf_predictions,
                               title="Fouling Status Predictions",
                               labels={'x': 'Sample Index', 'y': 'Fouling Status (1=Detected, 0=Normal)'})
                    st.plotly_chart(fig, use_container_width=True)
        
        # Feature importance section
        if st.checkbox("Show Feature Importance"):
            st.header("📈 Feature Importance Analysis")
            
            if prediction_type in ["Both", "Regression Only"] and reg_model:
                if hasattr(reg_model['model'], 'feature_importances_'):
                    importance_df = pd.DataFrame({
                        'Feature': reg_model['feature_names'],
                        'Importance': reg_model['model'].feature_importances_
                    }).sort_values('Importance', ascending=False)
                    
                    fig = px.bar(importance_df.head(15), x='Importance', y='Feature',
                               orientation='h', title="Top 15 Feature Importances (Regression)")
                    fig.update_layout(yaxis={'categoryorder': 'total ascending'})
                    st.plotly_chart(fig, use_container_width=True)
        
        # Data visualization section
        if st.checkbox("Show Data Visualization"):
            st.header("📊 Data Visualization")
            
            if len(input_data) > 1:
                # Correlation heatmap
                numeric_cols = input_data.select_dtypes(include=[np.number]).columns
                if len(numeric_cols) > 2:
                    correlation_matrix = input_data[numeric_cols].corr()
                    
                    fig = px.imshow(correlation_matrix, 
                                  title="Feature Correlation Heatmap",
                                  color_continuous_scale="RdBu_r",
                                  aspect="auto")
                    st.plotly_chart(fig, use_container_width=True)
                
                # Feature distributions
                key_features = ['thermal_efficiency', 'lmtd', 'overall_htc', 'operating_time']
                available_features = [f for f in key_features if f in input_data.columns]
                
                if available_features:
                    selected_feature = st.selectbox("Select feature to visualize:", available_features)
                    
                    fig = px.histogram(input_data, x=selected_feature,
                                     title=f"Distribution of {selected_feature}")
                    st.plotly_chart(fig, use_container_width=True)
    
    # Information section
    st.header("ℹ️ About This Dashboard")
    
    with st.expander("Model Information"):
        st.write("""
        **Heat Exchanger Fouling Prediction Models**
        
        This dashboard uses machine learning models trained on synthetic heat exchanger data
        to predict fouling based on process sensor measurements.
        
        **Available Models:**
        - **Random Forest**: Ensemble method providing good interpretability and robust performance
        - **Support Vector Machine (SVM)**: Kernel-based method with feature scaling
        - **XGBoost**: Advanced gradient boosting (if available)
        
        **Prediction Types:**
        - **Regression**: Predicts continuous fouling factor values (m²K/W)
        - **Classification**: Predicts binary fouling status (above/below threshold)
        
        **Key Features Used:**
        - Process temperatures (inlet/outlet, hot/cold sides)
        - Process pressures and pressure drops
        - Flow rates and flow ratios
        - Operating time since last cleaning
        - Derived features: thermal efficiency, LMTD, overall heat transfer coefficient
        """)
    
    with st.expander("Engineering Background"):
        st.write("""
        **Heat Exchanger Fouling**
        
        Fouling is the accumulation of unwanted material on heat transfer surfaces, which:
        - Reduces thermal efficiency
        - Increases pressure drop
        - Necessitates more frequent maintenance
        - Increases operational costs
        
        **Key Engineering Formulas:**
        - **Thermal Efficiency**: η = (Q_actual / Q_max) × 100%
        - **Fouling Factor**: R_f = (1/U_dirty) - (1/U_clean)
        - **LMTD**: ΔT_lm = (ΔT₁ - ΔT₂) / ln(ΔT₁/ΔT₂)
        
        **Critical Threshold**: The fouling factor threshold (default 0.0002 m²K/W) represents
        the point where maintenance should be considered to prevent significant efficiency loss.
        """)
    
    with st.expander("Usage Instructions"):
        st.write("""
        **How to Use This Dashboard:**
        
        1. **Select Model**: Choose the algorithm and prediction type in the sidebar
        2. **Input Data**: Upload a CSV file, use sample data, or enter parameters manually
        3. **View Predictions**: Get fouling factor predictions and maintenance recommendations
        4. **Analyze Results**: Explore feature importance and data visualizations
        
        **Required CSV Columns** (for upload):
        - inlet_temp_hot, outlet_temp_hot (°C)
        - inlet_temp_cold, outlet_temp_cold (°C)
        - inlet_pressure_hot, outlet_pressure_hot (bar)
        - inlet_pressure_cold, outlet_pressure_cold (bar)
        - flow_rate_hot, flow_rate_cold (kg/s)
        - operating_time (hours)
        
        The dashboard will automatically calculate derived features like thermal efficiency and LMTD.
        """)

if __name__ == "__main__":
    main()
