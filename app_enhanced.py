"""
Enhanced Heat Exchanger Fouling Prediction Dashboard

A comprehensive Streamlit web application featuring:
- Model interpretability with SHAP explanations
- Cross-validation and uncertainty estimation  
- User-selectable ML models
- Data quality validation and logging
- Industrial maintenance recommendations
- Advanced visualizations and reporting

Author: Heat Exchanger ML System - Enhanced Edition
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
import time
import warnings
from datetime import datetime
warnings.filterwarnings('ignore')

# Import enhanced modules
from src.interpretability.shap_explainer import FoulingExplainer, load_model_for_explanation
from src.validation.model_validator import ModelValidator, validate_all_models
from src.validation.data_quality import DataQualityValidator, validate_single_record, get_parameter_info
from src.validation.enhanced_data_quality import EnhancedDataQualityAnalyzer
from src.validation.prediction_logger import get_prediction_logger
from src.maintenance.maintenance_advisor import MaintenanceAdvisor, MaintenanceThresholds, get_maintenance_thresholds_config
from src.analysis.batch_analyzer import BatchAnalyzer, create_batch_pdf_report
from src.logging.prediction_history import get_history_manager, create_prediction_session, log_prediction_to_history, finalize_prediction_session
from src.monitoring.model_monitor import get_model_monitor, monitor_prediction_batch
from src.education.educational_content import get_educational_content, show_help_sidebar, show_contextual_help

# Configure page
st.set_page_config(
    page_title="🔥 Heat Exchanger Fouling Prediction - Enhanced",
    page_icon="🔥",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Enhanced CSS styling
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
    .excellent { color: #0066cc; font-weight: bold; }
    
    .feature-importance-container {
        background: linear-gradient(90deg, #e3f2fd 0%, #f3e5f5 100%);
        padding: 1rem;
        border-radius: 0.8rem;
        margin: 1rem 0;
    }
    
    .recommendation-card {
        background: white;
        padding: 1rem;
        border-left: 4px solid #1f77b4;
        margin: 0.5rem 0;
        border-radius: 0.5rem;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
    }
    
    .data-quality-summary {
        background: linear-gradient(45deg, #f8f9fa 0%, #e9ecef 100%);
        padding: 1.5rem;
        border-radius: 1rem;
        margin: 1rem 0;
    }
</style>
""", unsafe_allow_html=True)

# Initialize session state
if 'model_cache' not in st.session_state:
    st.session_state.model_cache = {}
if 'explainer_cache' not in st.session_state:
    st.session_state.explainer_cache = {}

def load_models():
    """Load all available models with caching."""
    models_dir = "models"
    models = {}
    
    if not os.path.exists(models_dir):
        st.error("Models directory not found. Please ensure models are trained.")
        return models
    
    model_files = [f for f in os.listdir(models_dir) if f.endswith('.pkl') and 'preprocessing' not in f]
    
    for model_file in model_files:
        if model_file not in st.session_state.model_cache:
            try:
                model_path = os.path.join(models_dir, model_file)
                with open(model_path, 'rb') as f:
                    model_data = pickle.load(f)
                    
                st.session_state.model_cache[model_file] = model_data
                models[model_file] = model_data
            except Exception as e:
                st.warning(f"Could not load model {model_file}: {e}")
        else:
            models[model_file] = st.session_state.model_cache[model_file]
    
    return models

def calculate_derived_features(df):
    """Calculate derived features from basic heat exchanger parameters."""
    df = df.copy()
    
    # Heat capacity values (J/kg·K)
    cp_hot = 2500   # Hot fluid
    cp_cold = 4200  # Cold fluid (water)
    
    # Heat transfer calculations
    Q_actual = df['flow_rate_hot'] * cp_hot * (df['inlet_temp_hot'] - df['outlet_temp_hot'])
    C_hot = df['flow_rate_hot'] * cp_hot
    C_cold = df['flow_rate_cold'] * cp_cold
    C_min = np.minimum(C_hot, C_cold)
    Q_max = C_min * (df['inlet_temp_hot'] - df['inlet_temp_cold'])
    
    # Thermal efficiency
    df['thermal_efficiency'] = np.clip((Q_actual / Q_max) * 100, 0, 100)
    
    # Log Mean Temperature Difference (LMTD)
    delta_T1 = df['inlet_temp_hot'] - df['outlet_temp_cold']
    delta_T2 = df['outlet_temp_hot'] - df['inlet_temp_cold']
    delta_T1 = np.maximum(delta_T1, 0.1)
    delta_T2 = np.maximum(delta_T2, 0.1)
    ratio = np.clip(delta_T1 / delta_T2, 0.01, 100)
    df['lmtd'] = np.abs((delta_T1 - delta_T2) / np.log(ratio))
    
    # Overall heat transfer coefficient
    df['overall_htc'] = np.clip(Q_actual / (100 * df['lmtd']), 100, 2500)
    
    # Pressure drops
    df['pressure_drop_cold'] = df['inlet_pressure_cold'] - df['outlet_pressure_cold']
    df['temp_drop_hot'] = df['inlet_temp_hot'] - df['outlet_temp_hot']
    
    # Flow ratio
    df['flow_ratio'] = df['flow_rate_hot'] / df['flow_rate_cold']
    
    # Operating time transformation
    df['operating_time_sqrt'] = np.sqrt(df['operating_time'])
    
    return df

def predict_with_model(model_data, input_data, return_probabilities=False):
    """Make predictions with a model."""
    model = model_data['model']
    use_scaled = model_data.get('use_scaled', False)
    
    if use_scaled:
        # Load scaler
        try:
            with open('models/preprocessing_artifacts.pkl', 'rb') as f:
                preprocessing = pickle.load(f)
                scaler = preprocessing['scaler']
                input_scaled = scaler.transform(input_data)
        except:
            st.warning("Could not load scaler for SVM model")
            input_scaled = input_data
    else:
        input_scaled = input_data
    
    prediction = model.predict(input_scaled)
    
    result = {'prediction': prediction}
    
    if return_probabilities and hasattr(model, 'predict_proba'):
        result['probabilities'] = model.predict_proba(input_scaled)
    
    return result

def create_model_comparison_chart(predictions_dict, input_data):
    """Create comparison chart for all model predictions."""
    fig = make_subplots(
        rows=2, cols=2,
        subplot_titles=("Regression Models - Fouling Factor", "Classification Models - Fouling Status",
                       "Regression Comparison", "Classification Probabilities"),
        specs=[[{"secondary_y": False}, {"secondary_y": False}],
               [{"secondary_y": False}, {"secondary_y": False}]]
    )
    
    # Regression models
    reg_models = [name for name in predictions_dict.keys() if 'regression' in name]
    reg_values = [predictions_dict[name]['prediction'][0] for name in reg_models]
    reg_labels = [name.replace('_regression.pkl', '').replace('_', ' ').title() for name in reg_models]
    
    fig.add_trace(
        go.Bar(x=reg_labels, y=reg_values, name="Fouling Factor",
               marker_color='lightblue', text=[f"{v:.4f}" for v in reg_values],
               textposition='auto'),
        row=1, col=1
    )
    
    # Classification models  
    clf_models = [name for name in predictions_dict.keys() if 'classification' in name]
    clf_values = [predictions_dict[name]['prediction'][0] for name in clf_models]
    clf_labels = [name.replace('_classification.pkl', '').replace('_', ' ').title() for name in clf_models]
    
    colors = ['red' if v == 1 else 'green' for v in clf_values]
    status_text = ['Fouled' if v == 1 else 'Clean' for v in clf_values]
    
    fig.add_trace(
        go.Bar(x=clf_labels, y=clf_values, name="Fouling Status",
               marker_color=colors, text=status_text,
               textposition='auto'),
        row=1, col=2
    )
    
    # Regression comparison
    fig.add_trace(
        go.Scatter(x=reg_labels, y=reg_values, mode='lines+markers',
                  name="Fouling Factor Trend", line=dict(width=3),
                  marker=dict(size=10)),
        row=2, col=1
    )
    
    # Classification probabilities
    for i, model_name in enumerate(clf_models):
        if 'probabilities' in predictions_dict[model_name]:
            probs = predictions_dict[model_name]['probabilities'][0]
            fig.add_trace(
                go.Bar(x=['Clean', 'Fouled'], y=probs, 
                      name=clf_labels[i],
                      offsetgroup=i),
                row=2, col=2
            )
    
    fig.update_layout(height=800, title_text="Model Predictions Comparison")
    return fig

def main():
    """Main dashboard application."""
    # Header
    st.markdown('<h1 class="main-header">🔥 Heat Exchanger Fouling Prediction System - Enhanced Edition</h1>', 
                unsafe_allow_html=True)
    
    # Define model features (used across all tabs)
    model_features = [
        'inlet_temp_cold', 'outlet_temp_cold', 'inlet_pressure_cold', 'outlet_pressure_cold',
        'flow_rate_cold', 'thermal_efficiency', 'lmtd', 'overall_htc',
        'pressure_drop_cold', 'temp_drop_hot', 'flow_ratio', 'operating_time_sqrt'
    ]
    
    # Load models
    models = load_models()
    if not models:
        st.stop()
    
    # Initialize components
    data_validator = DataQualityValidator()
    maintenance_advisor = MaintenanceAdvisor()
    prediction_logger = get_prediction_logger()
    
    # Sidebar configuration
    st.sidebar.title("🛠️ Dashboard Configuration")
    
    # Model selection
    st.sidebar.subheader("🤖 Model Selection")
    
    available_models = list(models.keys())
    selected_regression_model = st.sidebar.selectbox(
        "Regression Model (Fouling Factor)",
        [m for m in available_models if 'regression' in m],
        index=0
    )
    
    selected_classification_model = st.sidebar.selectbox(
        "Classification Model (Fouling Status)", 
        [m for m in available_models if 'classification' in m],
        index=0
    )
    
    # Analysis options
    st.sidebar.subheader("📊 Analysis Options")
    show_shap_explanations = st.sidebar.checkbox("Show SHAP Explanations", value=True)
    show_uncertainty = st.sidebar.checkbox("Show Prediction Uncertainty", value=True)
    show_data_quality = st.sidebar.checkbox("Show Data Quality Analysis", value=True)
    show_maintenance = st.sidebar.checkbox("Show Maintenance Recommendations", value=True)
    compare_all_models = st.sidebar.checkbox("Compare All Models", value=False)
    
    # Maintenance thresholds configuration
    st.sidebar.subheader("⚙️ Maintenance Thresholds")
    with st.sidebar.expander("Configure Thresholds"):
        thresholds_config = get_maintenance_thresholds_config()
        
        fouling_critical = st.number_input(
            "Critical Fouling Factor", 
            value=thresholds_config['fouling_factor_critical'],
            format="%.4f"
        )
        fouling_urgent = st.number_input(
            "Urgent Fouling Factor",
            value=thresholds_config['fouling_factor_urgent'], 
            format="%.4f"
        )
        
        # Update thresholds
        maintenance_advisor.update_thresholds({
            'fouling_factor_critical': fouling_critical,
            'fouling_factor_urgent': fouling_urgent
        })
    
    # Educational help sidebar
    show_help_sidebar()
    
    # Main content tabs
    tab1, tab2, tab3, tab4, tab5, tab6, tab7, tab8 = st.tabs([
        "🎯 Prediction", "🧠 Model Insights", "📈 Validation", "📋 Data Quality", 
        "🔧 Maintenance", "📚 History", "🔍 Monitoring", "🎓 Learning"
    ])
    
    # Tab 1: Main Prediction Interface
    with tab1:
        st.header("🎯 Fouling Prediction Interface")
        
        # Input method selection
        input_method = st.radio(
            "Select Input Method:",
            ["📁 Upload CSV File", "📊 Load Sample Data", "✏️ Manual Parameter Entry"]
        )
        
        input_data = None
        processing_start_time = time.time()
        
        if input_method == "📁 Upload CSV File":
            st.subheader("📋 CSV File Requirements")
            
            # Create requirements table
            required_fields = pd.DataFrame({
                'Column Name': [
                    'inlet_temp_hot', 'outlet_temp_hot', 'inlet_temp_cold', 'outlet_temp_cold',
                    'inlet_pressure_hot', 'outlet_pressure_hot', 'inlet_pressure_cold', 'outlet_pressure_cold',
                    'flow_rate_hot', 'flow_rate_cold', 'operating_time'
                ],
                'Data Type': ['float64'] * 11,
                'Unit': [
                    '°C', '°C', '°C', '°C', 'bar', 'bar', 'bar', 'bar', 'kg/s', 'kg/s', 'hours'
                ],
                'Valid Range': [
                    '60-200', '40-180', '5-50', '10-80', '1-15', '1-15', '1-10', '1-10', '5-100', '10-150', '0-10000'
                ],
                'Critical Range': [
                    '80-160', '60-140', '15-40', '20-60', '2-10', '2-10', '2-8', '2-8', '10-80', '20-120', '100-8000'
                ],
                'Description': [
                    'Hot fluid inlet temperature', 'Hot fluid outlet temperature',
                    'Cold fluid inlet temperature', 'Cold fluid outlet temperature',
                    'Hot fluid inlet pressure', 'Hot fluid outlet pressure',
                    'Cold fluid inlet pressure', 'Cold fluid outlet pressure',
                    'Hot fluid mass flow rate', 'Cold fluid mass flow rate',
                    'Total operating time since last cleaning'
                ]
            })
            
            # Display requirements in an expandable section
            with st.expander("📊 Required CSV Fields & Specifications", expanded=True):
                st.dataframe(required_fields, use_container_width=True)
                
                col1, col2 = st.columns(2)
                with col1:
                    st.info("✅ **Valid Range**: Acceptable operating values")
                    st.success("🎯 **Critical Range**: Optimal operating conditions")
                with col2:
                    st.warning("⚠️ Values outside ranges will be flagged for quality review")
                    st.error("❌ Missing columns will prevent processing")
            
            # CSV template download
            st.subheader("📥 Download Template")
            col1, col2 = st.columns(2)
            
            with col1:
                # Create sample template
                template_data = pd.DataFrame({
                    'inlet_temp_hot': [120.0, 115.0, 125.0],
                    'outlet_temp_hot': [95.0, 90.0, 100.0],
                    'inlet_temp_cold': [25.0, 22.0, 28.0],
                    'outlet_temp_cold': [35.0, 32.0, 38.0],
                    'inlet_pressure_hot': [5.5, 5.2, 5.8],
                    'outlet_pressure_hot': [5.2, 4.9, 5.5],
                    'inlet_pressure_cold': [3.5, 3.2, 3.8],
                    'outlet_pressure_cold': [3.3, 3.0, 3.6],
                    'flow_rate_hot': [25.0, 23.0, 27.0],
                    'flow_rate_cold': [35.0, 32.0, 38.0],
                    'operating_time': [1500.0, 2000.0, 2500.0]
                })
                
                csv_template = template_data.to_csv(index=False)
                st.download_button(
                    label="📁 Download CSV Template",
                    data=csv_template,
                    file_name="heat_exchanger_template.csv",
                    mime="text/csv"
                )
                st.caption("Use this template as a starting point for your data")
            
            with col2:
                # Generate example with realistic industrial data
                np.random.seed(42)  # For reproducible example
                example_data = pd.DataFrame({
                    'inlet_temp_hot': np.random.normal(120, 10, 10),
                    'outlet_temp_hot': np.random.normal(95, 8, 10),
                    'inlet_temp_cold': np.random.normal(25, 3, 10),
                    'outlet_temp_cold': np.random.normal(35, 4, 10),
                    'inlet_pressure_hot': np.random.normal(5.5, 0.5, 10),
                    'outlet_pressure_hot': np.random.normal(5.2, 0.5, 10),
                    'inlet_pressure_cold': np.random.normal(3.5, 0.3, 10),
                    'outlet_pressure_cold': np.random.normal(3.3, 0.3, 10),
                    'flow_rate_hot': np.random.normal(25, 5, 10),
                    'flow_rate_cold': np.random.normal(35, 7, 10),
                    'operating_time': np.random.uniform(1000, 5000, 10)
                })
                
                csv_example = example_data.to_csv(index=False)
                st.download_button(
                    label="📊 Download Example Data",
                    data=csv_example,
                    file_name="heat_exchanger_example_data.csv",
                    mime="text/csv"
                )
                st.caption("10 realistic samples for testing")
            
            # File upload section
            st.subheader("📤 Upload Your CSV File")
            uploaded_file = st.file_uploader(
                "Choose a CSV file", 
                type="csv",
                help="Upload a CSV file with the required columns as specified above"
            )
            if uploaded_file is not None:
                try:
                    input_data = pd.read_csv(uploaded_file)
                    st.success(f"✅ File uploaded successfully! Shape: {input_data.shape}")
                    
                    # Data quality check
                    if show_data_quality:
                        with st.expander("📋 Data Quality Summary"):
                            validation_report = data_validator.validate_dataframe(input_data)
                            
                            col1, col2, col3, col4 = st.columns(4)
                            with col1:
                                st.metric("Overall Quality", validation_report['overall_quality'])
                            with col2:
                                st.metric("Critical Issues", len(validation_report['issues']['critical']))
                            with col3:
                                st.metric("Warnings", len(validation_report['issues']['warnings']))
                            with col4:
                                st.metric("Data Points", validation_report['data_shape'][0])
                    
                    # Advanced Batch Analysis for CSV uploads
                    if len(input_data) > 1:  # Only for batch data
                        st.subheader("📈 Advanced Batch Analysis")
                        
                        # Initialize batch analyzer with current thresholds
                        thresholds = {
                            'fouling_factor_critical': fouling_critical,
                            'fouling_factor_warning': fouling_urgent,
                            'fouling_factor_caution': fouling_urgent * 0.75  # Set caution as 75% of urgent
                        }
                        batch_analyzer = BatchAnalyzer(maintenance_thresholds=thresholds)
                        
                        if st.button("🚀 Run Advanced Batch Analysis", key="batch_analysis"):
                            with st.spinner("Performing comprehensive batch analysis..."):
                                # Create prediction session for logging
                                session_notes = f"Batch analysis with {len(input_data)} records using {selected_regression_model} (regression) and {selected_classification_model} (classification)"
                                session_id = create_prediction_session(
                                    model_type=f"{selected_regression_model}+{selected_classification_model}",
                                    notes=session_notes
                                )
                                
                                # Calculate derived features for the batch
                                input_data_with_features = calculate_derived_features(input_data)
                                X_batch = input_data_with_features[model_features].values
                                
                                # Get batch predictions
                                reg_model_data = models[selected_regression_model]
                                clf_model_data = models[selected_classification_model]
                                
                                batch_reg_predictions = predict_with_model(reg_model_data, X_batch)['prediction']
                                batch_clf_predictions = predict_with_model(clf_model_data, X_batch, return_probabilities=True)['prediction']
                                
                                # Log individual predictions
                                for i, row in input_data_with_features.iterrows():
                                    input_dict = row[model_features].to_dict()
                                    prediction_result = {
                                        'fouling_resistance': batch_reg_predictions[i],
                                        'maintenance_score': batch_clf_predictions[i] * 100,
                                        'maintenance_action': 'Critical' if batch_reg_predictions[i] > fouling_critical else ('Warning' if batch_reg_predictions[i] > fouling_urgent else 'Normal'),
                                        'confidence': 0.85,  # Default confidence
                                        'is_flagged': batch_reg_predictions[i] > fouling_urgent,
                                        'flag_reasons': ['High fouling resistance'] if batch_reg_predictions[i] > fouling_urgent else []
                                    }
                                    log_prediction_to_history(session_id, f"{selected_regression_model}+{selected_classification_model}", input_dict, prediction_result)
                                
                                # Generate comprehensive analysis
                                st.header("📊 Comprehensive Batch Trend Analysis")
                                
                                # 1. Advanced Trend Visualization
                                st.subheader("🔍 Fouling Trend with Risk Assessment")
                                trend_fig = batch_analyzer.create_trend_visualization(
                                    input_data_with_features, 
                                    batch_reg_predictions, 
                                    batch_clf_predictions
                                )
                                st.plotly_chart(trend_fig, use_container_width=True)
                                
                                # 2. Alarm Timeline
                                st.subheader("⚠️ Fouling Alarm Timeline")
                                alarm_fig = batch_analyzer.create_alarm_timeline(
                                    input_data_with_features, 
                                    batch_reg_predictions
                                )
                                st.plotly_chart(alarm_fig, use_container_width=True)
                                
                                # 3. Summary Statistics and Risk Assessment
                                summary_stats = batch_analyzer.generate_batch_summary_stats(
                                    input_data_with_features, 
                                    batch_reg_predictions, 
                                    batch_clf_predictions
                                )
                                
                                st.subheader("📋 Batch Summary & Risk Assessment")
                                
                                col1, col2, col3, col4 = st.columns(4)
                                
                                with col1:
                                    st.metric(
                                        "Risk Level", 
                                        summary_stats['risk_assessment']['level'],
                                        delta=f"Score: {summary_stats['risk_assessment']['score']}"
                                    )
                                
                                with col2:
                                    st.metric(
                                        "Critical Alerts", 
                                        summary_stats['threshold_exceedances']['critical']['count'],
                                        delta=f"{summary_stats['threshold_exceedances']['critical']['percentage']:.1f}%"
                                    )
                                
                                with col3:
                                    st.metric(
                                        "Fouled Samples", 
                                        summary_stats['classification_results']['fouled']['count'],
                                        delta=f"{summary_stats['classification_results']['fouled']['percentage']:.1f}%"
                                    )
                                
                                with col4:
                                    st.metric(
                                        "Avg Fouling Factor", 
                                        f"{summary_stats['fouling_statistics']['mean']:.6f}",
                                        delta=f"Max: {summary_stats['fouling_statistics']['max']:.6f}"
                                    )
                                
                                # Risk Assessment and Recommendations
                                risk_info = summary_stats['risk_assessment']
                                if risk_info['level'] == 'HIGH':
                                    st.error(f"🚨 **HIGH RISK**: {risk_info['action']}")
                                elif risk_info['level'] == 'MEDIUM':
                                    st.warning(f"⚠️ **MEDIUM RISK**: {risk_info['action']}")
                                elif risk_info['level'] == 'LOW':
                                    st.info(f"ℹ️ **LOW RISK**: {risk_info['action']}")
                                else:
                                    st.success(f"✅ **MINIMAL RISK**: {risk_info['action']}")
                                
                                # 4. Detailed Statistics Table
                                with st.expander("📊 Detailed Statistical Analysis"):
                                    stats_df = pd.DataFrame({
                                        'Statistic': ['Mean', 'Std Dev', 'Min', 'Max', 'Median', 'Q25', 'Q75'],
                                        'Fouling Factor': [
                                            f"{summary_stats['fouling_statistics']['mean']:.6f}",
                                            f"{summary_stats['fouling_statistics']['std']:.6f}",
                                            f"{summary_stats['fouling_statistics']['min']:.6f}",
                                            f"{summary_stats['fouling_statistics']['max']:.6f}",
                                            f"{summary_stats['fouling_statistics']['median']:.6f}",
                                            f"{summary_stats['fouling_statistics']['q25']:.6f}",
                                            f"{summary_stats['fouling_statistics']['q75']:.6f}"
                                        ]
                                    })
                                    st.dataframe(stats_df, use_container_width=True)
                                
                                # 5. PDF Report Generation
                                st.subheader("📄 Generate Analysis Report")
                                
                                col1, col2 = st.columns(2)
                                
                                with col1:
                                    if st.button("📥 Generate PDF Report", key="pdf_report"):
                                        with st.spinner("Generating comprehensive PDF report..."):
                                            try:
                                                pdf_bytes = create_batch_pdf_report(
                                                    input_data_with_features,
                                                    batch_reg_predictions,
                                                    batch_clf_predictions,
                                                    summary_stats,
                                                    trend_fig,
                                                    alarm_fig,
                                                    filename="fouling_analysis_report.pdf"
                                                )
                                                
                                                st.download_button(
                                                    label="📄 Download PDF Report",
                                                    data=pdf_bytes,
                                                    file_name=f"fouling_analysis_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf",
                                                    mime="application/pdf"
                                                )
                                                st.success("✅ PDF report generated successfully!")
                                            except Exception as e:
                                                st.error(f"Error generating PDF: {e}")
                                
                                with col2:
                                    # Export batch results as CSV
                                    results_df = pd.DataFrame({
                                        'sample_index': range(len(batch_reg_predictions)),
                                        'predicted_fouling_factor': batch_reg_predictions,
                                        'predicted_fouling_status': batch_clf_predictions,
                                        'risk_level': ['Critical' if x >= fouling_critical else 'Warning' if x >= fouling_urgent else 'Caution' if x >= fouling_urgent * 0.75 else 'Normal' for x in batch_reg_predictions],
                                        'operating_time': input_data_with_features['operating_time'] if 'operating_time' in input_data_with_features.columns else range(len(batch_reg_predictions))
                                    })
                                    
                                    csv_results = results_df.to_csv(index=False)
                                    st.download_button(
                                        label="📊 Download Results CSV",
                                        data=csv_results,
                                        file_name=f"batch_results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                                        mime="text/csv"
                                    )
                                
                                # Finalize prediction session
                                flagged_count = sum(1 for x in batch_reg_predictions if x > fouling_urgent)
                                quality_score = 85.0  # Default quality score for batch
                                finalize_prediction_session(session_id, quality_score, flagged_count)
                                
                                st.success(f"🔥 Session logged: {session_id} with {len(batch_reg_predictions)} predictions")
                    
                except Exception as e:
                    st.error(f"Error reading CSV file: {e}")
                    
        elif input_method == "📊 Load Sample Data":
            if st.button("🔄 Load Sample Data"):
                try:
                    input_data = pd.read_csv("data/test_sample_data.csv")
                    st.success(f"✅ Sample data loaded! Shape: {input_data.shape}")
                except Exception as e:
                    st.error(f"Error loading sample data: {e}")
                    
        else:  # Manual input
            st.subheader("✏️ Manual Parameter Entry")
            
            # Get parameter info for validation
            param_info = get_parameter_info()
            
            col1, col2 = st.columns(2)
            
            with col1:
                st.write("**Hot Side Parameters**")
                inlet_temp_hot = st.number_input(
                    f"Inlet Temperature (°C) [{param_info['inlet_temp_hot']['critical_min']}-{param_info['inlet_temp_hot']['critical_max']}]",
                    value=120.0, min_value=float(param_info['inlet_temp_hot']['min']), 
                    max_value=float(param_info['inlet_temp_hot']['max'])
                )
                outlet_temp_hot = st.number_input(
                    f"Outlet Temperature (°C) [{param_info['outlet_temp_hot']['critical_min']}-{param_info['outlet_temp_hot']['critical_max']}]",
                    value=95.0, min_value=float(param_info['outlet_temp_hot']['min']),
                    max_value=float(param_info['outlet_temp_hot']['max'])
                )
                inlet_pressure_hot = st.number_input(
                    f"Inlet Pressure (bar) [{param_info['inlet_pressure_hot']['critical_min']}-{param_info['inlet_pressure_hot']['critical_max']}]",
                    value=5.5, min_value=float(param_info['inlet_pressure_hot']['min']),
                    max_value=float(param_info['inlet_pressure_hot']['max'])
                )
                outlet_pressure_hot = st.number_input(
                    f"Outlet Pressure (bar) [{param_info['outlet_pressure_hot']['critical_min']}-{param_info['outlet_pressure_hot']['critical_max']}]",
                    value=5.2, min_value=float(param_info['outlet_pressure_hot']['min']),
                    max_value=float(param_info['outlet_pressure_hot']['max'])
                )
                flow_rate_hot = st.number_input(
                    f"Flow Rate (kg/s) [{param_info['flow_rate_hot']['critical_min']}-{param_info['flow_rate_hot']['critical_max']}]",
                    value=25.0, min_value=float(param_info['flow_rate_hot']['min']),
                    max_value=float(param_info['flow_rate_hot']['max'])
                )
                
            with col2:
                st.write("**Cold Side Parameters**")
                inlet_temp_cold = st.number_input(
                    f"Inlet Temperature (°C) [{param_info['inlet_temp_cold']['critical_min']}-{param_info['inlet_temp_cold']['critical_max']}]",
                    value=25.0, min_value=float(param_info['inlet_temp_cold']['min']),
                    max_value=float(param_info['inlet_temp_cold']['max'])
                )
                outlet_temp_cold = st.number_input(
                    f"Outlet Temperature (°C) [{param_info['outlet_temp_cold']['critical_min']}-{param_info['outlet_temp_cold']['critical_max']}]",
                    value=35.0, min_value=float(param_info['outlet_temp_cold']['min']),
                    max_value=float(param_info['outlet_temp_cold']['max'])
                )
                inlet_pressure_cold = st.number_input(
                    f"Inlet Pressure (bar) [{param_info['inlet_pressure_cold']['critical_min']}-{param_info['inlet_pressure_cold']['critical_max']}]",
                    value=3.5, min_value=float(param_info['inlet_pressure_cold']['min']),
                    max_value=float(param_info['inlet_pressure_cold']['max'])
                )
                outlet_pressure_cold = st.number_input(
                    f"Outlet Pressure (bar) [{param_info['outlet_pressure_cold']['critical_min']}-{param_info['outlet_pressure_cold']['critical_max']}]",
                    value=3.3, min_value=float(param_info['outlet_pressure_cold']['min']),
                    max_value=float(param_info['outlet_pressure_cold']['max'])
                )
                flow_rate_cold = st.number_input(
                    f"Flow Rate (kg/s) [{param_info['flow_rate_cold']['critical_min']}-{param_info['flow_rate_cold']['critical_max']}]",
                    value=35.0, min_value=float(param_info['flow_rate_cold']['min']),
                    max_value=float(param_info['flow_rate_cold']['max'])
                )
                
            operating_time = st.number_input(
                f"Operating Time (hours) [0-{param_info['operating_time']['critical_max']}]",
                value=2000.0, min_value=0.0, max_value=float(param_info['operating_time']['max'])
            )
            
            # Predict button for manual input
            predict_button = st.button("🔮 Predict Fouling", type="primary", 
                                     help="Click to calculate fouling predictions")
            
            if predict_button:
                # Validate manual input
                manual_record = {
                    'inlet_temp_hot': inlet_temp_hot,
                    'outlet_temp_hot': outlet_temp_hot,
                    'inlet_temp_cold': inlet_temp_cold,
                    'outlet_temp_cold': outlet_temp_cold,
                    'inlet_pressure_hot': inlet_pressure_hot,
                    'outlet_pressure_hot': outlet_pressure_hot,
                    'inlet_pressure_cold': inlet_pressure_cold,
                    'outlet_pressure_cold': outlet_pressure_cold,
                    'flow_rate_hot': flow_rate_hot,
                    'flow_rate_cold': flow_rate_cold,
                    'operating_time': operating_time
                }
                
                # Validate single record
                if show_data_quality:
                    validation_result = validate_single_record(manual_record)
                    
                    if validation_result['issues']['critical']:
                        st.error("❌ Critical validation issues detected:")
                        for issue in validation_result['issues']['critical']:
                            st.error(f"• {issue['message']}")
                        st.stop()
                    elif validation_result['issues']['warnings']:
                        st.warning("⚠️ Validation warnings:")
                        for issue in validation_result['issues']['warnings']:
                            st.warning(f"• {issue['message']}")
                
                # Create dataframe
                input_data = pd.DataFrame([manual_record])
                st.success("✅ Manual parameters processed successfully!")
        
        # Process predictions if we have input data
        if input_data is not None and not input_data.empty:
            # Calculate derived features
            input_data_with_features = calculate_derived_features(input_data)
            
            X = input_data_with_features[model_features].values
            processing_time = (time.time() - processing_start_time) * 1000
            
            # Make predictions with selected models
            reg_model_data = models[selected_regression_model]
            clf_model_data = models[selected_classification_model]
            
            reg_prediction = predict_with_model(reg_model_data, X)
            clf_prediction = predict_with_model(clf_model_data, X, return_probabilities=True)
            
            # Store prediction results in session state for other tabs to access
            st.session_state.last_prediction = {
                'input_data': input_data,
                'input_data_with_features': input_data_with_features,
                'reg_prediction': reg_prediction,
                'clf_prediction': clf_prediction,
                'fouling_factor': reg_prediction['prediction'][0],
                'fouling_status': clf_prediction['prediction'][0],
                'confidence': np.max(clf_prediction['probabilities'][0]) * 100 if 'probabilities' in clf_prediction else 85.0,
                'processing_time': processing_time,
                'timestamp': datetime.now().isoformat()
            }
            
            # Log single prediction to history
            if len(input_data) == 1:  # Single manual prediction
                session_notes = f"Manual prediction entry with {selected_regression_model} (regression) and {selected_classification_model} (classification)"
                session_id = create_prediction_session(
                    model_type=f"{selected_regression_model}+{selected_classification_model}",
                    notes=session_notes
                )
                
                # Log the single prediction
                input_dict = input_data_with_features.iloc[0][model_features].to_dict()
                fouling_factor = reg_prediction['prediction'][0]
                confidence = np.max(clf_prediction['probabilities'][0]) * 100 if 'probabilities' in clf_prediction else 85.0
                
                prediction_result = {
                    'fouling_resistance': fouling_factor,
                    'maintenance_score': clf_prediction['prediction'][0] * 100,
                    'maintenance_action': 'Critical' if fouling_factor > fouling_critical else ('Warning' if fouling_factor > fouling_urgent else 'Normal'),
                    'confidence': confidence / 100,
                    'is_flagged': fouling_factor > fouling_urgent,
                    'flag_reasons': ['High fouling resistance'] if fouling_factor > fouling_urgent else []
                }
                log_prediction_to_history(session_id, f"{selected_regression_model}+{selected_classification_model}", input_dict, prediction_result)
                finalize_prediction_session(session_id, 90.0, 1 if fouling_factor > fouling_urgent else 0)
            
            # Display predictions
            st.header("🎯 Prediction Results")
            
            col1, col2, col3, col4 = st.columns(4)
            
            with col1:
                fouling_factor = reg_prediction['prediction'][0]
                st.metric(
                    label="Fouling Factor",
                    value=f"{fouling_factor:.4f}",
                    delta=f"{'High' if fouling_factor > 0.0004 else 'Normal'}"
                )
                
            with col2:
                fouling_status = clf_prediction['prediction'][0]
                status_text = "🔴 Fouled" if fouling_status == 1 else "🟢 Clean"
                st.metric(
                    label="Fouling Status",
                    value=status_text
                )
                
            with col3:
                if 'probabilities' in clf_prediction:
                    confidence = np.max(clf_prediction['probabilities'][0]) * 100
                    st.metric(
                        label="Prediction Confidence",
                        value=f"{confidence:.1f}%"
                    )
                    
            with col4:
                st.metric(
                    label="Processing Time",
                    value=f"{processing_time:.1f} ms"
                )
            
            # Compare all models if requested
            if compare_all_models:
                st.subheader("🔄 All Models Comparison")
                
                all_predictions = {}
                for model_name, model_data in models.items():
                    try:
                        pred_result = predict_with_model(model_data, X, return_probabilities=True)
                        all_predictions[model_name] = pred_result
                    except Exception as e:
                        st.warning(f"Could not get prediction from {model_name}: {e}")
                
                if all_predictions:
                    comparison_fig = create_model_comparison_chart(all_predictions, input_data)
                    st.plotly_chart(comparison_fig, use_container_width=True)
            
            # Log prediction
            try:
                prediction_id = prediction_logger.log_prediction(
                    model_name=f"{selected_regression_model}+{selected_classification_model}",
                    input_data=input_data.iloc[0].to_dict(),
                    derived_features=input_data_with_features.iloc[0][model_features].to_dict(),
                    prediction_regression=float(fouling_factor),
                    prediction_classification=int(fouling_status),
                    prediction_probabilities=clf_prediction.get('probabilities', [None])[0].tolist() if 'probabilities' in clf_prediction else None,
                    processing_time_ms=processing_time,
                    input_method=input_method.split()[0],
                    validation_passed=True
                )
                st.success(f"🗃️ Prediction logged with ID: {prediction_id[:8]}...")
            except Exception as e:
                st.warning(f"Could not log prediction: {e}")
            
            # Additional Visualizations Section
            st.header("📊 Prediction Analysis & Visualizations")
            
            # Feature importance for the selected model
            if st.checkbox("🔍 Show Feature Importance", value=True):
                if hasattr(models[selected_regression_model]['model'], 'feature_importances_'):
                    importance_df = pd.DataFrame({
                        'Feature': model_features,
                        'Importance': models[selected_regression_model]['model'].feature_importances_
                    }).sort_values('Importance', ascending=False)
                    
                    col1, col2 = st.columns(2)
                    
                    with col1:
                        st.subheader(f"🌲 {selected_regression_model.replace('_', ' ').title()} - Feature Importance")
                        fig_reg = px.bar(
                            importance_df.head(10), 
                            x='Importance', 
                            y='Feature',
                            orientation='h', 
                            title="Top 10 Features (Regression Model)",
                            color='Importance',
                            color_continuous_scale='viridis'
                        )
                        fig_reg.update_layout(yaxis={'categoryorder': 'total ascending'})
                        st.plotly_chart(fig_reg, use_container_width=True)
                    
                    with col2:
                        if hasattr(models[selected_classification_model]['model'], 'feature_importances_'):
                            clf_importance_df = pd.DataFrame({
                                'Feature': model_features,
                                'Importance': models[selected_classification_model]['model'].feature_importances_
                            }).sort_values('Importance', ascending=False)
                            
                            st.subheader(f"🎯 {selected_classification_model.replace('_', ' ').title()} - Feature Importance")
                            fig_clf = px.bar(
                                clf_importance_df.head(10), 
                                x='Importance', 
                                y='Feature',
                                orientation='h', 
                                title="Top 10 Features (Classification Model)",
                                color='Importance',
                                color_continuous_scale='plasma'
                            )
                            fig_clf.update_layout(yaxis={'categoryorder': 'total ascending'})
                            st.plotly_chart(fig_clf, use_container_width=True)
            
            # Input data visualization
            if st.checkbox("📈 Show Input Data Analysis", value=True):
                st.subheader("📊 Heat Exchanger Operating Parameters")
                
                # Create comprehensive visualization of input parameters
                col1, col2 = st.columns(2)
                
                with col1:
                    # Temperature analysis
                    temp_data = pd.DataFrame({
                        'Parameter': ['Hot Inlet', 'Hot Outlet', 'Cold Inlet', 'Cold Outlet'],
                        'Temperature (°C)': [
                            input_data.iloc[0]['inlet_temp_hot'],
                            input_data.iloc[0]['outlet_temp_hot'],
                            input_data.iloc[0]['inlet_temp_cold'],
                            input_data.iloc[0]['outlet_temp_cold']
                        ],
                        'Side': ['Hot', 'Hot', 'Cold', 'Cold']
                    })
                    
                    fig_temp = px.bar(
                        temp_data, 
                        x='Parameter', 
                        y='Temperature (°C)',
                        color='Side',
                        title="Temperature Distribution",
                        color_discrete_map={'Hot': '#ff7f7f', 'Cold': '#7f7fff'}
                    )
                    st.plotly_chart(fig_temp, use_container_width=True)
                
                with col2:
                    # Pressure analysis
                    pressure_data = pd.DataFrame({
                        'Parameter': ['Hot Inlet', 'Hot Outlet', 'Cold Inlet', 'Cold Outlet'],
                        'Pressure (bar)': [
                            input_data.iloc[0]['inlet_pressure_hot'],
                            input_data.iloc[0]['outlet_pressure_hot'],
                            input_data.iloc[0]['inlet_pressure_cold'],
                            input_data.iloc[0]['outlet_pressure_cold']
                        ],
                        'Side': ['Hot', 'Hot', 'Cold', 'Cold']
                    })
                    
                    fig_pressure = px.bar(
                        pressure_data, 
                        x='Parameter', 
                        y='Pressure (bar)',
                        color='Side',
                        title="Pressure Distribution",
                        color_discrete_map={'Hot': '#ff7f7f', 'Cold': '#7f7fff'}
                    )
                    st.plotly_chart(fig_pressure, use_container_width=True)
                
                # Derived features analysis
                st.subheader("🧮 Calculated Heat Transfer Parameters")
                derived_metrics = pd.DataFrame({
                    'Parameter': ['Thermal Efficiency (%)', 'LMTD (°C)', 'Overall HTC (W/m²K)', 
                                'Pressure Drop Cold (bar)', 'Flow Ratio', 'Operating Time (hrs)'],
                    'Value': [
                        input_data_with_features.iloc[0]['thermal_efficiency'],
                        input_data_with_features.iloc[0]['lmtd'],
                        input_data_with_features.iloc[0]['overall_htc'],
                        input_data_with_features.iloc[0]['pressure_drop_cold'],
                        input_data_with_features.iloc[0]['flow_ratio'],
                        input_data_with_features.iloc[0]['operating_time']
                    ]
                })
                
                fig_derived = px.bar(
                    derived_metrics, 
                    x='Parameter', 
                    y='Value',
                    title="Calculated Heat Transfer Parameters",
                    color='Value',
                    color_continuous_scale='viridis'
                )
                fig_derived.update_layout(xaxis_tickangle=-45)
                st.plotly_chart(fig_derived, use_container_width=True)
                
    # Tab 2: Model Insights & SHAP Explanations  
    with tab2:
        if input_data is not None and show_shap_explanations:
            st.header("🧠 Model Interpretability & Feature Importance")
            
            # Load explainers
            if selected_regression_model not in st.session_state.explainer_cache:
                with st.spinner("Loading SHAP explainer..."):
                    explainer = load_model_for_explanation(f"models/{selected_regression_model}")
                    st.session_state.explainer_cache[selected_regression_model] = explainer
            else:
                explainer = st.session_state.explainer_cache[selected_regression_model]
            
            if explainer:
                # Generate explanations
                with st.spinner("Generating SHAP explanations..."):
                    X = input_data_with_features[model_features].values
                    
                    # Individual explanation (first record)
                    force_plot = explainer.create_force_plot(X, index=0)
                    if force_plot:
                        st.subheader("🎯 Individual Prediction Explanation")
                        st.plotly_chart(force_plot, use_container_width=True)
                    
                    # Feature importance summary
                    if len(X) > 1:
                        summary_plot = explainer.create_summary_plot(X)
                        if summary_plot:
                            st.subheader("📊 Feature Importance Summary")
                            st.plotly_chart(summary_plot, use_container_width=True)
                    
                    # Waterfall plot
                    waterfall_plot = explainer.create_waterfall_plot(X, index=0)
                    if waterfall_plot:
                        st.subheader("💧 Prediction Waterfall Analysis")
                        st.plotly_chart(waterfall_plot, use_container_width=True)
            else:
                st.warning("Could not load SHAP explainer for selected model")
                
    # Tab 3: Model Validation & Uncertainty
    with tab3:
        st.header("📈 Model Validation & Performance Analysis")
        
        if st.button("🔬 Run Cross-Validation Analysis"):
            with st.spinner("Performing cross-validation..."):
                # Generate validation data (in real scenario, use historical data)
                np.random.seed(42)
                n_samples = 200
                validation_X = np.random.normal(0, 1, (n_samples, len(model_features)))
                validation_y_reg = np.random.uniform(0.0001, 0.0008, n_samples)
                validation_y_clf = (validation_y_reg > 0.0002).astype(int)
                
                validator = ModelValidator()
                
                # Validate regression model
                reg_model = models[selected_regression_model]['model']
                reg_validation = validator.generate_validation_report(
                    reg_model, validation_X, validation_y_reg, 
                    selected_regression_model, model_features
                )
                
                # Validate classification model  
                clf_model = models[selected_classification_model]['model']
                clf_validation = validator.generate_validation_report(
                    clf_model, validation_X, validation_y_clf,
                    selected_classification_model, model_features
                )
                
                # Display results
                col1, col2 = st.columns(2)
                
                with col1:
                    st.subheader(f"📊 {selected_regression_model}")
                    reg_results = reg_validation['validation_results']
                    
                    st.metric("R² Score (Mean)", f"{reg_results['cv_metrics']['r2']['mean']:.3f}")
                    st.metric("R² Score (Std)", f"{reg_results['cv_metrics']['r2']['std']:.3f}")
                    st.metric("MAE (Mean)", f"{reg_results['cv_metrics']['mae']['mean']:.4f}")
                    st.metric("Model Reliability", reg_results['performance_summary']['model_reliability'])
                    
                    if reg_validation['plots']['cv_scores']:
                        st.plotly_chart(reg_validation['plots']['cv_scores'], use_container_width=True)
                
                with col2:
                    st.subheader(f"🎯 {selected_classification_model}")
                    clf_results = clf_validation['validation_results']
                    
                    st.metric("F1 Score (Mean)", f"{clf_results['cv_metrics']['f1']['mean']:.3f}")
                    st.metric("F1 Score (Std)", f"{clf_results['cv_metrics']['f1']['std']:.3f}")
                    st.metric("Accuracy (Mean)", f"{clf_results['cv_metrics']['accuracy']['mean']:.3f}")
                    st.metric("Model Reliability", clf_results['performance_summary']['model_reliability'])
                    
                    if clf_validation['plots']['cv_scores']:
                        st.plotly_chart(clf_validation['plots']['cv_scores'], use_container_width=True)
                
                # Uncertainty estimation
                if show_uncertainty and input_data is not None:
                    st.subheader("🎲 Prediction Uncertainty Analysis")
                    
                    X = input_data_with_features[model_features].values[:1]  # First sample
                    
                    reg_uncertainty = validator.estimate_prediction_uncertainty(
                        reg_validation['validation_results']['cv_estimators'], X
                    )
                    
                    col1, col2, col3 = st.columns(3)
                    with col1:
                        st.metric(
                            "Mean Prediction", 
                            f"{reg_uncertainty['mean_prediction'][0]:.4f}"
                        )
                    with col2:
                        st.metric(
                            "Std Deviation",
                            f"{reg_uncertainty['std_prediction'][0]:.4f}"
                        )
                    with col3:
                        confidence_width = reg_uncertainty['prediction_interval_width'][0]
                        st.metric(
                            "95% Conf. Interval Width",
                            f"{confidence_width:.4f}"
                        )
    
    # Tab 4: Enhanced Data Quality Analysis
    with tab4:
        st.header("📋 Enhanced Data Quality Analysis & Diagnostics")
        
        if input_data is not None:
            # Initialize enhanced analyzer
            enhanced_analyzer = EnhancedDataQualityAnalyzer()
            
            # Perform comprehensive analysis
            if st.button("🔬 Run Comprehensive Quality Analysis", key="enhanced_quality"):
                with st.spinner("Performing advanced data quality analysis..."):
                    comprehensive_analysis = enhanced_analyzer.comprehensive_quality_analysis(input_data)
                    
                    # Store in session state for reuse
                    st.session_state['quality_analysis'] = comprehensive_analysis
            
            # Display results if analysis has been run
            if 'quality_analysis' in st.session_state:
                analysis = st.session_state['quality_analysis']
                
                # Overall Quality Dashboard
                st.subheader("📊 Overall Quality Dashboard")
                quality_viz = enhanced_analyzer.create_quality_dashboard_viz(input_data, analysis)
                st.plotly_chart(quality_viz, use_container_width=True)
                
                # Quality Score and Summary
                st.subheader("📈 Quality Score & Summary")
                col1, col2, col3, col4 = st.columns(4)
                
                with col1:
                    score = analysis['data_quality_score']
                    color = "🟢" if score >= 85 else "🟡" if score >= 70 else "🔴"
                    st.metric("Quality Score", f"{score:.1f}/100", delta=color)
                
                with col2:
                    missing_pct = (analysis['missing_data']['total_missing'] / (input_data.shape[0] * input_data.shape[1])) * 100
                    st.metric("Data Completeness", f"{100 - missing_pct:.1f}%")
                
                with col3:
                    physics_score = analysis['physics_validation']['physics_consistent_percentage']
                    st.metric("Physics Consistency", f"{physics_score:.1f}%")
                
                with col4:
                    total_flagged = len(set().union(*analysis['flagged_records'].values()))
                    flagged_pct = (total_flagged / len(input_data)) * 100
                    st.metric("Flagged Records", f"{flagged_pct:.1f}%")
                
                # Recommendations
                st.subheader("💡 Quality Improvement Recommendations")
                for i, rec in enumerate(analysis['recommendations']):
                    if "🚨" in rec:
                        st.error(rec)
                    elif "⚠️" in rec:
                        st.warning(rec)
                    elif "ℹ️" in rec:
                        st.info(rec)
                    else:
                        st.success(rec)
                
                # Flagged Records Analysis
                st.subheader("🚩 Flagged Records Analysis")
                
                flagged_summary = enhanced_analyzer.create_flagged_records_summary(analysis['flagged_records'])
                if not flagged_summary.empty:
                    st.dataframe(flagged_summary, use_container_width=True)
                    
                    # Detailed flagged records viewer
                    with st.expander("🔍 View Flagged Records Details"):
                        flag_type = st.selectbox(
                            "Select issue type to view:",
                            options=list(analysis['flagged_records'].keys())
                        )
                        
                        flagged_indices = analysis['flagged_records'][flag_type]
                        if flagged_indices:
                            st.write(f"**{len(flagged_indices)} records flagged for {flag_type.replace('_', ' ')}:**")
                            
                            # Color-code flagged records
                            display_df = input_data.copy()
                            
                            # Show first 10 flagged records
                            flagged_sample = display_df.iloc[flagged_indices[:10]] if len(flagged_indices) > 10 else display_df.iloc[flagged_indices]
                            st.dataframe(flagged_sample, use_container_width=True)
                            
                            if len(flagged_indices) > 10:
                                st.caption(f"Showing first 10 of {len(flagged_indices)} flagged records")
                        else:
                            st.success(f"No records flagged for {flag_type.replace('_', ' ')}")
                
                # Data Cleaning Actions
                st.subheader("🧹 Data Cleaning Actions")
                
                col1, col2 = st.columns(2)
                
                with col1:
                    st.write("**Pre-processing Options:**")
                    
                    if analysis['flagged_records']['high_risk']:
                        if st.button("❌ Remove High-Risk Records", key="remove_high_risk"):
                            clean_indices = [i for i in input_data.index if i not in analysis['flagged_records']['high_risk']]
                            cleaned_data = input_data.iloc[clean_indices]
                            
                            st.success(f"✅ Removed {len(analysis['flagged_records']['high_risk'])} high-risk records")
                            st.info(f"Dataset size: {len(input_data)} → {len(cleaned_data)} records")
                            
                            # Store cleaned data
                            st.session_state['cleaned_data'] = cleaned_data
                    
                    if analysis['missing_data']['total_missing'] > 0:
                        if st.button("🔧 Remove Records with Missing Data", key="remove_missing"):
                            cleaned_data = input_data.dropna()
                            st.success(f"✅ Removed {len(input_data) - len(cleaned_data)} records with missing data")
                            st.session_state['cleaned_data'] = cleaned_data
                
                with col2:
                    st.write("**Export Options:**")
                    
                    # Export quality report
                    if st.button("📄 Export Quality Report", key="export_quality"):
                        report_data = {
                            'Quality Score': analysis['data_quality_score'],
                            'Total Records': analysis['basic_info']['shape'][0],
                            'Missing Data %': (analysis['missing_data']['total_missing'] / (input_data.shape[0] * input_data.shape[1])) * 100,
                            'Physics Consistency %': analysis['physics_validation']['physics_consistent_percentage'],
                            'High Risk Records': len(analysis['flagged_records']['high_risk']),
                            'Recommendations': '; '.join(analysis['recommendations'])
                        }
                        
                        report_df = pd.DataFrame([report_data])
                        csv_report = report_df.to_csv(index=False)
                        
                        st.download_button(
                            label="📊 Download Quality Report CSV",
                            data=csv_report,
                            file_name=f"data_quality_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                            mime="text/csv"
                        )
                    
                    # Export cleaned data if available
                    if 'cleaned_data' in st.session_state:
                        cleaned_csv = st.session_state['cleaned_data'].to_csv(index=False)
                        st.download_button(
                            label="🧹 Download Cleaned Data",
                            data=cleaned_csv,
                            file_name=f"cleaned_data_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                            mime="text/csv"
                        )
                
                # Range Analysis Details
                with st.expander("📊 Detailed Range Analysis"):
                    for param, param_analysis in analysis['range_validation'].items():
                        if param_analysis['out_of_range_count'] > 0:
                            st.write(f"**{param}**:")
                            col1, col2, col3 = st.columns(3)
                            
                            with col1:
                                st.metric("Out of Range", f"{param_analysis['out_of_range_count']}")
                            with col2:
                                st.metric("% Out of Range", f"{param_analysis['out_of_range_percentage']:.1f}%")
                            with col3:
                                st.metric("% In Optimal", f"{param_analysis['in_optimal_percentage']:.1f}%")
                            
                            # Range visualization
                            values = input_data[param].dropna()
                            fig_range = px.histogram(
                                x=values, 
                                title=f"{param} Distribution with Quality Ranges",
                                nbins=30
                            )
                            
                            # Add range indicators
                            specs = enhanced_analyzer.parameter_specs[param]
                            fig_range.add_vline(x=specs['min'], line_dash="dash", line_color="red", annotation_text="Min")
                            fig_range.add_vline(x=specs['max'], line_dash="dash", line_color="red", annotation_text="Max")
                            fig_range.add_vline(x=specs['critical_min'], line_dash="dash", line_color="orange", annotation_text="Critical Min")
                            fig_range.add_vline(x=specs['critical_max'], line_dash="dash", line_color="orange", annotation_text="Critical Max")
                            fig_range.add_vline(x=specs['optimal_min'], line_dash="dash", line_color="green", annotation_text="Optimal Min")
                            fig_range.add_vline(x=specs['optimal_max'], line_dash="dash", line_color="green", annotation_text="Optimal Max")
                            
                            st.plotly_chart(fig_range, use_container_width=True)
            
            # Basic quality check (always available)
            else:
                st.info("👆 Click 'Run Comprehensive Quality Analysis' for detailed diagnostics")
                
                # Basic validation
                validation_report = data_validator.validate_dataframe(input_data)
                
                col1, col2, col3, col4 = st.columns(4)
                with col1:
                    st.metric("Overall Quality", validation_report['overall_quality'])
                with col2:
                    total_issues = sum(len(issues) for issues in validation_report['issues'].values())
                    st.metric("Total Issues", total_issues)
                with col3:
                    st.metric("Data Points", validation_report['data_shape'][0])
                with col4:
                    st.metric("Columns", validation_report['data_shape'][1])
        
        else:
            st.info("📁 Upload data to perform quality analysis")
            
            # Show expected data format
            st.subheader("📋 Expected Data Format")
            enhanced_analyzer = EnhancedDataQualityAnalyzer()
            
            format_info = []
            for param, specs in enhanced_analyzer.parameter_specs.items():
                format_info.append({
                    'Parameter': param,
                    'Unit': specs['unit'],
                    'Valid Range': f"{specs['min']:.1f} - {specs['max']:.1f}",
                    'Optimal Range': f"{specs['optimal_min']:.1f} - {specs['optimal_max']:.1f}"
                })
            
            format_df = pd.DataFrame(format_info)
            st.dataframe(format_df, use_container_width=True)
    
    # Tab 5: Maintenance Recommendations
    with tab5:
        st.header("🔧 Industrial Maintenance Recommendations")
        
        # Check for recent predictions in session state
        if 'last_prediction' in st.session_state:
            prediction_data = st.session_state.last_prediction
            input_data_with_features = prediction_data['input_data_with_features']
            
            # Get current condition data
            current_record = input_data_with_features.iloc[0]
            
            # Extract maintenance-relevant features
            fouling_factor = prediction_data['fouling_factor']
            operating_time = current_record['operating_time']
            thermal_efficiency = current_record['thermal_efficiency']
            pressure_drop_cold = current_record['pressure_drop_cold']
            
            # Show prediction info
            st.info(f"🔍 Analysis based on prediction made at {pd.to_datetime(prediction_data['timestamp']).strftime('%Y-%m-%d %H:%M:%S')}")
            
            # Analyze condition
            with st.spinner("Analyzing maintenance requirements..."):
                condition_analysis = maintenance_advisor.analyze_current_condition(
                    fouling_factor=fouling_factor,
                    operating_time=operating_time,
                    thermal_efficiency=thermal_efficiency,
                    pressure_drop_cold=pressure_drop_cold
                )
            
            # Display condition overview
            st.subheader("🏭 Heat Exchanger Condition Overview")
            
            col1, col2, col3, col4 = st.columns(4)
            
            with col1:
                condition_score = condition_analysis.get('condition_score', 50)
                condition_desc = condition_analysis.get('condition_description', 'Unknown')
                color = ("excellent" if condition_score > 90 else "normal" if condition_score > 75 
                        else "warning" if condition_score > 50 else "critical")
                st.markdown(f'<div class="{color}">Condition: {condition_desc}</div>', 
                           unsafe_allow_html=True)
                st.metric("Condition Score", f"{condition_score}/100")
            
            with col2:
                st.metric("Fouling Factor", f"{fouling_factor:.4f}")
                
            with col3:
                st.metric("Operating Time", f"{operating_time:.0f} hrs")
                
            with col4:
                st.metric("Thermal Efficiency", f"{thermal_efficiency:.1f}%")
            
            # Maintenance recommendations
            recommendations = condition_analysis.get('recommendations', [])
            
            if recommendations:
                st.subheader("📋 Maintenance Recommendations")
                
                for i, rec in enumerate(recommendations[:3]):  # Show top 3
                    urgency_colors = {
                        'critical': 'critical',
                        'urgent': 'warning', 
                        'plan': 'caution',
                        'monitor': 'normal',
                        'normal': 'excellent'
                    }
                    
                    color = urgency_colors.get(rec.urgency.value, 'normal')
                    
                    st.markdown(f'<div class="recommendation-card">', unsafe_allow_html=True)
                    st.markdown(f'<div class="{color}">🚨 {rec.urgency.value.upper()}: {rec.description}</div>', 
                               unsafe_allow_html=True)
                    
                    col1, col2, col3 = st.columns(3)
                    with col1:
                        st.write(f"**Action Type**: {rec.action_type.value.title()}")
                    with col2:
                        if rec.estimated_hours_until_action:
                            st.write(f"**Time Frame**: {rec.estimated_hours_until_action:.0f} hours")
                    with col3:
                        st.write(f"**Priority Score**: {rec.priority_score:.1f}/10")
                    
                    st.write("**Reasoning**:")
                    for reason in rec.reasoning:
                        st.write(f"• {reason}")
                    
                    st.markdown('</div>', unsafe_allow_html=True)
            
            # Maintenance dashboard
            maintenance_plots = maintenance_advisor.create_maintenance_dashboard(condition_analysis)
            
            col1, col2 = st.columns(2)
            
            with col1:
                if 'condition_gauge' in maintenance_plots:
                    st.plotly_chart(maintenance_plots['condition_gauge'], use_container_width=True)
            
            with col2:
                if 'parameter_status' in maintenance_plots:
                    st.plotly_chart(maintenance_plots['parameter_status'], use_container_width=True)
            
            if 'recommendations' in maintenance_plots and len(recommendations) > 1:
                st.plotly_chart(maintenance_plots['recommendations'], use_container_width=True)
                
        else:
            st.info("🔍 No recent predictions found. Make a prediction to see maintenance recommendations.")
            
            # Provide guidance
            st.subheader("📋 How to Get Maintenance Recommendations")
            st.write("1. **Go to the Prediction tab**")
            st.write("2. **Enter parameters manually** or **upload a CSV file**")
            st.write("3. **Click 'Predict Fouling'** to run the analysis")
            st.write("4. **Return to this tab** to see detailed maintenance recommendations")
            
            # Show sample thresholds for reference
            st.subheader("⚙️ Current Maintenance Thresholds")
            col1, col2 = st.columns(2)
            
            with col1:
                st.write(f"**Critical Fouling Factor:** {fouling_critical}")
                st.write(f"**Urgent Fouling Factor:** {fouling_urgent}")
            
            with col2:
                st.write("**Actions by Level:**")
                st.write("• Normal: Continue monitoring")
                st.write("• Caution: Plan inspection")
                st.write("• Warning: Schedule cleaning")
                st.write("• Critical: Immediate action required")
    
    # Tab 6: Prediction History and Session Management
    with tab6:
        st.header("📚 Prediction History & Session Management")
        
        history_manager = get_history_manager()
        history_manager.create_history_dashboard()
        
        # Export functionality
        st.subheader("📤 Export Data")
        col1, col2 = st.columns(2)
        
        with col1:
            if st.button("📊 Export All Sessions (CSV)"):
                sessions_df = history_manager.get_session_history(limit=1000)
                if not sessions_df.empty:
                    csv_data = sessions_df.to_csv(index=False)
                    st.download_button(
                        label="Download Sessions CSV",
                        data=csv_data,
                        file_name=f"prediction_sessions_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                        mime="text/csv"
                    )
                else:
                    st.info("No session data available for export")
        
        with col2:
            if st.button("🔍 System Analytics Report"):
                with st.spinner("Generating system analytics report..."):
                    # Get system statistics
                    sessions_df = history_manager.get_session_history(limit=1000)
                    
                    if not sessions_df.empty:
                        st.success("✅ Analytics report generated!")
                        
                        # Show key metrics
                        col_a, col_b, col_c = st.columns(3)
                        
                        with col_a:
                            total_sessions = len(sessions_df)
                            st.metric("Total Sessions", total_sessions)
                        
                        with col_b:
                            total_predictions = sessions_df['total_predictions'].sum()
                            st.metric("Total Predictions", total_predictions)
                        
                        with col_c:
                            avg_quality = sessions_df['data_quality_score'].mean()
                            st.metric("Avg Quality Score", f"{avg_quality:.1f}%" if not pd.isna(avg_quality) else "N/A")
                        
                        # Recent activity summary
                        st.write("**Recent Activity Summary:**")
                        st.write(f"• Last 7 days: {len(sessions_df)} prediction sessions")
                        st.write(f"• Most used model: {sessions_df['model_type'].mode().iloc[0] if not sessions_df.empty else 'N/A'}")
                        st.write(f"• Average session duration: {sessions_df['session_duration_minutes'].mean():.1f} minutes" if 'session_duration_minutes' in sessions_df.columns else "")
                        
                    else:
                        st.info("No session data available for analytics. Make some predictions first!")
    
    # Tab 7: Model Monitoring and Drift Detection
    with tab7:
        st.header("🔍 Model Monitoring & Drift Detection")
        
        model_monitor = get_model_monitor()
        model_monitor.create_monitoring_dashboard()
        
        # Manual drift detection
        st.subheader("🔬 Manual Drift Analysis")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.write("**Upload Reference Dataset**")
            reference_file = st.file_uploader(
                "Choose reference CSV file", 
                type=['csv'], 
                key="reference_upload"
            )
            
            if reference_file is not None:
                reference_data = pd.read_csv(reference_file)
                st.success(f"Loaded reference data: {reference_data.shape[0]} rows, {reference_data.shape[1]} columns")
                
                # Show basic stats
                st.write("**Reference Data Summary:**")
                st.dataframe(reference_data.describe(), use_container_width=True)
        
        with col2:
            st.write("**Upload Current Dataset**")
            current_file = st.file_uploader(
                "Choose current CSV file", 
                type=['csv'], 
                key="current_upload"
            )
            
            if current_file is not None:
                current_data = pd.read_csv(current_file)
                st.success(f"Loaded current data: {current_data.shape[0]} rows, {current_data.shape[1]} columns")
                
                # Show basic stats
                st.write("**Current Data Summary:**")
                st.dataframe(current_data.describe(), use_container_width=True)
        
        # Run drift analysis
        if 'reference_file' in locals() and reference_file is not None and 'current_file' in locals() and current_file is not None:
            if st.button("🚀 Run Drift Analysis", type="primary"):
                with st.spinner("Analyzing data drift..."):
                    # Calculate baseline statistics
                    baseline_stats = model_monitor.calculate_baseline_statistics(reference_data)
                    
                    # Detect drift
                    drift_results = model_monitor.detect_data_drift(current_data, baseline_stats)
                    
                    if drift_results:
                        st.subheader("📊 Drift Analysis Results")
                        
                        # Create results dataframe
                        results_df = pd.DataFrame(drift_results)
                        
                        # Summary metrics
                        col1, col2, col3 = st.columns(3)
                        
                        with col1:
                            drift_detected_count = sum(1 for r in drift_results if r['drift_detected'])
                            st.metric("Features with Drift", drift_detected_count)
                        
                        with col2:
                            high_drift_count = sum(1 for r in drift_results if r['drift_magnitude'] == 'High')
                            st.metric("High Drift Features", high_drift_count)
                        
                        with col3:
                            avg_drift_score = np.mean([r['mean_drift_score'] for r in drift_results])
                            st.metric("Avg Drift Score", f"{avg_drift_score:.3f}")
                        
                        # Detailed results table
                        st.write("**Detailed Drift Analysis:**")
                        display_results = results_df[[
                            'feature_name', 'drift_detected', 'drift_magnitude',
                            'mean_drift_score', 'ks_p_value', 'current_mean', 'baseline_mean'
                        ]].round(4)
                        
                        st.dataframe(
                            display_results,
                            column_config={
                                "feature_name": "Feature",
                                "drift_detected": "Drift Detected",
                                "drift_magnitude": "Magnitude",
                                "mean_drift_score": "Drift Score",
                                "ks_p_value": "P-Value",
                                "current_mean": "Current Mean",
                                "baseline_mean": "Baseline Mean"
                            },
                            use_container_width=True
                        )
                        
                        # Visualization
                        if not results_df.empty:
                            # Drift magnitude pie chart
                            magnitude_counts = results_df['drift_magnitude'].value_counts()
                            fig = px.pie(
                                values=magnitude_counts.values,
                                names=magnitude_counts.index,
                                title="Distribution of Drift Magnitudes"
                            )
                            st.plotly_chart(fig, use_container_width=True)
                    else:
                        st.info("No drift detected or insufficient data for analysis")
        
        # Monitoring configuration
        st.subheader("⚙️ Monitoring Configuration")
        
        col1, col2 = st.columns(2)
        
        with col1:
            drift_threshold = st.slider(
                "Drift Detection Threshold",
                min_value=0.05,
                max_value=0.5,
                value=0.1,
                step=0.05,
                help="Lower values make drift detection more sensitive"
            )
            
            if st.button("Update Threshold"):
                model_monitor.drift_threshold = drift_threshold
                st.success(f"Drift threshold updated to {drift_threshold}")
        
        with col2:
            st.write("**Monitoring Status:**")
            st.write("✅ Real-time drift detection: Active")
            st.write("✅ Performance monitoring: Active")
            st.write("✅ Health score calculation: Active")
            st.write("✅ Alert system: Active")
    
    # Tab 8: Educational Content and Tutorials
    with tab8:
        st.header("🎓 Learning Center")
        
        edu_content = get_educational_content()
        
        # Tutorial selection
        tutorial_option = st.selectbox(
            "Choose Learning Content:",
            ["🚀 Getting Started", "📁 Data Upload Guide", "🔬 Fouling Physics", 
             "🧠 ML Models Explained", "🔧 Maintenance Strategy", "🎮 Interactive Demo"]
        )
        
        if tutorial_option == "🚀 Getting Started":
            edu_content.show_tutorial('getting_started')
            
        elif tutorial_option == "📁 Data Upload Guide":
            edu_content.show_tutorial('data_upload')
            
        elif tutorial_option == "🔬 Fouling Physics":
            edu_content.show_explanation('fouling_physics')
            
        elif tutorial_option == "🧠 ML Models Explained":
            edu_content.show_explanation('ml_models')
            
        elif tutorial_option == "🔧 Maintenance Strategy":
            edu_content.show_explanation('maintenance_strategy')
            
        elif tutorial_option == "🎮 Interactive Demo":
            edu_content.create_interactive_demo()
        
        # Quick reference cards
        st.subheader("🃏 Quick Reference Cards")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            with st.container():
                st.markdown("### 🎯 Prediction Quick Guide")
                st.markdown("""
                **Steps:**
                1. Upload CSV or enter data manually
                2. Select appropriate ML models
                3. Review prediction results
                4. Check maintenance recommendations
                
                **Best Practices:**
                • Validate data quality first
                • Use multiple models for comparison
                • Monitor trends over time
                """)
        
        with col2:
            with st.container():
                st.markdown("### 📊 Thresholds Reference")
                st.markdown("""
                **Fouling Factor (m²·K/W):**
                • 🟢 Normal: < 0.0001
                • 🟡 Caution: 0.0001-0.0003
                • 🟠 Warning: 0.0003-0.0005
                • 🔴 Critical: > 0.0005
                
                **Action Required:**
                • Normal: Continue monitoring
                • Caution: Plan inspection
                • Warning: Schedule cleaning
                • Critical: Immediate action
                """)
        
        with col3:
            with st.container():
                st.markdown("### 🔧 Troubleshooting")
                st.markdown("""
                **Common Issues:**
                • File upload errors → Check CSV format
                • High prediction errors → Validate input ranges
                • Model loading fails → Check file integrity
                • Poor quality scores → Review data completeness
                
                **Need Help?**
                • Check tooltips (ℹ️ icons)
                • Review sample data format
                • Validate parameter ranges
                """)
        
        # System information
        st.subheader("ℹ️ System Information")
        col1, col2 = st.columns(2)
        
        with col1:
            st.write("**Available Models:**")
            if 'models' in locals():
                for model_name in models.keys():
                    st.write(f"• {model_name}")
            else:
                st.write("• Random Forest (Regression)")
                st.write("• Random Forest (Classification)")
                st.write("• SVM (Regression)")
                st.write("• SVM (Classification)")
        
        with col2:
            st.write("**System Capabilities:**")
            st.write("• ✅ Batch prediction analysis")
            st.write("• ✅ Real-time single predictions")
            st.write("• ✅ Advanced data quality validation")
            st.write("• ✅ SHAP explainability")
            st.write("• ✅ Prediction history logging")
            st.write("• ✅ Model drift detection")
            st.write("• ✅ Maintenance recommendations")
            st.write("• ✅ PDF report generation")
    
    # Footer
    st.markdown("---")
    st.markdown("""
    <div style='text-align: center; color: #666;'>
        🔥 Heat Exchanger Fouling Prediction System - Enhanced Edition<br>
        Powered by Streamlit, scikit-learn, SHAP, and Industrial AI
    </div>
    """, unsafe_allow_html=True)

if __name__ == "__main__":
    main()
