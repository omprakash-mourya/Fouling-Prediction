"""
Model Monitoring and Drift Detection Module

Provides comprehensive model performance monitoring, drift detection,
and system health analytics for production ML systems.
"""

import numpy as np
import pandas as pd
import pickle
import os
import json
import sqlite3
from datetime import datetime, timedelta
from scipy import stats
from sklearn.metrics import mean_squared_error, mean_absolute_error
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import streamlit as st
import warnings
warnings.filterwarnings('ignore')

class ModelMonitor:
    """Comprehensive model monitoring and drift detection system"""
    
    def __init__(self, db_path='logs/model_monitoring.db'):
        self.db_path = db_path
        self.init_database()
        self.drift_threshold = 0.1  # Configurable drift threshold
        
    def init_database(self):
        """Initialize model monitoring database"""
        os.makedirs(os.path.dirname(self.db_path), exist_ok=True)
        
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        # Model performance metrics table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS model_metrics (
                metric_id TEXT PRIMARY KEY,
                timestamp TEXT NOT NULL,
                model_type TEXT NOT NULL,
                metric_name TEXT NOT NULL,
                metric_value REAL NOT NULL,
                baseline_value REAL,
                drift_score REAL,
                alert_level TEXT,
                notes TEXT
            )
        ''')
        
        # Data drift detection table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS data_drift (
                drift_id TEXT PRIMARY KEY,
                timestamp TEXT NOT NULL,
                feature_name TEXT NOT NULL,
                current_mean REAL,
                baseline_mean REAL,
                current_std REAL,
                baseline_std REAL,
                ks_statistic REAL,
                ks_p_value REAL,
                drift_detected BOOLEAN,
                drift_magnitude TEXT
            )
        ''')
        
        # System health metrics table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS system_health (
                health_id TEXT PRIMARY KEY,
                timestamp TEXT NOT NULL,
                cpu_usage REAL,
                memory_usage REAL,
                prediction_latency_ms REAL,
                error_rate REAL,
                throughput_per_min REAL,
                model_size_mb REAL,
                health_score REAL
            )
        ''')
        
        conn.commit()
        conn.close()
    
    def calculate_baseline_statistics(self, reference_data):
        """Calculate baseline statistics from reference dataset"""
        baseline_stats = {}
        
        numeric_columns = reference_data.select_dtypes(include=[np.number]).columns
        
        for col in numeric_columns:
            if col in reference_data.columns:
                baseline_stats[col] = {
                    'mean': reference_data[col].mean(),
                    'std': reference_data[col].std(),
                    'min': reference_data[col].min(),
                    'max': reference_data[col].max(),
                    'q25': reference_data[col].quantile(0.25),
                    'q75': reference_data[col].quantile(0.75),
                    'distribution': reference_data[col].values
                }
        
        return baseline_stats
    
    def detect_data_drift(self, current_data, baseline_stats):
        """Detect data drift using statistical tests"""
        drift_results = []
        
        numeric_columns = current_data.select_dtypes(include=[np.number]).columns
        
        for col in numeric_columns:
            if col in baseline_stats and col in current_data.columns:
                current_values = current_data[col].dropna()
                baseline_values = baseline_stats[col]['distribution']
                
                if len(current_values) > 10 and len(baseline_values) > 10:
                    # Kolmogorov-Smirnov test for distribution drift
                    ks_stat, ks_p_value = stats.ks_2samp(current_values, baseline_values)
                    
                    # Calculate drift magnitude
                    current_mean = current_values.mean()
                    baseline_mean = baseline_stats[col]['mean']
                    mean_drift = abs(current_mean - baseline_mean) / baseline_stats[col]['std']
                    
                    # Determine drift level
                    drift_detected = ks_p_value < 0.05 or mean_drift > self.drift_threshold
                    
                    if mean_drift < 0.1:
                        drift_magnitude = "Low"
                    elif mean_drift < 0.3:
                        drift_magnitude = "Medium"
                    else:
                        drift_magnitude = "High"
                    
                    drift_result = {
                        'feature_name': col,
                        'current_mean': current_mean,
                        'baseline_mean': baseline_mean,
                        'current_std': current_values.std(),
                        'baseline_std': baseline_stats[col]['std'],
                        'ks_statistic': ks_stat,
                        'ks_p_value': ks_p_value,
                        'drift_detected': drift_detected,
                        'drift_magnitude': drift_magnitude,
                        'mean_drift_score': mean_drift
                    }
                    
                    drift_results.append(drift_result)
                    
                    # Log to database
                    self.log_drift_detection(drift_result)
        
        return drift_results
    
    def log_drift_detection(self, drift_result):
        """Log drift detection results to database"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        drift_id = f"drift_{datetime.now().isoformat()}_{drift_result['feature_name']}"
        
        cursor.execute('''
            INSERT INTO data_drift 
            (drift_id, timestamp, feature_name, current_mean, baseline_mean,
             current_std, baseline_std, ks_statistic, ks_p_value,
             drift_detected, drift_magnitude)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ''', (drift_id, datetime.now().isoformat(), drift_result['feature_name'],
              drift_result['current_mean'], drift_result['baseline_mean'],
              drift_result['current_std'], drift_result['baseline_std'],
              drift_result['ks_statistic'], drift_result['ks_p_value'],
              drift_result['drift_detected'], drift_result['drift_magnitude']))
        
        conn.commit()
        conn.close()
    
    def monitor_model_performance(self, model_type, predictions, actuals=None):
        """Monitor model performance metrics"""
        metrics = {}
        
        # Basic prediction statistics
        metrics['prediction_mean'] = np.mean(predictions)
        metrics['prediction_std'] = np.std(predictions)
        metrics['prediction_min'] = np.min(predictions)
        metrics['prediction_max'] = np.max(predictions)
        
        # If actual values are available, calculate error metrics
        if actuals is not None and len(actuals) == len(predictions):
            metrics['mae'] = mean_absolute_error(actuals, predictions)
            metrics['mse'] = mean_squared_error(actuals, predictions)
            metrics['rmse'] = np.sqrt(metrics['mse'])
            metrics['mape'] = np.mean(np.abs((actuals - predictions) / np.maximum(actuals, 1e-8))) * 100
        
        # Log metrics to database
        self.log_model_metrics(model_type, metrics)
        
        return metrics
    
    def log_model_metrics(self, model_type, metrics):
        """Log model performance metrics to database"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        timestamp = datetime.now().isoformat()
        
        for metric_name, metric_value in metrics.items():
            metric_id = f"metric_{timestamp}_{model_type}_{metric_name}"
            
            cursor.execute('''
                INSERT INTO model_metrics 
                (metric_id, timestamp, model_type, metric_name, metric_value)
                VALUES (?, ?, ?, ?, ?)
            ''', (metric_id, timestamp, model_type, metric_name, metric_value))
        
        conn.commit()
        conn.close()
    
    def get_drift_history(self, days=30):
        """Get drift detection history"""
        conn = sqlite3.connect(self.db_path)
        
        cutoff_date = (datetime.now() - timedelta(days=days)).isoformat()
        
        df = pd.read_sql_query('''
            SELECT * FROM data_drift 
            WHERE timestamp > ?
            ORDER BY timestamp DESC
        ''', conn, params=(cutoff_date,))
        
        conn.close()
        return df
    
    def get_model_metrics_history(self, model_type=None, days=30):
        """Get model performance metrics history"""
        conn = sqlite3.connect(self.db_path)
        
        cutoff_date = (datetime.now() - timedelta(days=days)).isoformat()
        
        if model_type:
            df = pd.read_sql_query('''
                SELECT * FROM model_metrics 
                WHERE timestamp > ? AND model_type = ?
                ORDER BY timestamp DESC
            ''', conn, params=(cutoff_date, model_type))
        else:
            df = pd.read_sql_query('''
                SELECT * FROM model_metrics 
                WHERE timestamp > ?
                ORDER BY timestamp DESC
            ''', conn, params=(cutoff_date,))
        
        conn.close()
        return df
    
    def calculate_health_score(self, drift_results, model_metrics):
        """Calculate overall system health score"""
        health_score = 100.0
        
        # Penalize for detected drift
        high_drift_count = sum(1 for d in drift_results if d['drift_magnitude'] == 'High')
        medium_drift_count = sum(1 for d in drift_results if d['drift_magnitude'] == 'Medium')
        
        health_score -= (high_drift_count * 20 + medium_drift_count * 10)
        
        # Penalize for poor model performance (if available)
        if 'mape' in model_metrics and model_metrics['mape'] > 15:
            health_score -= 15
        
        # Ensure score is between 0 and 100
        health_score = max(0, min(100, health_score))
        
        return health_score
    
    def create_monitoring_dashboard(self):
        """Create comprehensive model monitoring dashboard"""
        st.subheader("🔍 Model Monitoring & Drift Detection")
        
        # Health score overview
        col1, col2, col3, col4 = st.columns(4)
        
        # Get recent data
        drift_df = self.get_drift_history(days=7)
        metrics_df = self.get_model_metrics_history(days=7)
        
        with col1:
            if not drift_df.empty:
                drift_count = len(drift_df[drift_df['drift_detected'] == True])
                st.metric("🚨 Drift Alerts (7d)", drift_count)
            else:
                st.metric("🚨 Drift Alerts (7d)", 0)
        
        with col2:
            if not metrics_df.empty:
                unique_models = metrics_df['model_type'].nunique()
                st.metric("🤖 Models Monitored", unique_models)
            else:
                st.metric("🤖 Models Monitored", 0)
        
        with col3:
            # Calculate health score
            drift_results = drift_df.to_dict('records') if not drift_df.empty else []
            model_metrics = {}
            health_score = self.calculate_health_score(drift_results, model_metrics)
            
            st.metric("💚 System Health", f"{health_score:.1f}%")
        
        with col4:
            if not metrics_df.empty:
                last_check = pd.to_datetime(metrics_df['timestamp'].max()).strftime('%H:%M')
                st.metric("🕐 Last Check", last_check)
            else:
                st.metric("🕐 Last Check", "Never")
        
        # Drift detection results
        if not drift_df.empty:
            st.subheader("📊 Data Drift Analysis")
            
            col1, col2 = st.columns(2)
            
            with col1:
                # Drift magnitude distribution
                drift_counts = drift_df['drift_magnitude'].value_counts()
                # Ensure values are serializable
                fig = px.pie(values=drift_counts.values.tolist(), 
                           names=drift_counts.index.tolist(),
                           title="Drift Magnitude Distribution")
                fig.update_traces(textposition='inside', textinfo='percent+label')
                st.plotly_chart(fig, use_container_width=True)
            
            with col2:
                # Features with drift over time
                drift_df_copy = drift_df.copy()
                drift_df_copy['timestamp'] = pd.to_datetime(drift_df_copy['timestamp'])
                drift_df_copy['date'] = drift_df_copy['timestamp'].dt.date
                
                drift_over_time = drift_df_copy.groupby([
                    'date', 'feature_name'
                ])['drift_detected'].sum().reset_index()
                
                if not drift_over_time.empty:
                    # Convert date back to string for JSON serialization
                    drift_over_time['date'] = drift_over_time['date'].astype(str)
                    fig = px.bar(drift_over_time, x='date', y='drift_detected',
                               color='feature_name', title="Drift Detection Timeline")
                    st.plotly_chart(fig, use_container_width=True)
            
            # Detailed drift table
            st.subheader("🔍 Detailed Drift Analysis")
            
            display_drift = drift_df.copy()
            display_drift['timestamp'] = pd.to_datetime(display_drift['timestamp']).dt.strftime('%Y-%m-%d %H:%M')
            display_drift = display_drift[[
                'timestamp', 'feature_name', 'drift_detected', 'drift_magnitude',
                'ks_statistic', 'ks_p_value', 'current_mean', 'baseline_mean'
            ]]
            
            st.dataframe(
                display_drift,
                column_config={
                    "timestamp": "Time",
                    "feature_name": "Feature",
                    "drift_detected": "Drift Detected",
                    "drift_magnitude": "Magnitude",
                    "ks_statistic": "KS Statistic",
                    "ks_p_value": "P-Value",
                    "current_mean": "Current Mean",
                    "baseline_mean": "Baseline Mean"
                },
                use_container_width=True
            )
        
        # Model performance metrics
        if not metrics_df.empty:
            st.subheader("📈 Model Performance Trends")
            
            # Performance over time
            metrics_pivot = metrics_df.pivot_table(
                index='timestamp', 
                columns='metric_name', 
                values='metric_value'
            ).reset_index()
            
            # Ensure timestamp is datetime and metrics are numeric
            metrics_pivot['timestamp'] = pd.to_datetime(metrics_pivot['timestamp'])
            for col in metrics_pivot.columns:
                if col != 'timestamp':
                    metrics_pivot[col] = pd.to_numeric(metrics_pivot[col], errors='coerce')
            
            # Plot key metrics
            if 'prediction_mean' in metrics_pivot.columns:
                plot_data = metrics_pivot[['timestamp', 'prediction_mean']].dropna()
                fig = px.line(plot_data, x='timestamp', y='prediction_mean',
                            title='Average Prediction Values Over Time')
                st.plotly_chart(fig, use_container_width=True)
            
            if 'prediction_std' in metrics_pivot.columns:
                plot_data = metrics_pivot[['timestamp', 'prediction_std']].dropna()
                fig = px.line(plot_data, x='timestamp', y='prediction_std',
                            title='Prediction Variability Over Time')
                st.plotly_chart(fig, use_container_width=True)
        
        # Model recommendations
        st.subheader("💡 Recommendations")
        
        recommendations = []
        
        if not drift_df.empty:
            high_drift_features = drift_df[
                (drift_df['drift_detected'] == True) & 
                (drift_df['drift_magnitude'] == 'High')
            ]['feature_name'].unique()
            
            if len(high_drift_features) > 0:
                recommendations.append(
                    f"⚠️ **High drift detected** in features: {', '.join(high_drift_features)}. "
                    "Consider retraining the model with recent data."
                )
        
        if health_score < 70:
            recommendations.append(
                "🔧 **System health below 70%**. Review model performance and data quality."
            )
        
        if not recommendations:
            recommendations.append("✅ **System operating normally**. No immediate action required.")
        
        for rec in recommendations:
            st.write(rec)

# Global monitor instance
_model_monitor = None

def get_model_monitor():
    """Get global model monitor instance"""
    global _model_monitor
    if _model_monitor is None:
        _model_monitor = ModelMonitor()
    return _model_monitor

def monitor_prediction_batch(model_type, predictions, input_data, baseline_stats=None):
    """Monitor a batch of predictions for drift and performance"""
    monitor = get_model_monitor()
    
    # Monitor model performance
    performance_metrics = monitor.monitor_model_performance(model_type, predictions)
    
    # Detect data drift if baseline is available
    drift_results = []
    if baseline_stats is not None:
        drift_results = monitor.detect_data_drift(input_data, baseline_stats)
    
    # Calculate health score
    health_score = monitor.calculate_health_score(drift_results, performance_metrics)
    
    return {
        'performance_metrics': performance_metrics,
        'drift_results': drift_results,
        'health_score': health_score
    }
