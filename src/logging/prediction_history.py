"""
Prediction History and Session Management Module

Provides comprehensive logging, tracking, and analysis of prediction sessions
with detailed history management and audit trails.
"""

import sqlite3
import pandas as pd
import json
import os
from datetime import datetime, timedelta
import hashlib
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import streamlit as st

class PredictionHistoryManager:
    """Manages prediction history, sessions, and audit trails"""
    
    def __init__(self, db_path='logs/prediction_history.db'):
        self.db_path = db_path
        self.init_database()
    
    def init_database(self):
        """Initialize the prediction history database"""
        os.makedirs(os.path.dirname(self.db_path), exist_ok=True)
        
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        # Create prediction sessions table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS prediction_sessions (
                session_id TEXT PRIMARY KEY,
                timestamp TEXT NOT NULL,
                model_type TEXT NOT NULL,
                total_predictions INTEGER NOT NULL,
                avg_fouling_resistance REAL,
                max_fouling_resistance REAL,
                avg_maintenance_score REAL,
                session_notes TEXT,
                data_quality_score REAL,
                flagged_records INTEGER,
                session_duration_minutes REAL
            )
        ''')
        
        # Create individual predictions table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS individual_predictions (
                prediction_id TEXT PRIMARY KEY,
                session_id TEXT NOT NULL,
                timestamp TEXT NOT NULL,
                model_type TEXT NOT NULL,
                inlet_temp REAL,
                outlet_temp REAL,
                flow_rate REAL,
                pressure_drop REAL,
                viscosity REAL,
                density REAL,
                thermal_conductivity REAL,
                predicted_fouling_resistance REAL,
                maintenance_score REAL,
                maintenance_action TEXT,
                confidence_score REAL,
                is_flagged BOOLEAN,
                flag_reasons TEXT,
                FOREIGN KEY (session_id) REFERENCES prediction_sessions (session_id)
            )
        ''')
        
        # Create model performance tracking table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS model_performance (
                performance_id TEXT PRIMARY KEY,
                timestamp TEXT NOT NULL,
                model_type TEXT NOT NULL,
                avg_prediction_time_ms REAL,
                total_predictions INTEGER,
                avg_confidence REAL,
                error_rate REAL,
                drift_score REAL,
                notes TEXT
            )
        ''')
        
        conn.commit()
        conn.close()
    
    def create_session(self, model_type, session_notes=""):
        """Create a new prediction session"""
        session_id = hashlib.md5(f"{datetime.now().isoformat()}_{model_type}".encode()).hexdigest()[:12]
        timestamp = datetime.now().isoformat()
        
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute('''
            INSERT INTO prediction_sessions 
            (session_id, timestamp, model_type, total_predictions, session_notes)
            VALUES (?, ?, ?, ?, ?)
        ''', (session_id, timestamp, model_type, 0, session_notes))
        
        conn.commit()
        conn.close()
        
        return session_id
    
    def log_prediction(self, session_id, model_type, input_data, prediction_result):
        """Log an individual prediction"""
        prediction_id = hashlib.md5(f"{datetime.now().isoformat()}_{session_id}".encode()).hexdigest()[:16]
        timestamp = datetime.now().isoformat()
        
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        # Extract prediction details
        fouling_resistance = prediction_result.get('fouling_resistance', 0)
        maintenance_score = prediction_result.get('maintenance_score', 0)
        maintenance_action = prediction_result.get('maintenance_action', 'Normal')
        confidence_score = prediction_result.get('confidence', 0.85)
        is_flagged = prediction_result.get('is_flagged', False)
        flag_reasons = json.dumps(prediction_result.get('flag_reasons', []))
        
        cursor.execute('''
            INSERT INTO individual_predictions 
            (prediction_id, session_id, timestamp, model_type, inlet_temp, outlet_temp,
             flow_rate, pressure_drop, viscosity, density, thermal_conductivity,
             predicted_fouling_resistance, maintenance_score, maintenance_action,
             confidence_score, is_flagged, flag_reasons)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ''', (prediction_id, session_id, timestamp, model_type,
              input_data.get('inlet_temp', 0), input_data.get('outlet_temp', 0),
              input_data.get('flow_rate', 0), input_data.get('pressure_drop', 0),
              input_data.get('viscosity', 0), input_data.get('density', 0),
              input_data.get('thermal_conductivity', 0), fouling_resistance,
              maintenance_score, maintenance_action, confidence_score,
              is_flagged, flag_reasons))
        
        # Update session statistics
        cursor.execute('''
            UPDATE prediction_sessions 
            SET total_predictions = total_predictions + 1
            WHERE session_id = ?
        ''', (session_id,))
        
        conn.commit()
        conn.close()
        
        return prediction_id
    
    def finalize_session(self, session_id, data_quality_score=None, flagged_records=0):
        """Finalize a prediction session with summary statistics"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        # Calculate session statistics
        cursor.execute('''
            SELECT AVG(predicted_fouling_resistance), MAX(predicted_fouling_resistance),
                   AVG(maintenance_score), COUNT(*), MIN(timestamp), MAX(timestamp)
            FROM individual_predictions 
            WHERE session_id = ?
        ''', (session_id,))
        
        result = cursor.fetchone()
        if result and result[0] is not None:
            avg_fouling, max_fouling, avg_maintenance, count, start_time, end_time = result
            
            # Calculate session duration
            start_dt = datetime.fromisoformat(start_time)
            end_dt = datetime.fromisoformat(end_time)
            duration_minutes = (end_dt - start_dt).total_seconds() / 60
            
            cursor.execute('''
                UPDATE prediction_sessions 
                SET avg_fouling_resistance = ?, max_fouling_resistance = ?,
                    avg_maintenance_score = ?, data_quality_score = ?,
                    flagged_records = ?, session_duration_minutes = ?
                WHERE session_id = ?
            ''', (avg_fouling, max_fouling, avg_maintenance, data_quality_score,
                  flagged_records, duration_minutes, session_id))
        
        conn.commit()
        conn.close()
    
    def get_session_history(self, limit=50):
        """Get recent prediction sessions"""
        conn = sqlite3.connect(self.db_path)
        
        df = pd.read_sql_query('''
            SELECT session_id, timestamp, model_type, total_predictions,
                   avg_fouling_resistance, max_fouling_resistance,
                   avg_maintenance_score, data_quality_score,
                   flagged_records, session_duration_minutes, session_notes
            FROM prediction_sessions 
            ORDER BY timestamp DESC 
            LIMIT ?
        ''', conn, params=(limit,))
        
        conn.close()
        return df
    
    def get_session_details(self, session_id):
        """Get detailed predictions for a specific session"""
        conn = sqlite3.connect(self.db_path)
        
        df = pd.read_sql_query('''
            SELECT * FROM individual_predictions 
            WHERE session_id = ?
            ORDER BY timestamp
        ''', conn, params=(session_id,))
        
        conn.close()
        return df
    
    def get_prediction_trends(self, days=30):
        """Get prediction trends over time"""
        conn = sqlite3.connect(self.db_path)
        
        cutoff_date = (datetime.now() - timedelta(days=days)).isoformat()
        
        df = pd.read_sql_query('''
            SELECT DATE(timestamp) as prediction_date,
                   COUNT(*) as daily_predictions,
                   AVG(predicted_fouling_resistance) as avg_fouling,
                   AVG(maintenance_score) as avg_maintenance_score,
                   SUM(CASE WHEN is_flagged THEN 1 ELSE 0 END) as flagged_count,
                   model_type
            FROM individual_predictions 
            WHERE timestamp > ?
            GROUP BY DATE(timestamp), model_type
            ORDER BY prediction_date
        ''', conn, params=(cutoff_date,))
        
        conn.close()
        return df
    
    def create_history_dashboard(self):
        """Create comprehensive prediction history dashboard"""
        
        try:
            # Get recent sessions
            sessions_df = self.get_session_history(limit=20)
            trends_df = self.get_prediction_trends(days=30)
            
            if sessions_df.empty:
                st.info("📊 No prediction history available yet. Make some predictions to see history here!")
                
                # Show sample workflow
                st.subheader("🚀 Getting Started")
                st.write("To see prediction history:")
                st.write("1. Go to the **Prediction** tab")
                st.write("2. Upload a CSV file or use manual entry")
                st.write("3. Run predictions to populate this dashboard")
                return
            
        except Exception as e:
            st.error(f"Error loading prediction history: {str(e)}")
            st.info("This might be the first time running the system. Try making a prediction first.")
            return
        
        # Session overview
        st.subheader("📊 Recent Prediction Sessions")
        
        # Format the sessions dataframe for display
        display_df = sessions_df.copy()
        display_df['timestamp'] = pd.to_datetime(display_df['timestamp']).dt.strftime('%Y-%m-%d %H:%M')
        display_df['avg_fouling_resistance'] = display_df['avg_fouling_resistance'].round(6)
        display_df['avg_maintenance_score'] = display_df['avg_maintenance_score'].round(2)
        display_df['data_quality_score'] = display_df['data_quality_score'].round(2)
        display_df['session_duration_minutes'] = display_df['session_duration_minutes'].round(1)
        
        st.dataframe(
            display_df,
            column_config={
                "session_id": "Session ID",
                "timestamp": "Date & Time",
                "model_type": "Model Type",
                "total_predictions": "# Predictions",
                "avg_fouling_resistance": "Avg Fouling",
                "max_fouling_resistance": "Max Fouling",
                "avg_maintenance_score": "Avg Maintenance Score",
                "data_quality_score": "Data Quality",
                "flagged_records": "Flagged Records",
                "session_duration_minutes": "Duration (min)"
            },
            use_container_width=True
        )
        
        # Session details
        if not sessions_df.empty:
            st.subheader("🔍 Session Details")
            session_ids = sessions_df['session_id'].tolist()
            selected_session = st.selectbox("Select session to view details:", session_ids)
            
            if selected_session:
                details_df = self.get_session_details(selected_session)
                
                if not details_df.empty:
                    # Convert timestamp to datetime for plotting
                    details_df = details_df.copy()
                    details_df['timestamp'] = pd.to_datetime(details_df['timestamp'])
                    
                    col1, col2 = st.columns(2)
                    
                    with col1:
                        st.write("**Prediction Timeline**")
                        # Ensure data types are safe for JSON serialization
                        plot_data = details_df[['timestamp', 'predicted_fouling_resistance']].copy()
                        plot_data['predicted_fouling_resistance'] = plot_data['predicted_fouling_resistance'].astype(float)
                        
                        fig = px.line(plot_data, x='timestamp', y='predicted_fouling_resistance',
                                    title='Fouling Resistance Over Time')
                        fig.update_layout(height=300)
                        st.plotly_chart(fig, use_container_width=True)
                    
                    with col2:
                        st.write("**Maintenance Score Distribution**")
                        # Ensure maintenance_score is numeric
                        plot_data = details_df[['maintenance_score']].copy()
                        plot_data['maintenance_score'] = pd.to_numeric(plot_data['maintenance_score'], errors='coerce')
                        
                        fig = px.histogram(plot_data, x='maintenance_score',
                                         title='Maintenance Scores')
                        fig.update_layout(height=300)
                        st.plotly_chart(fig, use_container_width=True)
                    
                    # Detailed predictions table
                    st.write("**Individual Predictions**")
                    display_details = details_df.copy()
                    display_details['timestamp'] = pd.to_datetime(display_details['timestamp']).dt.strftime('%H:%M:%S')
                    display_details = display_details[[
                        'timestamp', 'inlet_temp', 'outlet_temp', 'flow_rate',
                        'predicted_fouling_resistance', 'maintenance_score',
                        'maintenance_action', 'confidence_score', 'is_flagged'
                    ]]
                    st.dataframe(display_details, use_container_width=True)
        
        # Trends visualization
        if not trends_df.empty:
            st.subheader("📈 Prediction Trends (Last 30 Days)")
            
            # Clean trends data for plotting
            trends_df = trends_df.copy()
            trends_df['prediction_date'] = pd.to_datetime(trends_df['prediction_date'])
            trends_df['daily_predictions'] = pd.to_numeric(trends_df['daily_predictions'], errors='coerce')
            trends_df['avg_fouling'] = pd.to_numeric(trends_df['avg_fouling'], errors='coerce')
            
            col1, col2 = st.columns(2)
            
            with col1:
                plot_data = trends_df[['prediction_date', 'daily_predictions', 'model_type']].copy()
                fig = px.line(plot_data, x='prediction_date', y='daily_predictions',
                            color='model_type', title='Daily Prediction Volume')
                st.plotly_chart(fig, use_container_width=True)
            
            with col2:
                plot_data = trends_df[['prediction_date', 'avg_fouling', 'model_type']].copy()
                fig = px.line(plot_data, x='prediction_date', y='avg_fouling',
                            color='model_type', title='Average Fouling Resistance Trends')
                st.plotly_chart(fig, use_container_width=True)
    
    def export_session_data(self, session_id, format='csv'):
        """Export session data for analysis"""
        details_df = self.get_session_details(session_id)
        
        if format == 'csv':
            return details_df.to_csv(index=False)
        elif format == 'json':
            return details_df.to_json(orient='records', indent=2)
        else:
            return details_df

# Global history manager instance
_history_manager = None

def get_history_manager():
    """Get global prediction history manager instance"""
    global _history_manager
    if _history_manager is None:
        _history_manager = PredictionHistoryManager()
    return _history_manager

def log_prediction_to_history(session_id, model_type, input_data, prediction_result):
    """Convenience function to log predictions"""
    manager = get_history_manager()
    return manager.log_prediction(session_id, model_type, input_data, prediction_result)

def create_prediction_session(model_type, notes=""):
    """Convenience function to create sessions"""
    manager = get_history_manager()
    return manager.create_session(model_type, notes)

def finalize_prediction_session(session_id, data_quality_score=None, flagged_records=0):
    """Convenience function to finalize sessions"""
    manager = get_history_manager()
    return manager.finalize_session(session_id, data_quality_score, flagged_records)
