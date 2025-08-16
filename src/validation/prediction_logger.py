"""
Prediction Logging System for Heat Exchanger Fouling Prediction

This module provides comprehensive logging capabilities for tracking all predictions,
model performance, and user interactions. Includes SQLite database storage for
traceability and audit purposes.

Features:
- Automatic prediction logging with timestamps
- Model version tracking
- Performance monitoring
- Data export capabilities
- Audit trail maintenance

Author: Heat Exchanger ML System - Enhanced Edition
"""

import sqlite3
import pandas as pd
import numpy as np
import json
import hashlib
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Any
import os
import uuid
import streamlit as st


class PredictionLogger:
    """
    Comprehensive prediction logging system with SQLite backend.
    """
    
    def __init__(self, db_path: str = "logs/predictions.db"):
        """
        Initialize the prediction logger.
        
        Args:
            db_path (str): Path to SQLite database file
        """
        self.db_path = db_path
        os.makedirs(os.path.dirname(db_path), exist_ok=True)
        self._initialize_database()
        
    def _initialize_database(self):
        """Initialize the SQLite database with required tables."""
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            
            # Predictions table
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS predictions (
                    id TEXT PRIMARY KEY,
                    timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
                    session_id TEXT,
                    user_id TEXT,
                    model_name TEXT,
                    model_version TEXT,
                    model_hash TEXT,
                    input_method TEXT,
                    input_data TEXT,
                    derived_features TEXT,
                    prediction_regression REAL,
                    prediction_classification INTEGER,
                    prediction_probabilities TEXT,
                    confidence_interval TEXT,
                    processing_time_ms REAL,
                    data_quality_score REAL,
                    validation_passed BOOLEAN,
                    notes TEXT
                )
            ''')
            
            # Model performance tracking
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS model_performance (
                    id TEXT PRIMARY KEY,
                    timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
                    model_name TEXT,
                    model_version TEXT,
                    metric_name TEXT,
                    metric_value REAL,
                    validation_type TEXT,
                    n_samples INTEGER
                )
            ''')
            
            # User sessions
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS user_sessions (
                    session_id TEXT PRIMARY KEY,
                    start_time DATETIME DEFAULT CURRENT_TIMESTAMP,
                    end_time DATETIME,
                    total_predictions INTEGER DEFAULT 0,
                    user_agent TEXT,
                    ip_address TEXT
                )
            ''')
            
            # Data quality issues
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS data_quality_issues (
                    id TEXT PRIMARY KEY,
                    timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
                    prediction_id TEXT,
                    issue_type TEXT,
                    severity TEXT,
                    column_name TEXT,
                    issue_description TEXT,
                    suggested_action TEXT,
                    FOREIGN KEY (prediction_id) REFERENCES predictions (id)
                )
            ''')
            
            conn.commit()
            
    def log_prediction(self, 
                      model_name: str,
                      input_data: Dict,
                      derived_features: Dict,
                      prediction_regression: float,
                      prediction_classification: int,
                      model_metadata: Dict = None,
                      prediction_probabilities: List = None,
                      confidence_interval: Dict = None,
                      processing_time_ms: float = None,
                      data_quality_score: float = None,
                      validation_passed: bool = True,
                      input_method: str = "unknown",
                      notes: str = None) -> str:
        """
        Log a prediction to the database.
        
        Args:
            model_name (str): Name of the model used
            input_data (dict): Original input parameters
            derived_features (dict): Calculated derived features
            prediction_regression (float): Regression prediction (fouling factor)
            prediction_classification (int): Classification prediction (0/1)
            model_metadata (dict): Model version and metadata
            prediction_probabilities (list): Class probabilities
            confidence_interval (dict): Prediction confidence interval
            processing_time_ms (float): Processing time in milliseconds
            data_quality_score (float): Data quality score (0-100)
            validation_passed (bool): Whether validation passed
            input_method (str): Method of input (manual, csv, sample)
            notes (str): Additional notes
            
        Returns:
            str: Unique prediction ID
        """
        prediction_id = str(uuid.uuid4())
        session_id = self._get_or_create_session_id()
        
        # Generate model hash for version tracking
        model_hash = self._generate_model_hash(model_metadata) if model_metadata else None
        model_version = model_metadata.get('version', 'unknown') if model_metadata else 'unknown'
        
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            
            cursor.execute('''
                INSERT INTO predictions (
                    id, session_id, user_id, model_name, model_version, model_hash,
                    input_method, input_data, derived_features,
                    prediction_regression, prediction_classification, prediction_probabilities,
                    confidence_interval, processing_time_ms, data_quality_score,
                    validation_passed, notes
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ''', (
                prediction_id,
                session_id,
                self._get_user_id(),
                model_name,
                model_version,
                model_hash,
                input_method,
                json.dumps(input_data),
                json.dumps(derived_features),
                prediction_regression,
                prediction_classification,
                json.dumps(prediction_probabilities) if prediction_probabilities else None,
                json.dumps(confidence_interval) if confidence_interval else None,
                processing_time_ms,
                data_quality_score,
                validation_passed,
                notes
            ))
            
            conn.commit()
            
        # Update session prediction count
        self._update_session_count(session_id)
        
        return prediction_id
    
    def log_data_quality_issues(self, prediction_id: str, issues: List[Dict]):
        """
        Log data quality issues for a prediction.
        
        Args:
            prediction_id (str): Associated prediction ID
            issues (list): List of data quality issues
        """
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            
            for issue in issues:
                issue_id = str(uuid.uuid4())
                cursor.execute('''
                    INSERT INTO data_quality_issues (
                        id, prediction_id, issue_type, severity, column_name,
                        issue_description, suggested_action
                    ) VALUES (?, ?, ?, ?, ?, ?, ?)
                ''', (
                    issue_id,
                    prediction_id,
                    issue.get('type', 'unknown'),
                    issue.get('severity', 'info'),
                    issue.get('column', ''),
                    issue.get('message', ''),
                    issue.get('suggested_action', '')
                ))
                
            conn.commit()
    
    def log_model_performance(self, 
                             model_name: str,
                             model_version: str,
                             metrics: Dict,
                             validation_type: str = "cross_validation",
                             n_samples: int = None):
        """
        Log model performance metrics.
        
        Args:
            model_name (str): Name of the model
            model_version (str): Model version
            metrics (dict): Performance metrics
            validation_type (str): Type of validation
            n_samples (int): Number of samples used
        """
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            
            for metric_name, metric_value in metrics.items():
                performance_id = str(uuid.uuid4())
                cursor.execute('''
                    INSERT INTO model_performance (
                        id, model_name, model_version, metric_name, metric_value,
                        validation_type, n_samples
                    ) VALUES (?, ?, ?, ?, ?, ?, ?)
                ''', (
                    performance_id,
                    model_name,
                    model_version,
                    metric_name,
                    float(metric_value),
                    validation_type,
                    n_samples
                ))
                
            conn.commit()
    
    def get_prediction_history(self, 
                              limit: int = 100,
                              model_name: str = None,
                              start_date: datetime = None,
                              end_date: datetime = None) -> pd.DataFrame:
        """
        Retrieve prediction history.
        
        Args:
            limit (int): Maximum number of records to return
            model_name (str): Filter by model name
            start_date (datetime): Start date filter
            end_date (datetime): End date filter
            
        Returns:
            pd.DataFrame: Prediction history
        """
        query = "SELECT * FROM predictions WHERE 1=1"
        params = []
        
        if model_name:
            query += " AND model_name = ?"
            params.append(model_name)
            
        if start_date:
            query += " AND timestamp >= ?"
            params.append(start_date.isoformat())
            
        if end_date:
            query += " AND timestamp <= ?"
            params.append(end_date.isoformat())
            
        query += " ORDER BY timestamp DESC LIMIT ?"
        params.append(limit)
        
        with sqlite3.connect(self.db_path) as conn:
            df = pd.read_sql_query(query, conn, params=params)
            
        # Parse JSON columns
        if not df.empty:
            df['input_data'] = df['input_data'].apply(lambda x: json.loads(x) if x else {})
            df['derived_features'] = df['derived_features'].apply(lambda x: json.loads(x) if x else {})
            
        return df
    
    def get_model_performance_history(self, model_name: str = None) -> pd.DataFrame:
        """
        Retrieve model performance history.
        
        Args:
            model_name (str): Filter by model name
            
        Returns:
            pd.DataFrame: Performance history
        """
        query = "SELECT * FROM model_performance WHERE 1=1"
        params = []
        
        if model_name:
            query += " AND model_name = ?"
            params.append(model_name)
            
        query += " ORDER BY timestamp DESC"
        
        with sqlite3.connect(self.db_path) as conn:
            df = pd.read_sql_query(query, conn, params=params)
            
        return df
    
    def get_data_quality_summary(self, days: int = 30) -> Dict:
        """
        Get data quality summary for the last N days.
        
        Args:
            days (int): Number of days to look back
            
        Returns:
            dict: Data quality summary
        """
        start_date = datetime.now() - timedelta(days=days)
        
        with sqlite3.connect(self.db_path) as conn:
            # Overall statistics
            cursor = conn.cursor()
            cursor.execute('''
                SELECT 
                    COUNT(*) as total_predictions,
                    AVG(data_quality_score) as avg_quality_score,
                    SUM(CASE WHEN validation_passed = 1 THEN 1 ELSE 0 END) as passed_validation,
                    AVG(processing_time_ms) as avg_processing_time
                FROM predictions 
                WHERE timestamp >= ?
            ''', (start_date.isoformat(),))
            
            stats = cursor.fetchone()
            
            # Issues by severity
            cursor.execute('''
                SELECT severity, COUNT(*) as count
                FROM data_quality_issues dqi
                JOIN predictions p ON dqi.prediction_id = p.id
                WHERE p.timestamp >= ?
                GROUP BY severity
            ''', (start_date.isoformat(),))
            
            issues_by_severity = dict(cursor.fetchall())
            
            # Issues by type
            cursor.execute('''
                SELECT issue_type, COUNT(*) as count
                FROM data_quality_issues dqi
                JOIN predictions p ON dqi.prediction_id = p.id
                WHERE p.timestamp >= ?
                GROUP BY issue_type
                ORDER BY count DESC
            ''', (start_date.isoformat(),))
            
            issues_by_type = dict(cursor.fetchall())
        
        return {
            'period_days': days,
            'total_predictions': stats[0] or 0,
            'avg_quality_score': round(stats[1] or 0, 2),
            'validation_pass_rate': round((stats[2] or 0) / max(stats[0] or 1, 1) * 100, 2),
            'avg_processing_time_ms': round(stats[3] or 0, 2),
            'issues_by_severity': issues_by_severity,
            'issues_by_type': issues_by_type
        }
    
    def export_predictions(self, 
                          output_file: str = None,
                          format: str = 'csv',
                          start_date: datetime = None,
                          end_date: datetime = None) -> str:
        """
        Export predictions to file.
        
        Args:
            output_file (str): Output file path
            format (str): Export format ('csv', 'json', 'excel')
            start_date (datetime): Start date filter
            end_date (datetime): End date filter
            
        Returns:
            str: Path to exported file
        """
        df = self.get_prediction_history(
            limit=10000,  # Large limit for export
            start_date=start_date,
            end_date=end_date
        )
        
        if output_file is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            output_file = f"logs/predictions_export_{timestamp}.{format}"
        
        if format.lower() == 'csv':
            df.to_csv(output_file, index=False)
        elif format.lower() == 'json':
            df.to_json(output_file, orient='records', indent=2)
        elif format.lower() == 'excel':
            df.to_excel(output_file, index=False)
        else:
            raise ValueError(f"Unsupported format: {format}")
            
        return output_file
    
    def _get_or_create_session_id(self) -> str:
        """Get or create session ID."""
        if 'session_id' not in st.session_state:
            session_id = str(uuid.uuid4())
            st.session_state.session_id = session_id
            
            # Create session record
            with sqlite3.connect(self.db_path) as conn:
                cursor = conn.cursor()
                cursor.execute('''
                    INSERT INTO user_sessions (session_id, user_agent, ip_address)
                    VALUES (?, ?, ?)
                ''', (session_id, "Streamlit", "localhost"))
                conn.commit()
                
        return st.session_state.session_id
    
    def _get_user_id(self) -> str:
        """Get user ID (placeholder for future authentication)."""
        return "anonymous"
    
    def _update_session_count(self, session_id: str):
        """Update prediction count for session."""
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute('''
                UPDATE user_sessions 
                SET total_predictions = total_predictions + 1,
                    end_time = CURRENT_TIMESTAMP
                WHERE session_id = ?
            ''', (session_id,))
            conn.commit()
    
    def _generate_model_hash(self, metadata: Dict) -> str:
        """Generate hash for model version tracking."""
        model_string = json.dumps(metadata, sort_keys=True)
        return hashlib.md5(model_string.encode()).hexdigest()
    
    def cleanup_old_logs(self, days_to_keep: int = 90):
        """
        Clean up old log entries.
        
        Args:
            days_to_keep (int): Number of days to keep
        """
        cutoff_date = datetime.now() - timedelta(days=days_to_keep)
        
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            
            # Delete old predictions and related data
            cursor.execute('''
                DELETE FROM data_quality_issues 
                WHERE prediction_id IN (
                    SELECT id FROM predictions WHERE timestamp < ?
                )
            ''', (cutoff_date.isoformat(),))
            
            cursor.execute('''
                DELETE FROM predictions WHERE timestamp < ?
            ''', (cutoff_date.isoformat(),))
            
            cursor.execute('''
                DELETE FROM model_performance WHERE timestamp < ?
            ''', (cutoff_date.isoformat(),))
            
            cursor.execute('''
                DELETE FROM user_sessions WHERE start_time < ?
            ''', (cutoff_date.isoformat(),))
            
            conn.commit()
            
        # Vacuum database to reclaim space
        with sqlite3.connect(self.db_path) as conn:
            conn.execute('VACUUM')


# Global logger instance
_logger_instance = None

def get_prediction_logger() -> PredictionLogger:
    """Get singleton prediction logger instance."""
    global _logger_instance
    if _logger_instance is None:
        _logger_instance = PredictionLogger()
    return _logger_instance
