"""
Deployment utilities for the Heat Exchanger Fouling Prediction system.

This module provides utilities for model deployment, data processing,
and API integration.
"""

import os
import pickle
import pandas as pd
import numpy as np
import json
from typing import Dict, List, Tuple, Optional, Any
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class ModelDeployment:
    """
    Model deployment utilities for production environment.
    """
    
    def __init__(self, models_dir: str = "models"):
        """
        Initialize deployment utilities.
        
        Args:
            models_dir: Directory containing trained models
        """
        self.models_dir = models_dir
        self.models = {}
        self.preprocessing = None
        self.load_models()
    
    def load_models(self):
        """Load all available trained models."""
        model_files = [
            'random_forest_regression.pkl',
            'random_forest_classification.pkl',
            'svm_regression.pkl',
            'svm_classification.pkl',
            'xgboost_regression.pkl',
            'xgboost_classification.pkl'
        ]
        
        for model_file in model_files:
            model_path = os.path.join(self.models_dir, model_file)
            if os.path.exists(model_path):
                try:
                    with open(model_path, 'rb') as f:
                        model_data = pickle.load(f)
                    
                    model_key = model_file.replace('.pkl', '')
                    self.models[model_key] = model_data
                    logger.info(f"Loaded model: {model_key}")
                    
                except Exception as e:
                    logger.error(f"Error loading model {model_file}: {str(e)}")
        
        # Load preprocessing artifacts
        preprocessing_path = os.path.join(self.models_dir, 'preprocessing_artifacts.pkl')
        if os.path.exists(preprocessing_path):
            try:
                with open(preprocessing_path, 'rb') as f:
                    self.preprocessing = pickle.load(f)
                logger.info("Loaded preprocessing artifacts")
            except Exception as e:
                logger.error(f"Error loading preprocessing artifacts: {str(e)}")
    
    def predict(self, 
                input_data: pd.DataFrame, 
                model_type: str = 'regression',
                algorithm: str = 'random_forest') -> Tuple[Optional[np.ndarray], Optional[Dict]]:
        """
        Make predictions using specified model.
        
        Args:
            input_data: Input features as DataFrame
            model_type: 'regression' or 'classification'
            algorithm: 'random_forest', 'svm', or 'xgboost'
        
        Returns:
            Tuple of (predictions, model_info)
        """
        model_key = f"{algorithm}_{model_type}"
        
        if model_key not in self.models:
            logger.error(f"Model not available: {model_key}")
            return None, None
        
        try:
            model_data = self.models[model_key]
            model = model_data['model']
            feature_names = model_data['feature_names']
            
            # Prepare input data
            available_features = [f for f in feature_names if f in input_data.columns]
            if len(available_features) < len(feature_names):
                logger.warning(f"Missing features. Using {len(available_features)}/{len(feature_names)} features")
            
            X = input_data[available_features]
            
            # Apply preprocessing if needed
            if model_data.get('use_scaled', False) and self.preprocessing:
                scaler = self.preprocessing['scaler']
                X_processed = pd.DataFrame(
                    scaler.transform(X), 
                    columns=X.columns, 
                    index=X.index
                )
            else:
                X_processed = X
            
            # Make predictions
            predictions = model.predict(X_processed)
            
            # Get prediction probabilities for classification
            prediction_info = {
                'model_type': model_type,
                'algorithm': algorithm,
                'feature_count': len(available_features),
                'sample_count': len(predictions)
            }
            
            if model_type == 'classification' and hasattr(model, 'predict_proba'):
                probabilities = model.predict_proba(X_processed)
                prediction_info['probabilities'] = probabilities
            
            if hasattr(model, 'feature_importances_'):
                prediction_info['feature_importances'] = dict(
                    zip(available_features, model.feature_importances_)
                )
            
            return predictions, prediction_info
            
        except Exception as e:
            logger.error(f"Error making predictions: {str(e)}")
            return None, None
    
    def get_model_performance(self, model_type: str = 'regression', algorithm: str = 'random_forest') -> Optional[Dict]:
        """Get model performance metrics."""
        model_key = f"{algorithm}_{model_type}"
        
        if model_key not in self.models:
            return None
        
        model_data = self.models[model_key]
        return model_data.get('performance_metrics', {})
    
    def list_available_models(self) -> List[str]:
        """List all available models."""
        return list(self.models.keys())

class DataProcessor:
    """
    Data processing utilities for heat exchanger data.
    """
    
    @staticmethod
    def calculate_derived_features(df: pd.DataFrame) -> pd.DataFrame:
        """
        Calculate derived features from basic process variables.
        
        Args:
            df: DataFrame with basic process variables
            
        Returns:
            DataFrame with additional derived features
        """
        df = df.copy()
        
        # Physical constants
        cp_hot = 2500   # J/(kg·K) - typical for process fluids
        cp_cold = 4200  # J/(kg·K) - water
        
        # Heat transfer calculations
        Q_actual = df['flow_rate_hot'] * cp_hot * (df['inlet_temp_hot'] - df['outlet_temp_hot'])
        C_hot = df['flow_rate_hot'] * cp_hot
        C_cold = df['flow_rate_cold'] * cp_cold
        C_min = np.minimum(C_hot, C_cold)
        Q_max = C_min * (df['inlet_temp_hot'] - df['inlet_temp_cold'])
        
        # Thermal efficiency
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
        df['pressure_drop_hot'] = df['inlet_pressure_hot'] - df['outlet_pressure_hot']
        df['pressure_drop_cold'] = df['inlet_pressure_cold'] - df['outlet_pressure_cold']
        df['total_pressure_drop'] = df['pressure_drop_hot'] + df['pressure_drop_cold']
        
        # Temperature differences
        df['temp_rise_cold'] = df['outlet_temp_cold'] - df['inlet_temp_cold']
        df['temp_drop_hot'] = df['inlet_temp_hot'] - df['outlet_temp_hot']
        df['temp_approach'] = df['outlet_temp_hot'] - df['inlet_temp_cold']
        
        # Flow and operational features
        df['flow_ratio'] = df['flow_rate_hot'] / df['flow_rate_cold']
        df['operating_time_log'] = np.log1p(df['operating_time'])
        df['operating_time_sqrt'] = np.sqrt(df['operating_time'])
        
        # Average temperatures
        df['avg_temp_hot'] = (df['inlet_temp_hot'] + df['outlet_temp_hot']) / 2
        df['avg_temp_cold'] = (df['inlet_temp_cold'] + df['outlet_temp_cold']) / 2
        
        return df
    
    @staticmethod
    def validate_input_data(df: pd.DataFrame) -> Tuple[bool, List[str]]:
        """
        Validate input data for heat exchanger predictions.
        
        Args:
            df: Input DataFrame
            
        Returns:
            Tuple of (is_valid, error_messages)
        """
        required_columns = [
            'inlet_temp_hot', 'outlet_temp_hot', 'inlet_temp_cold', 'outlet_temp_cold',
            'inlet_pressure_hot', 'outlet_pressure_hot', 'inlet_pressure_cold', 'outlet_pressure_cold',
            'flow_rate_hot', 'flow_rate_cold', 'operating_time'
        ]
        
        errors = []
        
        # Check required columns
        missing_columns = [col for col in required_columns if col not in df.columns]
        if missing_columns:
            errors.append(f"Missing required columns: {missing_columns}")
        
        # Check data types
        numeric_columns = [col for col in required_columns if col in df.columns]
        for col in numeric_columns:
            if not pd.api.types.is_numeric_dtype(df[col]):
                errors.append(f"Column '{col}' must be numeric")
        
        # Check value ranges
        if 'inlet_temp_hot' in df.columns:
            if (df['inlet_temp_hot'] < 50).any() or (df['inlet_temp_hot'] > 300).any():
                errors.append("Hot inlet temperature should be between 50-300°C")
        
        if 'inlet_temp_cold' in df.columns:
            if (df['inlet_temp_cold'] < 0).any() or (df['inlet_temp_cold'] > 100).any():
                errors.append("Cold inlet temperature should be between 0-100°C")
        
        if 'flow_rate_hot' in df.columns and 'flow_rate_cold' in df.columns:
            if (df['flow_rate_hot'] <= 0).any() or (df['flow_rate_cold'] <= 0).any():
                errors.append("Flow rates must be positive")
        
        if 'operating_time' in df.columns:
            if (df['operating_time'] < 0).any():
                errors.append("Operating time cannot be negative")
        
        # Check temperature differences
        if all(col in df.columns for col in ['inlet_temp_hot', 'outlet_temp_hot']):
            if (df['inlet_temp_hot'] <= df['outlet_temp_hot']).any():
                errors.append("Hot inlet temperature should be higher than hot outlet temperature")
        
        if all(col in df.columns for col in ['inlet_temp_cold', 'outlet_temp_cold']):
            if (df['inlet_temp_cold'] >= df['outlet_temp_cold']).any():
                errors.append("Cold inlet temperature should be lower than cold outlet temperature")
        
        return len(errors) == 0, errors

class MaintenanceRecommendations:
    """
    Generate maintenance recommendations based on fouling predictions.
    """
    
    @staticmethod
    def get_recommendation(fouling_factor: float, 
                         threshold: float = 0.0002,
                         operating_time: float = None) -> Dict[str, Any]:
        """
        Get maintenance recommendation based on fouling factor.
        
        Args:
            fouling_factor: Predicted fouling factor
            threshold: Critical fouling threshold
            operating_time: Current operating time since last cleaning
            
        Returns:
            Dictionary with recommendation details
        """
        percentage_of_threshold = (fouling_factor / threshold) * 100
        
        # Determine status and urgency
        if fouling_factor > threshold * 1.5:
            status = "CRITICAL"
            urgency = "IMMEDIATE"
            message = "🚨 Immediate maintenance required. Heat exchanger severely fouled."
            color = "red"
            recommended_action = "Stop operation and clean heat exchanger immediately"
            
        elif fouling_factor > threshold:
            status = "WARNING"
            urgency = "HIGH"
            message = "⚠️ Maintenance recommended. Fouling above critical threshold."
            color = "orange"
            recommended_action = "Schedule maintenance within 24-48 hours"
            
        elif fouling_factor > threshold * 0.7:
            status = "CAUTION"
            urgency = "MEDIUM"
            message = "⚡ Monitor closely. Fouling approaching critical level."
            color = "yellow"
            recommended_action = "Increase monitoring frequency, plan maintenance"
            
        else:
            status = "NORMAL"
            urgency = "LOW"
            message = "✅ Heat exchanger operating normally."
            color = "green"
            recommended_action = "Continue normal operation"
        
        # Estimate time to critical fouling (simplified linear extrapolation)
        time_to_critical = None
        if operating_time and fouling_factor < threshold:
            fouling_rate = fouling_factor / max(operating_time, 1)
            remaining_fouling = threshold - fouling_factor
            time_to_critical = remaining_fouling / max(fouling_rate, 1e-10)
        
        return {
            'status': status,
            'urgency': urgency,
            'message': message,
            'color': color,
            'fouling_factor': fouling_factor,
            'threshold': threshold,
            'percentage_of_threshold': percentage_of_threshold,
            'recommended_action': recommended_action,
            'time_to_critical_hours': time_to_critical,
            'efficiency_impact': max(0, min(50, percentage_of_threshold - 50))  # Estimated efficiency loss %
        }
    
    @staticmethod
    def batch_recommendations(fouling_factors: np.ndarray, 
                            threshold: float = 0.0002) -> pd.DataFrame:
        """
        Generate batch recommendations for multiple predictions.
        
        Args:
            fouling_factors: Array of fouling factor predictions
            threshold: Critical fouling threshold
            
        Returns:
            DataFrame with recommendations for each sample
        """
        recommendations = []
        
        for i, fouling_factor in enumerate(fouling_factors):
            rec = MaintenanceRecommendations.get_recommendation(fouling_factor, threshold)
            rec['sample_id'] = i
            recommendations.append(rec)
        
        return pd.DataFrame(recommendations)

class ConfigManager:
    """
    Configuration management for deployment settings.
    """
    
    DEFAULT_CONFIG = {
        'models': {
            'default_algorithm': 'random_forest',
            'default_threshold': 0.0002,
            'enable_xgboost': True
        },
        'data': {
            'max_batch_size': 1000,
            'required_features': [
                'inlet_temp_hot', 'outlet_temp_hot', 'inlet_temp_cold', 'outlet_temp_cold',
                'inlet_pressure_hot', 'outlet_pressure_hot', 'inlet_pressure_cold', 'outlet_pressure_cold',
                'flow_rate_hot', 'flow_rate_cold', 'operating_time'
            ]
        },
        'api': {
            'timeout': 30,
            'max_retries': 3
        }
    }
    
    def __init__(self, config_path: str = "config.json"):
        """
        Initialize configuration manager.
        
        Args:
            config_path: Path to configuration file
        """
        self.config_path = config_path
        self.config = self.load_config()
    
    def load_config(self) -> Dict:
        """Load configuration from file or use defaults."""
        if os.path.exists(self.config_path):
            try:
                with open(self.config_path, 'r') as f:
                    config = json.load(f)
                # Merge with defaults
                return {**self.DEFAULT_CONFIG, **config}
            except Exception as e:
                logger.warning(f"Error loading config file: {str(e)}. Using defaults.")
        
        return self.DEFAULT_CONFIG.copy()
    
    def save_config(self):
        """Save current configuration to file."""
        try:
            with open(self.config_path, 'w') as f:
                json.dump(self.config, f, indent=2)
        except Exception as e:
            logger.error(f"Error saving config file: {str(e)}")
    
    def get(self, key_path: str, default=None):
        """
        Get configuration value using dot notation.
        
        Args:
            key_path: Dot-separated key path (e.g., 'models.default_algorithm')
            default: Default value if key not found
            
        Returns:
            Configuration value
        """
        keys = key_path.split('.')
        value = self.config
        
        try:
            for key in keys:
                value = value[key]
            return value
        except (KeyError, TypeError):
            return default
    
    def set(self, key_path: str, value):
        """
        Set configuration value using dot notation.
        
        Args:
            key_path: Dot-separated key path
            value: Value to set
        """
        keys = key_path.split('.')
        config = self.config
        
        for key in keys[:-1]:
            if key not in config:
                config[key] = {}
            config = config[key]
        
        config[keys[-1]] = value
