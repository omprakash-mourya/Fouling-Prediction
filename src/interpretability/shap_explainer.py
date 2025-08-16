"""
SHAP-based Model Interpretability for Heat Exchanger Fouling Prediction

This module provides comprehensive model explanation capabilities using SHAP
(SHapley Additive exPlanations) for understanding feature importance and 
prediction reasoning in fouling prediction models.

Features:
- Individual prediction explanations (force plots)
- Feature importance summary plots
- Batch explanation analysis
- Interactive visualizations for Streamlit dashboard

Author: Heat Exchanger ML System - Enhanced Edition
"""

import shap
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st
import pickle
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.svm import SVR, SVC
import warnings
warnings.filterwarnings('ignore')


class FoulingExplainer:
    """
    SHAP-based explainer for heat exchanger fouling prediction models.
    
    Provides comprehensive interpretability features including feature importance,
    individual prediction explanations, and batch analysis capabilities.
    """
    
    def __init__(self, model, model_type='regression', feature_names=None, max_display=12):
        """
        Initialize the SHAP explainer for a given model.
        
        Args:
            model: Trained sklearn model (RandomForest or SVM)
            model_type (str): 'regression' or 'classification'  
            feature_names (list): Names of input features
            max_display (int): Maximum features to display in plots
        """
        self.model = model
        self.model_type = model_type
        self.feature_names = feature_names or [f'Feature_{i}' for i in range(model.n_features_in_)]
        self.max_display = max_display
        self.explainer = None
        self._initialize_explainer()
        
    def _initialize_explainer(self):
        """Initialize appropriate SHAP explainer based on model type."""
        try:
            if isinstance(self.model, (RandomForestRegressor, RandomForestClassifier)):
                # Use TreeExplainer for tree-based models
                self.explainer = shap.TreeExplainer(self.model)
                self.explainer_type = "tree"
            else:
                # Use KernelExplainer for other models (like SVM)
                # Create a small sample for KernelExplainer background
                background = np.random.normal(0, 1, (50, len(self.feature_names)))
                self.explainer = shap.KernelExplainer(self.model.predict, background)
                self.explainer_type = "kernel"
                
        except Exception as e:
            st.warning(f"Could not initialize SHAP explainer: {e}")
            self.explainer = None
            
    def explain_prediction(self, X, return_values=False):
        """
        Generate SHAP explanations for given input(s).
        
        Args:
            X (array-like): Input features (single sample or batch)
            return_values (bool): Whether to return raw SHAP values
            
        Returns:
            dict: Explanation results including SHAP values and plots
        """
        if self.explainer is None:
            return {"error": "SHAP explainer not available"}
            
        try:
            # Ensure X is 2D
            if len(X.shape) == 1:
                X = X.reshape(1, -1)
                
            # Calculate SHAP values
            if self.explainer_type == "tree":
                shap_values = self.explainer.shap_values(X)
            else:
                shap_values = self.explainer.shap_values(X, nsamples=100)
                
            # For classification models, handle multi-class output
            if self.model_type == 'classification' and isinstance(shap_values, list):
                shap_values = shap_values[1]  # Use positive class explanations
                
            result = {
                "shap_values": shap_values,
                "feature_names": self.feature_names,
                "base_value": getattr(self.explainer, 'expected_value', 0),
                "predictions": self.model.predict(X)
            }
            
            # Add prediction probabilities for classification
            if self.model_type == 'classification' and hasattr(self.model, 'predict_proba'):
                result["prediction_probabilities"] = self.model.predict_proba(X)
                
            return result
            
        except Exception as e:
            return {"error": f"Error generating explanations: {e}"}
    
    def create_force_plot(self, X, index=0):
        """
        Create SHAP force plot for a single prediction.
        
        Args:
            X (array-like): Input features
            index (int): Index of sample to explain (for batch inputs)
            
        Returns:
            plotly.Figure: Interactive force plot
        """
        explanation = self.explain_prediction(X)
        
        if "error" in explanation:
            return None
            
        shap_values = explanation["shap_values"]
        if len(shap_values.shape) > 1:
            shap_values = shap_values[index]
            
        # Create horizontal bar plot showing feature contributions
        features = X[index] if len(X.shape) > 1 else X
        
        # Sort by absolute SHAP value
        feature_importance = list(zip(self.feature_names, shap_values, features))
        feature_importance.sort(key=lambda x: abs(x[1]), reverse=True)
        
        # Take top features
        top_features = feature_importance[:self.max_display]
        
        labels = [f"{name}<br>Value: {val:.3f}" for name, shap_val, val in top_features]
        shap_vals = [shap_val for name, shap_val, val in top_features]
        colors = ['red' if val < 0 else 'blue' for val in shap_vals]
        
        fig = go.Figure(go.Bar(
            y=labels,
            x=shap_vals,
            orientation='h',
            marker_color=colors,
            text=[f"{val:+.4f}" for val in shap_vals],
            textposition="outside"
        ))
        
        fig.update_layout(
            title=f"SHAP Force Plot - Prediction: {explanation['predictions'][index]:.4f}",
            xaxis_title="SHAP Value (Feature Contribution)",
            yaxis_title="Features",
            height=400 + len(top_features) * 25,
            showlegend=False
        )
        
        return fig
    
    def create_summary_plot(self, X, max_samples=100):
        """
        Create SHAP summary plot showing feature importance across multiple samples.
        
        Args:
            X (array-like): Input features (batch)
            max_samples (int): Maximum samples to use for summary
            
        Returns:
            plotly.Figure: Feature importance summary plot
        """
        if len(X) > max_samples:
            indices = np.random.choice(len(X), max_samples, replace=False)
            X_sample = X[indices]
        else:
            X_sample = X
            
        explanation = self.explain_prediction(X_sample)
        
        if "error" in explanation:
            return None
            
        shap_values = explanation["shap_values"]
        
        # Calculate mean absolute SHAP values for feature importance
        mean_abs_shap = np.mean(np.abs(shap_values), axis=0)
        
        # Create feature importance plot
        feature_importance = list(zip(self.feature_names, mean_abs_shap))
        feature_importance.sort(key=lambda x: x[1], reverse=True)
        
        top_features = feature_importance[:self.max_display]
        
        names = [item[0] for item in top_features]
        importance = [item[1] for item in top_features]
        
        fig = go.Figure(go.Bar(
            x=importance,
            y=names,
            orientation='h',
            marker_color='lightblue',
            text=[f"{val:.4f}" for val in importance],
            textposition="outside"
        ))
        
        fig.update_layout(
            title="Feature Importance (Mean |SHAP Value|)",
            xaxis_title="Mean Absolute SHAP Value",
            yaxis_title="Features",
            height=400 + len(top_features) * 25,
            yaxis={'categoryorder': 'total ascending'}
        )
        
        return fig
    
    def create_waterfall_plot(self, X, index=0):
        """
        Create waterfall plot showing step-by-step contribution to prediction.
        
        Args:
            X (array-like): Input features
            index (int): Index of sample to explain
            
        Returns:
            plotly.Figure: Waterfall plot
        """
        explanation = self.explain_prediction(X)
        
        if "error" in explanation:
            return None
            
        shap_values = explanation["shap_values"]
        if len(shap_values.shape) > 1:
            shap_values = shap_values[index]
            
        base_value = explanation["base_value"]
        if isinstance(base_value, np.ndarray):
            base_value = base_value[0] if len(base_value) > 0 else 0
            
        prediction = explanation["predictions"][index]
        
        # Sort features by SHAP value magnitude
        feature_contributions = list(zip(self.feature_names, shap_values))
        feature_contributions.sort(key=lambda x: abs(x[1]), reverse=True)
        
        # Take top features
        top_contributions = feature_contributions[:self.max_display]
        
        # Create waterfall data
        labels = ['Base Value'] + [name for name, _ in top_contributions] + ['Final Prediction']
        values = [base_value] + [shap_val for _, shap_val in top_contributions] + [prediction]
        
        # Calculate cumulative values for waterfall effect
        cumulative = [base_value]
        for _, shap_val in top_contributions:
            cumulative.append(cumulative[-1] + shap_val)
        cumulative.append(prediction)
        
        # Create waterfall plot
        fig = go.Figure()
        
        # Add bars for each contribution
        for i in range(1, len(labels) - 1):
            color = 'red' if values[i] < 0 else 'blue'
            fig.add_trace(go.Bar(
                x=[labels[i]],
                y=[abs(values[i])],
                base=[cumulative[i-1] if values[i] > 0 else cumulative[i]],
                marker_color=color,
                name=f"{values[i]:+.4f}",
                showlegend=False
            ))
        
        # Add base and final values
        fig.add_trace(go.Bar(
            x=[labels[0]],
            y=[values[0]],
            marker_color='gray',
            name=f"Base: {values[0]:.4f}",
            showlegend=False
        ))
        
        fig.add_trace(go.Bar(
            x=[labels[-1]],
            y=[values[-1]],
            marker_color='green',
            name=f"Final: {values[-1]:.4f}",
            showlegend=False
        ))
        
        fig.update_layout(
            title="Prediction Waterfall - Feature Contributions",
            xaxis_title="Features",
            yaxis_title="Contribution Value",
            height=500
        )
        
        return fig


def load_model_for_explanation(model_path):
    """
    Load a trained model and create explainer instance.
    
    Args:
        model_path (str): Path to pickled model file
        
    Returns:
        FoulingExplainer: Configured explainer instance
    """
    try:
        with open(model_path, 'rb') as f:
            model_data = pickle.load(f)
            
        model = model_data['model']
        model_type = model_data.get('model_type', 'regression')
        feature_names = model_data.get('feature_names', None)
        
        return FoulingExplainer(model, model_type, feature_names)
        
    except Exception as e:
        st.error(f"Error loading model for explanation: {e}")
        return None


def generate_explanation_report(explainer, X, y_true=None):
    """
    Generate comprehensive explanation report for a dataset.
    
    Args:
        explainer (FoulingExplainer): Configured explainer
        X (array-like): Input features
        y_true (array-like, optional): True labels for comparison
        
    Returns:
        dict: Comprehensive explanation report
    """
    report = {
        "model_type": explainer.model_type,
        "n_samples": len(X),
        "n_features": X.shape[1],
        "feature_names": explainer.feature_names
    }
    
    # Generate explanations
    explanation = explainer.explain_prediction(X)
    
    if "error" not in explanation:
        shap_values = explanation["shap_values"]
        
        # Feature importance statistics
        mean_abs_shap = np.mean(np.abs(shap_values), axis=0)
        report["feature_importance"] = dict(zip(explainer.feature_names, mean_abs_shap))
        report["most_important_feature"] = explainer.feature_names[np.argmax(mean_abs_shap)]
        report["least_important_feature"] = explainer.feature_names[np.argmin(mean_abs_shap)]
        
        # Prediction statistics
        predictions = explanation["predictions"]
        report["prediction_stats"] = {
            "mean": float(np.mean(predictions)),
            "std": float(np.std(predictions)),
            "min": float(np.min(predictions)),
            "max": float(np.max(predictions))
        }
        
        if y_true is not None:
            # Model performance with explanations
            if explainer.model_type == 'regression':
                mse = np.mean((predictions - y_true) ** 2)
                mae = np.mean(np.abs(predictions - y_true))
                report["performance"] = {"mse": float(mse), "mae": float(mae)}
            else:
                accuracy = np.mean(predictions == y_true)
                report["performance"] = {"accuracy": float(accuracy)}
                
    else:
        report["error"] = explanation["error"]
        
    return report
