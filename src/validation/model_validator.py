"""
Model Validation and Cross-Validation Module for Heat Exchanger Fouling Prediction

This module provides comprehensive model validation capabilities including:
- K-fold cross-validation with detailed metrics
- Prediction uncertainty estimation
- Bootstrap confidence intervals
- Model performance comparison and reporting

Author: Heat Exchanger ML System - Enhanced Edition
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import cross_val_score, cross_validate, KFold, StratifiedKFold
from sklearn.metrics import (
    mean_squared_error, mean_absolute_error, r2_score,
    accuracy_score, precision_score, recall_score, f1_score,
    classification_report, confusion_matrix
)
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.base import clone
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import streamlit as st
from typing import Dict, List, Tuple, Optional
import warnings
warnings.filterwarnings('ignore')


class ModelValidator:
    """
    Comprehensive model validation system with cross-validation and uncertainty estimation.
    """
    
    def __init__(self, n_folds=5, random_state=42):
        """
        Initialize the model validator.
        
        Args:
            n_folds (int): Number of folds for cross-validation
            random_state (int): Random state for reproducibility
        """
        self.n_folds = n_folds
        self.random_state = random_state
        self.validation_results = {}
        
    def validate_regression_model(self, model, X, y, feature_names=None) -> Dict:
        """
        Perform comprehensive validation for regression models.
        
        Args:
            model: Trained regression model
            X (array-like): Feature matrix
            y (array-like): Target values
            feature_names (list): Feature names for reporting
            
        Returns:
            dict: Comprehensive validation results
        """
        kf = KFold(n_splits=self.n_folds, shuffle=True, random_state=self.random_state)
        
        # Define scoring metrics
        scoring = ['neg_mean_squared_error', 'neg_mean_absolute_error', 'r2']
        
        # Perform cross-validation
        cv_results = cross_validate(
            model, X, y, cv=kf, scoring=scoring, 
            return_train_score=True, return_estimator=True
        )
        
        # Calculate statistics
        results = {
            'model_type': 'regression',
            'n_folds': self.n_folds,
            'n_samples': len(X),
            'n_features': X.shape[1] if hasattr(X, 'shape') else len(X[0]),
            'feature_names': feature_names or [f'Feature_{i}' for i in range(X.shape[1])],
            
            # Cross-validation metrics
            'cv_metrics': {
                'mse': {
                    'mean': float(-np.mean(cv_results['test_neg_mean_squared_error'])),
                    'std': float(np.std(cv_results['test_neg_mean_squared_error'])),
                    'scores': [-score for score in cv_results['test_neg_mean_squared_error']]
                },
                'mae': {
                    'mean': float(-np.mean(cv_results['test_neg_mean_absolute_error'])),
                    'std': float(np.std(cv_results['test_neg_mean_absolute_error'])),
                    'scores': [-score for score in cv_results['test_neg_mean_absolute_error']]
                },
                'r2': {
                    'mean': float(np.mean(cv_results['test_r2'])),
                    'std': float(np.std(cv_results['test_r2'])),
                    'scores': [score for score in cv_results['test_r2']]
                }
            },
            
            # Training metrics for comparison
            'train_metrics': {
                'mse': {
                    'mean': float(-np.mean(cv_results['train_neg_mean_squared_error'])),
                    'std': float(np.std(cv_results['train_neg_mean_squared_error']))
                },
                'mae': {
                    'mean': float(-np.mean(cv_results['train_neg_mean_absolute_error'])),
                    'std': float(np.std(cv_results['train_neg_mean_absolute_error']))
                },
                'r2': {
                    'mean': float(np.mean(cv_results['train_r2'])),
                    'std': float(np.std(cv_results['train_r2']))
                }
            },
            
            # Fold-specific estimators for uncertainty estimation
            'cv_estimators': cv_results['estimator']
        }
        
        # Calculate additional metrics
        results['performance_summary'] = self._create_performance_summary(results, 'regression')
        
        return results
    
    def validate_classification_model(self, model, X, y, feature_names=None) -> Dict:
        """
        Perform comprehensive validation for classification models.
        
        Args:
            model: Trained classification model
            X (array-like): Feature matrix
            y (array-like): Target labels
            feature_names (list): Feature names for reporting
            
        Returns:
            dict: Comprehensive validation results
        """
        # Use stratified K-fold for classification
        skf = StratifiedKFold(n_splits=self.n_folds, shuffle=True, random_state=self.random_state)
        
        # Define scoring metrics
        scoring = ['accuracy', 'precision', 'recall', 'f1']
        
        # Perform cross-validation
        cv_results = cross_validate(
            model, X, y, cv=skf, scoring=scoring,
            return_train_score=True, return_estimator=True
        )
        
        # Calculate statistics
        results = {
            'model_type': 'classification',
            'n_folds': self.n_folds,
            'n_samples': len(X),
            'n_features': X.shape[1] if hasattr(X, 'shape') else len(X[0]),
            'feature_names': feature_names or [f'Feature_{i}' for i in range(X.shape[1])],
            'n_classes': len(np.unique(y)),
            'class_distribution': dict(zip(*np.unique(y, return_counts=True))),
            
            # Cross-validation metrics
            'cv_metrics': {
                'accuracy': {
                    'mean': float(np.mean(cv_results['test_accuracy'])),
                    'std': float(np.std(cv_results['test_accuracy'])),
                    'scores': [score for score in cv_results['test_accuracy']]
                },
                'precision': {
                    'mean': float(np.mean(cv_results['test_precision'])),
                    'std': float(np.std(cv_results['test_precision'])),
                    'scores': [score for score in cv_results['test_precision']]
                },
                'recall': {
                    'mean': float(np.mean(cv_results['test_recall'])),
                    'std': float(np.std(cv_results['test_recall'])),
                    'scores': [score for score in cv_results['test_recall']]
                },
                'f1': {
                    'mean': float(np.mean(cv_results['test_f1'])),
                    'std': float(np.std(cv_results['test_f1'])),
                    'scores': [score for score in cv_results['test_f1']]
                }
            },
            
            # Training metrics for comparison
            'train_metrics': {
                'accuracy': {
                    'mean': float(np.mean(cv_results['train_accuracy'])),
                    'std': float(np.std(cv_results['train_accuracy']))
                },
                'precision': {
                    'mean': float(np.mean(cv_results['train_precision'])),
                    'std': float(np.std(cv_results['train_precision']))
                },
                'recall': {
                    'mean': float(np.mean(cv_results['train_recall'])),
                    'std': float(np.std(cv_results['train_recall']))
                },
                'f1': {
                    'mean': float(np.mean(cv_results['train_f1'])),
                    'std': float(np.std(cv_results['train_f1']))
                }
            },
            
            # Fold-specific estimators
            'cv_estimators': cv_results['estimator']
        }
        
        # Calculate additional metrics
        results['performance_summary'] = self._create_performance_summary(results, 'classification')
        
        return results
    
    def _create_performance_summary(self, results: Dict, model_type: str) -> Dict:
        """Create a performance summary with key insights."""
        summary = {
            'model_reliability': 'Good',  # Will be determined by metrics
            'overfitting_detected': False,
            'recommendations': []
        }
        
        if model_type == 'regression':
            test_r2 = results['cv_metrics']['r2']['mean']
            train_r2 = results['train_metrics']['r2']['mean']
            r2_std = results['cv_metrics']['r2']['std']
            
            # Assess model reliability
            if test_r2 > 0.8 and r2_std < 0.1:
                summary['model_reliability'] = 'Excellent'
            elif test_r2 > 0.6 and r2_std < 0.15:
                summary['model_reliability'] = 'Good'
            elif test_r2 > 0.4:
                summary['model_reliability'] = 'Fair'
            else:
                summary['model_reliability'] = 'Poor'
                
            # Check for overfitting
            if (train_r2 - test_r2) > 0.2:
                summary['overfitting_detected'] = True
                summary['recommendations'].append(
                    "Significant overfitting detected. Consider regularization or more data."
                )
                
            # High variance check
            if r2_std > 0.2:
                summary['recommendations'].append(
                    "High variance in cross-validation scores. Model may be unstable."
                )
                
        elif model_type == 'classification':
            test_f1 = results['cv_metrics']['f1']['mean']
            train_f1 = results['train_metrics']['f1']['mean']
            f1_std = results['cv_metrics']['f1']['std']
            
            # Assess model reliability
            if test_f1 > 0.9 and f1_std < 0.05:
                summary['model_reliability'] = 'Excellent'
            elif test_f1 > 0.8 and f1_std < 0.1:
                summary['model_reliability'] = 'Good'
            elif test_f1 > 0.7:
                summary['model_reliability'] = 'Fair'
            else:
                summary['model_reliability'] = 'Poor'
                
            # Check for overfitting
            if (train_f1 - test_f1) > 0.15:
                summary['overfitting_detected'] = True
                summary['recommendations'].append(
                    "Overfitting detected. Consider regularization or more data."
                )
                
            # High variance check
            if f1_std > 0.15:
                summary['recommendations'].append(
                    "High variance in cross-validation scores. Model may be unstable."
                )
        
        return summary
    
    def estimate_prediction_uncertainty(self, cv_estimators, X, confidence_level=0.95):
        """
        Estimate prediction uncertainty using cross-validation estimators.
        
        Args:
            cv_estimators: List of trained estimators from CV
            X (array-like): Input features for prediction
            confidence_level (float): Confidence level for intervals
            
        Returns:
            dict: Uncertainty estimates including confidence intervals
        """
        # Generate predictions from all CV estimators
        predictions = np.array([estimator.predict(X) for estimator in cv_estimators])
        
        # Calculate statistics
        mean_pred = np.mean(predictions, axis=0)
        std_pred = np.std(predictions, axis=0)
        
        # Calculate confidence intervals
        alpha = 1 - confidence_level
        lower_percentile = (alpha / 2) * 100
        upper_percentile = (1 - alpha / 2) * 100
        
        lower_bound = np.percentile(predictions, lower_percentile, axis=0)
        upper_bound = np.percentile(predictions, upper_percentile, axis=0)
        
        return {
            'mean_prediction': mean_pred,
            'std_prediction': std_pred,
            'confidence_level': confidence_level,
            'lower_bound': lower_bound,
            'upper_bound': upper_bound,
            'prediction_interval_width': upper_bound - lower_bound,
            'all_predictions': predictions
        }
    
    def create_validation_plots(self, validation_results):
        """
        Create comprehensive validation visualization plots.
        
        Args:
            validation_results (dict): Results from model validation
            
        Returns:
            dict: Dictionary of plotly figures
        """
        plots = {}
        model_type = validation_results['model_type']
        
        # 1. Cross-validation scores plot
        plots['cv_scores'] = self._create_cv_scores_plot(validation_results)
        
        # 2. Metric comparison plot (train vs test)
        plots['train_test_comparison'] = self._create_train_test_comparison_plot(validation_results)
        
        # 3. Performance distribution plot
        plots['performance_distribution'] = self._create_performance_distribution_plot(validation_results)
        
        return plots
    
    def _create_cv_scores_plot(self, results):
        """Create cross-validation scores visualization."""
        model_type = results['model_type']
        
        if model_type == 'regression':
            metrics = ['mse', 'mae', 'r2']
            titles = ['Mean Squared Error', 'Mean Absolute Error', 'R² Score']
        else:
            metrics = ['accuracy', 'precision', 'recall', 'f1']
            titles = ['Accuracy', 'Precision', 'Recall', 'F1 Score']
        
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=titles,
            specs=[[{"secondary_y": False}, {"secondary_y": False}],
                   [{"secondary_y": False}, {"secondary_y": False}]]
        )
        
        for i, (metric, title) in enumerate(zip(metrics, titles)):
            row = (i // 2) + 1
            col = (i % 2) + 1
            
            scores = results['cv_metrics'][metric]['scores']
            folds = list(range(1, len(scores) + 1))
            
            # Add line plot for scores across folds
            fig.add_trace(
                go.Scatter(
                    x=folds, y=scores,
                    mode='lines+markers',
                    name=metric.upper(),
                    line=dict(width=3),
                    marker=dict(size=8)
                ),
                row=row, col=col
            )
            
            # Add mean line
            mean_val = results['cv_metrics'][metric]['mean']
            fig.add_hline(
                y=mean_val,
                line_dash="dash",
                line_color="red",
                annotation_text=f"Mean: {mean_val:.3f}",
                row=row, col=col
            )
        
        fig.update_layout(
            title="Cross-Validation Performance Across Folds",
            height=600,
            showlegend=False
        )
        
        return fig
    
    def _create_train_test_comparison_plot(self, results):
        """Create train vs test performance comparison."""
        model_type = results['model_type']
        
        if model_type == 'regression':
            metrics = ['mse', 'mae', 'r2']
        else:
            metrics = ['accuracy', 'precision', 'recall', 'f1']
        
        train_scores = [results['train_metrics'][m]['mean'] for m in metrics]
        test_scores = [results['cv_metrics'][m]['mean'] for m in metrics]
        
        fig = go.Figure()
        
        x_pos = np.arange(len(metrics))
        
        fig.add_trace(go.Bar(
            x=metrics,
            y=train_scores,
            name='Training',
            marker_color='lightblue',
            text=[f"{score:.3f}" for score in train_scores],
            textposition='auto'
        ))
        
        fig.add_trace(go.Bar(
            x=metrics,
            y=test_scores,
            name='Cross-Validation',
            marker_color='lightcoral',
            text=[f"{score:.3f}" for score in test_scores],
            textposition='auto'
        ))
        
        fig.update_layout(
            title="Training vs Cross-Validation Performance",
            xaxis_title="Metrics",
            yaxis_title="Score",
            barmode='group',
            height=400
        )
        
        return fig
    
    def _create_performance_distribution_plot(self, results):
        """Create performance distribution visualization."""
        model_type = results['model_type']
        
        # Choose primary metric
        if model_type == 'regression':
            primary_metric = 'r2'
            metric_name = 'R² Score'
        else:
            primary_metric = 'f1'
            metric_name = 'F1 Score'
        
        scores = results['cv_metrics'][primary_metric]['scores']
        
        fig = go.Figure()
        
        # Histogram
        fig.add_trace(go.Histogram(
            x=scores,
            nbinsx=max(3, len(scores)//2),
            name='Distribution',
            opacity=0.7,
            marker_color='lightblue'
        ))
        
        # Add mean line
        mean_val = results['cv_metrics'][primary_metric]['mean']
        fig.add_vline(
            x=mean_val,
            line_dash="dash",
            line_color="red",
            annotation_text=f"Mean: {mean_val:.3f}"
        )
        
        # Add std annotation
        std_val = results['cv_metrics'][primary_metric]['std']
        fig.add_annotation(
            x=mean_val + std_val,
            y=max([1, len(scores)//3]),
            text=f"Std: {std_val:.3f}",
            showarrow=True,
            arrowhead=2
        )
        
        fig.update_layout(
            title=f"{metric_name} Distribution Across CV Folds",
            xaxis_title=metric_name,
            yaxis_title="Frequency",
            height=400
        )
        
        return fig
    
    def generate_validation_report(self, model, X, y, model_name="Model", feature_names=None):
        """
        Generate a comprehensive validation report.
        
        Args:
            model: Trained model to validate
            X: Feature matrix
            y: Target values
            model_name (str): Name of the model for reporting
            feature_names (list): Feature names
            
        Returns:
            dict: Comprehensive validation report
        """
        # Determine model type
        is_classifier = hasattr(model, 'predict_proba') or 'Classifier' in str(type(model))
        
        if is_classifier:
            validation_results = self.validate_classification_model(model, X, y, feature_names)
        else:
            validation_results = self.validate_regression_model(model, X, y, feature_names)
        
        # Generate uncertainty estimates
        uncertainty_results = self.estimate_prediction_uncertainty(
            validation_results['cv_estimators'], X[:10]  # Sample for demo
        )
        
        # Create plots
        plots = self.create_validation_plots(validation_results)
        
        # Compile final report
        report = {
            'model_name': model_name,
            'validation_results': validation_results,
            'uncertainty_estimates': uncertainty_results,
            'plots': plots,
            'summary': {
                'model_type': validation_results['model_type'],
                'n_folds': validation_results['n_folds'],
                'reliability': validation_results['performance_summary']['model_reliability'],
                'overfitting': validation_results['performance_summary']['overfitting_detected'],
                'recommendations': validation_results['performance_summary']['recommendations']
            }
        }
        
        return report


def validate_all_models(models_dir="models", data_X=None, data_y=None):
    """
    Validate all models in the models directory.
    
    Args:
        models_dir (str): Directory containing model files
        data_X: Feature matrix for validation
        data_y: Target values for validation
        
    Returns:
        dict: Validation results for all models
    """
    import os
    import pickle
    
    validator = ModelValidator()
    all_results = {}
    
    # Load all model files
    model_files = [f for f in os.listdir(models_dir) if f.endswith('.pkl') and 'preprocessing' not in f]
    
    for model_file in model_files:
        try:
            model_path = os.path.join(models_dir, model_file)
            with open(model_path, 'rb') as f:
                model_data = pickle.load(f)
                
            model = model_data['model']
            model_name = model_file.replace('.pkl', '')
            feature_names = model_data.get('feature_names', None)
            
            # Validate model
            report = validator.generate_validation_report(
                model, data_X, data_y, model_name, feature_names
            )
            
            all_results[model_name] = report
            
        except Exception as e:
            st.warning(f"Could not validate model {model_file}: {e}")
            
    return all_results
