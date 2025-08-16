"""
Model Evaluation and Interpretation for Heat Exchanger Fouling Prediction

This module provides comprehensive evaluation tools including performance metrics,
feature importance analysis, SHAP interpretation, and visualization capabilities
for heat exchanger fouling prediction models.

Author: Heat Exchanger ML System
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    mean_squared_error, mean_absolute_error, r2_score,
    accuracy_score, f1_score, precision_score, recall_score,
    confusion_matrix, classification_report, roc_auc_score, roc_curve
)
from sklearn.inspection import permutation_importance
import warnings
warnings.filterwarnings('ignore')

# Optional SHAP for advanced interpretability
try:
    import shap
    SHAP_AVAILABLE = True
except ImportError:
    SHAP_AVAILABLE = False
    print("SHAP not available. Install with: pip install shap")

class ModelEvaluator:
    """
    Comprehensive model evaluation and interpretation toolkit.
    """
    
    def __init__(self, model, X_test, y_test, feature_names=None):
        """
        Initialize evaluator with model and test data.
        
        Parameters:
        -----------
        model : trained model
            The fitted model to evaluate
        X_test : pd.DataFrame or np.array
            Test features
        y_test : pd.Series or np.array
            Test targets
        feature_names : list
            Feature names for interpretation
        """
        self.model = model
        self.X_test = X_test
        self.y_test = y_test
        self.feature_names = feature_names or [f'feature_{i}' for i in range(X_test.shape[1])]
        self.predictions = None
        self.task_type = None
        self._detect_task_type()
        
    def _detect_task_type(self):
        """Detect if this is a regression or classification task."""
        unique_targets = np.unique(self.y_test)
        if len(unique_targets) <= 10 and all(isinstance(x, (int, np.integer)) for x in unique_targets):
            self.task_type = 'classification'
        else:
            self.task_type = 'regression'
    
    def evaluate_model(self, verbose=True):
        """
        Comprehensive model evaluation with all relevant metrics.
        
        Parameters:
        -----------
        verbose : bool
            Whether to print detailed results
            
        Returns:
        --------
        dict
            Dictionary of evaluation metrics
        """
        # Get predictions
        self.predictions = self.model.predict(self.X_test)
        
        if self.task_type == 'regression':
            return self._evaluate_regression(verbose)
        else:
            return self._evaluate_classification(verbose)
    
    def _evaluate_regression(self, verbose=True):
        """Evaluate regression model performance."""
        metrics = {}
        
        # Calculate metrics
        metrics['rmse'] = np.sqrt(mean_squared_error(self.y_test, self.predictions))
        metrics['mae'] = mean_absolute_error(self.y_test, self.predictions)
        metrics['r2'] = r2_score(self.y_test, self.predictions)
        metrics['mse'] = mean_squared_error(self.y_test, self.predictions)
        
        # Additional metrics
        residuals = self.y_test - self.predictions
        metrics['mean_residual'] = np.mean(residuals)
        metrics['std_residual'] = np.std(residuals)
        metrics['max_error'] = np.max(np.abs(residuals))
        
        # Percentage errors
        mape = np.mean(np.abs((self.y_test - self.predictions) / self.y_test)) * 100
        metrics['mape'] = mape
        
        if verbose:
            print("=== Regression Model Evaluation ===")
            print(f"RMSE: {metrics['rmse']:.6f}")
            print(f"MAE: {metrics['mae']:.6f}")
            print(f"R² Score: {metrics['r2']:.4f}")
            print(f"MAPE: {metrics['mape']:.2f}%")
            print(f"Max Error: {metrics['max_error']:.6f}")
            print(f"Mean Residual: {metrics['mean_residual']:.6f}")
            print(f"Std Residual: {metrics['std_residual']:.6f}")
        
        return metrics
    
    def _evaluate_classification(self, verbose=True):
        """Evaluate classification model performance."""
        metrics = {}
        
        # Basic metrics
        metrics['accuracy'] = accuracy_score(self.y_test, self.predictions)
        metrics['f1'] = f1_score(self.y_test, self.predictions, average='weighted')
        metrics['precision'] = precision_score(self.y_test, self.predictions, average='weighted')
        metrics['recall'] = recall_score(self.y_test, self.predictions, average='weighted')
        
        # Confusion matrix
        cm = confusion_matrix(self.y_test, self.predictions)
        metrics['confusion_matrix'] = cm
        
        # ROC AUC if binary classification and probabilities available
        if len(np.unique(self.y_test)) == 2 and hasattr(self.model, 'predict_proba'):
            try:
                y_proba = self.model.predict_proba(self.X_test)[:, 1]
                metrics['roc_auc'] = roc_auc_score(self.y_test, y_proba)
            except:
                metrics['roc_auc'] = None
        
        if verbose:
            print("=== Classification Model Evaluation ===")
            print(f"Accuracy: {metrics['accuracy']:.4f}")
            print(f"F1-Score: {metrics['f1']:.4f}")
            print(f"Precision: {metrics['precision']:.4f}")
            print(f"Recall: {metrics['recall']:.4f}")
            if 'roc_auc' in metrics and metrics['roc_auc'] is not None:
                print(f"ROC AUC: {metrics['roc_auc']:.4f}")
            
            print("\nClassification Report:")
            print(classification_report(self.y_test, self.predictions))
        
        return metrics
    
    def plot_predictions(self, figsize=(12, 5)):
        """
        Plot prediction results.
        
        Parameters:
        -----------
        figsize : tuple
            Figure size
        """
        if self.predictions is None:
            self.predictions = self.model.predict(self.X_test)
        
        if self.task_type == 'regression':
            self._plot_regression_results(figsize)
        else:
            self._plot_classification_results(figsize)
    
    def _plot_regression_results(self, figsize):
        """Plot regression-specific results."""
        fig, axes = plt.subplots(1, 3, figsize=figsize)
        
        # Predicted vs Actual
        axes[0].scatter(self.y_test, self.predictions, alpha=0.6)
        axes[0].plot([self.y_test.min(), self.y_test.max()], 
                    [self.y_test.min(), self.y_test.max()], 'r--', lw=2)
        axes[0].set_xlabel('Actual Fouling Factor')
        axes[0].set_ylabel('Predicted Fouling Factor')
        axes[0].set_title('Predicted vs Actual')
        axes[0].grid(True, alpha=0.3)
        
        # Residuals
        residuals = self.y_test - self.predictions
        axes[1].scatter(self.predictions, residuals, alpha=0.6)
        axes[1].axhline(y=0, color='r', linestyle='--')
        axes[1].set_xlabel('Predicted Fouling Factor')
        axes[1].set_ylabel('Residuals')
        axes[1].set_title('Residual Plot')
        axes[1].grid(True, alpha=0.3)
        
        # Residual distribution
        axes[2].hist(residuals, bins=30, alpha=0.7, density=True)
        axes[2].set_xlabel('Residuals')
        axes[2].set_ylabel('Density')
        axes[2].set_title('Residual Distribution')
        axes[2].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()
    
    def _plot_classification_results(self, figsize):
        """Plot classification-specific results."""
        fig, axes = plt.subplots(1, 2, figsize=(10, 4))
        
        # Confusion Matrix
        cm = confusion_matrix(self.y_test, self.predictions)
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[0])
        axes[0].set_xlabel('Predicted')
        axes[0].set_ylabel('Actual')
        axes[0].set_title('Confusion Matrix')
        
        # ROC Curve (if binary)
        if len(np.unique(self.y_test)) == 2 and hasattr(self.model, 'predict_proba'):
            try:
                y_proba = self.model.predict_proba(self.X_test)[:, 1]
                fpr, tpr, _ = roc_curve(self.y_test, y_proba)
                auc = roc_auc_score(self.y_test, y_proba)
                
                axes[1].plot(fpr, tpr, label=f'ROC Curve (AUC = {auc:.3f})')
                axes[1].plot([0, 1], [0, 1], 'k--', label='Random')
                axes[1].set_xlabel('False Positive Rate')
                axes[1].set_ylabel('True Positive Rate')
                axes[1].set_title('ROC Curve')
                axes[1].legend()
                axes[1].grid(True, alpha=0.3)
            except:
                axes[1].text(0.5, 0.5, 'ROC curve not available', 
                           ha='center', va='center', transform=axes[1].transAxes)
        else:
            axes[1].text(0.5, 0.5, 'ROC curve only for binary classification', 
                       ha='center', va='center', transform=axes[1].transAxes)
        
        plt.tight_layout()
        plt.show()
    
    def plot_feature_importance(self, top_n=15, figsize=(10, 8)):
        """
        Plot feature importance from the model.
        
        Parameters:
        -----------
        top_n : int
            Number of top features to display
        figsize : tuple
            Figure size
        """
        # Get feature importance
        if hasattr(self.model, 'feature_importances_'):
            importance = self.model.feature_importances_
        elif hasattr(self.model, 'coef_'):
            importance = np.abs(self.model.coef_[0] if len(self.model.coef_.shape) > 1 
                              else self.model.coef_)
        else:
            print("Model does not support feature importance")
            return
        
        # Create dataframe
        importance_df = pd.DataFrame({
            'feature': self.feature_names,
            'importance': importance
        }).sort_values('importance', ascending=False).head(top_n)
        
        # Plot
        plt.figure(figsize=figsize)
        sns.barplot(data=importance_df, y='feature', x='importance')
        plt.title(f'Top {top_n} Feature Importances')
        plt.xlabel('Importance')
        plt.tight_layout()
        plt.show()
        
        return importance_df
    
    def permutation_importance_analysis(self, scoring=None, n_repeats=10, random_state=42):
        """
        Calculate and plot permutation importance.
        
        Parameters:
        -----------
        scoring : str
            Scoring metric for importance calculation
        n_repeats : int
            Number of random permutations
        random_state : int
            Random seed
            
        Returns:
        --------
        pd.DataFrame
            Permutation importance results
        """
        if scoring is None:
            scoring = 'neg_mean_squared_error' if self.task_type == 'regression' else 'accuracy'
        
        # Calculate permutation importance
        perm_importance = permutation_importance(
            self.model, self.X_test, self.y_test,
            scoring=scoring, n_repeats=n_repeats, random_state=random_state
        )
        
        # Create results dataframe
        results_df = pd.DataFrame({
            'feature': self.feature_names,
            'importance_mean': perm_importance.importances_mean,
            'importance_std': perm_importance.importances_std
        }).sort_values('importance_mean', ascending=False)
        
        # Plot
        plt.figure(figsize=(10, 8))
        top_features = results_df.head(15)
        
        plt.barh(range(len(top_features)), top_features['importance_mean'],
                xerr=top_features['importance_std'])
        plt.yticks(range(len(top_features)), top_features['feature'])
        plt.xlabel('Permutation Importance')
        plt.title('Feature Importance (Permutation Method)')
        plt.gca().invert_yaxis()
        plt.tight_layout()
        plt.show()
        
        return results_df
    
    def shap_analysis(self, sample_size=100):
        """
        Perform SHAP analysis for model interpretability.
        
        Parameters:
        -----------
        sample_size : int
            Number of samples to use for SHAP analysis
        """
        if not SHAP_AVAILABLE:
            print("SHAP not available. Install with: pip install shap")
            return None
        
        # Sample data for faster computation
        if len(self.X_test) > sample_size:
            indices = np.random.choice(len(self.X_test), sample_size, replace=False)
            X_sample = self.X_test.iloc[indices] if isinstance(self.X_test, pd.DataFrame) else self.X_test[indices]
        else:
            X_sample = self.X_test
        
        try:
            # Create explainer
            if hasattr(self.model, 'predict_proba'):
                explainer = shap.Explainer(self.model, X_sample)
            else:
                explainer = shap.Explainer(self.model.predict, X_sample)
            
            # Calculate SHAP values
            shap_values = explainer(X_sample)
            
            # Summary plot
            plt.figure(figsize=(10, 8))
            shap.summary_plot(shap_values, X_sample, feature_names=self.feature_names, show=False)
            plt.tight_layout()
            plt.show()
            
            # Feature importance plot
            plt.figure(figsize=(10, 6))
            shap.summary_plot(shap_values, X_sample, feature_names=self.feature_names, 
                            plot_type="bar", show=False)
            plt.tight_layout()
            plt.show()
            
            return shap_values
            
        except Exception as e:
            print(f"SHAP analysis failed: {e}")
            return None
    
    def fouling_threshold_analysis(self, threshold=0.0002, figsize=(12, 8)):
        """
        Analyze model performance around fouling thresholds.
        
        Parameters:
        -----------
        threshold : float
            Critical fouling factor threshold
        figsize : tuple
            Figure size
        """
        if self.task_type != 'regression':
            print("Threshold analysis only available for regression models")
            return
        
        # Convert to binary classification for analysis
        y_binary_true = (self.y_test > threshold).astype(int)
        y_binary_pred = (self.predictions > threshold).astype(int)
        
        # Calculate metrics
        accuracy = accuracy_score(y_binary_true, y_binary_pred)
        f1 = f1_score(y_binary_true, y_binary_pred)
        
        # Create plots
        fig, axes = plt.subplots(2, 2, figsize=figsize)
        
        # Threshold visualization
        axes[0, 0].scatter(self.y_test, self.predictions, alpha=0.6, 
                          c=y_binary_true, cmap='RdYlBu')
        axes[0, 0].axhline(y=threshold, color='red', linestyle='--', label=f'Threshold: {threshold}')
        axes[0, 0].axvline(x=threshold, color='red', linestyle='--')
        axes[0, 0].set_xlabel('Actual Fouling Factor')
        axes[0, 0].set_ylabel('Predicted Fouling Factor')
        axes[0, 0].set_title('Predictions with Fouling Threshold')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)
        
        # Confusion matrix for threshold
        cm = confusion_matrix(y_binary_true, y_binary_pred)
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[0, 1])
        axes[0, 1].set_xlabel('Predicted (Above Threshold)')
        axes[0, 1].set_ylabel('Actual (Above Threshold)')
        axes[0, 1].set_title(f'Threshold Classification\nAccuracy: {accuracy:.3f}, F1: {f1:.3f}')
        
        # Distribution of errors by fouling level
        residuals = self.y_test - self.predictions
        below_threshold = self.y_test <= threshold
        above_threshold = self.y_test > threshold
        
        axes[1, 0].hist(residuals[below_threshold], alpha=0.7, label='Below Threshold', bins=20)
        axes[1, 0].hist(residuals[above_threshold], alpha=0.7, label='Above Threshold', bins=20)
        axes[1, 0].set_xlabel('Prediction Error')
        axes[1, 0].set_ylabel('Frequency')
        axes[1, 0].set_title('Error Distribution by Fouling Level')
        axes[1, 0].legend()
        axes[1, 0].grid(True, alpha=0.3)
        
        # Time series view (if operating time available)
        try:
            if hasattr(self, 'operating_time') or 'operating_time' in self.X_test.columns:
                if 'operating_time' in self.X_test.columns:
                    time_data = self.X_test['operating_time']
                else:
                    time_data = self.operating_time
                    
                sorted_indices = np.argsort(time_data)
                axes[1, 1].plot(time_data.iloc[sorted_indices], 
                              self.y_test.iloc[sorted_indices], 'b-', alpha=0.7, label='Actual')
                axes[1, 1].plot(time_data.iloc[sorted_indices], 
                              self.predictions[sorted_indices], 'r-', alpha=0.7, label='Predicted')
                axes[1, 1].axhline(y=threshold, color='orange', linestyle='--', label='Threshold')
                axes[1, 1].set_xlabel('Operating Time (hours)')
                axes[1, 1].set_ylabel('Fouling Factor')
                axes[1, 1].set_title('Fouling Progression Over Time')
                axes[1, 1].legend()
                axes[1, 1].grid(True, alpha=0.3)
            else:
                axes[1, 1].text(0.5, 0.5, 'Operating time not available', 
                              ha='center', va='center', transform=axes[1, 1].transAxes)
        except:
            axes[1, 1].text(0.5, 0.5, 'Time series plot not available', 
                          ha='center', va='center', transform=axes[1, 1].transAxes)
        
        plt.tight_layout()
        plt.show()
        
        return {
            'threshold_accuracy': accuracy,
            'threshold_f1': f1,
            'confusion_matrix': cm
        }

def plot_learning_curves(model, X, y, cv=5, train_sizes=None, figsize=(10, 6)):
    """
    Plot learning curves to analyze model performance vs training size.
    
    Parameters:
    -----------
    model : sklearn model
        Model to evaluate
    X : array-like
        Features
    y : array-like
        Target variable
    cv : int
        Cross-validation folds
    train_sizes : array-like
        Training sizes to evaluate
    figsize : tuple
        Figure size
    """
    from sklearn.model_selection import learning_curve
    
    if train_sizes is None:
        train_sizes = np.linspace(0.1, 1.0, 10)
    
    train_sizes, train_scores, val_scores = learning_curve(
        model, X, y, cv=cv, train_sizes=train_sizes, scoring='neg_mean_squared_error'
    )
    
    # Convert to positive scores
    train_scores = -train_scores
    val_scores = -val_scores
    
    train_mean = np.mean(train_scores, axis=1)
    train_std = np.std(train_scores, axis=1)
    val_mean = np.mean(val_scores, axis=1)
    val_std = np.std(val_scores, axis=1)
    
    plt.figure(figsize=figsize)
    plt.plot(train_sizes, train_mean, 'o-', color='blue', label='Training Score')
    plt.fill_between(train_sizes, train_mean - train_std, train_mean + train_std, alpha=0.1, color='blue')
    
    plt.plot(train_sizes, val_mean, 'o-', color='red', label='Validation Score')
    plt.fill_between(train_sizes, val_mean - val_std, val_mean + val_std, alpha=0.1, color='red')
    
    plt.xlabel('Training Set Size')
    plt.ylabel('Mean Squared Error')
    plt.title('Learning Curves')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.show()

if __name__ == "__main__":
    # Example usage
    from data_generator import generate_heat_exchanger_data
    from feature_engineering import HeatExchangerFeatureEngineer
    from model_trainer import HeatExchangerPredictor
    from sklearn.model_selection import train_test_split
    
    print("Testing model evaluation...")
    
    # Generate and prepare data
    data = generate_heat_exchanger_data(n_samples=500)
    feature_engineer = HeatExchangerFeatureEngineer()
    data_features = feature_engineer.create_all_features(data)
    modeling_data = feature_engineer.select_features_for_modeling(data_features)
    
    # Prepare features and target
    X = modeling_data.drop(['fouling_factor', 'fouling_status'], axis=1)
    y = modeling_data['fouling_factor']
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
    
    # Train model
    model = HeatExchangerPredictor(model_type='random_forest', task='regression')
    model.fit(X_train, y_train)
    
    # Evaluate model
    evaluator = ModelEvaluator(model, X_test, y_test, feature_names=X.columns.tolist())
    metrics = evaluator.evaluate_model()
    
    # Visualizations
    evaluator.plot_predictions()
    evaluator.plot_feature_importance()
    evaluator.permutation_importance_analysis()
    evaluator.fouling_threshold_analysis()
    
    print("Model evaluation test complete!")
