"""
Machine Learning Model Training for Heat Exchanger Fouling Prediction

This module provides classes and functions for training various ML models
to predict heat exchanger fouling, including both regression and classification
approaches with comprehensive evaluation and interpretation capabilities.

Author: Heat Exchanger ML System
"""

import numpy as np
import pandas as pd
import pickle
import warnings
warnings.filterwarnings('ignore')

from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.svm import SVR, SVC
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (mean_squared_error, mean_absolute_error, r2_score,
                           accuracy_score, f1_score, classification_report, 
                           confusion_matrix)
import matplotlib.pyplot as plt
import seaborn as sns

# Optional advanced models
try:
    import xgboost as xgb
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False

try:
    import lightgbm as lgb
    LIGHTGBM_AVAILABLE = True
except ImportError:
    LIGHTGBM_AVAILABLE = False

class HeatExchangerPredictor:
    """
    Comprehensive machine learning predictor for heat exchanger fouling.
    Supports both regression and classification with multiple algorithms.
    """
    
    def __init__(self, model_type='random_forest', task='regression', random_state=42):
        """
        Initialize the predictor with specified model type and task.
        
        Parameters:
        -----------
        model_type : str
            Type of model ('random_forest', 'svm', 'xgboost', 'lightgbm')
        task : str
            Prediction task ('regression' or 'classification')
        random_state : int
            Random seed for reproducibility
        """
        self.model_type = model_type
        self.task = task
        self.random_state = random_state
        self.model = None
        self.scaler = None
        self.feature_names = None
        self.training_history = {}
        self.is_fitted = False
        
        # Initialize model
        self._initialize_model()
    
    def _initialize_model(self):
        """Initialize the machine learning model based on type and task."""
        
        if self.model_type == 'random_forest':
            if self.task == 'regression':
                self.model = RandomForestRegressor(
                    n_estimators=100,
                    max_depth=15,
                    min_samples_split=5,
                    min_samples_leaf=2,
                    random_state=self.random_state,
                    n_jobs=-1
                )
            else:  # classification
                self.model = RandomForestClassifier(
                    n_estimators=100,
                    max_depth=15,
                    min_samples_split=5,
                    min_samples_leaf=2,
                    random_state=self.random_state,
                    n_jobs=-1
                )
                
        elif self.model_type == 'svm':
            if self.task == 'regression':
                self.model = SVR(
                    kernel='rbf',
                    C=1.0,
                    gamma='scale',
                    epsilon=0.01
                )
            else:  # classification
                self.model = SVC(
                    kernel='rbf',
                    C=1.0,
                    gamma='scale',
                    probability=True,
                    random_state=self.random_state
                )
                
        elif self.model_type == 'xgboost' and XGBOOST_AVAILABLE:
            if self.task == 'regression':
                self.model = xgb.XGBRegressor(
                    n_estimators=100,
                    max_depth=6,
                    learning_rate=0.1,
                    random_state=self.random_state,
                    n_jobs=-1
                )
            else:  # classification
                self.model = xgb.XGBClassifier(
                    n_estimators=100,
                    max_depth=6,
                    learning_rate=0.1,
                    random_state=self.random_state,
                    n_jobs=-1
                )
                
        elif self.model_type == 'lightgbm' and LIGHTGBM_AVAILABLE:
            if self.task == 'regression':
                self.model = lgb.LGBMRegressor(
                    n_estimators=100,
                    max_depth=6,
                    learning_rate=0.1,
                    random_state=self.random_state,
                    n_jobs=-1,
                    verbose=-1
                )
            else:  # classification
                self.model = lgb.LGBMClassifier(
                    n_estimators=100,
                    max_depth=6,
                    learning_rate=0.1,
                    random_state=self.random_state,
                    n_jobs=-1,
                    verbose=-1
                )
        else:
            raise ValueError(f"Unsupported model type: {self.model_type}")
    
    def fit(self, X, y, validation_split=0.2, scale_features=None):
        """
        Train the model on the provided data.
        
        Parameters:
        -----------
        X : pd.DataFrame or np.array
            Feature matrix
        y : pd.Series or np.array
            Target variable
        validation_split : float
            Fraction of data to use for validation
        scale_features : bool or None
            Whether to scale features (auto-detect for SVM)
        """
        
        # Store feature names
        if isinstance(X, pd.DataFrame):
            self.feature_names = X.columns.tolist()
            X_array = X.values
        else:
            X_array = X
            self.feature_names = [f'feature_{i}' for i in range(X.shape[1])]
        
        # Auto-detect scaling need
        if scale_features is None:
            scale_features = (self.model_type == 'svm')
        
        # Split data
        X_train, X_val, y_train, y_val = train_test_split(
            X_array, y, test_size=validation_split, random_state=self.random_state
        )
        
        # Feature scaling if needed
        if scale_features:
            self.scaler = StandardScaler()
            X_train = self.scaler.fit_transform(X_train)
            X_val = self.scaler.transform(X_val)
        
        # Train model
        print(f"Training {self.model_type} model for {self.task}...")
        self.model.fit(X_train, y_train)
        
        # Validation predictions
        val_predictions = self.model.predict(X_val)
        
        # Calculate metrics
        if self.task == 'regression':
            val_rmse = np.sqrt(mean_squared_error(y_val, val_predictions))
            val_mae = mean_absolute_error(y_val, val_predictions)
            val_r2 = r2_score(y_val, val_predictions)
            
            self.training_history = {
                'validation_rmse': val_rmse,
                'validation_mae': val_mae,
                'validation_r2': val_r2,
                'train_size': len(X_train),
                'val_size': len(X_val)
            }
            
            print(f"Validation RMSE: {val_rmse:.6f}")
            print(f"Validation MAE: {val_mae:.6f}")
            print(f"Validation R²: {val_r2:.4f}")
            
        else:  # classification
            val_accuracy = accuracy_score(y_val, val_predictions)
            val_f1 = f1_score(y_val, val_predictions, average='weighted')
            
            self.training_history = {
                'validation_accuracy': val_accuracy,
                'validation_f1': val_f1,
                'train_size': len(X_train),
                'val_size': len(X_val)
            }
            
            print(f"Validation Accuracy: {val_accuracy:.4f}")
            print(f"Validation F1-Score: {val_f1:.4f}")
        
        self.is_fitted = True
        return self
    
    def predict(self, X):
        """
        Make predictions on new data.
        
        Parameters:
        -----------
        X : pd.DataFrame or np.array
            Feature matrix
            
        Returns:
        --------
        np.array
            Predictions
        """
        if not self.is_fitted:
            raise ValueError("Model must be fitted before making predictions")
        
        # Convert to array if needed
        if isinstance(X, pd.DataFrame):
            X_array = X.values
        else:
            X_array = X
        
        # Apply scaling if used during training
        if self.scaler is not None:
            X_array = self.scaler.transform(X_array)
        
        return self.model.predict(X_array)
    
    def predict_proba(self, X):
        """
        Predict class probabilities (classification only).
        
        Parameters:
        -----------
        X : pd.DataFrame or np.array
            Feature matrix
            
        Returns:
        --------
        np.array
            Class probabilities
        """
        if self.task != 'classification':
            raise ValueError("predict_proba only available for classification tasks")
        
        if not self.is_fitted:
            raise ValueError("Model must be fitted before making predictions")
        
        # Convert to array if needed
        if isinstance(X, pd.DataFrame):
            X_array = X.values
        else:
            X_array = X
        
        # Apply scaling if used during training
        if self.scaler is not None:
            X_array = self.scaler.transform(X_array)
        
        return self.model.predict_proba(X_array)
    
    def predict_threshold(self, X, threshold=0.0002):
        """
        Predict binary fouling status based on fouling factor threshold.
        For regression models, converts continuous predictions to binary.
        
        Parameters:
        -----------
        X : pd.DataFrame or np.array
            Feature matrix
        threshold : float
            Fouling factor threshold for classification
            
        Returns:
        --------
        np.array
            Binary predictions (1 = fouling above threshold)
        """
        predictions = self.predict(X)
        
        if self.task == 'regression':
            return (predictions > threshold).astype(int)
        else:
            return predictions  # Already binary for classification
    
    def cross_validate(self, X, y, cv=5, scoring=None):
        """
        Perform cross-validation on the model.
        
        Parameters:
        -----------
        X : pd.DataFrame or np.array
            Feature matrix
        y : pd.Series or np.array
            Target variable
        cv : int
            Number of cross-validation folds
        scoring : str
            Scoring metric
            
        Returns:
        --------
        dict
            Cross-validation results
        """
        if isinstance(X, pd.DataFrame):
            X_array = X.values
        else:
            X_array = X
        
        # Auto-select scoring metric
        if scoring is None:
            scoring = 'neg_mean_squared_error' if self.task == 'regression' else 'f1_weighted'
        
        # Apply scaling if needed
        if self.model_type == 'svm':
            scaler = StandardScaler()
            X_array = scaler.fit_transform(X_array)
        
        scores = cross_val_score(self.model, X_array, y, cv=cv, scoring=scoring)
        
        return {
            'scores': scores,
            'mean_score': scores.mean(),
            'std_score': scores.std(),
            'scoring_metric': scoring
        }
    
    def hyperparameter_tuning(self, X, y, param_grid=None, cv=5):
        """
        Perform hyperparameter tuning using grid search.
        
        Parameters:
        -----------
        X : pd.DataFrame or np.array
            Feature matrix
        y : pd.Series or np.array
            Target variable
        param_grid : dict
            Parameter grid for tuning
        cv : int
            Number of cross-validation folds
            
        Returns:
        --------
        dict
            Best parameters and scores
        """
        if isinstance(X, pd.DataFrame):
            X_array = X.values
        else:
            X_array = X
        
        # Default parameter grids
        if param_grid is None:
            if self.model_type == 'random_forest':
                param_grid = {
                    'n_estimators': [50, 100, 200],
                    'max_depth': [10, 15, 20, None],
                    'min_samples_split': [2, 5, 10]
                }
            elif self.model_type == 'svm':
                param_grid = {
                    'C': [0.1, 1, 10, 100],
                    'gamma': ['scale', 'auto', 0.001, 0.01, 0.1],
                    'epsilon': [0.01, 0.1, 0.2] if self.task == 'regression' else []
                }
                if self.task == 'classification':
                    del param_grid['epsilon']
        
        # Scoring metric
        scoring = 'neg_mean_squared_error' if self.task == 'regression' else 'f1_weighted'
        
        # Apply scaling if needed
        if self.model_type == 'svm':
            scaler = StandardScaler()
            X_array = scaler.fit_transform(X_array)
        
        # Grid search
        grid_search = GridSearchCV(
            self.model, param_grid, cv=cv, scoring=scoring, n_jobs=-1
        )
        grid_search.fit(X_array, y)
        
        # Update model with best parameters
        self.model = grid_search.best_estimator_
        
        return {
            'best_params': grid_search.best_params_,
            'best_score': grid_search.best_score_,
            'cv_results': grid_search.cv_results_
        }
    
    def get_feature_importance(self):
        """
        Get feature importance scores.
        
        Returns:
        --------
        pd.DataFrame
            Feature importance scores
        """
        if not self.is_fitted:
            raise ValueError("Model must be fitted to get feature importance")
        
        if hasattr(self.model, 'feature_importances_'):
            importance = self.model.feature_importances_
        elif hasattr(self.model, 'coef_'):
            importance = np.abs(self.model.coef_[0] if len(self.model.coef_.shape) > 1 
                              else self.model.coef_)
        else:
            raise ValueError("Model does not support feature importance")
        
        importance_df = pd.DataFrame({
            'feature': self.feature_names,
            'importance': importance
        }).sort_values('importance', ascending=False)
        
        return importance_df
    
    def save_model(self, filepath):
        """
        Save the trained model to file.
        
        Parameters:
        -----------
        filepath : str
            Path to save the model
        """
        if not self.is_fitted:
            raise ValueError("Model must be fitted before saving")
        
        model_data = {
            'model': self.model,
            'scaler': self.scaler,
            'feature_names': self.feature_names,
            'model_type': self.model_type,
            'task': self.task,
            'training_history': self.training_history,
            'random_state': self.random_state
        }
        
        with open(filepath, 'wb') as f:
            pickle.dump(model_data, f)
        
        print(f"Model saved to {filepath}")
    
    @classmethod
    def load_model(cls, filepath):
        """
        Load a trained model from file.
        
        Parameters:
        -----------
        filepath : str
            Path to the saved model
            
        Returns:
        --------
        HeatExchangerPredictor
            Loaded model instance
        """
        with open(filepath, 'rb') as f:
            model_data = pickle.load(f)
        
        # Create instance
        instance = cls(
            model_type=model_data['model_type'],
            task=model_data['task'],
            random_state=model_data['random_state']
        )
        
        # Restore model state
        instance.model = model_data['model']
        instance.scaler = model_data['scaler']
        instance.feature_names = model_data['feature_names']
        instance.training_history = model_data['training_history']
        instance.is_fitted = True
        
        print(f"Model loaded from {filepath}")
        return instance

class ModelComparison:
    """
    Class for comparing multiple models on the same dataset.
    """
    
    def __init__(self, random_state=42):
        """
        Initialize model comparison framework.
        
        Parameters:
        -----------
        random_state : int
            Random seed for reproducibility
        """
        self.random_state = random_state
        self.models = {}
        self.results = {}
    
    def add_model(self, name, model_type, task='regression'):
        """
        Add a model to the comparison.
        
        Parameters:
        -----------
        name : str
            Name identifier for the model
        model_type : str
            Type of model
        task : str
            Prediction task
        """
        self.models[name] = HeatExchangerPredictor(
            model_type=model_type, 
            task=task, 
            random_state=self.random_state
        )
    
    def compare_models(self, X, y, test_size=0.2, cv_folds=5):
        """
        Compare all added models on the dataset.
        
        Parameters:
        -----------
        X : pd.DataFrame or np.array
            Feature matrix
        y : pd.Series or np.array
            Target variable
        test_size : float
            Fraction for test set
        cv_folds : int
            Number of CV folds
            
        Returns:
        --------
        pd.DataFrame
            Comparison results
        """
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=self.random_state
        )
        
        results = []
        
        for name, model in self.models.items():
            print(f"\nEvaluating {name}...")
            
            # Train model
            model.fit(X_train, y_train, validation_split=0.2)
            
            # Test predictions
            test_predictions = model.predict(X_test)
            
            # Calculate metrics
            if model.task == 'regression':
                test_rmse = np.sqrt(mean_squared_error(y_test, test_predictions))
                test_mae = mean_absolute_error(y_test, test_predictions)
                test_r2 = r2_score(y_test, test_predictions)
                
                results.append({
                    'model': name,
                    'task': model.task,
                    'test_rmse': test_rmse,
                    'test_mae': test_mae,
                    'test_r2': test_r2,
                    'val_rmse': model.training_history.get('validation_rmse', np.nan),
                    'val_r2': model.training_history.get('validation_r2', np.nan)
                })
                
            else:  # classification
                test_accuracy = accuracy_score(y_test, test_predictions)
                test_f1 = f1_score(y_test, test_predictions, average='weighted')
                
                results.append({
                    'model': name,
                    'task': model.task,
                    'test_accuracy': test_accuracy,
                    'test_f1': test_f1,
                    'val_accuracy': model.training_history.get('validation_accuracy', np.nan),
                    'val_f1': model.training_history.get('validation_f1', np.nan)
                })
            
            # Cross-validation
            cv_results = model.cross_validate(X_train, y_train, cv=cv_folds)
            results[-1]['cv_mean'] = cv_results['mean_score']
            results[-1]['cv_std'] = cv_results['std_score']
        
        self.results = pd.DataFrame(results)
        return self.results
    
    def plot_comparison(self, metric='test_rmse'):
        """
        Plot model comparison results.
        
        Parameters:
        -----------
        metric : str
            Metric to plot
        """
        if self.results.empty:
            raise ValueError("No results to plot. Run compare_models first.")
        
        plt.figure(figsize=(10, 6))
        
        if metric in self.results.columns:
            sns.barplot(data=self.results, x='model', y=metric)
            plt.title(f'Model Comparison: {metric.upper()}')
            plt.xticks(rotation=45)
            plt.tight_layout()
            plt.show()
        else:
            print(f"Metric {metric} not found in results")

if __name__ == "__main__":
    # Example usage
    from data_generator import generate_heat_exchanger_data
    from feature_engineering import HeatExchangerFeatureEngineer
    
    print("Testing model training...")
    
    # Generate data
    data = generate_heat_exchanger_data(n_samples=1000)
    
    # Feature engineering
    feature_engineer = HeatExchangerFeatureEngineer()
    data_features = feature_engineer.create_all_features(data)
    modeling_data = feature_engineer.select_features_for_modeling(data_features)
    
    # Prepare data
    X = modeling_data.drop(['fouling_factor', 'fouling_status'], axis=1)
    y_reg = modeling_data['fouling_factor']
    y_clf = modeling_data['fouling_status']
    
    # Test regression
    print("\n=== Regression Model ===")
    regressor = HeatExchangerPredictor(model_type='random_forest', task='regression')
    regressor.fit(X, y_reg)
    
    # Test classification
    print("\n=== Classification Model ===")
    classifier = HeatExchangerPredictor(model_type='random_forest', task='classification')
    classifier.fit(X, y_clf)
    
    # Test model comparison
    print("\n=== Model Comparison ===")
    comparison = ModelComparison()
    comparison.add_model('RF_Regression', 'random_forest', 'regression')
    comparison.add_model('SVM_Regression', 'svm', 'regression')
    
    results = comparison.compare_models(X, y_reg)
    print("\nComparison Results:")
    print(results)
    
    print("Model training test complete!")
