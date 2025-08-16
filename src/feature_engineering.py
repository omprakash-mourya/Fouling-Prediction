"""
Feature Engineering for Heat Exchanger Fouling Prediction

This module provides functions for calculating domain-specific features
from heat exchanger process data, including thermal efficiency, fouling factors,
and other derived variables critical for fouling detection.

Author: Heat Exchanger ML System
"""

import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings('ignore')

class HeatExchangerFeatureEngineer:
    """
    Feature engineering class for heat exchanger data processing
    and derived feature calculation.
    """
    
    def __init__(self, heat_transfer_area=100, clean_htc=1500):
        """
        Initialize feature engineer with heat exchanger specifications.
        
        Parameters:
        -----------
        heat_transfer_area : float
            Heat transfer area in m²
        clean_htc : float
            Clean overall heat transfer coefficient in W/(m²·K)
        """
        self.heat_transfer_area = heat_transfer_area
        self.clean_htc = clean_htc
        
        # Physical constants
        self.cp_water = 4200    # J/(kg·K) - water
        self.cp_oil = 2500      # J/(kg·K) - typical oil/hydrocarbon
        self.cp_gas = 2000      # J/(kg·K) - typical gas
        
    def calculate_thermal_efficiency(self, df):
        """
        Calculate thermal efficiency as percentage of maximum possible heat transfer.
        
        Formula: η = (Q_actual / Q_max) × 100%
        where Q_actual = ṁ_hot × cp_hot × (T_hot_in - T_hot_out)
        
        Parameters:
        -----------
        df : pd.DataFrame
            DataFrame with temperature and flow data
            
        Returns:
        --------
        pd.Series
            Thermal efficiency values (%)
        """
        # Select appropriate heat capacity based on fluid type
        if 'fluid_composition' in df.columns:
            cp_hot = df['fluid_composition'].map({
                'crude_oil': self.cp_oil,
                'natural_gas': self.cp_gas,
                'refined_product': self.cp_oil
            }).fillna(self.cp_oil)
        else:
            cp_hot = self.cp_oil  # Default assumption
        
        # Calculate actual heat transfer
        Q_actual = (df['flow_rate_hot'] * cp_hot * 
                   (df['inlet_temp_hot'] - df['outlet_temp_hot']))
        
        # Calculate heat capacity rates
        if isinstance(cp_hot, pd.Series):
            C_hot = df['flow_rate_hot'] * cp_hot
        else:
            C_hot = df['flow_rate_hot'] * cp_hot
            
        C_cold = df['flow_rate_cold'] * self.cp_water
        C_min = np.minimum(C_hot, C_cold)
        
        # Maximum possible heat transfer
        Q_max = C_min * (df['inlet_temp_hot'] - df['inlet_temp_cold'])
        
        # Thermal efficiency
        efficiency = (Q_actual / Q_max) * 100
        return np.clip(efficiency, 0, 100)
    
    def calculate_fouling_factor(self, df):
        """
        Calculate fouling factor based on heat transfer performance.
        
        Formula: R_f = (1/U_dirty) - (1/U_clean)
        where U is the overall heat transfer coefficient
        
        Parameters:
        -----------
        df : pd.DataFrame
            DataFrame with process data
            
        Returns:
        --------
        pd.Series
            Fouling factor values (m²K/W)
        """
        # Calculate LMTD first
        lmtd = self.calculate_lmtd(df)
        
        # Calculate actual heat transfer
        if 'fluid_composition' in df.columns:
            cp_hot = df['fluid_composition'].map({
                'crude_oil': self.cp_oil,
                'natural_gas': self.cp_gas,
                'refined_product': self.cp_oil
            }).fillna(self.cp_oil)
        else:
            cp_hot = self.cp_oil
            
        if isinstance(cp_hot, pd.Series):
            Q_actual = (df['flow_rate_hot'] * cp_hot * 
                       (df['inlet_temp_hot'] - df['outlet_temp_hot']))
        else:
            Q_actual = (df['flow_rate_hot'] * cp_hot * 
                       (df['inlet_temp_hot'] - df['outlet_temp_hot']))
        
        # Calculate current (dirty) overall heat transfer coefficient
        U_dirty = Q_actual / (self.heat_transfer_area * lmtd)
        U_dirty = np.clip(U_dirty, 100, 2000)  # Realistic bounds
        
        # Calculate fouling factor
        fouling_factor = (1 / U_dirty) - (1 / self.clean_htc)
        return np.maximum(fouling_factor, 0)  # Fouling cannot be negative
    
    def calculate_lmtd(self, df):
        """
        Calculate Log Mean Temperature Difference (LMTD).
        
        Formula: LMTD = (ΔT₁ - ΔT₂) / ln(ΔT₁/ΔT₂)
        where ΔT₁ = T_hot_in - T_cold_out, ΔT₂ = T_hot_out - T_cold_in
        
        Parameters:
        -----------
        df : pd.DataFrame
            DataFrame with temperature data
            
        Returns:
        --------
        pd.Series
            LMTD values (°C)
        """
        # Temperature differences
        delta_T1 = df['inlet_temp_hot'] - df['outlet_temp_cold']
        delta_T2 = df['outlet_temp_hot'] - df['inlet_temp_cold']
        
        # Avoid division by zero and log of zero/negative
        delta_T1 = np.maximum(delta_T1, 0.1)
        delta_T2 = np.maximum(delta_T2, 0.1)
        
        # Calculate ratio and avoid extreme values
        ratio = delta_T1 / delta_T2
        ratio = np.clip(ratio, 0.01, 100)
        
        # LMTD calculation
        lmtd = (delta_T1 - delta_T2) / np.log(ratio)
        return np.abs(lmtd)  # Ensure positive values
    
    def calculate_pressure_features(self, df):
        """
        Calculate pressure-related features including pressure drops
        and pressure ratios.
        
        Parameters:
        -----------
        df : pd.DataFrame
            DataFrame with pressure data
            
        Returns:
        --------
        dict
            Dictionary of pressure-related features
        """
        features = {}
        
        # Pressure drops
        features['pressure_drop_hot'] = (df['inlet_pressure_hot'] - 
                                       df['outlet_pressure_hot'])
        features['pressure_drop_cold'] = (df['inlet_pressure_cold'] - 
                                        df['outlet_pressure_cold'])
        
        # Relative pressure drops (normalized)
        features['pressure_drop_ratio_hot'] = (features['pressure_drop_hot'] / 
                                             df['inlet_pressure_hot'])
        features['pressure_drop_ratio_cold'] = (features['pressure_drop_cold'] / 
                                              df['inlet_pressure_cold'])
        
        # Total pressure drop
        features['total_pressure_drop'] = (features['pressure_drop_hot'] + 
                                         features['pressure_drop_cold'])
        
        return features
    
    def calculate_flow_features(self, df):
        """
        Calculate flow-related features and ratios.
        
        Parameters:
        -----------
        df : pd.DataFrame
            DataFrame with flow data
            
        Returns:
        --------
        dict
            Dictionary of flow-related features
        """
        features = {}
        
        # Flow ratio
        features['flow_ratio'] = df['flow_rate_hot'] / df['flow_rate_cold']
        
        # Reynolds numbers (simplified estimation)
        # Re = ρVD/μ, approximated for typical conditions
        features['reynolds_hot'] = df['flow_rate_hot'] * 10000  # Simplified
        features['reynolds_cold'] = df['flow_rate_cold'] * 8000  # Simplified
        
        # Mass flow rates (if density data available)
        if 'density_hot' in df.columns:
            features['mass_flow_hot'] = df['flow_rate_hot'] * df['density_hot']
        if 'density_cold' in df.columns:
            features['mass_flow_cold'] = df['flow_rate_cold'] * df['density_cold']
            
        return features
    
    def calculate_temperature_features(self, df):
        """
        Calculate temperature-related features and differences.
        
        Parameters:
        -----------
        df : pd.DataFrame
            DataFrame with temperature data
            
        Returns:
        --------
        dict
            Dictionary of temperature-related features
        """
        features = {}
        
        # Temperature changes
        features['temp_rise_cold'] = (df['outlet_temp_cold'] - 
                                    df['inlet_temp_cold'])
        features['temp_drop_hot'] = (df['inlet_temp_hot'] - 
                                   df['outlet_temp_hot'])
        
        # Temperature approach
        features['approach_temp'] = (df['outlet_temp_hot'] - 
                                   df['inlet_temp_cold'])
        
        # Temperature ratios
        features['temp_ratio_hot'] = (df['outlet_temp_hot'] / 
                                    df['inlet_temp_hot'])
        features['temp_ratio_cold'] = (df['outlet_temp_cold'] / 
                                     df['inlet_temp_cold'])
        
        # Average temperatures
        features['avg_temp_hot'] = (df['inlet_temp_hot'] + 
                                  df['outlet_temp_hot']) / 2
        features['avg_temp_cold'] = (df['inlet_temp_cold'] + 
                                   df['outlet_temp_cold']) / 2
        
        return features
    
    def calculate_time_features(self, df):
        """
        Calculate time-based features for fouling progression.
        
        Parameters:
        -----------
        df : pd.DataFrame
            DataFrame with time data
            
        Returns:
        --------
        dict
            Dictionary of time-related features
        """
        features = {}
        
        if 'operating_time' in df.columns:
            # Fouling progression indicators
            features['operating_time_log'] = np.log1p(df['operating_time'])
            features['operating_time_sqrt'] = np.sqrt(df['operating_time'])
            
            # Cyclical features (if timestamp available)
            if 'timestamp' in df.columns:
                df['timestamp'] = pd.to_datetime(df['timestamp'])
                features['hour_of_day'] = df['timestamp'].dt.hour
                features['day_of_week'] = df['timestamp'].dt.dayofweek
                features['month'] = df['timestamp'].dt.month
                
                # Cyclical encoding
                features['hour_sin'] = np.sin(2 * np.pi * features['hour_of_day'] / 24)
                features['hour_cos'] = np.cos(2 * np.pi * features['hour_of_day'] / 24)
                features['day_sin'] = np.sin(2 * np.pi * features['day_of_week'] / 7)
                features['day_cos'] = np.cos(2 * np.pi * features['day_of_week'] / 7)
                
        return features
    
    def create_all_features(self, df):
        """
        Create all engineered features for heat exchanger data.
        
        Parameters:
        -----------
        df : pd.DataFrame
            Raw heat exchanger data
            
        Returns:
        --------
        pd.DataFrame
            DataFrame with all original and engineered features
        """
        df_features = df.copy()
        
        # Core thermal features
        df_features['thermal_efficiency'] = self.calculate_thermal_efficiency(df)
        df_features['fouling_factor'] = self.calculate_fouling_factor(df)
        df_features['lmtd'] = self.calculate_lmtd(df)
        
        # Pressure features
        pressure_features = self.calculate_pressure_features(df)
        for name, values in pressure_features.items():
            df_features[name] = values
            
        # Flow features
        flow_features = self.calculate_flow_features(df)
        for name, values in flow_features.items():
            df_features[name] = values
            
        # Temperature features
        temp_features = self.calculate_temperature_features(df)
        for name, values in temp_features.items():
            df_features[name] = values
            
        # Time features
        time_features = self.calculate_time_features(df)
        for name, values in time_features.items():
            df_features[name] = values
            
        return df_features
    
    def select_features_for_modeling(self, df, include_target=True):
        """
        Select relevant features for machine learning models.
        
        Parameters:
        -----------
        df : pd.DataFrame
            DataFrame with all features
        include_target : bool
            Whether to include target variables
            
        Returns:
        --------
        pd.DataFrame
            DataFrame with selected features for modeling
        """
        # Core process variables (always include)
        core_features = [
            'inlet_temp_hot', 'outlet_temp_hot',
            'inlet_temp_cold', 'outlet_temp_cold',
            'inlet_pressure_hot', 'outlet_pressure_hot',
            'flow_rate_hot', 'flow_rate_cold',
            'operating_time'
        ]
        
        # Engineered features (high importance)
        engineered_features = [
            'thermal_efficiency', 'lmtd',
            'pressure_drop_hot', 'pressure_drop_cold',
            'temp_rise_cold', 'temp_drop_hot',
            'flow_ratio', 'approach_temp'
        ]
        
        # Optional features (if available)
        optional_features = [
            'pressure_drop_ratio_hot', 'pressure_drop_ratio_cold',
            'avg_temp_hot', 'avg_temp_cold',
            'operating_time_log', 'hour_sin', 'hour_cos'
        ]
        
        # Select available features
        selected_features = []
        for feature_list in [core_features, engineered_features, optional_features]:
            for feature in feature_list:
                if feature in df.columns:
                    selected_features.append(feature)
        
        # Handle categorical variables
        if 'fluid_composition' in df.columns:
            # One-hot encode fluid composition
            composition_dummies = pd.get_dummies(df['fluid_composition'], 
                                               prefix='fluid', drop_first=True)
            df = pd.concat([df, composition_dummies], axis=1)
            selected_features.extend(composition_dummies.columns.tolist())
        
        # Include target variables if requested
        if include_target:
            target_features = ['fouling_factor', 'fouling_status']
            for target in target_features:
                if target in df.columns:
                    selected_features.append(target)
        
        return df[selected_features]

def preprocess_heat_exchanger_data(df, scaler_type='standard', handle_missing='mean'):
    """
    Preprocess heat exchanger data for machine learning.
    
    Parameters:
    -----------
    df : pd.DataFrame
        Raw heat exchanger data
    scaler_type : str
        Type of scaling ('standard', 'minmax', 'robust', or None)
    handle_missing : str
        Method for handling missing values ('mean', 'median', 'forward_fill')
        
    Returns:
    --------
    tuple
        (processed_df, scaler, preprocessor_info)
    """
    from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler
    from sklearn.impute import SimpleImputer
    
    df_processed = df.copy()
    preprocessor_info = {}
    
    # Handle missing values
    if df_processed.isnull().any().any():
        numeric_columns = df_processed.select_dtypes(include=[np.number]).columns
        categorical_columns = df_processed.select_dtypes(exclude=[np.number]).columns
        
        if len(numeric_columns) > 0:
            if handle_missing == 'mean':
                imputer = SimpleImputer(strategy='mean')
            elif handle_missing == 'median':
                imputer = SimpleImputer(strategy='median')
            else:  # forward_fill
                df_processed[numeric_columns] = df_processed[numeric_columns].fillna(method='ffill')
                imputer = None
                
            if imputer:
                df_processed[numeric_columns] = imputer.fit_transform(df_processed[numeric_columns])
                preprocessor_info['numeric_imputer'] = imputer
        
        if len(categorical_columns) > 0:
            df_processed[categorical_columns] = df_processed[categorical_columns].fillna(
                df_processed[categorical_columns].mode().iloc[0])
    
    # Scaling
    scaler = None
    if scaler_type and scaler_type != 'none':
        numeric_columns = df_processed.select_dtypes(include=[np.number]).columns
        
        if scaler_type == 'standard':
            scaler = StandardScaler()
        elif scaler_type == 'minmax':
            scaler = MinMaxScaler()
        elif scaler_type == 'robust':
            scaler = RobustScaler()
            
        if scaler and len(numeric_columns) > 0:
            df_processed[numeric_columns] = scaler.fit_transform(df_processed[numeric_columns])
    
    preprocessor_info['scaler_type'] = scaler_type
    preprocessor_info['missing_strategy'] = handle_missing
    
    return df_processed, scaler, preprocessor_info

if __name__ == "__main__":
    # Example usage
    from data_generator import generate_heat_exchanger_data
    
    print("Testing feature engineering...")
    
    # Generate sample data
    data = generate_heat_exchanger_data(n_samples=100)
    
    # Initialize feature engineer
    feature_engineer = HeatExchangerFeatureEngineer()
    
    # Create features
    data_with_features = feature_engineer.create_all_features(data)
    
    print(f"Original features: {len(data.columns)}")
    print(f"Features after engineering: {len(data_with_features.columns)}")
    print(f"New features: {set(data_with_features.columns) - set(data.columns)}")
    
    # Select modeling features
    modeling_data = feature_engineer.select_features_for_modeling(data_with_features)
    print(f"Selected modeling features: {len(modeling_data.columns)}")
    
    print("Feature engineering test complete!")
