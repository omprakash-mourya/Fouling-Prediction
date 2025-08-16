"""
Synthetic Heat Exchanger Data Generator

This module generates realistic synthetic heat exchanger data for training
and testing fouling prediction models. The data includes process variables,
derived features, and target variables for both regression and classification.

Author: Heat Exchanger ML System
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

def generate_heat_exchanger_data(n_samples=1000, random_state=42, include_fouling=True):
    """
    Generate synthetic heat exchanger process data with realistic ranges
    and correlations between variables.
    
    Parameters:
    -----------
    n_samples : int
        Number of data points to generate
    random_state : int
        Random seed for reproducibility
    include_fouling : bool
        Whether to include progressive fouling effects
        
    Returns:
    --------
    pd.DataFrame
        Synthetic heat exchanger data with all required features
    """
    np.random.seed(random_state)
    
    # Generate timestamp index
    start_date = datetime(2023, 1, 1)
    timestamps = [start_date + timedelta(hours=i) for i in range(n_samples)]
    
    # Base operating conditions with realistic industrial ranges
    base_data = {
        # Hot fluid (process side) - typical oil/gas processing
        'inlet_temp_hot': np.random.normal(120, 15, n_samples),  # 60-180°C typical
        'flow_rate_hot': np.random.normal(25, 8, n_samples),     # 5-50 kg/s typical
        'inlet_pressure_hot': np.random.normal(5.5, 1.2, n_samples),  # 1-10 bar typical
        
        # Cold fluid (coolant side) - cooling water/medium
        'inlet_temp_cold': np.random.normal(25, 5, n_samples),   # 15-35°C cooling water
        'flow_rate_cold': np.random.normal(30, 10, n_samples),   # Controlled to maintain outlet temp
        'inlet_pressure_cold': np.random.normal(3.0, 0.8, n_samples),  # Lower pressure side
    }
    
    # Ensure realistic bounds
    base_data['inlet_temp_hot'] = np.clip(base_data['inlet_temp_hot'], 60, 180)
    base_data['flow_rate_hot'] = np.clip(base_data['flow_rate_hot'], 5, 50)
    base_data['inlet_pressure_hot'] = np.clip(base_data['inlet_pressure_hot'], 1, 10)
    base_data['inlet_temp_cold'] = np.clip(base_data['inlet_temp_cold'], 10, 40)
    base_data['flow_rate_cold'] = np.clip(base_data['flow_rate_cold'], 10, 60)
    base_data['inlet_pressure_cold'] = np.clip(base_data['inlet_pressure_cold'], 1, 6)
    
    # Calculate outlet temperatures based on heat transfer principles
    # Assuming counter-current heat exchanger with effectiveness-NTU method
    
    # Heat capacity rates (simplified, assuming cp ≈ 4000 J/kg·K)
    C_hot = base_data['flow_rate_hot'] * 4000  # W/K
    C_cold = base_data['flow_rate_cold'] * 4200  # W/K (water)
    C_min = np.minimum(C_hot, C_cold)
    C_max = np.maximum(C_hot, C_cold)
    C_ratio = C_min / C_max
    
    # Operating time (hours since last cleaning)
    operating_time = np.linspace(0, 8760, n_samples)  # One year operation
    
    # Progressive fouling effects if enabled
    if include_fouling:
        # Fouling factor increases over time (asymptotic approach)
        fouling_progression = 1 - np.exp(-operating_time / 3000)  # Characteristic time: 3000 hours
        base_fouling = np.random.normal(0.0001, 0.00002, n_samples)  # m²K/W
        fouling_factor = np.maximum(0, base_fouling + 0.0002 * fouling_progression)
    else:
        fouling_factor = np.random.normal(0.0001, 0.00001, n_samples)
        fouling_factor = np.maximum(0, fouling_factor)
    
    # Heat exchanger effectiveness (decreases with fouling)
    base_effectiveness = 0.8  # Clean heat exchanger
    effectiveness = base_effectiveness * (1 - fouling_factor * 10000)  # Fouling impact
    effectiveness = np.clip(effectiveness, 0.3, 0.9)
    
    # Calculate outlet temperatures
    Q_max = C_min * (base_data['inlet_temp_hot'] - base_data['inlet_temp_cold'])
    Q_actual = effectiveness * Q_max
    
    outlet_temp_hot = base_data['inlet_temp_hot'] - Q_actual / C_hot
    outlet_temp_cold = base_data['inlet_temp_cold'] + Q_actual / C_cold
    
    # Add some realistic noise
    outlet_temp_hot += np.random.normal(0, 1, n_samples)
    outlet_temp_cold += np.random.normal(0, 0.5, n_samples)
    
    # Calculate pressure drops (increases with fouling)
    base_pressure_drop_hot = 0.2  # bar
    base_pressure_drop_cold = 0.15  # bar
    
    pressure_drop_hot = base_pressure_drop_hot * (1 + fouling_factor * 5000)
    pressure_drop_cold = base_pressure_drop_cold * (1 + fouling_factor * 5000)
    
    outlet_pressure_hot = base_data['inlet_pressure_hot'] - pressure_drop_hot
    outlet_pressure_cold = base_data['inlet_pressure_cold'] - pressure_drop_cold
    
    # Combine all data
    data = {
        'timestamp': timestamps,
        'inlet_temp_hot': base_data['inlet_temp_hot'],
        'outlet_temp_hot': outlet_temp_hot,
        'inlet_temp_cold': base_data['inlet_temp_cold'],
        'outlet_temp_cold': outlet_temp_cold,
        'inlet_pressure_hot': base_data['inlet_pressure_hot'],
        'outlet_pressure_hot': outlet_pressure_hot,
        'inlet_pressure_cold': base_data['inlet_pressure_cold'],
        'outlet_pressure_cold': outlet_pressure_cold,
        'flow_rate_hot': base_data['flow_rate_hot'],
        'flow_rate_cold': base_data['flow_rate_cold'],
        'operating_time': operating_time,
        'fouling_factor': fouling_factor
    }
    
    df = pd.DataFrame(data)
    
    # Calculate derived features
    df = calculate_derived_features(df)
    
    # Add fluid composition (simplified)
    df['fluid_composition'] = np.random.choice(['crude_oil', 'natural_gas', 'refined_product'], 
                                             n_samples, p=[0.4, 0.3, 0.3])
    
    # Add binary classification target (fouling threshold)
    fouling_threshold = 0.0002  # m²K/W
    df['fouling_status'] = (df['fouling_factor'] > fouling_threshold).astype(int)
    
    return df

def calculate_derived_features(df):
    """
    Calculate derived features from basic process variables.
    
    Parameters:
    -----------
    df : pd.DataFrame
        DataFrame with basic process variables
        
    Returns:
    --------
    pd.DataFrame
        DataFrame with additional calculated features
    """
    
    # Heat capacity approximations (J/kg·K)
    cp_hot = 2500   # Typical hydrocarbon
    cp_cold = 4200  # Water
    
    # Calculate actual heat transfer
    Q_actual = df['flow_rate_hot'] * cp_hot * (df['inlet_temp_hot'] - df['outlet_temp_hot'])
    
    # Calculate maximum possible heat transfer
    C_hot = df['flow_rate_hot'] * cp_hot
    C_cold = df['flow_rate_cold'] * cp_cold
    C_min = np.minimum(C_hot, C_cold)
    Q_max = C_min * (df['inlet_temp_hot'] - df['inlet_temp_cold'])
    
    # Thermal efficiency
    df['thermal_efficiency'] = np.clip((Q_actual / Q_max) * 100, 0, 100)
    
    # Log Mean Temperature Difference (LMTD)
    delta_T1 = df['inlet_temp_hot'] - df['outlet_temp_cold']
    delta_T2 = df['outlet_temp_hot'] - df['inlet_temp_cold']
    
    # Avoid division by zero and log of zero/negative
    delta_T1 = np.maximum(delta_T1, 0.1)
    delta_T2 = np.maximum(delta_T2, 0.1)
    ratio = delta_T1 / delta_T2
    ratio = np.clip(ratio, 0.01, 100)  # Avoid extreme ratios
    
    df['lmtd'] = (delta_T1 - delta_T2) / np.log(ratio)
    df['lmtd'] = np.abs(df['lmtd'])  # Ensure positive
    
    # Pressure drops
    df['pressure_drop_hot'] = df['inlet_pressure_hot'] - df['outlet_pressure_hot']
    df['pressure_drop_cold'] = df['inlet_pressure_cold'] - df['outlet_pressure_cold']
    
    # Overall heat transfer coefficient estimate (simplified)
    # U = Q / (A * LMTD), assuming A = 100 m² for this example
    A_heat_transfer = 100  # m²
    df['overall_htc'] = Q_actual / (A_heat_transfer * df['lmtd'])
    df['overall_htc'] = np.clip(df['overall_htc'], 100, 2000)  # Realistic bounds
    
    # Temperature rise/drop ratios
    df['temp_rise_cold'] = df['outlet_temp_cold'] - df['inlet_temp_cold']
    df['temp_drop_hot'] = df['inlet_temp_hot'] - df['outlet_temp_hot']
    
    # Flow rate ratio
    df['flow_ratio'] = df['flow_rate_hot'] / df['flow_rate_cold']
    
    return df

def add_maintenance_events(df, maintenance_intervals_hours=2000):
    """
    Add maintenance events to the dataset to simulate cleaning effects.
    
    Parameters:
    -----------
    df : pd.DataFrame
        Heat exchanger data
    maintenance_intervals_hours : int
        Average hours between maintenance events
        
    Returns:
    --------
    pd.DataFrame
        DataFrame with maintenance events and reset fouling
    """
    df = df.copy()
    
    # Find maintenance events
    maintenance_times = np.arange(maintenance_intervals_hours, 
                                df['operating_time'].max(), 
                                maintenance_intervals_hours)
    
    # Reset fouling factor after maintenance
    for maint_time in maintenance_times:
        mask = df['operating_time'] >= maint_time
        if mask.any():
            # Find first index after maintenance
            reset_idx = df.loc[mask].index[0]
            # Reset operating time and fouling
            df.loc[reset_idx:, 'operating_time'] -= maint_time
            df.loc[reset_idx:, 'fouling_factor'] *= 0.1  # 90% fouling removed
    
    # Recalculate derived features
    df = calculate_derived_features(df)
    
    return df

def export_sample_data(df, filename='sample_data.csv', data_dir='data'):
    """
    Export generated data to CSV file.
    
    Parameters:
    -----------
    df : pd.DataFrame
        Heat exchanger data to export
    filename : str
        Output filename
    data_dir : str
        Output directory
    """
    import os
    
    if not os.path.exists(data_dir):
        os.makedirs(data_dir)
    
    filepath = os.path.join(data_dir, filename)
    df.to_csv(filepath, index=False)
    print(f"Data exported to {filepath}")
    print(f"Shape: {df.shape}")
    print(f"Columns: {list(df.columns)}")

if __name__ == "__main__":
    # Generate sample data
    print("Generating synthetic heat exchanger data...")
    
    # Generate main dataset
    data = generate_heat_exchanger_data(n_samples=2000, random_state=42)
    
    # Add maintenance events
    data_with_maintenance = add_maintenance_events(data)
    
    # Export data
    export_sample_data(data_with_maintenance, 'synthetic_heat_exchanger_data.csv')
    
    # Generate smaller test dataset
    test_data = generate_heat_exchanger_data(n_samples=500, random_state=123)
    export_sample_data(test_data, 'test_data.csv')
    
    print("\nData generation complete!")
    print(f"Fouling factor range: {data['fouling_factor'].min():.6f} - {data['fouling_factor'].max():.6f}")
    print(f"Fouling events: {data['fouling_status'].sum()} out of {len(data)} ({data['fouling_status'].mean()*100:.1f}%)")
