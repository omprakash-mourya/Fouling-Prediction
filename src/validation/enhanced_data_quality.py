"""
Enhanced Data Quality Analytics Module

Provides comprehensive data quality analysis, flagging, and correction
suggestions for heat exchanger fouling prediction system.

Author: Heat Exchanger ML System - Enhanced Edition
"""

import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st
from typing import Dict, List, Tuple, Any
import warnings

class EnhancedDataQualityAnalyzer:
    """Advanced data quality analysis and visualization."""
    
    def __init__(self):
        self.parameter_specs = self._get_parameter_specifications()
        
    def _get_parameter_specifications(self) -> Dict[str, Dict[str, float]]:
        """Get detailed parameter specifications for validation."""
        return {
            'inlet_temp_hot': {
                'min': 60.0, 'max': 200.0, 'critical_min': 80.0, 'critical_max': 160.0,
                'optimal_min': 100.0, 'optimal_max': 140.0, 'unit': '°C'
            },
            'outlet_temp_hot': {
                'min': 40.0, 'max': 180.0, 'critical_min': 60.0, 'critical_max': 140.0,
                'optimal_min': 80.0, 'optimal_max': 120.0, 'unit': '°C'
            },
            'inlet_temp_cold': {
                'min': 5.0, 'max': 50.0, 'critical_min': 15.0, 'critical_max': 40.0,
                'optimal_min': 20.0, 'optimal_max': 35.0, 'unit': '°C'
            },
            'outlet_temp_cold': {
                'min': 10.0, 'max': 80.0, 'critical_min': 20.0, 'critical_max': 60.0,
                'optimal_min': 25.0, 'optimal_max': 50.0, 'unit': '°C'
            },
            'inlet_pressure_hot': {
                'min': 1.0, 'max': 15.0, 'critical_min': 2.0, 'critical_max': 10.0,
                'optimal_min': 3.0, 'optimal_max': 8.0, 'unit': 'bar'
            },
            'outlet_pressure_hot': {
                'min': 1.0, 'max': 15.0, 'critical_min': 2.0, 'critical_max': 10.0,
                'optimal_min': 3.0, 'optimal_max': 8.0, 'unit': 'bar'
            },
            'inlet_pressure_cold': {
                'min': 1.0, 'max': 10.0, 'critical_min': 2.0, 'critical_max': 8.0,
                'optimal_min': 2.5, 'optimal_max': 6.0, 'unit': 'bar'
            },
            'outlet_pressure_cold': {
                'min': 1.0, 'max': 10.0, 'critical_min': 2.0, 'critical_max': 8.0,
                'optimal_min': 2.5, 'optimal_max': 6.0, 'unit': 'bar'
            },
            'flow_rate_hot': {
                'min': 5.0, 'max': 100.0, 'critical_min': 10.0, 'critical_max': 80.0,
                'optimal_min': 15.0, 'optimal_max': 60.0, 'unit': 'kg/s'
            },
            'flow_rate_cold': {
                'min': 10.0, 'max': 150.0, 'critical_min': 20.0, 'critical_max': 120.0,
                'optimal_min': 25.0, 'optimal_max': 100.0, 'unit': 'kg/s'
            },
            'operating_time': {
                'min': 0.0, 'max': 10000.0, 'critical_min': 100.0, 'critical_max': 8000.0,
                'optimal_min': 500.0, 'optimal_max': 6000.0, 'unit': 'hours'
            }
        }
    
    def comprehensive_quality_analysis(self, df: pd.DataFrame) -> Dict[str, Any]:
        """
        Perform comprehensive data quality analysis.
        
        Args:
            df: Input DataFrame to analyze
            
        Returns:
            Dict containing detailed quality analysis results
        """
        
        analysis = {
            'basic_info': self._analyze_basic_info(df),
            'missing_data': self._analyze_missing_data(df),
            'range_validation': self._analyze_parameter_ranges(df),
            'physics_validation': self._analyze_physics_consistency(df),
            'outlier_analysis': self._analyze_outliers(df),
            'data_quality_score': 0,
            'recommendations': [],
            'flagged_records': {},
            'quality_flags': {}
        }
        
        # Calculate overall quality score
        analysis['data_quality_score'] = self._calculate_quality_score(analysis)
        
        # Generate recommendations
        analysis['recommendations'] = self._generate_recommendations(analysis)
        
        # Flag problematic records
        analysis['flagged_records'] = self._flag_problematic_records(df, analysis)
        
        return analysis
    
    def _analyze_basic_info(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Analyze basic dataframe information."""
        return {
            'shape': df.shape,
            'columns': list(df.columns),
            'dtypes': df.dtypes.to_dict(),
            'memory_usage': df.memory_usage(deep=True).sum(),
            'required_columns_present': all(col in df.columns for col in self.parameter_specs.keys()),
            'missing_required_columns': [col for col in self.parameter_specs.keys() if col not in df.columns]
        }
    
    def _analyze_missing_data(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Analyze missing data patterns."""
        missing_counts = df.isnull().sum()
        missing_percentages = (missing_counts / len(df)) * 100
        
        return {
            'missing_counts': missing_counts.to_dict(),
            'missing_percentages': missing_percentages.to_dict(),
            'total_missing': missing_counts.sum(),
            'columns_with_missing': missing_counts[missing_counts > 0].index.tolist(),
            'complete_rows': len(df.dropna()),
            'completeness_percentage': (len(df.dropna()) / len(df)) * 100
        }
    
    def _analyze_parameter_ranges(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Analyze parameter ranges against specifications."""
        range_analysis = {}
        
        for param, specs in self.parameter_specs.items():
            if param in df.columns:
                values = df[param].dropna()
                
                # Count violations
                below_min = sum(values < specs['min'])
                above_max = sum(values > specs['max'])
                below_critical = sum(values < specs['critical_min'])
                above_critical = sum(values > specs['critical_max'])
                in_optimal = sum((values >= specs['optimal_min']) & (values <= specs['optimal_max']))
                
                range_analysis[param] = {
                    'below_min': below_min,
                    'above_max': above_max,
                    'below_critical': below_critical,
                    'above_critical': above_critical,
                    'in_optimal_range': in_optimal,
                    'out_of_range_count': below_min + above_max,
                    'out_of_range_percentage': ((below_min + above_max) / len(values)) * 100,
                    'in_optimal_percentage': (in_optimal / len(values)) * 100,
                    'actual_range': {'min': values.min(), 'max': values.max()},
                    'statistics': {
                        'mean': values.mean(),
                        'std': values.std(),
                        'median': values.median()
                    }
                }
        
        return range_analysis
    
    def _analyze_physics_consistency(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Analyze physics-based consistency rules."""
        consistency_issues = []
        
        # Temperature consistency checks
        if all(col in df.columns for col in ['inlet_temp_hot', 'outlet_temp_hot']):
            temp_violation = df['inlet_temp_hot'] <= df['outlet_temp_hot']
            if temp_violation.any():
                consistency_issues.append({
                    'rule': 'Hot inlet temperature must be > hot outlet temperature',
                    'violations': temp_violation.sum(),
                    'violation_indices': df.index[temp_violation].tolist()
                })
        
        if all(col in df.columns for col in ['inlet_temp_cold', 'outlet_temp_cold']):
            temp_violation = df['outlet_temp_cold'] <= df['inlet_temp_cold']
            if temp_violation.any():
                consistency_issues.append({
                    'rule': 'Cold outlet temperature must be > cold inlet temperature',
                    'violations': temp_violation.sum(),
                    'violation_indices': df.index[temp_violation].tolist()
                })
        
        # Pressure consistency checks  
        if all(col in df.columns for col in ['inlet_pressure_hot', 'outlet_pressure_hot']):
            pressure_violation = df['inlet_pressure_hot'] < df['outlet_pressure_hot']
            if pressure_violation.any():
                consistency_issues.append({
                    'rule': 'Hot inlet pressure must be >= hot outlet pressure',
                    'violations': pressure_violation.sum(),
                    'violation_indices': df.index[pressure_violation].tolist()
                })
        
        if all(col in df.columns for col in ['inlet_pressure_cold', 'outlet_pressure_cold']):
            pressure_violation = df['inlet_pressure_cold'] < df['outlet_pressure_cold']
            if pressure_violation.any():
                consistency_issues.append({
                    'rule': 'Cold inlet pressure must be >= cold outlet pressure',
                    'violations': pressure_violation.sum(),
                    'violation_indices': df.index[pressure_violation].tolist()
                })
        
        # Temperature approach checks
        if all(col in df.columns for col in ['inlet_temp_hot', 'outlet_temp_cold']):
            # Hot inlet should be significantly higher than cold outlet
            approach_violation = (df['inlet_temp_hot'] - df['outlet_temp_cold']) < 10
            if approach_violation.any():
                consistency_issues.append({
                    'rule': 'Temperature approach (hot inlet - cold outlet) should be > 10°C',
                    'violations': approach_violation.sum(),
                    'violation_indices': df.index[approach_violation].tolist()
                })
        
        return {
            'total_issues': len(consistency_issues),
            'issues': consistency_issues,
            'physics_consistent_percentage': self._calculate_physics_consistency_score(df, consistency_issues)
        }
    
    def _analyze_outliers(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Analyze outliers using multiple methods."""
        outlier_analysis = {}
        
        for param in self.parameter_specs.keys():
            if param in df.columns:
                values = df[param].dropna()
                
                # IQR method
                Q1 = values.quantile(0.25)
                Q3 = values.quantile(0.75)
                IQR = Q3 - Q1
                lower_bound = Q1 - 1.5 * IQR
                upper_bound = Q3 + 1.5 * IQR
                
                iqr_outliers = (values < lower_bound) | (values > upper_bound)
                
                # Z-score method
                z_scores = np.abs((values - values.mean()) / values.std())
                z_outliers = z_scores > 3
                
                outlier_analysis[param] = {
                    'iqr_outliers': {
                        'count': iqr_outliers.sum(),
                        'percentage': (iqr_outliers.sum() / len(values)) * 100,
                        'indices': values.index[iqr_outliers].tolist()
                    },
                    'z_score_outliers': {
                        'count': z_outliers.sum(),
                        'percentage': (z_outliers.sum() / len(values)) * 100,
                        'indices': values.index[z_outliers].tolist()
                    },
                    'bounds': {
                        'iqr_lower': lower_bound,
                        'iqr_upper': upper_bound,
                        'z_threshold': 3
                    }
                }
        
        return outlier_analysis
    
    def _calculate_quality_score(self, analysis: Dict[str, Any]) -> float:
        """Calculate overall data quality score (0-100)."""
        score = 100.0
        
        # Deduct for missing data
        missing_penalty = analysis['missing_data']['total_missing'] * 2
        score -= min(missing_penalty, 30)
        
        # Deduct for range violations
        range_violations = 0
        for param_analysis in analysis['range_validation'].values():
            range_violations += param_analysis['out_of_range_count']
        
        range_penalty = (range_violations / analysis['basic_info']['shape'][0]) * 50
        score -= min(range_penalty, 40)
        
        # Deduct for physics violations
        physics_penalty = len(analysis['physics_validation']['issues']) * 5
        score -= min(physics_penalty, 20)
        
        # Deduct for outliers
        outlier_count = 0
        for param_analysis in analysis['outlier_analysis'].values():
            outlier_count += param_analysis['iqr_outliers']['count']
        
        outlier_penalty = (outlier_count / analysis['basic_info']['shape'][0]) * 30
        score -= min(outlier_penalty, 10)
        
        return max(score, 0.0)
    
    def _calculate_physics_consistency_score(self, df: pd.DataFrame, issues: List[Dict]) -> float:
        """Calculate physics consistency percentage."""
        if not issues:
            return 100.0
        
        total_violations = sum(issue['violations'] for issue in issues)
        total_checks = len(df) * len(issues)
        
        if total_checks == 0:
            return 100.0
        
        return max(0.0, 100.0 - (total_violations / total_checks) * 100)
    
    def _generate_recommendations(self, analysis: Dict[str, Any]) -> List[str]:
        """Generate actionable recommendations based on analysis."""
        recommendations = []
        
        # Missing data recommendations
        if analysis['missing_data']['total_missing'] > 0:
            recommendations.append(
                f"📋 {analysis['missing_data']['total_missing']} missing values found. "
                f"Consider imputation or data collection for: {', '.join(analysis['missing_data']['columns_with_missing'])}"
            )
        
        # Range violation recommendations
        high_violation_params = []
        for param, param_analysis in analysis['range_validation'].items():
            if param_analysis['out_of_range_percentage'] > 10:
                high_violation_params.append(param)
        
        if high_violation_params:
            recommendations.append(
                f"⚠️ High range violations (>10%) in: {', '.join(high_violation_params)}. "
                "Review measurement systems and operating procedures."
            )
        
        # Physics violations recommendations
        if analysis['physics_validation']['total_issues'] > 0:
            recommendations.append(
                f"🔬 {analysis['physics_validation']['total_issues']} physics consistency issues found. "
                "Review data collection procedures and sensor calibration."
            )
        
        # Quality score recommendations
        if analysis['data_quality_score'] < 70:
            recommendations.append(
                "🚨 Low data quality score (<70). Consider data cleaning before analysis."
            )
        elif analysis['data_quality_score'] < 85:
            recommendations.append(
                "⚠️ Moderate data quality score. Some cleaning recommended for optimal results."
            )
        
        if not recommendations:
            recommendations.append("✅ Data quality is good. Proceed with analysis.")
        
        return recommendations
    
    def _flag_problematic_records(self, df: pd.DataFrame, analysis: Dict[str, Any]) -> Dict[str, List[int]]:
        """Flag records with various quality issues."""
        flagged = {
            'missing_data': [],
            'range_violations': [],
            'physics_violations': [],
            'outliers': [],
            'high_risk': []
        }
        
        # Flag records with missing data
        missing_mask = df.isnull().any(axis=1)
        flagged['missing_data'] = df.index[missing_mask].tolist()
        
        # Flag records with range violations
        range_violation_mask = pd.Series([False] * len(df), index=df.index)
        for param, param_analysis in analysis['range_validation'].items():
            if param in df.columns:
                values = df[param]
                specs = self.parameter_specs[param]
                violations = (values < specs['min']) | (values > specs['max'])
                range_violation_mask |= violations
        
        flagged['range_violations'] = df.index[range_violation_mask].tolist()
        
        # Flag records with physics violations
        physics_violation_indices = set()
        for issue in analysis['physics_validation']['issues']:
            physics_violation_indices.update(issue['violation_indices'])
        
        flagged['physics_violations'] = list(physics_violation_indices)
        
        # Flag outlier records
        outlier_indices = set()
        for param_analysis in analysis['outlier_analysis'].values():
            outlier_indices.update(param_analysis['iqr_outliers']['indices'])
        
        flagged['outliers'] = list(outlier_indices)
        
        # Flag high-risk records (multiple issues)
        all_issues = set(flagged['missing_data'] + flagged['range_violations'] + 
                        flagged['physics_violations'] + flagged['outliers'])
        
        high_risk = []
        for idx in all_issues:
            issue_count = sum([
                idx in flagged['missing_data'],
                idx in flagged['range_violations'],
                idx in flagged['physics_violations'],
                idx in flagged['outliers']
            ])
            if issue_count >= 2:
                high_risk.append(idx)
        
        flagged['high_risk'] = high_risk
        
        return flagged
    
    def create_quality_dashboard_viz(self, df: pd.DataFrame, analysis: Dict[str, Any]) -> go.Figure:
        """Create comprehensive quality dashboard visualization."""
        
        # Create subplots
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=(
                "Data Quality Score", "Range Validation Status",
                "Missing Data Analysis", "Physics Consistency"
            ),
            specs=[[{"type": "indicator"}, {"type": "bar"}],
                   [{"type": "bar"}, {"type": "pie"}]]
        )
        
        # 1. Quality Score Gauge
        quality_score = analysis['data_quality_score']
        color = "red" if quality_score < 70 else "orange" if quality_score < 85 else "green"
        
        fig.add_trace(
            go.Indicator(
                mode="gauge+number+delta",
                value=quality_score,
                domain={'x': [0, 1], 'y': [0, 1]},
                title={'text': "Quality Score"},
                gauge={
                    'axis': {'range': [None, 100]},
                    'bar': {'color': color},
                    'steps': [
                        {'range': [0, 70], 'color': "lightgray"},
                        {'range': [70, 85], 'color': "gray"},
                        {'range': [85, 100], 'color': "lightgreen"}
                    ],
                    'threshold': {
                        'line': {'color': "red", 'width': 4},
                        'thickness': 0.75,
                        'value': 90
                    }
                }
            ),
            row=1, col=1
        )
        
        # 2. Range Validation Status
        range_data = []
        for param, param_analysis in analysis['range_validation'].items():
            range_data.append({
                'Parameter': param,
                'In Range %': 100 - param_analysis['out_of_range_percentage'],
                'Out of Range %': param_analysis['out_of_range_percentage']
            })
        
        if range_data:
            range_df = pd.DataFrame(range_data)
            fig.add_trace(
                go.Bar(
                    x=range_df['Parameter'],
                    y=range_df['In Range %'],
                    name="In Range",
                    marker_color="green"
                ),
                row=1, col=2
            )
            
            fig.add_trace(
                go.Bar(
                    x=range_df['Parameter'],
                    y=range_df['Out of Range %'],
                    name="Out of Range",
                    marker_color="red"
                ),
                row=1, col=2
            )
        
        # 3. Missing Data Analysis
        missing_data = analysis['missing_data']['missing_percentages']
        if any(v > 0 for v in missing_data.values()):
            missing_params = [k for k, v in missing_data.items() if v > 0]
            missing_values = [missing_data[k] for k in missing_params]
            
            fig.add_trace(
                go.Bar(
                    x=missing_params,
                    y=missing_values,
                    name="Missing %",
                    marker_color="orange"
                ),
                row=2, col=1
            )
        
        # 4. Physics Consistency
        physics_issues = analysis['physics_validation']['issues']
        if physics_issues:
            issue_names = [issue['rule'][:30] + "..." if len(issue['rule']) > 30 else issue['rule'] for issue in physics_issues]
            issue_counts = [issue['violations'] for issue in physics_issues]
            
            fig.add_trace(
                go.Pie(
                    labels=issue_names,
                    values=issue_counts,
                    name="Physics Issues"
                ),
                row=2, col=2
            )
        
        fig.update_layout(
            height=600,
            title_text="Data Quality Dashboard",
            showlegend=True
        )
        
        return fig
    
    def create_flagged_records_summary(self, flagged_records: Dict[str, List[int]]) -> pd.DataFrame:
        """Create summary of flagged records for display."""
        
        summary_data = []
        
        for flag_type, indices in flagged_records.items():
            if indices:
                summary_data.append({
                    'Issue Type': flag_type.replace('_', ' ').title(),
                    'Count': len(indices),
                    'Record Indices': ', '.join(map(str, indices[:10])) + ('...' if len(indices) > 10 else ''),
                    'Severity': self._get_severity_level(flag_type, len(indices))
                })
        
        return pd.DataFrame(summary_data) if summary_data else pd.DataFrame()
    
    def _get_severity_level(self, flag_type: str, count: int) -> str:
        """Determine severity level based on flag type and count."""
        
        severity_map = {
            'high_risk': 'CRITICAL',
            'physics_violations': 'HIGH',
            'range_violations': 'MEDIUM',
            'outliers': 'LOW',
            'missing_data': 'MEDIUM'
        }
        
        base_severity = severity_map.get(flag_type, 'LOW')
        
        # Adjust based on count
        if count > 50:
            if base_severity == 'LOW':
                return 'MEDIUM'
            elif base_severity == 'MEDIUM':
                return 'HIGH'
            elif base_severity == 'HIGH':
                return 'CRITICAL'
        
        return base_severity
