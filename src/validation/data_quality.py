"""
Data Quality and Validation Module for Heat Exchanger Fouling Prediction

This module provides comprehensive data quality checks and validation capabilities:
- Input data validation and range checking
- Data quality diagnostics and reporting
- Automated data cleaning suggestions
- Missing value detection and handling
- Outlier detection and flagging

Author: Heat Exchanger ML System - Enhanced Edition
"""

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st
from typing import Dict, List, Tuple, Optional, Any
import warnings
warnings.filterwarnings('ignore')


class DataQualityValidator:
    """
    Comprehensive data quality validation and diagnostic system.
    """
    
    def __init__(self):
        """Initialize the data quality validator with heat exchanger-specific rules."""
        
        # Define expected ranges for heat exchanger parameters
        self.parameter_ranges = {
            'inlet_temp_hot': {'min': 60, 'max': 200, 'unit': '°C', 'critical_min': 80, 'critical_max': 180},
            'outlet_temp_hot': {'min': 40, 'max': 180, 'unit': '°C', 'critical_min': 60, 'critical_max': 160},
            'inlet_temp_cold': {'min': 5, 'max': 60, 'unit': '°C', 'critical_min': 10, 'critical_max': 50},
            'outlet_temp_cold': {'min': 10, 'max': 80, 'unit': '°C', 'critical_min': 15, 'critical_max': 70},
            'inlet_pressure_hot': {'min': 1, 'max': 15, 'unit': 'bar', 'critical_min': 2, 'critical_max': 12},
            'outlet_pressure_hot': {'min': 0.5, 'max': 14, 'unit': 'bar', 'critical_min': 1.5, 'critical_max': 11},
            'inlet_pressure_cold': {'min': 1, 'max': 10, 'unit': 'bar', 'critical_min': 1.5, 'critical_max': 8},
            'outlet_pressure_cold': {'min': 0.5, 'max': 9, 'unit': 'bar', 'critical_min': 1, 'critical_max': 7},
            'flow_rate_hot': {'min': 5, 'max': 100, 'unit': 'kg/s', 'critical_min': 10, 'critical_max': 80},
            'flow_rate_cold': {'min': 5, 'max': 150, 'unit': 'kg/s', 'critical_min': 10, 'critical_max': 120},
            'operating_time': {'min': 0, 'max': 50000, 'unit': 'hours', 'critical_min': 10, 'critical_max': 20000}
        }
        
        # Physical consistency rules
        self.consistency_rules = [
            {
                'name': 'Hot side temperature drop',
                'rule': lambda df: df['inlet_temp_hot'] > df['outlet_temp_hot'],
                'error_msg': 'Hot side inlet temperature must be higher than outlet temperature',
                'severity': 'critical'
            },
            {
                'name': 'Cold side temperature rise',
                'rule': lambda df: df['outlet_temp_cold'] > df['inlet_temp_cold'],
                'error_msg': 'Cold side outlet temperature must be higher than inlet temperature',
                'severity': 'critical'
            },
            {
                'name': 'Hot side pressure drop',
                'rule': lambda df: df['inlet_pressure_hot'] >= df['outlet_pressure_hot'],
                'error_msg': 'Hot side inlet pressure should be higher than or equal to outlet pressure',
                'severity': 'warning'
            },
            {
                'name': 'Cold side pressure drop',
                'rule': lambda df: df['inlet_pressure_cold'] >= df['outlet_pressure_cold'],
                'error_msg': 'Cold side inlet pressure should be higher than or equal to outlet pressure',
                'severity': 'warning'
            },
            {
                'name': 'Temperature crossover check',
                'rule': lambda df: df['inlet_temp_hot'] > df['outlet_temp_cold'],
                'error_msg': 'Hot inlet temperature should be higher than cold outlet temperature',
                'severity': 'warning'
            },
            {
                'name': 'Minimum temperature difference',
                'rule': lambda df: (df['inlet_temp_hot'] - df['inlet_temp_cold']) > 10,
                'error_msg': 'Temperature difference between hot and cold inlet should be > 10°C',
                'severity': 'caution'
            }
        ]
        
    def validate_dataframe(self, df: pd.DataFrame) -> Dict:
        """
        Perform comprehensive validation on input dataframe.
        
        Args:
            df (pd.DataFrame): Input data to validate
            
        Returns:
            dict: Comprehensive validation report
        """
        validation_report = {
            'data_shape': df.shape,
            'validation_timestamp': pd.Timestamp.now(),
            'overall_quality': 'Good',  # Will be updated based on findings
            'issues': {
                'critical': [],
                'warnings': [],
                'cautions': [],
                'info': []
            },
            'statistics': {},
            'recommendations': [],
            'passed_validation': True
        }
        
        # 1. Basic data structure validation
        self._validate_structure(df, validation_report)
        
        # 2. Missing values check
        self._check_missing_values(df, validation_report)
        
        # 3. Data type validation
        self._validate_data_types(df, validation_report)
        
        # 4. Range validation
        self._validate_ranges(df, validation_report)
        
        # 5. Outlier detection
        self._detect_outliers(df, validation_report)
        
        # 6. Physical consistency checks
        self._check_physical_consistency(df, validation_report)
        
        # 7. Calculate statistics
        self._calculate_statistics(df, validation_report)
        
        # 8. Determine overall quality and generate recommendations
        self._assess_overall_quality(validation_report)
        
        return validation_report
    
    def _validate_structure(self, df: pd.DataFrame, report: Dict):
        """Validate basic dataframe structure."""
        required_columns = list(self.parameter_ranges.keys())
        missing_columns = [col for col in required_columns if col not in df.columns]
        extra_columns = [col for col in df.columns if col not in required_columns]
        
        if missing_columns:
            report['issues']['critical'].append({
                'type': 'missing_columns',
                'message': f"Missing required columns: {missing_columns}",
                'affected_columns': missing_columns
            })
            report['passed_validation'] = False
            
        if extra_columns:
            report['issues']['info'].append({
                'type': 'extra_columns',
                'message': f"Extra columns detected: {extra_columns}",
                'affected_columns': extra_columns
            })
            
        if df.empty:
            report['issues']['critical'].append({
                'type': 'empty_dataframe',
                'message': "Input dataframe is empty"
            })
            report['passed_validation'] = False
    
    def _check_missing_values(self, df: pd.DataFrame, report: Dict):
        """Check for missing values."""
        missing_stats = df.isnull().sum()
        total_missing = missing_stats.sum()
        
        if total_missing > 0:
            missing_percentage = (missing_stats / len(df)) * 100
            
            for column, missing_count in missing_stats.items():
                if missing_count > 0:
                    percentage = missing_percentage[column]
                    
                    if percentage > 20:
                        severity = 'critical'
                    elif percentage > 5:
                        severity = 'warnings'
                    else:
                        severity = 'cautions'
                        
                    report['issues'][severity].append({
                        'type': 'missing_values',
                        'message': f"Column '{column}' has {missing_count} missing values ({percentage:.1f}%)",
                        'column': column,
                        'missing_count': int(missing_count),
                        'missing_percentage': float(percentage)
                    })
                    
            report['recommendations'].append(
                f"Handle {total_missing} missing values using interpolation or median imputation"
            )
    
    def _validate_data_types(self, df: pd.DataFrame, report: Dict):
        """Validate data types."""
        for column in df.columns:
            if column in self.parameter_ranges:
                if not pd.api.types.is_numeric_dtype(df[column]):
                    report['issues']['warnings'].append({
                        'type': 'data_type',
                        'message': f"Column '{column}' should be numeric but is {df[column].dtype}",
                        'column': column,
                        'current_dtype': str(df[column].dtype)
                    })
    
    def _validate_ranges(self, df: pd.DataFrame, report: Dict):
        """Validate parameter ranges."""
        for column, ranges in self.parameter_ranges.items():
            if column in df.columns:
                col_data = df[column].dropna()
                
                if len(col_data) == 0:
                    continue
                    
                # Check absolute limits
                below_min = (col_data < ranges['min']).sum()
                above_max = (col_data > ranges['max']).sum()
                
                # Check critical limits
                below_critical_min = (col_data < ranges['critical_min']).sum()
                above_critical_max = (col_data > ranges['critical_max']).sum()
                
                if below_min > 0 or above_max > 0:
                    report['issues']['critical'].append({
                        'type': 'range_violation',
                        'message': f"Column '{column}' has values outside acceptable range [{ranges['min']}-{ranges['max']} {ranges['unit']}]",
                        'column': column,
                        'below_min': int(below_min),
                        'above_max': int(above_max),
                        'expected_range': f"{ranges['min']}-{ranges['max']} {ranges['unit']}"
                    })
                    
                if below_critical_min > 0 or above_critical_max > 0:
                    report['issues']['warnings'].append({
                        'type': 'critical_range_violation',
                        'message': f"Column '{column}' has values outside critical range [{ranges['critical_min']}-{ranges['critical_max']} {ranges['unit']}]",
                        'column': column,
                        'below_critical_min': int(below_critical_min),
                        'above_critical_max': int(above_critical_max),
                        'critical_range': f"{ranges['critical_min']}-{ranges['critical_max']} {ranges['unit']}"
                    })
    
    def _detect_outliers(self, df: pd.DataFrame, report: Dict):
        """Detect outliers using IQR method."""
        numeric_columns = df.select_dtypes(include=[np.number]).columns
        
        for column in numeric_columns:
            if column in self.parameter_ranges:
                col_data = df[column].dropna()
                
                if len(col_data) < 4:  # Need at least 4 points for quartiles
                    continue
                    
                Q1 = col_data.quantile(0.25)
                Q3 = col_data.quantile(0.75)
                IQR = Q3 - Q1
                
                lower_bound = Q1 - 1.5 * IQR
                upper_bound = Q3 + 1.5 * IQR
                
                outliers = ((col_data < lower_bound) | (col_data > upper_bound)).sum()
                
                if outliers > 0:
                    outlier_percentage = (outliers / len(col_data)) * 100
                    
                    severity = 'warnings' if outlier_percentage > 10 else 'cautions'
                    
                    report['issues'][severity].append({
                        'type': 'outliers',
                        'message': f"Column '{column}' has {outliers} outliers ({outlier_percentage:.1f}%)",
                        'column': column,
                        'outlier_count': int(outliers),
                        'outlier_percentage': float(outlier_percentage),
                        'bounds': f"[{lower_bound:.2f}, {upper_bound:.2f}]"
                    })
    
    def _check_physical_consistency(self, df: pd.DataFrame, report: Dict):
        """Check physical consistency rules."""
        for rule in self.consistency_rules:
            try:
                violations = ~rule['rule'](df)
                violation_count = violations.sum()
                
                if violation_count > 0:
                    violation_percentage = (violation_count / len(df)) * 100
                    
                    report['issues'][rule['severity']].append({
                        'type': 'physical_consistency',
                        'message': f"{rule['error_msg']} ({violation_count} violations, {violation_percentage:.1f}%)",
                        'rule_name': rule['name'],
                        'violation_count': int(violation_count),
                        'violation_percentage': float(violation_percentage)
                    })
                    
            except Exception as e:
                report['issues']['info'].append({
                    'type': 'consistency_check_error',
                    'message': f"Could not check rule '{rule['name']}': {str(e)}"
                })
    
    def _calculate_statistics(self, df: pd.DataFrame, report: Dict):
        """Calculate descriptive statistics."""
        numeric_df = df.select_dtypes(include=[np.number])
        
        if not numeric_df.empty:
            report['statistics'] = {
                'descriptive': numeric_df.describe().to_dict(),
                'correlation_matrix': numeric_df.corr().to_dict(),
                'data_completeness': ((len(df) - df.isnull().sum()) / len(df) * 100).to_dict()
            }
    
    def _assess_overall_quality(self, report: Dict):
        """Assess overall data quality and generate recommendations."""
        critical_count = len(report['issues']['critical'])
        warning_count = len(report['issues']['warnings'])
        caution_count = len(report['issues']['cautions'])
        
        # Determine overall quality
        if critical_count > 0:
            report['overall_quality'] = 'Poor'
            report['passed_validation'] = False
            report['recommendations'].append("Critical issues detected. Data cleaning required before model prediction.")
        elif warning_count > 3:
            report['overall_quality'] = 'Fair'
            report['recommendations'].append("Multiple warnings detected. Review data quality before proceeding.")
        elif warning_count > 0 or caution_count > 5:
            report['overall_quality'] = 'Good'
            report['recommendations'].append("Minor issues detected. Monitor data quality.")
        else:
            report['overall_quality'] = 'Excellent'
            report['recommendations'].append("Data quality is excellent. Safe to proceed with model prediction.")
        
        # Generate specific recommendations
        if critical_count == 0 and warning_count == 0:
            report['recommendations'].append("Consider implementing automated data monitoring for continuous quality assurance.")
    
    def create_quality_dashboard(self, validation_report: Dict) -> Dict:
        """
        Create visualizations for data quality dashboard.
        
        Args:
            validation_report (dict): Validation report from validate_dataframe
            
        Returns:
            dict: Dictionary of plotly figures
        """
        plots = {}
        
        # 1. Overall Quality Summary
        plots['quality_summary'] = self._create_quality_summary_plot(validation_report)
        
        # 2. Issues by Severity
        plots['issues_by_severity'] = self._create_issues_severity_plot(validation_report)
        
        # 3. Data Completeness
        if 'statistics' in validation_report and 'data_completeness' in validation_report['statistics']:
            plots['data_completeness'] = self._create_completeness_plot(validation_report)
        
        return plots
    
    def _create_quality_summary_plot(self, report: Dict):
        """Create overall quality summary visualization."""
        quality_score = self._calculate_quality_score(report)
        
        fig = go.Figure(go.Indicator(
            mode = "gauge+number+delta",
            value = quality_score,
            domain = {'x': [0, 1], 'y': [0, 1]},
            title = {'text': "Data Quality Score"},
            delta = {'reference': 80},
            gauge = {
                'axis': {'range': [None, 100]},
                'bar': {'color': "darkblue"},
                'steps': [
                    {'range': [0, 50], 'color': "lightgray"},
                    {'range': [50, 80], 'color': "yellow"},
                    {'range': [80, 100], 'color': "lightgreen"}
                ],
                'threshold': {
                    'line': {'color': "red", 'width': 4},
                    'thickness': 0.75,
                    'value': 90
                }
            }
        ))
        
        fig.update_layout(height=400, title="Overall Data Quality Assessment")
        return fig
    
    def _create_issues_severity_plot(self, report: Dict):
        """Create issues by severity visualization."""
        severities = ['critical', 'warnings', 'cautions', 'info']
        counts = [len(report['issues'][sev]) for sev in severities]
        colors = ['red', 'orange', 'yellow', 'blue']
        
        fig = go.Figure(data=[
            go.Bar(x=severities, y=counts, marker_color=colors,
                  text=counts, textposition='auto')
        ])
        
        fig.update_layout(
            title="Data Quality Issues by Severity",
            xaxis_title="Severity Level",
            yaxis_title="Number of Issues",
            height=400
        )
        
        return fig
    
    def _create_completeness_plot(self, report: Dict):
        """Create data completeness visualization."""
        completeness_data = report['statistics']['data_completeness']
        
        columns = list(completeness_data.keys())
        completeness = list(completeness_data.values())
        
        colors = ['red' if x < 95 else 'orange' if x < 99 else 'green' for x in completeness]
        
        fig = go.Figure(data=[
            go.Bar(x=columns, y=completeness, marker_color=colors,
                  text=[f"{x:.1f}%" for x in completeness], textposition='auto')
        ])
        
        fig.update_layout(
            title="Data Completeness by Column",
            xaxis_title="Columns",
            yaxis_title="Completeness (%)",
            height=400,
            yaxis=dict(range=[0, 105])
        )
        
        return fig
    
    def _calculate_quality_score(self, report: Dict) -> float:
        """Calculate overall data quality score (0-100)."""
        base_score = 100
        
        # Deduct points for issues
        critical_penalty = len(report['issues']['critical']) * 20
        warning_penalty = len(report['issues']['warnings']) * 10
        caution_penalty = len(report['issues']['cautions']) * 5
        info_penalty = len(report['issues']['info']) * 1
        
        total_penalty = critical_penalty + warning_penalty + caution_penalty + info_penalty
        
        final_score = max(0, base_score - total_penalty)
        
        return final_score
    
    def suggest_data_cleaning(self, validation_report: Dict) -> List[Dict]:
        """
        Generate specific data cleaning suggestions based on validation results.
        
        Args:
            validation_report (dict): Validation report
            
        Returns:
            list: List of cleaning suggestions with actions
        """
        suggestions = []
        
        for severity in ['critical', 'warnings', 'cautions']:
            for issue in validation_report['issues'][severity]:
                
                if issue['type'] == 'missing_values':
                    suggestions.append({
                        'issue': issue['message'],
                        'action': f"Fill missing values in '{issue['column']}' using median imputation or interpolation",
                        'code': f"df['{issue['column']}'].fillna(df['{issue['column']}'].median(), inplace=True)",
                        'priority': 'high' if severity == 'critical' else 'medium'
                    })
                    
                elif issue['type'] == 'range_violation':
                    suggestions.append({
                        'issue': issue['message'],
                        'action': f"Clip values in '{issue['column']}' to acceptable range or investigate data source",
                        'code': f"df['{issue['column']}'] = df['{issue['column']}'].clip({self.parameter_ranges[issue['column']]['min']}, {self.parameter_ranges[issue['column']]['max']})",
                        'priority': 'high'
                    })
                    
                elif issue['type'] == 'outliers':
                    suggestions.append({
                        'issue': issue['message'],
                        'action': f"Review outliers in '{issue['column']}' - consider winsorization or removal",
                        'code': f"# Review outliers: df['{issue['column']}'].describe()",
                        'priority': 'medium'
                    })
                    
                elif issue['type'] == 'physical_consistency':
                    suggestions.append({
                        'issue': issue['message'],
                        'action': f"Check data source for physical consistency issues: {issue['rule_name']}",
                        'code': "# Manual review required - check data source",
                        'priority': 'high' if severity == 'critical' else 'medium'
                    })
        
        return suggestions


def validate_single_record(record_dict: Dict) -> Dict:
    """
    Validate a single record (for manual input validation).
    
    Args:
        record_dict (dict): Single record as dictionary
        
    Returns:
        dict: Validation results
    """
    df = pd.DataFrame([record_dict])
    validator = DataQualityValidator()
    return validator.validate_dataframe(df)


def get_parameter_info() -> Dict:
    """
    Get information about expected parameter ranges.
    
    Returns:
        dict: Parameter information for user guidance
    """
    validator = DataQualityValidator()
    return validator.parameter_ranges
