"""
Industrial Maintenance Recommendation System for Heat Exchanger Fouling

This module provides intelligent maintenance recommendations based on:
- Fouling factor predictions and trends
- Operating time and conditions
- Configurable thresholds and maintenance strategies
- Cost-benefit analysis for maintenance timing
- Alert generation and escalation

Author: Heat Exchanger ML System - Enhanced Edition
"""

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from datetime import datetime, timedelta
from typing import Dict, List, Tuple, Optional
import streamlit as st
from dataclasses import dataclass, asdict
from enum import Enum
import json


class MaintenanceUrgency(Enum):
    """Maintenance urgency levels."""
    NORMAL = "normal"
    MONITOR = "monitor"  
    PLAN = "plan"
    URGENT = "urgent"
    CRITICAL = "critical"


class MaintenanceType(Enum):
    """Types of maintenance actions."""
    CLEANING = "cleaning"
    INSPECTION = "inspection"
    REPLACEMENT = "replacement"
    OPTIMIZATION = "optimization"


@dataclass
class MaintenanceThresholds:
    """Configurable maintenance thresholds."""
    fouling_factor_monitor: float = 0.0002
    fouling_factor_plan: float = 0.0004
    fouling_factor_urgent: float = 0.0006
    fouling_factor_critical: float = 0.0008
    
    operating_time_monitor: float = 2000  # hours
    operating_time_plan: float = 4000     # hours
    operating_time_urgent: float = 6000   # hours
    operating_time_critical: float = 8000 # hours
    
    thermal_efficiency_min: float = 75.0   # %
    pressure_drop_max_cold: float = 0.5    # bar
    pressure_drop_max_hot: float = 0.8     # bar
    
    trend_slope_threshold: float = 0.00005 # Fouling factor increase per hour
    
    # Cost factors (relative units)
    cleaning_cost: float = 1.0
    inspection_cost: float = 0.3
    replacement_cost: float = 10.0
    downtime_cost_per_hour: float = 5.0
    energy_penalty_factor: float = 0.1


@dataclass 
class MaintenanceRecommendation:
    """Individual maintenance recommendation."""
    urgency: MaintenanceUrgency
    action_type: MaintenanceType
    description: str
    reasoning: List[str]
    estimated_hours_until_action: Optional[float]
    estimated_cost: float
    estimated_savings: float
    priority_score: float
    additional_info: Dict


class MaintenanceAdvisor:
    """
    Intelligent maintenance recommendation system for heat exchangers.
    """
    
    def __init__(self, thresholds: MaintenanceThresholds = None):
        """
        Initialize maintenance advisor.
        
        Args:
            thresholds (MaintenanceThresholds): Custom maintenance thresholds
        """
        self.thresholds = thresholds or MaintenanceThresholds()
        
    def analyze_current_condition(self, 
                                 fouling_factor: float,
                                 operating_time: float,
                                 thermal_efficiency: float,
                                 pressure_drop_cold: float,
                                 pressure_drop_hot: float = None,
                                 additional_features: Dict = None) -> Dict:
        """
        Analyze current heat exchanger condition.
        
        Args:
            fouling_factor (float): Predicted fouling factor
            operating_time (float): Current operating time (hours)
            thermal_efficiency (float): Current thermal efficiency (%)
            pressure_drop_cold (float): Cold side pressure drop (bar)
            pressure_drop_hot (float): Hot side pressure drop (bar)
            additional_features (dict): Additional features for analysis
            
        Returns:
            dict: Comprehensive condition analysis
        """
        analysis = {
            'timestamp': datetime.now(),
            'current_metrics': {
                'fouling_factor': fouling_factor,
                'operating_time': operating_time,
                'thermal_efficiency': thermal_efficiency,
                'pressure_drop_cold': pressure_drop_cold,
                'pressure_drop_hot': pressure_drop_hot or 0.0
            },
            'condition_flags': {},
            'severity_indicators': {},
            'recommendations': []
        }
        
        # Analyze fouling factor
        self._analyze_fouling_factor(fouling_factor, analysis)
        
        # Analyze operating time
        self._analyze_operating_time(operating_time, analysis)
        
        # Analyze thermal efficiency
        self._analyze_thermal_efficiency(thermal_efficiency, analysis)
        
        # Analyze pressure drops
        self._analyze_pressure_drops(pressure_drop_cold, pressure_drop_hot or 0.0, analysis)
        
        # Generate recommendations
        self._generate_recommendations(analysis)
        
        # Calculate overall condition score
        self._calculate_condition_score(analysis)
        
        return analysis
    
    def _analyze_fouling_factor(self, fouling_factor: float, analysis: Dict):
        """Analyze fouling factor against thresholds."""
        if fouling_factor >= self.thresholds.fouling_factor_critical:
            analysis['condition_flags']['fouling_critical'] = True
            analysis['severity_indicators']['fouling'] = 'critical'
        elif fouling_factor >= self.thresholds.fouling_factor_urgent:
            analysis['condition_flags']['fouling_urgent'] = True
            analysis['severity_indicators']['fouling'] = 'urgent'
        elif fouling_factor >= self.thresholds.fouling_factor_plan:
            analysis['condition_flags']['fouling_plan'] = True
            analysis['severity_indicators']['fouling'] = 'plan'
        elif fouling_factor >= self.thresholds.fouling_factor_monitor:
            analysis['condition_flags']['fouling_monitor'] = True
            analysis['severity_indicators']['fouling'] = 'monitor'
        else:
            analysis['severity_indicators']['fouling'] = 'normal'
    
    def _analyze_operating_time(self, operating_time: float, analysis: Dict):
        """Analyze operating time against maintenance intervals."""
        if operating_time >= self.thresholds.operating_time_critical:
            analysis['condition_flags']['time_critical'] = True
            analysis['severity_indicators']['operating_time'] = 'critical'
        elif operating_time >= self.thresholds.operating_time_urgent:
            analysis['condition_flags']['time_urgent'] = True
            analysis['severity_indicators']['operating_time'] = 'urgent'
        elif operating_time >= self.thresholds.operating_time_plan:
            analysis['condition_flags']['time_plan'] = True
            analysis['severity_indicators']['operating_time'] = 'plan'
        elif operating_time >= self.thresholds.operating_time_monitor:
            analysis['condition_flags']['time_monitor'] = True
            analysis['severity_indicators']['operating_time'] = 'monitor'
        else:
            analysis['severity_indicators']['operating_time'] = 'normal'
    
    def _analyze_thermal_efficiency(self, thermal_efficiency: float, analysis: Dict):
        """Analyze thermal efficiency."""
        if thermal_efficiency < self.thresholds.thermal_efficiency_min:
            efficiency_drop = self.thresholds.thermal_efficiency_min - thermal_efficiency
            if efficiency_drop > 15:
                analysis['condition_flags']['efficiency_critical'] = True
                analysis['severity_indicators']['thermal_efficiency'] = 'critical'
            elif efficiency_drop > 10:
                analysis['condition_flags']['efficiency_urgent'] = True
                analysis['severity_indicators']['thermal_efficiency'] = 'urgent'
            elif efficiency_drop > 5:
                analysis['condition_flags']['efficiency_plan'] = True
                analysis['severity_indicators']['thermal_efficiency'] = 'plan'
            else:
                analysis['condition_flags']['efficiency_monitor'] = True
                analysis['severity_indicators']['thermal_efficiency'] = 'monitor'
        else:
            analysis['severity_indicators']['thermal_efficiency'] = 'normal'
    
    def _analyze_pressure_drops(self, pressure_drop_cold: float, pressure_drop_hot: float, analysis: Dict):
        """Analyze pressure drops."""
        # Cold side pressure drop
        if pressure_drop_cold > self.thresholds.pressure_drop_max_cold:
            excess = pressure_drop_cold - self.thresholds.pressure_drop_max_cold
            if excess > 0.3:
                analysis['condition_flags']['pressure_cold_critical'] = True
                analysis['severity_indicators']['pressure_drop_cold'] = 'critical'
            elif excess > 0.2:
                analysis['condition_flags']['pressure_cold_urgent'] = True
                analysis['severity_indicators']['pressure_drop_cold'] = 'urgent'
            elif excess > 0.1:
                analysis['condition_flags']['pressure_cold_plan'] = True
                analysis['severity_indicators']['pressure_drop_cold'] = 'plan'
            else:
                analysis['condition_flags']['pressure_cold_monitor'] = True
                analysis['severity_indicators']['pressure_drop_cold'] = 'monitor'
        else:
            analysis['severity_indicators']['pressure_drop_cold'] = 'normal'
        
        # Hot side pressure drop (if available)
        if pressure_drop_hot > 0:
            if pressure_drop_hot > self.thresholds.pressure_drop_max_hot:
                excess = pressure_drop_hot - self.thresholds.pressure_drop_max_hot
                if excess > 0.4:
                    analysis['condition_flags']['pressure_hot_critical'] = True
                    analysis['severity_indicators']['pressure_drop_hot'] = 'critical'
                elif excess > 0.3:
                    analysis['condition_flags']['pressure_hot_urgent'] = True
                    analysis['severity_indicators']['pressure_drop_hot'] = 'urgent'
                else:
                    analysis['condition_flags']['pressure_hot_plan'] = True
                    analysis['severity_indicators']['pressure_drop_hot'] = 'plan'
            else:
                analysis['severity_indicators']['pressure_drop_hot'] = 'normal'
    
    def _generate_recommendations(self, analysis: Dict):
        """Generate maintenance recommendations based on analysis."""
        recommendations = []
        
        # Get severity levels
        fouling_severity = analysis['severity_indicators'].get('fouling', 'normal')
        time_severity = analysis['severity_indicators'].get('operating_time', 'normal')
        efficiency_severity = analysis['severity_indicators'].get('thermal_efficiency', 'normal')
        pressure_cold_severity = analysis['severity_indicators'].get('pressure_drop_cold', 'normal')
        
        # Critical conditions - immediate action required
        if fouling_severity == 'critical' or any(flag for flag in analysis['condition_flags'] if 'critical' in flag):
            recommendations.append(MaintenanceRecommendation(
                urgency=MaintenanceUrgency.CRITICAL,
                action_type=MaintenanceType.CLEANING,
                description="IMMEDIATE SHUTDOWN AND CLEANING REQUIRED",
                reasoning=[
                    "Critical fouling factor exceeded safety limits",
                    "Risk of permanent damage or complete blockage",
                    "Thermal performance severely compromised"
                ],
                estimated_hours_until_action=0,
                estimated_cost=self.thresholds.cleaning_cost * 1.5 + self.thresholds.downtime_cost_per_hour * 8,
                estimated_savings=self.thresholds.energy_penalty_factor * 100,
                priority_score=10.0,
                additional_info={"emergency_contact": True, "shutdown_required": True}
            ))
        
        # Urgent conditions
        elif fouling_severity == 'urgent' or time_severity == 'urgent':
            hours_until = self._estimate_time_until_critical(analysis)
            recommendations.append(MaintenanceRecommendation(
                urgency=MaintenanceUrgency.URGENT,
                action_type=MaintenanceType.CLEANING,
                description="Schedule immediate cleaning within 24-48 hours",
                reasoning=[
                    f"Fouling factor approaching critical levels: {analysis['current_metrics']['fouling_factor']:.4f}",
                    f"Operating time: {analysis['current_metrics']['operating_time']:.0f} hours",
                    "Risk of reaching critical condition soon"
                ],
                estimated_hours_until_action=hours_until,
                estimated_cost=self.thresholds.cleaning_cost + self.thresholds.downtime_cost_per_hour * 6,
                estimated_savings=self.thresholds.energy_penalty_factor * 50,
                priority_score=8.0,
                additional_info={"max_delay_hours": 48}
            ))
        
        # Planning required
        elif fouling_severity == 'plan' or time_severity == 'plan':
            hours_until = self._estimate_time_until_urgent(analysis)
            recommendations.append(MaintenanceRecommendation(
                urgency=MaintenanceUrgency.PLAN,
                action_type=MaintenanceType.CLEANING,
                description="Plan maintenance within next 1-2 weeks",
                reasoning=[
                    f"Fouling factor increasing: {analysis['current_metrics']['fouling_factor']:.4f}",
                    f"Operating time suggests preventive maintenance: {analysis['current_metrics']['operating_time']:.0f} hours",
                    "Optimal window for planned maintenance"
                ],
                estimated_hours_until_action=hours_until,
                estimated_cost=self.thresholds.cleaning_cost + self.thresholds.downtime_cost_per_hour * 4,
                estimated_savings=self.thresholds.energy_penalty_factor * 25,
                priority_score=6.0,
                additional_info={"planning_window_days": 14}
            ))
        
        # Monitoring required
        elif fouling_severity == 'monitor' or time_severity == 'monitor':
            recommendations.append(MaintenanceRecommendation(
                urgency=MaintenanceUrgency.MONITOR,
                action_type=MaintenanceType.INSPECTION,
                description="Increase monitoring frequency and prepare for maintenance",
                reasoning=[
                    f"Fouling factor entering watch zone: {analysis['current_metrics']['fouling_factor']:.4f}",
                    "Conditions suggest fouling development",
                    "Early intervention opportunity"
                ],
                estimated_hours_until_action=self._estimate_time_until_plan(analysis),
                estimated_cost=self.thresholds.inspection_cost,
                estimated_savings=self.thresholds.energy_penalty_factor * 10,
                priority_score=4.0,
                additional_info={"monitoring_frequency_hours": 24}
            ))
        
        # Additional specific recommendations
        if efficiency_severity in ['urgent', 'critical']:
            recommendations.append(MaintenanceRecommendation(
                urgency=MaintenanceUrgency.URGENT if efficiency_severity == 'critical' else MaintenanceUrgency.PLAN,
                action_type=MaintenanceType.OPTIMIZATION,
                description="Thermal efficiency optimization required",
                reasoning=[
                    f"Thermal efficiency below threshold: {analysis['current_metrics']['thermal_efficiency']:.1f}%",
                    "Significant energy penalty occurring",
                    "Process optimization needed"
                ],
                estimated_hours_until_action=48 if efficiency_severity == 'critical' else 168,
                estimated_cost=self.thresholds.inspection_cost * 2,
                estimated_savings=self.thresholds.energy_penalty_factor * 30,
                priority_score=7.0 if efficiency_severity == 'critical' else 5.0,
                additional_info={"efficiency_target": self.thresholds.thermal_efficiency_min}
            ))
        
        if pressure_cold_severity in ['urgent', 'critical']:
            recommendations.append(MaintenanceRecommendation(
                urgency=MaintenanceUrgency.URGENT if pressure_cold_severity == 'critical' else MaintenanceUrgency.PLAN,
                action_type=MaintenanceType.CLEANING,
                description="Address excessive pressure drop on cold side",
                reasoning=[
                    f"Cold side pressure drop excessive: {analysis['current_metrics']['pressure_drop_cold']:.3f} bar",
                    "Indicates fouling or blockage",
                    "Pumping costs increasing"
                ],
                estimated_hours_until_action=24 if pressure_cold_severity == 'critical' else 72,
                estimated_cost=self.thresholds.cleaning_cost * 0.8,
                estimated_savings=self.thresholds.energy_penalty_factor * 20,
                priority_score=7.5 if pressure_cold_severity == 'critical' else 5.5,
                additional_info={"focus_area": "cold_side"}
            ))
        
        # Normal conditions
        if not recommendations:
            recommendations.append(MaintenanceRecommendation(
                urgency=MaintenanceUrgency.NORMAL,
                action_type=MaintenanceType.INSPECTION,
                description="Continue normal operation with routine monitoring",
                reasoning=[
                    "All parameters within normal operating ranges",
                    "No immediate maintenance required",
                    "Continue standard monitoring protocol"
                ],
                estimated_hours_until_action=None,
                estimated_cost=0,
                estimated_savings=0,
                priority_score=1.0,
                additional_info={"next_inspection_hours": 168}
            ))
        
        # Sort by priority score
        recommendations.sort(key=lambda x: x.priority_score, reverse=True)
        analysis['recommendations'] = recommendations
    
    def _estimate_time_until_critical(self, analysis: Dict) -> float:
        """Estimate hours until critical condition."""
        current_ff = analysis['current_metrics']['fouling_factor']
        critical_ff = self.thresholds.fouling_factor_critical
        
        # Simple linear projection (can be enhanced with trend analysis)
        if current_ff >= critical_ff:
            return 0
        
        # Assume 0.00002 increase per day as default
        daily_increase = 0.00002
        hours_until = (critical_ff - current_ff) / daily_increase * 24
        
        return max(1, min(hours_until, 72))  # Between 1-72 hours
    
    def _estimate_time_until_urgent(self, analysis: Dict) -> float:
        """Estimate hours until urgent condition."""
        current_ff = analysis['current_metrics']['fouling_factor']
        urgent_ff = self.thresholds.fouling_factor_urgent
        
        if current_ff >= urgent_ff:
            return 0
        
        daily_increase = 0.00001
        hours_until = (urgent_ff - current_ff) / daily_increase * 24
        
        return max(24, min(hours_until, 336))  # Between 1-14 days
    
    def _estimate_time_until_plan(self, analysis: Dict) -> float:
        """Estimate hours until planning required."""
        current_ff = analysis['current_metrics']['fouling_factor']
        plan_ff = self.thresholds.fouling_factor_plan
        
        if current_ff >= plan_ff:
            return 0
        
        daily_increase = 0.000005
        hours_until = (plan_ff - current_ff) / daily_increase * 24
        
        return max(168, min(hours_until, 720))  # Between 1-4 weeks
    
    def _calculate_condition_score(self, analysis: Dict):
        """Calculate overall condition score (0-100, higher is better)."""
        base_score = 100
        
        # Deduct points based on severity
        severity_penalties = {
            'critical': 40,
            'urgent': 25,
            'plan': 15,
            'monitor': 5,
            'normal': 0
        }
        
        total_penalty = 0
        for indicator, severity in analysis['severity_indicators'].items():
            total_penalty += severity_penalties.get(severity, 0)
        
        # Apply maximum penalty cap
        total_penalty = min(total_penalty, 80)
        
        condition_score = max(20, base_score - total_penalty)
        analysis['condition_score'] = condition_score
        
        # Add condition description
        if condition_score >= 90:
            analysis['condition_description'] = "Excellent"
        elif condition_score >= 75:
            analysis['condition_description'] = "Good"
        elif condition_score >= 60:
            analysis['condition_description'] = "Fair"
        elif condition_score >= 40:
            analysis['condition_description'] = "Poor"
        else:
            analysis['condition_description'] = "Critical"
    
    def analyze_trend(self, 
                     historical_data: pd.DataFrame,
                     prediction_column: str = 'fouling_factor',
                     time_column: str = 'operating_time') -> Dict:
        """
        Analyze fouling trends over time.
        
        Args:
            historical_data (pd.DataFrame): Historical fouling data
            prediction_column (str): Column containing predictions
            time_column (str): Column containing time data
            
        Returns:
            dict: Trend analysis results
        """
        if len(historical_data) < 3:
            return {"error": "Insufficient data for trend analysis"}
        
        # Sort by time
        data = historical_data.sort_values(time_column).copy()
        
        # Calculate trend
        x = data[time_column].values
        y = data[prediction_column].values
        
        # Linear regression for trend
        slope, intercept = np.polyfit(x, y, 1)
        
        # Calculate R-squared
        y_pred = slope * x + intercept
        ss_res = np.sum((y - y_pred) ** 2)
        ss_tot = np.sum((y - np.mean(y)) ** 2)
        r_squared = 1 - (ss_res / ss_tot) if ss_tot > 0 else 0
        
        # Trend classification
        if abs(slope) < self.thresholds.trend_slope_threshold / 10:
            trend_class = "stable"
        elif slope > self.thresholds.trend_slope_threshold:
            trend_class = "increasing_fast"
        elif slope > 0:
            trend_class = "increasing_slow"
        elif slope < -self.thresholds.trend_slope_threshold:
            trend_class = "decreasing_fast"
        else:
            trend_class = "decreasing_slow"
        
        # Predict future values
        current_time = x[-1]
        future_times = [current_time + h for h in [24, 168, 720]]  # 1 day, 1 week, 1 month
        future_predictions = [slope * t + intercept for t in future_times]
        
        # Risk assessment
        risk_level = "low"
        if any(pred > self.thresholds.fouling_factor_critical for pred in future_predictions):
            risk_level = "critical"
        elif any(pred > self.thresholds.fouling_factor_urgent for pred in future_predictions):
            risk_level = "high"
        elif any(pred > self.thresholds.fouling_factor_plan for pred in future_predictions):
            risk_level = "medium"
        
        return {
            'trend_slope': slope,
            'trend_intercept': intercept,
            'r_squared': r_squared,
            'trend_classification': trend_class,
            'risk_level': risk_level,
            'future_predictions': {
                '24h': future_predictions[0],
                '1week': future_predictions[1],
                '1month': future_predictions[2]
            },
            'data_points': len(data),
            'time_span_hours': float(x[-1] - x[0])
        }
    
    def create_maintenance_dashboard(self, analysis: Dict, trend_analysis: Dict = None) -> Dict:
        """
        Create maintenance dashboard visualizations.
        
        Args:
            analysis (dict): Condition analysis results
            trend_analysis (dict): Trend analysis results
            
        Returns:
            dict: Dictionary of plotly figures
        """
        plots = {}
        
        # 1. Condition Score Gauge
        plots['condition_gauge'] = self._create_condition_gauge(analysis)
        
        # 2. Recommendations Priority Chart
        plots['recommendations'] = self._create_recommendations_chart(analysis)
        
        # 3. Parameter Status Overview
        plots['parameter_status'] = self._create_parameter_status_chart(analysis)
        
        # 4. Trend Analysis (if available)
        if trend_analysis and 'error' not in trend_analysis:
            plots['trend_analysis'] = self._create_trend_plot(trend_analysis)
        
        return plots
    
    def _create_condition_gauge(self, analysis: Dict):
        """Create condition score gauge."""
        score = analysis.get('condition_score', 50)
        
        fig = go.Figure(go.Indicator(
            mode = "gauge+number+delta",
            value = score,
            domain = {'x': [0, 1], 'y': [0, 1]},
            title = {'text': "Heat Exchanger Condition Score"},
            delta = {'reference': 80},
            gauge = {
                'axis': {'range': [None, 100]},
                'bar': {'color': "darkblue"},
                'steps': [
                    {'range': [0, 40], 'color': "red"},
                    {'range': [40, 60], 'color': "orange"},
                    {'range': [60, 80], 'color': "yellow"},
                    {'range': [80, 100], 'color': "lightgreen"}
                ],
                'threshold': {
                    'line': {'color': "red", 'width': 4},
                    'thickness': 0.75,
                    'value': 90
                }
            }
        ))
        
        fig.update_layout(height=400)
        return fig
    
    def _create_recommendations_chart(self, analysis: Dict):
        """Create maintenance recommendations chart."""
        recommendations = analysis.get('recommendations', [])
        
        if not recommendations:
            return go.Figure().add_annotation(text="No recommendations available")
        
        urgencies = [rec.urgency.value for rec in recommendations]
        descriptions = [rec.description[:50] + "..." if len(rec.description) > 50 
                       else rec.description for rec in recommendations]
        priorities = [rec.priority_score for rec in recommendations]
        
        colors = {
            'critical': 'red',
            'urgent': 'orange', 
            'plan': 'yellow',
            'monitor': 'lightblue',
            'normal': 'lightgreen'
        }
        
        bar_colors = [colors.get(urgency, 'gray') for urgency in urgencies]
        
        fig = go.Figure(data=[
            go.Bar(x=priorities, y=descriptions, orientation='h',
                  marker_color=bar_colors,
                  text=[f"Priority: {p:.1f}" for p in priorities],
                  textposition='auto')
        ])
        
        fig.update_layout(
            title="Maintenance Recommendations by Priority",
            xaxis_title="Priority Score",
            yaxis_title="Recommendations",
            height=max(400, len(recommendations) * 60)
        )
        
        return fig
    
    def _create_parameter_status_chart(self, analysis: Dict):
        """Create parameter status overview."""
        severity_indicators = analysis.get('severity_indicators', {})
        
        parameters = list(severity_indicators.keys())
        severities = list(severity_indicators.values())
        
        # Map severities to colors and values
        severity_mapping = {
            'normal': (0, 'lightgreen'),
            'monitor': (1, 'lightblue'),
            'plan': (2, 'yellow'),
            'urgent': (3, 'orange'),
            'critical': (4, 'red')
        }
        
        values = [severity_mapping.get(sev, (0, 'gray'))[0] for sev in severities]
        colors = [severity_mapping.get(sev, (0, 'gray'))[1] for sev in severities]
        
        fig = go.Figure(data=[
            go.Bar(x=parameters, y=values, marker_color=colors,
                  text=severities, textposition='auto')
        ])
        
        fig.update_layout(
            title="Parameter Status Overview",
            xaxis_title="Parameters",
            yaxis_title="Severity Level",
            yaxis=dict(
                tickmode='array',
                tickvals=[0, 1, 2, 3, 4],
                ticktext=['Normal', 'Monitor', 'Plan', 'Urgent', 'Critical']
            ),
            height=400
        )
        
        return fig
    
    def _create_trend_plot(self, trend_analysis: Dict):
        """Create trend analysis plot."""
        # This would be enhanced with actual historical data
        fig = go.Figure()
        
        fig.add_annotation(
            text=f"Trend: {trend_analysis['trend_classification']}<br>"
                 f"Risk Level: {trend_analysis['risk_level']}<br>"
                 f"R²: {trend_analysis['r_squared']:.3f}",
            xref="paper", yref="paper",
            x=0.5, y=0.5, showarrow=False,
            font=dict(size=16)
        )
        
        fig.update_layout(
            title="Fouling Trend Analysis",
            height=400
        )
        
        return fig
    
    def update_thresholds(self, new_thresholds: Dict):
        """
        Update maintenance thresholds.
        
        Args:
            new_thresholds (dict): New threshold values
        """
        for key, value in new_thresholds.items():
            if hasattr(self.thresholds, key):
                setattr(self.thresholds, key, value)
    
    def export_recommendations(self, analysis: Dict, format: str = 'dict') -> any:
        """
        Export recommendations in various formats.
        
        Args:
            analysis (dict): Analysis results
            format (str): Export format ('dict', 'dataframe', 'json')
            
        Returns:
            Recommendations in requested format
        """
        recommendations = analysis.get('recommendations', [])
        
        if format == 'dataframe':
            data = []
            for rec in recommendations:
                rec_dict = asdict(rec)
                rec_dict['urgency'] = rec_dict['urgency'].value
                rec_dict['action_type'] = rec_dict['action_type'].value
                data.append(rec_dict)
            return pd.DataFrame(data)
        
        elif format == 'json':
            data = []
            for rec in recommendations:
                rec_dict = asdict(rec)
                rec_dict['urgency'] = rec_dict['urgency'].value
                rec_dict['action_type'] = rec_dict['action_type'].value
                data.append(rec_dict)
            return json.dumps(data, indent=2, default=str)
        
        else:  # dict format
            return recommendations


def create_default_maintenance_advisor() -> MaintenanceAdvisor:
    """Create maintenance advisor with default settings."""
    return MaintenanceAdvisor()


def get_maintenance_thresholds_config() -> Dict:
    """Get configurable maintenance thresholds for UI."""
    thresholds = MaintenanceThresholds()
    return asdict(thresholds)
