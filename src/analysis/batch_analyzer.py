"""
Advanced Batch Analysis and Trend Visualization Module

Provides comprehensive trend analysis, timeline visualization, and 
PDF report generation for batch predictions in heat exchanger fouling monitoring.

Author: Heat Exchanger ML System - Enhanced Edition
"""

import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st
from datetime import datetime, timedelta
import io
from reportlab.lib.pagesizes import letter, A4
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Image, PageBreak, Table, TableStyle
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.lib import colors
import base64

class BatchAnalyzer:
    """Advanced batch analysis and visualization for fouling predictions."""
    
    def __init__(self, maintenance_thresholds=None):
        self.maintenance_thresholds = maintenance_thresholds or {
            'fouling_factor_critical': 0.0004,
            'fouling_factor_warning': 0.0003,
            'fouling_factor_caution': 0.0002
        }
        
    def create_trend_visualization(self, batch_data, predictions_reg, predictions_clf, 
                                 time_column=None, operating_time_column='operating_time'):
        """
        Create comprehensive trend visualization for batch predictions.
        
        Args:
            batch_data: DataFrame with input parameters
            predictions_reg: Array of regression predictions (fouling factors)
            predictions_clf: Array of classification predictions (fouling status)
            time_column: Optional column name for time axis (if None, uses index)
            operating_time_column: Column name for operating time
        
        Returns:
            plotly.graph_objects.Figure: Interactive trend plot
        """
        
        # Prepare data for visualization
        n_samples = len(batch_data)
        
        # Create time axis
        if time_column and time_column in batch_data.columns:
            time_axis = batch_data[time_column]
            x_title = f"Time ({time_column})"
        elif operating_time_column in batch_data.columns:
            time_axis = batch_data[operating_time_column]
            x_title = "Operating Time (hours)"
        else:
            time_axis = range(n_samples)
            x_title = "Sample Index"
        
        # Create subplot figure
        fig = make_subplots(
            rows=3, cols=1,
            subplot_titles=(
                "Fouling Factor Trend with Thresholds",
                "Fouling Status Classification",
                "Key Operating Parameters"
            ),
            specs=[[{"secondary_y": False}],
                   [{"secondary_y": False}],
                   [{"secondary_y": True}]],
            vertical_spacing=0.08,
            row_heights=[0.4, 0.25, 0.35]
        )
        
        # 1. Fouling Factor Trend with Thresholds
        fig.add_trace(
            go.Scatter(
                x=time_axis,
                y=predictions_reg,
                mode='lines+markers',
                name='Predicted Fouling Factor',
                line=dict(color='blue', width=3),
                marker=dict(size=6),
                hovertemplate='Time: %{x}<br>Fouling Factor: %{y:.6f}<br><extra></extra>'
            ),
            row=1, col=1
        )
        
        # Add threshold lines
        fig.add_hline(
            y=self.maintenance_thresholds['fouling_factor_critical'],
            line_dash="dash", line_color="red", line_width=2,
            annotation_text="Critical Threshold",
            row=1, col=1
        )
        
        fig.add_hline(
            y=self.maintenance_thresholds['fouling_factor_warning'],
            line_dash="dash", line_color="orange", line_width=2,
            annotation_text="Warning Threshold",
            row=1, col=1
        )
        
        fig.add_hline(
            y=self.maintenance_thresholds['fouling_factor_caution'],
            line_dash="dash", line_color="yellow", line_width=2,
            annotation_text="Caution Threshold",
            row=1, col=1
        )
        
        # Color-code points based on thresholds
        colors_map = []
        for val in predictions_reg:
            if val >= self.maintenance_thresholds['fouling_factor_critical']:
                colors_map.append('red')
            elif val >= self.maintenance_thresholds['fouling_factor_warning']:
                colors_map.append('orange')
            elif val >= self.maintenance_thresholds['fouling_factor_caution']:
                colors_map.append('yellow')
            else:
                colors_map.append('green')
        
        fig.add_trace(
            go.Scatter(
                x=time_axis,
                y=predictions_reg,
                mode='markers',
                name='Risk Level',
                marker=dict(color=colors_map, size=8, opacity=0.7),
                showlegend=False,
                hovertemplate='Risk Level: %{marker.color}<br>Value: %{y:.6f}<extra></extra>'
            ),
            row=1, col=1
        )
        
        # 2. Fouling Status Classification
        status_colors = ['green' if x == 0 else 'red' for x in predictions_clf]
        fig.add_trace(
            go.Scatter(
                x=time_axis,
                y=predictions_clf,
                mode='markers',
                name='Fouling Status',
                marker=dict(color=status_colors, size=10, symbol='square'),
                hovertemplate='Time: %{x}<br>Status: %{y} (0=Clean, 1=Fouled)<extra></extra>'
            ),
            row=2, col=1
        )
        
        # 3. Key Operating Parameters
        if 'thermal_efficiency' in batch_data.columns:
            fig.add_trace(
                go.Scatter(
                    x=time_axis,
                    y=batch_data['thermal_efficiency'],
                    mode='lines',
                    name='Thermal Efficiency (%)',
                    line=dict(color='purple', width=2),
                    yaxis='y'
                ),
                row=3, col=1
            )
        
        if 'inlet_temp_hot' in batch_data.columns:
            fig.add_trace(
                go.Scatter(
                    x=time_axis,
                    y=batch_data['inlet_temp_hot'],
                    mode='lines',
                    name='Hot Inlet Temp (°C)',
                    line=dict(color='red', width=2, dash='dot'),
                    yaxis='y2'
                ),
                row=3, col=1, secondary_y=True
            )
        
        # Update layout
        fig.update_layout(
            title="Heat Exchanger Fouling Analysis - Batch Trends",
            height=800,
            hovermode='x unified',
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
        )
        
        # Update x-axes
        fig.update_xaxes(title_text=x_title, row=3, col=1)
        
        # Update y-axes
        fig.update_yaxes(title_text="Fouling Factor (m²K/W)", row=1, col=1)
        fig.update_yaxes(title_text="Fouling Status", row=2, col=1, range=[-0.1, 1.1])
        fig.update_yaxes(title_text="Efficiency (%)", row=3, col=1)
        fig.update_yaxes(title_text="Temperature (°C)", secondary_y=True, row=3, col=1)
        
        return fig
    
    def create_alarm_timeline(self, batch_data, predictions_reg, time_column=None):
        """
        Create an alarm timeline showing when thresholds are exceeded.
        
        Args:
            batch_data: DataFrame with input parameters
            predictions_reg: Array of regression predictions
            time_column: Optional time column
        
        Returns:
            plotly.graph_objects.Figure: Alarm timeline
        """
        
        # Prepare time axis
        if time_column and time_column in batch_data.columns:
            time_axis = batch_data[time_column]
        elif 'operating_time' in batch_data.columns:
            time_axis = batch_data['operating_time']
        else:
            time_axis = range(len(batch_data))
        
        # Find alarm points
        critical_points = []
        warning_points = []
        caution_points = []
        
        for i, (time_val, fouling_val) in enumerate(zip(time_axis, predictions_reg)):
            if fouling_val >= self.maintenance_thresholds['fouling_factor_critical']:
                critical_points.append((time_val, fouling_val, i))
            elif fouling_val >= self.maintenance_thresholds['fouling_factor_warning']:
                warning_points.append((time_val, fouling_val, i))
            elif fouling_val >= self.maintenance_thresholds['fouling_factor_caution']:
                caution_points.append((time_val, fouling_val, i))
        
        # Create timeline figure
        fig = go.Figure()
        
        # Add alarm points
        if critical_points:
            times, values, indices = zip(*critical_points)
            fig.add_trace(go.Scatter(
                x=times, y=[1]*len(times),
                mode='markers+text',
                marker=dict(color='red', size=15, symbol='triangle-up'),
                text=[f"CRITICAL<br>Sample {i}" for i in indices],
                textposition="top center",
                name="Critical Alarms",
                hovertemplate='Time: %{x}<br>Fouling: %{customdata:.6f}<br>Status: CRITICAL<extra></extra>',
                customdata=values
            ))
        
        if warning_points:
            times, values, indices = zip(*warning_points)
            fig.add_trace(go.Scatter(
                x=times, y=[0.5]*len(times),
                mode='markers+text',
                marker=dict(color='orange', size=12, symbol='diamond'),
                text=[f"WARNING<br>Sample {i}" for i in indices],
                textposition="top center",
                name="Warning Alarms",
                hovertemplate='Time: %{x}<br>Fouling: %{customdata:.6f}<br>Status: WARNING<extra></extra>',
                customdata=values
            ))
        
        if caution_points:
            times, values, indices = zip(*caution_points)
            fig.add_trace(go.Scatter(
                x=times, y=[0]*len(times),
                mode='markers+text',
                marker=dict(color='yellow', size=10, symbol='circle'),
                text=[f"CAUTION<br>Sample {i}" for i in indices],
                textposition="top center",
                name="Caution Alarms",
                hovertemplate='Time: %{x}<br>Fouling: %{customdata:.6f}<br>Status: CAUTION<extra></extra>',
                customdata=values
            ))
        
        fig.update_layout(
            title="Fouling Alarm Timeline",
            xaxis_title="Time / Operating Hours",
            yaxis_title="Alarm Level",
            yaxis=dict(tickmode='array', tickvals=[0, 0.5, 1], 
                      ticktext=['Caution', 'Warning', 'Critical']),
            height=400,
            hovermode='closest'
        )
        
        return fig
    
    def generate_batch_summary_stats(self, batch_data, predictions_reg, predictions_clf):
        """
        Generate comprehensive summary statistics for batch predictions.
        
        Returns:
            dict: Summary statistics
        """
        
        total_samples = len(predictions_reg)
        
        # Threshold exceedances
        critical_count = sum(predictions_reg >= self.maintenance_thresholds['fouling_factor_critical'])
        warning_count = sum(predictions_reg >= self.maintenance_thresholds['fouling_factor_warning'])
        caution_count = sum(predictions_reg >= self.maintenance_thresholds['fouling_factor_caution'])
        
        # Classification stats
        fouled_count = sum(predictions_clf)
        clean_count = total_samples - fouled_count
        
        # Statistical measures
        fouling_stats = {
            'mean': np.mean(predictions_reg),
            'std': np.std(predictions_reg),
            'min': np.min(predictions_reg),
            'max': np.max(predictions_reg),
            'median': np.median(predictions_reg),
            'q25': np.percentile(predictions_reg, 25),
            'q75': np.percentile(predictions_reg, 75)
        }
        
        summary = {
            'total_samples': total_samples,
            'threshold_exceedances': {
                'critical': {'count': critical_count, 'percentage': (critical_count/total_samples)*100},
                'warning': {'count': warning_count, 'percentage': (warning_count/total_samples)*100},
                'caution': {'count': caution_count, 'percentage': (caution_count/total_samples)*100}
            },
            'classification_results': {
                'fouled': {'count': fouled_count, 'percentage': (fouled_count/total_samples)*100},
                'clean': {'count': clean_count, 'percentage': (clean_count/total_samples)*100}
            },
            'fouling_statistics': fouling_stats,
            'risk_assessment': self._assess_batch_risk(fouling_stats, critical_count, warning_count, total_samples)
        }
        
        return summary
    
    def _assess_batch_risk(self, fouling_stats, critical_count, warning_count, total_samples):
        """Assess overall batch risk level."""
        
        risk_score = 0
        
        # High mean fouling factor
        if fouling_stats['mean'] > self.maintenance_thresholds['fouling_factor_warning']:
            risk_score += 30
        elif fouling_stats['mean'] > self.maintenance_thresholds['fouling_factor_caution']:
            risk_score += 15
            
        # High variability
        if fouling_stats['std'] > 0.0001:
            risk_score += 20
            
        # Critical exceedances
        critical_percentage = (critical_count / total_samples) * 100
        if critical_percentage > 20:
            risk_score += 40
        elif critical_percentage > 10:
            risk_score += 25
        elif critical_percentage > 5:
            risk_score += 15
            
        # Warning exceedances
        warning_percentage = (warning_count / total_samples) * 100
        if warning_percentage > 30:
            risk_score += 20
        elif warning_percentage > 15:
            risk_score += 10
            
        # Determine risk level
        if risk_score >= 70:
            return {"level": "HIGH", "score": risk_score, "action": "Immediate maintenance required"}
        elif risk_score >= 40:
            return {"level": "MEDIUM", "score": risk_score, "action": "Schedule maintenance soon"}
        elif risk_score >= 20:
            return {"level": "LOW", "score": risk_score, "action": "Monitor closely"}
        else:
            return {"level": "MINIMAL", "score": risk_score, "action": "Normal operation"}

def create_batch_pdf_report(batch_data, predictions_reg, predictions_clf, summary_stats, 
                           trend_fig, alarm_fig, filename="fouling_batch_report.pdf"):
    """
    Generate a comprehensive PDF report for batch analysis.
    
    Args:
        batch_data: Input batch data DataFrame
        predictions_reg: Regression predictions
        predictions_clf: Classification predictions  
        summary_stats: Summary statistics dictionary
        trend_fig: Plotly trend figure
        alarm_fig: Plotly alarm timeline figure
        filename: Output filename
        
    Returns:
        bytes: PDF report as bytes
    """
    
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=A4)
    
    # Styles
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        'CustomTitle',
        parent=styles['Heading1'],
        fontSize=16,
        spaceAfter=30,
        alignment=1  # Center alignment
    )
    
    story = []
    
    # Title
    story.append(Paragraph("Heat Exchanger Fouling Analysis Report", title_style))
    story.append(Spacer(1, 20))
    
    # Report metadata
    report_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    story.append(Paragraph(f"<b>Generated:</b> {report_time}", styles['Normal']))
    story.append(Paragraph(f"<b>Samples Analyzed:</b> {summary_stats['total_samples']}", styles['Normal']))
    story.append(Spacer(1, 20))
    
    # Executive Summary
    story.append(Paragraph("Executive Summary", styles['Heading2']))
    risk_info = summary_stats['risk_assessment']
    story.append(Paragraph(f"<b>Overall Risk Level:</b> {risk_info['level']}", styles['Normal']))
    story.append(Paragraph(f"<b>Risk Score:</b> {risk_info['score']}/100", styles['Normal']))
    story.append(Paragraph(f"<b>Recommended Action:</b> {risk_info['action']}", styles['Normal']))
    story.append(Spacer(1, 20))
    
    # Summary Statistics Table
    story.append(Paragraph("Summary Statistics", styles['Heading2']))
    
    data = [
        ['Metric', 'Value', 'Percentage'],
        ['Critical Threshold Exceedances', str(summary_stats['threshold_exceedances']['critical']['count']), 
         f"{summary_stats['threshold_exceedances']['critical']['percentage']:.1f}%"],
        ['Warning Threshold Exceedances', str(summary_stats['threshold_exceedances']['warning']['count']), 
         f"{summary_stats['threshold_exceedances']['warning']['percentage']:.1f}%"],
        ['Fouled Samples', str(summary_stats['classification_results']['fouled']['count']), 
         f"{summary_stats['classification_results']['fouled']['percentage']:.1f}%"],
        ['Mean Fouling Factor', f"{summary_stats['fouling_statistics']['mean']:.6f}", ''],
        ['Max Fouling Factor', f"{summary_stats['fouling_statistics']['max']:.6f}", ''],
        ['Std Deviation', f"{summary_stats['fouling_statistics']['std']:.6f}", '']
    ]
    
    table = Table(data)
    table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), colors.grey),
        ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
        ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
        ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
        ('FONTSIZE', (0, 0), (-1, 0), 12),
        ('BOTTOMPADDING', (0, 0), (-1, 0), 12),
        ('BACKGROUND', (0, 1), (-1, -1), colors.beige),
        ('GRID', (0, 0), (-1, -1), 1, colors.black)
    ]))
    
    story.append(table)
    story.append(PageBreak())
    
    # Convert Plotly figures to images and add to PDF
    # Note: In a production environment, you'd want to save these as temporary files
    # and include them in the PDF. For now, we'll include a placeholder.
    
    story.append(Paragraph("Trend Analysis Charts", styles['Heading2']))
    story.append(Paragraph("Trend visualization charts would be embedded here in the full implementation.", styles['Normal']))
    story.append(Spacer(1, 20))
    
    story.append(Paragraph("Recommendations", styles['Heading2']))
    
    # Generate recommendations based on analysis
    recommendations = []
    
    if summary_stats['threshold_exceedances']['critical']['count'] > 0:
        recommendations.append("• Immediate cleaning/maintenance required due to critical fouling levels")
    
    if summary_stats['fouling_statistics']['std'] > 0.0001:
        recommendations.append("• High variability in fouling suggests inconsistent operating conditions")
    
    if summary_stats['classification_results']['fouled']['percentage'] > 50:
        recommendations.append("• More than 50% of samples show fouling - review operating procedures")
    
    if not recommendations:
        recommendations.append("• System operating within normal parameters")
        recommendations.append("• Continue routine monitoring")
    
    for rec in recommendations:
        story.append(Paragraph(rec, styles['Normal']))
    
    # Build PDF
    doc.build(story)
    buffer.seek(0)
    return buffer.getvalue()
