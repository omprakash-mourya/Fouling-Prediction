"""
Educational UX Enhancement Module

Provides tooltips, explanations, and educational content to help users
understand fouling prediction concepts and system functionality.
"""

import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
import pandas as pd
import numpy as np

class EducationalContent:
    """Educational content manager for enhanced UX"""
    
    def __init__(self):
        self.tooltips = self._initialize_tooltips()
        self.tutorials = self._initialize_tutorials()
        self.explanations = self._initialize_explanations()
    
    def _initialize_tooltips(self):
        """Initialize tooltip content"""
        return {
            'fouling_factor': {
                'title': '🔥 Fouling Factor',
                'description': 'A measure of thermal resistance due to deposit buildup on heat exchanger surfaces',
                'detail': '''
                **Fouling Factor (m²·K/W):**
                • **< 0.0001**: Excellent condition, minimal deposits
                • **0.0001-0.0003**: Normal operation, light fouling
                • **0.0003-0.0005**: Moderate fouling, cleaning recommended
                • **> 0.0005**: Heavy fouling, immediate action required
                
                **Physical Meaning:**
                Higher values indicate more thermal resistance and reduced efficiency.
                '''
            },
            'maintenance_score': {
                'title': '🔧 Maintenance Score',
                'description': 'Predictive indicator of maintenance urgency based on current conditions',
                'detail': '''
                **Maintenance Score (0-100%):**
                • **0-25%**: No immediate maintenance needed
                • **25-50%**: Monitor conditions, plan routine maintenance
                • **50-75%**: Schedule maintenance within days
                • **75-100%**: Urgent maintenance required
                
                **Calculation:**
                Based on fouling levels, operating conditions, and historical patterns.
                '''
            },
            'heat_transfer_coefficient': {
                'title': '🌡️ Heat Transfer Coefficient',
                'description': 'Measure of heat transfer efficiency between fluids',
                'detail': '''
                **Heat Transfer Coefficient (W/m²·K):**
                Higher values indicate better heat transfer efficiency.
                
                **Typical Ranges:**
                • **Water-Water**: 500-2000 W/m²·K
                • **Water-Oil**: 100-500 W/m²·K
                • **Air-Water**: 20-100 W/m²·K
                
                **Fouling Impact:**
                Fouling reduces this coefficient, decreasing efficiency.
                '''
            },
            'pressure_drop': {
                'title': '📊 Pressure Drop',
                'description': 'Energy loss due to fluid flow resistance',
                'detail': '''
                **Pressure Drop (Pa or bar):**
                Energy required to push fluid through the heat exchanger.
                
                **Fouling Effects:**
                • Increased surface roughness
                • Reduced flow area
                • Higher pumping costs
                
                **Optimization:**
                Balance between heat transfer and pressure drop for efficiency.
                '''
            },
            'data_quality': {
                'title': '📋 Data Quality',
                'description': 'Assessment of input data reliability and completeness',
                'detail': '''
                **Quality Assessment Criteria:**
                • **Completeness**: Missing values detection
                • **Accuracy**: Range validation and outlier detection
                • **Consistency**: Physics-based validation rules
                • **Timeliness**: Data freshness and relevance
                
                **Quality Score:**
                Weighted combination of all quality factors (0-100%).
                '''
            }
        }
    
    def _initialize_tutorials(self):
        """Initialize tutorial content"""
        return {
            'getting_started': {
                'title': '🚀 Getting Started Guide',
                'steps': [
                    {
                        'title': '1. Data Input',
                        'description': 'Choose your input method: CSV upload, sample data, or manual entry',
                        'tips': [
                            'CSV upload is best for batch analysis',
                            'Sample data helps you explore the system',
                            'Manual entry is perfect for single predictions'
                        ]
                    },
                    {
                        'title': '2. Model Selection',
                        'description': 'Select appropriate ML models for your analysis',
                        'tips': [
                            'Random Forest: Best for complex patterns',
                            'SVM: Good for precise classification',
                            'Compare multiple models for confidence'
                        ]
                    },
                    {
                        'title': '3. Interpretation',
                        'description': 'Use Model Insights tab to understand predictions',
                        'tips': [
                            'SHAP values show feature importance',
                            'Cross-validation ensures model reliability',
                            'Uncertainty estimation provides confidence levels'
                        ]
                    },
                    {
                        'title': '4. Maintenance Planning',
                        'description': 'Use predictions for proactive maintenance',
                        'tips': [
                            'Follow threshold recommendations',
                            'Schedule maintenance during downtime',
                            'Track trends over time'
                        ]
                    }
                ]
            },
            'data_upload': {
                'title': '📁 Data Upload Best Practices',
                'steps': [
                    {
                        'title': 'File Format',
                        'description': 'Use CSV format with proper column headers',
                        'tips': [
                            'Include all required columns',
                            'Use consistent units',
                            'Avoid special characters in headers'
                        ]
                    },
                    {
                        'title': 'Data Quality',
                        'description': 'Ensure high-quality input data',
                        'tips': [
                            'Check for missing values',
                            'Validate measurement ranges',
                            'Remove obvious outliers'
                        ]
                    }
                ]
            }
        }
    
    def _initialize_explanations(self):
        """Initialize detailed explanations"""
        return {
            'fouling_physics': '''
            ## 🔬 Heat Exchanger Fouling Physics
            
            **What is Fouling?**
            Fouling is the accumulation of unwanted deposits on heat transfer surfaces, 
            reducing thermal efficiency and increasing operational costs.
            
            **Types of Fouling:**
            • **Particulate**: Suspended particles settling on surfaces
            • **Crystallization**: Dissolved salts precipitating out
            • **Biological**: Microorganisms forming biofilms
            • **Chemical Reaction**: Products of chemical reactions
            • **Corrosion**: Metal oxidation and degradation
            
            **Impact on Performance:**
            • Reduced heat transfer coefficient
            • Increased pressure drop
            • Higher energy consumption
            • Potential equipment damage
            ''',
            
            'ml_models': '''
            ## 🧠 Machine Learning Models Explained
            
            **Regression Models** (Fouling Factor Prediction):
            • Predict continuous fouling resistance values
            • Used for trend analysis and severity assessment
            
            **Classification Models** (Fouling Status):
            • Predict binary fouled/clean status
            • Used for alarm systems and maintenance triggers
            
            **Random Forest:**
            • Ensemble of decision trees
            • Handles non-linear relationships well
            • Provides feature importance rankings
            
            **Support Vector Machine (SVM):**
            • Finds optimal decision boundaries
            • Good generalization performance
            • Effective with high-dimensional data
            ''',
            
            'maintenance_strategy': '''
            ## 🔧 Predictive Maintenance Strategy
            
            **Condition-Based Maintenance:**
            • Monitor real-time fouling indicators
            • Schedule maintenance based on actual condition
            • Reduce unnecessary maintenance cycles
            
            **Threshold Management:**
            • **Normal**: < 0.0001 m²·K/W (no action)
            • **Caution**: 0.0001-0.0003 m²·K/W (monitor)
            • **Warning**: 0.0003-0.0005 m²·K/W (plan maintenance)
            • **Critical**: > 0.0005 m²·K/W (immediate action)
            
            **Economic Benefits:**
            • Reduced downtime
            • Lower maintenance costs
            • Extended equipment life
            • Improved energy efficiency
            '''
        }
    
    def show_tooltip(self, key, location="sidebar"):
        """Display tooltip content"""
        if key in self.tooltips:
            tooltip = self.tooltips[key]
            
            if location == "sidebar":
                with st.sidebar:
                    with st.expander(f"ℹ️ {tooltip['title']}", expanded=False):
                        st.write(tooltip['description'])
                        st.markdown(tooltip['detail'])
            else:
                with st.expander(f"ℹ️ {tooltip['title']}", expanded=False):
                    st.write(tooltip['description'])
                    st.markdown(tooltip['detail'])
    
    def show_tutorial(self, key):
        """Display tutorial content"""
        if key in self.tutorials:
            tutorial = self.tutorials[key]
            
            st.subheader(tutorial['title'])
            
            for i, step in enumerate(tutorial['steps'], 1):
                with st.expander(f"Step {i}: {step['title']}", expanded=False):
                    st.write(step['description'])
                    
                    if 'tips' in step:
                        st.write("**Tips:**")
                        for tip in step['tips']:
                            st.write(f"• {tip}")
    
    def show_explanation(self, key):
        """Display detailed explanation"""
        if key in self.explanations:
            st.markdown(self.explanations[key])
    
    def create_interactive_demo(self):
        """Create interactive demonstration"""
        st.subheader("🎮 Interactive Fouling Demonstration")
        
        # Interactive fouling simulation
        col1, col2 = st.columns(2)
        
        with col1:
            st.write("**Adjust Parameters:**")
            time_hours = st.slider("Operating Time (hours)", 0, 1000, 500)
            flow_rate = st.slider("Flow Rate (kg/s)", 0.5, 5.0, 2.5)
            temperature = st.slider("Inlet Temperature (°C)", 80, 150, 120)
            
        with col2:
            # Simulate fouling buildup
            time_array = np.linspace(0, time_hours, 100)
            
            # Simple fouling model: exponential growth
            base_fouling = 0.0001
            growth_rate = 0.001 * (temperature - 80) / 70  # Temperature dependency
            flow_factor = 1 / (flow_rate / 2.5)  # Flow rate dependency
            
            fouling_factor = base_fouling + (0.0005 * growth_rate * flow_factor * 
                                           (1 - np.exp(-time_array / 200)))
            
            # Create plot
            fig = go.Figure()
            fig.add_trace(go.Scatter(
                x=time_array,
                y=fouling_factor,
                mode='lines',
                name='Fouling Factor',
                line=dict(color='red', width=3)
            ))
            
            # Add threshold lines
            fig.add_hline(y=0.0001, line_dash="dash", line_color="green", 
                         annotation_text="Caution Threshold")
            fig.add_hline(y=0.0003, line_dash="dash", line_color="orange", 
                         annotation_text="Warning Threshold")
            fig.add_hline(y=0.0005, line_dash="dash", line_color="red", 
                         annotation_text="Critical Threshold")
            
            fig.update_layout(
                title="Fouling Factor vs Operating Time",
                xaxis_title="Operating Time (hours)",
                yaxis_title="Fouling Factor (m²·K/W)",
                height=400
            )
            
            st.plotly_chart(fig, use_container_width=True)
            
            # Current status
            current_fouling = fouling_factor[-1]
            if current_fouling < 0.0001:
                status = "🟢 Normal"
                color = "green"
            elif current_fouling < 0.0003:
                status = "🟡 Caution"
                color = "orange"
            elif current_fouling < 0.0005:
                status = "🟠 Warning"
                color = "orange"
            else:
                status = "🔴 Critical"
                color = "red"
            
            st.markdown(f"**Current Status:** <span style='color:{color}'>{status}</span>", 
                       unsafe_allow_html=True)
            st.write(f"**Current Fouling Factor:** {current_fouling:.6f} m²·K/W")

# Global educational content instance
_educational_content = None

def get_educational_content():
    """Get global educational content instance"""
    global _educational_content
    if _educational_content is None:
        _educational_content = EducationalContent()
    return _educational_content

def show_help_sidebar():
    """Show educational help in sidebar"""
    edu = get_educational_content()
    
    st.sidebar.markdown("---")
    st.sidebar.subheader("📚 Help & Learning")
    
    # Quick tooltips
    if st.sidebar.button("🔥 About Fouling Factor"):
        edu.show_tooltip('fouling_factor', 'sidebar')
    
    if st.sidebar.button("🔧 Maintenance Score"):
        edu.show_tooltip('maintenance_score', 'sidebar')
    
    if st.sidebar.button("📋 Data Quality"):
        edu.show_tooltip('data_quality', 'sidebar')
    
    # Learning resources
    st.sidebar.markdown("**🎓 Learning Resources:**")
    st.sidebar.markdown("• [Heat Transfer Basics](https://example.com)")
    st.sidebar.markdown("• [Fouling Mechanisms](https://example.com)")
    st.sidebar.markdown("• [ML in Industry](https://example.com)")

def show_contextual_help(context):
    """Show contextual help based on current page/context"""
    edu = get_educational_content()
    
    if context == "prediction":
        edu.show_tooltip('fouling_factor')
        edu.show_tooltip('maintenance_score')
    elif context == "data_upload":
        edu.show_tutorial('data_upload')
    elif context == "insights":
        edu.show_explanation('ml_models')
    elif context == "maintenance":
        edu.show_explanation('maintenance_strategy')
