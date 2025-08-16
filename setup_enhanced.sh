#!/bin/bash

# Heat Exchanger Fouling Prediction System - Enhanced Setup Script
# This script sets up the complete environment for the enhanced ML system

echo "🔥 Heat Exchanger Fouling Prediction System - Enhanced Setup"
echo "============================================================"

# Create virtual environment
echo "📦 Creating virtual environment..."
python -m venv venv

# Activate virtual environment
echo "🔌 Activating virtual environment..."
if [[ "$OSTYPE" == "msys" || "$OSTYPE" == "win32" ]]; then
    source venv/Scripts/activate
else
    source venv/bin/activate
fi

# Upgrade pip
echo "⬆️ Upgrading pip..."
python -m pip install --upgrade pip

# Install requirements
echo "📚 Installing requirements..."
pip install -r requirements.txt

# Create necessary directories
echo "📁 Creating project directories..."
mkdir -p models
mkdir -p data
mkdir -p logs
mkdir -p docs/screenshots
mkdir -p src/interpretability
mkdir -p src/validation
mkdir -p src/maintenance

# Generate initial models and data
echo "🤖 Generating initial models and sample data..."
python -c "
import sys
sys.path.append('.')
from src.model_trainer import create_enhanced_models
from src.data_generator import generate_sample_data

print('Creating enhanced models...')
create_enhanced_models()

print('Generating sample data...')
generate_sample_data()

print('✅ Initial setup complete!')
"

# Test installation
echo "🧪 Testing installation..."
python -c "
import pandas as pd
import numpy as np
import sklearn
import streamlit
import shap
import plotly

print('✅ Core libraries working')

# Test enhanced modules
try:
    from src.interpretability.shap_explainer import FoulingExplainer
    from src.validation.model_validator import ModelValidator
    from src.validation.data_quality import DataQualityValidator
    from src.maintenance.maintenance_advisor import MaintenanceAdvisor
    print('✅ Enhanced modules working')
except ImportError as e:
    print(f'⚠️ Enhanced module issue: {e}')

print('🎉 Installation test complete!')
"

echo ""
echo "🎉 Setup Complete!"
echo "=================="
echo ""
echo "🚀 To start the enhanced dashboard:"
echo "   streamlit run app_enhanced.py"
echo ""
echo "📊 To run the demo notebook:"
echo "   jupyter lab notebooks/01_data_generation.ipynb"
echo ""
echo "📋 Key Features Available:"
echo "   ✅ SHAP Model Interpretability"
echo "   ✅ Cross-validation & Uncertainty Estimation"
echo "   ✅ Data Quality Validation"
echo "   ✅ Prediction Logging"
echo "   ✅ Maintenance Recommendations"
echo "   ✅ Advanced Visualizations"
echo ""
echo "📚 See README.md for detailed usage instructions"
