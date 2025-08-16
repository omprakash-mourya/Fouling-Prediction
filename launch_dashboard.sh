#!/bin/bash
# Launch script for Heat Exchanger Fouling Prediction Dashboard (Linux/Mac)

echo "Starting Heat Exchanger Fouling Prediction Dashboard..."
echo

# Check if Python is available
if ! command -v python3 &> /dev/null; then
    echo "Error: Python 3 is not installed or not in PATH"
    echo "Please install Python 3 and try again"
    exit 1
fi

# Check if we're in the right directory
if [ ! -f "app.py" ]; then
    echo "Error: app.py not found in current directory"
    echo "Please run this script from the fouling-ml-system directory"
    exit 1
fi

# Install requirements if needed
echo "Checking requirements..."
pip3 install -r requirements.txt --quiet

# Create models directory if it doesn't exist
mkdir -p models
mkdir -p data

# Launch Streamlit app
echo
echo "Launching Streamlit dashboard..."
echo "The dashboard will open in your default web browser"
echo "Press Ctrl+C to stop the server"
echo

streamlit run app.py

echo
echo "Dashboard stopped."
