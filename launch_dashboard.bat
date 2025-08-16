@echo off
REM Launch script for Heat Exchanger Fouling Prediction Dashboard
REM This script sets up the environment and launches the Streamlit app

echo Starting Heat Exchanger Fouling Prediction Dashboard...
echo.

REM Check if Python is available
python --version >nul 2>&1
if errorlevel 1 (
    echo Error: Python is not installed or not in PATH
    echo Please install Python and try again
    pause
    exit /b 1
)

REM Check if we're in the right directory
if not exist "app.py" (
    echo Error: app.py not found in current directory
    echo Please run this script from the fouling-ml-system directory
    pause
    exit /b 1
)

REM Install requirements if needed
echo Checking requirements...
pip install -r requirements.txt --quiet

REM Create models directory if it doesn't exist
if not exist "models" mkdir models

REM Create data directory if it doesn't exist
if not exist "data" mkdir data

REM Launch Streamlit app
echo.
echo Launching Streamlit dashboard...
echo The dashboard will open in your default web browser
echo Press Ctrl+C to stop the server
echo.

streamlit run app.py

echo.
echo Dashboard stopped.
pause
