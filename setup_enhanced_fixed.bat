@echo off
echo ========================================
echo Enhanced Heat Exchanger Fouling Prediction Setup
echo ========================================

echo.
echo 📦 Installing Python dependencies...
pip install --upgrade pip
pip install -r requirements.txt

echo.
echo 🤖 Creating enhanced ML models and sample data...
python create_enhanced_models.py

echo.
echo ✅ Setup completed successfully!
echo.
echo 🚀 To run the enhanced dashboard:
echo    streamlit run app_enhanced.py
echo.
echo 📚 For detailed documentation, see:
echo    README_ENHANCED.md
echo    DASHBOARD_GUIDE.md
echo.
pause
