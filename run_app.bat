@echo off
echo ================================================================
echo Starting MedX: NIH ChestX-ray14 AI Diagnostic Workstation
echo Multiclass EfficientNet-B3 & 14 Binary U-Net Classifiers
echo ================================================================
echo.
if exist "%~dp0.venv\Scripts\python.exe" (
    "%~dp0.venv\Scripts\python.exe" -m streamlit run app.py
) else (
    python -m streamlit run app.py
)
pause
