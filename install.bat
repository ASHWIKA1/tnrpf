@echo off
REM =============================================================================
REM NEXUS Edge Intelligence Platform — Windows Installation Script
REM =============================================================================

echo.
echo ========================================================
echo     NEXUS Edge Intelligence Platform
echo     Windows Installation Script v1.0.0
echo ========================================================
echo.

REM Check Python
echo [1/5] Checking Python...
python --version >nul 2>&1
if errorlevel 1 (
    echo   ERROR: Python 3 not found. Please install Python 3.11+
    echo   Download: https://www.python.org/downloads/
    pause
    exit /b 1
)
python --version
echo   OK

REM Create virtual environment
echo.
echo [2/5] Setting up virtual environment...
if not exist "venv" (
    python -m venv venv
    echo   Virtual environment created
) else (
    echo   Virtual environment exists
)
call venv\Scripts\activate.bat

REM Install dependencies
echo.
echo [3/5] Installing Python dependencies...
pip install --upgrade pip setuptools wheel
pip install -r requirements.txt

REM Create directories
echo.
echo [4/5] Creating directories...
if not exist "data" mkdir data
if not exist "models" mkdir models
if not exist "logs" mkdir logs
echo   Directories created

REM Train models
echo.
echo [5/5] Initializing models...
python -c "import tensorflow" >nul 2>&1
if not errorlevel 1 (
    echo   Training ML models with synthetic data...
    python -m scripts.train_models --duration 200 --output models/
    echo   Models trained and exported
) else (
    echo   TensorFlow not available - using rule-based fallback
    echo   Install tensorflow-cpu for ML model training
)

echo.
echo ========================================================
echo     Installation Complete!
echo ========================================================
echo.
echo   To start NEXUS:
echo     venv\Scripts\activate.bat
echo     python -m src.main run
echo.
echo   Dashboard: http://localhost:8420
echo.
pause
