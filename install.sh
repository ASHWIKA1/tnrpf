#!/bin/bash
# =============================================================================
# NEXUS Edge Intelligence Platform — Installation Script
# Target: Raspberry Pi 4 (Debian/Ubuntu) or any Linux system
# =============================================================================

set -e

BLUE='\033[0;34m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
RED='\033[0;31m'
NC='\033[0m'

echo -e "${BLUE}"
echo "╔═══════════════════════════════════════════════════════════╗"
echo "║          NEXUS Edge Intelligence Platform                 ║"
echo "║          Installation Script v1.0.0                       ║"
echo "╚═══════════════════════════════════════════════════════════╝"
echo -e "${NC}"

# Check Python
echo -e "${YELLOW}[1/6] Checking Python...${NC}"
if command -v python3 &> /dev/null; then
    PY_VERSION=$(python3 --version 2>&1 | cut -d' ' -f2)
    echo -e "  ${GREEN}✓ Python $PY_VERSION found${NC}"
else
    echo -e "  ${RED}✗ Python 3 not found. Installing...${NC}"
    sudo apt-get update && sudo apt-get install -y python3 python3-pip python3-venv
fi

# Create virtual environment
echo -e "\n${YELLOW}[2/6] Setting up virtual environment...${NC}"
if [ ! -d "venv" ]; then
    python3 -m venv venv
    echo -e "  ${GREEN}✓ Virtual environment created${NC}"
else
    echo -e "  ${GREEN}✓ Virtual environment exists${NC}"
fi
source venv/bin/activate

# Install dependencies
echo -e "\n${YELLOW}[3/6] Installing Python dependencies...${NC}"
pip install --upgrade pip setuptools wheel
pip install -r requirements.txt

# Check if running on Raspberry Pi
echo -e "\n${YELLOW}[4/6] Detecting platform...${NC}"
if grep -q "Raspberry Pi" /proc/cpuinfo 2>/dev/null; then
    echo -e "  ${GREEN}✓ Raspberry Pi detected${NC}"
    
    # Install RPi-specific packages
    echo -e "  Installing RPi hardware libraries..."
    pip install adafruit-circuitpython-ads1x15 adafruit-circuitpython-mpu6050 2>/dev/null || true
    pip install tflite-runtime 2>/dev/null || true
    
    # Enable I2C and I2S
    echo -e "  Enabling I2C interface..."
    sudo raspi-config nonint do_i2c 0 2>/dev/null || true
else
    echo -e "  ${BLUE}ℹ Non-RPi platform — using simulator mode${NC}"
fi

# Create directories
echo -e "\n${YELLOW}[5/6] Creating directories...${NC}"
mkdir -p data models logs
echo -e "  ${GREEN}✓ data/ models/ logs/ created${NC}"

# Train initial models (if TensorFlow available)
echo -e "\n${YELLOW}[6/6] Initializing models...${NC}"
if python3 -c "import tensorflow" 2>/dev/null; then
    echo -e "  Training ML models with synthetic data..."
    python3 -m scripts.train_models --duration 200 --output models/
    echo -e "  ${GREEN}✓ Models trained and exported${NC}"
else
    echo -e "  ${BLUE}ℹ TensorFlow not available — using rule-based fallback${NC}"
    echo -e "  ${BLUE}  Models will be trained when TF is installed${NC}"
fi

# Done
echo -e "\n${GREEN}╔═══════════════════════════════════════════════════════════╗${NC}"
echo -e "${GREEN}║          Installation Complete!                            ║${NC}"
echo -e "${GREEN}╚═══════════════════════════════════════════════════════════╝${NC}"
echo ""
echo -e "  To start NEXUS:"
echo -e "    ${BLUE}source venv/bin/activate${NC}"
echo -e "    ${BLUE}python -m src.main run${NC}"
echo ""
echo -e "  Dashboard: ${BLUE}http://localhost:8420${NC}"
echo ""
echo -e "  Or use Docker:"
echo -e "    ${BLUE}docker-compose up -d${NC}"
echo ""
