#!/bin/bash

# ML Trading System Setup Script

echo "🚀 ML Trading System Setup"
echo "=========================="

# Check if Python is installed
if ! command -v python3 &> /dev/null; then
    echo "❌ Python 3 is required but not installed."
    exit 1
fi

echo "✅ Python 3 found: $(python3 --version)"

# Create virtual environment
echo "📦 Creating virtual environment..."
python3 -m venv venv

# Activate virtual environment
echo "🔧 Activating virtual environment..."
source venv/bin/activate

# Upgrade pip
echo "⬆️ Upgrading pip..."
pip install --upgrade pip

# Install requirements
echo "📚 Installing Python dependencies..."
cd backend
pip install -r requirements.txt

# Check TA-Lib installation
echo "🔍 Checking TA-Lib installation..."
python -c "import talib; print('✅ TA-Lib installed successfully')" 2>/dev/null || {
    echo "⚠️ TA-Lib not found. Installing system dependencies..."
    
    # Detect OS and install TA-Lib dependencies
    if [[ "$OSTYPE" == "linux-gnu"* ]]; then
        echo "🐧 Detected Linux - installing TA-Lib dependencies..."
        sudo apt-get update
        sudo apt-get install -y libta-lib-dev
        pip install TA-Lib
    elif [[ "$OSTYPE" == "darwin"* ]]; then
        echo "🍎 Detected macOS - installing TA-Lib via Homebrew..."
        if command -v brew &> /dev/null; then
            brew install ta-lib
            pip install TA-Lib
        else
            echo "❌ Homebrew not found. Please install Homebrew first:"
            echo "   /bin/bash -c \"\$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)\""
            exit 1
        fi
    else
        echo "⚠️ Unsupported OS. Please install TA-Lib manually:"
        echo "   Windows: Download from https://www.lfd.uci.edu/~gohlke/pythonlibs/#ta-lib"
        echo "   The system will work with fallback calculations."
    fi
}

# Create storage directories
echo "📁 Creating storage directories..."
mkdir -p storage/{models,datasets,metrics,logs}

# Copy environment file
echo "⚙️ Setting up configuration..."
if [ ! -f .env ]; then
    cp .env.example .env
    echo "✅ Created .env file from template"
else
    echo "ℹ️ .env file already exists"
fi

# Test the system
echo "🧪 Running system tests..."
python test_system.py

if [ $? -eq 0 ]; then
    echo ""
    echo "🎉 Setup completed successfully!"
    echo ""
    echo "📋 Next steps:"
    echo "1. Activate the virtual environment: source venv/bin/activate"
    echo "2. Navigate to backend directory: cd backend"
    echo "3. Start the system: python start.py"
    echo ""
    echo "📊 Once running, visit:"
    echo "   • API Documentation: http://localhost:8000/docs"
    echo "   • Health Check: http://localhost:8000/health"
    echo ""
    echo "🔧 Optional: Edit .env file to customize configuration"
else
    echo ""
    echo "⚠️ Setup completed with some test failures."
    echo "The system should still work, but some features may be limited."
    echo ""
    echo "To start anyway:"
    echo "1. source venv/bin/activate"
    echo "2. cd backend"
    echo "3. python start.py"
fi