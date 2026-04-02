#!/usr/bin/env python3
"""
Startup script for ML Trading System
"""
import os
import sys
import subprocess
from pathlib import Path

def check_dependencies():
    """Check if required dependencies are installed"""
    try:
        import pandas
        import numpy
        import sklearn
        import fastapi
        import uvicorn
        print("✓ Core dependencies found")
    except ImportError as e:
        print(f"✗ Missing dependency: {e}")
        print("Please run: pip install -r requirements.txt")
        return False
    
    try:
        import talib
        print("✓ TA-Lib found")
    except ImportError:
        print("⚠ TA-Lib not found - using fallback calculations")
        print("For better performance, install TA-Lib:")
        print("  Ubuntu/Debian: sudo apt-get install libta-lib-dev")
        print("  macOS: brew install ta-lib")
        print("  Windows: Download from https://www.lfd.uci.edu/~gohlke/pythonlibs/#ta-lib")
    
    return True

def setup_directories():
    """Create necessary directories"""
    directories = [
        "storage/models",
        "storage/datasets", 
        "storage/metrics",
        "storage/logs"
    ]
    
    for directory in directories:
        Path(directory).mkdir(parents=True, exist_ok=True)
        print(f"✓ Created directory: {directory}")

def load_sample_data():
    """Load sample data if no data exists"""
    from app.services.data_service import DataService
    
    try:
        data_service = DataService()
        
        # Check if we have any data
        existing_data = data_service.get_latest_data(count=1)
        
        if existing_data.empty:
            print("No existing data found. Loading sample data...")
            
            # Load sample CSV data
            sample_file = Path("example_data/sample_btc_data.csv")
            if sample_file.exists():
                df = data_service.load_csv_data(str(sample_file))
                if not df.empty:
                    success = data_service.store_data(df)
                    if success:
                        print(f"✓ Loaded {len(df)} sample records")
                    else:
                        print("✗ Failed to store sample data")
                else:
                    print("✗ Failed to load sample data")
            else:
                print("⚠ No sample data file found")
        else:
            print(f"✓ Found {len(existing_data)} existing data records")
            
    except Exception as e:
        print(f"⚠ Could not load sample data: {e}")

def main():
    """Main startup function"""
    print("🚀 Starting ML Trading System")
    print("=" * 50)
    
    # Change to app directory
    app_dir = Path(__file__).parent / "app"
    os.chdir(app_dir)
    
    # Check dependencies
    if not check_dependencies():
        sys.exit(1)
    
    # Setup directories
    setup_directories()
    
    # Load sample data
    load_sample_data()
    
    print("\n" + "=" * 50)
    print("🎯 System ready! Starting API server...")
    print("📊 API Documentation: http://localhost:8000/docs")
    print("🔍 Health Check: http://localhost:8000/health")
    print("=" * 50)
    
    # Start the server
    try:
        import uvicorn
        uvicorn.run(
            "main:app",
            host="0.0.0.0",
            port=8000,
            reload=True,
            log_level="info"
        )
    except KeyboardInterrupt:
        print("\n👋 Shutting down ML Trading System")
    except Exception as e:
        print(f"✗ Server error: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()