"""
Configuration management for BTC/USDT ML Trading System
"""
import os
from typing import List
from pydantic import BaseSettings
from dotenv import load_dotenv

load_dotenv()

class Settings(BaseSettings):
    # Market Data
    SYMBOL: str = "BTC/USDT"
    TIMEFRAME: str = "1h"
    LOOKBACK_DAYS: int = 90
    
    # Target Design
    TARGET_THRESHOLD: float = 0.005
    FUTURE_RETURN_WINDOW: int = 5
    
    # Model Configuration
    CONFIDENCE_THRESHOLD: float = 0.60
    
    # Retraining
    RETRAIN_INTERVAL_HOURS: int = 24
    
    # Walk-Forward Validation
    WFV_TRAIN_WINDOW: int = 60
    WFV_VAL_WINDOW: int = 15
    WFV_STEP: int = 15
    
    # Paper Trading
    PAPER_TRADING_INIT_CASH: float = 10000
    
    # Backtesting
    BACKTEST_FEES: float = 0.001
    BACKTEST_SLIPPAGE: float = 0.0005
    
    # Storage
    DB_PATH: str = "storage/trading.db"
    MODEL_STORAGE_PATH: str = "storage/models/"
    
    # API
    HOST: str = "0.0.0.0"
    PORT: int = 8000
    DEBUG: bool = False
    
    # Logging
    LOG_LEVEL: str = "INFO"
    LOG_FILE: str = "storage/logs/trading_system.log"
    
    # Transformer Model Parameters
    TRANSFORMER_D_MODEL: int = 64
    TRANSFORMER_NHEAD: int = 4
    TRANSFORMER_NUM_LAYERS: int = 2
    TRANSFORMER_DIM_FEEDFORWARD: int = 128
    TRANSFORMER_DROPOUT: float = 0.1
    TRANSFORMER_SEQUENCE_LENGTH: int = 60
    TRANSFORMER_BATCH_SIZE: int = 64
    TRANSFORMER_MAX_EPOCHS: int = 100
    TRANSFORMER_LEARNING_RATE: float = 0.0001
    TRANSFORMER_WEIGHT_DECAY: float = 0.00001
    
    # Baseline Model Parameters
    BASELINE_N_ESTIMATORS: int = 200
    BASELINE_MAX_DEPTH: int = 10
    BASELINE_CLASS_WEIGHT: str = "balanced"
    
    # Drift Detection
    DRIFT_PSI_MODERATE: float = 0.1
    DRIFT_PSI_SIGNIFICANT: float = 0.2
    DRIFT_LOOKBACK_DAYS: int = 7
    
    class Config:
        env_file = ".env"
        case_sensitive = True

settings = Settings()

# Create storage directories
os.makedirs(settings.MODEL_STORAGE_PATH, exist_ok=True)
os.makedirs("storage/datasets", exist_ok=True)
os.makedirs("storage/metrics", exist_ok=True)
os.makedirs(os.path.dirname(settings.LOG_FILE), exist_ok=True)