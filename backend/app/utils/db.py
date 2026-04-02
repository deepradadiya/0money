"""
Database utilities for BTC/USDT ML Trading System
"""
import sqlite3
import pandas as pd
from pathlib import Path
from typing import Optional, Dict, Any, List
from datetime import datetime
import json

from utils.config import settings
from utils.logger import setup_logger

logger = setup_logger(__name__)

class DatabaseManager:
    """Centralized database management"""
    
    def __init__(self, db_path: str = None):
        self.db_path = db_path or settings.DB_PATH
        Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self._init_database()
    
    def _init_database(self):
        """Initialize all database tables"""
        with sqlite3.connect(self.db_path) as conn:
            # OHLCV data table
            conn.execute("""
                CREATE TABLE IF NOT EXISTS ohlcv_data (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp INTEGER NOT NULL,
                    open REAL NOT NULL,
                    high REAL NOT NULL,
                    low REAL NOT NULL,
                    close REAL NOT NULL,
                    volume REAL NOT NULL,
                    symbol TEXT NOT NULL DEFAULT 'BTC/USDT',
                    timeframe TEXT NOT NULL DEFAULT '1h',
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    UNIQUE(timestamp, symbol, timeframe)
                )
            """)
            
            # Features table
            conn.execute("""
                CREATE TABLE IF NOT EXISTS features (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp INTEGER NOT NULL,
                    feature_data TEXT NOT NULL,
                    target INTEGER,
                    symbol TEXT NOT NULL DEFAULT 'BTC/USDT',
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    UNIQUE(timestamp, symbol)
                )
            """)
            
            # Model registry table
            conn.execute("""
                CREATE TABLE IF NOT EXISTS model_registry (
                    model_id TEXT PRIMARY KEY,
                    model_type TEXT NOT NULL,
                    trained_at DATETIME NOT NULL,
                    accuracy REAL,
                    f1_score REAL,
                    sharpe_ratio REAL,
                    pnl_pct REAL,
                    win_rate REAL,
                    max_drawdown REAL,
                    wfv_folds INTEGER,
                    status TEXT NOT NULL DEFAULT 'challenger',
                    model_path TEXT NOT NULL,
                    notes TEXT,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
            """)
            
            # Prediction log table
            conn.execute("""
                CREATE TABLE IF NOT EXISTS prediction_log (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp DATETIME NOT NULL,
                    model_id TEXT NOT NULL,
                    signal TEXT NOT NULL,
                    confidence REAL NOT NULL,
                    feature_snapshot TEXT,
                    drift_status TEXT,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
            """)
            
            # Paper trades table
            conn.execute("""
                CREATE TABLE IF NOT EXISTS paper_trades (
                    trade_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp DATETIME NOT NULL,
                    signal TEXT NOT NULL,
                    entry_price REAL,
                    exit_price REAL,
                    pnl_usdt REAL,
                    pnl_pct REAL,
                    position_type TEXT,
                    model_id TEXT NOT NULL,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
            """)
            
            # Backtest results table
            conn.execute("""
                CREATE TABLE IF NOT EXISTS backtest_results (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    model_id TEXT NOT NULL,
                    start_date DATETIME NOT NULL,
                    end_date DATETIME NOT NULL,
                    total_pnl_usdt REAL,
                    total_pnl_pct REAL,
                    win_rate REAL,
                    max_drawdown REAL,
                    sharpe_ratio REAL,
                    total_trades INTEGER,
                    avg_trade_duration REAL,
                    results_data TEXT,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
            """)
            
            # Training log table
            conn.execute("""
                CREATE TABLE IF NOT EXISTS training_log (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    event_type TEXT NOT NULL,
                    model_id TEXT,
                    message TEXT NOT NULL,
                    details TEXT,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
            """)
            
            # Create indexes for performance
            indexes = [
                "CREATE INDEX IF NOT EXISTS idx_ohlcv_timestamp ON ohlcv_data(timestamp, symbol, timeframe)",
                "CREATE INDEX IF NOT EXISTS idx_features_timestamp ON features(timestamp, symbol)",
                "CREATE INDEX IF NOT EXISTS idx_model_status ON model_registry(status)",
                "CREATE INDEX IF NOT EXISTS idx_prediction_timestamp ON prediction_log(timestamp)",
                "CREATE INDEX IF NOT EXISTS idx_paper_trades_timestamp ON paper_trades(timestamp)",
                "CREATE INDEX IF NOT EXISTS idx_backtest_model ON backtest_results(model_id)"
            ]
            
            for index in indexes:
                conn.execute(index)
        
        logger.info("Database initialized successfully")
    
    def get_connection(self):
        """Get database connection"""
        return sqlite3.connect(self.db_path)
    
    def execute_query(self, query: str, params: tuple = None) -> List[Dict]:
        """Execute query and return results as list of dicts"""
        with self.get_connection() as conn:
            conn.row_factory = sqlite3.Row
            cursor = conn.execute(query, params or ())
            return [dict(row) for row in cursor.fetchall()]
    
    def execute_update(self, query: str, params: tuple = None) -> int:
        """Execute update/insert query and return affected rows"""
        with self.get_connection() as conn:
            cursor = conn.execute(query, params or ())
            return cursor.rowcount

# Global database instance
db = DatabaseManager()