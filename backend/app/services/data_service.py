"""
Data service for BTC/USDT market data using CCXT
"""
import ccxt
import pandas as pd
import numpy as np
from typing import Optional, Dict, List
from datetime import datetime, timedelta
import time
import json

from utils.config import settings
from utils.logger import setup_logger
from utils.db import db

logger = setup_logger(__name__)

class DataService:
    """Service for managing BTC/USDT market data"""
    
    def __init__(self):
        self.exchange = ccxt.binance({
            'apiKey': '',  # Not needed for public data
            'secret': '',
            'timeout': 30000,
            'enableRateLimit': True,
        })
        self.symbol = settings.SYMBOL
        self.timeframe = settings.TIMEFRAME
    
    def fetch_ohlcv_from_binance(self, since: Optional[datetime] = None, 
                                limit: int = 1000) -> pd.DataFrame:
        """Fetch OHLCV data from Binance using CCXT"""
        try:
            logger.info(f"Fetching {self.symbol} data from Binance")
            
            # Convert since to milliseconds timestamp
            since_ms = None
            if since:
                since_ms = int(since.timestamp() * 1000)
            
            # Fetch data
            ohlcv = self.exchange.fetch_ohlcv(
                symbol=self.symbol,
                timeframe=self.timeframe,
                since=since_ms,
                limit=limit
            )
            
            if not ohlcv:
                logger.warning("No data received from Binance")
                return pd.DataFrame()
            
            # Convert to DataFrame
            df = pd.DataFrame(ohlcv, columns=['timestamp', 'open', 'high', 'low', 'close', 'volume'])
            
            # Convert timestamp to datetime
            df['timestamp'] = pd.to_datetime(df['timestamp'], unit='ms', utc=True)
            
            # Ensure numeric types
            for col in ['open', 'high', 'low', 'close', 'volume']:
                df[col] = pd.to_numeric(df[col], errors='coerce')
            
            # Add metadata
            df['symbol'] = self.symbol
            df['timeframe'] = self.timeframe
            
            logger.info(f"Fetched {len(df)} candles from Binance")
            return df
            
        except Exception as e:
            logger.error(f"Error fetching data from Binance: {e}")
            return pd.DataFrame()
    
    def store_ohlcv_data(self, df: pd.DataFrame) -> bool:
        """Store OHLCV data in database with deduplication"""
        try:
            if df.empty:
                logger.warning("No data to store")
                return False
            
            # Prepare data for database
            df_db = df.copy()
            df_db['timestamp'] = df_db['timestamp'].astype(np.int64) // 10**9  # Unix timestamp
            
            # Insert with conflict resolution (ignore duplicates)
            with db.get_connection() as conn:
                for _, row in df_db.iterrows():
                    conn.execute("""
                        INSERT OR IGNORE INTO ohlcv_data 
                        (timestamp, open, high, low, close, volume, symbol, timeframe)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """, (
                        row['timestamp'], row['open'], row['high'], 
                        row['low'], row['close'], row['volume'],
                        row['symbol'], row['timeframe']
                    ))
            
            logger.info(f"Stored {len(df)} OHLCV records")
            return True
            
        except Exception as e:
            logger.error(f"Error storing OHLCV data: {e}")
            return False
    
    def get_ohlcv_data(self, start_date: Optional[datetime] = None,
                      end_date: Optional[datetime] = None,
                      limit: Optional[int] = None) -> pd.DataFrame:
        """Retrieve OHLCV data from database"""
        try:
            query = """
                SELECT timestamp, open, high, low, close, volume, symbol, timeframe
                FROM ohlcv_data 
                WHERE symbol = ? AND timeframe = ?
            """
            params = [self.symbol, self.timeframe]
            
            if start_date:
                query += " AND timestamp >= ?"
                params.append(int(start_date.timestamp()))
            
            if end_date:
                query += " AND timestamp <= ?"
                params.append(int(end_date.timestamp()))
            
            query += " ORDER BY timestamp ASC"
            
            if limit:
                query += " LIMIT ?"
                params.append(limit)
            
            with db.get_connection() as conn:
                df = pd.read_sql_query(query, conn, params=params)
            
            if not df.empty:
                # Convert timestamp back to datetime
                df['timestamp'] = pd.to_datetime(df['timestamp'], unit='s', utc=True)
                df = df.set_index('timestamp')
            
            logger.info(f"Retrieved {len(df)} OHLCV records")
            return df
            
        except Exception as e:
            logger.error(f"Error retrieving OHLCV data: {e}")
            return pd.DataFrame()
    
    def get_latest_ohlcv(self, count: int = 100) -> pd.DataFrame:
        """Get the most recent OHLCV data"""
        return self.get_ohlcv_data(limit=count)
    
    def update_data_from_binance(self) -> bool:
        """Update database with latest data from Binance"""
        try:
            # Get latest timestamp from database
            latest_data = self.get_latest_ohlcv(count=1)
            
            since = None
            if not latest_data.empty:
                since = latest_data.index[-1].to_pydatetime()
                logger.info(f"Last data timestamp: {since}")
            else:
                # No data exists, fetch from LOOKBACK_DAYS ago
                since = datetime.utcnow() - timedelta(days=settings.LOOKBACK_DAYS)
                logger.info(f"No existing data, fetching from {since}")
            
            # Fetch new data
            new_data = self.fetch_ohlcv_from_binance(since=since, limit=1000)
            
            if not new_data.empty:
                # Clean and store new data
                new_data = self.clean_ohlcv_data(new_data)
                return self.store_ohlcv_data(new_data)
            
            return False
            
        except Exception as e:
            logger.error(f"Error updating data from Binance: {e}")
            return False
    
    def clean_ohlcv_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """Clean and validate OHLCV data"""
        if df.empty:
            return df
        
        df_clean = df.copy()
        
        # Remove duplicates
        df_clean = df_clean.drop_duplicates(subset=['timestamp'], keep='last')
        
        # Sort by timestamp
        df_clean = df_clean.sort_values('timestamp')
        
        # Handle missing values (forward fill max 3 gaps)
        numeric_cols = ['open', 'high', 'low', 'close', 'volume']
        
        # Forward fill with limit
        df_clean[numeric_cols] = df_clean[numeric_cols].ffill(limit=3)
        
        # Remove any remaining NaN values
        df_clean = df_clean.dropna(subset=numeric_cols)
        
        # Validate OHLC relationships
        invalid_mask = (
            (df_clean['high'] < df_clean['low']) |
            (df_clean['high'] < df_clean['open']) |
            (df_clean['high'] < df_clean['close']) |
            (df_clean['low'] > df_clean['open']) |
            (df_clean['low'] > df_clean['close'])
        )
        
        if invalid_mask.any():
            logger.warning(f"Removing {invalid_mask.sum()} invalid OHLC records")
            df_clean = df_clean[~invalid_mask]
        
        # Remove zero volume records
        df_clean = df_clean[df_clean['volume'] > 0]
        
        # Check for gaps in timeline
        if len(df_clean) > 1:
            time_diff = df_clean['timestamp'].diff()
            expected_diff = pd.Timedelta(hours=1)  # 1h timeframe
            gaps = time_diff > expected_diff * 1.5  # Allow 50% tolerance
            
            if gaps.any():
                gap_count = gaps.sum()
                logger.warning(f"Found {gap_count} gaps in timeline")
                
                # Flag gaps but don't remove data
                if gap_count > 3:
                    logger.error("Too many gaps in data - may indicate data quality issues")
        
        logger.info(f"Data cleaning completed. {len(df_clean)} valid records remaining")
        return df_clean
    
    def load_fallback_data(self, filepath: str) -> bool:
        """Load fallback CSV data if Binance is unavailable"""
        try:
            logger.info(f"Loading fallback data from {filepath}")
            
            df = pd.read_csv(filepath)
            
            # Standardize column names
            column_mapping = {
                'Date': 'timestamp',
                'Datetime': 'timestamp',
                'Time': 'timestamp',
                'Open': 'open',
                'High': 'high',
                'Low': 'low',
                'Close': 'close',
                'Volume': 'volume'
            }
            
            df = df.rename(columns=column_mapping)
            
            # Ensure required columns exist
            required_cols = ['timestamp', 'open', 'high', 'low', 'close', 'volume']
            missing_cols = [col for col in required_cols if col not in df.columns]
            
            if missing_cols:
                raise ValueError(f"Missing required columns: {missing_cols}")
            
            # Convert timestamp
            df['timestamp'] = pd.to_datetime(df['timestamp'], utc=True)
            
            # Convert numeric columns
            for col in ['open', 'high', 'low', 'close', 'volume']:
                df[col] = pd.to_numeric(df[col], errors='coerce')
            
            # Add metadata
            df['symbol'] = self.symbol
            df['timeframe'] = self.timeframe
            
            # Clean and store
            df_clean = self.clean_ohlcv_data(df)
            success = self.store_ohlcv_data(df_clean)
            
            if success:
                logger.info(f"Loaded {len(df_clean)} records from fallback CSV")
            
            return success
            
        except Exception as e:
            logger.error(f"Error loading fallback data: {e}")
            return False
    
    def get_data_summary(self) -> Dict:
        """Get summary statistics of stored data"""
        try:
            query = """
                SELECT 
                    COUNT(*) as total_candles,
                    MIN(timestamp) as earliest_timestamp,
                    MAX(timestamp) as latest_timestamp,
                    AVG(volume) as avg_volume,
                    MIN(close) as min_price,
                    MAX(close) as max_price
                FROM ohlcv_data 
                WHERE symbol = ? AND timeframe = ?
            """
            
            result = db.execute_query(query, (self.symbol, self.timeframe))
            
            if result:
                summary = result[0]
                if summary['earliest_timestamp']:
                    summary['earliest_timestamp'] = datetime.fromtimestamp(summary['earliest_timestamp'])
                if summary['latest_timestamp']:
                    summary['latest_timestamp'] = datetime.fromtimestamp(summary['latest_timestamp'])
                
                return summary
            
            return {}
            
        except Exception as e:
            logger.error(f"Error getting data summary: {e}")
            return {}