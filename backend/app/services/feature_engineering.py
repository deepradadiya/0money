"""
Feature engineering service for BTC/USDT trading
"""
import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple
import json

try:
    import talib
except ImportError:
    print("Warning: TA-Lib not installed. Using fallback calculations.")
    talib = None

from utils.config import settings
from utils.logger import setup_logger
from utils.db import db

logger = setup_logger(__name__)

class FeatureEngineer:
    """Feature engineering for BTC/USDT trading signals"""
    
    def __init__(self):
        self.feature_columns = []
    
    def create_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Create all trading features from OHLCV data"""
        if df.empty:
            return df
        
        logger.info("Creating BTC/USDT trading features")
        df_features = df.copy()
        
        # Technical indicators
        df_features = self._add_rsi(df_features)
        df_features = self._add_macd(df_features)
        df_features = self._add_ema(df_features)
        df_features = self._add_atr(df_features)
        df_features = self._add_bollinger_bands(df_features)
        df_features = self._add_obv(df_features)
        
        # Price-derived features
        df_features = self._add_returns(df_features)
        df_features = self._add_volatility(df_features)
        df_features = self._add_price_ratios(df_features)
        
        # Market regime features
        df_features = self._add_market_regime(df_features)
        
        # Volume features
        df_features = self._add_volume_features(df_features)
        
        # Remove NaN values created by indicators
        df_features = df_features.dropna()
        
        # Store feature column names (exclude OHLCV and metadata)
        self.feature_columns = [col for col in df_features.columns 
                              if col not in ['open', 'high', 'low', 'close', 'volume', 'symbol', 'timeframe']]
        
        logger.info(f"Created {len(self.feature_columns)} features")
        return df_features
    
    def _add_rsi(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add RSI indicator (14 period)"""
        try:
            if talib:
                df['rsi_14'] = talib.RSI(df['close'], timeperiod=14)
            else:
                # Fallback RSI calculation
                delta = df['close'].diff()
                gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
                loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
                rs = gain / loss
                df['rsi_14'] = 100 - (100 / (1 + rs))
            
            # RSI-based features
            df['rsi_oversold'] = (df['rsi_14'] < 30).astype(int)
            df['rsi_overbought'] = (df['rsi_14'] > 70).astype(int)
            df['rsi_normalized'] = (df['rsi_14'] - 50) / 50  # Normalize to [-1, 1]
            
        except Exception as e:
            logger.warning(f"Error calculating RSI: {e}")
            df['rsi_14'] = 50
            df['rsi_oversold'] = 0
            df['rsi_overbought'] = 0
            df['rsi_normalized'] = 0
        
        return df
    
    def _add_macd(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add MACD indicator (12, 26, 9)"""
        try:
            if talib:
                macd_line, signal_line, histogram = talib.MACD(
                    df['close'], fastperiod=12, slowperiod=26, signalperiod=9
                )
            else:
                # Fallback MACD calculation
                ema_fast = df['close'].ewm(span=12).mean()
                ema_slow = df['close'].ewm(span=26).mean()
                macd_line = ema_fast - ema_slow
                signal_line = macd_line.ewm(span=9).mean()
                histogram = macd_line - signal_line
            
            df['macd_line'] = macd_line
            df['macd_signal'] = signal_line
            df['macd_histogram'] = histogram
            
            # MACD crossover signals
            df['macd_bullish'] = ((macd_line > signal_line) & 
                                 (macd_line.shift(1) <= signal_line.shift(1))).astype(int)
            df['macd_bearish'] = ((macd_line < signal_line) & 
                                 (macd_line.shift(1) >= signal_line.shift(1))).astype(int)
            
            # Normalize MACD histogram
            df['macd_histogram_normalized'] = df['macd_histogram'] / df['close']
            
        except Exception as e:
            logger.warning(f"Error calculating MACD: {e}")
            df['macd_line'] = 0
            df['macd_signal'] = 0
            df['macd_histogram'] = 0
            df['macd_bullish'] = 0
            df['macd_bearish'] = 0
            df['macd_histogram_normalized'] = 0
        
        return df
    
    def _add_ema(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add EMA indicators (9, 21, 50, 200)"""
        try:
            periods = [9, 21, 50, 200]
            
            for period in periods:
                if talib:
                    df[f'ema_{period}'] = talib.EMA(df['close'], timeperiod=period)
                else:
                    df[f'ema_{period}'] = df['close'].ewm(span=period).mean()
                
                # Price relative to EMA
                df[f'price_above_ema_{period}'] = (df['close'] > df[f'ema_{period}']).astype(int)
                
                # EMA slope (normalized)
                df[f'ema_{period}_slope'] = df[f'ema_{period}'].diff() / df['close']
            
            # EMA crossovers
            df['ema_golden_cross'] = ((df['ema_9'] > df['ema_21']) & 
                                     (df['ema_9'].shift(1) <= df['ema_21'].shift(1))).astype(int)
            df['ema_death_cross'] = ((df['ema_9'] < df['ema_21']) & 
                                    (df['ema_9'].shift(1) >= df['ema_21'].shift(1))).astype(int)
            
            # Long-term trend
            df['long_term_trend'] = ((df['ema_50'] > df['ema_200']).astype(int) * 2 - 1)  # -1 or 1
            
        except Exception as e:
            logger.warning(f"Error calculating EMA: {e}")
            for period in [9, 21, 50, 200]:
                df[f'ema_{period}'] = df['close']
                df[f'price_above_ema_{period}'] = 1
                df[f'ema_{period}_slope'] = 0
        
        return df
    
    def _add_atr(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add ATR indicator (14 period)"""
        try:
            if talib:
                df['atr_14'] = talib.ATR(df['high'], df['low'], df['close'], timeperiod=14)
            else:
                # Fallback ATR calculation
                high_low = df['high'] - df['low']
                high_close = np.abs(df['high'] - df['close'].shift())
                low_close = np.abs(df['low'] - df['close'].shift())
                true_range = np.maximum(high_low, np.maximum(high_close, low_close))
                df['atr_14'] = true_range.rolling(window=14).mean()
            
            # Normalized ATR (as percentage of close price)
            df['atr_pct'] = df['atr_14'] / df['close'] * 100
            
            # Volatility regime based on ATR
            atr_ma = df['atr_pct'].rolling(window=20).mean()
            df['high_volatility'] = (df['atr_pct'] > atr_ma * 1.5).astype(int)
            
        except Exception as e:
            logger.warning(f"Error calculating ATR: {e}")
            df['atr_14'] = df['high'] - df['low']
            df['atr_pct'] = 1.0
            df['high_volatility'] = 0
        
        return df
    
    def _add_bollinger_bands(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add Bollinger Bands (20, 2σ)"""
        try:
            if talib:
                bb_upper, bb_middle, bb_lower = talib.BBANDS(
                    df['close'], timeperiod=20, nbdevup=2, nbdevdn=2
                )
            else:
                # Fallback Bollinger Bands calculation
                bb_middle = df['close'].rolling(window=20).mean()
                bb_std = df['close'].rolling(window=20).std()
                bb_upper = bb_middle + (bb_std * 2)
                bb_lower = bb_middle - (bb_std * 2)
            
            df['bb_upper'] = bb_upper
            df['bb_middle'] = bb_middle
            df['bb_lower'] = bb_lower
            
            # Bollinger Band position (0 to 1)
            df['bb_position'] = (df['close'] - bb_lower) / (bb_upper - bb_lower)
            
            # Bollinger Band width (normalized)
            df['bb_width'] = (bb_upper - bb_lower) / bb_middle
            
            # Bollinger Band squeeze
            df['bb_squeeze'] = (df['bb_width'] < df['bb_width'].rolling(20).quantile(0.1)).astype(int)
            
        except Exception as e:
            logger.warning(f"Error calculating Bollinger Bands: {e}")
            df['bb_upper'] = df['close'] * 1.02
            df['bb_middle'] = df['close']
            df['bb_lower'] = df['close'] * 0.98
            df['bb_position'] = 0.5
            df['bb_width'] = 0.04
            df['bb_squeeze'] = 0
        
        return df
    
    def _add_obv(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add On Balance Volume"""
        try:
            if talib:
                df['obv'] = talib.OBV(df['close'], df['volume'])
            else:
                # Fallback OBV calculation
                obv = [0]
                for i in range(1, len(df)):
                    if df['close'].iloc[i] > df['close'].iloc[i-1]:
                        obv.append(obv[-1] + df['volume'].iloc[i])
                    elif df['close'].iloc[i] < df['close'].iloc[i-1]:
                        obv.append(obv[-1] - df['volume'].iloc[i])
                    else:
                        obv.append(obv[-1])
                df['obv'] = obv
            
            # OBV moving average and normalized
            df['obv_ma'] = df['obv'].rolling(window=20).mean()
            df['obv_normalized'] = (df['obv'] - df['obv_ma']) / df['obv_ma'].abs()
            
        except Exception as e:
            logger.warning(f"Error calculating OBV: {e}")
            df['obv'] = df['volume'].cumsum()
            df['obv_ma'] = df['obv']
            df['obv_normalized'] = 0
        
        return df
    
    def _add_returns(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add return-based features"""
        # Log returns (1, 3, 5 period)
        df['log_return_1'] = np.log(df['close'] / df['close'].shift(1))
        df['log_return_3'] = np.log(df['close'] / df['close'].shift(3))
        df['log_return_5'] = np.log(df['close'] / df['close'].shift(5))
        
        # Simple returns
        df['return_1'] = df['close'].pct_change()
        df['return_3'] = df['close'].pct_change(3)
        df['return_5'] = df['close'].pct_change(5)
        
        # Cumulative returns
        df['cum_return_5'] = (1 + df['return_1']).rolling(5).apply(np.prod) - 1
        df['cum_return_10'] = (1 + df['return_1']).rolling(10).apply(np.prod) - 1
        
        return df
    
    def _add_volatility(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add volatility features"""
        # Rolling volatility (10, 20 period)
        df['volatility_10'] = df['log_return_1'].rolling(10).std()
        df['volatility_20'] = df['log_return_1'].rolling(20).std()
        
        # Volatility regime
        vol_ma = df['volatility_20'].rolling(50).mean()
        df['vol_regime'] = np.where(df['volatility_20'] > vol_ma, 1, 0)
        
        # Realized volatility (Garman-Klass estimator)
        df['gk_volatility'] = np.sqrt(
            0.5 * (np.log(df['high'] / df['low'])) ** 2 -
            (2 * np.log(2) - 1) * (np.log(df['close'] / df['open'])) ** 2
        )
        
        return df
    
    def _add_price_ratios(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add price ratio features"""
        # High-Low range normalized by close
        df['hl_range_normalized'] = (df['high'] - df['low']) / df['close']
        
        # Close position within the day's range
        df['close_position'] = (df['close'] - df['low']) / (df['high'] - df['low'])
        
        # Price relative to recent highs/lows
        df['price_vs_high_20'] = df['close'] / df['high'].rolling(20).max()
        df['price_vs_low_20'] = df['close'] / df['low'].rolling(20).min()
        
        return df
    
    def _add_market_regime(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add market regime features"""
        # Trend classification based on EMA50 vs EMA200 + ATR threshold
        ema_diff = (df['ema_50'] - df['ema_200']) / df['close']
        atr_threshold = df['atr_pct'] / 100 * 0.5  # 50% of ATR as threshold
        
        df['trend_up'] = (ema_diff > atr_threshold).astype(int)
        df['trend_down'] = (ema_diff < -atr_threshold).astype(int)
        df['ranging'] = ((ema_diff.abs() <= atr_threshold)).astype(int)
        
        # Trend strength
        df['trend_strength'] = abs(ema_diff) / atr_threshold
        
        # Support/Resistance levels
        df['near_resistance'] = (df['close'] > df['high'].rolling(20).max() * 0.98).astype(int)
        df['near_support'] = (df['close'] < df['low'].rolling(20).min() * 1.02).astype(int)
        
        return df
    
    def _add_volume_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add volume-based features"""
        # Volume moving average (20 period)
        df['volume_ma_20'] = df['volume'].rolling(20).mean()
        
        # Volume ratio
        df['volume_ratio'] = df['volume'] / df['volume_ma_20']
        
        # High volume indicator
        df['high_volume'] = (df['volume'] > df['volume_ma_20'] * 1.5).astype(int)
        
        # Volume-weighted average price (VWAP) approximation
        df['vwap'] = (df['volume'] * (df['high'] + df['low'] + df['close']) / 3).rolling(20).sum() / df['volume'].rolling(20).sum()
        df['price_vs_vwap'] = df['close'] / df['vwap']
        
        return df
    
    def create_target(self, df: pd.DataFrame) -> pd.Series:
        """Create target variable using forward return window"""
        logger.info("Creating target variable with forward return window")
        
        # Calculate future returns using FUTURE_RETURN_WINDOW
        future_close = df['close'].shift(-settings.FUTURE_RETURN_WINDOW)
        future_return = (future_close - df['close']) / df['close']
        
        # Create classification target based on threshold
        threshold = settings.TARGET_THRESHOLD
        
        target = np.where(
            future_return > threshold, 1,      # BUY signal
            np.where(future_return < -threshold, -1, 0)  # SELL signal, HOLD
        )
        
        target_series = pd.Series(target, index=df.index, name='target')
        
        # Remove last FUTURE_RETURN_WINDOW rows where target cannot be calculated
        target_series = target_series[:-settings.FUTURE_RETURN_WINDOW]
        
        # Log target distribution
        target_counts = pd.Series(target_series).value_counts()
        logger.info(f"Target distribution: {target_counts.to_dict()}")
        
        return target_series
    
    def store_features(self, df_features: pd.DataFrame, target: pd.Series) -> bool:
        """Store feature snapshots in database"""
        try:
            logger.info("Storing feature snapshots")
            
            # Align features and target
            min_length = min(len(df_features), len(target))
            df_aligned = df_features.iloc[:min_length]
            target_aligned = target.iloc[:min_length]
            
            with db.get_connection() as conn:
                for i, (timestamp, row) in enumerate(df_aligned.iterrows()):
                    # Extract only feature columns
                    feature_data = {col: row[col] for col in self.feature_columns if col in row}
                    
                    conn.execute("""
                        INSERT OR REPLACE INTO features 
                        (timestamp, feature_data, target, symbol)
                        VALUES (?, ?, ?, ?)
                    """, (
                        int(timestamp.timestamp()),
                        json.dumps(feature_data, default=str),
                        int(target_aligned.iloc[i]),
                        settings.SYMBOL
                    ))
            
            logger.info(f"Stored {len(df_aligned)} feature snapshots")
            return True
            
        except Exception as e:
            logger.error(f"Error storing features: {e}")
            return False
    
    def get_feature_names(self) -> List[str]:
        """Get list of feature column names"""
        return self.feature_columns.copy()
    
    def get_features_from_db(self, start_date: Optional[datetime] = None,
                           end_date: Optional[datetime] = None) -> Tuple[pd.DataFrame, pd.Series]:
        """Retrieve features and targets from database"""
        try:
            query = """
                SELECT timestamp, feature_data, target
                FROM features 
                WHERE symbol = ?
            """
            params = [settings.SYMBOL]
            
            if start_date:
                query += " AND timestamp >= ?"
                params.append(int(start_date.timestamp()))
            
            if end_date:
                query += " AND timestamp <= ?"
                params.append(int(end_date.timestamp()))
            
            query += " ORDER BY timestamp ASC"
            
            results = db.execute_query(query, params)
            
            if not results:
                return pd.DataFrame(), pd.Series()
            
            # Parse feature data
            features_list = []
            targets = []
            timestamps = []
            
            for row in results:
                feature_data = json.loads(row['feature_data'])
                features_list.append(feature_data)
                targets.append(row['target'])
                timestamps.append(pd.to_datetime(row['timestamp'], unit='s', utc=True))
            
            # Create DataFrame
            df_features = pd.DataFrame(features_list, index=timestamps)
            target_series = pd.Series(targets, index=timestamps, name='target')
            
            logger.info(f"Retrieved {len(df_features)} feature records from database")
            return df_features, target_series
            
        except Exception as e:
            logger.error(f"Error retrieving features from database: {e}")
            return pd.DataFrame(), pd.Series()