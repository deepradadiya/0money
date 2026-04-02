"""
Vectorbt backtesting service for BTC/USDT trading
"""
import pandas as pd
import numpy as np
import vectorbt as vbt
from typing import Dict, List, Optional, Any, Tuple
from datetime import datetime
import json

from utils.config import settings
from utils.logger import setup_logger
from utils.db import db

logger = setup_logger(__name__)

class BacktestService:
    """Vectorbt-based backtesting service"""
    
    def __init__(self):
        self.init_cash = settings.PAPER_TRADING_INIT_CASH
        self.fees = settings.BACKTEST_FEES
        self.slippage = settings.BACKTEST_SLIPPAGE
    
    def run_backtest(self, prices: pd.Series, signals: np.ndarray, 
                    confidence: np.ndarray = None, model_id: str = None) -> Dict[str, Any]:
        """Run comprehensive backtest using vectorbt"""
        try:
            logger.info(f"Running backtest for model {model_id}")
            
            # Apply confidence threshold if provided
            if confidence is not None:
                signals = np.where(confidence >= settings.CONFIDENCE_THRESHOLD, signals, 0)
            
            # Convert signals to entries and exits
            entries, exits = self._signals_to_entries_exits(signals)
            
            # Ensure we have valid signals
            if not np.any(entries) and not np.any(exits):
                logger.warning("No valid trading signals found")
                return self._empty_backtest_result()
            
            # Run vectorbt portfolio simulation
            pf = vbt.Portfolio.from_signals(
                prices,
                entries=entries,
                exits=exits,
                init_cash=self.init_cash,
                fees=self.fees,
                slippage=self.slippage,
                freq='1H'  # 1-hour frequency for BTC/USDT
            )
            
            # Calculate comprehensive metrics
            results = self._calculate_backtest_metrics(pf, prices)
            
            # Store results in database
            if model_id:
                self._store_backtest_results(model_id, results, prices.index[0], prices.index[-1])
            
            logger.info(f"Backtest completed. Total return: {results['total_return_pct']:.2f}%")
            return results
            
        except Exception as e:
            logger.error(f"Backtest failed: {e}")
            return self._empty_backtest_result()
    
    def _signals_to_entries_exits(self, signals: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Convert trading signals to entry/exit arrays"""
        entries = np.zeros(len(signals), dtype=bool)
        exits = np.zeros(len(signals), dtype=bool)
        
        position = 0  # 0: flat, 1: long, -1: short
        
        for i, signal in enumerate(signals):
            if signal == 1 and position <= 0:  # BUY signal
                entries[i] = True
                if position == -1:  # Close short first
                    exits[i] = True
                position = 1
            elif signal == -1 and position >= 0:  # SELL signal
                if position == 1:  # Close long first
                    exits[i] = True
                entries[i] = True  # Then open short
                position = -1
            elif signal == 0 and position != 0:  # HOLD signal - close any position
                exits[i] = True
                position = 0
        
        return entries, exits
    
    def _calculate_backtest_metrics(self, pf: vbt.Portfolio, prices: pd.Series) -> Dict[str, Any]:
        """Calculate comprehensive backtest metrics"""
        try:
            # Basic portfolio metrics
            total_return = pf.total_return()
            total_return_pct = total_return * 100
            
            # Risk metrics
            sharpe_ratio = pf.sharpe_ratio()
            max_drawdown = pf.max_drawdown()
            max_drawdown_pct = max_drawdown * 100
            
            # Trade statistics
            trades = pf.trades
            total_trades = len(trades.records)
            win_rate = trades.win_rate() if total_trades > 0 else 0
            avg_win = trades.winning.pnl.mean() if len(trades.winning.records) > 0 else 0
            avg_loss = trades.losing.pnl.mean() if len(trades.losing.records) > 0 else 0
            profit_factor = abs(avg_win / avg_loss) if avg_loss != 0 else 0
            
            # Duration metrics
            avg_trade_duration = trades.duration.mean() if total_trades > 0 else pd.Timedelta(0)
            avg_trade_duration_hours = avg_trade_duration.total_seconds() / 3600 if avg_trade_duration else 0
            
            # Portfolio value metrics
            final_value = pf.value().iloc[-1]
            
            # Volatility
            returns = pf.returns()
            volatility = returns.std() * np.sqrt(24 * 365)  # Annualized volatility for hourly data
            
            # Calmar ratio (return / max drawdown)
            calmar_ratio = total_return / max_drawdown if max_drawdown > 0 else 0
            
            # Sortino ratio (return / downside deviation)
            downside_returns = returns[returns < 0]
            downside_deviation = downside_returns.std() * np.sqrt(24 * 365)
            sortino_ratio = total_return / downside_deviation if downside_deviation > 0 else 0
            
            return {
                'success': True,
                'total_return': float(total_return),
                'total_return_pct': float(total_return_pct),
                'sharpe_ratio': float(sharpe_ratio) if not pd.isna(sharpe_ratio) else 0.0,
                'max_drawdown': float(max_drawdown),
                'max_drawdown_pct': float(max_drawdown_pct),
                'calmar_ratio': float(calmar_ratio),
                'sortino_ratio': float(sortino_ratio),
                'volatility': float(volatility) if not pd.isna(volatility) else 0.0,
                'total_trades': int(total_trades),
                'win_rate': float(win_rate) if not pd.isna(win_rate) else 0.0,
                'avg_win': float(avg_win) if not pd.isna(avg_win) else 0.0,
                'avg_loss': float(avg_loss) if not pd.isna(avg_loss) else 0.0,
                'profit_factor': float(profit_factor),
                'avg_trade_duration_hours': float(avg_trade_duration_hours),
                'final_value': float(final_value),
                'init_cash': self.init_cash,
                'fees': self.fees,
                'slippage': self.slippage
            }
            
        except Exception as e:
            logger.error(f"Error calculating backtest metrics: {e}")
            return self._empty_backtest_result()
    
    def _empty_backtest_result(self) -> Dict[str, Any]:
        """Return empty backtest result for failed backtests"""
        return {
            'success': False,
            'total_return': 0.0,
            'total_return_pct': 0.0,
            'sharpe_ratio': 0.0,
            'max_drawdown': 0.0,
            'max_drawdown_pct': 0.0,
            'calmar_ratio': 0.0,
            'sortino_ratio': 0.0,
            'volatility': 0.0,
            'total_trades': 0,
            'win_rate': 0.0,
            'avg_win': 0.0,
            'avg_loss': 0.0,
            'profit_factor': 0.0,
            'avg_trade_duration_hours': 0.0,
            'final_value': self.init_cash,
            'init_cash': self.init_cash,
            'fees': self.fees,
            'slippage': self.slippage
        }
    
    def _store_backtest_results(self, model_id: str, results: Dict[str, Any],
                               start_date: datetime, end_date: datetime):
        """Store backtest results in database"""
        try:
            with db.get_connection() as conn:
                conn.execute("""
                    INSERT INTO backtest_results 
                    (model_id, start_date, end_date, total_pnl_usdt, total_pnl_pct,
                     win_rate, max_drawdown, sharpe_ratio, total_trades, 
                     avg_trade_duration, results_data)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """, (
                    model_id,
                    start_date.isoformat(),
                    end_date.isoformat(),
                    results['final_value'] - results['init_cash'],
                    results['total_return_pct'],
                    results['win_rate'],
                    results['max_drawdown_pct'],
                    results['sharpe_ratio'],
                    results['total_trades'],
                    results['avg_trade_duration_hours'],
                    json.dumps(results)
                ))
            
            logger.info(f"Stored backtest results for model {model_id}")
            
        except Exception as e:
            logger.error(f"Error storing backtest results: {e}")
    
    def get_backtest_results(self, model_id: str) -> Optional[Dict[str, Any]]:
        """Retrieve backtest results for a model"""
        try:
            query = """
                SELECT * FROM backtest_results 
                WHERE model_id = ? 
                ORDER BY created_at DESC 
                LIMIT 1
            """
            
            results = db.execute_query(query, (model_id,))
            
            if results:
                result = results[0]
                # Parse the stored JSON results
                if result['results_data']:
                    detailed_results = json.loads(result['results_data'])
                    return {
                        'model_id': result['model_id'],
                        'start_date': result['start_date'],
                        'end_date': result['end_date'],
                        'created_at': result['created_at'],
                        'summary': {
                            'total_pnl_usdt': result['total_pnl_usdt'],
                            'total_pnl_pct': result['total_pnl_pct'],
                            'win_rate': result['win_rate'],
                            'max_drawdown': result['max_drawdown'],
                            'sharpe_ratio': result['sharpe_ratio'],
                            'total_trades': result['total_trades'],
                            'avg_trade_duration': result['avg_trade_duration']
                        },
                        'detailed_results': detailed_results
                    }
            
            return None
            
        except Exception as e:
            logger.error(f"Error retrieving backtest results: {e}")
            return None
    
    def compare_backtests(self, model_ids: List[str]) -> Dict[str, Any]:
        """Compare backtest results for multiple models"""
        try:
            comparison = {
                'models': {},
                'best_return': {'model_id': None, 'value': float('-inf')},
                'best_sharpe': {'model_id': None, 'value': float('-inf')},
                'best_win_rate': {'model_id': None, 'value': float('-inf')},
                'lowest_drawdown': {'model_id': None, 'value': float('inf')}
            }
            
            for model_id in model_ids:
                results = self.get_backtest_results(model_id)
                if results:
                    comparison['models'][model_id] = results
                    
                    # Track best metrics
                    summary = results['summary']
                    
                    if summary['total_pnl_pct'] > comparison['best_return']['value']:
                        comparison['best_return'] = {
                            'model_id': model_id, 
                            'value': summary['total_pnl_pct']
                        }
                    
                    if summary['sharpe_ratio'] > comparison['best_sharpe']['value']:
                        comparison['best_sharpe'] = {
                            'model_id': model_id, 
                            'value': summary['sharpe_ratio']
                        }
                    
                    if summary['win_rate'] > comparison['best_win_rate']['value']:
                        comparison['best_win_rate'] = {
                            'model_id': model_id, 
                            'value': summary['win_rate']
                        }
                    
                    if summary['max_drawdown'] < comparison['lowest_drawdown']['value']:
                        comparison['lowest_drawdown'] = {
                            'model_id': model_id, 
                            'value': summary['max_drawdown']
                        }
            
            return comparison
            
        except Exception as e:
            logger.error(f"Error comparing backtests: {e}")
            return {'error': str(e)}
    
    def run_model_backtest(self, model, X: pd.DataFrame, prices: pd.Series) -> Dict[str, Any]:
        """Run backtest for a trained model"""
        try:
            # Get model predictions
            predictions, confidence = model.predict(X)
            
            # Align predictions with prices
            # Account for sequence length in transformer models
            if hasattr(model, 'model_params') and 'sequence_length' in model.model_params:
                seq_len = model.model_params['sequence_length']
                aligned_prices = prices.iloc[seq_len-1:seq_len-1+len(predictions)]
            else:
                aligned_prices = prices.iloc[:len(predictions)]
            
            # Ensure alignment
            min_len = min(len(predictions), len(aligned_prices))
            predictions = predictions[:min_len]
            confidence = confidence[:min_len]
            aligned_prices = aligned_prices.iloc[:min_len]
            
            # Run backtest
            return self.run_backtest(
                aligned_prices, 
                predictions, 
                confidence, 
                getattr(model, 'model_id', None)
            )
            
        except Exception as e:
            logger.error(f"Error running model backtest: {e}")
            return self._empty_backtest_result()