"""
Paper trading service for BTC/USDT simulation
"""
import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Any
from datetime import datetime
import json

from utils.config import settings
from utils.logger import setup_logger
from utils.db import db

logger = setup_logger(__name__)

class PaperTradingService:
    """Paper trading simulation service"""
    
    def __init__(self):
        self.init_cash = settings.PAPER_TRADING_INIT_CASH
        self.fees = settings.BACKTEST_FEES
        self.current_position = None
        self.current_balance = self.init_cash
        self.total_pnl = 0.0
        
        # Initialize portfolio state
        self._load_portfolio_state()
    
    def _load_portfolio_state(self):
        """Load current portfolio state from database"""
        try:
            # Get the latest portfolio state
            query = """
                SELECT * FROM paper_trades 
                ORDER BY timestamp DESC 
                LIMIT 1
            """
            
            results = db.execute_query(query)
            
            if results:
                last_trade = results[0]
                # Reconstruct portfolio state from last trade
                if last_trade['exit_price'] is None:  # Open position
                    self.current_position = {
                        'type': last_trade['position_type'],
                        'entry_price': last_trade['entry_price'],
                        'entry_time': last_trade['timestamp'],
                        'signal': last_trade['signal'],
                        'model_id': last_trade['model_id']
                    }
                else:
                    self.current_position = None
                
                # Calculate current balance from all trades
                self._recalculate_balance()
            
            logger.info(f"Portfolio state loaded. Balance: ${self.current_balance:.2f}, "
                       f"Position: {self.current_position['type'] if self.current_position else 'FLAT'}")
            
        except Exception as e:
            logger.error(f"Error loading portfolio state: {e}")
            # Reset to initial state
            self.current_position = None
            self.current_balance = self.init_cash
            self.total_pnl = 0.0
    
    def _recalculate_balance(self):
        """Recalculate current balance from all trades"""
        try:
            query = """
                SELECT SUM(COALESCE(pnl_usdt, 0)) as total_pnl
                FROM paper_trades 
                WHERE pnl_usdt IS NOT NULL
            """
            
            results = db.execute_query(query)
            
            if results and results[0]['total_pnl'] is not None:
                self.total_pnl = float(results[0]['total_pnl'])
                self.current_balance = self.init_cash + self.total_pnl
            else:
                self.total_pnl = 0.0
                self.current_balance = self.init_cash
                
        except Exception as e:
            logger.error(f"Error recalculating balance: {e}")
            self.total_pnl = 0.0
            self.current_balance = self.init_cash
    
    def process_signal(self, signal: str, price: float, confidence: float, 
                      model_id: str, timestamp: datetime = None) -> Dict[str, Any]:
        """Process a trading signal and update portfolio"""
        if timestamp is None:
            timestamp = datetime.utcnow()
        
        logger.info(f"Processing signal: {signal} at ${price:.2f} (confidence: {confidence:.3f})")
        
        # Apply confidence threshold
        if confidence < settings.CONFIDENCE_THRESHOLD:
            signal = 'HOLD'
            logger.info(f"Signal changed to HOLD due to low confidence ({confidence:.3f} < {settings.CONFIDENCE_THRESHOLD})")
        
        trade_result = None
        
        try:
            if signal == 'BUY':
                trade_result = self._process_buy_signal(price, confidence, model_id, timestamp)
            elif signal == 'SELL':
                trade_result = self._process_sell_signal(price, confidence, model_id, timestamp)
            elif signal == 'HOLD':
                trade_result = self._process_hold_signal(price, confidence, model_id, timestamp)
            
            # Log the signal processing
            self._log_prediction(signal, price, confidence, model_id, timestamp)
            
            return {
                'success': True,
                'signal_processed': signal,
                'price': price,
                'confidence': confidence,
                'trade_result': trade_result,
                'current_position': self.current_position,
                'current_balance': self.current_balance,
                'total_pnl': self.total_pnl
            }
            
        except Exception as e:
            logger.error(f"Error processing signal: {e}")
            return {
                'success': False,
                'error': str(e),
                'signal': signal,
                'price': price
            }
    
    def _process_buy_signal(self, price: float, confidence: float, 
                           model_id: str, timestamp: datetime) -> Dict[str, Any]:
        """Process BUY signal"""
        if self.current_position is None:
            # Open long position
            return self._open_long_position(price, confidence, model_id, timestamp)
        
        elif self.current_position['type'] == 'SHORT':
            # Close short position first, then open long
            close_result = self._close_position(price, model_id, timestamp)
            open_result = self._open_long_position(price, confidence, model_id, timestamp)
            
            return {
                'action': 'CLOSE_SHORT_OPEN_LONG',
                'close_result': close_result,
                'open_result': open_result
            }
        
        else:
            # Already long, hold position
            return {'action': 'HOLD_LONG', 'message': 'Already in long position'}
    
    def _process_sell_signal(self, price: float, confidence: float, 
                            model_id: str, timestamp: datetime) -> Dict[str, Any]:
        """Process SELL signal"""
        if self.current_position is None:
            # Open short position
            return self._open_short_position(price, confidence, model_id, timestamp)
        
        elif self.current_position['type'] == 'LONG':
            # Close long position first, then open short
            close_result = self._close_position(price, model_id, timestamp)
            open_result = self._open_short_position(price, confidence, model_id, timestamp)
            
            return {
                'action': 'CLOSE_LONG_OPEN_SHORT',
                'close_result': close_result,
                'open_result': open_result
            }
        
        else:
            # Already short, hold position
            return {'action': 'HOLD_SHORT', 'message': 'Already in short position'}
    
    def _process_hold_signal(self, price: float, confidence: float, 
                            model_id: str, timestamp: datetime) -> Dict[str, Any]:
        """Process HOLD signal"""
        if self.current_position is not None:
            # Close any open position
            return self._close_position(price, model_id, timestamp)
        else:
            # Already flat, do nothing
            return {'action': 'HOLD_FLAT', 'message': 'No position to close'}
    
    def _open_long_position(self, price: float, confidence: float, 
                           model_id: str, timestamp: datetime) -> Dict[str, Any]:
        """Open a long position"""
        # Calculate position size (use 95% of available balance)
        position_value = self.current_balance * 0.95
        fees_paid = position_value * self.fees
        
        self.current_position = {
            'type': 'LONG',
            'entry_price': price,
            'entry_time': timestamp,
            'signal': 'BUY',
            'model_id': model_id,
            'position_value': position_value,
            'fees_paid': fees_paid
        }
        
        # Store trade in database
        self._store_trade(
            timestamp=timestamp,
            signal='BUY',
            entry_price=price,
            position_type='LONG',
            model_id=model_id
        )
        
        logger.info(f"Opened LONG position at ${price:.2f}, value: ${position_value:.2f}")
        
        return {
            'action': 'OPEN_LONG',
            'entry_price': price,
            'position_value': position_value,
            'fees_paid': fees_paid
        }
    
    def _open_short_position(self, price: float, confidence: float, 
                            model_id: str, timestamp: datetime) -> Dict[str, Any]:
        """Open a short position"""
        # Calculate position size (use 95% of available balance)
        position_value = self.current_balance * 0.95
        fees_paid = position_value * self.fees
        
        self.current_position = {
            'type': 'SHORT',
            'entry_price': price,
            'entry_time': timestamp,
            'signal': 'SELL',
            'model_id': model_id,
            'position_value': position_value,
            'fees_paid': fees_paid
        }
        
        # Store trade in database
        self._store_trade(
            timestamp=timestamp,
            signal='SELL',
            entry_price=price,
            position_type='SHORT',
            model_id=model_id
        )
        
        logger.info(f"Opened SHORT position at ${price:.2f}, value: ${position_value:.2f}")
        
        return {
            'action': 'OPEN_SHORT',
            'entry_price': price,
            'position_value': position_value,
            'fees_paid': fees_paid
        }
    
    def _close_position(self, price: float, model_id: str, timestamp: datetime) -> Dict[str, Any]:
        """Close the current position"""
        if self.current_position is None:
            return {'action': 'NO_POSITION', 'message': 'No position to close'}
        
        entry_price = self.current_position['entry_price']
        position_type = self.current_position['type']
        position_value = self.current_position['position_value']
        entry_fees = self.current_position['fees_paid']
        
        # Calculate PnL
        if position_type == 'LONG':
            price_change_pct = (price - entry_price) / entry_price
        else:  # SHORT
            price_change_pct = (entry_price - price) / entry_price
        
        # Calculate gross PnL
        gross_pnl = position_value * price_change_pct
        
        # Calculate exit fees
        exit_fees = position_value * self.fees
        
        # Net PnL after fees
        net_pnl = gross_pnl - entry_fees - exit_fees
        pnl_pct = net_pnl / position_value * 100
        
        # Update balance
        self.current_balance += net_pnl
        self.total_pnl += net_pnl
        
        # Update trade in database
        self._update_trade_exit(
            entry_time=self.current_position['entry_time'],
            exit_price=price,
            pnl_usdt=net_pnl,
            pnl_pct=pnl_pct
        )
        
        logger.info(f"Closed {position_type} position. Entry: ${entry_price:.2f}, "
                   f"Exit: ${price:.2f}, PnL: ${net_pnl:.2f} ({pnl_pct:.2f}%)")
        
        result = {
            'action': f'CLOSE_{position_type}',
            'entry_price': entry_price,
            'exit_price': price,
            'gross_pnl': gross_pnl,
            'net_pnl': net_pnl,
            'pnl_pct': pnl_pct,
            'total_fees': entry_fees + exit_fees,
            'new_balance': self.current_balance
        }
        
        # Clear current position
        self.current_position = None
        
        return result
    
    def _store_trade(self, timestamp: datetime, signal: str, entry_price: float,
                    position_type: str, model_id: str):
        """Store new trade in database"""
        try:
            with db.get_connection() as conn:
                conn.execute("""
                    INSERT INTO paper_trades 
                    (timestamp, signal, entry_price, position_type, model_id)
                    VALUES (?, ?, ?, ?, ?)
                """, (
                    timestamp.isoformat(),
                    signal,
                    entry_price,
                    position_type,
                    model_id
                ))
                
        except Exception as e:
            logger.error(f"Error storing trade: {e}")
    
    def _update_trade_exit(self, entry_time: datetime, exit_price: float,
                          pnl_usdt: float, pnl_pct: float):
        """Update trade with exit information"""
        try:
            with db.get_connection() as conn:
                conn.execute("""
                    UPDATE paper_trades 
                    SET exit_price = ?, pnl_usdt = ?, pnl_pct = ?
                    WHERE timestamp = ? AND exit_price IS NULL
                """, (
                    exit_price,
                    pnl_usdt,
                    pnl_pct,
                    entry_time.isoformat()
                ))
                
        except Exception as e:
            logger.error(f"Error updating trade exit: {e}")
    
    def _log_prediction(self, signal: str, price: float, confidence: float,
                       model_id: str, timestamp: datetime):
        """Log prediction in database"""
        try:
            with db.get_connection() as conn:
                conn.execute("""
                    INSERT INTO prediction_log 
                    (timestamp, model_id, signal, confidence, feature_snapshot, drift_status)
                    VALUES (?, ?, ?, ?, ?, ?)
                """, (
                    timestamp.isoformat(),
                    model_id,
                    signal,
                    confidence,
                    json.dumps({'price': price}),
                    'GREEN'  # Default drift status
                ))
                
        except Exception as e:
            logger.error(f"Error logging prediction: {e}")
    
    def get_portfolio_summary(self) -> Dict[str, Any]:
        """Get current portfolio summary"""
        try:
            # Get trade statistics
            query = """
                SELECT 
                    COUNT(*) as total_trades,
                    COUNT(CASE WHEN pnl_usdt > 0 THEN 1 END) as winning_trades,
                    COUNT(CASE WHEN pnl_usdt < 0 THEN 1 END) as losing_trades,
                    AVG(CASE WHEN pnl_usdt > 0 THEN pnl_usdt END) as avg_win,
                    AVG(CASE WHEN pnl_usdt < 0 THEN pnl_usdt END) as avg_loss,
                    MAX(pnl_usdt) as best_trade,
                    MIN(pnl_usdt) as worst_trade
                FROM paper_trades 
                WHERE pnl_usdt IS NOT NULL
            """
            
            results = db.execute_query(query)
            stats = results[0] if results else {}
            
            # Calculate win rate
            total_trades = stats.get('total_trades', 0)
            winning_trades = stats.get('winning_trades', 0)
            win_rate = (winning_trades / total_trades * 100) if total_trades > 0 else 0
            
            # Calculate profit factor
            avg_win = stats.get('avg_win', 0) or 0
            avg_loss = stats.get('avg_loss', 0) or 0
            profit_factor = abs(avg_win / avg_loss) if avg_loss != 0 else 0
            
            return {
                'current_balance': self.current_balance,
                'initial_balance': self.init_cash,
                'total_pnl': self.total_pnl,
                'total_return_pct': (self.total_pnl / self.init_cash * 100),
                'current_position': self.current_position,
                'trade_statistics': {
                    'total_trades': total_trades,
                    'winning_trades': winning_trades,
                    'losing_trades': stats.get('losing_trades', 0),
                    'win_rate': win_rate,
                    'avg_win': avg_win,
                    'avg_loss': avg_loss,
                    'profit_factor': profit_factor,
                    'best_trade': stats.get('best_trade', 0),
                    'worst_trade': stats.get('worst_trade', 0)
                }
            }
            
        except Exception as e:
            logger.error(f"Error getting portfolio summary: {e}")
            return {
                'current_balance': self.current_balance,
                'initial_balance': self.init_cash,
                'total_pnl': self.total_pnl,
                'total_return_pct': 0,
                'current_position': self.current_position,
                'error': str(e)
            }
    
    def get_trade_history(self, limit: int = 100) -> List[Dict[str, Any]]:
        """Get trade history"""
        try:
            query = """
                SELECT * FROM paper_trades 
                ORDER BY timestamp DESC 
                LIMIT ?
            """
            
            results = db.execute_query(query, (limit,))
            
            return results
            
        except Exception as e:
            logger.error(f"Error getting trade history: {e}")
            return []
    
    def reset_portfolio(self) -> Dict[str, Any]:
        """Reset portfolio to initial state"""
        try:
            # Clear current position
            self.current_position = None
            self.current_balance = self.init_cash
            self.total_pnl = 0.0
            
            # Optionally clear trade history (commented out for safety)
            # with db.get_connection() as conn:
            #     conn.execute("DELETE FROM paper_trades")
            #     conn.execute("DELETE FROM prediction_log")
            
            logger.info("Portfolio reset to initial state")
            
            return {
                'success': True,
                'message': 'Portfolio reset successfully',
                'current_balance': self.current_balance,
                'total_pnl': self.total_pnl
            }
            
        except Exception as e:
            logger.error(f"Error resetting portfolio: {e}")
            return {
                'success': False,
                'error': str(e)
            }