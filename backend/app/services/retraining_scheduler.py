"""
Retraining scheduler for controlled continuous learning
"""
import threading
import time
from datetime import datetime, timedelta
from typing import Dict, Any, Optional
import schedule

from services.training_pipeline import TrainingPipeline
from services.data_service import DataService
from utils.config import settings
from utils.logger import setup_logger

logger = setup_logger(__name__)

class RetrainingScheduler:
    """Scheduler for automated model retraining"""
    
    def __init__(self):
        self.training_pipeline = TrainingPipeline()
        self.data_service = DataService()
        self.is_running = False
        self.scheduler_thread = None
        self.last_retrain_time = None
        
        # Setup schedule
        schedule.every(settings.RETRAINING_FREQUENCY_HOURS).hours.do(self._scheduled_retrain)
    
    def start(self):
        """Start the retraining scheduler"""
        if self.is_running:
            logger.warning("Scheduler is already running")
            return
        
        self.is_running = True
        self.scheduler_thread = threading.Thread(target=self._run_scheduler, daemon=True)
        self.scheduler_thread.start()
        
        logger.info(f"Retraining scheduler started (frequency: {settings.RETRAINING_FREQUENCY_HOURS}h)")
    
    def stop(self):
        """Stop the retraining scheduler"""
        self.is_running = False
        if self.scheduler_thread:
            self.scheduler_thread.join(timeout=5)
        
        logger.info("Retraining scheduler stopped")
    
    def _run_scheduler(self):
        """Main scheduler loop"""
        while self.is_running:
            try:
                schedule.run_pending()
                time.sleep(60)  # Check every minute
            except Exception as e:
                logger.error(f"Scheduler error: {e}")
                time.sleep(300)  # Wait 5 minutes on error
    
    def _scheduled_retrain(self):
        """Execute scheduled retraining"""
        try:
            logger.info("Starting scheduled retraining")
            
            # Update market data first
            self._update_market_data()
            
            # Run retraining pipeline
            result = self.run_retraining()
            
            if result['success']:
                self.last_retrain_time = datetime.now()
                logger.info(f"Scheduled retraining completed successfully: {result.get('model_id')}")
            else:
                logger.error(f"Scheduled retraining failed: {result.get('error')}")
                
        except Exception as e:
            logger.error(f"Scheduled retraining error: {e}")
    
    def _update_market_data(self):
        """Update market data before retraining"""
        try:
            logger.info("Updating market data")
            success = self.data_service.update_data()
            if success:
                logger.info("Market data updated successfully")
            else:
                logger.warning("Market data update failed")
        except Exception as e:
            logger.error(f"Market data update error: {e}")
    
    def run_retraining(self, symbol: str = "BTCUSDT", timeframe: str = "1h",
                      model_configs: Optional[Dict[str, Dict]] = None) -> Dict[str, Any]:
        """Run the retraining pipeline"""
        try:
            logger.info("Starting retraining pipeline")
            
            # Default model configurations
            if model_configs is None:
                model_configs = {
                    'random_forest': {
                        'type': 'randomforest',
                        'n_estimators': 100,
                        'max_depth': 10,
                        'min_samples_split': 5
                    },
                    'lstm': {
                        'type': 'lstm',
                        'hidden_size': 64,
                        'num_layers': 2,
                        'epochs': 30,
                        'sequence_length': 20
                    }
                }
            
            # Use rolling window for training data
            result = self.training_pipeline.run_comparison_training(
                models_config=model_configs,
                symbol=symbol,
                timeframe=timeframe,
                days_back=settings.ROLLING_WINDOW_DAYS
            )
            
            if result['success']:
                # Find the best performing model from this training run
                best_model = self._find_best_model(result['results'])
                
                if best_model:
                    logger.info(f"Retraining completed. Best model: {best_model['model_id']}")
                    return {
                        'success': True,
                        'model_id': best_model['model_id'],
                        'metrics': best_model['metrics'],
                        'all_results': result['results']
                    }
                else:
                    return {
                        'success': False,
                        'error': 'No successful models in retraining',
                        'all_results': result['results']
                    }
            else:
                return result
                
        except Exception as e:
            logger.error(f"Retraining pipeline failed: {e}")
            return {'success': False, 'error': str(e)}
    
    def _find_best_model(self, results: Dict[str, Dict]) -> Optional[Dict[str, Any]]:
        """Find the best performing model from training results"""
        best_model = None
        best_score = float('-inf')
        
        for model_name, result in results.items():
            if not result.get('success'):
                continue
            
            metrics = result.get('metrics', {})
            
            # Calculate composite score
            accuracy = metrics.get('val_accuracy', 0)
            sharpe = metrics.get('val_sharpe_ratio', 0)
            
            # Weighted score (accuracy 60%, sharpe 40%)
            score = accuracy * 0.6 + sharpe * 0.4
            
            if score > best_score:
                best_score = score
                best_model = result
        
        return best_model
    
    def force_retrain(self, **kwargs) -> Dict[str, Any]:
        """Force immediate retraining (manual trigger)"""
        logger.info("Force retraining triggered")
        return self.run_retraining(**kwargs)
    
    def get_status(self) -> Dict[str, Any]:
        """Get scheduler status"""
        return {
            'is_running': self.is_running,
            'last_retrain_time': self.last_retrain_time.isoformat() if self.last_retrain_time else None,
            'next_scheduled_run': self._get_next_run_time(),
            'frequency_hours': settings.RETRAINING_FREQUENCY_HOURS,
            'rolling_window_days': settings.ROLLING_WINDOW_DAYS
        }
    
    def _get_next_run_time(self) -> Optional[str]:
        """Get next scheduled run time"""
        try:
            jobs = schedule.jobs
            if jobs:
                next_run = min(job.next_run for job in jobs)
                return next_run.isoformat()
        except Exception:
            pass
        return None
    
    def update_schedule(self, frequency_hours: int):
        """Update retraining frequency"""
        try:
            # Clear existing schedule
            schedule.clear()
            
            # Set new schedule
            schedule.every(frequency_hours).hours.do(self._scheduled_retrain)
            
            logger.info(f"Retraining frequency updated to {frequency_hours} hours")
            
        except Exception as e:
            logger.error(f"Error updating schedule: {e}")

class DriftDetector:
    """Detect data drift in market conditions"""
    
    def __init__(self):
        self.data_service = DataService()
    
    def detect_drift(self, symbol: str = "BTCUSDT", timeframe: str = "1h",
                    window_days: int = 7) -> Dict[str, Any]:
        """Detect if market conditions have significantly changed"""
        try:
            # Get recent data
            end_date = datetime.now()
            start_date = end_date - timedelta(days=window_days * 2)
            
            df = self.data_service.get_data(
                symbol=symbol,
                timeframe=timeframe,
                start_date=start_date,
                end_date=end_date
            )
            
            if len(df) < window_days * 24:  # Assuming hourly data
                return {'drift_detected': False, 'reason': 'Insufficient data'}
            
            # Split into two periods
            mid_point = len(df) // 2
            period1 = df.iloc[:mid_point]
            period2 = df.iloc[mid_point:]
            
            # Calculate statistics for each period
            stats1 = self._calculate_market_stats(period1)
            stats2 = self._calculate_market_stats(period2)
            
            # Detect significant changes
            drift_signals = []
            
            # Volatility drift
            vol_change = abs(stats2['volatility'] - stats1['volatility']) / stats1['volatility']
            if vol_change > 0.5:  # 50% change in volatility
                drift_signals.append(f"Volatility change: {vol_change:.2%}")
            
            # Volume drift
            vol_ratio_change = abs(stats2['avg_volume'] - stats1['avg_volume']) / stats1['avg_volume']
            if vol_ratio_change > 0.3:  # 30% change in volume
                drift_signals.append(f"Volume change: {vol_ratio_change:.2%}")
            
            # Price trend change
            trend_change = abs(stats2['trend'] - stats1['trend'])
            if trend_change > 0.02:  # 2% change in trend
                drift_signals.append(f"Trend change: {trend_change:.2%}")
            
            drift_detected = len(drift_signals) > 0
            
            return {
                'drift_detected': drift_detected,
                'signals': drift_signals,
                'period1_stats': stats1,
                'period2_stats': stats2,
                'analysis_date': datetime.now().isoformat()
            }
            
        except Exception as e:
            logger.error(f"Drift detection failed: {e}")
            return {'drift_detected': False, 'error': str(e)}
    
    def _calculate_market_stats(self, df: pd.DataFrame) -> Dict[str, float]:
        """Calculate market statistics for a period"""
        returns = df['close'].pct_change().dropna()
        
        return {
            'volatility': returns.std(),
            'avg_volume': df['volume'].mean(),
            'trend': returns.mean(),
            'max_drawdown': self._calculate_drawdown(df['close']),
            'price_range': (df['high'].max() - df['low'].min()) / df['close'].mean()
        }
    
    def _calculate_drawdown(self, prices: pd.Series) -> float:
        """Calculate maximum drawdown"""
        peak = prices.expanding().max()
        drawdown = (prices - peak) / peak
        return abs(drawdown.min())