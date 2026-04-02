"""
Training pipeline for BTC/USDT ML models with walk-forward validation
"""
import pandas as pd
import numpy as np
from typing import Dict, Tuple, Optional, Any
from datetime import datetime, timedelta
import uuid

from services.data_service import DataService
from services.feature_engineering import FeatureEngineer
from services.evaluation_service import EvaluationService
from services.backtest_service import BacktestService
from models.baseline_model import BaselineModel
from models.transformer_model import TransformerModel
from utils.config import settings
from utils.logger import setup_logger
from utils.db import db

logger = setup_logger(__name__)

class TrainingPipeline:
    """Complete training pipeline with walk-forward validation"""
    
    def __init__(self):
        self.data_service = DataService()
        self.feature_engineer = FeatureEngineer()
        self.evaluation_service = EvaluationService()
        self.backtest_service = BacktestService()
    
    
    def prepare_training_data(self, days_back: int = None) -> Tuple[pd.DataFrame, pd.Series, pd.Series]:
        """Prepare training data with features and targets"""
        try:
            logger.info("Preparing BTC/USDT training data")
            
            # Get OHLCV data
            if days_back:
                end_date = datetime.utcnow()
                start_date = end_date - timedelta(days=days_back)
                df = self.data_service.get_ohlcv_data(start_date=start_date, end_date=end_date)
            else:
                df = self.data_service.get_ohlcv_data()
            
            if df.empty:
                raise ValueError("No OHLCV data available")
            
            logger.info(f"Loaded {len(df)} OHLCV records")
            
            # Create features
            df_features = self.feature_engineer.create_features(df)
            
            if df_features.empty:
                raise ValueError("Feature engineering failed")
            
            # Create target
            target = self.feature_engineer.create_target(df_features)
            
            # Align features and target
            min_length = min(len(df_features), len(target))
            df_features = df_features.iloc[:min_length]
            target = target.iloc[:min_length]
            
            # Get feature columns and prices
            feature_columns = self.feature_engineer.get_feature_names()
            X = df_features[feature_columns]
            
            # Extract prices for backtesting
            prices = df_features['close'].iloc[:len(X)]
            
            logger.info(f"Prepared {len(X)} samples with {len(feature_columns)} features")
            logger.info(f"Target distribution: {target.value_counts().to_dict()}")
            
            return X, target, prices
            
        except Exception as e:
            logger.error(f"Error preparing training data: {e}")
            return pd.DataFrame(), pd.Series(), pd.Series()
    
    def train_model(self, model_type: str, X: pd.DataFrame, y: pd.Series, 
                   prices: pd.Series, **model_params) -> Dict[str, Any]:
        """Train a single model with walk-forward validation"""
        try:
            logger.info(f"Training {model_type} model with walk-forward validation")
            
            # Create model instance
            if model_type.lower() == 'baseline':
                model_class = BaselineModel
            elif model_type.lower() == 'transformer':
                model_class = TransformerModel
            else:
                raise ValueError(f"Unknown model type: {model_type}")
            
            # Run walk-forward validation
            wfv_results = self.evaluation_service.evaluate_model_with_wfv(
                model_class, X, y, model_params
            )
            
            if not wfv_results['success']:
                return {
                    'success': False,
                    'error': wfv_results.get('error', 'Walk-forward validation failed')
                }
            
            # Train final model on most recent data
            # Use last WFV_TRAIN_WINDOW days for final training
            train_samples = settings.WFV_TRAIN_WINDOW * 24  # Assuming hourly data
            X_final = X.iloc[-train_samples:]
            y_final = y.iloc[-train_samples:]
            
            model = model_class(**model_params)
            model.train(X_final, y_final)
            
            # Run backtest on validation window
            val_samples = settings.WFV_VAL_WINDOW * 24
            X_val = X.iloc[-val_samples:]
            prices_val = prices.iloc[-val_samples:]
            
            backtest_results = self.backtest_service.run_model_backtest(
                model, X_val, prices_val
            )
            
            # Combine metrics
            aggregate_metrics = wfv_results['aggregate_metrics']
            final_metrics = {
                **aggregate_metrics,
                'backtest_total_return': backtest_results.get('total_return_pct', 0),
                'backtest_sharpe_ratio': backtest_results.get('sharpe_ratio', 0),
                'backtest_max_drawdown': backtest_results.get('max_drawdown_pct', 0),
                'wfv_folds': wfv_results['num_folds']
            }
            
            # Save model
            model_path = model.save()
            
            return {
                'success': True,
                'model': model,
                'model_path': model_path,
                'metrics': final_metrics,
                'wfv_results': wfv_results,
                'backtest_results': backtest_results
            }
            
        except Exception as e:
            logger.error(f"Error training {model_type} model: {e}")
            return {
                'success': False,
                'error': str(e)
            }
    
    def run_training_pipeline(self, model_types: list = None, days_back: int = None) -> Dict[str, Any]:
        """Run complete training pipeline for specified models"""
        try:
            logger.info("Starting BTC/USDT training pipeline")
            
            if model_types is None:
                model_types = ['baseline', 'transformer']
            
            # Prepare data
            X, y, prices = self.prepare_training_data(days_back)
            
            if X.empty or y.empty:
                return {
                    'success': False,
                    'error': 'No training data available'
                }
            
            results = {}
            
            # Train each model type
            for model_type in model_types:
                logger.info(f"Training {model_type} model")
                
                # Get default parameters for model type
                if model_type.lower() == 'baseline':
                    model_params = {}
                elif model_type.lower() == 'transformer':
                    model_params = {}
                else:
                    logger.warning(f"Unknown model type: {model_type}")
                    continue
                
                result = self.train_model(model_type, X, y, prices, **model_params)
                results[model_type] = result
                
                # Register successful models
                if result['success']:
                    self._register_model(result['model'], result['metrics'])
            
            # Determine best model and promote if appropriate
            best_model = self._find_best_model(results)
            if best_model:
                promotion_result = self._evaluate_for_promotion(best_model)
                results['promotion'] = promotion_result
            
            return {
                'success': True,
                'results': results,
                'data_info': {
                    'total_samples': len(X),
                    'features': len(X.columns),
                    'target_distribution': y.value_counts().to_dict()
                }
            }
            
        except Exception as e:
            logger.error(f"Training pipeline failed: {e}")
            return {
                'success': False,
                'error': str(e)
            }
    
    def _register_model(self, model, metrics: Dict[str, float]):
        """Register model in database"""
        try:
            with db.get_connection() as conn:
                conn.execute("""
                    INSERT INTO model_registry 
                    (model_id, model_type, trained_at, accuracy, f1_score, 
                     sharpe_ratio, pnl_pct, win_rate, max_drawdown, 
                     wfv_folds, status, model_path)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """, (
                    model.model_id,
                    model.__class__.__name__,
                    datetime.utcnow().isoformat(),
                    metrics.get('mean_accuracy', 0),
                    metrics.get('mean_f1_score', 0),
                    metrics.get('backtest_sharpe_ratio', 0),
                    metrics.get('backtest_total_return', 0),
                    metrics.get('mean_win_rate', 0),
                    metrics.get('backtest_max_drawdown', 0),
                    metrics.get('wfv_folds', 0),
                    'challenger',
                    getattr(model, 'model_id', '') + ('.pth' if hasattr(model, 'model_params') else '.joblib')
                ))
            
            logger.info(f"Registered model {model.model_id} in database")
            
        except Exception as e:
            logger.error(f"Error registering model: {e}")
    
    def _find_best_model(self, results: Dict[str, Dict]) -> Optional[Dict[str, Any]]:
        """Find the best performing model from training results"""
        best_model = None
        best_score = float('-inf')
        
        for model_name, result in results.items():
            if not result.get('success'):
                continue
            
            metrics = result.get('metrics', {})
            
            # Calculate composite score
            accuracy = metrics.get('mean_accuracy', 0)
            f1_score = metrics.get('mean_f1_score', 0)
            sharpe = metrics.get('backtest_sharpe_ratio', 0)
            
            # Weighted score
            score = accuracy * 0.4 + f1_score * 0.3 + sharpe * 0.3
            
            if score > best_score:
                best_score = score
                best_model = result
        
        return best_model
    
    def _evaluate_for_promotion(self, model_result: Dict[str, Any]) -> Dict[str, Any]:
        """Evaluate if model should be promoted to champion"""
        try:
            # Get current champion
            champion_query = """
                SELECT * FROM model_registry 
                WHERE status = 'champion' 
                ORDER BY trained_at DESC 
                LIMIT 1
            """
            
            champion_results = db.execute_query(champion_query)
            
            challenger_metrics = model_result['metrics']
            champion_metrics = None
            
            if champion_results:
                champion = champion_results[0]
                champion_metrics = {
                    'mean_accuracy': champion['accuracy'],
                    'mean_f1_score': champion['f1_score'],
                    'mean_sharpe': champion['sharpe_ratio']
                }
            
            # Run performance gating
            gating_result = self.evaluation_service.performance_gating(
                challenger_metrics, champion_metrics
            )
            
            if gating_result['should_promote']:
                # Promote challenger to champion
                model_id = model_result['model'].model_id
                
                with db.get_connection() as conn:
                    # Demote current champion
                    conn.execute("""
                        UPDATE model_registry 
                        SET status = 'retired' 
                        WHERE status = 'champion'
                    """)
                    
                    # Promote challenger
                    conn.execute("""
                        UPDATE model_registry 
                        SET status = 'champion' 
                        WHERE model_id = ?
                    """, (model_id,))
                
                logger.info(f"Model {model_id} promoted to champion")
                
                # Log promotion event
                self._log_training_event('MODEL_PROMOTION', model_id, 
                                        f"Model promoted to champion: {gating_result['reason']}")
            else:
                logger.info(f"Model not promoted: {gating_result['reason']}")
                
                # Log rejection
                model_id = model_result['model'].model_id
                self._log_training_event('MODEL_REJECTION', model_id, 
                                        f"Model rejected: {gating_result['reason']}")
            
            return gating_result
            
        except Exception as e:
            logger.error(f"Error evaluating for promotion: {e}")
            return {
                'should_promote': False,
                'error': str(e)
            }
    
    def _log_training_event(self, event_type: str, model_id: str, message: str):
        """Log training events"""
        try:
            with db.get_connection() as conn:
                conn.execute("""
                    INSERT INTO training_log 
                    (event_type, model_id, message)
                    VALUES (?, ?, ?)
                """, (event_type, model_id, message))
                
        except Exception as e:
            logger.error(f"Error logging training event: {e}")