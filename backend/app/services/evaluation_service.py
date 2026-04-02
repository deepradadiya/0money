"""
Walk-forward validation and model evaluation service
"""
import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Optional, Any
from datetime import datetime, timedelta
import vectorbt as vbt

from utils.config import settings
from utils.logger import setup_logger
from utils.db import db

logger = setup_logger(__name__)

class WalkForwardValidator:
    """Walk-forward validation implementation"""
    
    def __init__(self):
        self.train_window = settings.WFV_TRAIN_WINDOW
        self.val_window = settings.WFV_VAL_WINDOW
        self.step = settings.WFV_STEP
    
    def create_folds(self, df: pd.DataFrame) -> List[Dict[str, Any]]:
        """Create walk-forward validation folds"""
        folds = []
        
        # Convert to days if we have hourly data
        total_days = len(df) // 24 if len(df) > 24 else len(df)
        
        if total_days < self.train_window + self.val_window:
            logger.warning(f"Insufficient data for walk-forward validation. "
                         f"Need {self.train_window + self.val_window} days, have {total_days}")
            return []
        
        fold_num = 0
        start_day = 0
        
        while start_day + self.train_window + self.val_window <= total_days:
            # Calculate indices (assuming hourly data)
            train_start_idx = start_day * 24
            train_end_idx = (start_day + self.train_window) * 24
            val_start_idx = train_end_idx
            val_end_idx = (start_day + self.train_window + self.val_window) * 24
            
            # Ensure indices are within bounds
            train_end_idx = min(train_end_idx, len(df))
            val_end_idx = min(val_end_idx, len(df))
            
            if val_end_idx <= val_start_idx:
                break
            
            fold = {
                'fold_num': fold_num,
                'train_start': train_start_idx,
                'train_end': train_end_idx,
                'val_start': val_start_idx,
                'val_end': val_end_idx,
                'train_period': f"Day {start_day} to {start_day + self.train_window}",
                'val_period': f"Day {start_day + self.train_window} to {start_day + self.train_window + self.val_window}"
            }
            
            folds.append(fold)
            fold_num += 1
            start_day += self.step
        
        logger.info(f"Created {len(folds)} walk-forward validation folds")
        return folds
    
    def validate_model(self, model_class, X: pd.DataFrame, y: pd.Series, 
                      model_params: Dict = None) -> Dict[str, Any]:
        """Run walk-forward validation for a model"""
        logger.info(f"Running walk-forward validation for {model_class.__name__}")
        
        folds = self.create_folds(X)
        if not folds:
            return {'success': False, 'error': 'Insufficient data for validation'}
        
        fold_results = []
        all_predictions = []
        all_targets = []
        
        for fold in folds:
            try:
                # Extract fold data
                X_train = X.iloc[fold['train_start']:fold['train_end']]
                y_train = y.iloc[fold['train_start']:fold['train_end']]
                X_val = X.iloc[fold['val_start']:fold['val_end']]
                y_val = y.iloc[fold['val_start']:fold['val_end']]
                
                if len(X_train) == 0 or len(X_val) == 0:
                    continue
                
                # Train model on fold
                model = model_class(**(model_params or {}))
                model.train(X_train, y_train)
                
                # Evaluate on validation set
                metrics = model.evaluate(X_val, y_val)
                
                # Get predictions for backtesting
                predictions, confidence = model.predict(X_val)
                
                # Run vectorbt backtest on this fold
                backtest_results = self._run_fold_backtest(
                    X_val, y_val, predictions, confidence
                )
                
                fold_result = {
                    'fold_num': fold['fold_num'],
                    'train_samples': len(X_train),
                    'val_samples': len(X_val),
                    'metrics': metrics,
                    'backtest': backtest_results
                }
                
                fold_results.append(fold_result)
                
                # Collect predictions for overall evaluation
                all_predictions.extend(predictions)
                all_targets.extend(y_val.values)
                
                logger.info(f"Fold {fold['fold_num']}: Accuracy={metrics.get('accuracy', 0):.3f}, "
                          f"F1={metrics.get('f1_score', 0):.3f}")
                
            except Exception as e:
                logger.error(f"Error in fold {fold['fold_num']}: {e}")
                continue
        
        if not fold_results:
            return {'success': False, 'error': 'No successful folds'}
        
        # Calculate aggregate metrics
        aggregate_metrics = self._calculate_aggregate_metrics(fold_results)
        
        return {
            'success': True,
            'num_folds': len(fold_results),
            'fold_results': fold_results,
            'aggregate_metrics': aggregate_metrics,
            'all_predictions': all_predictions,
            'all_targets': all_targets
        }
    
    def _run_fold_backtest(self, X_val: pd.DataFrame, y_val: pd.Series, 
                          predictions: np.ndarray, confidence: np.ndarray) -> Dict[str, float]:
        """Run vectorbt backtest on a single fold"""
        try:
            # Get price data (assuming 'close' is in X_val or we need to reconstruct it)
            if 'close' in X_val.columns:
                prices = X_val['close']
            else:
                # If close price not available, create mock prices for testing
                prices = pd.Series(np.random.randn(len(X_val)).cumsum() + 100, 
                                 index=X_val.index)
            
            # Convert predictions to signals
            # Apply confidence threshold
            signals = np.where(confidence >= settings.CONFIDENCE_THRESHOLD, predictions, 0)
            
            # Create entries and exits
            entries = signals == 1  # BUY signals
            exits = (signals == -1) | (signals == 0)  # SELL or HOLD signals
            
            # Run vectorbt simulation
            pf = vbt.Portfolio.from_signals(
                prices,
                entries=entries,
                exits=exits,
                init_cash=settings.PAPER_TRADING_INIT_CASH,
                fees=settings.BACKTEST_FEES,
                slippage=settings.BACKTEST_SLIPPAGE
            )
            
            # Calculate metrics
            total_return = pf.total_return()
            sharpe_ratio = pf.sharpe_ratio()
            max_drawdown = pf.max_drawdown()
            win_rate = pf.trades.win_rate()
            
            return {
                'total_return': float(total_return) if not pd.isna(total_return) else 0.0,
                'sharpe_ratio': float(sharpe_ratio) if not pd.isna(sharpe_ratio) else 0.0,
                'max_drawdown': float(max_drawdown) if not pd.isna(max_drawdown) else 0.0,
                'win_rate': float(win_rate) if not pd.isna(win_rate) else 0.0,
                'total_trades': len(pf.trades.records)
            }
            
        except Exception as e:
            logger.warning(f"Backtest failed for fold: {e}")
            return {
                'total_return': 0.0,
                'sharpe_ratio': 0.0,
                'max_drawdown': 0.0,
                'win_rate': 0.0,
                'total_trades': 0
            }
    
    def _calculate_aggregate_metrics(self, fold_results: List[Dict]) -> Dict[str, float]:
        """Calculate aggregate metrics across all folds"""
        # Extract metrics from all folds
        accuracies = [fold['metrics'].get('accuracy', 0) for fold in fold_results]
        f1_scores = [fold['metrics'].get('f1_score', 0) for fold in fold_results]
        
        # Extract backtest metrics
        returns = [fold['backtest'].get('total_return', 0) for fold in fold_results]
        sharpe_ratios = [fold['backtest'].get('sharpe_ratio', 0) for fold in fold_results]
        max_drawdowns = [fold['backtest'].get('max_drawdown', 0) for fold in fold_results]
        win_rates = [fold['backtest'].get('win_rate', 0) for fold in fold_results]
        
        return {
            'mean_accuracy': np.mean(accuracies),
            'std_accuracy': np.std(accuracies),
            'mean_f1_score': np.mean(f1_scores),
            'std_f1_score': np.std(f1_scores),
            'mean_return': np.mean(returns),
            'std_return': np.std(returns),
            'mean_sharpe': np.mean(sharpe_ratios),
            'std_sharpe': np.std(sharpe_ratios),
            'mean_max_drawdown': np.mean(max_drawdowns),
            'mean_win_rate': np.mean(win_rates)
        }

class EvaluationService:
    """Service for model evaluation and performance monitoring"""
    
    def __init__(self):
        self.wfv = WalkForwardValidator()
    
    def evaluate_model_with_wfv(self, model_class, X: pd.DataFrame, y: pd.Series,
                               model_params: Dict = None) -> Dict[str, Any]:
        """Evaluate model using walk-forward validation"""
        return self.wfv.validate_model(model_class, X, y, model_params)
    
    def compare_models(self, model_configs: Dict[str, Dict], X: pd.DataFrame, 
                      y: pd.Series) -> Dict[str, Any]:
        """Compare multiple models using walk-forward validation"""
        logger.info(f"Comparing {len(model_configs)} models with walk-forward validation")
        
        results = {}
        
        for model_name, config in model_configs.items():
            logger.info(f"Evaluating {model_name}")
            
            model_class = config.pop('model_class')
            model_params = config
            
            result = self.evaluate_model_with_wfv(model_class, X, y, model_params)
            results[model_name] = result
        
        # Create comparison summary
        comparison = self._create_comparison_summary(results)
        
        return {
            'success': True,
            'individual_results': results,
            'comparison': comparison
        }
    
    def _create_comparison_summary(self, results: Dict[str, Dict]) -> Dict[str, Any]:
        """Create summary comparison of model performances"""
        summary = {
            'best_accuracy': {'model': None, 'value': float('-inf')},
            'best_f1': {'model': None, 'value': float('-inf')},
            'best_sharpe': {'model': None, 'value': float('-inf')},
            'best_return': {'model': None, 'value': float('-inf')},
            'lowest_drawdown': {'model': None, 'value': float('inf')},
            'rankings': []
        }
        
        model_scores = []
        
        for model_name, result in results.items():
            if not result.get('success'):
                continue
            
            metrics = result.get('aggregate_metrics', {})
            
            # Track best metrics
            accuracy = metrics.get('mean_accuracy', 0)
            f1_score = metrics.get('mean_f1_score', 0)
            sharpe = metrics.get('mean_sharpe', 0)
            total_return = metrics.get('mean_return', 0)
            max_drawdown = metrics.get('mean_max_drawdown', 1)
            
            if accuracy > summary['best_accuracy']['value']:
                summary['best_accuracy'] = {'model': model_name, 'value': accuracy}
            
            if f1_score > summary['best_f1']['value']:
                summary['best_f1'] = {'model': model_name, 'value': f1_score}
            
            if sharpe > summary['best_sharpe']['value']:
                summary['best_sharpe'] = {'model': model_name, 'value': sharpe}
            
            if total_return > summary['best_return']['value']:
                summary['best_return'] = {'model': model_name, 'value': total_return}
            
            if max_drawdown < summary['lowest_drawdown']['value']:
                summary['lowest_drawdown'] = {'model': model_name, 'value': max_drawdown}
            
            # Calculate composite score
            score = (
                accuracy * 0.3 +
                f1_score * 0.2 +
                sharpe * 0.3 +
                total_return * 0.1 +
                (1 - max_drawdown) * 0.1  # Lower drawdown is better
            )
            
            model_scores.append({
                'model': model_name,
                'score': score,
                'metrics': metrics
            })
        
        # Sort by composite score
        model_scores.sort(key=lambda x: x['score'], reverse=True)
        summary['rankings'] = model_scores
        
        return summary
    
    def performance_gating(self, challenger_metrics: Dict[str, float], 
                          champion_metrics: Optional[Dict[str, float]] = None) -> Dict[str, Any]:
        """Evaluate if challenger model should be promoted"""
        logger.info("Running performance gating evaluation")
        
        if champion_metrics is None:
            # No champion exists, promote challenger if it meets minimum thresholds
            meets_accuracy = challenger_metrics.get('mean_accuracy', 0) >= 0.52  # Slightly above random
            meets_f1 = challenger_metrics.get('mean_f1_score', 0) >= 0.50
            meets_sharpe = challenger_metrics.get('mean_sharpe', 0) >= 0.0  # At least break-even
            
            should_promote = meets_accuracy and meets_f1 and meets_sharpe
            
            return {
                'should_promote': should_promote,
                'reason': 'No champion exists - promoting if meets minimum thresholds',
                'criteria_met': {
                    'accuracy': meets_accuracy,
                    'f1_score': meets_f1,
                    'sharpe': meets_sharpe
                },
                'challenger_metrics': challenger_metrics
            }
        
        # Compare challenger vs champion
        accuracy_improved = challenger_metrics.get('mean_accuracy', 0) > champion_metrics.get('mean_accuracy', 0)
        f1_improved = challenger_metrics.get('mean_f1_score', 0) > champion_metrics.get('mean_f1_score', 0)
        sharpe_improved = challenger_metrics.get('mean_sharpe', 0) > champion_metrics.get('mean_sharpe', 0)
        
        # All three must improve for promotion
        should_promote = accuracy_improved and f1_improved and sharpe_improved
        
        return {
            'should_promote': should_promote,
            'reason': 'Challenger must improve on all key metrics',
            'criteria_met': {
                'accuracy_improved': accuracy_improved,
                'f1_improved': f1_improved,
                'sharpe_improved': sharpe_improved
            },
            'challenger_metrics': challenger_metrics,
            'champion_metrics': champion_metrics
        }