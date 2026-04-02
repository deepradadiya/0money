"""
Data drift detection service using Population Stability Index (PSI)
"""
import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple
from datetime import datetime, timedelta
import json

from utils.config import settings
from utils.logger import setup_logger

logger = setup_logger(__name__)

class DriftDetector:
    """Population Stability Index (PSI) based drift detection"""
    
    def __init__(self):
        self.psi_moderate_threshold = settings.DRIFT_PSI_MODERATE
        self.psi_significant_threshold = settings.DRIFT_PSI_SIGNIFICANT
        self.lookback_days = settings.DRIFT_LOOKBACK_DAYS
        
        # Key features to monitor for drift
        self.monitored_features = [
            'rsi_14', 'macd_histogram', 'atr_pct', 'log_return_1',
            'volatility_20', 'bb_position', 'volume_ratio', 'ema_9_slope'
        ]
    
    def calculate_psi(self, baseline: pd.Series, current: pd.Series, 
                     bins: int = 10) -> float:
        """Calculate Population Stability Index between two distributions"""
        try:
            # Remove NaN values
            baseline = baseline.dropna()
            current = current.dropna()
            
            if len(baseline) == 0 or len(current) == 0:
                return 0.0
            
            # Create bins based on baseline distribution
            _, bin_edges = np.histogram(baseline, bins=bins)
            
            # Ensure bin edges cover the range of both distributions
            min_val = min(baseline.min(), current.min())
            max_val = max(baseline.max(), current.max())
            
            if bin_edges[0] > min_val:
                bin_edges[0] = min_val - 1e-6
            if bin_edges[-1] < max_val:
                bin_edges[-1] = max_val + 1e-6
            
            # Calculate frequencies for both distributions
            baseline_freq, _ = np.histogram(baseline, bins=bin_edges)
            current_freq, _ = np.histogram(current, bins=bin_edges)
            
            # Convert to proportions
            baseline_prop = baseline_freq / len(baseline)
            current_prop = current_freq / len(current)
            
            # Add small epsilon to avoid division by zero
            epsilon = 1e-6
            baseline_prop = np.where(baseline_prop == 0, epsilon, baseline_prop)
            current_prop = np.where(current_prop == 0, epsilon, current_prop)
            
            # Calculate PSI
            psi = np.sum((current_prop - baseline_prop) * np.log(current_prop / baseline_prop))
            
            return float(psi)
            
        except Exception as e:
            logger.error(f"Error calculating PSI: {e}")
            return 0.0
    
    def detect_drift(self, baseline_features: pd.DataFrame, 
                    current_features: pd.DataFrame) -> Dict[str, Any]:
        """Detect drift between baseline and current feature distributions"""
        logger.info("Running drift detection analysis")
        
        drift_results = {
            'overall_status': 'GREEN',
            'overall_psi': 0.0,
            'feature_psi': {},
            'drift_features': [],
            'analysis_timestamp': datetime.utcnow().isoformat()
        }
        
        try:
            total_psi = 0.0
            significant_drift_count = 0
            moderate_drift_count = 0
            
            # Calculate PSI for each monitored feature
            for feature in self.monitored_features:
                if feature in baseline_features.columns and feature in current_features.columns:
                    psi = self.calculate_psi(
                        baseline_features[feature], 
                        current_features[feature]
                    )
                    
                    drift_results['feature_psi'][feature] = psi
                    total_psi += psi
                    
                    # Classify drift level
                    if psi > self.psi_significant_threshold:
                        drift_level = 'SIGNIFICANT'
                        significant_drift_count += 1
                    elif psi > self.psi_moderate_threshold:
                        drift_level = 'MODERATE'
                        moderate_drift_count += 1
                    else:
                        drift_level = 'NONE'
                    
                    if drift_level != 'NONE':
                        drift_results['drift_features'].append({
                            'feature': feature,
                            'psi': psi,
                            'level': drift_level
                        })
                    
                    logger.debug(f"Feature {feature}: PSI={psi:.4f}, Level={drift_level}")
            
            # Calculate overall PSI
            num_features = len([f for f in self.monitored_features 
                              if f in baseline_features.columns and f in current_features.columns])
            
            if num_features > 0:
                drift_results['overall_psi'] = total_psi / num_features
            
            # Determine overall drift status
            if significant_drift_count > 0:
                drift_results['overall_status'] = 'RED'
            elif moderate_drift_count > 0:
                drift_results['overall_status'] = 'YELLOW'
            else:
                drift_results['overall_status'] = 'GREEN'
            
            # Add summary statistics
            drift_results['summary'] = {
                'total_features_monitored': num_features,
                'features_with_significant_drift': significant_drift_count,
                'features_with_moderate_drift': moderate_drift_count,
                'features_stable': num_features - significant_drift_count - moderate_drift_count,
                'recommendation': self._get_drift_recommendation(drift_results['overall_status'])
            }
            
            logger.info(f"Drift detection completed. Status: {drift_results['overall_status']}, "
                       f"Overall PSI: {drift_results['overall_psi']:.4f}")
            
            return drift_results
            
        except Exception as e:
            logger.error(f"Error in drift detection: {e}")
            return {
                'overall_status': 'ERROR',
                'error': str(e),
                'analysis_timestamp': datetime.utcnow().isoformat()
            }
    
    def _get_drift_recommendation(self, status: str) -> str:
        """Get recommendation based on drift status"""
        recommendations = {
            'GREEN': 'No action required. Model performance is stable.',
            'YELLOW': 'Monitor closely. Consider retraining if performance degrades.',
            'RED': 'Immediate retraining recommended. Significant drift detected.',
            'ERROR': 'Unable to assess drift. Check data quality.'
        }
        return recommendations.get(status, 'Unknown status')
    
    def monitor_drift_from_db(self, baseline_days: int = 30) -> Dict[str, Any]:
        """Monitor drift using data from database"""
        try:
            from services.feature_engineering import FeatureEngineer
            
            # Get baseline period (training data)
            baseline_end = datetime.utcnow() - timedelta(days=self.lookback_days)
            baseline_start = baseline_end - timedelta(days=baseline_days)
            
            # Get current period (recent data)
            current_end = datetime.utcnow()
            current_start = current_end - timedelta(days=self.lookback_days)
            
            feature_engineer = FeatureEngineer()
            
            # Retrieve features from database
            baseline_features, _ = feature_engineer.get_features_from_db(
                start_date=baseline_start, end_date=baseline_end
            )
            
            current_features, _ = feature_engineer.get_features_from_db(
                start_date=current_start, end_date=current_end
            )
            
            if baseline_features.empty or current_features.empty:
                return {
                    'overall_status': 'ERROR',
                    'error': 'Insufficient data for drift detection',
                    'analysis_timestamp': datetime.utcnow().isoformat()
                }
            
            # Run drift detection
            drift_results = self.detect_drift(baseline_features, current_features)
            
            # Add period information
            drift_results['periods'] = {
                'baseline': {
                    'start': baseline_start.isoformat(),
                    'end': baseline_end.isoformat(),
                    'samples': len(baseline_features)
                },
                'current': {
                    'start': current_start.isoformat(),
                    'end': current_end.isoformat(),
                    'samples': len(current_features)
                }
            }
            
            return drift_results
            
        except Exception as e:
            logger.error(f"Error monitoring drift from database: {e}")
            return {
                'overall_status': 'ERROR',
                'error': str(e),
                'analysis_timestamp': datetime.utcnow().isoformat()
            }
    
    def should_trigger_retraining(self, drift_results: Dict[str, Any]) -> bool:
        """Determine if drift results should trigger retraining"""
        if drift_results.get('overall_status') == 'RED':
            logger.info("Significant drift detected - recommending immediate retraining")
            return True
        
        # Additional logic for triggering retraining
        significant_features = len([f for f in drift_results.get('drift_features', []) 
                                  if f['level'] == 'SIGNIFICANT'])
        
        if significant_features >= 3:  # If 3+ features have significant drift
            logger.info(f"Multiple features ({significant_features}) with significant drift - recommending retraining")
            return True
        
        return False
    
    def get_drift_history(self, days: int = 30) -> List[Dict[str, Any]]:
        """Get historical drift analysis (placeholder - would need to store results)"""
        # This would typically query stored drift analysis results
        # For now, return empty list as we're not storing drift history
        logger.info(f"Drift history requested for last {days} days")
        return []
    
    def analyze_feature_stability(self, features: pd.DataFrame, 
                                 window_days: int = 7) -> Dict[str, Any]:
        """Analyze stability of features over time"""
        try:
            stability_results = {}
            
            # Calculate rolling statistics for each monitored feature
            for feature in self.monitored_features:
                if feature not in features.columns:
                    continue
                
                feature_data = features[feature].dropna()
                
                if len(feature_data) < window_days * 24:  # Assuming hourly data
                    continue
                
                # Calculate rolling mean and std
                rolling_mean = feature_data.rolling(window=window_days * 24).mean()
                rolling_std = feature_data.rolling(window=window_days * 24).std()
                
                # Calculate coefficient of variation (CV)
                cv = rolling_std / rolling_mean.abs()
                
                stability_results[feature] = {
                    'mean_cv': float(cv.mean()) if not cv.empty else 0.0,
                    'max_cv': float(cv.max()) if not cv.empty else 0.0,
                    'stability_score': 1.0 / (1.0 + cv.mean()) if not cv.empty and cv.mean() > 0 else 1.0
                }
            
            return {
                'success': True,
                'feature_stability': stability_results,
                'analysis_timestamp': datetime.utcnow().isoformat()
            }
            
        except Exception as e:
            logger.error(f"Error analyzing feature stability: {e}")
            return {
                'success': False,
                'error': str(e),
                'analysis_timestamp': datetime.utcnow().isoformat()
            }