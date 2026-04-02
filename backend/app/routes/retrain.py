"""
Retraining API routes
"""
from fastapi import APIRouter, HTTPException, BackgroundTasks
from pydantic import BaseModel
from typing import Dict, Any, Optional
from datetime import datetime

from services.retraining_scheduler import RetrainingScheduler, DriftDetector
from utils.logger import setup_logger

logger = setup_logger(__name__)
router = APIRouter()

class RetrainingRequest(BaseModel):
    symbol: str = "BTCUSDT"
    timeframe: str = "1h"
    model_configs: Optional[Dict[str, Dict[str, Any]]] = None
    force: bool = False

class RetrainingResponse(BaseModel):
    success: bool
    model_id: Optional[str] = None
    metrics: Optional[Dict[str, float]] = None
    all_results: Optional[Dict[str, Any]] = None
    error: Optional[str] = None
    timestamp: str

class SchedulerConfigRequest(BaseModel):
    frequency_hours: int
    enabled: bool = True

# Global scheduler instance
retraining_scheduler = RetrainingScheduler()
drift_detector = DriftDetector()

@router.post("/retrain", response_model=RetrainingResponse)
async def trigger_retraining(request: RetrainingRequest, background_tasks: BackgroundTasks):
    """Trigger manual retraining"""
    try:
        logger.info(f"Manual retraining triggered for {request.symbol}")
        
        # Run retraining
        result = retraining_scheduler.run_retraining(
            symbol=request.symbol,
            timeframe=request.timeframe,
            model_configs=request.model_configs
        )
        
        return RetrainingResponse(
            success=result['success'],
            model_id=result.get('model_id'),
            metrics=result.get('metrics'),
            all_results=result.get('all_results'),
            error=result.get('error'),
            timestamp=datetime.now().isoformat()
        )
        
    except Exception as e:
        logger.error(f"Manual retraining error: {e}")
        return RetrainingResponse(
            success=False,
            error=str(e),
            timestamp=datetime.now().isoformat()
        )

@router.post("/retrain/force")
async def force_retraining(request: RetrainingRequest):
    """Force immediate retraining (bypasses normal checks)"""
    try:
        logger.info("Force retraining triggered")
        
        result = retraining_scheduler.force_retrain(
            symbol=request.symbol,
            timeframe=request.timeframe,
            model_configs=request.model_configs
        )
        
        return {
            'success': result['success'],
            'message': 'Force retraining completed',
            'model_id': result.get('model_id'),
            'metrics': result.get('metrics'),
            'error': result.get('error'),
            'timestamp': datetime.now().isoformat()
        }
        
    except Exception as e:
        logger.error(f"Force retraining error: {e}")
        return {
            'success': False,
            'error': str(e),
            'timestamp': datetime.now().isoformat()
        }

@router.get("/retrain/status")
async def get_retraining_status():
    """Get retraining scheduler status"""
    try:
        status = retraining_scheduler.get_status()
        
        return {
            'success': True,
            'scheduler_status': status,
            'timestamp': datetime.now().isoformat()
        }
        
    except Exception as e:
        logger.error(f"Retraining status error: {e}")
        return {
            'success': False,
            'error': str(e),
            'timestamp': datetime.now().isoformat()
        }

@router.post("/retrain/schedule")
async def configure_scheduler(request: SchedulerConfigRequest):
    """Configure retraining scheduler"""
    try:
        if request.enabled:
            # Update frequency
            retraining_scheduler.update_schedule(request.frequency_hours)
            
            # Start if not running
            if not retraining_scheduler.is_running:
                retraining_scheduler.start()
            
            message = f"Scheduler configured: {request.frequency_hours}h frequency"
        else:
            # Stop scheduler
            retraining_scheduler.stop()
            message = "Scheduler disabled"
        
        return {
            'success': True,
            'message': message,
            'config': {
                'frequency_hours': request.frequency_hours,
                'enabled': request.enabled
            },
            'timestamp': datetime.now().isoformat()
        }
        
    except Exception as e:
        logger.error(f"Scheduler configuration error: {e}")
        return {
            'success': False,
            'error': str(e),
            'timestamp': datetime.now().isoformat()
        }

@router.get("/retrain/drift")
async def check_data_drift(symbol: str = "BTCUSDT", timeframe: str = "1h", window_days: int = 7):
    """Check for data drift in market conditions"""
    try:
        logger.info(f"Checking data drift for {symbol}")
        
        drift_result = drift_detector.detect_drift(
            symbol=symbol,
            timeframe=timeframe,
            window_days=window_days
        )
        
        return {
            'success': True,
            'drift_analysis': drift_result,
            'timestamp': datetime.now().isoformat()
        }
        
    except Exception as e:
        logger.error(f"Drift detection error: {e}")
        return {
            'success': False,
            'error': str(e),
            'timestamp': datetime.now().isoformat()
        }

@router.post("/retrain/drift-trigger")
async def drift_based_retraining(symbol: str = "BTCUSDT", timeframe: str = "1h", 
                                threshold: float = 0.5):
    """Trigger retraining if significant drift is detected"""
    try:
        logger.info("Checking drift for potential retraining")
        
        # Check for drift
        drift_result = drift_detector.detect_drift(symbol=symbol, timeframe=timeframe)
        
        if not drift_result.get('drift_detected'):
            return {
                'success': True,
                'action': 'no_retraining_needed',
                'message': 'No significant drift detected',
                'drift_analysis': drift_result,
                'timestamp': datetime.now().isoformat()
            }
        
        # Drift detected, trigger retraining
        logger.info("Drift detected, triggering retraining")
        
        retrain_result = retraining_scheduler.run_retraining(
            symbol=symbol,
            timeframe=timeframe
        )
        
        return {
            'success': True,
            'action': 'retraining_triggered',
            'message': 'Drift detected, retraining completed',
            'drift_analysis': drift_result,
            'retraining_result': retrain_result,
            'timestamp': datetime.now().isoformat()
        }
        
    except Exception as e:
        logger.error(f"Drift-based retraining error: {e}")
        return {
            'success': False,
            'error': str(e),
            'timestamp': datetime.now().isoformat()
        }

@router.get("/retrain/history")
async def get_retraining_history(limit: int = 10):
    """Get history of retraining runs"""
    try:
        # This would typically query a database for retraining history
        # For now, return a placeholder response
        
        return {
            'success': True,
            'message': 'Retraining history endpoint',
            'note': 'History tracking would be implemented with database queries',
            'limit': limit,
            'timestamp': datetime.now().isoformat()
        }
        
    except Exception as e:
        logger.error(f"Retraining history error: {e}")
        return {
            'success': False,
            'error': str(e),
            'timestamp': datetime.now().isoformat()
        }

@router.delete("/retrain/stop")
async def stop_scheduler():
    """Stop the retraining scheduler"""
    try:
        retraining_scheduler.stop()
        
        return {
            'success': True,
            'message': 'Retraining scheduler stopped',
            'timestamp': datetime.now().isoformat()
        }
        
    except Exception as e:
        logger.error(f"Stop scheduler error: {e}")
        return {
            'success': False,
            'error': str(e),
            'timestamp': datetime.now().isoformat()
        }

@router.post("/retrain/start")
async def start_scheduler():
    """Start the retraining scheduler"""
    try:
        if not retraining_scheduler.is_running:
            retraining_scheduler.start()
            message = 'Retraining scheduler started'
        else:
            message = 'Retraining scheduler already running'
        
        return {
            'success': True,
            'message': message,
            'timestamp': datetime.now().isoformat()
        }
        
    except Exception as e:
        logger.error(f"Start scheduler error: {e}")
        return {
            'success': False,
            'error': str(e),
            'timestamp': datetime.now().isoformat()
        }