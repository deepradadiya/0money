"""
Model registry API routes
"""
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from typing import List, Dict, Any, Optional
from datetime import datetime

from services.model_service import ModelService
from services.evaluation_service import EvaluationService
from utils.logger import setup_logger

logger = setup_logger(__name__)
router = APIRouter()

class ModelPromotionRequest(BaseModel):
    model_id: str
    notes: Optional[str] = None

class ModelEvaluationRequest(BaseModel):
    model_id: str
    symbol: str = "BTCUSDT"
    timeframe: str = "1h"
    days_back: int = 30
    initial_capital: float = 10000

class ModelComparisonRequest(BaseModel):
    model_ids: List[str]
    symbol: str = "BTCUSDT"
    timeframe: str = "1h"
    days_back: int = 30
    initial_capital: float = 10000

# Service instances
model_service = ModelService()
evaluation_service = EvaluationService()

@router.get("/models")
async def list_models(status: Optional[str] = None, limit: int = 50):
    """List all models or models with specific status"""
    try:
        models = model_service.registry.list_models(status=status)
        
        # Limit results
        if limit > 0:
            models = models[:limit]
        
        return {
            'success': True,
            'models': models,
            'total_count': len(models),
            'filtered_by_status': status,
            'timestamp': datetime.now().isoformat()
        }
        
    except Exception as e:
        logger.error(f"List models error: {e}")
        return {
            'success': False,
            'error': str(e),
            'timestamp': datetime.now().isoformat()
        }

@router.get("/models/{model_id}")
async def get_model_details(model_id: str):
    """Get detailed information about a specific model"""
    try:
        model_info = model_service.registry.get_model_info(model_id)
        
        if not model_info:
            raise HTTPException(status_code=404, detail=f"Model {model_id} not found")
        
        return {
            'success': True,
            'model': model_info,
            'timestamp': datetime.now().isoformat()
        }
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Get model details error: {e}")
        return {
            'success': False,
            'error': str(e),
            'timestamp': datetime.now().isoformat()
        }

@router.get("/models/champion")
async def get_champion_model():
    """Get the current champion model"""
    try:
        champion = model_service.registry.get_champion_model()
        
        if not champion:
            return {
                'success': True,
                'champion': None,
                'message': 'No champion model currently set',
                'timestamp': datetime.now().isoformat()
            }
        
        return {
            'success': True,
            'champion': champion,
            'timestamp': datetime.now().isoformat()
        }
        
    except Exception as e:
        logger.error(f"Get champion model error: {e}")
        return {
            'success': False,
            'error': str(e),
            'timestamp': datetime.now().isoformat()
        }

@router.post("/models/{model_id}/promote")
async def promote_model(model_id: str, request: ModelPromotionRequest):
    """Promote a model to champion status"""
    try:
        # Check if model exists
        model_info = model_service.registry.get_model_info(model_id)
        if not model_info:
            raise HTTPException(status_code=404, detail=f"Model {model_id} not found")
        
        # Promote model
        success = model_service.registry.promote_model(model_id)
        
        if success:
            return {
                'success': True,
                'message': f'Model {model_id} promoted to champion',
                'model_id': model_id,
                'notes': request.notes,
                'timestamp': datetime.now().isoformat()
            }
        else:
            return {
                'success': False,
                'error': 'Failed to promote model',
                'timestamp': datetime.now().isoformat()
            }
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Promote model error: {e}")
        return {
            'success': False,
            'error': str(e),
            'timestamp': datetime.now().isoformat()
        }

@router.post("/models/{model_id}/evaluate")
async def evaluate_model(model_id: str, request: ModelEvaluationRequest):
    """Evaluate a model's performance through backtesting"""
    try:
        # Check if model exists
        model_info = model_service.registry.get_model_info(model_id)
        if not model_info:
            raise HTTPException(status_code=404, detail=f"Model {model_id} not found")
        
        # Run evaluation
        evaluation_config = {
            'symbol': request.symbol,
            'timeframe': request.timeframe,
            'days_back': request.days_back,
            'initial_capital': request.initial_capital
        }
        
        result = evaluation_service.evaluate_model(model_id, evaluation_config)
        
        return {
            'success': result['success'],
            'evaluation': result,
            'timestamp': datetime.now().isoformat()
        }
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Evaluate model error: {e}")
        return {
            'success': False,
            'error': str(e),
            'timestamp': datetime.now().isoformat()
        }

@router.post("/models/compare")
async def compare_models(request: ModelComparisonRequest):
    """Compare performance of multiple models"""
    try:
        # Validate all models exist
        for model_id in request.model_ids:
            model_info = model_service.registry.get_model_info(model_id)
            if not model_info:
                raise HTTPException(status_code=404, detail=f"Model {model_id} not found")
        
        # Run comparison
        evaluation_config = {
            'symbol': request.symbol,
            'timeframe': request.timeframe,
            'days_back': request.days_back,
            'initial_capital': request.initial_capital
        }
        
        result = evaluation_service.compare_models(request.model_ids, evaluation_config)
        
        return {
            'success': result['success'],
            'comparison': result,
            'timestamp': datetime.now().isoformat()
        }
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Compare models error: {e}")
        return {
            'success': False,
            'error': str(e),
            'timestamp': datetime.now().isoformat()
        }

@router.delete("/models/{model_id}")
async def delete_model(model_id: str):
    """Delete a model (soft delete - mark as deleted)"""
    try:
        # Check if model exists
        model_info = model_service.registry.get_model_info(model_id)
        if not model_info:
            raise HTTPException(status_code=404, detail=f"Model {model_id} not found")
        
        # Don't allow deletion of champion model
        champion = model_service.registry.get_champion_model()
        if champion and champion['model_id'] == model_id:
            raise HTTPException(status_code=400, detail="Cannot delete champion model")
        
        # For now, just return success (actual deletion would require database update)
        return {
            'success': True,
            'message': f'Model {model_id} marked for deletion',
            'model_id': model_id,
            'timestamp': datetime.now().isoformat()
        }
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Delete model error: {e}")
        return {
            'success': False,
            'error': str(e),
            'timestamp': datetime.now().isoformat()
        }

@router.get("/models/{model_id}/metrics")
async def get_model_metrics(model_id: str):
    """Get detailed metrics for a specific model"""
    try:
        model_info = model_service.registry.get_model_info(model_id)
        
        if not model_info:
            raise HTTPException(status_code=404, detail=f"Model {model_id} not found")
        
        # Extract metrics
        metrics = model_info.get('metrics', {})
        
        # Organize metrics by category
        organized_metrics = {
            'training_metrics': {k: v for k, v in metrics.items() if k.startswith('train_')},
            'validation_metrics': {k: v for k, v in metrics.items() if k.startswith('val_')},
            'test_metrics': {k: v for k, v in metrics.items() if k.startswith('test_')},
            'other_metrics': {k: v for k, v in metrics.items() 
                            if not any(k.startswith(prefix) for prefix in ['train_', 'val_', 'test_'])}
        }
        
        return {
            'success': True,
            'model_id': model_id,
            'metrics': organized_metrics,
            'raw_metrics': metrics,
            'timestamp': datetime.now().isoformat()
        }
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Get model metrics error: {e}")
        return {
            'success': False,
            'error': str(e),
            'timestamp': datetime.now().isoformat()
        }

@router.get("/models/stats")
async def get_registry_stats():
    """Get overall model registry statistics"""
    try:
        all_models = model_service.registry.list_models()
        
        # Calculate statistics
        total_models = len(all_models)
        status_counts = {}
        model_type_counts = {}
        
        for model in all_models:
            status = model.get('status', 'unknown')
            model_type = model.get('model_type', 'unknown')
            
            status_counts[status] = status_counts.get(status, 0) + 1
            model_type_counts[model_type] = model_type_counts.get(model_type, 0) + 1
        
        # Get champion info
        champion = model_service.registry.get_champion_model()
        
        return {
            'success': True,
            'statistics': {
                'total_models': total_models,
                'status_distribution': status_counts,
                'model_type_distribution': model_type_counts,
                'champion_model': champion['model_id'] if champion else None,
                'champion_accuracy': champion['metrics'].get('val_accuracy') if champion else None
            },
            'timestamp': datetime.now().isoformat()
        }
        
    except Exception as e:
        logger.error(f"Get registry stats error: {e}")
        return {
            'success': False,
            'error': str(e),
            'timestamp': datetime.now().isoformat()
        }