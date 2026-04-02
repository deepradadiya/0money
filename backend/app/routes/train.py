"""
Training API routes
"""
from fastapi import APIRouter, HTTPException, BackgroundTasks
from pydantic import BaseModel
from typing import Dict, Any, Optional, List
from datetime import datetime

from services.training_pipeline import TrainingPipeline
from utils.logger import setup_logger

logger = setup_logger(__name__)
router = APIRouter()

class TrainingRequest(BaseModel):
    model_type: str = "randomforest"
    symbol: str = "BTCUSDT"
    timeframe: str = "1h"
    days_back: Optional[int] = None
    model_params: Optional[Dict[str, Any]] = None

class TrainingResponse(BaseModel):
    success: bool
    model_id: Optional[str] = None
    metrics: Optional[Dict[str, float]] = None
    data_info: Optional[Dict[str, int]] = None
    error: Optional[str] = None
    training_time: Optional[str] = None

class ComparisonTrainingRequest(BaseModel):
    models_config: Dict[str, Dict[str, Any]]
    symbol: str = "BTCUSDT"
    timeframe: str = "1h"
    days_back: Optional[int] = None

class ComparisonTrainingResponse(BaseModel):
    success: bool
    results: Optional[Dict[str, Any]] = None
    data_info: Optional[Dict[str, int]] = None
    error: Optional[str] = None
    training_time: Optional[str] = None

# Global training pipeline instance
training_pipeline = TrainingPipeline()

@router.post("/train", response_model=TrainingResponse)
async def train_model(request: TrainingRequest, background_tasks: BackgroundTasks):
    """Train a new model"""
    try:
        logger.info(f"Training request for {request.model_type} model")
        
        start_time = datetime.now()
        
        # Prepare model parameters
        model_params = request.model_params or {}
        
        # Run training pipeline
        result = training_pipeline.run_training_pipeline(
            model_type=request.model_type,
            symbol=request.symbol,
            timeframe=request.timeframe,
            days_back=request.days_back,
            **model_params
        )
        
        end_time = datetime.now()
        training_duration = str(end_time - start_time)
        
        if result['success']:
            return TrainingResponse(
                success=True,
                model_id=result['model_id'],
                metrics=result['metrics'],
                data_info=result['data_info'],
                training_time=training_duration
            )
        else:
            return TrainingResponse(
                success=False,
                error=result['error'],
                training_time=training_duration
            )
            
    except Exception as e:
        logger.error(f"Training error: {e}")
        return TrainingResponse(
            success=False,
            error=str(e),
            training_time=str(datetime.now())
        )

@router.post("/train/comparison", response_model=ComparisonTrainingResponse)
async def train_comparison(request: ComparisonTrainingRequest, background_tasks: BackgroundTasks):
    """Train and compare multiple models"""
    try:
        logger.info(f"Comparison training request for {len(request.models_config)} models")
        
        start_time = datetime.now()
        
        # Run comparison training
        result = training_pipeline.run_comparison_training(
            models_config=request.models_config,
            symbol=request.symbol,
            timeframe=request.timeframe,
            days_back=request.days_back
        )
        
        end_time = datetime.now()
        training_duration = str(end_time - start_time)
        
        if result['success']:
            return ComparisonTrainingResponse(
                success=True,
                results=result['results'],
                data_info=result['data_info'],
                training_time=training_duration
            )
        else:
            return ComparisonTrainingResponse(
                success=False,
                error=result['error'],
                training_time=training_duration
            )
            
    except Exception as e:
        logger.error(f"Comparison training error: {e}")
        return ComparisonTrainingResponse(
            success=False,
            error=str(e),
            training_time=str(datetime.now())
        )

@router.post("/train/quick")
async def quick_train():
    """Quick training with default parameters for testing"""
    try:
        logger.info("Quick training request")
        
        # Default configuration for quick testing
        models_config = {
            'rf_quick': {
                'type': 'randomforest',
                'n_estimators': 50,
                'max_depth': 5
            }
        }
        
        result = training_pipeline.run_comparison_training(
            models_config=models_config,
            symbol="BTCUSDT",
            timeframe="1h",
            days_back=7  # Only 7 days for quick training
        )
        
        return {
            'success': result['success'],
            'message': 'Quick training completed',
            'results': result.get('results', {}),
            'timestamp': datetime.now().isoformat()
        }
        
    except Exception as e:
        logger.error(f"Quick training error: {e}")
        return {
            'success': False,
            'error': str(e),
            'timestamp': datetime.now().isoformat()
        }

@router.get("/train/status")
async def get_training_status():
    """Get training service status"""
    try:
        # Check if training pipeline is available
        data_available = len(training_pipeline.data_service.get_latest_data()) > 0
        
        return {
            'success': True,
            'service_status': 'active',
            'data_available': data_available,
            'supported_models': ['randomforest', 'lstm'],
            'timestamp': datetime.now().isoformat()
        }
        
    except Exception as e:
        logger.error(f"Training status error: {e}")
        return {
            'success': False,
            'error': str(e),
            'timestamp': datetime.now().isoformat()
        }

@router.get("/train/templates")
async def get_training_templates():
    """Get predefined training templates"""
    templates = {
        'quick_rf': {
            'description': 'Quick Random Forest for testing',
            'model_type': 'randomforest',
            'model_params': {
                'n_estimators': 50,
                'max_depth': 5,
                'min_samples_split': 10
            },
            'days_back': 7
        },
        'production_rf': {
            'description': 'Production Random Forest',
            'model_type': 'randomforest',
            'model_params': {
                'n_estimators': 200,
                'max_depth': 15,
                'min_samples_split': 5,
                'min_samples_leaf': 2
            },
            'days_back': 30
        },
        'lstm_basic': {
            'description': 'Basic LSTM model',
            'model_type': 'lstm',
            'model_params': {
                'hidden_size': 64,
                'num_layers': 2,
                'epochs': 30,
                'sequence_length': 20
            },
            'days_back': 30
        },
        'lstm_advanced': {
            'description': 'Advanced LSTM model',
            'model_type': 'lstm',
            'model_params': {
                'hidden_size': 128,
                'num_layers': 3,
                'epochs': 50,
                'sequence_length': 30,
                'dropout': 0.3
            },
            'days_back': 60
        }
    }
    
    return {
        'success': True,
        'templates': templates,
        'timestamp': datetime.now().isoformat()
    }

@router.post("/train/template/{template_name}")
async def train_from_template(template_name: str, symbol: str = "BTCUSDT", timeframe: str = "1h"):
    """Train model using a predefined template"""
    try:
        # Get templates
        templates_response = await get_training_templates()
        templates = templates_response['templates']
        
        if template_name not in templates:
            raise HTTPException(status_code=404, detail=f"Template '{template_name}' not found")
        
        template = templates[template_name]
        
        # Create training request
        request = TrainingRequest(
            model_type=template['model_type'],
            symbol=symbol,
            timeframe=timeframe,
            days_back=template['days_back'],
            model_params=template['model_params']
        )
        
        # Run training
        result = training_pipeline.run_training_pipeline(
            model_type=request.model_type,
            symbol=request.symbol,
            timeframe=request.timeframe,
            days_back=request.days_back,
            **request.model_params
        )
        
        return {
            'success': result['success'],
            'template_used': template_name,
            'model_id': result.get('model_id'),
            'metrics': result.get('metrics'),
            'error': result.get('error'),
            'timestamp': datetime.now().isoformat()
        }
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Template training error: {e}")
        return {
            'success': False,
            'error': str(e),
            'timestamp': datetime.now().isoformat()
        }