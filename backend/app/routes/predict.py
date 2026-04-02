"""
Prediction API routes
"""
from fastapi import APIRouter, HTTPException, Depends
from pydantic import BaseModel
from typing import List, Optional, Dict, Any
import pandas as pd
import numpy as np
from datetime import datetime

from services.data_service import DataService
from services.feature_engineering import FeatureEngineer
from services.model_service import ModelService
from utils.logger import setup_logger

logger = setup_logger(__name__)
router = APIRouter()

class PredictionRequest(BaseModel):
    symbol: str = "BTCUSDT"
    timeframe: str = "1h"
    model_id: Optional[str] = None
    data_points: Optional[int] = 100

class PredictionResponse(BaseModel):
    success: bool
    prediction: Optional[int] = None
    confidence: Optional[float] = None
    signal: Optional[str] = None
    model_id: Optional[str] = None
    timestamp: str
    error: Optional[str] = None

class BatchPredictionRequest(BaseModel):
    symbol: str = "BTCUSDT"
    timeframe: str = "1h"
    model_id: Optional[str] = None
    start_date: Optional[str] = None
    end_date: Optional[str] = None
    limit: Optional[int] = 1000

class BatchPredictionResponse(BaseModel):
    success: bool
    predictions: Optional[List[Dict[str, Any]]] = None
    model_id: Optional[str] = None
    total_predictions: Optional[int] = None
    error: Optional[str] = None

# Dependency to get services
def get_services():
    return {
        'data_service': DataService(),
        'feature_engineer': FeatureEngineer(),
        'model_service': ModelService()
    }

@router.post("/predict", response_model=PredictionResponse)
async def predict(request: PredictionRequest, services: dict = Depends(get_services)):
    """Make a single prediction using the latest market data"""
    try:
        logger.info(f"Prediction request for {request.symbol}")
        
        data_service = services['data_service']
        feature_engineer = services['feature_engineer']
        model_service = services['model_service']
        
        # Get latest market data
        df = data_service.get_latest_data(
            symbol=request.symbol,
            timeframe=request.timeframe,
            count=request.data_points
        )
        
        if df.empty:
            raise HTTPException(status_code=404, detail="No market data available")
        
        # Create features
        df_features = feature_engineer.create_features(df)
        feature_columns = feature_engineer.get_feature_names()
        
        if not feature_columns:
            raise HTTPException(status_code=500, detail="No features available")
        
        # Get the latest feature vector
        X = df_features[feature_columns].dropna()
        
        if X.empty:
            raise HTTPException(status_code=500, detail="No valid feature data")
        
        # Take only the last row for prediction
        X_latest = X.tail(1)
        
        # Make prediction
        predictions, confidence = model_service.predict(X_latest, request.model_id)
        
        if len(predictions) == 0:
            raise HTTPException(status_code=500, detail="Prediction failed")
        
        # Convert prediction to signal
        prediction = int(predictions[0])
        conf = float(confidence[0])
        
        signal_map = {-1: "SELL", 0: "HOLD", 1: "BUY"}
        signal = signal_map.get(prediction, "HOLD")
        
        # Get model info
        if request.model_id:
            model_id = request.model_id
        else:
            champion = model_service.registry.get_champion_model()
            model_id = champion['model_id'] if champion else "unknown"
        
        return PredictionResponse(
            success=True,
            prediction=prediction,
            confidence=conf,
            signal=signal,
            model_id=model_id,
            timestamp=datetime.now().isoformat()
        )
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Prediction error: {e}")
        return PredictionResponse(
            success=False,
            error=str(e),
            timestamp=datetime.now().isoformat()
        )

@router.post("/predict/batch", response_model=BatchPredictionResponse)
async def predict_batch(request: BatchPredictionRequest, services: dict = Depends(get_services)):
    """Make batch predictions on historical data"""
    try:
        logger.info(f"Batch prediction request for {request.symbol}")
        
        data_service = services['data_service']
        feature_engineer = services['feature_engineer']
        model_service = services['model_service']
        
        # Parse dates if provided
        start_date = None
        end_date = None
        
        if request.start_date:
            start_date = datetime.fromisoformat(request.start_date.replace('Z', '+00:00'))
        if request.end_date:
            end_date = datetime.fromisoformat(request.end_date.replace('Z', '+00:00'))
        
        # Get market data
        df = data_service.get_data(
            symbol=request.symbol,
            timeframe=request.timeframe,
            start_date=start_date,
            end_date=end_date,
            limit=request.limit
        )
        
        if df.empty:
            raise HTTPException(status_code=404, detail="No market data available")
        
        # Create features
        df_features = feature_engineer.create_features(df)
        feature_columns = feature_engineer.get_feature_names()
        
        if not feature_columns:
            raise HTTPException(status_code=500, detail="No features available")
        
        X = df_features[feature_columns].dropna()
        
        if X.empty:
            raise HTTPException(status_code=500, detail="No valid feature data")
        
        # Make predictions
        predictions, confidence = model_service.predict(X, request.model_id)
        
        if len(predictions) == 0:
            raise HTTPException(status_code=500, detail="Batch prediction failed")
        
        # Format results
        signal_map = {-1: "SELL", 0: "HOLD", 1: "BUY"}
        
        results = []
        for i, (idx, row) in enumerate(X.iterrows()):
            if i < len(predictions):
                pred = int(predictions[i])
                conf = float(confidence[i])
                
                results.append({
                    'timestamp': idx.isoformat(),
                    'prediction': pred,
                    'confidence': conf,
                    'signal': signal_map.get(pred, "HOLD"),
                    'price': float(df_features.loc[idx, 'close']) if idx in df_features.index else None
                })
        
        # Get model info
        if request.model_id:
            model_id = request.model_id
        else:
            champion = model_service.registry.get_champion_model()
            model_id = champion['model_id'] if champion else "unknown"
        
        return BatchPredictionResponse(
            success=True,
            predictions=results,
            model_id=model_id,
            total_predictions=len(results)
        )
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Batch prediction error: {e}")
        return BatchPredictionResponse(
            success=False,
            error=str(e)
        )

@router.get("/predict/status")
async def get_prediction_status(services: dict = Depends(get_services)):
    """Get prediction service status"""
    try:
        model_service = services['model_service']
        
        # Get champion model info
        champion = model_service.registry.get_champion_model()
        
        # Get available models count
        all_models = model_service.registry.list_models()
        
        return {
            'success': True,
            'champion_model': champion,
            'total_models': len(all_models),
            'service_status': 'active',
            'timestamp': datetime.now().isoformat()
        }
        
    except Exception as e:
        logger.error(f"Status check error: {e}")
        return {
            'success': False,
            'error': str(e),
            'timestamp': datetime.now().isoformat()
        }