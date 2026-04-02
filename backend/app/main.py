"""
FastAPI main application for ML Trading System
"""
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
import uvicorn
from contextlib import asynccontextmanager

from routes import predict, train, retrain, model_registry
from services.retraining_scheduler import RetrainingScheduler
from utils.config import settings
from utils.logger import setup_logger

logger = setup_logger(__name__)

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan management"""
    logger.info("Starting ML Trading System")
    
    # Initialize retraining scheduler
    scheduler = RetrainingScheduler()
    scheduler.start()
    
    yield
    
    # Cleanup
    scheduler.stop()
    logger.info("ML Trading System shutdown complete")

app = FastAPI(
    title="ML Trading System",
    description="Production-grade ML system with controlled continuous learning",
    version="1.0.0",
    lifespan=lifespan
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include routers
app.include_router(predict.router, prefix="/api/v1")
app.include_router(train.router, prefix="/api/v1")
app.include_router(retrain.router, prefix="/api/v1")
app.include_router(model_registry.router, prefix="/api/v1")

@app.get("/")
async def root():
    return {"message": "ML Trading System API", "version": "1.0.0"}

@app.get("/health")
async def health_check():
    return {"status": "healthy"}

if __name__ == "__main__":
    uvicorn.run(
        "main:app",
        host=settings.HOST,
        port=settings.PORT,
        reload=settings.DEBUG
    )