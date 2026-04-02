# ML Trading System with Controlled Continuous Learning

A production-grade machine learning trading system that learns from historical and new market data, predicts market direction (Buy/Sell/Hold), and continuously improves using a safe retraining pipeline.

## 🎯 Key Features

- **Controlled Continuous Learning**: Safe retraining pipeline with model validation
- **Champion/Challenger System**: Performance-based model promotion
- **Multiple ML Models**: Random Forest (baseline) and LSTM (advanced)
- **Feature Engineering**: Technical indicators (RSI, MACD, EMA, ATR, Bollinger Bands)
- **Model Registry**: Version control and performance tracking
- **Backtesting Engine**: Historical performance evaluation
- **Drift Detection**: Automatic detection of market regime changes
- **RESTful API**: Complete FastAPI backend with comprehensive endpoints

## 🏗️ Architecture

```
backend/
├── app/
│   ├── main.py                 # FastAPI application
│   ├── routes/                 # API endpoints
│   │   ├── predict.py         # Prediction endpoints
│   │   ├── train.py           # Training endpoints
│   │   ├── retrain.py         # Retraining endpoints
│   │   └── model_registry.py  # Model management
│   ├── services/              # Business logic
│   │   ├── data_service.py    # Data management
│   │   ├── feature_engineering.py
│   │   ├── model_service.py   # Model operations
│   │   ├── training_pipeline.py
│   │   ├── evaluation_service.py
│   │   └── retraining_scheduler.py
│   ├── models/                # ML model implementations
│   │   ├── ml_model.py        # Base model class
│   │   └── lstm_model.py      # LSTM implementation
│   └── utils/                 # Configuration and utilities
├── storage/                   # Model artifacts and data
└── example_data/             # Sample datasets
```

## 🚀 Quick Start

### 1. Installation

```bash
# Clone the repository
git clone <repository-url>
cd ml-trading-system

# Install dependencies
cd backend
pip install -r requirements.txt

# Note: TA-Lib requires additional setup
# On Ubuntu/Debian:
sudo apt-get install libta-lib-dev
# On macOS:
brew install ta-lib
# On Windows: Download from https://www.lfd.uci.edu/~gohlke/pythonlibs/#ta-lib
```

### 2. Start the API Server

```bash
cd backend/app
python main.py
```

The API will be available at `http://localhost:8000`

### 3. API Documentation

Visit `http://localhost:8000/docs` for interactive API documentation.

## 📊 Usage Examples

### Training a Model

```bash
# Quick training with default parameters
curl -X POST "http://localhost:8000/api/v1/train/quick"

# Custom Random Forest training
curl -X POST "http://localhost:8000/api/v1/train" \
  -H "Content-Type: application/json" \
  -d '{
    "model_type": "randomforest",
    "symbol": "BTCUSDT",
    "timeframe": "1h",
    "days_back": 30,
    "model_params": {
      "n_estimators": 100,
      "max_depth": 10
    }
  }'

# LSTM training
curl -X POST "http://localhost:8000/api/v1/train" \
  -H "Content-Type: application/json" \
  -d '{
    "model_type": "lstm",
    "symbol": "BTCUSDT",
    "model_params": {
      "hidden_size": 64,
      "num_layers": 2,
      "epochs": 30
    }
  }'
```

### Making Predictions

```bash
# Single prediction
curl -X POST "http://localhost:8000/api/v1/predict" \
  -H "Content-Type: application/json" \
  -d '{
    "symbol": "BTCUSDT",
    "timeframe": "1h"
  }'

# Batch predictions
curl -X POST "http://localhost:8000/api/v1/predict/batch" \
  -H "Content-Type: application/json" \
  -d '{
    "symbol": "BTCUSDT",
    "timeframe": "1h",
    "limit": 100
  }'
```

### Model Management

```bash
# List all models
curl "http://localhost:8000/api/v1/models"

# Get champion model
curl "http://localhost:8000/api/v1/models/champion"

# Evaluate a model
curl -X POST "http://localhost:8000/api/v1/models/{model_id}/evaluate" \
  -H "Content-Type: application/json" \
  -d '{
    "symbol": "BTCUSDT",
    "days_back": 30,
    "initial_capital": 10000
  }'

# Compare models
curl -X POST "http://localhost:8000/api/v1/models/compare" \
  -H "Content-Type: application/json" \
  -d '{
    "model_ids": ["model1", "model2"],
    "symbol": "BTCUSDT",
    "days_back": 30
  }'
```

### Retraining

```bash
# Manual retraining
curl -X POST "http://localhost:8000/api/v1/retrain" \
  -H "Content-Type: application/json" \
  -d '{
    "symbol": "BTCUSDT",
    "timeframe": "1h"
  }'

# Check retraining status
curl "http://localhost:8000/api/v1/retrain/status"

# Configure scheduler
curl -X POST "http://localhost:8000/api/v1/retrain/schedule" \
  -H "Content-Type: application/json" \
  -d '{
    "frequency_hours": 24,
    "enabled": true
  }'

# Check for data drift
curl "http://localhost:8000/api/v1/retrain/drift?symbol=BTCUSDT&window_days=7"
```

## 🔧 Configuration

Key configuration options in `backend/app/utils/config.py`:

```python
# Retraining Settings
RETRAINING_FREQUENCY_HOURS = 24
ROLLING_WINDOW_DAYS = 30
MIN_SAMPLES_FOR_TRAINING = 1000

# Model Performance Thresholds
MIN_ACCURACY = 0.55
MIN_SHARPE_RATIO = 0.5
CONFIDENCE_THRESHOLD = 0.6

# Feature Engineering
RSI_PERIOD = 14
MACD_FAST = 12
MACD_SLOW = 26
EMA_PERIODS = [5, 10, 20, 50]

# Target Design
FUTURE_RETURN_WINDOW = 5
PRICE_CHANGE_THRESHOLD = 0.001  # 0.1%
```

## 🧠 Model Details

### Random Forest (Baseline)
- **Purpose**: Reliable baseline model with good interpretability
- **Features**: Technical indicators, price ratios, volume features
- **Advantages**: Fast training, feature importance, robust to overfitting

### LSTM (Advanced)
- **Purpose**: Capture temporal patterns in market data
- **Architecture**: Multi-layer LSTM with dropout
- **Features**: Sequential data with configurable lookback window
- **Advantages**: Temporal modeling, pattern recognition

### Feature Engineering
- **Technical Indicators**: RSI, MACD, EMA, ATR, Bollinger Bands
- **Price Features**: Returns, volatility, price ratios
- **Volume Features**: Volume ratios, price-volume trend
- **Market Regime**: Trend strength, support/resistance levels

## 🛡️ Safety Features

### Performance Gating
- Models must meet minimum accuracy and Sharpe ratio thresholds
- Champion model only replaced if challenger performs better
- Comprehensive backtesting before promotion

### Controlled Retraining
- Rolling window training (default: 30 days)
- Scheduled retraining (default: 24 hours)
- Data drift detection triggers retraining when needed
- Model versioning and rollback capability

### Risk Management
- Confidence thresholds for predictions
- Position sizing limits
- Maximum drawdown monitoring
- Comprehensive logging and monitoring

## 📈 Performance Metrics

The system tracks comprehensive metrics:

- **Accuracy Metrics**: Precision, recall, F1-score
- **Trading Metrics**: Total return, Sharpe ratio, win rate
- **Risk Metrics**: Maximum drawdown, volatility
- **Operational Metrics**: Prediction confidence, model stability

## 🔄 Continuous Learning Pipeline

1. **Data Collection**: Automatic market data updates
2. **Drift Detection**: Monitor for regime changes
3. **Retraining Trigger**: Scheduled or drift-based
4. **Model Training**: Multiple models with cross-validation
5. **Performance Evaluation**: Backtesting and metrics calculation
6. **Model Promotion**: Champion/challenger comparison
7. **Deployment**: Automatic model switching if better performance

## 🚨 Important Notes

- **Not Financial Advice**: This system is for educational and research purposes
- **Risk Warning**: Trading involves significant financial risk
- **Backtesting Limitations**: Past performance doesn't guarantee future results
- **Market Conditions**: Models may perform differently in various market regimes

## 🛠️ Development

### Adding New Models
1. Inherit from `BaseMLModel` in `models/ml_model.py`
2. Implement required methods: `train()`, `predict()`, `save()`, `load()`
3. Register in `ModelService.create_model()`

### Adding New Features
1. Add feature calculation in `FeatureEngineer.create_features()`
2. Update feature selection logic if needed
3. Test with existing models

### Extending API
1. Add new routes in appropriate route files
2. Update request/response models
3. Add comprehensive error handling

## 📝 License

This project is for educational purposes. Please ensure compliance with financial regulations in your jurisdiction.

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Add tests for new functionality
4. Submit a pull request

## 📞 Support

For questions and support, please open an issue in the repository.