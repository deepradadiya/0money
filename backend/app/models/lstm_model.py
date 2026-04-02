"""
LSTM Model implementation for trading system
"""
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
import pandas as pd
from typing import Dict, Tuple, Optional
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score
import joblib
from pathlib import Path

from models.ml_model import BaseMLModel
from utils.config import settings
from utils.logger import setup_logger

logger = setup_logger(__name__)

class LSTMNetwork(nn.Module):
    """LSTM Neural Network for sequence prediction"""
    
    def __init__(self, input_size: int, hidden_size: int = 64, num_layers: int = 2, 
                 num_classes: int = 3, dropout: float = 0.2):
        super(LSTMNetwork, self).__init__()
        
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0,
            batch_first=True
        )
        
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_size, num_classes)
        self.softmax = nn.Softmax(dim=1)
        
    def forward(self, x):
        # Initialize hidden state
        h0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(x.device)
        c0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(x.device)
        
        # LSTM forward pass
        lstm_out, _ = self.lstm(x, (h0, c0))
        
        # Take the last output
        last_output = lstm_out[:, -1, :]
        
        # Apply dropout and fully connected layer
        output = self.dropout(last_output)
        output = self.fc(output)
        
        return output

class LSTMModel(BaseMLModel):
    """LSTM implementation for trading signals"""
    
    def __init__(self, model_id: str = None, sequence_length: int = 20, **kwargs):
        super().__init__(model_id)
        
        self.sequence_length = sequence_length
        self.scaler = StandardScaler()
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Model parameters
        self.model_params = {
            'hidden_size': 64,
            'num_layers': 2,
            'num_classes': 3,  # Buy, Sell, Hold
            'dropout': 0.2,
            'learning_rate': 0.001,
            'batch_size': 32,
            'epochs': 50,
            **kwargs
        }
        
        self.model = None
        logger.info(f"LSTM Model initialized. Device: {self.device}")
    
    def _prepare_sequences(self, X: pd.DataFrame, y: pd.Series = None) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Prepare sequential data for LSTM"""
        # Scale features
        if y is not None:  # Training mode
            X_scaled = self.scaler.fit_transform(X)
        else:  # Prediction mode
            X_scaled = self.scaler.transform(X)
        
        # Create sequences
        sequences = []
        targets = []
        
        for i in range(len(X_scaled) - self.sequence_length + 1):
            seq = X_scaled[i:i + self.sequence_length]
            sequences.append(seq)
            
            if y is not None:
                targets.append(y.iloc[i + self.sequence_length - 1])
        
        X_tensor = torch.FloatTensor(np.array(sequences))
        y_tensor = torch.LongTensor(targets) if y is not None else None
        
        return X_tensor, y_tensor
    
    def train(self, X: pd.DataFrame, y: pd.Series) -> Dict[str, float]:
        """Train LSTM model"""
        logger.info(f"Training LSTM model {self.model_id}")
        
        if len(X) < self.sequence_length:
            raise ValueError(f"Dataset too small. Need at least {self.sequence_length} samples")
        
        self.feature_columns = list(X.columns)
        
        # Prepare sequential data
        X_tensor, y_tensor = self._prepare_sequences(X, y)
        
        if len(X_tensor) == 0:
            raise ValueError("No sequences created from data")
        
        # Initialize model
        input_size = X_tensor.shape[2]
        self.model = LSTMNetwork(
            input_size=input_size,
            hidden_size=self.model_params['hidden_size'],
            num_layers=self.model_params['num_layers'],
            num_classes=self.model_params['num_classes'],
            dropout=self.model_params['dropout']
        ).to(self.device)
        
        # Create data loader
        dataset = TensorDataset(X_tensor, y_tensor)
        dataloader = DataLoader(
            dataset, 
            batch_size=self.model_params['batch_size'], 
            shuffle=True
        )
        
        # Loss and optimizer
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.Adam(self.model.parameters(), lr=self.model_params['learning_rate'])
        
        # Training loop
        self.model.train()
        for epoch in range(self.model_params['epochs']):
            total_loss = 0
            for batch_X, batch_y in dataloader:
                batch_X, batch_y = batch_X.to(self.device), batch_y.to(self.device)
                
                optimizer.zero_grad()
                outputs = self.model(batch_X)
                loss = criterion(outputs, batch_y)
                loss.backward()
                optimizer.step()
                
                total_loss += loss.item()
            
            if (epoch + 1) % 10 == 0:
                avg_loss = total_loss / len(dataloader)
                logger.info(f"Epoch [{epoch+1}/{self.model_params['epochs']}], Loss: {avg_loss:.4f}")
        
        # Evaluate on training data
        self.model.eval()
        with torch.no_grad():
            X_tensor = X_tensor.to(self.device)
            outputs = self.model(X_tensor)
            predictions = torch.argmax(outputs, dim=1).cpu().numpy()
            
            # Convert back to original labels if needed
            accuracy = accuracy_score(y_tensor.numpy(), predictions)
            
        self.training_metrics = {
            'accuracy': accuracy,
            'total_sequences': len(X_tensor),
            'sequence_length': self.sequence_length
        }
        
        logger.info(f"LSTM training completed. Accuracy: {accuracy:.4f}")
        return self.training_metrics
    
    def predict(self, X: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
        """Make predictions with confidence scores"""
        if self.model is None:
            raise ValueError("Model not trained or loaded")
        
        if len(X) < self.sequence_length:
            raise ValueError(f"Need at least {self.sequence_length} samples for prediction")
        
        # Ensure feature columns match
        if self.feature_columns:
            X = X[self.feature_columns]
        
        # Prepare sequences
        X_tensor, _ = self._prepare_sequences(X)
        
        if len(X_tensor) == 0:
            raise ValueError("No sequences created for prediction")
        
        self.model.eval()
        with torch.no_grad():
            X_tensor = X_tensor.to(self.device)
            outputs = self.model(X_tensor)
            probabilities = torch.softmax(outputs, dim=1)
            predictions = torch.argmax(outputs, dim=1)
            
            # Get confidence as max probability
            confidence = torch.max(probabilities, dim=1)[0]
            
            return predictions.cpu().numpy(), confidence.cpu().numpy()
    
    def save(self, filepath: str = None) -> str:
        """Save LSTM model to disk"""
        if filepath is None:
            filepath = Path(settings.MODEL_STORAGE_PATH) / f"{self.model_id}.pth"
        
        # Save model state
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'model_params': self.model_params,
            'scaler': self.scaler,
            'feature_columns': self.feature_columns,
            'sequence_length': self.sequence_length
        }, filepath)
        
        # Save metadata
        metadata = {
            'model_id': self.model_id,
            'model_type': self.__class__.__name__,
            'feature_columns': self.feature_columns,
            'training_metrics': self.training_metrics,
            'created_at': self.created_at.isoformat(),
            'sequence_length': self.sequence_length,
            'model_params': self.model_params
        }
        
        metadata_path = filepath.with_suffix('.json')
        import json
        with open(metadata_path, 'w') as f:
            json.dump(metadata, f, indent=2)
        
        logger.info(f"LSTM model saved: {filepath}")
        return str(filepath)
    
    def load(self, filepath: str):
        """Load LSTM model from disk"""
        # Load model checkpoint
        checkpoint = torch.load(filepath, map_location=self.device)
        
        self.model_params = checkpoint['model_params']
        self.scaler = checkpoint['scaler']
        self.feature_columns = checkpoint['feature_columns']
        self.sequence_length = checkpoint['sequence_length']
        
        # Recreate model
        input_size = len(self.feature_columns)
        self.model = LSTMNetwork(
            input_size=input_size,
            hidden_size=self.model_params['hidden_size'],
            num_layers=self.model_params['num_layers'],
            num_classes=self.model_params['num_classes'],
            dropout=self.model_params['dropout']
        ).to(self.device)
        
        self.model.load_state_dict(checkpoint['model_state_dict'])
        
        # Load metadata
        metadata_path = Path(filepath).with_suffix('.json')
        if metadata_path.exists():
            import json
            with open(metadata_path, 'r') as f:
                metadata = json.load(f)
            
            self.model_id = metadata['model_id']
            self.training_metrics = metadata['training_metrics']
            from datetime import datetime
            self.created_at = datetime.fromisoformat(metadata['created_at'])
        
        logger.info(f"LSTM model loaded: {filepath}")