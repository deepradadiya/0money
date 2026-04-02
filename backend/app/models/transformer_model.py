"""
Transformer model implementation for BTC/USDT trading
"""
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
import pandas as pd
from typing import Dict, Tuple, Optional, Any
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, f1_score, classification_report
import joblib
from pathlib import Path
import json
import math

from utils.config import settings
from utils.logger import setup_logger

logger = setup_logger(__name__)

class PositionalEncoding(nn.Module):
    """Positional encoding for transformer"""
    
    def __init__(self, d_model: int, max_len: int = 5000):
        super().__init__()
        
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * 
                           (-math.log(10000.0) / d_model))
        
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0).transpose(0, 1)
        
        self.register_buffer('pe', pe)
    
    def forward(self, x):
        return x + self.pe[:x.size(0), :]

class TransformerNetwork(nn.Module):
    """Transformer Neural Network for sequence prediction"""
    
    def __init__(self, input_size: int, d_model: int = 64, nhead: int = 4,
                 num_layers: int = 2, dim_feedforward: int = 128,
                 dropout: float = 0.1, num_classes: int = 3):
        super(TransformerNetwork, self).__init__()
        
        self.d_model = d_model
        self.input_projection = nn.Linear(input_size, d_model)
        self.pos_encoder = PositionalEncoding(d_model)
        
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=False  # seq_len, batch, features
        )
        
        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layer, 
            num_layers=num_layers
        )
        
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(d_model, num_classes)
        
        # Initialize weights
        self._init_weights()
    
    def _init_weights(self):
        """Initialize model weights"""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)
    
    def forward(self, x, src_key_padding_mask=None):
        # x shape: (batch_size, seq_len, input_size)
        
        # Project input to d_model dimensions
        x = self.input_projection(x)  # (batch_size, seq_len, d_model)
        x = x * math.sqrt(self.d_model)  # Scale
        
        # Transpose for transformer (seq_len, batch_size, d_model)
        x = x.transpose(0, 1)
        
        # Add positional encoding
        x = self.pos_encoder(x)
        
        # Apply transformer encoder
        transformer_output = self.transformer_encoder(
            x, src_key_padding_mask=src_key_padding_mask
        )
        
        # Global average pooling over sequence dimension
        # transformer_output shape: (seq_len, batch_size, d_model)
        pooled = transformer_output.mean(dim=0)  # (batch_size, d_model)
        
        # Apply dropout and classify
        pooled = self.dropout(pooled)
        output = self.classifier(pooled)  # (batch_size, num_classes)
        
        return output

class TransformerModel:
    """Transformer implementation for BTC/USDT trading signals"""
    
    def __init__(self, model_id: str = None, **kwargs):
        self.model_id = model_id or f"transformer_{pd.Timestamp.now().strftime('%Y%m%d_%H%M%S')}"
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Model parameters from config
        self.model_params = {
            'd_model': settings.TRANSFORMER_D_MODEL,
            'nhead': settings.TRANSFORMER_NHEAD,
            'num_layers': settings.TRANSFORMER_NUM_LAYERS,
            'dim_feedforward': settings.TRANSFORMER_DIM_FEEDFORWARD,
            'dropout': settings.TRANSFORMER_DROPOUT,
            'sequence_length': settings.TRANSFORMER_SEQUENCE_LENGTH,
            'batch_size': settings.TRANSFORMER_BATCH_SIZE,
            'max_epochs': settings.TRANSFORMER_MAX_EPOCHS,
            'learning_rate': settings.TRANSFORMER_LEARNING_RATE,
            'weight_decay': settings.TRANSFORMER_WEIGHT_DECAY,
            'num_classes': 3,  # BUY, SELL, HOLD
            **kwargs
        }
        
        self.scaler = StandardScaler()
        self.model = None
        self.feature_columns = None
        self.training_metrics = {}
        self.created_at = pd.Timestamp.now()
        
        logger.info(f"Transformer Model initialized. Device: {self.device}")
    
    def _prepare_sequences(self, X: pd.DataFrame, y: pd.Series = None) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Prepare sequential data for Transformer"""
        # Scale features
        if y is not None:  # Training mode
            X_scaled = self.scaler.fit_transform(X)
        else:  # Prediction mode
            X_scaled = self.scaler.transform(X)
        
        # Create sequences
        sequences = []
        targets = []
        seq_len = self.model_params['sequence_length']
        
        for i in range(len(X_scaled) - seq_len + 1):
            seq = X_scaled[i:i + seq_len]
            sequences.append(seq)
            
            if y is not None:
                # Target for the last timestep in the sequence
                targets.append(y.iloc[i + seq_len - 1])
        
        if not sequences:
            raise ValueError(f"No sequences created. Need at least {seq_len} samples")
        
        X_tensor = torch.FloatTensor(np.array(sequences))
        y_tensor = torch.LongTensor(targets) if y is not None else None
        
        # Convert target labels: -1 -> 0, 0 -> 1, 1 -> 2 for CrossEntropyLoss
        if y_tensor is not None:
            y_tensor = y_tensor + 1  # Shift from [-1,0,1] to [0,1,2]
        
        return X_tensor, y_tensor
    
    def train(self, X: pd.DataFrame, y: pd.Series) -> Dict[str, float]:
        """Train Transformer model"""
        logger.info(f"Training Transformer model {self.model_id}")
        
        if len(X) < self.model_params['sequence_length']:
            raise ValueError(f"Dataset too small. Need at least {self.model_params['sequence_length']} samples")
        
        self.feature_columns = list(X.columns)
        
        # Prepare sequential data
        X_tensor, y_tensor = self._prepare_sequences(X, y)
        
        if len(X_tensor) == 0:
            raise ValueError("No sequences created from data")
        
        # Split into train/validation
        val_size = int(0.2 * len(X_tensor))
        train_size = len(X_tensor) - val_size
        
        X_train = X_tensor[:train_size]
        y_train = y_tensor[:train_size]
        X_val = X_tensor[train_size:]
        y_val = y_tensor[train_size:]
        
        # Initialize model
        input_size = X_tensor.shape[2]
        self.model = TransformerNetwork(
            input_size=input_size,
            d_model=self.model_params['d_model'],
            nhead=self.model_params['nhead'],
            num_layers=self.model_params['num_layers'],
            dim_feedforward=self.model_params['dim_feedforward'],
            dropout=self.model_params['dropout'],
            num_classes=self.model_params['num_classes']
        ).to(self.device)
        
        # Create data loaders
        train_dataset = TensorDataset(X_train, y_train)
        val_dataset = TensorDataset(X_val, y_val)
        
        train_loader = DataLoader(
            train_dataset, 
            batch_size=self.model_params['batch_size'], 
            shuffle=True
        )
        val_loader = DataLoader(
            val_dataset,
            batch_size=self.model_params['batch_size'],
            shuffle=False
        )
        
        # Loss and optimizer with class weights
        class_counts = torch.bincount(y_train)
        class_weights = 1.0 / class_counts.float()
        class_weights = class_weights / class_weights.sum() * len(class_weights)
        
        criterion = nn.CrossEntropyLoss(weight=class_weights.to(self.device))
        optimizer = optim.AdamW(
            self.model.parameters(),
            lr=self.model_params['learning_rate'],
            weight_decay=self.model_params['weight_decay']
        )
        
        # Learning rate scheduler
        scheduler = optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=self.model_params['max_epochs']
        )
        
        # Training loop with early stopping
        best_val_loss = float('inf')
        patience = 10
        patience_counter = 0
        
        train_losses = []
        val_losses = []
        
        for epoch in range(self.model_params['max_epochs']):
            # Training phase
            self.model.train()
            train_loss = 0.0
            
            for batch_X, batch_y in train_loader:
                batch_X, batch_y = batch_X.to(self.device), batch_y.to(self.device)
                
                optimizer.zero_grad()
                outputs = self.model(batch_X)
                loss = criterion(outputs, batch_y)
                loss.backward()
                
                # Gradient clipping
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                
                optimizer.step()
                train_loss += loss.item()
            
            # Validation phase
            self.model.eval()
            val_loss = 0.0
            val_correct = 0
            val_total = 0
            
            with torch.no_grad():
                for batch_X, batch_y in val_loader:
                    batch_X, batch_y = batch_X.to(self.device), batch_y.to(self.device)
                    
                    outputs = self.model(batch_X)
                    loss = criterion(outputs, batch_y)
                    val_loss += loss.item()
                    
                    _, predicted = torch.max(outputs.data, 1)
                    val_total += batch_y.size(0)
                    val_correct += (predicted == batch_y).sum().item()
            
            # Calculate average losses
            avg_train_loss = train_loss / len(train_loader)
            avg_val_loss = val_loss / len(val_loader)
            val_accuracy = val_correct / val_total
            
            train_losses.append(avg_train_loss)
            val_losses.append(avg_val_loss)
            
            # Learning rate scheduling
            scheduler.step()
            
            # Early stopping
            if avg_val_loss < best_val_loss:
                best_val_loss = avg_val_loss
                patience_counter = 0
                # Save best model state
                best_model_state = self.model.state_dict().copy()
            else:
                patience_counter += 1
            
            if (epoch + 1) % 10 == 0:
                logger.info(f"Epoch [{epoch+1}/{self.model_params['max_epochs']}], "
                          f"Train Loss: {avg_train_loss:.4f}, "
                          f"Val Loss: {avg_val_loss:.4f}, "
                          f"Val Acc: {val_accuracy:.4f}")
            
            if patience_counter >= patience:
                logger.info(f"Early stopping at epoch {epoch+1}")
                break
        
        # Load best model state
        self.model.load_state_dict(best_model_state)
        
        # Final evaluation
        self.model.eval()
        with torch.no_grad():
            X_val = X_val.to(self.device)
            outputs = self.model(X_val)
            predictions = torch.argmax(outputs, dim=1).cpu().numpy()
            
            # Convert back to original labels: [0,1,2] -> [-1,0,1]
            predictions = predictions - 1
            y_val_original = y_val.cpu().numpy() - 1
            
            accuracy = accuracy_score(y_val_original, predictions)
            f1 = f1_score(y_val_original, predictions, average='weighted')
        
        self.training_metrics = {
            'accuracy': accuracy,
            'f1_score': f1,
            'val_loss': best_val_loss,
            'total_epochs': epoch + 1,
            'total_sequences': len(X_tensor),
            'sequence_length': self.model_params['sequence_length']
        }
        
        logger.info(f"Transformer training completed. Accuracy: {accuracy:.4f}, F1: {f1:.4f}")
        return self.training_metrics
    
    def predict(self, X: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
        """Make predictions with confidence scores"""
        if self.model is None:
            raise ValueError("Model not trained or loaded")
        
        if len(X) < self.model_params['sequence_length']:
            raise ValueError(f"Need at least {self.model_params['sequence_length']} samples for prediction")
        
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
            
            # Convert back to original labels: [0,1,2] -> [-1,0,1]
            predictions = predictions.cpu().numpy() - 1
            confidence = confidence.cpu().numpy()
            
            return predictions, confidence
    
    def evaluate(self, X: pd.DataFrame, y: pd.Series) -> Dict[str, float]:
        """Evaluate model performance"""
        predictions, probabilities = self.predict(X)
        
        # Align predictions with targets (account for sequence length)
        seq_len = self.model_params['sequence_length']
        y_aligned = y.iloc[seq_len-1:seq_len-1+len(predictions)]
        
        if len(y_aligned) != len(predictions):
            # Truncate predictions to match targets
            min_len = min(len(y_aligned), len(predictions))
            predictions = predictions[:min_len]
            y_aligned = y_aligned.iloc[:min_len]
        
        metrics = {
            'accuracy': accuracy_score(y_aligned, predictions),
            'f1_score': f1_score(y_aligned, predictions, average='weighted', zero_division=0),
        }
        
        # Calculate per-class metrics
        try:
            report = classification_report(y_aligned, predictions, output_dict=True, zero_division=0)
            metrics.update({
                'precision_macro': report['macro avg']['precision'],
                'recall_macro': report['macro avg']['recall'],
            })
        except:
            metrics.update({
                'precision_macro': 0.0,
                'recall_macro': 0.0,
            })
        
        return metrics
    
    def save(self, filepath: str = None) -> str:
        """Save Transformer model to disk"""
        if filepath is None:
            filepath = Path(settings.MODEL_STORAGE_PATH) / f"{self.model_id}.pth"
        
        # Save model state
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'model_params': self.model_params,
            'scaler': self.scaler,
            'feature_columns': self.feature_columns,
        }, filepath)
        
        # Save metadata
        metadata = {
            'model_id': self.model_id,
            'model_type': self.__class__.__name__,
            'feature_columns': self.feature_columns,
            'training_metrics': self.training_metrics,
            'created_at': self.created_at.isoformat(),
            'model_params': self.model_params
        }
        
        metadata_path = filepath.with_suffix('.json')
        with open(metadata_path, 'w') as f:
            json.dump(metadata, f, indent=2, default=str)
        
        logger.info(f"Transformer model saved: {filepath}")
        return str(filepath)
    
    def load(self, filepath: str):
        """Load Transformer model from disk"""
        # Load model checkpoint
        checkpoint = torch.load(filepath, map_location=self.device)
        
        self.model_params = checkpoint['model_params']
        self.scaler = checkpoint['scaler']
        self.feature_columns = checkpoint['feature_columns']
        
        # Recreate model
        input_size = len(self.feature_columns)
        self.model = TransformerNetwork(
            input_size=input_size,
            d_model=self.model_params['d_model'],
            nhead=self.model_params['nhead'],
            num_layers=self.model_params['num_layers'],
            dim_feedforward=self.model_params['dim_feedforward'],
            dropout=self.model_params['dropout'],
            num_classes=self.model_params['num_classes']
        ).to(self.device)
        
        self.model.load_state_dict(checkpoint['model_state_dict'])
        
        # Load metadata
        metadata_path = Path(filepath).with_suffix('.json')
        if metadata_path.exists():
            with open(metadata_path, 'r') as f:
                metadata = json.load(f)
            
            self.model_id = metadata['model_id']
            self.training_metrics = metadata['training_metrics']
            self.created_at = pd.Timestamp(metadata['created_at'])
        
        logger.info(f"Transformer model loaded: {filepath}")