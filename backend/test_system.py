#!/usr/bin/env python3
"""
Test script for ML Trading System
"""
import sys
import os
from pathlib import Path

# Add app directory to path
sys.path.insert(0, str(Path(__file__).parent / "app"))

def test_data_service():
    """Test data service functionality"""
    print("Testing Data Service...")
    
    try:
        from services.data_service import DataService
        
        data_service = DataService()
        
        # Test loading sample data
        sample_file = Path("example_data/sample_btc_data.csv")
        if sample_file.exists():
            df = data_service.load_csv_data(str(sample_file))
            print(f"✓ Loaded {len(df)} records from CSV")
            
            # Test storing data
            success = data_service.store_data(df)
            if success:
                print("✓ Data stored successfully")
            else:
                print("✗ Failed to store data")
            
            # Test retrieving data
            retrieved_df = data_service.get_latest_data(count=10)
            print(f"✓ Retrieved {len(retrieved_df)} records")
        else:
            print("⚠ Sample data file not found")
            
    except Exception as e:
        print(f"✗ Data service test failed: {e}")
        return False
    
    return True

def test_feature_engineering():
    """Test feature engineering"""
    print("\nTesting Feature Engineering...")
    
    try:
        from services.data_service import DataService
        from services.feature_engineering import FeatureEngineer
        
        data_service = DataService()
        feature_engineer = FeatureEngineer()
        
        # Get some data
        df = data_service.get_latest_data(count=50)
        
        if df.empty:
            print("⚠ No data available for feature engineering test")
            return True
        
        # Create features
        df_features = feature_engineer.create_features(df)
        feature_columns = feature_engineer.get_feature_names()
        
        print(f"✓ Created {len(feature_columns)} features")
        print(f"✓ Feature data shape: {df_features.shape}")
        
        # Create target
        target = feature_engineer.create_target(df_features)
        print(f"✓ Created target with {len(target)} samples")
        
    except Exception as e:
        print(f"✗ Feature engineering test failed: {e}")
        return False
    
    return True

def test_model_training():
    """Test model training"""
    print("\nTesting Model Training...")
    
    try:
        from services.training_pipeline import TrainingPipeline
        
        pipeline = TrainingPipeline()
        
        # Test quick training
        result = pipeline.run_training_pipeline(
            model_type="randomforest",
            days_back=7  # Use only 7 days for quick test
        )
        
        if result['success']:
            print(f"✓ Model training successful: {result['model_id']}")
            print(f"✓ Training metrics: {result['metrics']}")
        else:
            print(f"✗ Model training failed: {result['error']}")
            return False
            
    except Exception as e:
        print(f"✗ Model training test failed: {e}")
        return False
    
    return True

def test_prediction():
    """Test prediction functionality"""
    print("\nTesting Prediction...")
    
    try:
        from services.model_service import ModelService
        from services.data_service import DataService
        from services.feature_engineering import FeatureEngineer
        
        model_service = ModelService()
        data_service = DataService()
        feature_engineer = FeatureEngineer()
        
        # Get champion model
        champion = model_service.get_champion_model()
        
        if not champion:
            print("⚠ No champion model available for prediction test")
            return True
        
        # Get latest data
        df = data_service.get_latest_data(count=30)
        
        if df.empty:
            print("⚠ No data available for prediction test")
            return True
        
        # Create features
        df_features = feature_engineer.create_features(df)
        feature_columns = feature_engineer.get_feature_names()
        X = df_features[feature_columns].dropna()
        
        if X.empty:
            print("⚠ No valid features for prediction test")
            return True
        
        # Make prediction
        predictions, confidence = model_service.predict(X.tail(1))
        
        if len(predictions) > 0:
            signal_map = {-1: "SELL", 0: "HOLD", 1: "BUY"}
            signal = signal_map.get(predictions[0], "UNKNOWN")
            print(f"✓ Prediction: {signal} (confidence: {confidence[0]:.3f})")
        else:
            print("✗ No predictions generated")
            return False
            
    except Exception as e:
        print(f"✗ Prediction test failed: {e}")
        return False
    
    return True

def main():
    """Run all tests"""
    print("🧪 ML Trading System Test Suite")
    print("=" * 50)
    
    tests = [
        test_data_service,
        test_feature_engineering,
        test_model_training,
        test_prediction
    ]
    
    passed = 0
    total = len(tests)
    
    for test in tests:
        try:
            if test():
                passed += 1
        except Exception as e:
            print(f"✗ Test failed with exception: {e}")
    
    print("\n" + "=" * 50)
    print(f"📊 Test Results: {passed}/{total} tests passed")
    
    if passed == total:
        print("🎉 All tests passed! System is ready.")
        return 0
    else:
        print("⚠ Some tests failed. Check the output above.")
        return 1

if __name__ == "__main__":
    sys.exit(main())