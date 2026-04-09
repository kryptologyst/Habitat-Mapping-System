#!/usr/bin/env python3
"""Simple test script for habitat mapping system (minimal dependencies)."""

import sys
from pathlib import Path
import numpy as np
import pandas as pd

# Add src to path
sys.path.append(str(Path(__file__).parent.parent / "src"))

def test_basic_functionality():
    """Test basic functionality without heavy dependencies."""
    print("Testing Habitat Mapping System...")
    
    # Test 1: Basic data generation
    print("\n1. Testing data generation...")
    np.random.seed(42)
    
    n_samples = 100
    ndvi = np.random.normal(0.6, 0.2, n_samples)
    elevation = np.random.normal(300, 100, n_samples)
    soil_moisture = np.random.uniform(0, 1, n_samples)
    proximity_to_water = np.random.normal(1.5, 0.8, n_samples)
    surface_temp = np.random.normal(28, 3, n_samples)
    
    # Create feature matrix
    X = np.stack([ndvi, elevation, soil_moisture, proximity_to_water, surface_temp], axis=1)
    
    # Generate habitat labels using simple rules
    habitat_type = np.where(
        (ndvi > 0.7) & (soil_moisture > 0.5), 0,      # Forest
        np.where((ndvi < 0.4) & (elevation > 350), 1, # Grassland
        np.where((soil_moisture > 0.6) & (proximity_to_water < 1.0), 2, # Wetland
        np.where((ndvi < 0.3) & (surface_temp > 30), 3, # Desert
        4))))  # Urban (default)
    
    print(f"   Generated {len(X)} samples")
    print(f"   Features: {X.shape[1]}")
    print(f"   Habitat distribution: {np.bincount(habitat_type)}")
    
    # Test 2: Simple model training (sklearn only)
    print("\n2. Testing simple model...")
    try:
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.model_selection import train_test_split
        from sklearn.metrics import accuracy_score
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, habitat_type, test_size=0.2, random_state=42
        )
        
        # Train model
        model = RandomForestClassifier(n_estimators=10, random_state=42)
        model.fit(X_train, y_train)
        
        # Evaluate
        predictions = model.predict(X_test)
        accuracy = accuracy_score(y_test, predictions)
        
        print(f"   Model trained successfully")
        print(f"   Test accuracy: {accuracy:.4f}")
        
        # Test 3: Feature importance
        print("\n3. Testing feature importance...")
        feature_names = ['NDVI', 'Elevation', 'Soil Moisture', 'Proximity to Water', 'Surface Temp']
        importances = model.feature_importances_
        
        print("   Top features:")
        for i, (name, imp) in enumerate(zip(feature_names, importances)):
            print(f"     {name}: {imp:.4f}")
        
    except ImportError as e:
        print(f"   Skipping sklearn test: {e}")
    
    # Test 4: Configuration loading
    print("\n4. Testing configuration...")
    try:
        import yaml
        
        config_path = Path(__file__).parent.parent / "configs" / "data.yaml"
        if config_path.exists():
            with open(config_path, 'r') as f:
                config = yaml.safe_load(f)
            print(f"   Configuration loaded successfully")
            print(f"   Habitat classes: {len(config['data']['habitat_classes'])}")
        else:
            print(f"   Configuration file not found: {config_path}")
            
    except ImportError:
        print("   Skipping config test: yaml not available")
    
    print("\n" + "="*50)
    print("BASIC FUNCTIONALITY TEST COMPLETED")
    print("="*50)
    print("\nTo run the full system with all features:")
    print("1. Install dependencies: pip install -r requirements.txt")
    print("2. Run training: python3 scripts/train.py")
    print("3. Run demo: streamlit run demo/app.py")


if __name__ == "__main__":
    test_basic_functionality()
