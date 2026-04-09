"""Unit tests for habitat mapping system."""

import pytest
import numpy as np
import pandas as pd
import geopandas as gpd
from pathlib import Path
import sys

# Add src to path
sys.path.append(str(Path(__file__).parent.parent / "src"))

from src.data.generator import HabitatDataGenerator
from src.features.engineer import FeatureEngineer
from src.models.trainer import HabitatModelTrainer
from src.eval.metrics import HabitatEvaluator


class TestHabitatDataGenerator:
    """Test data generation functionality."""
    
    def test_generator_initialization(self):
        """Test generator initialization."""
        generator = HabitatDataGenerator()
        assert generator.random_seed == 42
        assert 'data' in generator.config
    
    def test_feature_generation(self):
        """Test feature generation."""
        generator = HabitatDataGenerator()
        features = generator.generate_features(100)
        
        assert len(features) == 100
        assert 'ndvi' in features.columns
        assert 'elevation' in features.columns
        assert 'soil_moisture' in features.columns
        assert 'proximity_to_water' in features.columns
        assert 'surface_temp' in features.columns
    
    def test_habitat_label_generation(self):
        """Test habitat label generation."""
        generator = HabitatDataGenerator()
        features = generator.generate_features(100)
        labels = generator.generate_habitat_labels(features)
        
        assert len(labels) == 100
        assert all(label in range(5) for label in labels)  # 5 habitat types
        assert len(set(labels)) > 1  # Multiple habitat types present
    
    def test_dataset_generation(self):
        """Test complete dataset generation."""
        generator = HabitatDataGenerator()
        dataset = generator.generate_dataset(50)
        
        assert len(dataset) == 50
        assert isinstance(dataset, gpd.GeoDataFrame)
        assert 'habitat_type' in dataset.columns
        assert 'geometry' in dataset.columns


class TestFeatureEngineer:
    """Test feature engineering functionality."""
    
    def test_engineer_initialization(self):
        """Test engineer initialization."""
        engineer = FeatureEngineer()
        assert engineer.random_seed == 42
        assert not engineer.is_fitted
    
    def test_spatial_features(self):
        """Test spatial feature creation."""
        # Create sample GeoDataFrame
        generator = HabitatDataGenerator()
        dataset = generator.generate_dataset(50)
        
        engineer = FeatureEngineer()
        result = engineer.create_spatial_features(dataset)
        
        assert 'abs_latitude' in result.columns
        assert 'abs_longitude' in result.columns
        assert 'climate_zone' in result.columns
        assert 'climate_zone_encoded' in result.columns
    
    def test_derived_features(self):
        """Test derived feature creation."""
        generator = HabitatDataGenerator()
        features = generator.generate_features(50)
        
        engineer = FeatureEngineer()
        result = engineer.create_derived_features(features)
        
        assert 'vegetation_health' in result.columns
        assert 'temp_elevation_ratio' in result.columns
        assert 'water_stress' in result.columns
        assert 'aridity_index' in result.columns
    
    def test_interaction_features(self):
        """Test interaction feature creation."""
        generator = HabitatDataGenerator()
        features = generator.generate_features(50)
        
        engineer = FeatureEngineer()
        result = engineer.create_interaction_features(features)
        
        assert 'ndvi_elevation' in result.columns
        assert 'soil_temp_interaction' in result.columns
        assert 'water_elevation' in result.columns
        assert 'ndvi_squared' in result.columns
    
    def test_feature_preparation(self):
        """Test complete feature preparation."""
        generator = HabitatDataGenerator()
        dataset = generator.generate_dataset(50)
        
        engineer = FeatureEngineer()
        features_df = engineer.prepare_features(dataset)
        
        assert len(features_df) == 50
        assert 'habitat_type' in features_df.columns
        assert len(engineer.feature_names) > 5  # Should have many engineered features
    
    def test_data_splitting(self):
        """Test data splitting functionality."""
        generator = HabitatDataGenerator()
        dataset = generator.generate_dataset(100)
        
        engineer = FeatureEngineer()
        features_df = engineer.prepare_features(dataset)
        
        splits = engineer.split_data(features_df)
        X_train, X_val, X_test, y_train, y_val, y_test = splits
        
        assert len(X_train) + len(X_val) + len(X_test) == 100
        assert len(y_train) + len(y_val) + len(y_test) == 100
        assert len(X_train) > len(X_val)  # Train should be largest
    
    def test_scaling(self):
        """Test feature scaling."""
        generator = HabitatDataGenerator()
        dataset = generator.generate_dataset(100)
        
        engineer = FeatureEngineer()
        features_df = engineer.prepare_features(dataset)
        X_train, X_val, X_test, y_train, y_val, y_test = engineer.split_data(features_df)
        
        # Fit and transform
        X_train_scaled = engineer.fit_transform(X_train)
        X_val_scaled = engineer.transform(X_val)
        
        assert engineer.is_fitted
        assert X_train_scaled.shape == X_train.shape
        assert X_val_scaled.shape == X_val.shape
        
        # Check scaling worked (mean should be close to 0, std close to 1)
        assert abs(X_train_scaled.mean().mean()) < 0.1
        assert abs(X_train_scaled.std().mean() - 1.0) < 0.1


class TestHabitatModelTrainer:
    """Test model training functionality."""
    
    def test_trainer_initialization(self):
        """Test trainer initialization."""
        trainer = HabitatModelTrainer()
        assert 'model' in trainer.config
        assert trainer.device is not None
    
    def test_device_detection(self):
        """Test device detection."""
        trainer = HabitatModelTrainer()
        device = trainer._get_device()
        
        # Should be a valid PyTorch device
        assert hasattr(device, 'type')
        assert device.type in ['cpu', 'cuda', 'mps']
    
    def test_random_forest_training(self):
        """Test Random Forest training."""
        # Generate small dataset for testing
        generator = HabitatDataGenerator()
        dataset = generator.generate_dataset(100)
        
        engineer = FeatureEngineer()
        features_df = engineer.prepare_features(dataset)
        X_train, X_val, X_test, y_train, y_val, y_test = engineer.split_data(features_df)
        
        X_train_scaled = engineer.fit_transform(X_train)
        X_val_scaled = engineer.transform(X_val)
        
        trainer = HabitatModelTrainer()
        model = trainer.train_random_forest(X_train_scaled, y_train, X_val_scaled, y_val)
        
        assert model is not None
        assert 'random_forest' in trainer.models
        assert 'random_forest' in trainer.results
    
    def test_xgboost_training(self):
        """Test XGBoost training."""
        # Generate small dataset for testing
        generator = HabitatDataGenerator()
        dataset = generator.generate_dataset(100)
        
        engineer = FeatureEngineer()
        features_df = engineer.prepare_features(dataset)
        X_train, X_val, X_test, y_train, y_val, y_test = engineer.split_data(features_df)
        
        X_train_scaled = engineer.fit_transform(X_train)
        X_val_scaled = engineer.transform(X_val)
        
        trainer = HabitatModelTrainer()
        model = trainer.train_xgboost(X_train_scaled, y_train, X_val_scaled, y_val)
        
        assert model is not None
        assert 'xgboost' in trainer.models
        assert 'xgboost' in trainer.results


class TestHabitatEvaluator:
    """Test evaluation functionality."""
    
    def test_evaluator_initialization(self):
        """Test evaluator initialization."""
        habitat_classes = {0: 'Forest', 1: 'Grassland', 2: 'Wetland', 3: 'Desert', 4: 'Urban'}
        evaluator = HabitatEvaluator(habitat_classes)
        
        assert evaluator.habitat_classes == habitat_classes
        assert evaluator.class_names == ['Forest', 'Grassland', 'Wetland', 'Desert', 'Urban']
    
    def test_metrics_calculation(self):
        """Test metrics calculation."""
        habitat_classes = {0: 'Forest', 1: 'Grassland', 2: 'Wetland', 3: 'Desert', 4: 'Urban'}
        evaluator = HabitatEvaluator(habitat_classes)
        
        y_true = np.array([0, 1, 2, 0, 1])
        y_pred = np.array([0, 1, 2, 1, 1])  # One wrong prediction
        
        metrics = evaluator.calculate_metrics(y_true, y_pred)
        
        assert 'accuracy' in metrics
        assert 'precision_macro' in metrics
        assert 'recall_macro' in metrics
        assert 'f1_macro' in metrics
        assert metrics['accuracy'] == 0.8  # 4/5 correct


if __name__ == "__main__":
    pytest.main([__file__])
