#!/usr/bin/env python3
"""Main training script for habitat mapping system."""

import sys
from pathlib import Path
import argparse
import yaml
import numpy as np
import pandas as pd
import geopandas as gpd
from typing import Optional

# Add src to path
sys.path.append(str(Path(__file__).parent / "src"))

from src.data.generator import HabitatDataGenerator
from src.features.engineer import FeatureEngineer
from src.models.trainer import HabitatModelTrainer
from src.eval.metrics import HabitatEvaluator


def set_random_seeds(seed: int = 42):
    """Set random seeds for reproducibility."""
    np.random.seed(seed)
    import torch
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)


def load_config(config_path: str) -> dict:
    """Load configuration from YAML file."""
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)


def main():
    """Main training pipeline."""
    parser = argparse.ArgumentParser(description="Train habitat mapping models")
    parser.add_argument("--config", type=str, default="configs/data.yaml", 
                       help="Path to data configuration file")
    parser.add_argument("--model-config", type=str, default="configs/model.yaml",
                       help="Path to model configuration file")
    parser.add_argument("--n-samples", type=int, default=None,
                       help="Number of samples to generate (overrides config)")
    parser.add_argument("--output-dir", type=str, default="outputs",
                       help="Output directory for results")
    parser.add_argument("--seed", type=int, default=42,
                       help="Random seed for reproducibility")
    parser.add_argument("--skip-training", action="store_true",
                       help="Skip model training, only generate data")
    
    args = parser.parse_args()
    
    # Set random seeds
    set_random_seeds(args.seed)
    
    # Load configurations
    data_config = load_config(args.config)
    model_config = load_config(args.model_config)
    
    print("="*60)
    print("HABITAT MAPPING SYSTEM - TRAINING PIPELINE")
    print("="*60)
    
    # Create output directory
    output_path = Path(args.output_dir)
    output_path.mkdir(exist_ok=True)
    
    # Step 1: Generate data
    print("\n1. Generating habitat mapping data...")
    generator = HabitatDataGenerator(args.config)
    
    n_samples = args.n_samples or data_config['data']['n_samples']
    dataset = generator.generate_dataset(n_samples)
    
    print(f"   Generated {len(dataset)} samples")
    print(f"   Habitat distribution:")
    habitat_counts = dataset['habitat_type'].value_counts().sort_index()
    habitat_names = list(data_config['data']['habitat_classes'].values())
    for i, count in enumerate(habitat_counts):
        print(f"     {habitat_names[i]}: {count} ({count/len(dataset):.1%})")
    
    # Save dataset
    dataset_path = output_path / "habitat_dataset.geojson"
    dataset.to_file(dataset_path, driver="GeoJSON")
    print(f"   Dataset saved to {dataset_path}")
    
    if args.skip_training:
        print("\nSkipping model training as requested.")
        return
    
    # Step 2: Feature engineering
    print("\n2. Engineering features...")
    engineer = FeatureEngineer(random_seed=args.seed)
    features_df = engineer.prepare_features(dataset)
    
    print(f"   Original features: {len(dataset.columns) - 3}")  # Exclude geometry, lon, lat
    print(f"   Engineered features: {len(features_df.columns) - 1}")  # Exclude habitat_type
    
    # Split data
    X_train, X_val, X_test, y_train, y_val, y_test = engineer.split_data(features_df)
    print(f"   Train: {len(X_train)}, Val: {len(X_val)}, Test: {len(X_test)}")
    
    # Scale features
    X_train_scaled = engineer.fit_transform(X_train)
    X_val_scaled = engineer.transform(X_val)
    X_test_scaled = engineer.transform(X_test)
    
    # Step 3: Train models
    print("\n3. Training models...")
    trainer = HabitatModelTrainer(args.model_config)
    models = trainer.train_all_models(X_train_scaled, y_train, X_val_scaled, y_val)
    
    # Step 4: Evaluate models
    print("\n4. Evaluating models...")
    test_results = trainer.evaluate_models(X_test_scaled, y_test)
    
    # Step 5: Generate evaluation report
    print("\n5. Generating evaluation report...")
    evaluator = HabitatEvaluator(data_config['data']['habitat_classes'])
    
    # Print leaderboard
    evaluator.print_leaderboard(test_results)
    
    # Generate plots
    assets_path = output_path / "assets"
    assets_path.mkdir(exist_ok=True)
    
    for model_name, results in test_results.items():
        predictions = results['predictions']
        
        # Confusion matrix
        evaluator.create_confusion_matrix_plot(
            y_test.values, predictions,
            title=f"Confusion Matrix - {model_name.title()}",
            save_path=str(assets_path / f"confusion_matrix_{model_name}.png")
        )
        
        # Classification report
        evaluator.create_classification_report_plot(
            y_test.values, predictions,
            title=f"Classification Report - {model_name.title()}",
            save_path=str(assets_path / f"classification_report_{model_name}.png")
        )
    
    # Model comparison
    evaluator.create_model_comparison_plot(
        test_results,
        save_path=str(assets_path / "model_comparison.png")
    )
    
    # Feature importance for best model
    best_model = max(test_results.keys(), key=lambda x: test_results[x]['accuracy'])
    if 'feature_importance' in trainer.results.get(best_model, {}):
        evaluator.create_feature_importance_plot(
            trainer.results[best_model]['feature_importance'],
            title=f"Feature Importance - {best_model.title()}",
            save_path=str(assets_path / "feature_importance.png")
        )
    
    # Step 6: Save models and results
    print("\n6. Saving models and results...")
    models_path = output_path / "models"
    trainer.save_models(str(models_path))
    
    # Save evaluation results
    import joblib
    joblib.dump(test_results, output_path / "test_results.joblib")
    
    # Save feature engineer
    joblib.dump(engineer, output_path / "feature_engineer.joblib")
    
    print(f"\nAll results saved to {output_path}")
    print("\n" + "="*60)
    print("TRAINING COMPLETED SUCCESSFULLY!")
    print("="*60)


if __name__ == "__main__":
    main()
