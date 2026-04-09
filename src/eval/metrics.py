"""Evaluation metrics and visualization for habitat mapping system."""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    classification_report, confusion_matrix, roc_auc_score,
    roc_curve, precision_recall_curve
)
from typing import Dict, List, Tuple, Optional, Any
import geopandas as gpd
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')


class HabitatEvaluator:
    """Comprehensive evaluation for habitat mapping models."""
    
    def __init__(self, habitat_classes: Dict[int, str]):
        """Initialize evaluator.
        
        Args:
            habitat_classes: Dictionary mapping class indices to names
        """
        self.habitat_classes = habitat_classes
        self.class_names = list(habitat_classes.values())
        
    def calculate_metrics(self, y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
        """Calculate comprehensive evaluation metrics.
        
        Args:
            y_true: True labels
            y_pred: Predicted labels
            
        Returns:
            Dictionary of metrics
        """
        metrics = {
            'accuracy': accuracy_score(y_true, y_pred),
            'precision_macro': precision_score(y_true, y_pred, average='macro'),
            'precision_weighted': precision_score(y_true, y_pred, average='weighted'),
            'recall_macro': recall_score(y_true, y_pred, average='macro'),
            'recall_weighted': recall_score(y_true, y_pred, average='weighted'),
            'f1_macro': f1_score(y_true, y_pred, average='macro'),
            'f1_weighted': f1_score(y_true, y_pred, average='weighted')
        }
        
        return metrics
    
    def create_confusion_matrix_plot(
        self, 
        y_true: np.ndarray, 
        y_pred: np.ndarray,
        title: str = "Confusion Matrix",
        save_path: Optional[str] = None
    ) -> plt.Figure:
        """Create confusion matrix visualization.
        
        Args:
            y_true: True labels
            y_pred: Predicted labels
            title: Plot title
            save_path: Path to save the plot
            
        Returns:
            Matplotlib figure
        """
        cm = confusion_matrix(y_true, y_pred)
        
        fig, ax = plt.subplots(figsize=(10, 8))
        sns.heatmap(
            cm, 
            annot=True, 
            fmt='d', 
            cmap='Blues',
            xticklabels=self.class_names,
            yticklabels=self.class_names,
            ax=ax
        )
        
        ax.set_title(title, fontsize=16, fontweight='bold')
        ax.set_xlabel('Predicted Habitat Type', fontsize=12)
        ax.set_ylabel('True Habitat Type', fontsize=12)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        return fig
    
    def create_classification_report_plot(
        self, 
        y_true: np.ndarray, 
        y_pred: np.ndarray,
        title: str = "Classification Report",
        save_path: Optional[str] = None
    ) -> plt.Figure:
        """Create classification report visualization.
        
        Args:
            y_true: True labels
            y_pred: Predicted labels
            title: Plot title
            save_path: Path to save the plot
            
        Returns:
            Matplotlib figure
        """
        report = classification_report(y_true, y_pred, target_names=self.class_names, output_dict=True)
        
        # Extract metrics for each class
        classes = list(report.keys())[:-3]  # Exclude 'macro avg', 'weighted avg', 'accuracy'
        precision = [report[cls]['precision'] for cls in classes]
        recall = [report[cls]['recall'] for cls in classes]
        f1 = [report[cls]['f1-score'] for cls in classes]
        
        x = np.arange(len(classes))
        width = 0.25
        
        fig, ax = plt.subplots(figsize=(12, 6))
        
        ax.bar(x - width, precision, width, label='Precision', alpha=0.8)
        ax.bar(x, recall, width, label='Recall', alpha=0.8)
        ax.bar(x + width, f1, width, label='F1-Score', alpha=0.8)
        
        ax.set_xlabel('Habitat Type')
        ax.set_ylabel('Score')
        ax.set_title(title)
        ax.set_xticks(x)
        ax.set_xticklabels(classes, rotation=45)
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        return fig
    
    def create_spatial_accuracy_map(
        self, 
        gdf: gpd.GeoDataFrame,
        predictions: np.ndarray,
        title: str = "Spatial Accuracy Map",
        save_path: Optional[str] = None
    ) -> plt.Figure:
        """Create spatial map showing prediction accuracy.
        
        Args:
            gdf: GeoDataFrame with spatial data
            predictions: Model predictions
            title: Plot title
            save_path: Path to save the plot
            
        Returns:
            Matplotlib figure
        """
        # Add predictions to GeoDataFrame
        gdf_plot = gdf.copy()
        gdf_plot['predicted'] = predictions
        gdf_plot['correct'] = (gdf_plot['habitat_type'] == gdf_plot['predicted']).astype(int)
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
        
        # True habitat types
        gdf_plot.plot(
            column='habitat_type',
            cmap='Set1',
            legend=True,
            ax=ax1,
            markersize=20,
            alpha=0.7
        )
        ax1.set_title('True Habitat Types')
        ax1.set_xlabel('Longitude')
        ax1.set_ylabel('Latitude')
        
        # Prediction accuracy
        gdf_plot.plot(
            column='correct',
            cmap='RdYlGn',
            legend=True,
            ax=ax2,
            markersize=20,
            alpha=0.7
        )
        ax2.set_title('Prediction Accuracy (Green=Correct, Red=Incorrect)')
        ax2.set_xlabel('Longitude')
        ax2.set_ylabel('Latitude')
        
        plt.suptitle(title, fontsize=16, fontweight='bold')
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        return fig
    
    def create_interactive_map(
        self, 
        gdf: gpd.GeoDataFrame,
        predictions: np.ndarray,
        title: str = "Interactive Habitat Map"
    ) -> go.Figure:
        """Create interactive map with predictions.
        
        Args:
            gdf: GeoDataFrame with spatial data
            predictions: Model predictions
            title: Plot title
            
        Returns:
            Plotly figure
        """
        # Add predictions to GeoDataFrame
        gdf_plot = gdf.copy()
        gdf_plot['predicted'] = predictions
        gdf_plot['predicted_name'] = [self.habitat_classes[p] for p in predictions]
        gdf_plot['correct'] = (gdf_plot['habitat_type'] == gdf_plot['predicted']).astype(int)
        
        # Create hover text
        hover_text = []
        for idx, row in gdf_plot.iterrows():
            text = f"""
            <b>Location {idx}</b><br>
            True: {self.habitat_classes[row['habitat_type']]}<br>
            Predicted: {row['predicted_name']}<br>
            Correct: {'Yes' if row['correct'] else 'No'}<br>
            NDVI: {row['ndvi']:.3f}<br>
            Elevation: {row['elevation']:.1f}m<br>
            Soil Moisture: {row['soil_moisture']:.3f}
            """
            hover_text.append(text)
        
        gdf_plot['hover_text'] = hover_text
        
        # Create scatter plot
        fig = px.scatter_mapbox(
            gdf_plot,
            lat='lat',
            lon='lon',
            color='predicted_name',
            hover_name='hover_text',
            hover_data={
                'lat': False,
                'lon': False,
                'predicted_name': False,
                'correct': True
            },
            color_discrete_map={
                'Forest': '#228B22',
                'Grassland': '#9ACD32',
                'Wetland': '#4682B4',
                'Desert': '#F4A460',
                'Urban': '#696969'
            },
            title=title,
            mapbox_style="open-street-map",
            zoom=2,
            height=600
        )
        
        fig.update_layout(
            title_x=0.5,
            font=dict(size=12)
        )
        
        return fig
    
    def create_model_comparison_plot(
        self, 
        results: Dict[str, Dict[str, Any]],
        metric: str = 'accuracy',
        title: str = "Model Comparison",
        save_path: Optional[str] = None
    ) -> plt.Figure:
        """Create model comparison visualization.
        
        Args:
            results: Dictionary of model results
            metric: Metric to compare
            title: Plot title
            save_path: Path to save the plot
            
        Returns:
            Matplotlib figure
        """
        models = list(results.keys())
        scores = [results[model][metric] for model in models]
        
        fig, ax = plt.subplots(figsize=(10, 6))
        
        bars = ax.bar(models, scores, alpha=0.7, color='skyblue', edgecolor='navy')
        
        # Add value labels on bars
        for bar, score in zip(bars, scores):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                   f'{score:.3f}', ha='center', va='bottom', fontweight='bold')
        
        ax.set_title(title, fontsize=16, fontweight='bold')
        ax.set_ylabel(metric.title(), fontsize=12)
        ax.set_xlabel('Model', fontsize=12)
        ax.set_ylim(0, 1.1)
        ax.grid(True, alpha=0.3)
        
        plt.xticks(rotation=45)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        return fig
    
    def create_feature_importance_plot(
        self, 
        feature_importance: Dict[str, float],
        title: str = "Feature Importance",
        top_n: int = 15,
        save_path: Optional[str] = None
    ) -> plt.Figure:
        """Create feature importance visualization.
        
        Args:
            feature_importance: Dictionary of feature importance scores
            title: Plot title
            top_n: Number of top features to show
            save_path: Path to save the plot
            
        Returns:
            Matplotlib figure
        """
        # Sort features by importance
        sorted_features = sorted(feature_importance.items(), key=lambda x: x[1], reverse=True)
        top_features = sorted_features[:top_n]
        
        features, importances = zip(*top_features)
        
        fig, ax = plt.subplots(figsize=(12, 8))
        
        bars = ax.barh(range(len(features)), importances, alpha=0.7, color='lightcoral')
        
        ax.set_yticks(range(len(features)))
        ax.set_yticklabels(features)
        ax.set_xlabel('Importance Score', fontsize=12)
        ax.set_title(title, fontsize=16, fontweight='bold')
        ax.grid(True, alpha=0.3)
        
        # Add value labels
        for i, (bar, importance) in enumerate(zip(bars, importances)):
            ax.text(importance + 0.001, i, f'{importance:.3f}', 
                   va='center', fontweight='bold')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        return fig
    
    def generate_evaluation_report(
        self, 
        results: Dict[str, Dict[str, Any]],
        output_dir: str = "assets"
    ) -> None:
        """Generate comprehensive evaluation report.
        
        Args:
            results: Dictionary of model results
            output_dir: Directory to save plots
        """
        output_path = Path(output_dir)
        output_path.mkdir(exist_ok=True)
        
        print("Generating evaluation plots...")
        
        # Model comparison
        self.create_model_comparison_plot(
            results, 
            save_path=str(output_path / "model_comparison.png")
        )
        
        # Feature importance for best model
        best_model = max(results.keys(), key=lambda x: results[x]['accuracy'])
        if 'feature_importance' in results[best_model]:
            self.create_feature_importance_plot(
                results[best_model]['feature_importance'],
                title=f"Feature Importance - {best_model.title()}",
                save_path=str(output_path / "feature_importance.png")
            )
        
        print(f"Evaluation plots saved to {output_path}")
    
    def print_leaderboard(self, results: Dict[str, Dict[str, Any]]) -> None:
        """Print model performance leaderboard.
        
        Args:
            results: Dictionary of model results
        """
        print("\n" + "="*60)
        print("HABITAT MAPPING MODEL LEADERBOARD")
        print("="*60)
        
        # Sort models by accuracy
        sorted_models = sorted(results.items(), key=lambda x: x[1]['accuracy'], reverse=True)
        
        print(f"{'Rank':<4} {'Model':<20} {'Accuracy':<10} {'Precision':<10} {'Recall':<10} {'F1-Score':<10}")
        print("-" * 60)
        
        for rank, (model_name, metrics) in enumerate(sorted_models, 1):
            print(f"{rank:<4} {model_name:<20} {metrics['accuracy']:<10.4f} "
                  f"{metrics.get('precision_macro', 0):<10.4f} "
                  f"{metrics.get('recall_macro', 0):<10.4f} "
                  f"{metrics.get('f1_macro', 0):<10.4f}")
        
        print("="*60)


if __name__ == "__main__":
    # Test evaluation
    from src.data.generator import HabitatDataGenerator
    from src.features.engineer import FeatureEngineer
    from src.models.trainer import HabitatModelTrainer
    
    # Generate data
    generator = HabitatDataGenerator()
    dataset = generator.generate_dataset(1000)
    
    # Prepare features
    engineer = FeatureEngineer()
    features_df = engineer.prepare_features(dataset)
    X_train, X_val, X_test, y_train, y_val, y_test = engineer.split_data(features_df)
    
    # Scale features
    X_train_scaled = engineer.fit_transform(X_train)
    X_val_scaled = engineer.transform(X_val)
    X_test_scaled = engineer.transform(X_test)
    
    # Train models
    trainer = HabitatModelTrainer()
    models = trainer.train_all_models(X_train_scaled, y_train, X_val_scaled, y_val)
    
    # Evaluate
    test_results = trainer.evaluate_models(X_test_scaled, y_test)
    
    # Create evaluator
    evaluator = HabitatEvaluator(generator.config['data']['habitat_classes'])
    
    # Generate plots
    for model_name, results in test_results.items():
        predictions = results['predictions']
        
        # Confusion matrix
        evaluator.create_confusion_matrix_plot(
            y_test.values, predictions,
            title=f"Confusion Matrix - {model_name.title()}",
            save_path=f"assets/confusion_matrix_{model_name}.png"
        )
        
        # Classification report
        evaluator.create_classification_report_plot(
            y_test.values, predictions,
            title=f"Classification Report - {model_name.title()}",
            save_path=f"assets/classification_report_{model_name}.png"
        )
    
    # Print leaderboard
    evaluator.print_leaderboard(test_results)
