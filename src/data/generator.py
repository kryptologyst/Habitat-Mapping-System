"""Data generation and processing for habitat mapping system."""

import numpy as np
import pandas as pd
import geopandas as gpd
from shapely.geometry import Point
from typing import Dict, List, Tuple, Optional
import yaml
from pathlib import Path


class HabitatDataGenerator:
    """Generate synthetic habitat mapping data for demonstration purposes."""
    
    def __init__(self, config_path: str = "configs/data.yaml"):
        """Initialize the data generator with configuration.
        
        Args:
            config_path: Path to the data configuration file
        """
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        self.random_seed = self.config['data']['random_seed']
        np.random.seed(self.random_seed)
        
    def generate_features(self, n_samples: int) -> pd.DataFrame:
        """Generate synthetic remote sensing and environmental features.
        
        Args:
            n_samples: Number of samples to generate
            
        Returns:
            DataFrame with feature columns
        """
        feature_config = self.config['data']['features']
        
        # Generate features based on configuration
        features = {
            'ndvi': np.random.normal(
                feature_config['ndvi']['mean'],
                feature_config['ndvi']['std'],
                n_samples
            ),
            'elevation': np.random.normal(
                feature_config['elevation']['mean'],
                feature_config['elevation']['std'],
                n_samples
            ),
            'soil_moisture': np.random.uniform(
                feature_config['soil_moisture']['min'],
                feature_config['soil_moisture']['max'],
                n_samples
            ),
            'proximity_to_water': np.random.normal(
                feature_config['proximity_to_water']['mean'],
                feature_config['proximity_to_water']['std'],
                n_samples
            ),
            'surface_temp': np.random.normal(
                feature_config['surface_temp']['mean'],
                feature_config['surface_temp']['std'],
                n_samples
            )
        }
        
        return pd.DataFrame(features)
    
    def generate_coordinates(self, n_samples: int) -> Tuple[np.ndarray, np.ndarray]:
        """Generate random coordinates within specified bounds.
        
        Args:
            n_samples: Number of coordinate pairs to generate
            
        Returns:
            Tuple of (longitude, latitude) arrays
        """
        bounds = self.config['data']['spatial']['bounds']
        
        lon = np.random.uniform(bounds['min_lon'], bounds['max_lon'], n_samples)
        lat = np.random.uniform(bounds['min_lat'], bounds['max_lat'], n_samples)
        
        return lon, lat
    
    def generate_habitat_labels(self, features: pd.DataFrame) -> np.ndarray:
        """Generate habitat type labels based on feature rules.
        
        Args:
            features: DataFrame with environmental features
            
        Returns:
            Array of habitat type labels
        """
        habitat_classes = self.config['data']['habitat_classes']
        n_classes = len(habitat_classes)
        
        # More sophisticated habitat classification rules
        labels = np.zeros(len(features), dtype=int)
        
        # Forest: High NDVI, moderate elevation, high soil moisture
        forest_mask = (
            (features['ndvi'] > 0.7) & 
            (features['elevation'] > 200) & 
            (features['soil_moisture'] > 0.5)
        )
        labels[forest_mask] = 0
        
        # Grassland: Medium NDVI, high elevation, low soil moisture
        grassland_mask = (
            (features['ndvi'] > 0.3) & 
            (features['ndvi'] <= 0.7) & 
            (features['elevation'] > 300) & 
            (features['soil_moisture'] < 0.4)
        )
        labels[grassland_mask] = 1
        
        # Wetland: High soil moisture, proximity to water, medium NDVI
        wetland_mask = (
            (features['soil_moisture'] > 0.6) & 
            (features['proximity_to_water'] < 1.0) & 
            (features['ndvi'] > 0.4)
        )
        labels[wetland_mask] = 2
        
        # Desert: Low NDVI, low soil moisture, high temperature
        desert_mask = (
            (features['ndvi'] < 0.3) & 
            (features['soil_moisture'] < 0.3) & 
            (features['surface_temp'] > 30)
        )
        labels[desert_mask] = 3
        
        # Urban: Medium-high temperature, low NDVI, high elevation variation
        urban_mask = (
            (features['surface_temp'] > 25) & 
            (features['ndvi'] < 0.5) & 
            (features['elevation'] > 100)
        )
        labels[urban_mask] = 4
        
        # Ensure all samples have labels (fallback to most common)
        unlabeled = labels == 0
        if np.any(unlabeled):
            labels[unlabeled] = np.random.choice(n_classes, size=np.sum(unlabeled))
        
        return labels
    
    def create_geodataframe(self, features: pd.DataFrame, labels: np.ndarray) -> gpd.GeoDataFrame:
        """Create a GeoDataFrame with features, labels, and coordinates.
        
        Args:
            features: DataFrame with environmental features
            labels: Array of habitat type labels
            
        Returns:
            GeoDataFrame with geometry and attributes
        """
        n_samples = len(features)
        lon, lat = self.generate_coordinates(n_samples)
        
        # Create geometry
        geometry = [Point(x, y) for x, y in zip(lon, lat)]
        
        # Create GeoDataFrame
        gdf = gpd.GeoDataFrame(
            {
                'lon': lon,
                'lat': lat,
                'habitat_type': labels,
                **features
            },
            geometry=geometry,
            crs=self.config['data']['spatial']['crs']
        )
        
        return gdf
    
    def generate_dataset(self, n_samples: Optional[int] = None) -> gpd.GeoDataFrame:
        """Generate complete habitat mapping dataset.
        
        Args:
            n_samples: Number of samples to generate (uses config default if None)
            
        Returns:
            GeoDataFrame with complete dataset
        """
        if n_samples is None:
            n_samples = self.config['data']['n_samples']
        
        # Generate features and labels
        features = self.generate_features(n_samples)
        labels = self.generate_habitat_labels(features)
        
        # Create GeoDataFrame
        gdf = self.create_geodataframe(features, labels)
        
        return gdf


def load_config(config_path: str) -> Dict:
    """Load configuration from YAML file.
    
    Args:
        config_path: Path to configuration file
        
    Returns:
        Configuration dictionary
    """
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)


if __name__ == "__main__":
    # Generate sample dataset
    generator = HabitatDataGenerator()
    dataset = generator.generate_dataset(1000)
    
    print(f"Generated dataset with {len(dataset)} samples")
    print(f"Habitat type distribution:")
    print(dataset['habitat_type'].value_counts().sort_index())
    
    # Save to data directory
    output_path = Path("data/processed/habitat_dataset.geojson")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    dataset.to_file(output_path, driver="GeoJSON")
    print(f"Dataset saved to {output_path}")
