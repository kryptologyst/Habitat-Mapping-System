"""Feature engineering for habitat mapping system."""

import numpy as np
import pandas as pd
import geopandas as gpd
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from typing import Tuple, List, Optional, Dict, Any
import warnings
warnings.filterwarnings('ignore')


class FeatureEngineer:
    """Feature engineering pipeline for habitat mapping data."""
    
    def __init__(self, random_seed: int = 42):
        """Initialize feature engineer.
        
        Args:
            random_seed: Random seed for reproducibility
        """
        self.random_seed = random_seed
        self.scaler = StandardScaler()
        self.label_encoder = LabelEncoder()
        self.feature_names: List[str] = []
        self.is_fitted = False
        
    def create_spatial_features(self, gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
        """Create additional spatial features from coordinates.
        
        Args:
            gdf: GeoDataFrame with coordinates
            
        Returns:
            GeoDataFrame with additional spatial features
        """
        gdf = gdf.copy()
        
        # Distance from equator (absolute latitude)
        gdf['abs_latitude'] = np.abs(gdf['lat'])
        
        # Distance from prime meridian (absolute longitude)
        gdf['abs_longitude'] = np.abs(gdf['lon'])
        
        # Climate zone approximation based on latitude
        gdf['climate_zone'] = pd.cut(
            gdf['abs_latitude'],
            bins=[0, 23.5, 35, 50, 90],
            labels=['Tropical', 'Subtropical', 'Temperate', 'Polar'],
            include_lowest=True
        )
        
        # Encode climate zone
        gdf['climate_zone_encoded'] = pd.Categorical(gdf['climate_zone']).codes
        
        return gdf
    
    def create_derived_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Create derived features from environmental variables.
        
        Args:
            df: DataFrame with environmental features
            
        Returns:
            DataFrame with additional derived features
        """
        df = df.copy()
        
        # Vegetation health index (combination of NDVI and soil moisture)
        df['vegetation_health'] = df['ndvi'] * df['soil_moisture']
        
        # Temperature-elevation relationship
        df['temp_elevation_ratio'] = df['surface_temp'] / (df['elevation'] + 1)
        
        # Water stress index (inverse of proximity to water)
        df['water_stress'] = 1 / (df['proximity_to_water'] + 0.1)
        
        # Aridity index (temperature / soil moisture)
        df['aridity_index'] = df['surface_temp'] / (df['soil_moisture'] + 0.1)
        
        # Elevation zones
        df['elevation_zone'] = pd.cut(
            df['elevation'],
            bins=[-np.inf, 100, 500, 1000, 2000, np.inf],
            labels=['Lowland', 'Hills', 'Mountains', 'High Mountains', 'Alpine'],
            include_lowest=True
        )
        df['elevation_zone_encoded'] = pd.Categorical(df['elevation_zone']).codes
        
        # Temperature zones
        df['temp_zone'] = pd.cut(
            df['surface_temp'],
            bins=[-np.inf, 10, 20, 30, np.inf],
            labels=['Cold', 'Cool', 'Warm', 'Hot'],
            include_lowest=True
        )
        df['temp_zone_encoded'] = pd.Categorical(df['temp_zone']).codes
        
        return df
    
    def create_interaction_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Create interaction features between variables.
        
        Args:
            df: DataFrame with features
            
        Returns:
            DataFrame with interaction features
        """
        df = df.copy()
        
        # NDVI-Elevation interaction
        df['ndvi_elevation'] = df['ndvi'] * df['elevation']
        
        # Soil moisture-temperature interaction
        df['soil_temp_interaction'] = df['soil_moisture'] * df['surface_temp']
        
        # Water proximity-elevation interaction
        df['water_elevation'] = df['proximity_to_water'] * df['elevation']
        
        # Quadratic terms for non-linear relationships
        df['ndvi_squared'] = df['ndvi'] ** 2
        df['elevation_squared'] = df['elevation'] ** 2
        df['temp_squared'] = df['surface_temp'] ** 2
        
        return df
    
    def prepare_features(self, gdf: gpd.GeoDataFrame) -> pd.DataFrame:
        """Prepare all features for modeling.
        
        Args:
            gdf: GeoDataFrame with habitat data
            
        Returns:
            DataFrame with engineered features
        """
        # Start with base features
        df = gdf.drop(['geometry', 'lon', 'lat'], axis=1).copy()
        
        # Add spatial features
        df = self.create_spatial_features(gdf).drop(['geometry', 'lon', 'lat'], axis=1)
        
        # Add derived features
        df = self.create_derived_features(df)
        
        # Add interaction features
        df = self.create_interaction_features(df)
        
        # Store feature names
        self.feature_names = [col for col in df.columns if col != 'habitat_type']
        
        return df
    
    def split_data(
        self, 
        df: pd.DataFrame, 
        test_size: float = 0.2, 
        val_size: float = 0.2,
        stratify: bool = True
    ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, pd.Series]:
        """Split data into train, validation, and test sets.
        
        Args:
            df: DataFrame with features and labels
            test_size: Proportion of data for testing
            val_size: Proportion of training data for validation
            stratify: Whether to stratify by habitat type
            
        Returns:
            Tuple of (X_train, X_val, X_test, y_train, y_val, y_test)
        """
        # Separate features and labels
        X = df[self.feature_names]
        y = df['habitat_type']
        
        # First split: train+val vs test
        stratify_col = y if stratify else None
        X_temp, X_test, y_temp, y_test = train_test_split(
            X, y, test_size=test_size, random_state=self.random_seed, stratify=stratify_col
        )
        
        # Second split: train vs val
        stratify_col = y_temp if stratify else None
        X_train, X_val, y_train, y_val = train_test_split(
            X_temp, y_temp, test_size=val_size/(1-test_size), 
            random_state=self.random_seed, stratify=stratify_col
        )
        
        return X_train, X_val, X_test, y_train, y_val, y_test
    
    def fit_transform(self, X_train: pd.DataFrame) -> pd.DataFrame:
        """Fit scaler and transform training data.
        
        Args:
            X_train: Training features
            
        Returns:
            Scaled training features
        """
        X_scaled = self.scaler.fit_transform(X_train)
        self.is_fitted = True
        return pd.DataFrame(X_scaled, columns=X_train.columns, index=X_train.index)
    
    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Transform features using fitted scaler.
        
        Args:
            X: Features to transform
            
        Returns:
            Scaled features
        """
        if not self.is_fitted:
            raise ValueError("Scaler must be fitted before transforming")
        
        X_scaled = self.scaler.transform(X)
        return pd.DataFrame(X_scaled, columns=X.columns, index=X.index)
    
    def get_feature_importance_names(self) -> List[str]:
        """Get list of feature names for importance analysis.
        
        Returns:
            List of feature names
        """
        return self.feature_names.copy()


def create_spatial_splits(
    gdf: gpd.GeoDataFrame, 
    n_splits: int = 5,
    test_size: float = 0.2
) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Create spatial cross-validation splits based on geographic regions.
    
    Args:
        gdf: GeoDataFrame with spatial data
        n_splits: Number of spatial splits
        test_size: Proportion of data for testing
        
    Returns:
        List of (train_indices, test_indices) tuples
    """
    # Create spatial grid for splitting
    bounds = gdf.total_bounds
    lon_range = bounds[2] - bounds[0]
    lat_range = bounds[3] - bounds[1]
    
    # Create grid cells
    n_cells_per_side = int(np.ceil(np.sqrt(n_splits)))
    lon_step = lon_range / n_cells_per_side
    lat_step = lat_range / n_cells_per_side
    
    # Assign each point to a grid cell
    gdf = gdf.copy()
    gdf['grid_cell'] = (
        ((gdf.geometry.x - bounds[0]) // lon_step).astype(int) * n_cells_per_side +
        ((gdf.geometry.y - bounds[1]) // lat_step).astype(int)
    )
    
    splits = []
    for i in range(n_splits):
        # Use different grid cells for train/test
        test_cells = [i]
        train_cells = [j for j in range(n_splits) if j != i]
        
        test_mask = gdf['grid_cell'].isin(test_cells)
        train_mask = gdf['grid_cell'].isin(train_cells)
        
        test_indices = gdf[test_mask].index.values
        train_indices = gdf[train_mask].index.values
        
        splits.append((train_indices, test_indices))
    
    return splits


if __name__ == "__main__":
    # Test feature engineering
    from generator import HabitatDataGenerator
    
    # Generate sample data
    generator = HabitatDataGenerator()
    dataset = generator.generate_dataset(500)
    
    # Engineer features
    engineer = FeatureEngineer()
    features_df = engineer.prepare_features(dataset)
    
    print(f"Original features: {len(dataset.columns)}")
    print(f"Engineered features: {len(features_df.columns)}")
    print(f"Feature names: {engineer.feature_names[:10]}...")  # Show first 10
    
    # Split data
    X_train, X_val, X_test, y_train, y_val, y_test = engineer.split_data(features_df)
    
    print(f"Train size: {len(X_train)}")
    print(f"Validation size: {len(X_val)}")
    print(f"Test size: {len(X_test)}")
