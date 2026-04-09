# Habitat Mapping System

Machine learning system for classifying land areas into habitat types using environmental and geospatial data. This system supports conservation planning, biodiversity tracking, and land use analysis.

## Overview

The Habitat Mapping System uses remote sensing features and environmental variables to classify locations into different habitat types:

- **Forest**: High vegetation index, moderate elevation, high soil moisture
- **Grassland**: Medium vegetation index, high elevation, low soil moisture  
- **Wetland**: High soil moisture, proximity to water, medium vegetation index
- **Desert**: Low vegetation index, low soil moisture, high temperature
- **Urban**: Medium-high temperature, low vegetation index, high elevation variation

## Features

- **Multiple ML Models**: Random Forest, XGBoost, Neural Networks, and Ensemble methods
- **Advanced Feature Engineering**: Spatial features, derived variables, interaction terms
- **Comprehensive Evaluation**: Accuracy metrics, confusion matrices, spatial validation
- **Interactive Visualization**: Streamlit demo with maps and predictions
- **Production Ready**: Type hints, configuration management, reproducible results

## Quick Start

### Installation

1. Clone the repository:
```bash
git clone https://github.com/kryptologyst/Habitat-Mapping-System.git
cd Habitat-Mapping-System
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

### Basic Usage

1. **Generate sample data and train models:**
```bash
python scripts/train.py
```

2. **Run the interactive demo:**
```bash
streamlit run demo/app.py
```

3. **Generate data only:**
```bash
python scripts/train.py --skip-training
```

## Project Structure

```
habitat-mapping-system/
├── src/                    # Source code
│   ├── data/              # Data generation and processing
│   ├── features/          # Feature engineering
│   ├── models/            # ML models and training
│   └── eval/              # Evaluation metrics and visualization
├── configs/               # Configuration files
│   ├── data.yaml          # Data generation parameters
│   ├── model.yaml         # Model training parameters
│   └── geo.yaml           # Geospatial configuration
├── scripts/               # Training and utility scripts
├── demo/                  # Streamlit demo application
├── tests/                 # Unit tests
├── data/                  # Data directories
│   ├── raw/              # Raw data
│   ├── processed/        # Processed data
│   └── external/         # External datasets
├── assets/               # Generated plots and visualizations
├── requirements.txt      # Python dependencies
├── pyproject.toml        # Project configuration
└── README.md            # This file
```

## Data Schema

### Input Features

The system uses the following environmental and remote sensing features:

| Feature | Description | Range | Unit |
|---------|-------------|-------|------|
| `ndvi` | Normalized Difference Vegetation Index | 0-1 | dimensionless |
| `elevation` | Elevation above sea level | 0-5000+ | meters |
| `soil_moisture` | Soil moisture content | 0-1 | dimensionless |
| `proximity_to_water` | Distance to nearest water body | 0-10+ | kilometers |
| `surface_temp` | Surface temperature | -10 to 50+ | Celsius |

### Generated Features

The system automatically creates additional features:

- **Spatial Features**: Climate zones, absolute coordinates
- **Derived Features**: Vegetation health, water stress, aridity index
- **Interaction Features**: Feature combinations and quadratic terms
- **Categorical Features**: Elevation zones, temperature zones

## Model Performance

The system trains multiple models and provides comprehensive evaluation:

### Available Models

1. **Random Forest**: Tree-based ensemble with good interpretability
2. **XGBoost**: Gradient boosting with high performance
3. **Neural Network**: Deep learning with PyTorch backend
4. **Ensemble**: Voting classifier combining multiple models

### Evaluation Metrics

- **Accuracy**: Overall classification accuracy
- **Precision/Recall**: Per-class and macro-averaged metrics
- **F1-Score**: Harmonic mean of precision and recall
- **Confusion Matrix**: Detailed classification breakdown
- **Feature Importance**: Model interpretability analysis

## Configuration

### Data Configuration (`configs/data.yaml`)

```yaml
data:
  n_samples: 2000
  test_size: 0.2
  val_size: 0.2
  random_seed: 42
  
  features:
    ndvi:
      mean: 0.6
      std: 0.2
    # ... other feature parameters
```

### Model Configuration (`configs/model.yaml`)

```yaml
model:
  models:
    - "random_forest"
    - "xgboost" 
    - "neural_network"
    - "ensemble"
  
  random_forest:
    n_estimators: 100
    max_depth: 10
    # ... other parameters
```

## Interactive Demo

The Streamlit demo provides:

- **Data Generation**: Interactive controls for sample size
- **Model Training**: Real-time training progress
- **Interactive Maps**: Folium-based spatial visualization
- **Performance Metrics**: Model comparison and detailed analysis
- **Feature Analysis**: Distribution plots and correlation matrices

### Running the Demo

```bash
streamlit run demo/app.py
```

Then open your browser to `http://localhost:8501`

## Advanced Usage

### Custom Data

To use your own data:

1. Prepare a GeoDataFrame with required columns
2. Modify the data generator or load your data directly
3. Ensure proper coordinate reference system (CRS)

### Model Customization

Modify `configs/model.yaml` to:

- Change model hyperparameters
- Add/remove models
- Adjust training parameters
- Configure device settings (CPU/CUDA/MPS)

### Spatial Analysis

The system supports spatial cross-validation:

```python
from src.features.engineer import create_spatial_splits

# Create spatial CV splits
splits = create_spatial_splits(gdf, n_splits=5)
```

## Development

### Code Quality

The project uses modern Python practices:

- **Type Hints**: Full type annotation coverage
- **Documentation**: Google-style docstrings
- **Formatting**: Black code formatting
- **Linting**: Ruff for code quality
- **Testing**: Pytest for unit tests

### Running Tests

```bash
pytest tests/
```

### Code Formatting

```bash
black src/ scripts/ demo/
ruff check src/ scripts/ demo/
```

## Dependencies

### Core Libraries

- **numpy**: Numerical computing
- **pandas**: Data manipulation
- **scikit-learn**: Machine learning
- **torch**: Deep learning framework
- **xgboost**: Gradient boosting
- **geopandas**: Geospatial data processing

### Visualization

- **matplotlib**: Static plotting
- **plotly**: Interactive visualizations
- **folium**: Interactive maps
- **streamlit**: Web application framework

### Geospatial

- **rasterio**: Raster data processing
- **shapely**: Geometric operations
- **pyproj**: Coordinate transformations

## Limitations and Considerations

### Research Use Only

This system is designed for research and educational purposes. Key limitations:

- **Synthetic Data**: Uses simulated environmental features
- **Limited Scope**: Focuses on 5 habitat types
- **No Real-time Data**: Requires manual data preparation
- **Academic Purpose**: Not validated for operational use

### Data Privacy

- **No Personal Information**: System doesn't process PII
- **Synthetic Coordinates**: Uses randomly generated locations
- **Open Source**: All code and data are publicly available

### Environmental Considerations

- **Conservation Focus**: Designed to support habitat conservation
- **Biodiversity Tracking**: Helps monitor ecosystem changes
- **Land Use Planning**: Assists in sustainable development

## Contributing

Contributions are welcome! Please:

1. Fork the repository
2. Create a feature branch
3. Add tests for new functionality
4. Ensure code passes all checks
5. Submit a pull request

## License

This project is licensed under the MIT License. See LICENSE file for details.

## Citation

If you use this system in your research, please cite:

```bibtex
@software{habitat_mapping_system,
  title={Habitat Mapping System: A Machine Learning Approach to Land Classification},
  author={kryptologyst},
  year={2024},
  url={https://github.com/kryptologyst/habitat-mapping-system}
}
```

## Acknowledgments

This project builds upon open-source tools and libraries in the Python ecosystem, particularly:

- Scikit-learn for machine learning foundations
- PyTorch for deep learning capabilities
- GeoPandas for geospatial data processing
- Streamlit for interactive web applications

---

**Author**: [kryptologyst](https://github.com/kryptologyst)  
**GitHub**: [https://github.com/kryptologyst](https://github.com/kryptologyst)  
**Disclaimer**: This is a research demonstration tool for educational purposes. Not intended for operational use.
# Habitat-Mapping-System
