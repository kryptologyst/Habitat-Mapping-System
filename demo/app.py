"""Streamlit demo application for habitat mapping system."""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import folium
from streamlit_folium import st_folium
import geopandas as gpd
from pathlib import Path
import sys
import warnings
warnings.filterwarnings('ignore')

# Add src to path for imports
sys.path.append(str(Path(__file__).parent.parent))

from src.data.generator import HabitatDataGenerator
from src.features.engineer import FeatureEngineer
from src.models.trainer import HabitatModelTrainer
from src.eval.metrics import HabitatEvaluator


def initialize_session_state():
    """Initialize session state variables."""
    if 'dataset' not in st.session_state:
        st.session_state.dataset = None
    if 'models' not in st.session_state:
        st.session_state.models = None
    if 'results' not in st.session_state:
        st.session_state.results = None
    if 'engineer' not in st.session_state:
        st.session_state.engineer = None


def generate_sample_data(n_samples: int = 1000):
    """Generate sample habitat mapping data."""
    generator = HabitatDataGenerator()
    dataset = generator.generate_dataset(n_samples)
    st.session_state.dataset = dataset
    return dataset


def train_models(dataset: gpd.GeoDataFrame):
    """Train habitat mapping models."""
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
    
    st.session_state.engineer = engineer
    st.session_state.models = models
    st.session_state.results = test_results
    
    return models, test_results


def create_interactive_map(dataset: gpd.GeoDataFrame, predictions: np.ndarray = None):
    """Create interactive map with predictions."""
    # Create base map
    center_lat = dataset['lat'].mean()
    center_lon = dataset['lon'].mean()
    
    m = folium.Map(
        location=[center_lat, center_lon],
        zoom_start=2,
        tiles='OpenStreetMap'
    )
    
    # Color mapping for habitat types
    habitat_colors = {
        0: 'green',    # Forest
        1: 'lightgreen',  # Grassland
        2: 'blue',     # Wetland
        3: 'orange',   # Desert
        4: 'gray'      # Urban
    }
    
    habitat_names = {
        0: 'Forest',
        1: 'Grassland',
        2: 'Wetland',
        3: 'Desert',
        4: 'Urban'
    }
    
    # Add markers
    for idx, row in dataset.iterrows():
        color = habitat_colors.get(row['habitat_type'], 'red')
        
        if predictions is not None:
            pred_color = habitat_colors.get(predictions[idx], 'red')
            pred_name = habitat_names.get(predictions[idx], 'Unknown')
            correct = "✓" if row['habitat_type'] == predictions[idx] else "✗"
            
            popup_text = f"""
            <b>Location {idx}</b><br>
            True: {habitat_names[row['habitat_type']]}<br>
            Predicted: {pred_name}<br>
            Correct: {correct}<br>
            NDVI: {row['ndvi']:.3f}<br>
            Elevation: {row['elevation']:.1f}m<br>
            Soil Moisture: {row['soil_moisture']:.3f}
            """
        else:
            popup_text = f"""
            <b>Location {idx}</b><br>
            Habitat: {habitat_names[row['habitat_type']]}<br>
            NDVI: {row['ndvi']:.3f}<br>
            Elevation: {row['elevation']:.1f}m<br>
            Soil Moisture: {row['soil_moisture']:.3f}
            """
        
        folium.CircleMarker(
            location=[row['lat'], row['lon']],
            radius=5,
            popup=folium.Popup(popup_text, max_width=200),
            color=color,
            fill=True,
            fillOpacity=0.7
        ).add_to(m)
    
    return m


def main():
    """Main Streamlit application."""
    st.set_page_config(
        page_title="Habitat Mapping System",
        page_icon="🌍",
        layout="wide"
    )
    
    st.title("🌍 Habitat Mapping System")
    st.markdown("A machine learning system for classifying land areas into habitat types using environmental and geospatial data.")
    
    # Initialize session state
    initialize_session_state()
    
    # Sidebar controls
    st.sidebar.header("Controls")
    
    # Data generation
    st.sidebar.subheader("Data Generation")
    n_samples = st.sidebar.slider("Number of samples", 100, 2000, 1000)
    
    if st.sidebar.button("Generate Sample Data"):
        with st.spinner("Generating sample data..."):
            dataset = generate_sample_data(n_samples)
            st.success(f"Generated {len(dataset)} samples")
    
    # Model training
    st.sidebar.subheader("Model Training")
    if st.sidebar.button("Train Models") and st.session_state.dataset is not None:
        with st.spinner("Training models..."):
            models, results = train_models(st.session_state.dataset)
            st.success("Models trained successfully!")
    
    # Main content
    if st.session_state.dataset is not None:
        dataset = st.session_state.dataset
        
        # Data overview
        st.header("📊 Data Overview")
        
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("Total Samples", len(dataset))
        
        with col2:
            st.metric("Habitat Types", len(dataset['habitat_type'].unique()))
        
        with col3:
            st.metric("Features", len(dataset.columns) - 3)  # Exclude geometry, lon, lat
        
        with col4:
            accuracy = dataset['habitat_type'].value_counts().max() / len(dataset)
            st.metric("Max Class Balance", f"{accuracy:.1%}")
        
        # Habitat distribution
        st.subheader("Habitat Type Distribution")
        habitat_counts = dataset['habitat_type'].value_counts().sort_index()
        habitat_names = ['Forest', 'Grassland', 'Wetland', 'Desert', 'Urban']
        
        fig = px.bar(
            x=habitat_names,
            y=habitat_counts.values,
            title="Distribution of Habitat Types",
            labels={'x': 'Habitat Type', 'y': 'Count'}
        )
        st.plotly_chart(fig, use_container_width=True)
        
        # Interactive map
        st.header("🗺️ Interactive Habitat Map")
        
        # Map controls
        col1, col2 = st.columns([3, 1])
        
        with col2:
            show_predictions = st.checkbox("Show Predictions", value=False)
            selected_model = None
            
            if show_predictions and st.session_state.results is not None:
                model_options = list(st.session_state.results.keys())
                selected_model = st.selectbox("Select Model", model_options)
        
        # Create and display map
        predictions = None
        if show_predictions and selected_model and st.session_state.results:
            predictions = st.session_state.results[selected_model]['predictions']
        
        map_obj = create_interactive_map(dataset, predictions)
        st_folium(map_obj, width=700, height=500)
        
        # Model results
        if st.session_state.results is not None:
            st.header("🤖 Model Performance")
            
            # Leaderboard
            st.subheader("Model Leaderboard")
            results_df = pd.DataFrame({
                model: {
                    'Accuracy': results['accuracy'],
                    'Precision': results.get('precision_macro', 0),
                    'Recall': results.get('recall_macro', 0),
                    'F1-Score': results.get('f1_macro', 0)
                }
                for model, results in st.session_state.results.items()
            }).T
            
            results_df = results_df.sort_values('Accuracy', ascending=False)
            st.dataframe(results_df.style.highlight_max(axis=0))
            
            # Detailed metrics
            st.subheader("Detailed Metrics")
            selected_model_detail = st.selectbox(
                "Select Model for Details", 
                list(st.session_state.results.keys())
            )
            
            if selected_model_detail:
                model_results = st.session_state.results[selected_model_detail]
                
                col1, col2 = st.columns(2)
                
                with col1:
                    st.metric("Accuracy", f"{model_results['accuracy']:.4f}")
                    st.metric("Precision (Macro)", f"{model_results.get('precision_macro', 0):.4f}")
                
                with col2:
                    st.metric("Recall (Macro)", f"{model_results.get('recall_macro', 0):.4f}")
                    st.metric("F1-Score (Macro)", f"{model_results.get('f1_macro', 0):.4f}")
                
                # Confusion matrix
                st.subheader("Confusion Matrix")
                cm = np.array(model_results['confusion_matrix'])
                
                fig = px.imshow(
                    cm,
                    text_auto=True,
                    aspect="auto",
                    title=f"Confusion Matrix - {selected_model_detail.title()}",
                    labels=dict(x="Predicted", y="True", color="Count"),
                    x=habitat_names,
                    y=habitat_names
                )
                st.plotly_chart(fig, use_container_width=True)
        
        # Feature analysis
        st.header("🔍 Feature Analysis")
        
        # Feature distributions
        st.subheader("Feature Distributions")
        feature_cols = ['ndvi', 'elevation', 'soil_moisture', 'proximity_to_water', 'surface_temp']
        
        selected_feature = st.selectbox("Select Feature", feature_cols)
        
        fig = px.histogram(
            dataset,
            x=selected_feature,
            color='habitat_type',
            title=f"Distribution of {selected_feature.title()} by Habitat Type",
            labels={'habitat_type': 'Habitat Type'}
        )
        st.plotly_chart(fig, use_container_width=True)
        
        # Feature correlations
        st.subheader("Feature Correlations")
        numeric_cols = dataset.select_dtypes(include=[np.number]).columns
        corr_matrix = dataset[numeric_cols].corr()
        
        fig = px.imshow(
            corr_matrix,
            text_auto=True,
            aspect="auto",
            title="Feature Correlation Matrix",
            color_continuous_scale='RdBu_r'
        )
        st.plotly_chart(fig, use_container_width=True)
        
    else:
        st.info("👈 Please generate sample data using the controls in the sidebar to get started.")
    
    # Footer
    st.markdown("---")
    st.markdown("**Author:** [kryptologyst](https://github.com/kryptologyst) | **GitHub:** [https://github.com/kryptologyst](https://github.com/kryptologyst)")
    st.markdown("*This is a research demonstration tool for educational purposes. Not intended for operational use.*")


if __name__ == "__main__":
    main()
