# streamlit_app.py - COMPLETE UPDATED VERSION
"""
Interactive Solar Forecasting Dashboard for Jordanian Universities
Run with: streamlit run streamlit_app.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import io
import os
import tempfile
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

# Import the forecasting pipeline
from main import (
    SolarDataProcessor, 
    SolarForecastingPipeline,
    GradientBoostingForecaster,
    CatBoostForecaster,
    RandomForestForecaster,
    XGBoostForecaster,
    ModelEvaluator
)

# Page configuration
st.set_page_config(
    page_title="☀️ Solar Power Forecasting Dashboard",
    page_icon="☀️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        background: linear-gradient(135deg, #f39c12 0%, #e74c3c 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        text-align: center;
        margin-bottom: 1rem;
    }
    .sub-header {
        font-size: 1.2rem;
        color: #7f8c8d;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1.5rem;
        border-radius: 15px;
        color: white;
        text-align: center;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
    }
    .model-card {
        background: #f8f9fa;
        padding: 1.5rem;
        border-radius: 15px;
        margin: 0.5rem 0;
        box-shadow: 0 2px 4px rgba(0,0,0,0.05);
        border-left: 4px solid #3498db;
    }
    .best-model {
        border-left: 4px solid #2ecc71;
        background: linear-gradient(135deg, #f8f9fa 0%, #e8f5e9 100%);
    }
    .info-box {
        background: #e3f2fd;
        padding: 1rem;
        border-radius: 10px;
        margin: 1rem 0;
        border: 1px solid #bbdefb;
    }
    .warning-box {
        background: #fff3e0;
        padding: 1rem;
        border-radius: 10px;
        margin: 1rem 0;
        border: 1px solid #ffe0b2;
    }
    .success-box {
        background: #e8f5e9;
        padding: 1rem;
        border-radius: 10px;
        margin: 1rem 0;
        border: 1px solid #c8e6c9;
    }
    .stButton > button {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        border: none;
        padding: 0.75rem 1.5rem;
        font-size: 1.1rem;
        font-weight: bold;
        border-radius: 10px;
        width: 100%;
        transition: transform 0.2s;
    }
    .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 4px 8px rgba(0,0,0,0.2);
    }
</style>
""", unsafe_allow_html=True)

# Initialize session state
if 'processed_data' not in st.session_state:
    st.session_state.processed_data = {}
if 'forecast_results' not in st.session_state:
    st.session_state.forecast_results = {}
if 'models' not in st.session_state:
    st.session_state.models = {}
if 'analysis_complete' not in st.session_state:
    st.session_state.analysis_complete = False

# Title
st.markdown('<h1 class="main-header">☀️ Solar Power Forecasting Dashboard</h1>', 
            unsafe_allow_html=True)
st.markdown('<p class="sub-header">Jordanian Universities PV Systems - ML Powered Predictions</p>', 
            unsafe_allow_html=True)

# Sidebar
with st.sidebar:
    st.header("📊 Control Panel")
    
    # File upload section
    st.subheader("📁 Upload Data Files")
    
    uploaded_files = st.file_uploader(
        "Upload Excel/CSV files for each university",
        type=['xlsx', 'csv'],
        accept_multiple_files=True,
        help="Upload BAU.xlsx, JU.csv, MUT.xlsx, ZU.xlsx"
    )
    
    # University name mapping
    st.subheader("🏛️ University Mapping")
    uni_names = {}
    if uploaded_files:
        for file in uploaded_files:
            default_name = file.name.split('.')[0].upper()
            uni_names[file.name] = st.text_input(
                f"Name for {file.name}",
                value=default_name,
                key=f"name_{file.name}"
            )
    
    st.divider()
    
    # Forecast settings
    st.subheader("⚙️ Forecast Settings")
    forecast_days = st.slider(
        "Forecast Horizon (days)",
        min_value=30,
        max_value=365,
        value=90,
        step=30,
        help="Number of days to forecast into the future"
    )
    
    test_size = st.slider(
        "Test Set Size",
        min_value=0.1,
        max_value=0.3,
        value=0.2,
        step=0.05,
        help="Proportion of data to use for testing"
    )
    
    st.divider()
    
    # Model selection
    st.subheader("🤖 Model Selection")
    
    available_models = {
        'Gradient Boosting': True,
        'CatBoost': True,
        'Random Forest': True,
        'XGBoost': True
    }
    
    selected_models = {}
    for model_name, default in available_models.items():
        selected_models[model_name] = st.checkbox(
            model_name,
            value=default,
            key=f"model_{model_name}"
        )
    
    st.divider()
    
    # Run button
    run_analysis = st.button("🚀 Run Analysis", type="primary", use_container_width=True)
    
    if run_analysis and uploaded_files:
        with st.spinner("Processing data and training models..."):
            try:
                # Save uploaded files to temp directory
                temp_dir = tempfile.mkdtemp()
                file_paths = []
                
                for uploaded_file in uploaded_files:
                    file_path = os.path.join(temp_dir, uploaded_file.name)
                    with open(file_path, 'wb') as f:
                        f.write(uploaded_file.getbuffer())
                    file_paths.append(file_path)
                
                # Process data
                processor = SolarDataProcessor()
                st.session_state.processed_data = processor.process_all_files(file_paths)
                
                # Run forecasting
                pipeline = SolarForecastingPipeline()
                all_results = {}
                all_forecasts = {}
                
                progress_bar = st.progress(0)
                status_text = st.empty()
                
                for i, (uni_name, df) in enumerate(st.session_state.processed_data.items()):
                    status_text.text(f"Processing {uni_name}...")
                    progress_bar.progress((i + 1) / len(st.session_state.processed_data))
                    
                    # Filter models
                    models_to_use = {k: v for k, v in {
                        'Gradient Boosting': GradientBoostingForecaster(),
                        'CatBoost': CatBoostForecaster(),
                        'Random Forest': RandomForestForecaster(),
                        'XGBoost': XGBoostForecaster()
                    }.items() if selected_models.get(k, False)}
                    
                    if models_to_use:
                        # Custom forecasting with selected models
                        results, class_results, forecasts = pipeline.run_forecasting(
                            df, uni_name, forecast_days
                        )
                        all_results[uni_name] = results
                        all_forecasts[uni_name] = forecasts
                        st.session_state.models[uni_name] = pipeline.models.get(uni_name, {})
                
                status_text.text("Analysis complete!")
                progress_bar.empty()
                
                st.session_state.forecast_results = all_results
                st.session_state.all_forecasts = all_forecasts
                st.session_state.analysis_complete = True
                
                st.success("✅ Analysis completed successfully!")
                
            except Exception as e:
                st.error(f"❌ Error during analysis: {str(e)}")
                import traceback
                st.code(traceback.format_exc())

# Main content area
if st.session_state.analysis_complete and st.session_state.forecast_results:
    
    # Tabs for different views
    tab1, tab2, tab3 = st.tabs([
        "📈 Forecasts", 
        "🎯 Classification", 
        "📋 Data Summary"
    ])
    
    # ========================================================================
    # TAB 1: FORECASTS
    # ========================================================================
    with tab1:
        st.header("📈 Power Output Forecasts")
        
        # University selection
        universities = list(st.session_state.forecast_results.keys())
        if universities:
            uni_selected = st.selectbox(
                "Select University",
                universities,
                key="forecast_uni"
            )
            
            if uni_selected and uni_selected in st.session_state.forecast_results:
                results = st.session_state.forecast_results[uni_selected]
                forecasts = st.session_state.all_forecasts.get(uni_selected, {})
                df = st.session_state.processed_data[uni_selected]
                
                # Create forecast plot
                fig = go.Figure()
                
                # Historical data
                fig.add_trace(go.Scatter(
                    x=df['timestamp'],
                    y=df['daily_yield'],
                    name='Historical',
                    line=dict(color='black', width=2),
                    mode='lines'
                ))
                
                # Add forecasts for each model
                colors = ['#e74c3c', '#3498db', '#2ecc71', '#f39c12', '#9b59b6']
                for i, (model_name, forecast) in enumerate(forecasts.items()):
                    if model_name != 'dates' and forecast is not None:
                        fig.add_trace(go.Scatter(
                            x=forecasts['dates'],
                            y=forecast,
                            name=f'{model_name} Forecast',
                            line=dict(color=colors[i % len(colors)], width=2, dash='dash'),
                            mode='lines'
                        ))
                
                fig.update_layout(
                    title=f'{uni_selected} - Power Output Forecast ({forecast_days} days)',
                    xaxis_title='Date',
                    yaxis_title='Daily Yield (MWh)',
                    height=500,
                    hovermode='x unified',
                    template='plotly_white',
                    legend=dict(
                        orientation="h",
                        yanchor="bottom",
                        y=1.02,
                        xanchor="right",
                        x=1
                    )
                )
                
                st.plotly_chart(fig, use_container_width=True)
                
                # Metrics display
                st.subheader("📊 Model Performance Metrics")
                
                if results:
                    cols = st.columns(len(results))
                    for i, (model_name, result) in enumerate(results.items()):
                        with cols[i]:
                            metrics = result['metrics']
                            r2 = metrics.get('R2', 0)
                            
                            # Highlight best model
                            card_class = "model-card"
                            if r2 == max([r['metrics'].get('R2', 0) for r in results.values()]):
                                card_class += " best-model"
                            
                            st.markdown(f"""
                            <div class="{card_class}">
                                <h4 style="margin-top: 0;">{model_name}</h4>
                                <p style="margin: 5px 0;"><b>MAE:</b> {metrics.get('MAE', 0):.4f}</p>
                                <p style="margin: 5px 0;"><b>RMSE:</b> {metrics.get('RMSE', 0):.4f}</p>
                                <p style="margin: 5px 0;"><b>R²:</b> {metrics.get('R2', 0):.4f}</p>
                                <p style="margin: 5px 0;"><b>MAPE:</b> {metrics.get('MAPE', 0):.2f}%</p>
                            </div>
                            """, unsafe_allow_html=True)
                
                # Additional statistics
                with st.expander("📈 Historical Statistics"):
                    col1, col2, col3, col4 = st.columns(4)
                    with col1:
                        st.metric("Mean Daily Yield", f"{df['daily_yield'].mean():.2f} MWh")
                    with col2:
                        st.metric("Max Daily Yield", f"{df['daily_yield'].max():.2f} MWh")
                    with col3:
                        st.metric("Min Daily Yield", f"{df['daily_yield'].min():.2f} MWh")
                    with col4:
                        st.metric("Std Deviation", f"{df['daily_yield'].std():.2f} MWh")
    
    # ========================================================================
    # TAB 3: CLASSIFICATION
    # ========================================================================
    with tab2:
        st.header("🎯 Classification Results (High vs Low Output)")
        
        uni_selected = st.selectbox(
            "Select University",
            list(st.session_state.forecast_results.keys()),
            key="class_uni"
        )
        
        if uni_selected:
            df = st.session_state.processed_data[uni_selected]
            results = st.session_state.forecast_results[uni_selected]
            
            # Calculate classification metrics
            threshold = df['daily_yield'].median()
            
            st.markdown(f"""
            <div class="info-box">
                <b>Classification Threshold:</b> {threshold:.2f} MWh (Median)<br>
                <b>Low Output:</b> ≤ {threshold:.2f} MWh<br>
                <b>High Output:</b> > {threshold:.2f} MWh
            </div>
            """, unsafe_allow_html=True)
            
            # Prepare test data
            X_train, X_test, y_train, y_test, _ = GradientBoostingForecaster().prepare_data(df)
            
            # Display confusion matrices
            n_models = len(results)
            cols = st.columns(min(n_models, 4))
            
            for i, (model_name, result) in enumerate(results.items()):
                with cols[i % len(cols)]:
                    # Calculate classification metrics
                    preds = result['predictions']
                    min_len = min(len(y_test), len(preds))
                    y_test_aligned = y_test[:min_len]
                    preds_aligned = preds[:min_len]
                    
                    y_true_class = (y_test_aligned > threshold).astype(int)
                    y_pred_class = (preds_aligned > threshold).astype(int)
                    
                    from sklearn.metrics import confusion_matrix, accuracy_score
                    cm = confusion_matrix(y_true_class, y_pred_class)
                    acc = accuracy_score(y_true_class, y_pred_class)
                    
                    st.markdown(f"**{model_name}**")
                    st.markdown(f"Accuracy: **{acc:.3f}**")
                    
                    # Create confusion matrix heatmap
                    fig = px.imshow(
                        cm,
                        text_auto=True,
                        labels=dict(x="Predicted", y="Actual", color="Count"),
                        x=['Low', 'High'],
                        y=['Low', 'High'],
                        color_continuous_scale='Blues',
                        title=f'{model_name}'
                    )
                    fig.update_layout(height=250)
                    st.plotly_chart(fig, use_container_width=True)
            
            # Classification report
            st.subheader("📋 Detailed Classification Report")
            
            report_data = []
            for model_name, result in results.items():
                preds = result['predictions']
                min_len = min(len(y_test), len(preds))
                y_test_aligned = y_test[:min_len]
                preds_aligned = preds[:min_len]
                
                y_true_class = (y_test_aligned > threshold).astype(int)
                y_pred_class = (preds_aligned > threshold).astype(int)
                
                from sklearn.metrics import precision_score, recall_score, f1_score
                
                report_data.append({
                    'Model': model_name,
                    'Accuracy': accuracy_score(y_true_class, y_pred_class),
                    'Precision': precision_score(y_true_class, y_pred_class, zero_division=0),
                    'Recall': recall_score(y_true_class, y_pred_class, zero_division=0),
                    'F1-Score': f1_score(y_true_class, y_pred_class, zero_division=0)
                })
            
            report_df = pd.DataFrame(report_data)
            st.dataframe(report_df.round(4), use_container_width=True)
    
    
    # ========================================================================
    # TAB 5: DATA SUMMARY
    # ========================================================================
    with tab3:
        st.header("📋 Data Summary")
        
        for uni_name, df in st.session_state.processed_data.items():
            with st.expander(f"📊 {uni_name} - Data Overview"):
                col1, col2, col3 = st.columns(3)
                
                with col1:
                    st.metric("Total Records", len(df))
                    st.metric("Date Range Start", df['timestamp'].min().strftime('%Y-%m-%d'))
                
                with col2:
                    st.metric("Mean Daily Yield", f"{df['daily_yield'].mean():.2f} MWh")
                    st.metric("Date Range End", df['timestamp'].max().strftime('%Y-%m-%d'))
                
                with col3:
                    st.metric("Max Daily Yield", f"{df['daily_yield'].max():.2f} MWh")
                    st.metric("Min Daily Yield", f"{df['daily_yield'].min():.2f} MWh")
                
                # Show sample data
                st.subheader("Sample Data (First 10 rows)")
                st.dataframe(df.head(10), use_container_width=True)
                
                # Basic statistics
                st.subheader("Statistical Summary")
                st.dataframe(df.describe(), use_container_width=True)

else:
    # Welcome message when no analysis has been run
    st.markdown("""
    <div class="info-box">
        <h3>👋 Welcome to the Solar Power Forecasting Dashboard!</h3>
        <p>This dashboard helps you analyze and forecast solar power output for Jordanian universities.</p>
    </div>
    """, unsafe_allow_html=True)
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("""
        ### 📋 Expected Data Format
        
        Your data should contain the following columns:
        - **Timestamp**: Date/time of measurement
        - **Daily Yield**: Power output (MWh or kWh)
        - **Ambient Temp**: Temperature in °C (optional)
        - **POA Irradiance**: Irradiance (Wh/m²) (optional)
        - **Wind Speed**: Wind speed (m/s) (optional)
        - **Module Temp**: Module temperature °C (optional)
        """)
    
    with col2:
        st.markdown("""
        ### 🚀 Getting Started
        
        1. Upload your Excel/CSV files in the sidebar
        2. Configure forecast settings
        3. Select models to run
        4. Click "Run Analysis"
        5. Explore the results in the tabs!
        """)
    
    # Sample metrics
    st.markdown("### 📊 Key Features")
    cols = st.columns(4)
    with cols[0]:
        st.metric("🏛️ Universities", "4", "Jordan")
    with cols[1]:
        st.metric("🤖 ML Models", "4", "Ensemble")
    with cols[2]:
        st.metric("📅 Forecast", "Up to 365 days", "Daily")
    with cols[3]:
        st.metric("🎯 Accuracy (R²)", "0.90+", "Target")
    
    # Model descriptions
    st.markdown("### 🤖 Available Models")
    
    model_cols = st.columns(4)
    with model_cols[0]:
        st.markdown("""
        **Gradient Boosting**
        - Classic ensemble method
        - Sequential error correction
        - Robust to outliers
        """)
    with model_cols[1]:
        st.markdown("""
        **CatBoost**
        - Handles categorical features
        - Minimal tuning needed
        - Fast training
        """)
    with model_cols[2]:
        st.markdown("""
        **Random Forest**
        - Bagging approach
        - Reduces overfitting
        - Feature importance
        """)
    with model_cols[3]:
        st.markdown("""
        **XGBoost**
        - Optimized gradient boosting
        - Industry standard
        - High performance
        """)

# Footer
st.markdown("---")
st.markdown(
    "<p style='text-align: center; color: #7f8c8d;'>"
    "☀️ Solar Power Forecasting Dashboard for Jordanian Universities | "
    "Made by Abdullah Ibrahim"
    "</p>",
    unsafe_allow_html=True
)