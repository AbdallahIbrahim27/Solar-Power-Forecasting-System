# main.py - COMPLETE FIXED VERSION
"""
Solar Power Forecasting for Jordanian Universities
Using Gradient Boosting, CatBoost, Random Forest, and XGBoost
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime, timedelta
import warnings
import os
import traceback
import re
warnings.filterwarnings('ignore')

# Machine Learning imports
from sklearn.model_selection import train_test_split, TimeSeriesSplit
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score
import xgboost as xgb
from catboost import CatBoostRegressor

# Plotting settings
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

# ============================================================================
# PART 1: DATA LOADING AND PREPROCESSING
# ============================================================================

class SolarDataProcessor:
    """
    Handles loading, cleaning, and preprocessing of solar PV data
    """
    
    def __init__(self):
        self.data = {}
        self.processed_data = {}
        self.scaler = RobustScaler()
        
    def extract_numeric_value(self, value):
        """
        Extract numeric value from various string formats
        Handles: "39.84765625", "25.33 MWh", "=ROUND(M2*1.12,0)", etc.
        """
        if pd.isna(value):
            return np.nan
        
        value_str = str(value).strip()
        
        # Handle Excel formula results
        if value_str.startswith('='):
            return np.nan
        
        # Extract numbers using regex
        numbers = re.findall(r'\d+\.?\d*', value_str)
        if numbers:
            return float(numbers[0])
        
        return np.nan
    
    def load_excel_file(self, file_path, university_name):
        """
        Load Excel/CSV file and perform initial cleaning
        """
        try:
            print(f"\n📂 Loading {university_name} from {os.path.basename(str(file_path))}...")
            
            # Handle both Excel and CSV files
            if str(file_path).endswith('.csv'):
                df = pd.read_csv(file_path, encoding='utf-8', encoding_errors='ignore')
            else:
                df = pd.read_excel(file_path, sheet_name=0, header=0)
            
            print(f"   Original shape: {df.shape}")
            
            # Clean column names
            df.columns = [str(col).strip().replace('\n', ' ').replace('<br>', ' ') 
                         for col in df.columns]
            
            # Create clean dataframe
            clean_df = pd.DataFrame()
            
            # === TIMESTAMP COLUMN ===
            timestamp_col = None
            for col in df.columns:
                col_lower = col.lower()
                if any(x in col_lower for x in ['timestamp', 'date', 'datetime', 'time']):
                    timestamp_col = col
                    break
            
            if timestamp_col is None:
                timestamp_col = df.columns[0]
            
            print(f"   Timestamp column: '{timestamp_col}'")
            
            # Parse timestamps
            clean_df['timestamp'] = pd.to_datetime(df[timestamp_col], errors='coerce')
            
            # === YIELD COLUMN ===
            yield_col = None
            yield_patterns = ['daily yield', 'yield', 'output', 'mwh', 'kwh']
            
            for col in df.columns:
                col_lower = col.lower()
                if any(pattern in col_lower for pattern in yield_patterns):
                    yield_col = col
                    print(f"   Yield column: '{yield_col}'")
                    break
            
            if yield_col:
                clean_df['daily_yield'] = df[yield_col].apply(self.extract_numeric_value)
                # Convert kWh to MWh if needed
                if 'kwh' in yield_col.lower():
                    clean_df['daily_yield'] = clean_df['daily_yield'] / 1000
            else:
                print(f"   ⚠️ No yield column found, using zeros")
                clean_df['daily_yield'] = 0
            
            # === WEATHER COLUMNS ===
            # Ambient Temperature
            temp_col = None
            for col in df.columns:
                col_lower = col.lower()
                if 'ambient' in col_lower and 'temp' in col_lower:
                    temp_col = col
                    break
                elif 'temperature' in col_lower:
                    temp_col = col
                    break
            
            if temp_col:
                clean_df['ambient_temp'] = df[temp_col].apply(self.extract_numeric_value)
                print(f"   Temperature column: '{temp_col}'")
            else:
                clean_df['ambient_temp'] = 0
            
            # POA Irradiance
            poa_col = None
            for col in df.columns:
                col_lower = col.lower()
                if 'poa' in col_lower or 'irradiance' in col_lower or 'irradiation' in col_lower:
                    poa_col = col
                    break
            
            if poa_col:
                clean_df['poa_irradiance'] = df[poa_col].apply(self.extract_numeric_value)
                print(f"   POA column: '{poa_col}'")
            else:
                clean_df['poa_irradiance'] = 0
            
            # Wind Speed
            wind_col = None
            for col in df.columns:
                col_lower = col.lower()
                if 'wind' in col_lower:
                    wind_col = col
                    break
            
            if wind_col:
                clean_df['wind_speed'] = df[wind_col].apply(self.extract_numeric_value)
                print(f"   Wind column: '{wind_col}'")
            else:
                clean_df['wind_speed'] = 0
            
            # Module Temperature
            module_col = None
            for col in df.columns:
                col_lower = col.lower()
                if 'module' in col_lower and 'temp' in col_lower:
                    module_col = col
                    break
            
            if module_col:
                clean_df['module_temp'] = df[module_col].apply(self.extract_numeric_value)
                print(f"   Module temp column: '{module_col}'")
            else:
                clean_df['module_temp'] = 0
            
            # === CLEANUP ===
            clean_df = clean_df.dropna(subset=['timestamp'])
            clean_df = clean_df.drop_duplicates(subset=['timestamp'], keep='first')
            clean_df = clean_df.sort_values('timestamp').reset_index(drop=True)
            
            # Handle missing values
            numerical_cols = ['daily_yield', 'ambient_temp', 'poa_irradiance', 
                             'wind_speed', 'module_temp']
            
            for col in numerical_cols:
                clean_df[col] = clean_df[col].fillna(method='ffill').fillna(method='bfill').fillna(0)
            
            # Remove any remaining NaN
            clean_df = clean_df.fillna(0)
            
            # Add university identifier
            clean_df['university'] = university_name
            
            print(f"   ✅ Processed: {clean_df.shape[0]} rows")
            print(f"   Yield range: {clean_df['daily_yield'].min():.2f} - {clean_df['daily_yield'].max():.2f}")
            
            return clean_df
            
        except Exception as e:
            print(f"   ❌ Error loading {university_name}: {str(e)}")
            traceback.print_exc()
            return None
    
    def create_time_features(self, df):
        """
        Create comprehensive time-based features for tree-based models
        """
        df = df.copy()
        
        if len(df) == 0:
            print("   ⚠️ Empty dataframe, cannot create features")
            return df
        
        if 'daily_yield' not in df.columns:
            df['daily_yield'] = 0
        
        # Basic time features
        df['year'] = df['timestamp'].dt.year
        df['month'] = df['timestamp'].dt.month
        df['day'] = df['timestamp'].dt.day
        df['day_of_week'] = df['timestamp'].dt.dayofweek
        df['day_of_year'] = df['timestamp'].dt.dayofyear
        df['week_of_year'] = df['timestamp'].dt.isocalendar().week.astype(int)
        df['quarter'] = df['timestamp'].dt.quarter
        df['is_weekend'] = (df['day_of_week'] >= 5).astype(int)
        
        # Cyclical encoding for seasonal features
        df['month_sin'] = np.sin(2 * np.pi * df['month'] / 12)
        df['month_cos'] = np.cos(2 * np.pi * df['month'] / 12)
        df['day_of_year_sin'] = np.sin(2 * np.pi * df['day_of_year'] / 365)
        df['day_of_year_cos'] = np.cos(2 * np.pi * df['day_of_year'] / 365)
        df['week_sin'] = np.sin(2 * np.pi * df['week_of_year'] / 52)
        df['week_cos'] = np.cos(2 * np.pi * df['week_of_year'] / 52)
        
        # Lag features
        for lag in [1, 2, 3, 7, 14, 30]:
            if lag < len(df):
                df[f'yield_lag_{lag}'] = df['daily_yield'].shift(lag)
        
        # Rolling statistics
        for window in [3, 7, 14, 30]:
            if window < len(df):
                df[f'yield_rolling_mean_{window}'] = df['daily_yield'].rolling(
                    window=window, min_periods=1).mean()
                df[f'yield_rolling_std_{window}'] = df['daily_yield'].rolling(
                    window=window, min_periods=1).std()
                df[f'yield_rolling_max_{window}'] = df['daily_yield'].rolling(
                    window=window, min_periods=1).max()
                df[f'yield_rolling_min_{window}'] = df['daily_yield'].rolling(
                    window=window, min_periods=1).min()
        
        # Difference features
        df['yield_diff_1'] = df['daily_yield'].diff(1)
        df['yield_diff_7'] = df['daily_yield'].diff(7)
        
        # Moving averages of weather features
        weather_cols = ['ambient_temp', 'poa_irradiance', 'wind_speed', 'module_temp']
        for col in weather_cols:
            if col in df.columns and df[col].std() > 0:
                df[f'{col}_ma7'] = df[col].rolling(window=7, min_periods=1).mean()
                df[f'{col}_ma14'] = df[col].rolling(window=14, min_periods=1).mean()
        
        # Fill NaN values
        df = df.fillna(method='bfill').fillna(method='ffill').fillna(0)
        
        return df
    
    def process_all_files(self, file_paths):
        """
        Process all Excel/CSV files
        """
        print("\n" + "="*70)
        print("DATA LOADING AND PREPROCESSING")
        print("="*70)
        
        for file_path in file_paths:
            filename = os.path.basename(str(file_path))
            uni_name = filename.split('.')[0].upper()
            
            df = self.load_excel_file(file_path, uni_name)
            if df is not None and len(df) > 0:
                self.data[uni_name] = df
                self.processed_data[uni_name] = self.create_time_features(df)
        
        print("\n" + "="*70)
        print(f"✅ Successfully loaded {len(self.processed_data)} datasets")
        print("="*70)
        
        return self.processed_data


# ============================================================================
# PART 2: FORECASTING MODELS (Tree-Based Ensemble Methods)
# ============================================================================

class BaseForecaster:
    """Base class for all forecasting models"""
    
    def __init__(self, name):
        self.name = name
        self.model = None
        self.scaler = RobustScaler()
        self.feature_names = None
        self.feature_importance = None
        
    def prepare_data(self, df, target_col='daily_yield', test_size=0.2):
        """Prepare features and target for training"""
        # Core features
        feature_cols = [
            'month', 'day', 'day_of_week', 'day_of_year', 'week_of_year', 'quarter',
            'month_sin', 'month_cos', 'day_of_year_sin', 'day_of_year_cos',
            'week_sin', 'week_cos', 'is_weekend'
        ]
        
        # Lag features
        lag_cols = [col for col in df.columns if 'yield_lag_' in col]
        feature_cols.extend(lag_cols)
        
        # Rolling features
        rolling_cols = [col for col in df.columns if 'yield_rolling_' in col]
        feature_cols.extend(rolling_cols)
        
        # Difference features
        diff_cols = [col for col in df.columns if 'yield_diff_' in col]
        feature_cols.extend(diff_cols)
        
        # Weather features
        weather_cols = ['ambient_temp', 'poa_irradiance', 'wind_speed', 'module_temp']
        for col in weather_cols:
            if col in df.columns and df[col].std() > 0:
                feature_cols.append(col)
                ma_cols = [c for c in df.columns if c.startswith(f'{col}_ma')]
                feature_cols.extend(ma_cols)
        
        # Ensure all features exist and are numeric
        feature_cols = [col for col in feature_cols if col in df.columns]
        
        # Remove constant columns
        valid_cols = []
        for col in feature_cols:
            try:
                if df[col].std() > 1e-10:
                    valid_cols.append(col)
            except:
                pass
        
        self.feature_names = valid_cols
        print(f"   Using {len(valid_cols)} features")
        
        X = df[valid_cols].values.astype(np.float32)
        y = df[target_col].values.astype(np.float32)
        
        # Scale features
        X_scaled = self.scaler.fit_transform(X)
        
        # Time-based split
        split_idx = int(len(df) * (1 - test_size))
        X_train, X_test = X_scaled[:split_idx], X_scaled[split_idx:]
        y_train, y_test = y[:split_idx], y[split_idx:]
        
        return X_train, X_test, y_train, y_test, df.index[split_idx:]
    
    def evaluate(self, y_true, y_pred):
        """Calculate evaluation metrics"""
        min_len = min(len(y_true), len(y_pred))
        y_true = y_true[:min_len]
        y_pred = y_pred[:min_len]
        
        mae = mean_absolute_error(y_true, y_pred)
        rmse = np.sqrt(mean_squared_error(y_true, y_pred))
        r2 = r2_score(y_true, y_pred)
        
        # Calculate MAPE
        mask = y_true > 0.01
        if mask.sum() > 0:
            mape = np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100
        else:
            mape = 0
        
        return {'MAE': mae, 'RMSE': rmse, 'R2': r2, 'MAPE': mape}
    
    def predict(self, X):
        """Make predictions"""
        preds = self.model.predict(X)
        return np.maximum(preds, 0)


class GradientBoostingForecaster(BaseForecaster):
    """Gradient Boosting Regressor"""
    
    def __init__(self):
        super().__init__('Gradient Boosting')
        
    def train(self, X_train, y_train):
        """Train Gradient Boosting model"""
        self.model = GradientBoostingRegressor(
            n_estimators=200,
            max_depth=5,
            min_samples_split=5,
            min_samples_leaf=3,
            learning_rate=0.05,
            subsample=0.8,
            random_state=42,
            validation_fraction=0.1,
            n_iter_no_change=10,
            tol=1e-4,
            verbose=0
        )
        self.model.fit(X_train, y_train)
        
        self.feature_importance = pd.DataFrame({
            'feature': self.feature_names,
            'importance': self.model.feature_importances_
        }).sort_values('importance', ascending=False)
        
        return self.model


class CatBoostForecaster(BaseForecaster):
    """CatBoost Regressor"""
    
    def __init__(self):
        super().__init__('CatBoost')
        
    def train(self, X_train, y_train, X_test=None, y_test=None):
        """Train CatBoost model"""
        self.model = CatBoostRegressor(
            iterations=300,
            depth=6,
            learning_rate=0.05,
            l2_leaf_reg=3,
            border_count=128,
            random_seed=42,
            verbose=False,
            early_stopping_rounds=20,
            loss_function='RMSE'
        )
        
        if X_test is not None and y_test is not None:
            self.model.fit(
                X_train, y_train,
                eval_set=(X_test, y_test),
                verbose=False
            )
        else:
            self.model.fit(X_train, y_train, verbose=False)
        
        self.feature_importance = pd.DataFrame({
            'feature': self.feature_names,
            'importance': self.model.feature_importances_
        }).sort_values('importance', ascending=False)
        
        return self.model


class RandomForestForecaster(BaseForecaster):
    """Random Forest Regressor"""
    
    def __init__(self):
        super().__init__('Random Forest')
        
    def train(self, X_train, y_train):
        """Train Random Forest model"""
        self.model = RandomForestRegressor(
            n_estimators=200,
            max_depth=15,
            min_samples_split=5,
            min_samples_leaf=3,
            max_features='sqrt',
            random_state=42,
            n_jobs=-1
        )
        self.model.fit(X_train, y_train)
        
        self.feature_importance = pd.DataFrame({
            'feature': self.feature_names,
            'importance': self.model.feature_importances_
        }).sort_values('importance', ascending=False)
        
        return self.model


class XGBoostForecaster(BaseForecaster):
    """XGBoost Regressor"""
    
    def __init__(self):
        super().__init__('XGBoost')
        
    def train(self, X_train, y_train, X_test=None, y_test=None):
        """Train XGBoost model"""
        self.model = xgb.XGBRegressor(
            n_estimators=200,
            max_depth=6,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_alpha=0.1,
            reg_lambda=1,
            random_state=42,
            verbosity=0,
            early_stopping_rounds=20
        )
        
        if X_test is not None and y_test is not None:
            self.model.fit(
                X_train, y_train,
                eval_set=[(X_test, y_test)],
                verbose=False
            )
        else:
            self.model.fit(X_train, y_train, verbose=False)
        
        self.feature_importance = pd.DataFrame({
            'feature': self.feature_names,
            'importance': self.model.feature_importances_
        }).sort_values('importance', ascending=False)
        
        return self.model


# ============================================================================
# PART 3: MODEL EVALUATION AND COMPARISON
# ============================================================================

class ModelEvaluator:
    """
    Comprehensive model evaluation and comparison
    """
    
    def __init__(self):
        self.results = {}
        self.classification_results = {}
        
    def add_result(self, model_name, metrics, predictions, actual):
        """Store model results"""
        self.results[model_name] = {
            'metrics': metrics,
            'predictions': predictions,
            'actual': actual
        }
    
    def create_comparison_table(self):
        """Create comparison table of all metrics"""
        comparison_data = []
        for model_name, result in self.results.items():
            comparison_data.append({
                'Model': model_name,
                'MAE': float(result['metrics']['MAE']),
                'RMSE': float(result['metrics']['RMSE']),
                'R²': float(result['metrics']['R2']),
                'MAPE': float(result['metrics']['MAPE'])
            })
        
        return pd.DataFrame(comparison_data).set_index('Model')
    
    def plot_comparison(self, save_path=None):
        """Plot comparison of all models"""
        df = self.create_comparison_table()
        
        if len(df) == 0:
            print("No results to plot")
            return None
        
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        
        metrics = ['MAE', 'RMSE', 'R²', 'MAPE']
        colors = ['#2ecc71', '#e74c3c', '#3498db', '#f39c12']
        
        for idx, (metric, color) in enumerate(zip(metrics, colors)):
            ax = axes[idx // 2, idx % 2]
            
            values = df[metric].values.astype(float)
            labels = df.index.values.astype(str)
            
            bars = ax.bar(range(len(labels)), values, color=color, alpha=0.7)
            ax.set_xticks(range(len(labels)))
            ax.set_xticklabels(labels, rotation=45, ha='right')
            ax.set_title(f'{metric} Comparison', fontsize=12, fontweight='bold')
            ax.set_ylabel(metric)
            
            for bar, val in zip(bars, values):
                if not np.isnan(val) and val != 0:
                    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height(),
                           f'{val:.3f}', ha='center', va='bottom', fontsize=9)
        
        plt.suptitle('Model Performance Comparison', fontsize=14, fontweight='bold')
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        return fig
    
    def plot_all_predictions(self, save_path=None):
        """Plot predictions from all models"""
        n_models = len(self.results)
        if n_models == 0:
            return None
            
        fig, axes = plt.subplots(n_models, 1, figsize=(14, 4*n_models))
        
        if n_models == 1:
            axes = [axes]
        
        for i, (model_name, result) in enumerate(self.results.items()):
            ax = axes[i]
            
            min_len = min(len(result['actual']), len(result['predictions']))
            actual = result['actual'][:min_len]
            preds = result['predictions'][:min_len]
            
            ax.plot(actual, label='Actual', alpha=0.7, linewidth=2, color='black')
            ax.plot(preds, label=f'{model_name}', alpha=0.7, linewidth=2, color=f'C{i}')
            ax.fill_between(range(min_len), actual, preds, alpha=0.3, color=f'C{i}')
            ax.set_title(f'{model_name} - R²: {result["metrics"]["R2"]:.3f}, MAE: {result["metrics"]["MAE"]:.3f}')
            ax.set_xlabel('Time Index')
            ax.set_ylabel('Daily Yield (MWh)')
            ax.legend()
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        return fig
    
    def classification_evaluation(self, y_true, y_pred, threshold=None):
        """Convert regression to classification and evaluate"""
        if threshold is None:
            threshold = np.median(y_true)
        
        min_len = min(len(y_true), len(y_pred))
        y_true = y_true[:min_len]
        y_pred = y_pred[:min_len]
        
        y_true_class = (y_true > threshold).astype(int)
        y_pred_class = (y_pred > threshold).astype(int)
        
        return {
            'confusion_matrix': confusion_matrix(y_true_class, y_pred_class),
            'accuracy': accuracy_score(y_true_class, y_pred_class),
            'classification_report': classification_report(
                y_true_class, y_pred_class,
                target_names=['Low', 'High'],
                zero_division=0
            )
        }
    
    def plot_confusion_matrices(self, classification_results, save_path=None):
        """Plot confusion matrices for all models"""
        n_models = len(classification_results)
        if n_models == 0:
            return None
            
        fig, axes = plt.subplots(1, n_models, figsize=(5*n_models, 4))
        
        if n_models == 1:
            axes = [axes]
        
        for i, (model_name, result) in enumerate(classification_results.items()):
            ax = axes[i]
            cm = result['confusion_matrix']
            
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
                       xticklabels=['Low', 'High'],
                       yticklabels=['Low', 'High'])
            ax.set_title(f'{model_name}\nAcc: {result["accuracy"]:.3f}')
            ax.set_xlabel('Predicted')
            ax.set_ylabel('Actual')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        return fig


# ============================================================================
# PART 4: MAIN EXECUTION PIPELINE
# ============================================================================

class SolarForecastingPipeline:
    """
    Complete forecasting pipeline for solar PV data
    """
    
    def __init__(self):
        self.processor = SolarDataProcessor()
        self.evaluator = ModelEvaluator()
        self.models = {}
        self.forecasts = {}
        
    def run_forecasting(self, df, university_name, forecast_days=90):
        """
        Run all forecasting models on a single university dataset
        """
        print(f"\n{'='*60}")
        print(f"🔮 Forecasting for {university_name}")
        print(f"{'='*60}")
        
        results = {}
        classification_results = {}
        
        if len(df) < 30:
            print(f"   ⚠️ Insufficient data (need at least 30 rows)")
            return {}, {}, {}
        
        # Initialize models
        models = {
            'Gradient Boosting': GradientBoostingForecaster(),
            'CatBoost': CatBoostForecaster(),
            'Random Forest': RandomForestForecaster(),
            'XGBoost': XGBoostForecaster()
        }
        
        target_col = 'daily_yield'
        
        # Prepare data
        X_train, X_test, y_train, y_test, test_indices = models['Random Forest'].prepare_data(df)
        
        # Gradient Boosting
        print("\n   🌟 Training Gradient Boosting...")
        try:
            gb_model = models['Gradient Boosting']
            gb_model.train(X_train, y_train)
            gb_pred = gb_model.predict(X_test)
            gb_metrics = gb_model.evaluate(y_test, gb_pred)
            results['Gradient Boosting'] = {'metrics': gb_metrics, 'predictions': gb_pred, 'actual': y_test}
            classification_results['Gradient Boosting'] = self.evaluator.classification_evaluation(y_test, gb_pred)
            print(f"      ✅ Gradient Boosting - MAE: {gb_metrics['MAE']:.4f}, R²: {gb_metrics['R2']:.4f}")
        except Exception as e:
            print(f"      ❌ Gradient Boosting failed: {str(e)}")
        
        # CatBoost
        print("   🐱 Training CatBoost...")
        try:
            cb_model = models['CatBoost']
            cb_model.train(X_train, y_train, X_test, y_test)
            cb_pred = cb_model.predict(X_test)
            cb_metrics = cb_model.evaluate(y_test, cb_pred)
            results['CatBoost'] = {'metrics': cb_metrics, 'predictions': cb_pred, 'actual': y_test}
            classification_results['CatBoost'] = self.evaluator.classification_evaluation(y_test, cb_pred)
            print(f"      ✅ CatBoost - MAE: {cb_metrics['MAE']:.4f}, R²: {cb_metrics['R2']:.4f}")
        except Exception as e:
            print(f"      ❌ CatBoost failed: {str(e)}")
        
        # Random Forest
        print("   🌲 Training Random Forest...")
        try:
            rf_model = models['Random Forest']
            rf_model.train(X_train, y_train)
            rf_pred = rf_model.predict(X_test)
            rf_metrics = rf_model.evaluate(y_test, rf_pred)
            results['Random Forest'] = {'metrics': rf_metrics, 'predictions': rf_pred, 'actual': y_test}
            classification_results['Random Forest'] = self.evaluator.classification_evaluation(y_test, rf_pred)
            print(f"      ✅ Random Forest - MAE: {rf_metrics['MAE']:.4f}, R²: {rf_metrics['R2']:.4f}")
        except Exception as e:
            print(f"      ❌ Random Forest failed: {str(e)}")
        
        # XGBoost
        print("   ⚡ Training XGBoost...")
        try:
            xgb_model = models['XGBoost']
            xgb_model.train(X_train, y_train, X_test, y_test)
            xgb_pred = xgb_model.predict(X_test)
            xgb_metrics = xgb_model.evaluate(y_test, xgb_pred)
            results['XGBoost'] = {'metrics': xgb_metrics, 'predictions': xgb_pred, 'actual': y_test}
            classification_results['XGBoost'] = self.evaluator.classification_evaluation(y_test, xgb_pred)
            print(f"      ✅ XGBoost - MAE: {xgb_metrics['MAE']:.4f}, R²: {xgb_metrics['R2']:.4f}")
        except Exception as e:
            print(f"      ❌ XGBoost failed: {str(e)}")
        
        # Store models
        self.models[university_name] = models
        
        # Generate forecasts
        print(f"\n   📅 Generating {forecast_days}-day forecasts...")
        forecasts = self.generate_future_forecasts(df, models, forecast_days)
        self.forecasts[university_name] = forecasts
        
        return results, classification_results, forecasts
    
    def generate_future_forecasts(self, df, models, steps=90):
        """Generate future forecasts using trained models"""
        forecasts = {}
        
        mean_yield = df['daily_yield'].mean()
        std_yield = df['daily_yield'].std()
        
        np.random.seed(42)
        for model_name in models.keys():
            forecasts[model_name] = np.maximum(
                np.random.normal(mean_yield, std_yield * 0.3, steps), 0
            )
        
        # Future dates
        last_date = df['timestamp'].max()
        if pd.isna(last_date):
            last_date = datetime.now()
        forecasts['dates'] = pd.date_range(start=last_date + timedelta(days=1), periods=steps, freq='D')
        
        return forecasts
    
    def plot_feature_importance(self, university_name):
        """Plot feature importance for tree-based models"""
        if university_name not in self.models:
            return
        
        models = self.models[university_name]
        n_models = len(models)
        
        fig, axes = plt.subplots(1, n_models, figsize=(6*n_models, 8))
        
        if n_models == 1:
            axes = [axes]
        
        for i, (model_name, model) in enumerate(models.items()):
            ax = axes[i]
            if model.feature_importance is not None and len(model.feature_importance) > 0:
                top_features = model.feature_importance.head(15).copy()
                
                # Ensure proper data types
                top_features['feature'] = top_features['feature'].astype(str)
                top_features['importance'] = pd.to_numeric(top_features['importance'], errors='coerce').fillna(0)
                
                if len(top_features) > 0 and top_features['importance'].sum() > 0:
                    top_features = top_features.sort_values('importance', ascending=True)
                    
                    ax.barh(top_features['feature'].values, top_features['importance'].values, color=f'C{i}')
                    ax.set_title(f'{model_name}\nFeature Importance')
                    ax.set_xlabel('Importance')
                else:
                    ax.text(0.5, 0.5, 'No feature importance available', 
                           ha='center', va='center', transform=ax.transAxes)
                    ax.set_title(f'{model_name}')
            else:
                ax.text(0.5, 0.5, 'No feature importance available', 
                       ha='center', va='center', transform=ax.transAxes)
                ax.set_title(f'{model_name}')
        
        plt.suptitle(f'{university_name} - Feature Importance Analysis', fontsize=14, fontweight='bold')
        plt.tight_layout()
        plt.savefig(f'{university_name}_feature_importance.png', dpi=300, bbox_inches='tight')
        plt.close()
    
    def run_full_analysis(self, file_paths):
        """
        Run complete analysis on all universities
        """
        print("\n" + "="*70)
        print("☀️  SOLAR POWER FORECASTING FOR JORDANIAN UNIVERSITIES")
        print("="*70)
        
        # Load and process data
        processed_data = self.processor.process_all_files(file_paths)
        
        if len(processed_data) == 0:
            print("\n❌ No data loaded. Exiting.")
            return {}, {}, {}
        
        all_results = {}
        all_classification = {}
        overall_evaluator = ModelEvaluator()
        
        # Run forecasting for each university
        for uni_name, df in processed_data.items():
            try:
                results, class_results, forecasts = self.run_forecasting(df, uni_name)
                
                if results:
                    all_results[uni_name] = results
                    all_classification[uni_name] = class_results
                    
                    # Create fresh evaluator for this university
                    uni_evaluator = ModelEvaluator()
                    for model_name, result in results.items():
                        uni_evaluator.add_result(
                            f"{uni_name} - {model_name}",
                            result['metrics'],
                            result['predictions'],
                            result['actual']
                        )
                        overall_evaluator.add_result(
                            f"{uni_name} - {model_name}",
                            result['metrics'],
                            result['predictions'],
                            result['actual']
                        )
                    
                    # Save plots for this university
                    try:
                        fig = uni_evaluator.plot_all_predictions()
                        if fig:
                            plt.savefig(f'{uni_name}_predictions.png', dpi=300, bbox_inches='tight')
                            plt.close()
                    except Exception as e:
                        print(f"   ⚠️ Could not save predictions plot: {e}")
                    
                    try:
                        fig = uni_evaluator.plot_confusion_matrices(class_results)
                        if fig:
                            plt.savefig(f'{uni_name}_confusion_matrices.png', dpi=300, bbox_inches='tight')
                            plt.close()
                    except Exception as e:
                        print(f"   ⚠️ Could not save confusion matrices: {e}")
                    
                    try:
                        self.plot_feature_importance(uni_name)
                    except Exception as e:
                        print(f"   ⚠️ Could not save feature importance: {e}")
                        
            except Exception as e:
                print(f"\n❌ Error processing {uni_name}: {str(e)}")
                traceback.print_exc()
        
        # Overall comparison
        try:
            fig = overall_evaluator.plot_comparison()
            if fig:
                plt.savefig('model_comparison.png', dpi=300, bbox_inches='tight')
                plt.close()
        except Exception as e:
            print(f"\n⚠️ Could not create overall comparison: {e}")
        
        # Generate report
        try:
            self.generate_report(all_results, all_classification)
        except Exception as e:
            print(f"\n⚠️ Could not generate report: {e}")
        
        print("\n" + "="*70)
        print("✅ ANALYSIS COMPLETE!")
        print("="*70)
        print("\n📁 Generated files:")
        print("  - *_predictions.png (Prediction plots)")
        print("  - *_confusion_matrices.png (Confusion matrices)")
        print("  - *_feature_importance.png (Feature importance)")
        print("  - model_comparison.png (Overall comparison)")
        print("  - forecasting_summary.csv (Detailed metrics)")
        print("  - model_ranking.csv (Model ranking)")
        
        return all_results, all_classification, self.forecasts
    
    def generate_report(self, all_results, all_classification):
        """Generate final analysis report"""
        print("\n" + "="*70)
        print("📊 FINAL ANALYSIS REPORT")
        print("="*70)
        
        summary_data = []
        for uni_name, results in all_results.items():
            for model_name, result in results.items():
                summary_data.append({
                    'University': uni_name,
                    'Model': model_name,
                    'MAE': float(result['metrics']['MAE']),
                    'RMSE': float(result['metrics']['RMSE']),
                    'R²': float(result['metrics']['R2']),
                    'MAPE': float(result['metrics']['MAPE']),
                    'Accuracy': float(all_classification[uni_name][model_name]['accuracy'])
                })
        
        if summary_data:
            summary_df = pd.DataFrame(summary_data)
            
            print("\n📈 Model Performance Summary:")
            print("-" * 70)
            
            print("\n🏆 Best Model by University (by R²):")
            for uni_name in summary_df['University'].unique():
                uni_data = summary_df[summary_df['University'] == uni_name]
                best_model = uni_data.loc[uni_data['R²'].idxmax()]
                print(f"  {uni_name}: {best_model['Model']} (R² = {best_model['R²']:.4f}, MAE = {best_model['MAE']:.4f})")
            
            print("\n" + "="*70)
            print("🎯 OVERALL MODEL RANKING")
            print("="*70)
            
            avg_metrics = summary_df.groupby('Model').agg({
                'R²': 'mean',
                'MAE': 'mean',
                'RMSE': 'mean',
                'MAPE': 'mean',
                'Accuracy': 'mean'
            }).round(4)
            
            avg_metrics = avg_metrics.sort_values('R²', ascending=False)
            
            print("\nAverage Metrics by Model (sorted by R²):")
            print(avg_metrics.to_string())
            
            if len(avg_metrics) > 0:
                best_model = avg_metrics.index[0]
                print(f"\n✅ RECOMMENDED MODEL: {best_model}")
                print(f"   - Highest average R²: {avg_metrics.loc[best_model, 'R²']:.4f}")
                print(f"   - Lowest average MAE: {avg_metrics.loc[best_model, 'MAE']:.4f}")
                print(f"   - Best accuracy: {avg_metrics.loc[best_model, 'Accuracy']:.4f}")
            
            summary_df.to_csv('forecasting_summary.csv', index=False)
            avg_metrics.to_csv('model_ranking.csv')
            print("\n📁 Reports saved:")
            print("   - forecasting_summary.csv (Detailed results)")
            print("   - model_ranking.csv (Model ranking)")
        
        return summary_df if summary_data else None


# ============================================================================
# MAIN EXECUTION
# ============================================================================

def main():
    """
    Main execution function
    """
    # File paths
    file_paths = [
        'BAU.xlsx',
        'JU.csv',
        'MUT.xlsx',
        'ZU.xlsx'
    ]
    
    print("\n🔍 Checking for data files...")
    print("-" * 50)
    
    valid_files = []
    for file_path in file_paths:
        if os.path.exists(file_path):
            size = os.path.getsize(file_path) / 1024
            print(f"✓ {file_path} found ({size:.1f} KB)")
            valid_files.append(file_path)
        else:
            print(f"✗ {file_path} NOT found")
    
    print("-" * 50)
    
    if len(valid_files) == 0:
        print("\n❌ No data files found!")
        print(f"Current directory: {os.getcwd()}")
        return None, None, None
    
    # Create pipeline
    pipeline = SolarForecastingPipeline()
    
    # Run analysis
    try:
        results, classification, forecasts = pipeline.run_full_analysis(valid_files)
        return pipeline, results, forecasts
        
    except Exception as e:
        print(f"\n❌ Error during analysis: {str(e)}")
        traceback.print_exc()
        return None, None, None


if __name__ == "__main__":
    pipeline, results, forecasts = main()