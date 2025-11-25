import yfinance as yf
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
import plotly.graph_objs as go
from plotly.subplots import make_subplots
import plotly.utils
import json
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

# Technical indicators
try:
    import ta
    TA_AVAILABLE = True
except:
    TA_AVAILABLE = False

class AdvancedStockPredictor:
    def __init__(self, ticker):
        self.ticker = ticker.upper()
        self.models = {}
        self.data = None
        self.company_info = {}
        
    def fetch_data(self, days=730):
        """Fetch historical stock data with company info"""
        end_date = datetime.now()
        start_date = end_date - timedelta(days=days)
        
        stock = yf.Ticker(self.ticker)
        self.data = stock.history(start=start_date, end=end_date)
        
        if self.data.empty:
            raise ValueError(f"No data found for ticker {self.ticker}")
        
        # Get company information
        try:
            info = stock.info
            self.company_info = {
                'name': info.get('longName', self.ticker),
                'sector': info.get('sector', 'N/A'),
                'industry': info.get('industry', 'N/A'),
                'market_cap': info.get('marketCap', 0),
                'pe_ratio': info.get('trailingPE', 0),
                'dividend_yield': info.get('dividendYield', 0),
                'beta': info.get('beta', 0),
                '52w_high': info.get('fiftyTwoWeekHigh', 0),
                '52w_low': info.get('fiftyTwoWeekLow', 0)
            }
        except:
            self.company_info = {'name': self.ticker}
        
        return self.data
    
    def add_technical_indicators(self, df):
        """Add comprehensive technical indicators"""
        df = df.copy()
        
        # Simple Moving Averages
        for period in [5, 10, 20, 50, 100, 200]:
            df[f'SMA_{period}'] = df['Close'].rolling(window=period).mean()
        
        # Exponential Moving Averages
        for period in [12, 26]:
            df[f'EMA_{period}'] = df['Close'].ewm(span=period, adjust=False).mean()
        
        # Bollinger Bands
        df['BB_Middle'] = df['Close'].rolling(window=20).mean()
        bb_std = df['Close'].rolling(window=20).std()
        df['BB_Upper'] = df['BB_Middle'] + (bb_std * 2)
        df['BB_Lower'] = df['BB_Middle'] - (bb_std * 2)
        df['BB_Width'] = df['BB_Upper'] - df['BB_Lower']
        
        # RSI (Relative Strength Index)
        delta = df['Close'].diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
        rs = gain / loss
        df['RSI'] = 100 - (100 / (1 + rs))
        
        # MACD
        df['MACD'] = df['EMA_12'] - df['EMA_26']
        df['MACD_Signal'] = df['MACD'].ewm(span=9, adjust=False).mean()
        df['MACD_Histogram'] = df['MACD'] - df['MACD_Signal']
        
        # Momentum
        df['Momentum'] = df['Close'] - df['Close'].shift(10)
        
        # Rate of Change
        df['ROC'] = ((df['Close'] - df['Close'].shift(10)) / df['Close'].shift(10)) * 100
        
        # Average True Range (Volatility)
        high_low = df['High'] - df['Low']
        high_close = np.abs(df['High'] - df['Close'].shift())
        low_close = np.abs(df['Low'] - df['Close'].shift())
        ranges = pd.concat([high_low, high_close, low_close], axis=1)
        true_range = np.max(ranges, axis=1)
        df['ATR'] = true_range.rolling(14).mean()
        
        # Stochastic Oscillator
        low_14 = df['Low'].rolling(window=14).min()
        high_14 = df['High'].rolling(window=14).max()
        df['Stochastic'] = 100 * ((df['Close'] - low_14) / (high_14 - low_14))
        
        # Volume indicators
        df['Volume_SMA'] = df['Volume'].rolling(window=20).mean()
        df['Volume_Ratio'] = df['Volume'] / df['Volume_SMA']
        
        # Price changes
        df['Price_Change'] = df['Close'].pct_change()
        df['Price_Change_2'] = df['Close'].pct_change(periods=2)
        df['Price_Change_5'] = df['Close'].pct_change(periods=5)
        
        # Volatility
        df['Volatility_20'] = df['Close'].pct_change().rolling(window=20).std()
        df['Volatility_50'] = df['Close'].pct_change().rolling(window=50).std()
        
        return df
    
    def prepare_features(self):
        """Prepare features with technical indicators"""
        df = self.data.copy()
        df = df.reset_index()
        
        # Add technical indicators
        df = self.add_technical_indicators(df)
        
        # Lagged features
        for i in [1, 2, 3, 5, 7]:
            df[f'Close_Lag_{i}'] = df['Close'].shift(i)
            df[f'Volume_Lag_{i}'] = df['Volume'].shift(i)
        
        # Target variable (next day's close)
        df['Target'] = df['Close'].shift(-1)
        
        # Drop NaN values
        df = df.dropna()
        
        return df
    
    def get_feature_columns(self):
        """Get list of feature columns for training"""
        return [
            # Lagged prices
            'Close_Lag_1', 'Close_Lag_2', 'Close_Lag_3', 'Close_Lag_5',
            # Volume
            'Volume_Lag_1', 'Volume_Ratio',
            # Moving Averages
            'SMA_5', 'SMA_10', 'SMA_20', 'SMA_50',
            'EMA_12', 'EMA_26',
            # Bollinger Bands
            'BB_Middle', 'BB_Upper', 'BB_Lower', 'BB_Width',
            # Technical Indicators
            'RSI', 'MACD', 'MACD_Signal', 'MACD_Histogram',
            'Momentum', 'ROC', 'ATR', 'Stochastic',
            # Price Changes
            'Price_Change', 'Price_Change_2', 'Price_Change_5',
            # Volatility
            'Volatility_20', 'Volatility_50'
        ]
    
    def train_multiple_models(self, df):
        """Train multiple models and compare"""
        feature_columns = self.get_feature_columns()
        
        # Ensure all feature columns exist
        available_features = [col for col in feature_columns if col in df.columns]
        
        X = df[available_features]
        y = df['Target']
        dates = df['Date']
        
        # Split data chronologically
        split_index = int(len(X) * 0.8)
        
        X_train = X[:split_index]
        X_test = X[split_index:]
        y_train = y[:split_index]
        y_test = y[split_index:]
        dates_train = dates[:split_index]
        dates_test = dates[split_index:]
        
        # Train multiple models
        models_config = {
            'Random Forest': RandomForestRegressor(
                n_estimators=200,
                max_depth=15,
                min_samples_split=5,
                random_state=42,
                n_jobs=-1
            ),
            'Gradient Boosting': GradientBoostingRegressor(
                n_estimators=200,
                max_depth=5,
                learning_rate=0.1,
                random_state=42
            ),
            'Linear Regression': LinearRegression()
        }
        
        results = {}
        
        for name, model in models_config.items():
            # Train
            model.fit(X_train, y_train)
            self.models[name] = model
            
            # Predict
            y_pred_train = model.predict(X_train)
            y_pred_test = model.predict(X_test)
            
            # Calculate metrics
            results[name] = {
                'model': model,
                'y_train': y_train,
                'y_test': y_test,
                'y_pred_train': y_pred_train,
                'y_pred_test': y_pred_test,
                'dates_train': dates_train,
                'dates_test': dates_test,
                'train_r2': r2_score(y_train, y_pred_train),
                'test_r2': r2_score(y_test, y_pred_test),
                'train_mae': mean_absolute_error(y_train, y_pred_train),
                'test_mae': mean_absolute_error(y_test, y_pred_test),
                'test_mse': mean_squared_error(y_test, y_pred_test),
                'mape': np.mean(np.abs((y_test - y_pred_test) / y_test)) * 100
            }
        
        # Find best model
        best_model_name = max(results.keys(), key=lambda k: results[k]['test_r2'])
        results['best_model'] = best_model_name
        results['feature_columns'] = available_features
        
        return results
    
    def predict_multiple_days(self, df, days=7):
        """Predict multiple days ahead"""
        best_model = self.models.get('Random Forest')
        if not best_model:
            return []
        
        feature_columns = self.get_feature_columns()
        available_features = [col for col in feature_columns if col in df.columns]
        
        predictions = []
        current_data = df.copy()
        
        for day in range(days):
            last_row = current_data[available_features].iloc[-1:].values
            next_pred = best_model.predict(last_row)[0]
            predictions.append({
                'day': day + 1,
                'prediction': float(next_pred),
                'date': (datetime.now() + timedelta(days=day+1)).strftime('%Y-%m-%d')
            })
        
        return predictions
    
    def create_advanced_charts(self, results, df):
        """Create comprehensive charts with subplots"""
        best_model = results['best_model']
        best_results = results[best_model]
        
        # Create subplots
        fig = make_subplots(
            rows=4, cols=1,
            subplot_titles=(
                f'{self.ticker} - Actual vs Predicted Prices',
                'Volume Analysis',
                'Technical Indicators (RSI & MACD)',
                'Model Comparison'
            ),
            vertical_spacing=0.08,
            row_heights=[0.4, 0.2, 0.2, 0.2]
        )
        
        # 1. Price Prediction Chart
        all_dates = pd.concat([best_results['dates_train'], best_results['dates_test']]).reset_index(drop=True)
        y_actual = pd.concat([best_results['y_train'], best_results['y_test']]).reset_index(drop=True)
        y_pred = np.concatenate([best_results['y_pred_train'], best_results['y_pred_test']])
        
        fig.add_trace(
            go.Scatter(x=all_dates, y=y_actual, name='Actual', line=dict(color='blue', width=2)),
            row=1, col=1
        )
        fig.add_trace(
            go.Scatter(x=all_dates, y=y_pred, name='Predicted', line=dict(color='red', width=2, dash='dash')),
            row=1, col=1
        )
        
        # 2. Volume Chart
        fig.add_trace(
            go.Bar(x=df['Date'], y=df['Volume'], name='Volume', marker_color='lightblue'),
            row=2, col=1
        )
        
        # 3. RSI
        if 'RSI' in df.columns:
            fig.add_trace(
                go.Scatter(x=df['Date'], y=df['RSI'], name='RSI', line=dict(color='purple')),
                row=3, col=1
            )
            fig.add_hline(y=70, line_dash="dash", line_color="red", row=3, col=1)
            fig.add_hline(y=30, line_dash="dash", line_color="green", row=3, col=1)
        
        # 4. Model Comparison
        model_names = [k for k in results.keys() if k not in ['best_model', 'feature_columns']]
        test_r2_scores = [results[k]['test_r2'] for k in model_names]
        
        fig.add_trace(
            go.Bar(x=model_names, y=test_r2_scores, name='R² Score', marker_color='green'),
            row=4, col=1
        )
        
        # Update layout
        fig.update_layout(height=1400, showlegend=True, title_text=f"{self.ticker} - Comprehensive Analysis")
        fig.update_xaxes(title_text="Date", row=1, col=1)
        fig.update_yaxes(title_text="Price ($)", row=1, col=1)
        fig.update_yaxes(title_text="Volume", row=2, col=1)
        fig.update_yaxes(title_text="RSI", row=3, col=1)
        fig.update_yaxes(title_text="R² Score", row=4, col=1)
        
        return json.dumps(fig, cls=plotly.utils.PlotlyJSONEncoder)
    
    def calculate_risk_metrics(self, df):
        """Calculate risk and performance metrics"""
        returns = df['Close'].pct_change().dropna()
        
        metrics = {
            'volatility': float(returns.std() * np.sqrt(252) * 100),  # Annualized
            'sharpe_ratio': float((returns.mean() / returns.std()) * np.sqrt(252)) if returns.std() > 0 else 0,
            'max_drawdown': float(((df['Close'] - df['Close'].cummax()) / df['Close'].cummax()).min() * 100),
            'current_vs_52w_high': float((df['Close'].iloc[-1] / df['High'].max() - 1) * 100),
            'current_vs_52w_low': float((df['Close'].iloc[-1] / df['Low'].min() - 1) * 100),
        }
        
        return metrics
    
    def train_and_predict(self, days=730):
        """Complete pipeline with advanced features"""
        # Fetch data
        self.fetch_data(days=days)
        
        # Prepare features
        df = self.prepare_features()
        
        # Train multiple models
        results = self.train_multiple_models(df)
        
        # Get best model
        best_model_name = results['best_model']
        best_model = self.models[best_model_name]
        
        # Predict next day
        feature_columns = results['feature_columns']
        last_row = df[feature_columns].iloc[-1:].values
        next_day_prediction = best_model.predict(last_row)[0]
        
        # Predict multiple days
        multi_day_predictions = self.predict_multiple_days(df, days=7)
        
        # Create charts
        plot_json = self.create_advanced_charts(results, df)
        
        # Calculate risk metrics
        risk_metrics = self.calculate_risk_metrics(df)
        
        # Get current price
        current_price = self.data['Close'].iloc[-1]
        
        # Prepare model comparison
        model_comparison = []
        for name in results.keys():
            if name not in ['best_model', 'feature_columns']:
                model_comparison.append({
                    'name': name,
                    'r2_score': float(results[name]['test_r2']),
                    'mae': float(results[name]['test_mae']),
                    'accuracy': float(100 - results[name]['mape'])
                })
        
        return {
            'ticker': self.ticker,
            'company_info': self.company_info,
            'current_price': float(current_price),
            'next_day_prediction': float(next_day_prediction),
            'multi_day_predictions': multi_day_predictions,
            'price_change': float(next_day_prediction - current_price),
            'price_change_percent': float((next_day_prediction - current_price) / current_price * 100),
            'best_model': best_model_name,
            'model_comparison': model_comparison,
            'risk_metrics': risk_metrics,
            'plot': plot_json,
            'data_points': len(df),
            'last_date': str(self.data.index[-1].date()),
            'features_used': len(feature_columns)
        }