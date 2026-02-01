"""
Feature engineering for anomaly detection.
"""
import pandas as pd
import numpy as np
from typing import Dict, List

class TransactionFeatureEngine:
    """Extract intelligent features from transaction streams"""
    
    def __init__(self, window_size: int = 50):
        self.window_size = window_size
        self.baseline_stats: Dict[str, float] = {}
    
    def extract_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Extract anomaly detection features"""
        if len(df) == 0:
            return pd.DataFrame()
        
        features = {}
        
        # Basic statistics
        features['success_rate'] = (df['status'] == 'SUCCESS').mean()
        features['failure_rate'] = 1 - features['success_rate']
        features['avg_latency'] = df['time_taken'].mean()
        features['std_latency'] = df['time_taken'].std()
        features['max_latency'] = df['time_taken'].max()
        features['min_latency'] = df['time_taken'].min()
        
        # Distributional drift
        features['latency_skew'] = df['time_taken'].skew()
        features['latency_kurtosis'] = df['time_taken'].kurtosis()
        
        if 'avg_latency' in self.baseline_stats:
            features['latency_drift_zscore'] = (
                (features['avg_latency'] - self.baseline_stats['avg_latency']) 
                / (self.baseline_stats.get('std_latency', 1.0) + 1e-6)
            )
        else:
            features['latency_drift_zscore'] = 0.0
        
        # Temporal patterns
        if 'timestamp' in df.columns:
            df['hour'] = pd.to_datetime(df['timestamp']).dt.hour
            features['hour_of_day'] = df['hour'].mode()[0] if len(df['hour'].mode()) > 0 else 12
            features['is_peak_hour'] = 1.0 if 9 <= features['hour_of_day'] <= 17 else 0.0
        
        # Failure clustering
        if 'status' in df.columns:
            failures = (df['status'] == 'FAILURE').astype(int)
            failure_runs = failures.groupby((failures != failures.shift()).cumsum()).sum()
            features['max_failure_burst'] = failure_runs.max() if len(failure_runs) > 0 else 0
            features['avg_failure_burst'] = failure_runs.mean() if len(failure_runs) > 0 else 0
        
        # Entity-specific metrics
        if 'bank' in df.columns and 'status' in df.columns:
            bank_failure_rates = df.groupby('bank')['status'].apply(
                lambda x: (x == 'FAILURE').mean()
            )
            features['max_bank_failure_rate'] = bank_failure_rates.max()
            features['bank_failure_entropy'] = self._entropy(bank_failure_rates.values)
        
        if 'payment_method' in df.columns and 'status' in df.columns:
            method_failure_rates = df.groupby('payment_method')['status'].apply(
                lambda x: (x == 'FAILURE').mean()
            )
            features['max_method_failure_rate'] = method_failure_rates.max()
        
        # Latency patterns
        if 'status' in df.columns:
            success_latency = df[df['status'] == 'SUCCESS']['time_taken'].mean()
            failure_latency = df[df['status'] == 'FAILURE']['time_taken'].mean()
            features['success_latency'] = success_latency if not pd.isna(success_latency) else 0
            features['failure_latency'] = failure_latency if not pd.isna(failure_latency) else 0
            features['latency_success_vs_failure_ratio'] = (
                success_latency / (failure_latency + 1e-6) if not pd.isna(failure_latency) else 1.0
            )
        
        # Rolling window comparisons
        if len(df) >= self.window_size:
            current = df.tail(self.window_size // 2)
            previous = df.head(self.window_size // 2)
            
            features['success_rate_delta'] = (
                (current['status'] == 'SUCCESS').mean() - 
                (previous['status'] == 'SUCCESS').mean()
            )
            features['latency_delta'] = (
                current['time_taken'].mean() - previous['time_taken'].mean()
            )
        else:
            features['success_rate_delta'] = 0.0
            features['latency_delta'] = 0.0
        
        # Transaction volume metrics
        features['transaction_count'] = len(df)
        features['unique_banks'] = df['bank'].nunique() if 'bank' in df.columns else 0
        features['unique_methods'] = df['payment_method'].nunique() if 'payment_method' in df.columns else 0
        
        return pd.DataFrame([features])
    
    def update_baseline(self, df: pd.DataFrame) -> None:
        """Update baseline statistics from normal operation data"""
        self.baseline_stats = {
            'avg_latency': df['time_taken'].mean(),
            'std_latency': df['time_taken'].std(),
            'success_rate': (df['status'] == 'SUCCESS').mean(),
        }
    
    def _entropy(self, values: np.ndarray) -> float:
        """Calculate Shannon entropy"""
        values = values[values > 0]
        if len(values) == 0:
            return 0.0
        probs = values / values.sum()
        return -np.sum(probs * np.log2(probs + 1e-10))
    
    def get_feature_names(self) -> List[str]:
        """Return list of all feature names"""
        return [
            'success_rate', 'failure_rate', 'avg_latency', 'std_latency',
            'max_latency', 'min_latency', 'latency_skew', 'latency_kurtosis',
            'latency_drift_zscore', 'hour_of_day', 'is_peak_hour',
            'max_failure_burst', 'avg_failure_burst', 'max_bank_failure_rate',
            'bank_failure_entropy', 'max_method_failure_rate',
            'success_latency', 'failure_latency', 'latency_success_vs_failure_ratio',
            'success_rate_delta', 'latency_delta', 'transaction_count',
            'unique_banks', 'unique_methods'
        ]