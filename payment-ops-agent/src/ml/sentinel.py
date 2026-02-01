"""
Sentinel ML Model: IsolationForest-based anomaly detector.
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
import joblib
from pathlib import Path
from datetime import datetime
from typing import Dict, Optional

from src.ml.base import AnomalyDetector
from src.ml.features import TransactionFeatureEngine
from src.models import AnomalyReport

class SentinelModel(AnomalyDetector):
    """IsolationForest-based anomaly detector"""
    
    def __init__(
        self, 
        contamination: float = 0.05,
        n_estimators: int = 100,
        random_state: int = 42
    ):
        self.contamination = contamination
        self.n_estimators = n_estimators
        self.random_state = random_state
        
        self.model = IsolationForest(
            contamination=contamination,
            n_estimators=n_estimators,
            random_state=random_state,
            n_jobs=-1
        )
        
        self.scaler = StandardScaler()
        self.feature_engine = TransactionFeatureEngine()
        self.is_fitted = False
        self._version = "1.0.0"
        self.feature_importance_: Optional[Dict[str, float]] = None
    
    def fit(self, data: pd.DataFrame) -> None:
        """Train on historical NORMAL transactions"""
        print(f"[SENTINEL] Training on {len(data)} normal transactions...")
        
        features_df = self.feature_engine.extract_features(data)
        
        if len(features_df) == 0:
            raise ValueError("No features extracted from training data")
        
        self.feature_engine.update_baseline(data)
        X = self.scaler.fit_transform(features_df)
        self.model.fit(X)
        self.is_fitted = True
        self._calculate_feature_importance(features_df)
        
        print(f"[SENTINEL] Training complete. Model ready.")
    
    def detect(self, batch: pd.DataFrame) -> AnomalyReport:
        """Detect anomalies in a transaction batch"""
        if not self.is_fitted:
            return self._heuristic_detect(batch)
        
        features_df = self.feature_engine.extract_features(batch)
        
        if len(features_df) == 0:
            return AnomalyReport(
                anomaly_score=0.0,
                is_anomalous=False,
                contributing_features={},
                detection_method="sentinel_v1",
                timestamp=datetime.now(),
                confidence_level="LOW"
            )
        
        X = self.scaler.transform(features_df)
        raw_score = self.model.decision_function(X)[0]
        prediction = self.model.predict(X)[0]
        
        anomaly_score = 1 / (1 + np.exp(raw_score))
        
        if anomaly_score >= 0.8:
            confidence = "HIGH"
        elif anomaly_score >= 0.5:
            confidence = "MEDIUM"
        else:
            confidence = "LOW"
        
        contributing_features = self._get_contributing_features(features_df)
        
        return AnomalyReport(
            anomaly_score=float(anomaly_score),
            is_anomalous=bool(prediction == -1),
            contributing_features=contributing_features,
            detection_method=f"sentinel_v{self._version}",
            timestamp=datetime.now(),
            confidence_level=confidence
        )
    
    def _get_contributing_features(self, features_df: pd.DataFrame) -> Dict[str, float]:
        """Identify which features contributed most to anomaly detection"""
        if self.feature_importance_ is None:
            return {}
        
        current_values = features_df.iloc[0].to_dict()
        contributions = {}
        
        for feature, importance in self.feature_importance_.items():
            if feature in current_values:
                contributions[feature] = float(importance * abs(current_values[feature]))
        
        sorted_contrib = sorted(contributions.items(), key=lambda x: x[1], reverse=True)
        return dict(sorted_contrib[:5])
    
    def _calculate_feature_importance(self, features_df: pd.DataFrame) -> None:
        """Calculate feature importance using mean absolute deviation"""
        importance = {}
        for col in features_df.columns:
            importance[col] = float(features_df[col].std())
        
        total = sum(importance.values())
        self.feature_importance_ = {
            k: v / (total + 1e-10) for k, v in importance.items()
        }
    
    def _heuristic_detect(self, batch: pd.DataFrame) -> AnomalyReport:
        """Fallback heuristic detection if model isn't trained"""
        features_df = self.feature_engine.extract_features(batch)
        
        if len(features_df) == 0:
            return AnomalyReport(
                anomaly_score=0.0,
                is_anomalous=False,
                contributing_features={},
                detection_method="heuristic_fallback",
                timestamp=datetime.now(),
                confidence_level="LOW"
            )
        
        features = features_df.iloc[0].to_dict()
        score = 0.0
        
        if features.get('success_rate', 100) < 85:
            score += 0.3
        if features.get('avg_latency', 0) > 3.0:
            score += 0.3
        if features.get('max_failure_burst', 0) > 5:
            score += 0.2
        if features.get('max_bank_failure_rate', 0) > 0.2:
            score += 0.2
        
        return AnomalyReport(
            anomaly_score=min(score, 1.0),
            is_anomalous=score > 0.5,
            contributing_features=features,
            detection_method="heuristic_fallback",
            timestamp=datetime.now(),
            confidence_level="MEDIUM" if score > 0.5 else "LOW"
        )
    
    def get_feature_importance(self) -> Dict[str, float]:
        """Get feature importance scores"""
        return self.feature_importance_ or {}
    
    def save(self, path: str) -> None:
        """Persist model to disk"""
        save_path = Path(path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        
        model_data = {
            'model': self.model,
            'scaler': self.scaler,
            'feature_engine': self.feature_engine,
            'feature_importance': self.feature_importance_,
            'version': self._version,
            'is_fitted': self.is_fitted
        }
        
        joblib.dump(model_data, save_path)
        print(f"[SENTINEL] Model saved to {save_path}")
    
    def load(self, path: str) -> None:
        """Load model from disk"""
        load_path = Path(path)
        
        if not load_path.exists():
            print(f"[SENTINEL] No model found at {load_path}, using untrained model")
            return
        
        model_data = joblib.load(load_path)
        
        self.model = model_data['model']
        self.scaler = model_data['scaler']
        self.feature_engine = model_data['feature_engine']
        self.feature_importance_ = model_data['feature_importance']
        self._version = model_data['version']
        self.is_fitted = model_data['is_fitted']
        
        print(f"[SENTINEL] Model v{self._version} loaded from {load_path}")
    
    @property
    def model_name(self) -> str:
        return "SentinelIsolationForest"
    
    @property
    def version(self) -> str:
        return self._version