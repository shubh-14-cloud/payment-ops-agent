"""
Abstract Base Class for Anomaly Detectors.
"""
from abc import ABC, abstractmethod
import pandas as pd
from typing import Dict
from src.models import AnomalyReport

class AnomalyDetector(ABC):
    """Base interface for all anomaly detection models"""
    
    @abstractmethod
    def fit(self, data: pd.DataFrame) -> None:
        """Train the model on historical normal data"""
        pass
    
    @abstractmethod
    def detect(self, batch: pd.DataFrame) -> AnomalyReport:
        """Detect anomalies in a transaction batch"""
        pass
    
    @abstractmethod
    def get_feature_importance(self) -> Dict[str, float]:
        """Get feature importance scores"""
        pass
    
    @abstractmethod
    def save(self, path: str) -> None:
        """Persist model to disk"""
        pass
    
    @abstractmethod
    def load(self, path: str) -> None:
        """Load model from disk"""
        pass
    
    @property
    @abstractmethod
    def model_name(self) -> str:
        """Return the model identifier"""
        pass
    
    @property
    @abstractmethod
    def version(self) -> str:
        """Return the model version"""
        pass