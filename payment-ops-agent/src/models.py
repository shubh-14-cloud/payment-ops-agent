"""
Pydantic models for type safety and validation.
"""
from pydantic import BaseModel, Field
from typing import Optional, Dict, Any, List
from datetime import datetime
from enum import Enum

class PaymentMethod(str, Enum):
    CARD = "CARD"
    UPI = "UPI"
    NET_BANKING = "NET_BANKING"
    WALLET = "WALLET"

class TransactionStatus(str, Enum):
    SUCCESS = "SUCCESS"
    FAILURE = "FAILURE"
    PENDING = "PENDING"

class Transaction(BaseModel):
    """Individual payment transaction"""
    transaction_id: str
    timestamp: datetime
    amount: float
    payment_method: PaymentMethod
    bank: str
    status: TransactionStatus
    time_taken: float  # seconds
    error_code: Optional[str] = None

class Metrics(BaseModel):
    """Aggregated metrics"""
    success_rate: float = Field(ge=0, le=100)
    avg_latency: float = Field(ge=0)
    total_transactions: int
    failure_count: int
    timestamp: datetime
    metrics_by_bank: Dict[str, Dict[str, float]] = {}
    metrics_by_method: Dict[str, Dict[str, float]] = {}

class AnomalyType(str, Enum):
    LATENCY_SPIKE = "LATENCY_SPIKE"
    FAILURE_STORM = "FAILURE_STORM"
    BANK_OUTAGE = "BANK_OUTAGE"
    METHOD_DEGRADATION = "METHOD_DEGRADATION"
    NONE = "NONE"

class Diagnosis(BaseModel):
    """LLM diagnosis output"""
    anomaly_type: AnomalyType
    hypothesis: str
    confidence_score: int = Field(ge=0, le=100)
    affected_entities: List[str]
    recommended_action: str
    action_risk_level: str

class AnomalyReport(BaseModel):
    """Output from ML Anomaly Detector"""
    anomaly_score: float = Field(ge=0.0, le=1.0, description="Probability of anomaly (0-1)")
    is_anomalous: bool = Field(description="Binary classification")
    contributing_features: Dict[str, float] = Field(description="Feature importance scores")
    detection_method: str = Field(description="Which ML model detected it")
    timestamp: datetime
    confidence_level: str = Field(description="LOW|MEDIUM|HIGH based on score")
    
    @property
    def confidence_percentage(self) -> int:
        """Convert score to percentage"""
        return int(self.anomaly_score * 100)

class MLSignal(BaseModel):
    """ML model's assessment passed to LLM"""
    anomaly_detected: bool
    anomaly_score: float
    top_features: List[str]
    detection_timestamp: datetime
    model_version: str

class AgentState(BaseModel):
    """State object passed through LangGraph nodes"""
    current_metrics: Optional[Metrics] = None
    recent_transactions: List[Transaction] = []
    
    # ML Layer
    ml_signal: Optional[MLSignal] = None
    anomaly_report: Optional[AnomalyReport] = None
    
    # LLM Layer
    anomaly_detected: bool = False
    diagnosis: Optional[Diagnosis] = None
    proposed_action: Optional[str] = None
    action_parameters: Dict[str, Any] = {}
    
    # Control Flow
    human_approval_required: bool = False
    human_approved: Optional[bool] = None
    execution_result: Optional[str] = None
    iteration_count: int = 0

class IncidentMemory(BaseModel):
    """Memory of past incidents for learning"""
    timestamp: datetime
    issue_type: str
    issue_description: str
    action_taken: str
    outcome: str
    success: bool
    confidence_score: int