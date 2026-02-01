"""
Configuration and thresholds for the payment operations agent.
"""
from dataclasses import dataclass
from typing import Dict

@dataclass
class MonitoringThresholds:
    """Thresholds for anomaly detection"""
    success_rate_min: float = 85.0  # %
    latency_max: float = 3.0  # seconds
    rolling_window: int = 50  # transactions
    ml_wake_threshold: float = 0.4  # ← LOWERED from 0.7 to 0.4
    
@dataclass
class GuardrailConfig:
    """Safety guardrails for autonomous actions"""
    min_confidence_for_auto_fix: int = 80  # 0-100
    high_risk_actions: list = None
    
    def __post_init__(self):
        if self.high_risk_actions is None:
            self.high_risk_actions = [
                "switch_all_traffic",
                "disable_payment_method",
                "change_global_routing"
            ]

@dataclass
class AgentConfig:
    """Agent configuration"""
    llm_model: str = "gemini-2.5-flash"
    temperature: float = 0.0
    max_reasoning_iterations: int = 3

# Payment providers configuration
PAYMENT_PROVIDERS = {
    "HDFC": {"methods": ["CARD", "UPI", "NET_BANKING"], "base_latency": 1.2},
    "ICICI": {"methods": ["CARD", "UPI", "NET_BANKING"], "base_latency": 1.0},
    "SBI": {"methods": ["CARD", "UPI", "NET_BANKING"], "base_latency": 1.5},
    "Paytm": {"methods": ["UPI", "WALLET"], "base_latency": 0.8},
    "Razorpay": {"methods": ["CARD", "UPI", "NET_BANKING", "WALLET"], "base_latency": 1.1},
}

# Risk levels for different actions
ACTION_RISK_LEVELS: Dict[str, str] = {
    "switch_payment_route": "LOW",
    "increase_timeout": "LOW",
    "disable_single_bank": "MEDIUM",
    "disable_payment_method": "HIGH",
    "switch_all_traffic": "HIGH",
}