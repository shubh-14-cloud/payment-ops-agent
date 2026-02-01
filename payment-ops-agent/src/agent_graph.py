"""
LangGraph-based Agent with ML Sentinel Layer.
"""
from dotenv import load_dotenv
from pathlib import Path

# Load environment variables
project_root = Path(__file__).parent.parent
env_path = project_root / '.env'
load_dotenv(dotenv_path=env_path)

import os
from typing import Literal
import pandas as pd
from datetime import datetime
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import StateGraph, END
import json

from src.models import (
    AgentState, Metrics, Diagnosis, AnomalyType, 
    Transaction, IncidentMemory, MLSignal
)
from src.config import (
    MonitoringThresholds, GuardrailConfig, 
    AgentConfig, ACTION_RISK_LEVELS
)
from src.tools import PaymentOperationsTools
from src.ml.sentinel import SentinelModel

# Initialize
monitoring_config = MonitoringThresholds()
guardrail_config = GuardrailConfig()
agent_config = AgentConfig()
tools = PaymentOperationsTools()

# Get API key with fallback
api_key = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
if not api_key:
    env_file_exists = env_path.exists()
    error_msg = "\n" + "="*60 + "\n"
    error_msg += "ERROR: GOOGLE_API_KEY or GEMINI_API_KEY not found!\n"
    error_msg += "="*60 + "\n"
    if env_file_exists:
        error_msg += f"Found .env file at: {env_path}\n"
        error_msg += "But GOOGLE_API_KEY is not set in it.\n"
    else:
        error_msg += f".env file not found at: {env_path}\n"
        error_msg += "Please create a .env file with:\n"
        error_msg += "  GOOGLE_API_KEY=your-api-key-here\n"
    error_msg += "\nGet your API key from: https://aistudio.google.com/apikey\n"
    error_msg += "="*60 + "\n"
    print(error_msg)
    raise ValueError("GOOGLE_API_KEY or GEMINI_API_KEY must be set to use Gemini API")

llm = ChatGoogleGenerativeAI(
    model=agent_config.llm_model,
    temperature=agent_config.temperature,
    api_key=api_key
)

sentinel = SentinelModel(contamination=0.05, n_estimators=100)
MODEL_PATH = Path("data/models/sentinel_v1.pkl")

try:
    sentinel.load(str(MODEL_PATH))
except:
    print("[AGENT] No pre-trained sentinel found. Will use heuristics.")


def ml_sentinel_node(state: AgentState) -> AgentState:
    """NODE 1: ML Sentinel (Fast Pre-Filter) with Statistical Fallback"""
    print("\n🤖 [ML SENTINEL] Running anomaly detection model...")
    
    if not state.recent_transactions:
        state.ml_signal = None
        state.anomaly_detected = False
        return state
    
    df = pd.DataFrame([txn.model_dump() for txn in state.recent_transactions])
    anomaly_report = sentinel.detect(df)
    state.anomaly_report = anomaly_report
    
    # ===== STATISTICAL FALLBACK: Check for obvious anomalies =====
    success_rate = (df['status'] == 'SUCCESS').sum() / len(df) * 100
    avg_latency = df['time_taken'].mean()
    
    # Check bank-specific failures
    bank_failures = {}
    for bank in df['bank'].unique():
        bank_df = df[df['bank'] == bank]
        bank_success = (bank_df['status'] == 'SUCCESS').sum() / len(bank_df) * 100
        if bank_success < 50:  # Any bank with <50% success is failing
            bank_failures[bank] = bank_success
    
    # Check method-specific failures
    method_failures = {}
    for method in df['payment_method'].unique():
        method_df = df[df['payment_method'] == method]
        method_success = (method_df['status'] == 'SUCCESS').sum() / len(method_df) * 100
        if method_success < 50:  # Any method with <50% success is failing
            method_failures[method] = method_success
    
    # Determine if this is a statistical anomaly
    statistical_anomaly = (
        success_rate < monitoring_config.success_rate_min or
        avg_latency > monitoring_config.latency_max or
        len(bank_failures) > 0 or
        len(method_failures) > 0
    )
    
    # Override ML score if statistics show clear anomaly
    if statistical_anomaly:
        print(f"   ⚠️  STATISTICAL OVERRIDE TRIGGERED:")
        print(f"      Success Rate: {success_rate:.1f}% (threshold: {monitoring_config.success_rate_min}%)")
        print(f"      Avg Latency: {avg_latency:.2f}s (threshold: {monitoring_config.latency_max}s)")
        if bank_failures:
            print(f"      Failed Banks: {bank_failures}")
        if method_failures:
            print(f"      Failed Methods: {method_failures}")
        
        # Boost anomaly score to ensure LLM wakes up
        anomaly_report.anomaly_score = max(anomaly_report.anomaly_score, 0.85)
        anomaly_report.is_anomalous = True
        anomaly_report.confidence_level = "HIGH"
    
    # Create ML signal for LLM
    state.ml_signal = MLSignal(
        anomaly_detected=anomaly_report.is_anomalous,
        anomaly_score=anomaly_report.anomaly_score,
        top_features=list(anomaly_report.contributing_features.keys())[:3],
        detection_timestamp=anomaly_report.timestamp,
        model_version=sentinel.version
    )
    
    print(f"   Anomaly Score: {anomaly_report.anomaly_score:.3f}")
    print(f"   Classification: {'⚠️ ANOMALOUS' if anomaly_report.is_anomalous else '✅ NORMAL'}")
    print(f"   Confidence: {anomaly_report.confidence_level}")
    print(f"   Top Features: {state.ml_signal.top_features}")
    
    WAKE_THRESHOLD = monitoring_config.ml_wake_threshold
    
    if anomaly_report.anomaly_score > WAKE_THRESHOLD:
        state.anomaly_detected = True
        print(f"   🚨 Score {anomaly_report.anomaly_score:.2f} > {WAKE_THRESHOLD} → Waking LLM")
    else:
        state.anomaly_detected = False
        print(f"   ✅ Score {anomaly_report.anomaly_score:.2f} ≤ {WAKE_THRESHOLD} → No LLM needed")
    
    return state

def monitor_node(state: AgentState) -> AgentState:
    """NODE 2: Monitor (Statistical Aggregation)"""
    print("\n📊 [MONITOR] Computing statistical metrics...")
    
    if not state.recent_transactions:
        return state
    
    df = pd.DataFrame([txn.model_dump() for txn in state.recent_transactions])
    window_size = min(monitoring_config.rolling_window, len(df))
    recent_df = df.tail(window_size)
    
    success_rate = (
        recent_df['status'].value_counts().get('SUCCESS', 0) / len(recent_df) * 100
    )
    avg_latency = recent_df['time_taken'].mean()
    
    metrics_by_bank = {}
    for bank in recent_df['bank'].unique():
        bank_df = recent_df[recent_df['bank'] == bank]
        metrics_by_bank[bank] = {
            "success_rate": (
                bank_df['status'].value_counts().get('SUCCESS', 0) / len(bank_df) * 100
            ),
            "avg_latency": bank_df['time_taken'].mean(),
            "transaction_count": len(bank_df)
        }
    
    metrics_by_method = {}
    for method in recent_df['payment_method'].unique():
        method_df = recent_df[recent_df['payment_method'] == method]
        metrics_by_method[method] = {
            "success_rate": (
                method_df['status'].value_counts().get('SUCCESS', 0) / len(method_df) * 100
            ),
            "avg_latency": method_df['time_taken'].mean(),
            "transaction_count": len(method_df)
        }
    
    metrics = Metrics(
        success_rate=round(success_rate, 2),
        avg_latency=round(avg_latency, 3),
        total_transactions=len(recent_df),
        failure_count=len(recent_df[recent_df['status'] == 'FAILURE']),
        timestamp=datetime.now(),
        metrics_by_bank=metrics_by_bank,
        metrics_by_method=metrics_by_method
    )
    
    state.current_metrics = metrics
    
    print(f"   Success Rate: {success_rate:.2f}%")
    print(f"   Avg Latency: {avg_latency:.3f}s")
    
    return state


def diagnose_node(state: AgentState) -> AgentState:
    """NODE 3: Diagnose (LLM Deep Reasoning)"""
    print("\n🧠 [DIAGNOSE] Running LLM analysis with ML insights...")
    
    if not state.current_metrics or not state.ml_signal:
        return state
    
    past_incidents = tools.fetch_past_incidents(limit=5)
    
    system_prompt = """You are an expert payment operations analyst with access to ML anomaly detection signals.

You receive:
1. ML Model's Assessment (fast, pattern-based)
2. Statistical Metrics (aggregated data)
3. Historical Incidents (learning from past)

Your job is to:
- Synthesize ML insights with domain knowledge
- Provide deeper context than the ML model can
- Distinguish between different anomaly types
- Recommend precise actions

The ML model has flagged an anomaly. Now determine:
1. What TYPE of anomaly (LATENCY_SPIKE, FAILURE_STORM, BANK_OUTAGE, METHOD_DEGRADATION)
2. WHY it's happening (root cause hypothesis)
3. WHICH entities are affected
4. WHAT action to take
5. Your CONFIDENCE (0-100) - Consider the ML score as a starting point

Return JSON format:
{
    "anomaly_type": "LATENCY_SPIKE|FAILURE_STORM|BANK_OUTAGE|METHOD_DEGRADATION",
    "hypothesis": "detailed root cause explanation",
    "confidence_score": 85,
    "affected_entities": ["HDFC", "UPI"],
    "recommended_action": "specific action"
}"""
    
    metrics_summary = f"""
ML SENTINEL ASSESSMENT:
- Anomaly Score: {state.ml_signal.anomaly_score:.3f} (0=normal, 1=anomalous)
- Classification: {'ANOMALOUS' if state.ml_signal.anomaly_detected else 'NORMAL'}
- Top Contributing Features: {', '.join(state.ml_signal.top_features)}
- Model Version: {state.ml_signal.model_version}

STATISTICAL METRICS:
- Overall Success Rate: {state.current_metrics.success_rate}%
- Overall Avg Latency: {state.current_metrics.avg_latency}s
- Total Transactions: {state.current_metrics.total_transactions}
- Failures: {state.current_metrics.failure_count}

Metrics by Bank:
{json.dumps(state.current_metrics.metrics_by_bank, indent=2)}

Metrics by Payment Method:
{json.dumps(state.current_metrics.metrics_by_method, indent=2)}

ML Feature Contributions:
{json.dumps(state.anomaly_report.contributing_features if state.anomaly_report else {}, indent=2)}

Past Similar Incidents:
{json.dumps(past_incidents, indent=2, default=str)}

TASK: The ML model scored this as {state.ml_signal.anomaly_score:.2f} anomalous. 
Analyze the data and provide your expert diagnosis.
"""
    
    messages = [
        SystemMessage(content=system_prompt),
        HumanMessage(content=metrics_summary)
    ]
    
    response = llm.invoke(messages)
    
    try:
        response_text = response.content
        start_idx = response_text.find('{')
        end_idx = response_text.rfind('}') + 1
        json_str = response_text[start_idx:end_idx]
        diagnosis_data = json.loads(json_str)
        
        action = diagnosis_data.get("recommended_action", "")
        risk_level = "MEDIUM"
        
        for action_pattern, risk in ACTION_RISK_LEVELS.items():
            if action_pattern.lower() in action.lower():
                risk_level = risk
                break
        
        diagnosis = Diagnosis(
            anomaly_type=AnomalyType(diagnosis_data["anomaly_type"]),
            hypothesis=diagnosis_data["hypothesis"],
            confidence_score=diagnosis_data["confidence_score"],
            affected_entities=diagnosis_data["affected_entities"],
            recommended_action=diagnosis_data["recommended_action"],
            action_risk_level=risk_level
        )
        
        state.diagnosis = diagnosis
        
        print(f"   Diagnosis: {diagnosis.anomaly_type.value}")
        print(f"   Hypothesis: {diagnosis.hypothesis}")
        print(f"   LLM Confidence: {diagnosis.confidence_score}%")
        print(f"   Action: {diagnosis.recommended_action}")
        
    except Exception as e:
        print(f"   ❌ Error parsing diagnosis: {e}")
        
        state.diagnosis = Diagnosis(
            anomaly_type=AnomalyType.NONE,
            hypothesis="Unable to diagnose",
            confidence_score=0,
            affected_entities=[],
            recommended_action="Manual investigation required",
            action_risk_level="HIGH"
        )
    
    return state


def guardrail_check_node(state: AgentState) -> AgentState:
    """NODE 4: Guardrail Check"""
    print("\n🛡️  [GUARDRAIL] Evaluating safety constraints...")
    
    if not state.diagnosis:
        state.human_approval_required = True
        return state
    
    diagnosis = state.diagnosis
    confidence_ok = diagnosis.confidence_score >= guardrail_config.min_confidence_for_auto_fix
    risk_ok = diagnosis.action_risk_level == "LOW"
    
    if confidence_ok and risk_ok:
        state.human_approval_required = False
        state.proposed_action = diagnosis.recommended_action
        print(f"✅ Auto-fix approved")
    else:
        state.human_approval_required = True
        state.proposed_action = diagnosis.recommended_action
        print(f"⏸️  Human approval required")
    
    return state


def execute_node(state: AgentState) -> AgentState:
    """NODE 5: Execute"""
    print("\n⚡ [EXECUTE] Taking action...")
    
    if not state.diagnosis or not state.proposed_action:
        state.execution_result = "No action to execute"
        return state
    
    diagnosis = state.diagnosis
    result = None
    
    if "switch" in state.proposed_action.lower() and diagnosis.affected_entities:
        affected_bank = diagnosis.affected_entities[0]
        current_metrics = state.current_metrics.metrics_by_bank
        backup_bank = None
        
        for bank, metrics in current_metrics.items():
            if bank != affected_bank and metrics['success_rate'] > 95.0:
                backup_bank = bank
                break
        
        if backup_bank:
            result = tools.switch_payment_route(
                from_bank=affected_bank,
                to_bank=backup_bank,
                reason=diagnosis.hypothesis,
                traffic_percentage=100
            )
        else:
            result = {"success": False, "error": "No healthy backup bank"}
    
    elif "timeout" in state.proposed_action.lower() and diagnosis.affected_entities:
        affected_bank = diagnosis.affected_entities[0]
        result = tools.increase_timeout(bank=affected_bank, new_timeout=6.0)
    
    else:
        result = {"success": False, "error": "Action not recognized"}
    
    state.execution_result = json.dumps(result, indent=2)
    
    if result and result.get("success"):
        print(f"✅ Action executed successfully")
    else:
        print(f"❌ Action failed")
    
    return state


def learn_node(state: AgentState) -> AgentState:
    """NODE 6: Learn"""
    print("\n📚 [LEARN] Saving incident to memory...")
    
    if not state.diagnosis or not state.execution_result:
        return state
    
    try:
        result = json.loads(state.execution_result)
        success = result.get("success", False)
    except:
        success = False
    
    incident = IncidentMemory(
        timestamp=datetime.now(),
        issue_type=state.diagnosis.anomaly_type.value,
        issue_description=state.diagnosis.hypothesis,
        action_taken=state.proposed_action or "No action",
        outcome=state.execution_result,
        success=success,
        confidence_score=state.diagnosis.confidence_score
    )
    
    saved = tools.save_incident_to_memory(incident)
    
    if saved:
        print("✅ Incident saved to memory")
    
    return state


def should_analyze_with_llm(state: AgentState) -> Literal["monitor", "end"]:
    """Router: Should we wake the LLM?"""
    return "monitor" if state.anomaly_detected else "end"


def should_diagnose(state: AgentState) -> Literal["diagnose", "end"]:
    """Router: Proceed to LLM diagnosis?"""
    return "diagnose" if state.anomaly_detected else "end"


def should_execute(state: AgentState) -> Literal["execute", "wait_approval", "end"]:
    """Router: Execute or wait?"""
    if not state.diagnosis:
        return "end"
    
    if state.human_approval_required:
        if state.human_approved is True:
            return "execute"
        elif state.human_approved is False:
            return "end"
        else:
            return "wait_approval"
    else:
        return "execute"


def create_agent_graph():
    """Create the ML-augmented LangGraph workflow"""
    workflow = StateGraph(AgentState)
    
    workflow.add_node("ml_sentinel", ml_sentinel_node)
    workflow.add_node("monitor", monitor_node)
    workflow.add_node("diagnose", diagnose_node)
    workflow.add_node("guardrail_check", guardrail_check_node)
    workflow.add_node("execute", execute_node)
    workflow.add_node("learn", learn_node)
    workflow.add_node("wait_approval", lambda state: state)
    
    workflow.set_entry_point("ml_sentinel")
    
    workflow.add_conditional_edges(
        "ml_sentinel",
        should_analyze_with_llm,
        {"monitor": "monitor", "end": END}
    )
    
    workflow.add_conditional_edges(
        "monitor",
        should_diagnose,
        {"diagnose": "diagnose", "end": END}
    )
    
    workflow.add_edge("diagnose", "guardrail_check")
    
    workflow.add_conditional_edges(
        "guardrail_check",
        should_execute,
        {"execute": "execute", "wait_approval": "wait_approval", "end": END}
    )
    
    workflow.add_edge("execute", "learn")
    workflow.add_edge("learn", END)
    
    return workflow.compile()


agent_graph = create_agent_graph()


def run_agent(transactions: list) -> AgentState:
    """Run the ML-augmented agent"""
    initial_state = AgentState(
        recent_transactions=transactions,
        anomaly_detected=False,
        iteration_count=0
    )
    
    final_state = agent_graph.invoke(initial_state)
    return final_state