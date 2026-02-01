"""
Streamlit Dashboard: Real-time monitoring and control interface.
"""
import streamlit as st
import pandas as pd
import plotly.graph_objects as go
import time
from datetime import datetime
from collections import deque
import json

from src.simulator import PaymentSimulator
from src.agent_graph import agent_graph, AgentState
from src.models import Transaction

# Page configuration
st.set_page_config(
    page_title="Payment Operations Agent - Alex",
    page_icon="💳",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 1rem;
    }
    .anomaly-alert {
        background-color: #ffebee;
        color: #1a1a1a;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #f44336;
    }
    .anomaly-alert strong {
        color: #c62828;
    }
    .success-alert {
        background-color: #e8f5e9;
        color: #1a1a1a;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #4caf50;
    }
    .success-alert strong {
        color: #2e7d32;
    }
    .thought-bubble {
        background-color: #fff3e0;
        color: #1a1a1a;
        padding: 0.8rem;
        border-radius: 0.5rem;
        margin: 0.5rem 0;
        border-left: 3px solid #ff9800;
    }
    .thought-bubble small {
        color: #666666;
    }
</style>
""", unsafe_allow_html=True)

# Helper function
def safe_get_attr(obj, attr, default=None):
    """Safely get attribute from object or dict"""
    if obj is None:
        return default
    if isinstance(obj, dict):
        return obj.get(attr, default)
    return getattr(obj, attr, default)

# Initialize session state ONCE
if 'initialized' not in st.session_state:
    st.session_state.initialized = True
    st.session_state.simulator = PaymentSimulator(transactions_per_second=10.0)
    st.session_state.transaction_stream = st.session_state.simulator.generate_stream()
    st.session_state.transactions = deque(maxlen=200)
    st.session_state.metrics_history = deque(maxlen=100)
    st.session_state.thought_feed = deque(maxlen=20)
    st.session_state.current_agent_state = None
    st.session_state.awaiting_approval = False
    st.session_state.chaos_active = None
    st.session_state.success_rate = 0.0
    st.session_state.avg_latency = 0.0

# Header
st.markdown('<div class="main-header">🤖 Alex - Autonomous Payment Operations Agent</div>', unsafe_allow_html=True)
st.markdown("**Hybrid ML + LLM Intelligence**")
st.markdown("---")

# Sidebar
with st.sidebar:
    st.header("🎛️ Control Panel")
    
    st.subheader("System Status")
    if st.session_state.chaos_active:
        st.error(f"🔥 CHAOS: {st.session_state.chaos_active}")
    else:
        st.success("✅ Normal Operation")
    
    st.subheader("Chaos Engineering")
    st.caption("Test Alex's reasoning with failure scenarios:")
    
    chaos_scenario = st.selectbox(
        "Select Scenario",
        ["None", "HDFC_LATENCY_SPIKE", "UPI_FAILURE_STORM", "SBI_OUTAGE", "CARD_DEGRADATION"],
        help="HDFC_LATENCY_SPIKE: Slow but working\nUPI_FAILURE_STORM: Method-specific failure\nSBI_OUTAGE: Complete bank failure\nCARD_DEGRADATION: Partial degradation"
    )
    
    chaos_duration = st.slider("Duration (seconds)", 10, 180, 60)
    
    col1, col2 = st.columns(2)
    with col1:
        if st.button("💥 Inject", use_container_width=True):
            if chaos_scenario != "None":
                st.session_state.simulator.inject_chaos(chaos_scenario, chaos_duration)
                st.session_state.chaos_active = chaos_scenario
                st.session_state.thought_feed.append({
                    "timestamp": datetime.now(),
                    "thought": f"🔥 Chaos injected: {chaos_scenario}"
                })
                st.rerun()
    
    with col2:
        if st.button("🛑 Stop", use_container_width=True):
            st.session_state.simulator.chaos.deactivate_scenario()
            st.session_state.chaos_active = None
            st.session_state.thought_feed.append({
                "timestamp": datetime.now(),
                "thought": "✅ Chaos stopped - resuming normal operation"
            })
            st.rerun()
    
    st.markdown("---")
    
    # ML Sentinel Status
    st.subheader("🤖 ML Sentinel")
    agent_state = st.session_state.current_agent_state
    if agent_state:
        ml_signal = safe_get_attr(agent_state, 'ml_signal')
        if ml_signal:
            anomaly_score = safe_get_attr(ml_signal, 'anomaly_score', 0)
            st.metric("Anomaly Score", f"{anomaly_score:.3f}")
            
            # Color code the score
            if anomaly_score > 0.7:
                st.error("🚨 High anomaly detected")
            elif anomaly_score > 0.4:
                st.warning("⚠️ Moderate anomaly")
            else:
                st.success("✅ Normal operation")
            
            st.caption(f"Model: {safe_get_attr(ml_signal, 'model_version', 'N/A')}")
            top_features = safe_get_attr(ml_signal, 'top_features', [])
            if top_features:
                st.caption("**Top Features:**")
                for f in top_features[:3]:
                    st.caption(f"• {f}")
        else:
            st.info("Collecting baseline data...")
    else:
        st.info("Waiting for first analysis...")
    
    st.markdown("---")
    
    # Settings
    st.subheader("⚙️ Settings")
    auto_refresh = st.checkbox("Auto-refresh", value=True, help="Automatically update dashboard")
    refresh_interval = st.slider("Refresh interval (sec)", 2, 10, 5, help="How often to update the dashboard")
    
    st.markdown("---")
    st.caption(f"📊 Transactions collected: {len(st.session_state.transactions)}")
    st.caption(f"🧠 Agent analyses run: {len(st.session_state.thought_feed)}")

# Generate new transactions (more per cycle for faster updates)
for _ in range(10):
    txn = next(st.session_state.transaction_stream)
    st.session_state.transactions.append(txn)

# Run agent analysis more frequently
if len(st.session_state.transactions) >= 50:
    
    recent_txns = list(st.session_state.transactions)[-100:]
    
    # Add analyzing thought periodically
    if len(st.session_state.thought_feed) == 0 or \
       (datetime.now() - st.session_state.thought_feed[-1]["timestamp"]).seconds > 8:
        st.session_state.thought_feed.append({
            "timestamp": datetime.now(),
            "thought": "🔍 Analyzing recent transaction batch..."
        })
    
    # Run agent MORE FREQUENTLY during chaos
    run_condition = (
        st.session_state.chaos_active is not None or  # Always during chaos
        len(st.session_state.transactions) % 20 == 0   # Every 20 normally
    )
    
    if run_condition:
        try:
            if not st.session_state.awaiting_approval:
                
                # Create state
                initial_state = AgentState(recent_transactions=recent_txns)
                
                # DEBUG: Log what we're sending to agent
                debug_df = pd.DataFrame([t.model_dump() for t in recent_txns])
                debug_success = (debug_df['status'] == 'SUCCESS').sum() / len(debug_df) * 100
                
                # Add debug thought
                st.session_state.thought_feed.append({
                    "timestamp": datetime.now(),
                    "thought": f"📊 Batch analysis: {debug_success:.1f}% success ({len(recent_txns)} txns)"
                })
                
                # Run agent
                final_state_raw = agent_graph.invoke(initial_state)
                
                if isinstance(final_state_raw, dict):
                    final_state = AgentState(**final_state_raw)
                else:
                    final_state = final_state_raw
                
                st.session_state.current_agent_state = final_state
                
                # Extract ML signal and anomaly status
                ml_signal = safe_get_attr(final_state, 'ml_signal')
                anomaly_detected = safe_get_attr(final_state, 'anomaly_detected')
                
                # Always log ML score
                if ml_signal:
                    score = safe_get_attr(ml_signal, 'anomaly_score', 0)
                    st.session_state.thought_feed.append({
                        "timestamp": datetime.now(),
                        "thought": f"🤖 ML Score: {score:.3f} ({'ANOMALOUS' if score > 0.7 else 'NORMAL'})"
                    })
                
                # Process anomaly detection
                if anomaly_detected:
                    st.session_state.thought_feed.append({
                        "timestamp": datetime.now(),
                        "thought": f"⚠️ ANOMALY DETECTED!"
                    })
                    
                    diagnosis = safe_get_attr(final_state, 'diagnosis')
                    if diagnosis:
                        hypothesis = safe_get_attr(diagnosis, 'hypothesis', '')
                        confidence = safe_get_attr(diagnosis, 'confidence_score', 0)
                        anomaly_type = safe_get_attr(diagnosis, 'anomaly_type')
                        risk = safe_get_attr(diagnosis, 'action_risk_level', 'UNKNOWN')
                        
                        st.session_state.thought_feed.append({
                            "timestamp": datetime.now(),
                            "thought": f"🧠 Type: {anomaly_type.value if hasattr(anomaly_type, 'value') else anomaly_type}"
                        })
                        
                        st.session_state.thought_feed.append({
                            "timestamp": datetime.now(),
                            "thought": f"💡 {hypothesis[:120]}{'...' if len(hypothesis) > 120 else ''}"
                        })
                        
                        st.session_state.thought_feed.append({
                            "timestamp": datetime.now(),
                            "thought": f"🎯 Confidence: {confidence}% | Risk: {risk}"
                        })
                    
                    # Check for action execution
                    if safe_get_attr(final_state, 'human_approval_required') and safe_get_attr(final_state, 'human_approved') is None:
                        st.session_state.awaiting_approval = True
                        action = safe_get_attr(final_state, 'proposed_action', 'unknown')
                        st.session_state.thought_feed.append({
                            "timestamp": datetime.now(),
                            "thought": f"⏸️ APPROVAL NEEDED: {action}"
                        })
                    elif safe_get_attr(final_state, 'execution_result'):
                        # Execution completed, clear approval flag
                        st.session_state.awaiting_approval = False
                        result = safe_get_attr(final_state, 'execution_result', '{}')
                        try:
                            result_obj = json.loads(result) if isinstance(result, str) else result
                            if result_obj.get('success'):
                                st.session_state.thought_feed.append({
                                    "timestamp": datetime.now(),
                                    "thought": f"✅ FIX APPLIED SUCCESSFULLY"
                                })
                            else:
                                error = result_obj.get('error', 'Unknown')
                                st.session_state.thought_feed.append({
                                    "timestamp": datetime.now(),
                                    "thought": f"⚠️ Fix failed: {error}"
                                })
                        except:
                            st.session_state.thought_feed.append({
                                "timestamp": datetime.now(),
                                "thought": f"✅ Action completed"
                            })
                else:
                    # No anomaly - only log occasionally
                    if len(st.session_state.transactions) % 100 == 0:
                        st.session_state.thought_feed.append({
                            "timestamp": datetime.now(),
                            "thought": f"✅ All systems normal"
                        })
                    
        except Exception as e:
            st.session_state.thought_feed.append({
                "timestamp": datetime.now(),
                "thought": f"❌ ERROR: {str(e)[:80]}..."
            })
            print(f"[ERROR] Agent failed: {str(e)}")
            import traceback
            traceback.print_exc()

# Calculate current metrics
if len(st.session_state.transactions) > 0:
    recent = list(st.session_state.transactions)[-50:]
    df = pd.DataFrame([t.model_dump() for t in recent])
    
    st.session_state.success_rate = (df['status'] == 'SUCCESS').sum() / len(df) * 100
    st.session_state.avg_latency = df['time_taken'].mean()
    
    st.session_state.metrics_history.append({
        'timestamp': datetime.now(),
        'success_rate': st.session_state.success_rate,
        'avg_latency': st.session_state.avg_latency,
    })

# Main content - 3 columns
col1, col2, col3 = st.columns([1, 1, 1])

with col1:
    st.subheader("📊 Real-time Metrics")
    
    success_delta = st.session_state.success_rate - 98
    latency_delta = st.session_state.avg_latency - 1.2
    
    st.metric(
        "Success Rate",
        f"{st.session_state.success_rate:.1f}%",
        delta=f"{success_delta:.1f}%" if abs(success_delta) > 0.1 else None,
        delta_color="inverse"
    )
    st.metric(
        "Avg Latency",
        f"{st.session_state.avg_latency:.2f}s",
        delta=f"{latency_delta:.2f}s" if abs(latency_delta) > 0.05 else None,
        delta_color="inverse"
    )
    
    # Additional context
    if st.session_state.success_rate < 85:
        st.error("🚨 Below threshold (85%)")
    elif st.session_state.success_rate < 98:
        st.warning("⚠️ Slightly degraded")
    else:
        st.success("✅ Healthy")

with col2:
    st.subheader("💭 Alex's Thoughts")
    if st.session_state.thought_feed:
        thoughts_to_show = list(st.session_state.thought_feed)[-5:]
        for thought in thoughts_to_show:
            st.markdown(
                f'<div class="thought-bubble">'
                f'<small>{thought["timestamp"].strftime("%H:%M:%S")}</small><br>'
                f'{thought["thought"]}'
                f'</div>',
                unsafe_allow_html=True
            )
    else:
        total_txns = len(st.session_state.transactions)
        st.info(f"📊 Processing transactions... ({total_txns} collected)")
        if total_txns < 50:
            st.caption(f"Need {50 - total_txns} more to start analysis")
        else:
            st.caption("Analysis will begin shortly...")

with col3:
    st.subheader("🎯 Current Status")
    agent_state = st.session_state.current_agent_state
    if agent_state and hasattr(agent_state, 'anomaly_detected'):
        diagnosis = safe_get_attr(agent_state, 'diagnosis')
        if safe_get_attr(agent_state, 'anomaly_detected') and diagnosis:
            anomaly_type = safe_get_attr(diagnosis, 'anomaly_type')
            anomaly_type_str = anomaly_type.value if hasattr(anomaly_type, 'value') else str(anomaly_type)
            
            st.markdown(
                f'<div class="anomaly-alert">'
                f'<strong>🚨 Active Incident</strong><br>'
                f'Type: {anomaly_type_str}<br>'
                f'Confidence: {safe_get_attr(diagnosis, "confidence_score", 0)}%<br>'
                f'Risk: {safe_get_attr(diagnosis, "action_risk_level", "UNKNOWN")}'
                f'</div>',
                unsafe_allow_html=True
            )
        else:
            st.markdown(
                '<div class="success-alert">'
                '<strong>✅ All Systems Normal</strong><br>'
                'No anomalies detected'
                '</div>',
                unsafe_allow_html=True
            )
    else:
        st.info("🔄 Monitoring system health...")

# Charts
st.markdown("---")
chart_col1, chart_col2 = st.columns(2)

if len(st.session_state.metrics_history) > 5:
    metrics_df = pd.DataFrame(st.session_state.metrics_history)
    
    with chart_col1:
        st.subheader("📈 Success Rate Trend")
        fig_success = go.Figure()
        fig_success.add_trace(go.Scatter(
            x=metrics_df['timestamp'],
            y=metrics_df['success_rate'],
            mode='lines+markers',
            line=dict(color='#2ecc71', width=2),
            fill='tozeroy',
            name='Success Rate'
        ))
        fig_success.add_hline(y=85, line_dash="dash", line_color="red", annotation_text="Min Threshold (85%)")
        fig_success.update_layout(
            height=300,
            margin=dict(l=0, r=0, t=0, b=0),
            yaxis=dict(range=[0, 105], title="Success Rate (%)"),
            xaxis_title="Time",
            showlegend=False
        )
        st.plotly_chart(fig_success, use_container_width=True, key="success_chart")
    
    with chart_col2:
        st.subheader("⏱️ Latency Trend")
        fig_latency = go.Figure()
        fig_latency.add_trace(go.Scatter(
            x=metrics_df['timestamp'],
            y=metrics_df['avg_latency'],
            mode='lines+markers',
            line=dict(color='#3498db', width=2),
            fill='tozeroy',
            name='Avg Latency'
        ))
        fig_latency.add_hline(y=3.0, line_dash="dash", line_color="red", annotation_text="Max Threshold (3s)")
        fig_latency.update_layout(
            height=300,
            margin=dict(l=0, r=0, t=0, b=0),
            yaxis=dict(title="Latency (seconds)"),
            xaxis_title="Time",
            showlegend=False
        )
        st.plotly_chart(fig_latency, use_container_width=True, key="latency_chart")
else:
    st.info("📊 Collecting data for charts... (need at least 5 data points)")

# Human approval section
st.markdown("---")
# Show approval section only if we're awaiting approval AND the state requires it
state = st.session_state.current_agent_state
needs_approval = (
    st.session_state.awaiting_approval and 
    state and 
    safe_get_attr(state, 'human_approval_required', False) and
    safe_get_attr(state, 'human_approved') is None  # Not yet approved or rejected
)

if needs_approval:
    
    st.warning("⏸️ **Alex is requesting human approval**")
    
    col_a, col_b, col_c = st.columns([2, 1, 1])
    
    with col_a:
        st.write(f"**Proposed Action:** {safe_get_attr(state, 'proposed_action', 'N/A')}")
        diagnosis = safe_get_attr(state, 'diagnosis')
        hypothesis = safe_get_attr(diagnosis, 'hypothesis', 'N/A') if diagnosis else 'N/A'
        st.write(f"**Reason:** {hypothesis[:150]}{'...' if len(hypothesis) > 150 else ''}")
        st.write(f"**Confidence:** {safe_get_attr(diagnosis, 'confidence_score', 0) if diagnosis else 0}%")
        risk = safe_get_attr(diagnosis, 'action_risk_level', 'UNKNOWN') if diagnosis else 'UNKNOWN'
        st.write(f"**Risk Level:** {risk}")
    
    with col_b:
        if st.button("✅ Approve", key="approve_btn", type="primary", use_container_width=True):
            state.human_approved = True
            st.session_state.thought_feed.append({
                "timestamp": datetime.now(),
                "thought": "✅ Human approved action. Executing..."
            })
            
            # Re-run agent
            final_state_raw = agent_graph.invoke(state)
            
            # Convert dict to AgentState if needed
            if isinstance(final_state_raw, dict):
                final_state = AgentState(**final_state_raw)
            else:
                final_state = final_state_raw
            
            # Clear approval state after execution
            # If execution completed or no longer requires approval, clear the flag
            if final_state.execution_result or not safe_get_attr(final_state, 'human_approval_required', True):
                st.session_state.awaiting_approval = False
            else:
                # Still needs approval (shouldn't happen, but handle it)
                st.session_state.awaiting_approval = True
            
            st.session_state.current_agent_state = final_state
            st.rerun()
    
    with col_c:
        if st.button("❌ Reject", key="reject_btn", use_container_width=True):
            state.human_approved = False
            st.session_state.awaiting_approval = False
            st.session_state.thought_feed.append({
                "timestamp": datetime.now(),
                "thought": "❌ Human rejected action. Continuing to monitor..."
            })
            st.rerun()

# Transaction log
st.markdown("---")
with st.expander("📋 Recent Transactions Log", expanded=False):
    if len(st.session_state.transactions) > 0:
        recent_txns = list(st.session_state.transactions)[-20:]
        txn_df = pd.DataFrame([t.model_dump() for t in recent_txns])
        txn_df['timestamp'] = pd.to_datetime(txn_df['timestamp']).dt.strftime('%H:%M:%S')
        
        st.dataframe(
            txn_df[['transaction_id', 'timestamp', 'bank', 'payment_method', 'status', 'time_taken']],
            use_container_width=True,
            hide_index=True
        )
        
        # Summary stats
        success_count = (txn_df['status'] == 'SUCCESS').sum()
        failure_count = (txn_df['status'] == 'FAILURE').sum()
        st.caption(f"✅ Success: {success_count} | ❌ Failures: {failure_count} | Total: {len(txn_df)}")

# Footer
st.markdown("---")
st.caption("🤖 Alex - Autonomous Payment Operations Agent | Powered by Hybrid ML + LLM Intelligence")
st.caption(f"Last updated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

# Auto-refresh mechanism
if auto_refresh:
    time.sleep(refresh_interval)
    st.rerun()

