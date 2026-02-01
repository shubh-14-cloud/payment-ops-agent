# 🤖 Alex - Autonomous Payment Operations Agent

An intelligent, autonomous agent that monitors payment traffic using **Hybrid ML + LLM Intelligence**, detects anomalies, diagnoses root causes, and autonomously fixes issues while adhering to strict safety guardrails.

## 🎯 Core Features

- **Hybrid Intelligence**: ML Sentinel (fast pattern detection) + Gemini LLM (deep reasoning)
- **Real-time Monitoring**: Continuous analysis of payment transactions
- **23 Intelligent Features**: Beyond simple thresholds (distributional drift, failure clustering, temporal patterns)
- **Safety Guardrails**: Multi-layer approval system for high-risk actions
- **Chaos Engineering**: Built-in failure injection for testing
- **Learning System**: Persistent memory of past incidents
- **Live Dashboard**: Streamlit interface with real-time updates

## 🏗️ Architecture

### The Hybrid Pipeline
```
Transactions → ML Sentinel (Fast) → [Score > 0.7?] → LLM (Deep) → Action
                    ↓                                       ↓
              Feature Engine                         Past Memory
              (23 features)                         (Learn & Adapt)
```

### The Agent Flow

1. **ML Sentinel Node**: IsolationForest scores anomaly probability (0-1)
2. **Monitor Node**: Pandas-based statistical aggregation
3. **Diagnose Node**: Gemini LLM analyzes with ML context
4. **Guardrail Check**: Safety evaluation (confidence × risk)
5. **Execute Node**: Automated remediation
6. **Learn Node**: Persist to memory.json

## 🚀 Setup

### Prerequisites
- Python 3.10+
- Google API key (Gemini)

### Installation
```bash
# Clone repository
git clone <your-repo>
cd payment-ops-agent

# Create virtual environment
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Set API key
export GOOGLE_API_KEY='your-key-here'
```

### Train the ML Model (Required First Time)
```bash
python train_sentinel.py
```

This generates 1000 normal transactions and trains the IsolationForest model.

### Run the Dashboard
```bash
streamlit run app.py
```

## 🧪 Testing the System

### Chaos Scenarios

Use the sidebar to inject failures:

1. **HDFC_LATENCY_SPIKE**
   - Success rate: ~98% (normal)
   - Latency: 10s (abnormal)
   - Tests: "Slow but working" detection

2. **UPI_FAILURE_STORM**
   - UPI: 100% failure
   - Other methods: Normal
   - Tests: Method-specific isolation

3. **SBI_OUTAGE**
   - SBI: Complete failure
   - Tests: Bank-specific routing

4. **CARD_DEGRADATION**
   - Cards: 60% failure + slow
   - Tests: Partial degradation handling

### Example Flow
```
1. Normal operation (98% success, 1.2s latency)
2. Inject "HDFC_LATENCY_SPIKE" (60 seconds)
3. ML Sentinel detects: Score 0.85 (HIGH confidence)
4. Monitor aggregates: HDFC at 10s avg latency
5. LLM diagnoses: "HDFC experiencing latency spike while maintaining
   success rate. Likely network congestion." (Confidence: 88%)
6. Guardrail: 88% > 80%, Risk=LOW → Auto-approve
7. Execute: Switch HDFC → ICICI
8. Learn: Save to memory.json
```

## 📊 ML Features (23 Total)

| Category | Features |
|----------|----------|
| **Statistical** | success_rate, failure_rate, avg_latency, std_latency, max_latency, min_latency |
| **Distributional** | latency_skew, latency_kurtosis, latency_drift_zscore |
| **Temporal** | hour_of_day, is_peak_hour |
| **Clustering** | max_failure_burst, avg_failure_burst |
| **Entity-Specific** | max_bank_failure_rate, bank_failure_entropy, max_method_failure_rate |
| **Latency Patterns** | success_latency, failure_latency, latency_success_vs_failure_ratio |
| **Drift Detection** | success_rate_delta, latency_delta |
| **Volume** | transaction_count, unique_banks, unique_methods |

## 🛡️ Safety Features

- **ML Pre-filtering**: Only wakes LLM if score > 0.7
- **Confidence Threshold**: Auto-fix only if confidence > 80%
- **Risk Classification**: LOW/MEDIUM/HIGH
- **Cooldown Periods**: Prevents rapid switches
- **Human Override**: Required for high-risk/low-confidence

## 📚 Learning System

All incidents saved to `data/memory.json`:
```json
{
  "timestamp": "2026-01-31T10:30:00",
  "issue_type": "LATENCY_SPIKE",
  "issue_description": "HDFC latency at 10s",
  "action_taken": "Switched to ICICI",
  "outcome": "Success",
  "success": true,
  "confidence_score": 88
}
```

LLM references this during diagnosis to identify patterns.

## 🎓 Why This Wins

1. **Hybrid Intelligence**: ML (fast) + LLM (smart)
2. **Beyond Thresholds**: 23 intelligent features vs. 2 simple rules
3. **Self-improving**: Learns from every incident
4. **Production-ready**: Type-safe, extensible, documented
5. **Explainable**: Shows both ML score and LLM reasoning

## 📝 Project Structure
```
src/
├── ml/                # ML components
│   ├── base.py        # ABC interface
│   ├── features.py    # Feature engineering
│   └── sentinel.py    # IsolationForest model
├── config.py          # Configuration
├── models.py          # Pydantic models
├── simulator.py       # Transaction generator
├── tools.py           # Agent tools
└── agent_graph.py     # LangGraph orchestration

app.py                 # Streamlit dashboard
train_sentinel.py      # ML training script
```

## 🔧 Configuration

Edit `src/config.py`:
- Success rate threshold: 95%
- Latency threshold: 3.0s
- ML wake threshold: 0.7
- Confidence for auto-fix: 80%

## 📄 License

MIT License

## 🙏 Built With

- LangGraph (orchestration)
- Google Gemini 1.5 Pro (reasoning)
- scikit-learn (ML)
- Streamlit (dashboard)
- Pandas (analytics)