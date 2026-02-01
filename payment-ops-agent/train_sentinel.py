"""
Script to train the ML Sentinel model on historical normal data.
Run this once before starting the dashboard.
"""
from src.ml.sentinel import SentinelModel
from src.simulator import PaymentSimulator
import pandas as pd
from pathlib import Path

def train_sentinel():
    """Train the sentinel model on normal transaction data"""
    print("=" * 60)
    print("Training ML Sentinel Model")
    print("=" * 60)
    
    # Create simulator
    simulator = PaymentSimulator(transactions_per_second=10.0)
    stream = simulator.generate_stream()
    
    # Generate 1000 normal transactions
    print("\n1. Generating 1000 normal transactions...")
    normal_txns = []
    for i in range(1000):
        txn = next(stream)
        normal_txns.append(txn)
        if (i + 1) % 100 == 0:
            print(f"   Generated {i + 1}/1000 transactions")
    
    # Convert to DataFrame
    df = pd.DataFrame([t.model_dump() for t in normal_txns])
    print(f"\n2. Created DataFrame with {len(df)} transactions")
    
    # Train model
    print("\n3. Training IsolationForest model...")
    sentinel = SentinelModel(contamination=0.05, n_estimators=100)
    sentinel.fit(df)
    
    # Save model
    model_path = Path("data/models/sentinel_v1.pkl")
    model_path.parent.mkdir(parents=True, exist_ok=True)
    
    print(f"\n4. Saving model to {model_path}...")
    sentinel.save(str(model_path))
    
    # Test the model
    print("\n5. Testing model on sample data...")
    test_txns = [next(stream) for _ in range(50)]
    test_df = pd.DataFrame([t.model_dump() for t in test_txns])
    
    report = sentinel.detect(test_df)
    print(f"\n   Test Results:")
    print(f"   - Anomaly Score: {report.anomaly_score:.3f}")
    print(f"   - Classification: {'ANOMALOUS' if report.is_anomalous else 'NORMAL'}")
    print(f"   - Confidence: {report.confidence_level}")
    
    print("\n" + "=" * 60)
    print("✅ Training Complete!")
    print("=" * 60)
    print(f"\nYou can now run: streamlit run app.py")

if __name__ == "__main__":
    train_sentinel()