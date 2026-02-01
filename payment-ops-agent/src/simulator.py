"""
Smart Payment Transaction Simulator with Chaos Engineering capabilities.
"""
import random
import time
import json
from datetime import datetime
from typing import Generator, Optional
from faker import Faker
import numpy as np
from src.models import Transaction, PaymentMethod, TransactionStatus
from src.config import PAYMENT_PROVIDERS

fake = Faker()

class ChaosInjector:
    """
    Chaos Engineering: Inject specific failure scenarios to test agent reasoning.
    """
    
    def __init__(self):
        self.active_scenario: Optional[str] = None
        self.scenario_start_time: Optional[float] = None
        self.scenario_duration: float = 60.0
        
    def activate_scenario(self, scenario: str, duration: float = 60.0):
        """Activate a chaos scenario"""
        self.active_scenario = scenario
        self.scenario_start_time = time.time()
        self.scenario_duration = duration
        print(f"🔥 CHAOS ACTIVATED: {scenario} (Duration: {duration}s)")
        
    def deactivate_scenario(self):
        """Deactivate current scenario"""
        if self.active_scenario:
            print(f"✅ CHAOS ENDED: {self.active_scenario}")
        self.active_scenario = None
        self.scenario_start_time = None
        
    def is_active(self) -> bool:
        """Check if scenario is still active"""
        if not self.active_scenario or not self.scenario_start_time:
            return False
        
        elapsed = time.time() - self.scenario_start_time
        if elapsed > self.scenario_duration:
            self.deactivate_scenario()
            return False
        return True
    
    def apply_chaos(self, transaction: Transaction) -> Transaction:
        """Apply chaos effects to a transaction"""
        if not self.is_active():
            return transaction
        
        scenario = self.active_scenario
        
        # Scenario A: HDFC Bank Latency Spike
        if scenario == "HDFC_LATENCY_SPIKE":
            if transaction.bank == "HDFC":
                transaction.time_taken = random.uniform(8.0, 12.0)
                transaction.status = TransactionStatus.SUCCESS
                
        # Scenario B: UPI Failure Storm
        elif scenario == "UPI_FAILURE_STORM":
            if transaction.payment_method == PaymentMethod.UPI:
                transaction.status = TransactionStatus.FAILURE
                transaction.error_code = "UPI_GATEWAY_TIMEOUT"
                transaction.time_taken = random.uniform(0.5, 2.0)
                
        # Scenario C: SBI Bank Complete Outage
        elif scenario == "SBI_OUTAGE":
            if transaction.bank == "SBI":
                transaction.status = TransactionStatus.FAILURE
                transaction.error_code = "BANK_UNAVAILABLE"
                transaction.time_taken = random.uniform(5.0, 8.0)
                
        # Scenario D: Card Payment Degradation
        elif scenario == "CARD_DEGRADATION":
            if transaction.payment_method == PaymentMethod.CARD:
                if random.random() < 0.6:
                    transaction.status = TransactionStatus.FAILURE
                    transaction.error_code = "CARD_PROCESSOR_ERROR"
                transaction.time_taken *= 1.8
        
        return transaction


class PaymentSimulator:
    """
    Generates realistic payment transaction streams with configurable chaos.
    """
    
    def __init__(self, transactions_per_second: float = 2.0):
        self.tps = transactions_per_second
        self.chaos = ChaosInjector()
        self.transaction_counter = 0
        
    def _generate_base_transaction(self) -> Transaction:
        """Generate a single realistic transaction"""
        bank = random.choice(list(PAYMENT_PROVIDERS.keys()))
        provider_config = PAYMENT_PROVIDERS[bank]
        
        payment_method = PaymentMethod(random.choice(provider_config["methods"]))
        
        base_latency = provider_config["base_latency"]
        time_taken = max(0.3, np.random.normal(base_latency, 0.3))
        
        status = TransactionStatus.SUCCESS if random.random() < 0.98 else TransactionStatus.FAILURE
        
        error_code = None
        if status == TransactionStatus.FAILURE:
            error_code = random.choice([
                "INSUFFICIENT_FUNDS",
                "NETWORK_ERROR",
                "TIMEOUT",
                "INVALID_CARD"
            ])
        
        self.transaction_counter += 1
        
        return Transaction(
            transaction_id=f"TXN_{self.transaction_counter:06d}",
            timestamp=datetime.now(),
            amount=round(random.uniform(100, 10000), 2),
            payment_method=payment_method,
            bank=bank,
            status=status,
            time_taken=round(time_taken, 3),
            error_code=error_code
        )
    
    def generate_stream(self) -> Generator[Transaction, None, None]:
        """Generate continuous stream of transactions"""
        while True:
            transaction = self._generate_base_transaction()
            transaction = self.chaos.apply_chaos(transaction)
            yield transaction
            time.sleep(1.0 / self.tps)
    
    def inject_chaos(self, scenario: str, duration: float = 60.0):
        """Public interface to inject chaos scenarios"""
        self.chaos.activate_scenario(scenario, duration)