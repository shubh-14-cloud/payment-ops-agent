"""
Agent Tools: Actions the agent can take to fix payment issues.
"""
import json
import os
from datetime import datetime
from typing import Dict, Any, List, Optional
from pathlib import Path
from src.models import IncidentMemory

DATA_DIR = Path("data")
DATA_DIR.mkdir(exist_ok=True)

MEMORY_FILE = DATA_DIR / "memory.json"
POLICY_FILE = DATA_DIR / "policy_handbook.json"

# Initialize policy handbook
if not POLICY_FILE.exists():
    default_policies = {
        "routing_policies": {
            "max_switches_per_hour": 3,
            "min_cooldown_seconds": 300,
            "allowed_backup_banks": ["ICICI", "Razorpay", "Paytm"]
        },
        "risk_policies": {
            "high_risk_requires_approval": True,
            "auto_fix_confidence_threshold": 80,
            "max_traffic_percentage_switch": 50
        },
        "incident_response": {
            "latency_threshold_seconds": 3.0,
            "failure_rate_threshold_percent": 5.0,
            "auto_rollback_on_failure": True
        }
    }
    with open(POLICY_FILE, 'w') as f:
        json.dump(default_policies, f, indent=2)

# Initialize memory file
if not MEMORY_FILE.exists():
    with open(MEMORY_FILE, 'w') as f:
        json.dump([], f)


class PaymentOperationsTools:
    """Tools that the agent can use to diagnose and fix payment issues"""
    
    def __init__(self):
        self.routing_table: Dict[str, str] = {
            "HDFC": "PRIMARY",
            "ICICI": "BACKUP",
            "SBI": "PRIMARY",
            "Paytm": "BACKUP",
            "Razorpay": "BACKUP"
        }
        self.last_switch_time: Dict[str, datetime] = {}
    
    def switch_payment_route(
        self, 
        from_bank: str, 
        to_bank: str,
        reason: str,
        traffic_percentage: int = 100
    ) -> Dict[str, Any]:
        """Switch payment traffic from one bank to another"""
        # Check cooldown
        if from_bank in self.last_switch_time:
            time_since_last = (datetime.now() - self.last_switch_time[from_bank]).seconds
            if time_since_last < 300:
                return {
                    "success": False,
                    "error": f"Cooldown period active. Wait {300 - time_since_last}s",
                    "action": "switch_payment_route"
                }
        
        if from_bank not in self.routing_table or to_bank not in self.routing_table:
            return {
                "success": False,
                "error": "Invalid bank specified",
                "action": "switch_payment_route"
            }
        
        old_status = self.routing_table[from_bank]
        self.routing_table[from_bank] = "DEGRADED"
        self.routing_table[to_bank] = "PRIMARY"
        self.last_switch_time[from_bank] = datetime.now()
        
        return {
            "success": True,
            "action": "switch_payment_route",
            "from_bank": from_bank,
            "to_bank": to_bank,
            "traffic_percentage": traffic_percentage,
            "reason": reason,
            "previous_status": old_status,
            "new_routing_table": self.routing_table.copy(),
            "timestamp": datetime.now().isoformat()
        }
    
    def consult_policy_handbook(self, query: str) -> Dict[str, Any]:
        """RAG-style tool: Query the policy handbook"""
        with open(POLICY_FILE, 'r') as f:
            policies = json.load(f)
        
        relevant_policies = {}
        query_lower = query.lower()
        
        if "switch" in query_lower or "route" in query_lower:
            relevant_policies["routing"] = policies["routing_policies"]
        
        if "risk" in query_lower or "approval" in query_lower:
            relevant_policies["risk"] = policies["risk_policies"]
        
        if "incident" in query_lower or "threshold" in query_lower:
            relevant_policies["incident"] = policies["incident_response"]
        
        return {
            "query": query,
            "relevant_policies": relevant_policies if relevant_policies else policies,
            "full_handbook": policies
        }
    
    def fetch_past_incidents(
        self, 
        issue_type: Optional[str] = None,
        limit: int = 10
    ) -> List[Dict[str, Any]]:
        """Retrieve past incidents from memory"""
        try:
            with open(MEMORY_FILE, 'r') as f:
                all_incidents = json.load(f)
            
            if issue_type:
                filtered = [inc for inc in all_incidents if inc.get("issue_type") == issue_type]
            else:
                filtered = all_incidents
            
            sorted_incidents = sorted(
                filtered,
                key=lambda x: x.get("timestamp", ""),
                reverse=True
            )[:limit]
            
            return sorted_incidents
            
        except (FileNotFoundError, json.JSONDecodeError):
            return []
    
    def save_incident_to_memory(self, incident: IncidentMemory) -> bool:
        """Save a resolved incident to memory"""
        try:
            try:
                with open(MEMORY_FILE, 'r') as f:
                    memory = json.load(f)
            except (FileNotFoundError, json.JSONDecodeError):
                memory = []
            
            memory.append(incident.model_dump(mode='json'))
            
            with open(MEMORY_FILE, 'w') as f:
                json.dump(memory, f, indent=2, default=str)
            
            return True
            
        except Exception as e:
            print(f"Error saving to memory: {e}")
            return False
    
    def increase_timeout(self, bank: str, new_timeout: float) -> Dict[str, Any]:
        """Increase timeout threshold for a specific bank"""
        return {
            "success": True,
            "action": "increase_timeout",
            "bank": bank,
            "new_timeout_seconds": new_timeout,
            "timestamp": datetime.now().isoformat()
        }
    
    def get_current_routing_table(self) -> Dict[str, str]:
        """Get the current routing configuration"""
        return self.routing_table.copy()