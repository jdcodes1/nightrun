"""DPIA - Data Protection Impact Assessment tooling for EU compliance.

Provides tools for GDPR/DPIA compliance including:
- Data inventory tracking
- Risk assessment
- Consent management
- Data subject request handling
"""
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Optional
from enum import Enum
import uuid


class DataCategory(str, Enum):
    PERSONAL = "personal"
    SENSITIVE = "sensitive"
    ANONYMIZED = "anonymized"
    AGGREGATED = "aggregated"
    TECHNICAL = "technical"


class RiskLevel(str, Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


@dataclass
class DataInventoryItem:
    """An item in the data inventory for DPIA."""
    id: str = field(default_factory=lambda: str(uuid.uuid4()))
    name: str = ""
    description: str = ""
    category: DataCategory = DataCategory.TECHNICAL
    purpose: str = ""
    retention_days: int = 365
    encrypted: bool = True
    cross_border: bool = False
    processor: str = ""  # data processor name
    legal_basis: str = ""  # GDPR legal basis


@dataclass
class RiskAssessment:
    """Risk assessment for DPIA."""
    item_id: str
    risk_level: RiskLevel
    likelihood: int  # 1-5
    impact: int  # 1-5
    mitigations: list[str] = field(default_factory=list)
    residual_risk: RiskLevel = RiskLevel.LOW
    assessed_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


class DPIAManager:
    """Manages Data Protection Impact Assessments."""

    def __init__(self):
        self._inventory: list[DataInventoryItem] = []
        self._assessments: list[RiskAssessment] = []
        self._consent_records: dict[str, dict] = {}

    def add_inventory_item(self, **kwargs) -> DataInventoryItem:
        """Add an item to the data inventory."""
        item = DataInventoryItem(**kwargs)
        self._inventory.append(item)
        return item

    def assess_risk(self, item_id: str, risk_level: RiskLevel,
                    likelihood: int, impact: int,
                    mitigations: Optional[list[str]] = None) -> RiskAssessment:
        """Perform risk assessment for a data inventory item."""
        assessment = RiskAssessment(
            item_id=item_id,
            risk_level=risk_level,
            likelihood=likelihood,
            impact=impact,
            mitigations=mitigations or [],
        )
        # Calculate residual risk
        risk_score = likelihood * impact
        if mitigations:
            risk_score = max(1, risk_score - len(mitigations) * 2)
        assessment.residual_risk = (
            RiskLevel.LOW if risk_score <= 5 else
            RiskLevel.MEDIUM if risk_score <= 12 else
            RiskLevel.HIGH if risk_score <= 20 else
            RiskLevel.CRITICAL
        )
        self._assessments.append(assessment)
        return assessment

    def record_consent(self, user_id: str, purpose: str, granted: bool) -> None:
        """Record user consent for data processing."""
        if user_id not in self._consent_records:
            self._consent_records[user_id] = {}
        self._consent_records[user_id][purpose] = {
            "granted": granted,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }

    def check_consent(self, user_id: str, purpose: str) -> bool:
        """Check if user has given consent for a purpose."""
        records = self._consent_records.get(user_id, {})
        return records.get(purpose, {}).get("granted", False)

    def handle_data_subject_request(self, user_id: str, request_type: str) -> dict:
        """Handle a data subject request (access, deletion, portability)."""
        if request_type == "access":
            return {
                "user_id": user_id,
                "consent_records": self._consent_records.get(user_id, {}),
                "data_inventory": [
                    {"name": item.name, "category": item.category.value, "purpose": item.purpose}
                    for item in self._inventory
                ],
            }
        elif request_type == "deletion":
            if user_id in self._consent_records:
                del self._consent_records[user_id]
            return {"user_id": user_id, "status": "deleted"}
        elif request_type == "portability":
            return {
                "user_id": user_id,
                "format": "json",
                "data": self._consent_records.get(user_id, {}),
            }
        return {"error": f"Unknown request type: {request_type}"}

    def generate_report(self) -> dict:
        """Generate a DPIA report."""
        high_risks = [a for a in self._assessments
                      if a.residual_risk in (RiskLevel.HIGH, RiskLevel.CRITICAL)]
        return {
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "inventory_count": len(self._inventory),
            "assessments_count": len(self._assessments),
            "high_risk_items": len(high_risks),
            "categories": list(set(i.category.value for i in self._inventory)),
            "cross_border_transfers": sum(1 for i in self._inventory if i.cross_border),
        }
