"""Stripe billing integration - tiered pricing with GPU-hr metering.

Tiers:
- Starter: $0/mo, 10 GPU-hrs included
- Growth: $49/mo, 50 GPU-hrs, $2/hr overage
- Team: $199/mo, 250 GPU-hrs, $1.50/hr overage
"""
from dataclasses import dataclass
from typing import Optional
from enum import Enum


class BillingTier(str, Enum):
    STARTER = "starter"
    GROWTH = "growth"
    TEAM = "team"


@dataclass
class TierConfig:
    name: str
    monthly_price_cents: int
    included_gpu_hours: float
    overage_rate_cents: int  # per GPU-hour


TIER_CONFIGS: dict[BillingTier, TierConfig] = {
    BillingTier.STARTER: TierConfig("Starter", 0, 10.0, 300),
    BillingTier.GROWTH: TierConfig("Growth", 4900, 50.0, 200),
    BillingTier.TEAM: TierConfig("Team", 19900, 250.0, 150),
}


@dataclass
class UsageSummary:
    tier: BillingTier
    gpu_hours_used: float
    gpu_hours_included: float
    overage_hours: float
    overage_cost_cents: int
    total_cost_cents: int


class BillingManager:
    """Manages billing, metering, and Stripe integration."""

    def __init__(self, stripe_secret_key: str = ""):
        self._stripe_key = stripe_secret_key
        self._usage: dict[str, float] = {}  # user_id -> gpu_hours
        self._tiers: dict[str, BillingTier] = {}  # user_id -> tier

    def set_tier(self, user_id: str, tier: BillingTier) -> None:
        self._tiers[user_id] = tier

    def get_tier(self, user_id: str) -> BillingTier:
        return self._tiers.get(user_id, BillingTier.STARTER)

    def record_usage(self, user_id: str, gpu_hours: float) -> None:
        """Record GPU hour usage for a user."""
        self._usage[user_id] = self._usage.get(user_id, 0.0) + gpu_hours

    def get_usage(self, user_id: str) -> float:
        return self._usage.get(user_id, 0.0)

    def compute_invoice(self, user_id: str) -> UsageSummary:
        """Compute billing for current period."""
        tier = self.get_tier(user_id)
        config = TIER_CONFIGS[tier]
        used = self.get_usage(user_id)

        overage = max(0.0, used - config.included_gpu_hours)
        overage_cost = int(overage * config.overage_rate_cents)
        total = config.monthly_price_cents + overage_cost

        return UsageSummary(
            tier=tier,
            gpu_hours_used=used,
            gpu_hours_included=config.included_gpu_hours,
            overage_hours=overage,
            overage_cost_cents=overage_cost,
            total_cost_cents=total,
        )

    def check_budget(self, user_id: str, requested_hours: float) -> bool:
        """Check if user can use more GPU hours."""
        tier = self.get_tier(user_id)
        if tier == BillingTier.TEAM:
            return True  # Team tier has no hard limit
        config = TIER_CONFIGS[tier]
        used = self.get_usage(user_id)
        max_allowed = config.included_gpu_hours * 3  # Allow 3x overage max
        return (used + requested_hours) <= max_allowed

    async def create_stripe_checkout(self, user_id: str, tier: BillingTier) -> dict:
        """Create a Stripe checkout session. Requires stripe package."""
        try:
            import stripe
            stripe.api_key = self._stripe_key
            config = TIER_CONFIGS[tier]

            session = stripe.checkout.Session.create(
                mode="subscription",
                line_items=[{
                    "price_data": {
                        "currency": "usd",
                        "unit_amount": config.monthly_price_cents,
                        "recurring": {"interval": "month"},
                        "product_data": {"name": f"Nightrun {config.name}"},
                    },
                    "quantity": 1,
                }],
                metadata={"user_id": user_id, "tier": tier.value},
                success_url="https://app.nightrun.ai/billing/success",
                cancel_url="https://app.nightrun.ai/billing/cancel",
            )
            return {"checkout_url": session.url, "session_id": session.id}
        except ImportError:
            raise RuntimeError("Install stripe: pip install stripe")

    def reset_usage(self, user_id: str) -> None:
        """Reset usage for new billing period."""
        self._usage[user_id] = 0.0
