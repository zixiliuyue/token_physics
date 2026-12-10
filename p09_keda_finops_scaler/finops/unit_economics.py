"""FinOps 单位经济学：每租户预算控制、空闲 GPU 浪费核算与 $/1M tokens 账本。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict


@dataclass
class TenantLedger:
    tenant_id: str
    monthly_budget_usd: float
    spent_usd: float = 0.0
    total_tokens: int = 0

    @property
    def remaining_budget_usd(self) -> float:
        return max(0.0, self.monthly_budget_usd - self.spent_usd)

    @property
    def is_over_budget(self) -> bool:
        return self.spent_usd >= self.monthly_budget_usd


class FinOpsBillingEngine:
    """按实际 GPU 占用时长与集群闲置率核算每租户推理成本。"""

    def __init__(self) -> None:
        self.tenants: Dict[str, TenantLedger] = {}

    def register_tenant(self, tenant_id: str, monthly_budget_usd: float) -> None:
        self.tenants[tenant_id] = TenantLedger(tenant_id, monthly_budget_usd)

    def record_usage(self, tenant_id: str, tokens: int, gpu_seconds: float, gpu_hourly_price: float) -> float:
        cost = (gpu_seconds / 3600.0) * gpu_hourly_price
        ledger = self.tenants[tenant_id]
        ledger.spent_usd += cost
        ledger.total_tokens += tokens
        return cost
