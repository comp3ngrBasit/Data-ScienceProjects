from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class ScenarioIn(BaseModel):
    name: str = "custom"
    country_p_multiplier: dict[str, float] = Field(default_factory=dict, description="iso3 -> hazard multiplier")
    country_force_outage_days: dict[str, float] = Field(default_factory=dict)
    supplier_force_outage_days: dict[str, float] = Field(default_factory=dict)
    chokepoint_prob: dict[str, float] = Field(default_factory=dict)
    chokepoint_extra_days: dict[str, float] = Field(default_factory=dict)
    dual_source: list[str] = Field(default_factory=list)
    safety_stock_days: float = Field(21.0, ge=0, le=180)
    raw_buffer_days: float = Field(10.0, ge=0, le=120)
    wip_buffer_days: float = Field(5.0, ge=0, le=60)
    demand_multiplier: float = Field(1.0, ge=0.1, le=5)
    surge_capacity: float = Field(1.25, ge=1.0, le=3.0)
    duration_multiplier: float = Field(1.0, ge=0.1, le=5)


class SimulateIn(BaseModel):
    scenario: ScenarioIn = Field(default_factory=ScenarioIn)
    n: int = Field(10_000, ge=500, le=100_000)
    seed: int = 42
    save: bool = True


class CompareIn(BaseModel):
    baseline: ScenarioIn | None = None
    scenario: ScenarioIn
    n: int = Field(10_000, ge=500, le=100_000)
    seed: int = 42


class OrderIn(BaseModel):
    shipping_mode: str = "Standard Class"
    market: str = "Europe"
    order_region: str = "Western Europe"
    country_iso3: str = "DEU"
    department: str = "Fan Shop"
    category: str = "Cleats"
    customer_segment: str = "Consumer"
    payment_type: str = "DEBIT"
    scheduled_days: int = 4
    product_price: float = 59.99
    quantity: int = 1
    discount_rate: float = 0.05
    order_datetime: str = "2017-09-15T14:30:00"
    order_n_items: int = 1


class TextIn(BaseModel):
    texts: list[str] = Field(..., min_length=1, max_length=200)


class RLIn(BaseModel):
    disrupted: dict[str, list[int]] = Field(default_factory=dict, description="component -> candidate indices down")
    chokepoint_closed: bool = False
    seed: int = 0


class GnnIn(BaseModel):
    scenario: ScenarioIn = Field(default_factory=ScenarioIn)
    validate_with_mc: bool = True


class ReportIn(BaseModel):
    use_llm: bool = True


class IngestIn(BaseModel):
    params: dict[str, Any] = Field(default_factory=dict)
