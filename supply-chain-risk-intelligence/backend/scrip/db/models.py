"""Relational schema.

Every fact table carries provenance: `source` (which connector/dataset) and `is_synthetic`.
Real observations and synthetic simulation entities are never mixed in one row.
On PostgreSQL, `scrip.db.session.init_db` adds PostGIS geography columns + GiST indexes
(see `POSTGIS_DDL`), so spatial queries run in-database.
"""
from __future__ import annotations

from datetime import date, datetime

from sqlalchemy import (JSON, Boolean, Date, DateTime, Float, ForeignKey, Index, Integer, String, Text,
                        UniqueConstraint, func)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


class Base(DeclarativeBase):
    pass


class TimestampMixin:
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


# ---------------------------------------------------------------- provenance / ops
class IngestionRun(Base, TimestampMixin):
    __tablename__ = "ingestion_run"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    source: Mapped[str] = mapped_column(String(64), index=True)
    status: Mapped[str] = mapped_column(String(16))  # success | partial | failed
    rows: Mapped[int] = mapped_column(Integer, default=0)
    params: Mapped[dict] = mapped_column(JSON, default=dict)
    error: Mapped[str | None] = mapped_column(Text)
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


class ModelVersion(Base, TimestampMixin):
    __tablename__ = "model_version"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    name: Mapped[str] = mapped_column(String(64), index=True)
    version: Mapped[str] = mapped_column(String(64))
    path: Mapped[str] = mapped_column(String(512))
    metrics: Mapped[dict] = mapped_column(JSON, default=dict)
    data_kind: Mapped[str] = mapped_column(String(16))  # real | synthetic | mixed
    is_active: Mapped[bool] = mapped_column(Boolean, default=True)
    __table_args__ = (UniqueConstraint("name", "version"),)


# ---------------------------------------------------------------- reference geography (real)
class Country(Base):
    __tablename__ = "country"
    iso3: Mapped[str] = mapped_column(String(3), primary_key=True)
    name: Mapped[str] = mapped_column(String(128))
    region: Mapped[str | None] = mapped_column(String(64))
    income_group: Mapped[str | None] = mapped_column(String(64))
    lat: Mapped[float | None] = mapped_column(Float)
    lon: Mapped[float | None] = mapped_column(Float)


class CountryIndicator(Base):
    __tablename__ = "country_indicator"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    iso3: Mapped[str] = mapped_column(String(3), index=True)
    indicator: Mapped[str] = mapped_column(String(32), index=True)
    year: Mapped[int] = mapped_column(Integer)
    value: Mapped[float] = mapped_column(Float)
    source: Mapped[str] = mapped_column(String(64))
    is_synthetic: Mapped[bool] = mapped_column(Boolean, default=False)
    __table_args__ = (UniqueConstraint("iso3", "indicator", "year", name="uq_country_ind_year"),)


class Port(Base):
    __tablename__ = "port"
    locode: Mapped[str] = mapped_column(String(8), primary_key=True)
    name: Mapped[str] = mapped_column(String(128))
    iso3: Mapped[str | None] = mapped_column(String(3), index=True)
    lat: Mapped[float] = mapped_column(Float)
    lon: Mapped[float] = mapped_column(Float)
    source: Mapped[str] = mapped_column(String(64))
    is_major: Mapped[bool] = mapped_column(Boolean, default=False)


class TradeFlow(Base):
    __tablename__ = "trade_flow"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    reporter_iso3: Mapped[str] = mapped_column(String(3), index=True)
    partner_iso3: Mapped[str] = mapped_column(String(3), index=True)
    year: Mapped[int] = mapped_column(Integer)
    flow: Mapped[str] = mapped_column(String(2))  # M / X
    cmd_code: Mapped[str] = mapped_column(String(16))
    value_usd: Mapped[float] = mapped_column(Float)
    source: Mapped[str] = mapped_column(String(64), default="un_comtrade")
    __table_args__ = (UniqueConstraint("reporter_iso3", "partner_iso3", "year", "flow", "cmd_code"),)


# ---------------------------------------------------------------- unstructured risk intelligence (real)
class WeatherAlert(Base):
    __tablename__ = "weather_alert"
    id: Mapped[str] = mapped_column(String(256), primary_key=True)
    event: Mapped[str] = mapped_column(String(128))
    severity: Mapped[str | None] = mapped_column(String(32))
    certainty: Mapped[str | None] = mapped_column(String(32))
    urgency: Mapped[str | None] = mapped_column(String(32))
    area_desc: Mapped[str | None] = mapped_column(Text)
    headline: Mapped[str | None] = mapped_column(Text)
    onset: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    expires: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    lat: Mapped[float | None] = mapped_column(Float)
    lon: Mapped[float | None] = mapped_column(Float)
    source: Mapped[str] = mapped_column(String(32), default="noaa_nws")


class NewsArticle(Base):
    __tablename__ = "news_article"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    url: Mapped[str] = mapped_column(String(1024), unique=True)
    title: Mapped[str] = mapped_column(Text)
    domain: Mapped[str | None] = mapped_column(String(256))
    source_country: Mapped[str | None] = mapped_column(String(64))
    language: Mapped[str | None] = mapped_column(String(32))
    published_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), index=True)
    query: Mapped[str | None] = mapped_column(String(256))
    source: Mapped[str] = mapped_column(String(32), default="gdelt_doc")


class RiskSignal(Base, TimestampMixin):
    """Structured risk extracted by the NLP pipeline from a real article / alert."""
    __tablename__ = "risk_signal"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    source_kind: Mapped[str] = mapped_column(String(16))  # news | weather
    source_ref: Mapped[str] = mapped_column(String(1024))
    iso3: Mapped[str | None] = mapped_column(String(3), index=True)
    port_locode: Mapped[str | None] = mapped_column(String(8))
    category: Mapped[str] = mapped_column(String(32), index=True)
    severity: Mapped[float] = mapped_column(Float)
    confidence: Mapped[float] = mapped_column(Float)
    extractor: Mapped[str] = mapped_column(String(32))
    text: Mapped[str] = mapped_column(Text)
    published_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), index=True)


# ---------------------------------------------------------------- real transactional history (DataCo)
class Shipment(Base):
    __tablename__ = "shipment"
    order_item_id: Mapped[int] = mapped_column(Integer, primary_key=True)
    order_id: Mapped[int] = mapped_column(Integer, index=True)
    order_date: Mapped[datetime] = mapped_column(DateTime, index=True)
    shipping_mode: Mapped[str] = mapped_column(String(32))
    market: Mapped[str] = mapped_column(String(32), index=True)
    order_region: Mapped[str] = mapped_column(String(64))
    country_iso3: Mapped[str | None] = mapped_column(String(3), index=True)
    department: Mapped[str] = mapped_column(String(64))
    category: Mapped[str] = mapped_column(String(64))
    scheduled_days: Mapped[int] = mapped_column(Integer)
    real_days: Mapped[int | None] = mapped_column(Integer)
    late: Mapped[bool | None] = mapped_column(Boolean)
    quantity: Mapped[int] = mapped_column(Integer)
    sales: Mapped[float] = mapped_column(Float)
    split: Mapped[str] = mapped_column(String(8))  # train|val|test|shift
    source: Mapped[str] = mapped_column(String(32), default="dataco_kaggle")


class ShipmentPrediction(Base):
    __tablename__ = "shipment_prediction"
    order_item_id: Mapped[int] = mapped_column(ForeignKey("shipment.order_item_id"), primary_key=True)
    model_version: Mapped[str] = mapped_column(String(64))
    p_late: Mapped[float] = mapped_column(Float)
    delay_q10: Mapped[float] = mapped_column(Float)
    delay_q50: Mapped[float] = mapped_column(Float)
    delay_q90: Mapped[float] = mapped_column(Float)


class DemandForecast(Base):
    __tablename__ = "demand_forecast"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    department: Mapped[str] = mapped_column(String(64), index=True)
    week: Mapped[date] = mapped_column(Date, index=True)
    actual: Mapped[float | None] = mapped_column(Float)
    q10: Mapped[float] = mapped_column(Float)
    q50: Mapped[float] = mapped_column(Float)
    q90: Mapped[float] = mapped_column(Float)
    split: Mapped[str] = mapped_column(String(8))
    model_version: Mapped[str] = mapped_column(String(64))


# ---------------------------------------------------------------- enterprise network (SYNTHETIC, anchored on real geography)
class Supplier(Base):
    __tablename__ = "supplier"
    id: Mapped[str] = mapped_column(String(16), primary_key=True)
    name: Mapped[str] = mapped_column(String(128))
    tier: Mapped[int] = mapped_column(Integer)
    iso3: Mapped[str] = mapped_column(String(3), index=True)
    city: Mapped[str] = mapped_column(String(128))
    locode: Mapped[str | None] = mapped_column(String(8))
    lat: Mapped[float] = mapped_column(Float)
    lon: Mapped[float] = mapped_column(Float)
    commodity: Mapped[str] = mapped_column(String(64))
    department: Mapped[str] = mapped_column(String(64))  # DataCo department it ultimately feeds
    annual_spend_usd: Mapped[float] = mapped_column(Float)
    capacity_units_wk: Mapped[float] = mapped_column(Float)
    unit_cost_usd: Mapped[float] = mapped_column(Float)
    lead_time_days: Mapped[float] = mapped_column(Float)
    lead_time_cv: Mapped[float] = mapped_column(Float)
    quality_score: Mapped[float] = mapped_column(Float)
    financial_health: Mapped[float] = mapped_column(Float)
    single_source: Mapped[bool] = mapped_column(Boolean, default=False)
    is_synthetic: Mapped[bool] = mapped_column(Boolean, default=True)


class Facility(Base):
    __tablename__ = "facility"
    id: Mapped[str] = mapped_column(String(16), primary_key=True)
    name: Mapped[str] = mapped_column(String(128))
    kind: Mapped[str] = mapped_column(String(16))  # plant | dc
    iso3: Mapped[str] = mapped_column(String(3))
    city: Mapped[str] = mapped_column(String(128))
    lat: Mapped[float] = mapped_column(Float)
    lon: Mapped[float] = mapped_column(Float)
    market: Mapped[str | None] = mapped_column(String(32))
    is_synthetic: Mapped[bool] = mapped_column(Boolean, default=True)


class NetworkEdge(Base):
    __tablename__ = "network_edge"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    src_id: Mapped[str] = mapped_column(String(16), index=True)
    dst_id: Mapped[str] = mapped_column(String(16), index=True)
    share: Mapped[float] = mapped_column(Float)   # share of dst's input supplied by src
    mode: Mapped[str] = mapped_column(String(16))  # sea | air | road | rail
    origin_port: Mapped[str | None] = mapped_column(String(8))
    dest_port: Mapped[str | None] = mapped_column(String(8))
    transit_days: Mapped[float] = mapped_column(Float)
    is_synthetic: Mapped[bool] = mapped_column(Boolean, default=True)


class RiskScore(Base, TimestampMixin):
    __tablename__ = "risk_score"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    entity_type: Mapped[str] = mapped_column(String(16), index=True)  # country | supplier | facility | lane
    entity_id: Mapped[str] = mapped_column(String(32), index=True)
    as_of: Mapped[date] = mapped_column(Date, index=True)
    p_disruption_90d: Mapped[float] = mapped_column(Float)
    risk_score: Mapped[float] = mapped_column(Float)  # 0..100
    components: Mapped[dict] = mapped_column(JSON, default=dict)
    model_version: Mapped[str] = mapped_column(String(64))
    __table_args__ = (Index("ix_risk_entity_asof", "entity_type", "entity_id", "as_of"),)


# ---------------------------------------------------------------- simulations / reports
class SimulationRun(Base, TimestampMixin):
    __tablename__ = "simulation_run"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    name: Mapped[str] = mapped_column(String(128))
    scenario: Mapped[dict] = mapped_column(JSON)
    n_scenarios: Mapped[int] = mapped_column(Integer)
    seed: Mapped[int] = mapped_column(Integer)
    summary: Mapped[dict] = mapped_column(JSON)


class ExecutiveReport(Base, TimestampMixin):
    __tablename__ = "executive_report"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    title: Mapped[str] = mapped_column(String(256))
    markdown: Mapped[str] = mapped_column(Text)
    generator: Mapped[str] = mapped_column(String(32))  # template | llm
    payload: Mapped[dict] = mapped_column(JSON)


POSTGIS_DDL = [
    "CREATE EXTENSION IF NOT EXISTS postgis",
    *[
        f"""DO $$ BEGIN
              IF NOT EXISTS (SELECT 1 FROM information_schema.columns WHERE table_name='{t}' AND column_name='geom') THEN
                ALTER TABLE {t} ADD COLUMN geom geography(Point,4326)
                  GENERATED ALWAYS AS (CASE WHEN lat IS NULL OR lon IS NULL THEN NULL
                                            ELSE ST_SetSRID(ST_MakePoint(lon, lat), 4326)::geography END) STORED;
              END IF; END $$;"""
        for t in ("country", "port", "supplier", "facility", "weather_alert")
    ],
    *[f"CREATE INDEX IF NOT EXISTS ix_{t}_geom ON {t} USING GIST (geom)"
      for t in ("country", "port", "supplier", "facility", "weather_alert")],
]
