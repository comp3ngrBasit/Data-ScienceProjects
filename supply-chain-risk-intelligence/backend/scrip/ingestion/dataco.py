"""DataCo SMART Supply Chain dataset (Kaggle) – real order-line history 2015-2018.

Acquisition order: (1) local file in data/raw/dataco, (2) Kaggle API with user credentials,
(3) the public GitHub mirror recorded in data/raw/PROVENANCE.json.
Personally identifying columns (names, emails, passwords, street) are dropped at load time.
"""
from __future__ import annotations

import io
import logging
import zipfile

import pandas as pd

from scrip.config import get_settings
from scrip.ingestion.country_codes import to_iso3

log = logging.getLogger(__name__)
FILE = "DataCoSupplyChainDataset.csv"
KAGGLE_REF = "shashwatwork/dataco-smart-supply-chain-for-big-data-analysis"
MIRROR = ("https://raw.githubusercontent.com/ashishpatel26/DataCo-SMART-SUPPLY-CHAIN-FOR-BIG-DATA-ANALYSIS/"
          "main/DataCoSupplyChainDataset.csv")
PII = ["Customer Email", "Customer Fname", "Customer Lname", "Customer Password", "Customer Street",
       "Product Image", "Product Description"]


def _path():
    """Plain CSV or the losslessly gzip-compressed copy shipped in the repo."""
    d = get_settings().raw_dir / "dataco"
    return d / FILE if (d / FILE).exists() else d / (FILE + ".gz")


def ensure_file() -> None:
    s = get_settings()
    path = s.raw_dir / "dataco" / FILE
    if path.exists() or path.with_suffix(".csv.gz").exists():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    import httpx
    if s.kaggle_username and s.kaggle_key:
        url = f"https://www.kaggle.com/api/v1/datasets/download/{KAGGLE_REF}"
        r = httpx.get(url, auth=(s.kaggle_username, s.kaggle_key), follow_redirects=True, timeout=300)
        r.raise_for_status()
        with zipfile.ZipFile(io.BytesIO(r.content)) as z:
            path.write_bytes(z.read(FILE))
        log.info("DataCo downloaded from Kaggle API")
        return
    r = httpx.get(MIRROR, follow_redirects=True, timeout=300)
    r.raise_for_status()
    path.write_bytes(r.content)
    log.info("DataCo downloaded from GitHub mirror")


def load_raw() -> pd.DataFrame:
    ensure_file()
    df = pd.read_csv(_path(), encoding="latin-1")
    return df.drop(columns=[c for c in PII if c in df.columns])


def load_clean() -> pd.DataFrame:
    """Typed, renamed order lines. Outcome columns are kept but namespaced `y_*` so feature code
    can never accidentally consume them."""
    d = load_raw()
    out = pd.DataFrame({
        "order_item_id": d["Order Item Id"].astype(int),
        "order_id": d["Order Id"].astype(int),
        "order_date": pd.to_datetime(d["order date (DateOrders)"], format="%m/%d/%Y %H:%M"),
        "payment_type": d["Type"],
        "shipping_mode": d["Shipping Mode"],
        "market": d["Market"],
        "order_region": d["Order Region"],
        "order_country": d["Order Country"],
        "country_iso3": d["Order Country"].map(to_iso3),
        "customer_segment": d["Customer Segment"],
        "customer_country": d["Customer Country"].replace({"EE. UU.": "USA", "Puerto Rico": "PRI"}),
        "department": d["Department Name"].str.strip(),
        "category": d["Category Name"].str.strip(),
        "product_price": d["Order Item Product Price"].astype(float),
        "quantity": d["Order Item Quantity"].astype(int),
        "discount_rate": d["Order Item Discount Rate"].astype(float),
        "sales": d["Sales"].astype(float),
        "scheduled_days": d["Days for shipment (scheduled)"].astype(int),
        "store_lat": d["Latitude"].astype(float),
        "store_lon": d["Longitude"].astype(float),
        # ---- outcomes / post-order information (NEVER features) ----
        "y_real_days": d["Days for shipping (real)"].astype(int),
        "y_late": d["Late_delivery_risk"].astype(int),
        "y_delivery_status": d["Delivery Status"],
        "y_order_status": d["Order Status"],
        "y_ship_date": pd.to_datetime(d["shipping date (DateOrders)"], format="%m/%d/%Y %H:%M"),
        "y_profit": d["Order Profit Per Order"].astype(float),
    })
    out["y_delay_days"] = out["y_real_days"] - out["scheduled_days"]
    # canceled / fraud orders never shipped -> no delivery outcome
    out["shipped"] = ~out["y_delivery_status"].eq("Shipping canceled")
    missing = out.loc[out["country_iso3"].isna(), "order_country"].unique()
    if len(missing):
        log.warning("Unmapped DataCo countries: %s", missing[:10])
    return out.sort_values(["order_date", "order_item_id"]).reset_index(drop=True)
