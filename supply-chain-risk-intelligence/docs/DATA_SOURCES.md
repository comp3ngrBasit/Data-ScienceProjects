# Data sources and provenance

## Real data shipped in `data/raw` (unmodified; SHA-256 in `data/raw/PROVENANCE.json`)

| Dataset | File | Source | Notes |
|---|---|---|---|
| DataCo SMART Supply Chain | `dataco/DataCoSupplyChainDataset.csv` | Kaggle `shashwatwork/dataco-smart-supply-chain-for-big-data-analysis` (via public GitHub mirror) | 180,519 order lines 2015–2018. PII columns dropped at load. |
| Logistics Performance Index | `worldbank/LP.LPI.OVRL.XQ.csv` | World Bank WDI bulk export (last updated 2026-07-01) | Latest survey stored as 2022 (LPI 2023 edition). |
| Political Stability (WGI) | `worldbank/PV.EST.csv` | World Bank bulk export (2025-10-07) | to 2023 |
| Trade (% of GDP) | `worldbank/NE.TRD.GNFS.ZS.csv` | World Bank bulk export (2025-10-07) | to 2024 |
| Inflation, CPI | `worldbank/FP.CPI.TOTL.ZG.csv` | World Bank bulk export (2022-09-16) | to 2021 — refreshed by live API |
| GDP growth | `worldbank/NY.GDP.MKTP.KD.ZG.csv` | World Bank bulk export (2022-02-15) | to 2020 — refreshed by live API |
| Country metadata | `worldbank/country_metadata.csv` | World Bank | region, income group |
| Country centroids | `geo/country_centroids.csv` | gavinr/world-countries-centroids | |
| UN/LOCODE | `geo/unlocode_code_list.csv` | UNECE via datahub.io | ports (function code 1) + coordinates |

`data/reference/major_ports_reference.csv` holds city-level coordinates for 29 major ports whose
UN/LOCODE row has no coordinates (e.g. Shanghai, Jebel Ali). They are reference geography, flagged
`source=curated_reference`, and can be refined from OpenStreetMap (`ingest --source osm_ports`).

**Why snapshots?** The build environment could not reach the APIs directly, so the shipped World
Bank files are official bulk exports mirrored on GitHub. On a networked machine the live connectors
replace them: `python -m scrip.pipelines.cli ingest --source worldbank` calls
`api.worldbank.org/v2` and records the run.

## Live connectors (`backend/scrip/ingestion`)
| Source | Endpoint | Auth | Used for |
|---|---|---|---|
| World Bank | `api.worldbank.org/v2/country/all/indicator/{code}` | none | country risk index, macro features |
| UN Comtrade | `comtradeapi.un.org/public/v1/preview/C/A/HS` (or `/data/v1/get` with key) | optional `SCRIP_COMTRADE_API_KEY` | bilateral trade dependency |
| NOAA / NWS | `api.weather.gov/alerts/active` | User-Agent (`SCRIP_NOAA_USER_AGENT`) | weather risk signals (US & territories, marine zones) |
| GDELT DOC 2.0 | `api.gdeltproject.org/api/v2/doc/doc` | none (rate-limited, 5 s spacing) | news → NLP risk signals |
| OpenStreetMap | `overpass-api.de/api/interpreter` | none | port features in a bounding box |
| Kaggle | `kaggle.com/api/v1/datasets/download/...` | optional `SCRIP_KAGGLE_USERNAME/KEY` | DataCo download |

All connectors share `ingestion/http.py`: retries with exponential backoff (honours `Retry-After`),
a content-addressed raw-response cache in `data/raw/api_cache/` (re-runnable offline), and a stale-cache
fallback that is still real data. When a source is unreachable the run is recorded as `failed` with the
error — no placeholder values are ever written. GDELT/NOAA signal tables stay empty until real data arrives.

## Synthetic data (flagged `is_synthetic=true`)
* `data/synthetic/enterprise_network.json` — 9 plants, 5 DCs, 78 tier-1/tier-2 suppliers, BOM links,
  sourcing shares, spend, capacity, lead times, quality and financial-health scores. Anchored on real
  UN/LOCODE coordinates, real World Bank country risk, and real DataCo revenue mix by market × department
  (scaled ×25 to a ~$310M/yr enterprise).
* GNN training graphs — randomised networks labelled by Monte Carlo (generated at training time).
* RL environment dynamics and supplier economics.

Replace the synthetic network with your own supplier master by writing the same JSON structure (or
loading the `supplier`, `facility`, `network_edge` tables) — every downstream component reads from it.
