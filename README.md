<div align="center">

# Applied AI & ML Projects

**Computer vision, time-series forecasting, geospatial ML, optimisation and AI automation, built end to end with FastAPI, React, Streamlit, MLflow and Docker.**

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/YOLO%20%C2%B7%20PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)
![React](https://img.shields.io/badge/React-20232A?logo=react&logoColor=61DAFB)
![MLflow](https://img.shields.io/badge/MLflow-0194E2?logo=mlflow&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-2496ED?logo=docker&logoColor=white)

</div>

Each folder is a self-contained project with its own README, setup instructions and results. Projects are grouped by origin, so it is clear what I built and what I extended.

## Original projects

| Project | What it is | Stack |
|---|---|---|
| [mma-fight-intel](mma-fight-intel/) | **AI-Powered MMA Fight Intelligence.** Video processing, YOLO pose tracking, action recognition, fighter-pattern intelligence and next-move prediction, with model evaluation and management (phases 1–6) | YOLO, PyTorch, FastAPI, React |
| [mma-fight-intel-phases](mma-fight-intel-phases/) | The same project as delivered at the end of each phase (1–6) | — |
| [energy-grid-intelligence](energy-grid-intelligence/) | **Energy Consumption & Grid Intelligence.** Walk-forward forecasting (8 models plus a TSO benchmark), peak-load and extreme-value analysis, consensus anomaly detection, weather sensitivity (GAM, SHAP), PyMC Bayesian regression, PDF reports | FastAPI, Streamlit, PostgreSQL, MLflow, Docker |
| [supply-chain-forecasting](supply-chain-forecasting/) | Lightweight demand-forecasting and inventory-planning pipeline: leakage-safe 28-day forecasts, backtests against baselines, policy simulation, HTML dashboard | LightGBM, pandas |
| [pharmacy-ai-assistant](pharmacy-ai-assistant/) | Prototype control panel for an omnichannel pharmacy AI receptionist (voice, WhatsApp, Instagram, Facebook, web; FR/EN/TR) with Duty Mode and medical-escalation rules | HTML, JS, LLM prompt design |
| [inbox-command-center](inbox-command-center/) | Gmail command-center dashboard with auto-labelling. Screenshots and demo only; the source is not included | Gmail automation |
| [scip-supply-chain-platform](scip-supply-chain-platform/) | Snapshot of **SCIP**. The maintained version lives in its own repository: [scip-supply-chain-intelligence](https://github.com/comp3ngrBasit/scip-supply-chain-intelligence) | — |
| [urban-mobility-intelligence](urban-mobility-intelligence/) | Snapshot of **Urban Mobility Intelligence**. The maintained version lives in its own repository: [urban-mobility-intelligence](https://github.com/comp3ngrBasit/urban-mobility-intelligence) | — |

## Extended open-source projects

These build on other people's open-source work. I added new front ends, fixes and documentation, and each folder lists its upstream project, license and a **What changed** section.

| Project | Upstream | What I added |
|---|---|---|
| [d365-integration-scheduler](d365-integration-scheduler/) | Microsoft Recurring Integrations Scheduler (MIT) | Browser-based Integration Console: job designer, Quartz cron editor with next-run preview, 24-hour run timeline, Schedule.xml import/export |
| [fleetbase-logistics-os](fleetbase-logistics-os/) | Fleetbase (AGPL-3.0) | New Dispatch Console replacing the Ember console: KPI dashboard, live Leaflet map, order workflow, fleet and places views |
| [cow-queue-vision](cow-queue-vision/) | cow-project by Carlos Salguero et al. (MIT) | Improved YOLO detector with a local occupancy log and optional S3, plus a Milking Queue Monitor dashboard |
| [supply-chain-delivery-analytics](supply-chain-delivery-analytics/) | Analysis by Seema Kumari | Interactive dashboard (filters, trends, bottlenecks, lane risk lookup), dataset compression, notebook fixes |
| [data-analyst-portfolio](data-analyst-portfolio/) | Portfolio by Priyanka Jha | Portfolio website with dashboard galleries and code viewer, repository reorganisation, SQL fix |
| [supply-chain-resource-hub](supply-chain-resource-hub/) | Curated supply-chain list (CC0) | Fixes and a searchable web directory generated from the README |

## Author

**Abdul Basit**, AI/ML Engineer · [LinkedIn](https://www.linkedin.com/in/basit26) · [Upwork](https://www.upwork.com/freelancers/~013f6ffa1df8abb18e) · [Fiverr](https://www.fiverr.com/s/NeddWrR) · [GitHub](https://github.com/comp3ngrBasit)
