# Data Analyst Portfolio: SQL · Tableau · Excel · Python · Hive

> Reworked edition of [DataAnalystPortfolioProjects](https://github.com/PriyankaJhaTheAnalyst/DataAnalystPortfolioProjects) by **Priyanka Jha** ([LinkedIn](https://www.linkedin.com/in/priyankajhatheanalyst/)). The analyses, dashboards and workbooks are her work.

## What changed in this edition

- **New front end:** a portfolio website (`index.html`). Project cards filterable by tool, a detail view per project with a dashboard gallery, links to the live Tableau Public versions, and a syntax-highlighted viewer for every SQL / HiveQL script and the Python notebook's code.
- **Repository reorganised** into `sql/`, `postgresql/`, `hive/`, `python/`, `excel/` and `visuals/`, with file names without spaces or special characters (they broke GitHub links). Links in this README are now relative, so they work in any fork.
- **SQL fix** in `sql/covid19_data_exploration.sql`: the *Total Cases vs Total Deaths* query computed `total_cases / population` under the name `death_percentage`. It now computes `total_deaths / total_cases`, and the *Total Cases vs Population* query's column is renamed to `percent_population_infected`.
- Removed two duplicate dashboard images from the root folder.

Open `index.html` in a browser, or serve the folder (`python -m http.server`). After editing `site/projects.json` or a script, run `python site/build.py` to rebuild the page.

## Projects

| Project | Tools | Files |
|---|---|---|
| Instagram Clone: user engagement analysis | SQL, Tableau | [EDA script](sql/instagram_clone_eda.sql) · [schema & data](sql/instagram_clone_schema_and_data.sql) · [dashboard](https://public.tableau.com/views/InstagramCloneDataAnalysisDashboard/InstagramCloneDataAnalysisDashboard) |
| COVID-19 data exploration | SQL | [script](sql/covid19_data_exploration.sql) |
| Nashville Housing data cleaning | SQL | [script](sql/nashville_housing_data_cleaning.sql) |
| Construction bidding BI challenge | PostgreSQL | [script](postgresql/bi_challenge.sql) · [slides](https://drive.google.com/file/d/1JIDnsaLXAx2qnWM86yfrRKLWF5B_ofHU/view?usp=sharing) |
| NYC Yellow Taxi case study | Hadoop / Hive | [HiveQL](hive/nyc_yellow_taxi_case_study.hql) |
| Movie industry EDA | Python | [notebook](python/movie_industry_eda.ipynb) |
| Superstore (5 dashboards), Retail Pricing, E-commerce Sales, GROVER case study, Municipality, World Bank CO₂, London Bus Safety, #MakeoverMonday WFH | Tableau | see `index.html` for previews and Tableau Public links |
| Sales performance dashboard | Excel | [workbook](excel/sales_performance_dashboard.xlsx) |
| LOOKUP, INDEX, MATCH, SUMIFS | Excel | [workbook](excel/lookup_index_match_sumifs.xlsx) |
| Pivot tables, pivot charts, slicers | Excel | [workbook](excel/pivot_tables_charts_slicers.xlsx) |
| Scenario Manager & Solver | Excel | [workbook](excel/scenario_manager_solver.xlsx) |

![Instagram Clone dashboard](visuals/InstagramCloneDashboard.png)
