-- SCRIP database schema (PostgreSQL 16 + PostGIS 3). Generated from scrip/db/models.py.
-- The application also creates/updates this schema on start-up (scrip.db.session.init_db).

CREATE EXTENSION IF NOT EXISTS postgis;

CREATE TABLE IF NOT EXISTS country (
	iso3 VARCHAR(3) NOT NULL, 
	name VARCHAR(128) NOT NULL, 
	region VARCHAR(64), 
	income_group VARCHAR(64), 
	lat FLOAT, 
	lon FLOAT, 
	PRIMARY KEY (iso3)
);


CREATE TABLE IF NOT EXISTS country_indicator (
	id SERIAL NOT NULL, 
	iso3 VARCHAR(3) NOT NULL, 
	indicator VARCHAR(32) NOT NULL, 
	year INTEGER NOT NULL, 
	value FLOAT NOT NULL, 
	source VARCHAR(64) NOT NULL, 
	is_synthetic BOOLEAN NOT NULL, 
	PRIMARY KEY (id), 
	CONSTRAINT uq_country_ind_year UNIQUE (iso3, indicator, year)
);

CREATE INDEX IF NOT EXISTS ix_country_indicator_iso3 ON country_indicator (iso3);
CREATE INDEX IF NOT EXISTS ix_country_indicator_indicator ON country_indicator (indicator);

CREATE TABLE IF NOT EXISTS demand_forecast (
	id SERIAL NOT NULL, 
	department VARCHAR(64) NOT NULL, 
	week DATE NOT NULL, 
	actual FLOAT, 
	q10 FLOAT NOT NULL, 
	q50 FLOAT NOT NULL, 
	q90 FLOAT NOT NULL, 
	split VARCHAR(8) NOT NULL, 
	model_version VARCHAR(64) NOT NULL, 
	PRIMARY KEY (id)
);

CREATE INDEX IF NOT EXISTS ix_demand_forecast_department ON demand_forecast (department);
CREATE INDEX IF NOT EXISTS ix_demand_forecast_week ON demand_forecast (week);

CREATE TABLE IF NOT EXISTS executive_report (
	id SERIAL NOT NULL, 
	title VARCHAR(256) NOT NULL, 
	markdown TEXT NOT NULL, 
	generator VARCHAR(32) NOT NULL, 
	payload JSON NOT NULL, 
	created_at TIMESTAMP WITH TIME ZONE DEFAULT now() NOT NULL, 
	PRIMARY KEY (id)
);


CREATE TABLE IF NOT EXISTS facility (
	id VARCHAR(16) NOT NULL, 
	name VARCHAR(128) NOT NULL, 
	kind VARCHAR(16) NOT NULL, 
	iso3 VARCHAR(3) NOT NULL, 
	city VARCHAR(128) NOT NULL, 
	lat FLOAT NOT NULL, 
	lon FLOAT NOT NULL, 
	market VARCHAR(32), 
	is_synthetic BOOLEAN NOT NULL, 
	PRIMARY KEY (id)
);


CREATE TABLE IF NOT EXISTS ingestion_run (
	id SERIAL NOT NULL, 
	source VARCHAR(64) NOT NULL, 
	status VARCHAR(16) NOT NULL, 
	rows INTEGER NOT NULL, 
	params JSON NOT NULL, 
	error TEXT, 
	finished_at TIMESTAMP WITH TIME ZONE, 
	created_at TIMESTAMP WITH TIME ZONE DEFAULT now() NOT NULL, 
	PRIMARY KEY (id)
);

CREATE INDEX IF NOT EXISTS ix_ingestion_run_source ON ingestion_run (source);

CREATE TABLE IF NOT EXISTS model_version (
	id SERIAL NOT NULL, 
	name VARCHAR(64) NOT NULL, 
	version VARCHAR(64) NOT NULL, 
	path VARCHAR(512) NOT NULL, 
	metrics JSON NOT NULL, 
	data_kind VARCHAR(16) NOT NULL, 
	is_active BOOLEAN NOT NULL, 
	created_at TIMESTAMP WITH TIME ZONE DEFAULT now() NOT NULL, 
	PRIMARY KEY (id), 
	UNIQUE (name, version)
);

CREATE INDEX IF NOT EXISTS ix_model_version_name ON model_version (name);

CREATE TABLE IF NOT EXISTS network_edge (
	id SERIAL NOT NULL, 
	src_id VARCHAR(16) NOT NULL, 
	dst_id VARCHAR(16) NOT NULL, 
	share FLOAT NOT NULL, 
	mode VARCHAR(16) NOT NULL, 
	origin_port VARCHAR(8), 
	dest_port VARCHAR(8), 
	transit_days FLOAT NOT NULL, 
	is_synthetic BOOLEAN NOT NULL, 
	PRIMARY KEY (id)
);

CREATE INDEX IF NOT EXISTS ix_network_edge_src_id ON network_edge (src_id);
CREATE INDEX IF NOT EXISTS ix_network_edge_dst_id ON network_edge (dst_id);

CREATE TABLE IF NOT EXISTS news_article (
	id SERIAL NOT NULL, 
	url VARCHAR(1024) NOT NULL, 
	title TEXT NOT NULL, 
	domain VARCHAR(256), 
	source_country VARCHAR(64), 
	language VARCHAR(32), 
	published_at TIMESTAMP WITH TIME ZONE, 
	query VARCHAR(256), 
	source VARCHAR(32) NOT NULL, 
	PRIMARY KEY (id), 
	UNIQUE (url)
);

CREATE INDEX IF NOT EXISTS ix_news_article_published_at ON news_article (published_at);

CREATE TABLE IF NOT EXISTS port (
	locode VARCHAR(8) NOT NULL, 
	name VARCHAR(128) NOT NULL, 
	iso3 VARCHAR(3), 
	lat FLOAT NOT NULL, 
	lon FLOAT NOT NULL, 
	source VARCHAR(64) NOT NULL, 
	is_major BOOLEAN NOT NULL, 
	PRIMARY KEY (locode)
);

CREATE INDEX IF NOT EXISTS ix_port_iso3 ON port (iso3);

CREATE TABLE IF NOT EXISTS risk_score (
	id SERIAL NOT NULL, 
	entity_type VARCHAR(16) NOT NULL, 
	entity_id VARCHAR(32) NOT NULL, 
	as_of DATE NOT NULL, 
	p_disruption_90d FLOAT NOT NULL, 
	risk_score FLOAT NOT NULL, 
	components JSON NOT NULL, 
	model_version VARCHAR(64) NOT NULL, 
	created_at TIMESTAMP WITH TIME ZONE DEFAULT now() NOT NULL, 
	PRIMARY KEY (id)
);

CREATE INDEX IF NOT EXISTS ix_risk_score_entity_type ON risk_score (entity_type);
CREATE INDEX IF NOT EXISTS ix_risk_entity_asof ON risk_score (entity_type, entity_id, as_of);
CREATE INDEX IF NOT EXISTS ix_risk_score_as_of ON risk_score (as_of);
CREATE INDEX IF NOT EXISTS ix_risk_score_entity_id ON risk_score (entity_id);

CREATE TABLE IF NOT EXISTS risk_signal (
	id SERIAL NOT NULL, 
	source_kind VARCHAR(16) NOT NULL, 
	source_ref VARCHAR(1024) NOT NULL, 
	iso3 VARCHAR(3), 
	port_locode VARCHAR(8), 
	category VARCHAR(32) NOT NULL, 
	severity FLOAT NOT NULL, 
	confidence FLOAT NOT NULL, 
	extractor VARCHAR(32) NOT NULL, 
	text TEXT NOT NULL, 
	published_at TIMESTAMP WITH TIME ZONE, 
	created_at TIMESTAMP WITH TIME ZONE DEFAULT now() NOT NULL, 
	PRIMARY KEY (id)
);

CREATE INDEX IF NOT EXISTS ix_risk_signal_iso3 ON risk_signal (iso3);
CREATE INDEX IF NOT EXISTS ix_risk_signal_published_at ON risk_signal (published_at);
CREATE INDEX IF NOT EXISTS ix_risk_signal_category ON risk_signal (category);

CREATE TABLE IF NOT EXISTS shipment (
	order_item_id SERIAL NOT NULL, 
	order_id INTEGER NOT NULL, 
	order_date TIMESTAMP WITHOUT TIME ZONE NOT NULL, 
	shipping_mode VARCHAR(32) NOT NULL, 
	market VARCHAR(32) NOT NULL, 
	order_region VARCHAR(64) NOT NULL, 
	country_iso3 VARCHAR(3), 
	department VARCHAR(64) NOT NULL, 
	category VARCHAR(64) NOT NULL, 
	scheduled_days INTEGER NOT NULL, 
	real_days INTEGER, 
	late BOOLEAN, 
	quantity INTEGER NOT NULL, 
	sales FLOAT NOT NULL, 
	split VARCHAR(8) NOT NULL, 
	source VARCHAR(32) NOT NULL, 
	PRIMARY KEY (order_item_id)
);

CREATE INDEX IF NOT EXISTS ix_shipment_order_date ON shipment (order_date);
CREATE INDEX IF NOT EXISTS ix_shipment_country_iso3 ON shipment (country_iso3);
CREATE INDEX IF NOT EXISTS ix_shipment_order_id ON shipment (order_id);
CREATE INDEX IF NOT EXISTS ix_shipment_market ON shipment (market);

CREATE TABLE IF NOT EXISTS simulation_run (
	id SERIAL NOT NULL, 
	name VARCHAR(128) NOT NULL, 
	scenario JSON NOT NULL, 
	n_scenarios INTEGER NOT NULL, 
	seed INTEGER NOT NULL, 
	summary JSON NOT NULL, 
	created_at TIMESTAMP WITH TIME ZONE DEFAULT now() NOT NULL, 
	PRIMARY KEY (id)
);


CREATE TABLE IF NOT EXISTS supplier (
	id VARCHAR(16) NOT NULL, 
	name VARCHAR(128) NOT NULL, 
	tier INTEGER NOT NULL, 
	iso3 VARCHAR(3) NOT NULL, 
	city VARCHAR(128) NOT NULL, 
	locode VARCHAR(8), 
	lat FLOAT NOT NULL, 
	lon FLOAT NOT NULL, 
	commodity VARCHAR(64) NOT NULL, 
	department VARCHAR(64) NOT NULL, 
	annual_spend_usd FLOAT NOT NULL, 
	capacity_units_wk FLOAT NOT NULL, 
	unit_cost_usd FLOAT NOT NULL, 
	lead_time_days FLOAT NOT NULL, 
	lead_time_cv FLOAT NOT NULL, 
	quality_score FLOAT NOT NULL, 
	financial_health FLOAT NOT NULL, 
	single_source BOOLEAN NOT NULL, 
	is_synthetic BOOLEAN NOT NULL, 
	PRIMARY KEY (id)
);

CREATE INDEX IF NOT EXISTS ix_supplier_iso3 ON supplier (iso3);

CREATE TABLE IF NOT EXISTS trade_flow (
	id SERIAL NOT NULL, 
	reporter_iso3 VARCHAR(3) NOT NULL, 
	partner_iso3 VARCHAR(3) NOT NULL, 
	year INTEGER NOT NULL, 
	flow VARCHAR(2) NOT NULL, 
	cmd_code VARCHAR(16) NOT NULL, 
	value_usd FLOAT NOT NULL, 
	source VARCHAR(64) NOT NULL, 
	PRIMARY KEY (id), 
	UNIQUE (reporter_iso3, partner_iso3, year, flow, cmd_code)
);

CREATE INDEX IF NOT EXISTS ix_trade_flow_reporter_iso3 ON trade_flow (reporter_iso3);
CREATE INDEX IF NOT EXISTS ix_trade_flow_partner_iso3 ON trade_flow (partner_iso3);

CREATE TABLE IF NOT EXISTS weather_alert (
	id VARCHAR(256) NOT NULL, 
	event VARCHAR(128) NOT NULL, 
	severity VARCHAR(32), 
	certainty VARCHAR(32), 
	urgency VARCHAR(32), 
	area_desc TEXT, 
	headline TEXT, 
	onset TIMESTAMP WITH TIME ZONE, 
	expires TIMESTAMP WITH TIME ZONE, 
	lat FLOAT, 
	lon FLOAT, 
	source VARCHAR(32) NOT NULL, 
	PRIMARY KEY (id)
);


CREATE TABLE IF NOT EXISTS shipment_prediction (
	order_item_id INTEGER NOT NULL, 
	model_version VARCHAR(64) NOT NULL, 
	p_late FLOAT NOT NULL, 
	delay_q10 FLOAT NOT NULL, 
	delay_q50 FLOAT NOT NULL, 
	delay_q90 FLOAT NOT NULL, 
	PRIMARY KEY (order_item_id), 
	FOREIGN KEY(order_item_id) REFERENCES shipment (order_item_id)
);


-- PostGIS geography columns (generated from lat/lon) + GiST indexes
DO $$ BEGIN
              IF NOT EXISTS (SELECT 1 FROM information_schema.columns WHERE table_name='country' AND column_name='geom') THEN
                ALTER TABLE country ADD COLUMN geom geography(Point,4326)
                  GENERATED ALWAYS AS (CASE WHEN lat IS NULL OR lon IS NULL THEN NULL
                                            ELSE ST_SetSRID(ST_MakePoint(lon, lat), 4326)::geography END) STORED;
              END IF; END $$;
DO $$ BEGIN
              IF NOT EXISTS (SELECT 1 FROM information_schema.columns WHERE table_name='port' AND column_name='geom') THEN
                ALTER TABLE port ADD COLUMN geom geography(Point,4326)
                  GENERATED ALWAYS AS (CASE WHEN lat IS NULL OR lon IS NULL THEN NULL
                                            ELSE ST_SetSRID(ST_MakePoint(lon, lat), 4326)::geography END) STORED;
              END IF; END $$;
DO $$ BEGIN
              IF NOT EXISTS (SELECT 1 FROM information_schema.columns WHERE table_name='supplier' AND column_name='geom') THEN
                ALTER TABLE supplier ADD COLUMN geom geography(Point,4326)
                  GENERATED ALWAYS AS (CASE WHEN lat IS NULL OR lon IS NULL THEN NULL
                                            ELSE ST_SetSRID(ST_MakePoint(lon, lat), 4326)::geography END) STORED;
              END IF; END $$;
DO $$ BEGIN
              IF NOT EXISTS (SELECT 1 FROM information_schema.columns WHERE table_name='facility' AND column_name='geom') THEN
                ALTER TABLE facility ADD COLUMN geom geography(Point,4326)
                  GENERATED ALWAYS AS (CASE WHEN lat IS NULL OR lon IS NULL THEN NULL
                                            ELSE ST_SetSRID(ST_MakePoint(lon, lat), 4326)::geography END) STORED;
              END IF; END $$;
DO $$ BEGIN
              IF NOT EXISTS (SELECT 1 FROM information_schema.columns WHERE table_name='weather_alert' AND column_name='geom') THEN
                ALTER TABLE weather_alert ADD COLUMN geom geography(Point,4326)
                  GENERATED ALWAYS AS (CASE WHEN lat IS NULL OR lon IS NULL THEN NULL
                                            ELSE ST_SetSRID(ST_MakePoint(lon, lat), 4326)::geography END) STORED;
              END IF; END $$;
CREATE INDEX IF NOT EXISTS ix_country_geom ON country USING GIST (geom);
CREATE INDEX IF NOT EXISTS ix_port_geom ON port USING GIST (geom);
CREATE INDEX IF NOT EXISTS ix_supplier_geom ON supplier USING GIST (geom);
CREATE INDEX IF NOT EXISTS ix_facility_geom ON facility USING GIST (geom);
CREATE INDEX IF NOT EXISTS ix_weather_alert_geom ON weather_alert USING GIST (geom);
