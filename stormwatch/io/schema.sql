-- StormWatch-BLR PostGIS schema (SPEC section 4, "Data model").
CREATE EXTENSION IF NOT EXISTS postgis;

CREATE TABLE IF NOT EXISTS node (
    id           BIGINT PRIMARY KEY,
    geom         geometry(Point, 4326) NOT NULL,
    is_hospital  BOOLEAN NOT NULL DEFAULT FALSE,
    is_depot     BOOLEAN NOT NULL DEFAULT FALSE
);

CREATE TABLE IF NOT EXISTS edge (
    id          BIGINT PRIMARY KEY,
    u           BIGINT NOT NULL REFERENCES node(id),
    v           BIGINT NOT NULL REFERENCES node(id),
    length_m    DOUBLE PRECISION NOT NULL,
    travel_s    DOUBLE PRECISION NOT NULL,
    road_class  TEXT,
    geom        geometry(LineString, 4326),
    crit_score  DOUBLE PRECISION
);

CREATE TABLE IF NOT EXISTS tree (
    id               BIGINT PRIMARY KEY,
    geom             geometry(Point, 4326) NOT NULL,
    species_raw      TEXT,
    species_clean    TEXT,
    girth_cm         DOUBLE PRECISION,
    height_m         DOUBLE PRECISION,
    census_zone      TEXT,
    ward             TEXT,
    nearest_edge_id  BIGINT REFERENCES edge(id),
    snap_dist_m      DOUBLE PRECISION,
    impact_w         DOUBLE PRECISION,
    p_base           DOUBLE PRECISION,
    dq_flag          BOOLEAN NOT NULL DEFAULT FALSE
);
CREATE INDEX IF NOT EXISTS tree_geom_idx ON tree USING GIST (geom);

CREATE TABLE IF NOT EXISTS forecast (
    cell_id  INTEGER NOT NULL,
    ts       TIMESTAMPTZ NOT NULL,
    wind_ms  DOUBLE PRECISION,
    gust_ms  DOUBLE PRECISION,
    rain_mm  DOUBLE PRECISION,
    PRIMARY KEY (cell_id, ts)
);

CREATE TABLE IF NOT EXISTS complaint (
    id               BIGSERIAL PRIMARY KEY,
    ts               TIMESTAMPTZ NOT NULL,
    text             TEXT NOT NULL,
    lat              DOUBLE PRECISION,
    lon              DOUBLE PRECISION,
    matched_tree_id  BIGINT REFERENCES tree(id),
    cluster_id       BIGINT,
    match_score      DOUBLE PRECISION
);

CREATE TABLE IF NOT EXISTS rating (
    tree_id   BIGINT NOT NULL REFERENCES tree(id),
    rater_id  TEXT NOT NULL,
    label     SMALLINT NOT NULL CHECK (label BETWEEN 1 AND 4),
    ts        TIMESTAMPTZ NOT NULL
);

CREATE TABLE IF NOT EXISTS crew (
    id           SERIAL PRIMARY KEY,
    depot_node   BIGINT REFERENCES node(id),
    shift_start  TIMESTAMPTZ,
    shift_end    TIMESTAMPTZ,
    skill        TEXT
);

CREATE TABLE IF NOT EXISTS plan (
    id          BIGSERIAL PRIMARY KEY,
    created_ts  TIMESTAMPTZ NOT NULL DEFAULT now(),
    storm_eta   TIMESTAMPTZ NOT NULL,
    objective   DOUBLE PRECISION,
    solver      TEXT,
    gap         DOUBLE PRECISION
);

CREATE TABLE IF NOT EXISTS plan_stop (
    plan_id        BIGINT NOT NULL REFERENCES plan(id),
    crew_id        INTEGER NOT NULL REFERENCES crew(id),
    seq            INTEGER NOT NULL,
    tree_id        BIGINT NOT NULL REFERENCES tree(id),
    eta            TIMESTAMPTZ,
    marginal_gain  DOUBLE PRECISION,
    PRIMARY KEY (plan_id, crew_id, seq)
);

CREATE TABLE IF NOT EXISTS fall_event (
    id               BIGSERIAL PRIMARY KEY,
    ts               TIMESTAMPTZ NOT NULL,
    geom             geometry(Point, 4326),
    matched_tree_id  BIGINT REFERENCES tree(id),
    source_url       TEXT
);
