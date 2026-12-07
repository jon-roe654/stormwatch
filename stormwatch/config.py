"""Central configuration. No magic numbers elsewhere in stormwatch/ (see the project rules)."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_RAW = ROOT / "data" / "raw"
DATA_WARDS = ROOT / "data" / "wards"  # one processed folder per extra ward (ward picker)
DEFAULT_WARD = "Jayanagar East"  # its data lives in data/processed (the original dev ward)


def ward_slug(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", name.casefold()).strip("_")


def ward_dir(name: str) -> Path:
    """Processed-data folder of a ward."""
    return ROOT / "data" / "processed" if name == DEFAULT_WARD else DATA_WARDS / ward_slug(name)


# STORMWATCH_WARD selects the ward for every pipeline step (set by the ward picker).
DEV_WARD = os.environ.get("STORMWATCH_WARD", DEFAULT_WARD)
DATA_PROCESSED = ward_dir(DEV_WARD)
FIGURES = ROOT / "report" / "figures"
BENCH_RESULTS = ROOT / "bench" / "results"

# Coordinate reference systems.
CRS_WGS84 = "EPSG:4326"
CRS_UTM43N = "EPSG:32643"  # metres, used for all distance computations

# ---------------------------------------------------------------- dev subset
# Phase 1: restrict the pipeline to one ward while developing.
DEV_MODE = True
# DEV_WARD (above) is the ward name in the 225-ward map; Jayanagar East by default.
# (west, south, east, north) in WGS84. Fallback box around Jayanagar, used for
# OSM / Open-Meteo downloads only when no ward boundary file names DEV_WARD.
DEV_BBOX = (77.572, 12.915, 77.600, 12.945)
# Whole-city box for non-dev runs.
CITY_BBOX = (77.45, 12.83, 77.78, 13.14)


def active_bbox() -> tuple[float, float, float, float]:
    """Bounding box (west, south, east, north) for the current mode."""
    return DEV_BBOX if DEV_MODE else CITY_BBOX


# ---------------------------------------------------------------- cleaning (SPEC 4)
DEDUP_RADIUS_M = 0.5  # step 1: duplicate points within this radius, same species
SPECIES_MAX_EDIT = 3  # step 2: max edit distance to accept a canonical species match
SNAP_MAX_DIST_M = 25.0  # step 3: trees farther than this from a road get impact 0
SNAP_SAMPLE_STEP_M = 10.0  # spacing of sample points along edges for the k-d tree
SNAP_CANDIDATES = 8  # nearest edge-sample points examined per tree

# ---------------------------------------------------------------- road graph
OSM_NETWORK_TYPE = "drive"
# Default speeds (km/h) by OSM highway class when maxspeed is missing.
ROAD_CLASS_SPEED_KMH: dict[str, float] = {
    "motorway": 60.0,
    "trunk": 45.0,
    "primary": 35.0,
    "secondary": 30.0,
    "tertiary": 25.0,
    "unclassified": 20.0,
    "residential": 20.0,
    "living_street": 10.0,
    "service": 15.0,
}
DEFAULT_SPEED_KMH = 20.0
HOSPITAL_TAGS = {"amenity": ["hospital"]}
FIRE_STATION_TAGS = {"amenity": ["fire_station"]}
POWER_LINE_TAGS = {"power": ["line", "minor_line"]}
HOSPITAL_SEARCH_KM = 8.0  # SPEC 5.2: hospitals within 8 km of the ward are sinks
OSM_RETRIES = 5  # extra attempts after an Overpass server error (exponential backoff)
OSM_RETRY_WAIT_S = 15.0  # first backoff wait; doubles each attempt
# Overpass endpoint: the kumi.systems mirror (overpass-api.de rate-limits multi-ward builds);
# STORMWATCH_OVERPASS_URL overrides it, an empty value means the OSMnx default.
OVERPASS_URL: str | None = os.environ.get(
    "STORMWATCH_OVERPASS_URL", "https://overpass.kumi.systems/api") or None
# Endpoint for hospital / fire-station / power-line feature queries (small; main server).
OVERPASS_POI_URL: str = os.environ.get(
    "STORMWATCH_OVERPASS_POI_URL", "https://overpass-api.de/api")
# scripts/build_wards.py: whole-ward retries after a failure, waiting for Overpass to reset.
WARD_BUILD_RETRIES = 2
WARD_BUILD_COOLDOWN_S = 600.0
# bench/city_plan.py: wards planned at once (low priority; small to keep the laptop usable).
CITY_PLAN_WORKERS = 2

# ---------------------------------------------------------------- weather
OPEN_METEO_URL = "https://api.open-meteo.com/v1/forecast"
OPEN_METEO_HOURLY = ("wind_speed_10m", "wind_gusts_10m", "precipitation")
WEATHER_GRID_STEP_DEG = 0.05  # ~5.5 km; Open-Meteo native grid is ~1-11 km
WEATHER_FORECAST_DAYS = 2
HTTP_TIMEOUT_S = 30.0

# ---------------------------------------------------------------- shortest paths (SPEC 5.1)
# Hot loops (Dijkstra, A*) run under numba @njit; False runs the identical source as plain
# Python, which is slower but easier to step through for the report.
USE_NUMBA = True
N_LANDMARKS = 16  # ALT landmarks, farthest-point selection
LANDMARK_SEED = 0  # picks the first landmark; later ones are deterministic
MAX_MATRIX_CANDIDATES = 2000  # SPEC 5.1: dense travel matrix for M <= 2000 candidates
BENCH_N_PAIRS = 1000  # random (s, t) pairs for the Dijkstra vs ALT benchmark
BENCH_N_PAIRS_PY = 100  # subset for the slow plain-Python variants (heap comparison)
BENCH_SEED = 42

# ---------------------------------------------------------------- impact / max-flow (SPEC 5.2)
FLOW_EPS = 1e-9  # residual capacities at or below this count as saturated
# Per-lane flow constant (vehicles/hour/lane) by OSM class: arterial > residential.
FLOW_PER_LANE_VPH: dict[str, float] = {
    "motorway": 1800.0,
    "trunk": 1600.0,
    "primary": 1400.0,
    "secondary": 1200.0,
    "tertiary": 1000.0,
    "unclassified": 700.0,
    "residential": 600.0,
    "living_street": 300.0,
    "service": 300.0,
}
DEFAULT_FLOW_PER_LANE_VPH = 600.0
# Lanes assumed when OSM has no `lanes` tag (93% of dev-ward edges); "_link" classes use
# their parent class.
DEFAULT_LANES: dict[str, float] = {
    "motorway": 3.0,
    "trunk": 3.0,
    "primary": 2.0,
    "secondary": 2.0,
    "tertiary": 1.0,
    "residential": 1.0,
}
DEFAULT_LANES_OTHER = 1.0
LANE_WIDTH_M = 3.5  # road width = lanes x lane width (for the tree blocking term)
# Road classes whose nodes count as homes (super-source side of the ward network).
RESIDENTIAL_CLASSES = frozenset({"residential", "living_street", "unclassified", "service"})
DETOUR_TOP_FRAC = 0.05  # exact detour cost for the top 5% of edges by criticality
# The census carries no tree heights; this ASSUMED height (not data) is used when height_m is
# missing, and such trees are flagged height_assumed=True.
DEFAULT_TREE_HEIGHT_M = 10.0
POWER_LINE_WEIGHT = 0.5  # added to w_i when a power line lies within the tree's height
BENCH_FLOW_SIZES = (50, 200, 800)  # random-graph node counts for the max-flow benchmark
BENCH_FLOW_DEGREE = 4  # random-graph average out-degree
BENCH_FLOW_REPEATS = 5

# ---------------------------------------------------------------- complaints (SPEC 5.3-5.4)
FUZZY_MAX_EDIT = 2  # banded edit-distance bound for the BK-tree fallback (k <= 2)
FUZZY_MIN_LEN = 4  # tokens shorter than this are never fuzzy-corrected
FUZZY_SHORT_LEN = 6  # tokens shorter than this allow only 1 edit
RESOLVER_RADIUS_M = 30.0  # k-d tree radius around the located region for candidate trees
NEAR_STREET_M = 150.0  # "on A near B": points of A within this of B (about one block)
# Probabilistic resolver: posterior over candidate trees (likelihood factors below).
RESOLVER_GPS_SIGMA_M = 15.0  # assumed phone GPS error (1-sigma, typical urban handset)
RESOLVER_REGION_SCALE_M = 30.0  # text-only: likelihood decays as exp(-d / this) off the region
RESOLVER_EPS_STREET = 0.05  # likelihood ratio for a tree NOT on a street the text names
RESOLVER_EPS_SECONDARY = 0.25  # 'on A near B': tree on the second-named street B
RESOLVER_EPS_SPECIES = 0.1  # likelihood ratio for a tree whose species the text does not name
RESOLVER_SIZE_BETA = 0.7  # "big"/"dodda" complaints: log-likelihood slope per girth z-score
RESOLVER_MAX_CAND = 400  # dispatch-point search runs over the most probable candidates
RESOLVER_MIN_CONF = 0.6  # posterior mass within RESOLVER_RADIUS_M of the dispatch point
RESOLVER_TOP_K = 3
# Wards with more near-road trees than this plan over the top ones by baseline
# risk x impact (the travel matrix is O(n^2); graph/matrix.py caps it at 2000).
PLAN_MAX_CANDIDATES = 1500
POSTERIOR_RING_MAX = 40  # dashboard: trees drawn in a complaint's posterior heat ring
DETOUR_NOTE_S = 120.0  # dashboard: mention the detour in a stop's reason above 2 min
PRIORITY_BOOST = 2.0  # a prioritised (complained-about) tree outweighs every other tree
DASH_HIGH_RISK_P = 0.015  # dashboard map/KPI: "high risk" = storm fall probability >= 1.5%
SHINGLE_K = 5  # character shingles for de-duplication
MERSENNE_61 = (1 << 61) - 1  # Rabin-Karp / MinHash modulus
RK_BASE = 257  # rolling-hash base
MINHASH_N = 128
LSH_BANDS = 32
LSH_ROWS = 4  # LSH_BANDS * LSH_ROWS must equal MINHASH_N
MINHASH_SEED = 7
DEDUP_JACCARD = 0.5  # estimated Jaccard needed to merge two complaints
COMPLAINT_DEDUP_RADIUS_M = 30.0  # ...and same matched tree or within this distance
# When either complaint has no precise location (no GPS, no confident tree), merge only on
# near-copy text that names exactly the same streets.
DEDUP_JACCARD_NO_LOCATION = 0.8
# Posterior-overlap dedup (dedup_posterior). Defaults; dedup_thresholds() picks the band
# tuned by bench/e7_dedup.py (tuning seeds only) for the observed complaint density.
DEDUP_BLOCK_M = 60.0  # spatial blocking: dispatch points within this become candidates
DEDUP_BC = 0.5  # Bhattacharyya overlap of the two tree posteriors needed to merge
DEDUP_JACCARD_LOC = 0.3  # ...together with at least this text Jaccard
DEDUP_BC_COPY = 0.1  # a near-copy text (>= DEDUP_JACCARD_NO_LOCATION) needs only this
E7_TUNE_SEEDS = (997, 998, 999)  # threshold tuning only; test seeds are 1000..
E7_GRID_BC = (0.3, 0.5, 0.7, 0.8, 0.9, 0.95)
E7_GRID_J = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7)
E7_DENSITIES = (5.0, 15.0, 50.0, 150.0, 600.0)  # incidents per km^2; real storms ~1-10
E7_SEEDS = 10
# synthetic complaints (io/synth_complaints.py -> data/processed/synth_complaints.parquet)
SYNTH_SEED = 11
SYNTH_N_INCIDENTS = 500
SYNTH_DUP_P = 0.5  # geometric: P(another report of the same incident)
SYNTH_MAX_REPORTS = 6
SYNTH_P_KANGLISH = 0.4
SYNTH_P_ABBREV = 0.5  # per word that has an abbreviation
SYNTH_P_TYPO = 0.15  # per eligible word
SYNTH_P_FORWARD = 0.6  # a repeat report is a re-typed copy of the first (forwards)
SYNTH_P_GPS = 0.3
SYNTH_P_SPECIES = 0.6  # a report names the tree's species (common name)
SYNTH_P_SIZE_WORD = 0.7  # a report on a big tree says 'big' / 'dodda'
SYNTH_BIG_QUANTILE = 0.66  # 'big' = girth above this quantile of the ward's trees
SYNTH_GPS_SIGMA_M = 15.0
SYNTH_P_CROSS_STREET = 0.8  # complaint also names a nearby crossing street
SYNTH_CROSS_MAX_M = NEAR_STREET_M  # same meaning of "near" as the resolver
E6_N_COMPLAINTS = 500
E6_GAZETTEER_SIZES = (100, 300, 1000, 3000, 10000)
E6_TEXT_REPEATS = 3
E6_MATCH_TEXTS = 100  # complaints scanned in the AC-vs-KMP timing (KMP is slow)

# ---------------------------------------------------------------- risk (SPEC 6)
# Physics-style prior p = sigmoid(a + b (gust - g_species) + c rain72 + d log girth),
# hand-set (not fitted): ~0.1%/h for an average tree in calm air, rising ~1.35x per m/s
# of gust above the species threshold, ~1.3x per 10 mm of 72 h rain.
PRIOR_A = -7.0
PRIOR_B = 0.30
PRIOR_C = 0.025
PRIOR_D = 0.40
PRIOR_LOG_GIRTH_REF = 4.6  # log(100 cm); the census has no girth, so this reference is used
# Gust (m/s) at which each brittleness class starts to fail (0 = sturdy .. 2 = brittle).
BRITTLENESS_GUST_MS = {0: 22.0, 1: 18.0, 2: 14.0}
LGBM_PARAMS = {"n_estimators": 200, "learning_rate": 0.05, "num_leaves": 15,
               "min_child_samples": 20, "subsample": 0.8, "subsample_freq": 1,
               "verbose": -1, "random_state": 0}
CASE_CONTROL_RATIO = 20  # negatives sampled per positive (SPEC 6.1)
N_CALIBRATION_BINS = 10  # ECE / reliability diagram
HIGH_RISK_P = 0.05  # storm-level fall probability that counts as "high" risk (6.4 classes)
DS_TOL = 1e-6  # Dawid-Skene stop: log-likelihood change below this
DS_MAX_ITER = 500
DS_ENTROPY_TAU = 0.8  # abstain when the Dawid-Skene posterior entropy (nats) exceeds this
N_RISK_CLASSES = 4  # arborist rating scale 1-4
# synthetic storms (io/synth_storms.py -> data/processed/synth_*.parquet)
SYNTH_N_STORMS = 6
SYNTH_STORM_HOURS = 18  # T-12 h .. T+6 h
SYNTH_STORM_PEAK_HOUR = 12
SYNTH_PEAK_GUST_MS = (18.0, 32.0)
SYNTH_N_RATERS = 5
SYNTH_RATED_TREES = 300

# ---------------------------------------------------------------- planning (later phases)
RHO = 0.7  # risk reduction from an inspection (SPEC 5.5)
LAMBDA = 1.0  # concavity of the harm surrogate (SPEC 5.5)
ALPHA = 0.1  # conformal miscoverage level (SPEC 6.4)
ALNS_TIME_BUDGET_S = 5.0
REPLAN_TIME_BUDGET_S = 2.0
SERVICE_S = 15 * 60.0  # time a crew spends at one tree (inspect / prune)
STORM_LEAD_S = 6 * 3600.0  # default time until the storm (route deadline tau)
N_CREWS = 4
W_FLOOR = 0.05  # segment weight W_j = W_FLOOR + criticality c_e (no road is worthless)
TRAVEL_EST_NEIGHBOURS = 5  # greedy cost: mean travel to this many nearest candidates
PARTIAL_ENUM_SEED = 3  # size of the seed sets for the (1 - 1/e) partial enumeration
ALNS_REMOVE_FRAC = (0.10, 0.30)
ALNS_SCORES = (33.0, 9.0, 3.0)  # new best, improved, accepted (SPEC 5.6)
ALNS_REACTION = 0.2  # adaptive weight smoothing
ALNS_SEGMENT = 50  # iterations between weight updates
ALNS_T0_FRAC = 0.05  # initial SA temperature as a fraction of the initial objective
ALNS_COOLING = 0.999
ALNS_SEED = 0
# Conformal variants under storm shift (risk/conformal_variants.py, E8)
CONFORMAL_Z_CENTER = -4.0  # logit p is centred / scaled before the shift classifier
CONFORMAL_Z_SCALE = 2.0
LOGIT_NEWTON_ITERS = 50
LOGIT_RIDGE = 1.0  # L2 penalty of the calibration-vs-test classifier
LOGIT_CLIP = 30.0  # clip log-odds so weights stay finite
ALNS_REMOVAL_TABU = True  # repair first without the trees just removed (see plan/alns.py)
ILP_MAX_TREES = 40
ILP_MAX_CREWS = 3
ILP_TIME_LIMIT_S = 60.0
RG_MAX_TREES = 15  # recursive greedy only on tiny instances
RG_BUDGET_SPLITS = 4  # budget split points tried per recursion level
E2_N_INSTANCES = 50
E2_SIZES = (15, 20, 25, 30, 35, 40)
E2_CREWS = 2
E2_LEAD_S = 2 * 3600.0
E3_N_SEEDS = 30
E1_CREWS = (2, 4, 8)
E4_DRAWS = 40  # Monte Carlo storms per (storm, weight variant) in E4
E1_LEADS_H = (3, 6, 12)


@dataclass(frozen=True)
class CensusColumns:
    """Candidate attribute names in the OpenCity census KMZ, matched case-insensitively."""

    species: tuple[str, ...] = ("species", "tree_name", "treename", "common_name", "name")
    girth: tuple[str, ...] = ("girth", "girth_cm", "girth_in_cm", "gbh")
    height: tuple[str, ...] = ("height", "height_m", "height_in_m")
    ward: tuple[str, ...] = ("ward", "ward_name", "wardname", "wardnumber", "ward_number")
    zone: tuple[str, ...] = ("zone", "zone_name", "census_zone")
    census_id: tuple[str, ...] = ("kgistreeid", "tree_id", "objectid")


CENSUS_COLUMNS = CensusColumns()
# Census species values that mean "not recorded" (the 2025-26 export uses "Others").
UNKNOWN_SPECIES = frozenset({"others", "other", "unknown", "na", "nil", "none"})
# Census records whose ID contains this are system load-test entries, not trees.
CENSUS_TEST_ID_MARKER = "loadtesting"
# Margin (degrees, ~550 m) added around the dev ward polygon when downloading OSM roads,
# so trees near the ward edge can still snap to roads just outside it.
DEV_BBOX_MARGIN_DEG = 0.005
# E10 scalability (bench/e10_scalability.py, SYNTHETIC inputs)
E10_GRAPH_SIZES = (1_000, 4_000, 16_000, 64_000, 256_000)  # city drive network ~1e5 nodes
E10_FLOW_MAX = 64_000  # Dinic only up to this graph size
E10_DROP_EDGES = 0.05
E10_QUERIES = 20
E10_POINT_SIZES = (10_000, 40_000, 160_000, 680_000)  # Bengaluru census ~6.8 lakh trees
E10_CITY_TREES = 680_000
E10_TREE_DENSITY_PER_KM2 = 920.0  # ~6.8 lakh trees over ~741 km^2
E10_CANDIDATES = (1_000, 4_000, 16_000, 64_000)
E10_PATTERNS = (100, 1_000, 10_000, 50_000)
E10_TEXT_LEN = 100_000
