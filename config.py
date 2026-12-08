"""Frozen analysis choices for the Xinjiang greening-robustness study.

Thresholds below were fixed from the research plan before the full-domain
results were interpreted. Do not retune them after seeing maps.
"""

from __future__ import annotations

import os
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent
DATA_DIR = PROJECT_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
INTERIM_DIR = DATA_DIR / "interim"
OUTPUT_DIR = PROJECT_DIR / "outputs"
FIGURE_DIR = OUTPUT_DIR / "figures"
TABLE_DIR = OUTPUT_DIR / "tables"
BOUNDARY_DIR = Path(os.environ["BOUNDARY_DIR"]) if os.environ.get("BOUNDARY_DIR") else PROJECT_DIR / "boundary"
BOUNDARY_VERSION = "2026年10月版标准地图"
MAP_APPROVAL_NO = "GS（2026）4921"
MAP_NOTE = "审图号：GS（2026）4921\n边界：2026年10月版标准地图"

GEE_PROJECT = os.environ.get("GEE_PROJECT", "")

# Nested geographic grids. The 0.05° cell is an area mean of native MODIS
# pixels; the 0.1° cell is exactly 2×2 of those cells.
RES = 0.05
RES_COARSE = 0.10
LON0 = 73.4
LAT0 = 34.3
LON_MAX = 96.4
LAT_MAX = 49.2
WIDTH = 460
HEIGHT = 298
WIDTH_COARSE = 230
HEIGHT_COARSE = 149

YEAR_START = 2001
YEAR_END = 2024
YEARS = list(range(YEAR_START, YEAR_END + 1))
TRAIN_YEARS = list(range(2001, 2011))
VAL_YEARS = list(range(2011, 2017))
TEST_YEARS = list(range(2017, 2025))
PHENO_BASE_YEARS = TRAIN_YEARS
EARLY_YEARS = list(range(2001, 2006))
LATE_YEARS = list(range(2020, 2025))
STABLE_SENSOR_YEARS = list(range(2003, 2025))
SIF_YEARS = list(range(2019, 2025))
GRACE_YEARS = list(range(2003, 2024))
IRRIGATION_YEARS = list(range(2001, 2021))

GROWING_MONTHS = (4, 5, 6, 7, 8, 9, 10)
MONTH_DAYS = {4: 30, 5: 31, 6: 30, 7: 31, 8: 31, 9: 30, 10: 31}
ANCHOR_START = (4, 7)
ANCHOR_END = (10, 24)
ANCHOR_STEP_DAYS = 8
NOMINAL_MCD43_ANCHORS = 26
# MOD16A2GF has 46 composites in a calendar year (45 eight-day periods and one
# five- or six-day period at the year end). A 40-period denominator does not
# match that product.
MOD16_NOMINAL_PERIODS = 46
MOD16_HIGH_COVERAGE = 0.90
# Fixed correlation for the calendar-lag Gaussian AR(1) variance of Mann–Kendall S.
# Among 0.4, 0.5 and 0.6, this is the smallest value whose complete-null rejection
# rate stayed at or below 6% when the true series were AR(1) with correlation 0.6
# (seed 20261122, 8000 tests, 80 replicates). It is not estimated pixel by pixel
# and was not chosen to retain a greening area. The older order-lag factor 0.3
# is not the production test.
AR1_RHO = 0.6

INDICES = ("NDVI", "EVI", "NIRv")
CHAINS = ("MCD43", "MOD13")
QA_LEVELS = ("strict", "loose")
TIME_DEFS = ("mean", "p90", "pheno")
PRIMARY_INDEX = "NDVI"
PRIMARY_QA = "strict"
PRIMARY_TIME = "mean"

# Annual value is valid when the fraction of expected composites is at least this.
VALID_FRAC = 0.70
VALID_FRAC_SENSITIVITY = (0.60, 0.80)
MIN_VALID_YEARS = 20
MIN_VALID_YEARS_SHORT = 18  # for the 2003–2024 sensitivity window (22 years)

NDVI_MASKS = (0.05, 0.10, 0.15)
REFERENCE_NDVI = 0.10
PHENO_AMPLITUDE_MIN = 0.05
PHENO_THRESHOLD_FRACTION = 0.20

ROBUST_POSITIVE_FRACTION = 0.80
ROBUST_FRACTION_SENSITIVITY = (0.70, 0.90)
MIN_SCHEMES_PER_CHAIN = 6
FDR_ALPHA = 0.05
ACF_LAGS = 5

DOMINANT_FRACTION = 0.60
DOMINANT_FRACTION_SENSITIVITY = (0.50, 0.80)
STABLE_YEARS_MIN = 20
CONVERSION_RUN_YEARS = 3

BOOTSTRAP_DRAWS = 1000
SEED = 20261112
CVI_BLOCK_DEG = 1.0
AREA_BLOCK_DEG = 0.5
MECHANISM_CLUSTER_DEG = 1.0

LOW_ET_MM = 50.0
WUE_MIN_ET_MM = 50.0

ELEVATION_BINS = (1000, 2000, 3500)
# UNEP aridity classes on the 1970–2000 global AI, if that file is present.
AI_BREAKS = (0.05, 0.20, 0.50, 0.65)

ALBERS_XJ = (
    "+proj=aea +lat_1=36 +lat_2=48 +lat_0=42 +lon_0=85 "
    "+datum=WGS84 +units=m +no_defs"
)
ALBERS_CHINA = (
    "+proj=aea +lat_1=25 +lat_2=47 +lat_0=0 +lon_0=105 "
    "+datum=WGS84 +units=m +no_defs"
)

SOUTH_CITIES = (
    "巴音郭楞蒙古自治州",
    "阿克苏地区",
    "克孜勒苏柯尔克孜自治州",
    "喀什地区",
    "和田地区",
    "阿拉尔市",
    "图木舒克市",
    "铁门关市",
    "昆玉市",
)
NORTH_CITIES = (
    "伊犁哈萨克自治州",
    "博尔塔拉蒙古自治州",
    "昌吉回族自治州",
    "塔城地区",
    "阿勒泰地区",
    "乌鲁木齐市",
    "克拉玛依市",
    "石河子市",
    "五家渠市",
    "北屯市",
    "双河市",
    "可克达拉市",
    "胡杨河市",
    "白杨市",
)
EAST_CITIES = (
    "吐鲁番市",
    "哈密市",
    "新星市",
)
TARIM_ADMIN_CITIES = (
    "巴音郭楞蒙古自治州",
    "阿克苏地区",
    "克孜勒苏柯尔克孜自治州",
    "喀什地区",
    "和田地区",
    "阿拉尔市",
    "图木舒克市",
    "铁门关市",
    "昆玉市",
)

OASIS_COUNTIES = ("玛纳斯县", "呼图壁县", "昌吉市", "沙湾市", "石河子市")
WENSU_COUNTY = "温宿县"
ILI_PREFECTURE = "伊犁哈萨克自治州"

LC_CLASSES = (
    "forest",
    "shrub",
    "grass",
    "crop",
    "mosaic",
    "barren",
    "water",
    "urban",
    "snow",
    "wetland",
)
NATURAL_CLASSES = ("forest", "shrub", "grass")
NONVEG_CLASSES = ("water", "urban", "snow")

# IGBP codes in MCD12Q1 LC_Type1.
IGBP_GROUPS = {
    "forest": (1, 2, 3, 4, 5),
    "shrub": (6, 7),
    "grass": (8, 9, 10),
    "wetland": (11,),
    "crop": (12,),
    "urban": (13,),
    "mosaic": (14,),
    "snow": (15,),
    "barren": (16,),
    "water": (17,),
}
