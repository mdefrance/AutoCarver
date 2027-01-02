"""Public datasets with a multiclass or an ordinal target, downloaded from OpenML and cleaned, for scores.py."""

import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

RAW = Path(__file__).parent / "data" / "openml"
MAX_ROWS, MAX_COLUMNS = 60000, 50  # larger files are drawn at random down to this, fixed seed

# name: (OpenML id, target)
MULTICLASS = {
    "gesture_phase": (4538, "Phase"),
    "jungle_chess": (41027, "class"),
    "okcupid": (41440, "job"),
    "optdigits": (28, "class"),
    "pendigits": (32, "class"),
    "satimage": (182, "class"),
    "sdss17": (46955, "ObjectType"),
    "student_dropout": (46960, "AcademicOutcome"),
    "texture": (40499, "Class"),
    "theorem_proving": (1475, "Class"),
    "traffic": (43641, "violation_type"),
    "wall_robot": (1497, "Class"),
}
ORDINAL = {
    "air_quality": (46762, "Air_Quality"),
    "clothing_rating": (43663, "Rating"),
    "credit_priority": (46519, "approved_flag"),
    "credit_score": (45938, "Credit_Score"),
    "diabetes": (4541, "readmitted"),
    "injury_severity": (40672, "class"),
    "nursery": (26, "class"),
    "road_safety": (42803, "Accident_Severity"),
    "wine_quality": (46964, "median_wine_quality"),
}
# levels of the targets that are not numbers in the right order; rows with another value are left out
LEVELS = {
    "air_quality": ["Good", "Moderate", "Poor", "Hazardous"],
    "credit_priority": ["P4", "P3", "P2", "P1"],
    "credit_score": ["Poor", "Standard", "Good"],
    "diabetes": ["NO", ">30", "<30"],
    "injury_severity": ["4", "6", "5", "2", "1"],  # none, possible, evident, incapacitating, fatal
    "nursery": ["not_recom", "very_recom", "priority", "spec_prior"],
    "road_safety": ["3", "2", "1"],  # slight, serious, fatal
}
# identifiers, texts, dates, columns nested in another one, and columns that give the target away
DROP = {
    "clothing_rating": "Unnamed:_0 Title Review_Text Recommended_IND Class_Name Department_Name".split(),
    "credit_priority": ["prospectid", "credit_score"],
    "credit_score": ["ID", "Customer_ID", "Name", "SSN", "Month", "Type_of_Loan"],
    "sdss17": ["plate", "fiber_ID"],
}
# columns kept, when they are a selection
NUMBERS = {
    "okcupid": ["age", "height"],
    "traffic": ["latitude", "longitude", "year", "minute_of_day"],
    "diabetes": """time_in_hospital num_lab_procedures num_procedures num_medications number_outpatient number_emergency
        number_inpatient number_diagnoses""".split(),
    "road_safety": """Age_of_Driver Engine_Capacity_(CC) Age_of_Vehicle Longitude Latitude Number_of_Vehicles
        Number_of_Casualties Age_of_Casualty 1st_Road_Number minute_of_day""".split(),
}
CATEGORIES = {
    "diabetes": """race gender admission_type_id discharge_disposition_id admission_source_id payer_code
        medical_specialty metformin repaglinide glimepiride glipizide glyburide pioglitazone rosiglitazone
        insulin change diabetesMed""".split(),
    "road_safety": """Vehicle_Type Vehicle_Manoeuvre Junction_Location Skidding_and_Overturning
        Hit_Object_off_Carriageway Vehicle_Leaving_Carriageway 1st_Point_of_Impact Journey_Purpose_of_Driver
        Sex_of_Driver Propulsion_Code Police_Force Day_of_Week 1st_Road_Class Road_Type Junction_Detail
        Junction_Control Light_Conditions Weather_Conditions Road_Surface_Conditions Urban_or_Rural_Area
        Casualty_Class Sex_of_Casualty Casualty_Type Pedestrian_Location""".split(),
}
ORDERED = {
    "credit_score": {"Credit_Mix": ["Bad", "Standard", "Good"]},
    "diabetes": {
        "age": [f"[{a}-{a + 10})" for a in range(0, 100, 10)],
        "weight": [*(f"[{a}-{a + 25})" for a in range(0, 200, 25)), ">200"],
        "max_glu_serum": ["Norm", ">200", ">300"],
        "A1Cresult": ["Norm", ">7", ">8"],
    },
    "nursery": {
        "parents": ["usual", "pretentious", "great_pret"],
        "has_nurs": ["proper", "less_proper", "improper", "critical", "very_crit"],
        "form": ["complete", "completed", "incomplete", "foster"],
        "children": ["1", "2", "3", "more"],
        "housing": ["convenient", "less_conv", "critical"],
        "social": ["nonprob", "slightly_prob", "problematic"],
        "health": ["recommended", "priority", "not_recom"],
    },
    # codes, in increasing order
    "road_safety": dict.fromkeys(
        ["Speed_limit", "Age_Band_of_Driver", "Casualty_IMD_Decile", "Driver_Home_Area_Type"], None
    ),
}


def text(values: pd.Series) -> pd.Series:
    """Categories as text ("9.0" becomes "9"), missing values as None."""
    missing = ("nan", "?", "_", "_______", "(blank)", "")
    named = values.astype(object).map(
        lambda v: f"{v:g}" if isinstance(v, float) else str(v).strip(), na_action="ignore"
    )
    return named.where(named.notna() & ~named.isin(missing), None).astype(object)


def minutes(values: pd.Series) -> pd.Series:
    parts = values.str.split(":", expand=True).astype(float)
    return parts[0] * 60 + parts[1]


def clean(name: str, d: pd.DataFrame, target: str) -> pd.DataFrame:
    """One row per person, accident or stop, so that none is on both train and test."""
    if name == "diabetes":
        d = d.sample(frac=1, random_state=0).drop_duplicates("patient_nbr")
        return d.assign(**{c: d[c].where(d[c] != "None") for c in ("max_glu_serum", "A1Cresult")})
    if name == "road_safety":
        d = d.dropna(subset=[target]).sample(frac=1, random_state=0).drop_duplicates("Accident_Index")
        return d.assign(minute_of_day=minutes(d["Time"]))
    if name == "traffic":
        d = d.sample(frac=1, random_state=0).drop_duplicates(["date", "time", "location"])
        # before November 2016, the file only holds citations
        return d[pd.to_datetime(d["date"]) >= "2016-11-01"].assign(minute_of_day=lambda x: minutes(x["time"]))
    if name == "okcupid":
        return d
    if name == "credit_score":
        d = d.sample(frac=1, random_state=0).drop_duplicates("Customer_ID")
        age = d["Credit_History_Age"].astype(object).str.extract(r"(\d+) Years and (\d+)").astype(float)
        d["Credit_History_Age"] = age[0] * 12 + age[1]
    return d.drop(columns=DROP.get(name, [])).drop_duplicates()


def is_category(name: str, values: pd.Series) -> bool:
    if name == "injury_severity":  # numbers are codes, but for the age and the results of tests
        return values.name not in ("AGE", "ALCOHOL_TEST_RESULT") and "RESULTS" not in values.name
    return values.name == "Clothing_ID" or values.dtype == bool or not pd.api.types.is_numeric_dtype(values)


def load(name: str) -> dict:
    """Features, target as whole numbers from 0, and the type of each column."""
    number, target = (MULTICLASS | ORDINAL)[name]
    path = RAW / f"{number}.pq"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        folder = f"https://data.openml.org/datasets/{number // 10000:04d}/{number:04d}"
        urllib.request.urlretrieve(f"{folder}/dataset_{number}.pq", path)
    d = pd.read_parquet(path)
    if len(d) > MAX_ROWS and name not in NUMBERS:
        d = d.sample(MAX_ROWS, random_state=0)
    d = clean(name, d, target)
    ordered = ORDERED.get(name, {})
    if name in NUMBERS:
        numbers, categories = NUMBERS[name], CATEGORIES.get(name, [])
    else:
        columns = list(d.columns.drop(target))
        categories = [c for c in columns if is_category(name, d[c]) and c not in ordered]
        numbers = [c for c in columns if c not in categories and c not in ordered]
    X = pd.DataFrame(
        {c: d[c].astype(float) if c in numbers else text(d[c]) for c in d if c in {*numbers, *categories, *ordered}}
    )
    if name == "credit_priority":
        X[numbers] = X[numbers].where(X[numbers] != -99999)
    if name not in NUMBERS:
        X = X[[c for c in X if X[c].isna().mean() <= 0.95 and X[c].nunique() > 1]]
        if X.shape[1] > MAX_COLUMNS:
            drawn = np.random.default_rng(number).choice(X.columns.to_numpy(), MAX_COLUMNS, replace=False)
            X = X[[c for c in X if c in drawn]]
    y = d[target]
    if name in LEVELS:
        y = text(y).map({level: i for i, level in enumerate(LEVELS[name])})
        X, y = X[y.notna()], y[y.notna()]
    elif name in MULTICLASS:
        y = y.astype(str)
    return {
        "target": "multiclass" if name in MULTICLASS else "ordinal",
        "X": X.reset_index(drop=True),
        "y": (y.rank(method="dense").astype(int) - 1).reset_index(drop=True).rename("target"),
        # optbinning only bins numbers for a multiclass target: the comparison is on them
        "numericals": [c for c in numbers if c in X],
        "categoricals": [c for c in categories if c in X and name in ORDINAL],
        "ordinals": {c: levels or sorted(X[c].dropna().unique(), key=float) for c, levels in ordered.items() if c in X},
    }


def split(case: dict, n: int, seed: int, most: int = 20000) -> dict[str, tuple[pd.DataFrame, pd.Series]]:
    """Train (``n`` rows), dev (``n / 2``) and test (the others, at most ``most``)."""
    n_dev = n // 2
    rows = np.random.default_rng([n, seed]).permutation(len(case["y"]))[: n + n_dev + most]
    X, y = case["X"].iloc[rows].reset_index(drop=True), case["y"].iloc[rows].reset_index(drop=True)
    X = X[[*case["numericals"], *case["categoricals"], *case["ordinals"]]]
    # AutoCarver refuses missing values and categories that are not on train: for every method, they get the most common
    # value of train (the median for numbers)
    for c in X:
        train = X.loc[: n - 1, c]
        late = X[c].isna() & (not train.isna().any())
        if c in case["categoricals"]:
            late |= X[c].notna() & ~X[c].isin(train)
        if late.any():
            X.loc[late, c] = train.median() if c in case["numericals"] else train.mode()[0]
    parts = {"train": slice(0, n), "dev": slice(n, n + n_dev), "test": slice(n + n_dev, None)}
    return {k: (X.iloc[s].reset_index(drop=True), y.iloc[s].reset_index(drop=True)) for k, s in parts.items()}
