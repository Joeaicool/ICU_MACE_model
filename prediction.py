"""Complete-case inference for the locked ICU sepsis MACE random forest."""

from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.special import expit, logit

ROOT = Path(__file__).resolve().parent
META = json.loads((ROOT / "model_metadata.json").read_text(encoding="utf-8"))
FEATURES = META["features"]
THRESHOLD = META["threshold"]


@lru_cache(maxsize=1)
def load_model():
    path = ROOT / "RF_PSO_best.pkl"
    if sha256(path.read_bytes()).hexdigest() != META["model_sha256"]:
        raise ValueError("The model file failed its integrity check.")
    model = joblib.load(path)
    if list(model.classes_) != [0, 1] or model.n_features_in_ != len(FEATURES):
        raise ValueError("The classifier and input specification do not match.")
    # Fixed tree accumulation order makes repeated predictions deterministic.
    model.n_jobs = 1
    return model


def standardize(frame: pd.DataFrame) -> np.ndarray:
    if not frame.columns.is_unique or set(frame.columns) != set(FEATURES):
        raise ValueError("Supply all five model measurements.")
    values = frame.loc[:, FEATURES].to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("Enter a measured value for every input.")
    if np.any(values < 0) or np.any(frame["Temperature"].to_numpy(dtype=float) <= 0):
        raise ValueError("Check the units and enter nonnegative laboratory values and a positive temperature.")
    return (values - np.array(META["mean"])) / np.array(META["scale"])


def score(frame: pd.DataFrame):
    raw = load_model().predict_proba(standardize(frame))[:, 1]
    cal = META["calibration"]
    clipped = np.clip(raw, META["eps"], 1 - META["eps"])
    probability = expit(cal["intercept"] + cal["slope"] * logit(clipped))
    return raw, probability, (probability >= THRESHOLD).astype(int)
