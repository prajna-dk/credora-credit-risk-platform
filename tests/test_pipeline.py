"""Smoke / contract tests. Run with:  pytest -q"""
import numpy as np
import pandas as pd
import pytest

from src.config import LEAKAGE_COLS, MODELS_DIR, PII_COLS, SENSITIVE_COLS
from src.data_load import load_raw, validate
from src.features import FEATURES, build_application_features, build_modelling_set
from src.risk_score import risk_category, risk_score


@pytest.fixture(scope="module")
def tables():
    return load_raw()


def test_row_counts(tables):
    assert {k: len(v) for k, v in tables.items()} == {
        "customers": 5000, "credit_history": 5000, "loan_applications": 7500, "transactions": 40079}


def test_referential_integrity(tables):
    rep = validate(tables)
    assert rep["integrity_ok"], rep
    assert sum(rep["orphan_fks"].values()) == 0


def test_no_row_duplication_on_join(tables):
    assert len(build_application_features(tables)) == len(tables["loan_applications"])


def test_modelling_set_is_disbursed_only(tables):
    X, y, meta = build_modelling_set(tables)
    assert len(X) == 3403 and y.isin([0, 1]).all()
    assert abs(y.mean() - 0.234) < 0.005


def test_no_leakage_pii_or_sensitive_features():
    banned = set(LEAKAGE_COLS) | set(PII_COLS) | set(SENSITIVE_COLS)
    assert not banned & set(FEATURES)


def test_risk_score_mapping():
    assert list(risk_score(np.array([0.0, 0.123, 0.5, 1.0]))) == [0, 12, 50, 100]
    assert list(risk_category(np.array([0, 20, 21, 40, 41, 100]))) == [
        "Low Risk", "Low Risk", "Medium Risk", "Medium Risk", "High Risk", "High Risk"]


@pytest.mark.skipif(not (MODELS_DIR / "default_model.pkl").exists(), reason="model not trained")
def test_model_outputs_valid_probabilities(tables):
    from src.risk_score import load_model
    bundle = load_model()
    df = build_application_features(tables)
    p = bundle["pipeline"].predict_proba(df[bundle["features"]])[:, 1]
    assert len(p) == 7500 and ((p >= 0) & (p <= 1)).all()
    assert 0.15 < p[df["loan_default"].notna()].mean() < 0.30  # calibrated near 23% base rate
