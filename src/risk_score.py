"""Probability -> 0-100 risk score -> Low / Medium / High, for applications and customers."""
from __future__ import annotations

import joblib
import numpy as np
import pandas as pd

from .config import (MODELS_DIR, PROCESSED_DIR, RISK_BAND_LOW_MAX, RISK_BAND_MEDIUM_MAX,
                     TARGET)
from .data_load import load_raw
from .features import FEATURES, build_application_features, customer_features


def risk_score(proba: np.ndarray | pd.Series) -> np.ndarray:
    """risk_score = round(P(default) * 100), an integer in [0, 100]."""
    return np.clip(np.rint(np.asarray(proba) * 100), 0, 100).astype(int)


def risk_category(score: np.ndarray | pd.Series) -> np.ndarray:
    s = np.asarray(score)
    return np.where(s <= RISK_BAND_LOW_MAX, "Low Risk",
                    np.where(s <= RISK_BAND_MEDIUM_MAX, "Medium Risk", "High Risk"))


def load_model(path=MODELS_DIR / "default_model.pkl") -> dict:
    return joblib.load(path)


def score_applications(tables: dict[str, pd.DataFrame], bundle: dict) -> pd.DataFrame:
    """Score every loan application (all 7,500, not just disbursed ones)."""
    df = build_application_features(tables)
    proba = bundle["pipeline"].predict_proba(df[bundle["features"]])[:, 1]
    out = df[["application_id", "customer_id", "application_date", "loan_type",
              "requested_amount", "approval_status", TARGET]].copy()
    out["default_probability"] = proba.round(4)
    out["risk_score"] = risk_score(proba)
    out["risk_category"] = risk_category(out["risk_score"])
    out["predicted_default"] = (proba >= bundle["threshold"]).astype(int)
    return out


def score_customers(tables: dict[str, pd.DataFrame], bundle: dict, scored_apps: pd.DataFrame) -> pd.DataFrame:
    """One row per customer (feeds the dashboard's scored_customers table).

    * Customers with applications: mean P(default) across their applications.
    * Customers with none (~22%): scored on a 'reference profile' - their own bureau,
      demographic and transaction features, with application-level fields left blank so
      the pipeline imputes training medians. Flagged via scored_basis.
    """
    g = scored_apps.groupby("customer_id").agg(
        default_probability=("default_probability", "mean"),
        n_applications=("application_id", "count")).reset_index()
    g["scored_basis"] = "applications"

    cust = customer_features(tables["customers"], tables["credit_history"], tables["transactions"])
    missing = cust[~cust["customer_id"].isin(g["customer_id"])].copy()
    if len(missing):
        missing["applicant_monthly_income"] = missing["annual_income"] / 12
        for col in FEATURES:
            if col not in missing.columns:
                missing[col] = np.nan
        p = bundle["pipeline"].predict_proba(missing[bundle["features"]])[:, 1]
        ref = pd.DataFrame({"customer_id": missing["customer_id"].values,
                            "default_probability": p, "n_applications": 0,
                            "scored_basis": "reference_profile"})
        g = pd.concat([g, ref], ignore_index=True)

    g["default_probability"] = g["default_probability"].round(4)
    g["risk_score"] = risk_score(g["default_probability"])
    g["risk_category"] = risk_category(g["risk_score"])
    c = tables["customers"][["customer_id", "city", "state", "employment_type", "annual_income"]]
    h = tables["credit_history"][["customer_id", "credit_score", "credit_utilization_ratio",
                                  "num_late_payments_90d", "num_defaults_prior"]]
    return (g.merge(c, on="customer_id").merge(h, on="customer_id")
             .sort_values("risk_score", ascending=False).reset_index(drop=True))


def main() -> None:
    tables, bundle = load_raw(), load_model()
    apps = score_applications(tables, bundle)
    custs = score_customers(tables, bundle, apps)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    apps.to_csv(PROCESSED_DIR / "scored_applications.csv", index=False)
    custs.to_csv(PROCESSED_DIR / "scored_customers.csv", index=False)
    print(custs["risk_category"].value_counts().to_string())
    print(custs["risk_score"].describe().round(1).to_string())


if __name__ == "__main__":
    main()
