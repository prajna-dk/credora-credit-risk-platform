"""Feature engineering. One row per loan application, transactions aggregated
to customer grain *before* joining (avoids row duplication / leakage)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import AS_OF_DATE, TARGET

CATEGORICAL = ["loan_type", "employment_type", "residence_type", "education"]

NUMERIC = [
    # demographic
    "age", "dependents", "years_at_residence", "tenure_years", "annual_income",
    # bureau
    "credit_score", "credit_utilization_ratio", "num_late_payments_30d",
    "num_late_payments_90d", "num_defaults_prior", "bankruptcies",
    "num_credit_inquiries_6m", "num_open_accounts", "oldest_account_age_months",
    "total_credit_limit", "total_outstanding_debt", "debt_to_limit",
    # application
    "requested_amount", "interest_rate", "loan_term_months", "debt_to_income_ratio",
    "collateral_flag", "applicant_monthly_income", "existing_emi", "loan_to_income",
    # transactions (6-month, per customer)
    "txn_count", "txn_inflow", "txn_outflow", "txn_net_cashflow",
    "txn_emi_outflow", "txn_avg_balance", "txn_inflow_outflow_ratio",
]
FEATURES = NUMERIC + CATEGORICAL


def transaction_features(txn: pd.DataFrame) -> pd.DataFrame:
    """Aggregate 6-month transactions to one row per customer."""
    t = txn.copy()
    t["inflow"] = np.where(t["transaction_type"] == "Credit", t["amount"], 0.0)
    t["outflow"] = np.where(t["transaction_type"] == "Debit", t["amount"], 0.0)
    t["emi"] = np.where(t["category"] == "EMI", t["amount"], 0.0)
    g = t.groupby("customer_id").agg(
        txn_count=("transaction_id", "count"),
        txn_inflow=("inflow", "sum"),
        txn_outflow=("outflow", "sum"),
        txn_emi_outflow=("emi", "sum"),
        txn_avg_balance=("balance_after", "mean"),
    )
    g["txn_net_cashflow"] = g["txn_inflow"] - g["txn_outflow"]
    g["txn_inflow_outflow_ratio"] = g["txn_inflow"] / g["txn_outflow"].replace(0, np.nan)
    return g.reset_index()


def customer_features(customers: pd.DataFrame, credit: pd.DataFrame, txn: pd.DataFrame) -> pd.DataFrame:
    """One row per customer: demographics + bureau + transaction aggregates."""
    cust = customers.copy()
    cust["tenure_years"] = (pd.Timestamp(AS_OF_DATE) - cust["customer_since"]).dt.days / 365.25
    cols = ["customer_id", "age", "dependents", "years_at_residence", "tenure_years",
            "annual_income", "employment_type", "residence_type", "education"]
    out = cust[cols].merge(credit.drop(columns=["credit_id", "as_of_date"]), on="customer_id", how="left")
    out["debt_to_limit"] = out["total_outstanding_debt"] / out["total_credit_limit"].replace(0, np.nan)
    out = out.merge(transaction_features(txn), on="customer_id", how="left")
    return out


def build_application_features(tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """One row per application with all model features (+ target, may be NaN)."""
    cust = customer_features(tables["customers"], tables["credit_history"], tables["transactions"])
    loans = tables["loan_applications"]
    df = loans.merge(cust, on="customer_id", how="left")
    df["loan_to_income"] = df["requested_amount"] / df["annual_income"].replace(0, np.nan)
    return df


def build_modelling_set(tables: dict[str, pd.DataFrame]) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    """Return (X, y, meta) for disbursed loans only (target observed)."""
    df = build_application_features(tables)
    df = df[df[TARGET].notna()].reset_index(drop=True)
    meta = df[["application_id", "customer_id", "application_date", "loan_type"]]
    return df[FEATURES], df[TARGET].astype(int), meta
