"""Load the raw CSVs, validate referential integrity, optionally load PostgreSQL."""
from __future__ import annotations

import argparse
import os
import subprocess
import sys

import pandas as pd

from .config import DATA_DIR, ROOT

TABLES = {
    "customers": ("customers.csv", ["customer_since", "date_of_birth"]),
    "credit_history": ("credit_history.csv", ["as_of_date"]),
    "loan_applications": ("loan_applications.csv", ["application_date", "decision_date"]),
    "transactions": ("transactions.csv", ["transaction_date"]),
}


def load_raw(data_dir=DATA_DIR) -> dict[str, pd.DataFrame]:
    """Return the four raw tables as DataFrames with parsed dates."""
    out = {}
    for name, (fname, dates) in TABLES.items():
        out[name] = pd.read_csv(data_dir / fname, parse_dates=dates)
    return out


def validate(tables: dict[str, pd.DataFrame]) -> dict[str, object]:
    """Check PKs, FKs and key business constraints. Returns a report dict."""
    c, h = tables["customers"], tables["credit_history"]
    l, t = tables["loan_applications"], tables["transactions"]
    ids = set(c["customer_id"])
    report = {
        "rows": {k: len(v) for k, v in tables.items()},
        "duplicate_pks": {
            "customers": int(c["customer_id"].duplicated().sum()),
            "credit_history": int(h["credit_id"].duplicated().sum()),
            "loan_applications": int(l["application_id"].duplicated().sum()),
            "transactions": int(t["transaction_id"].duplicated().sum()),
        },
        "orphan_fks": {
            "credit_history": int((~h["customer_id"].isin(ids)).sum()),
            "loan_applications": int((~l["customer_id"].isin(ids)).sum()),
            "transactions": int((~t["customer_id"].isin(ids)).sum()),
        },
        "credit_history_not_1to1": int(h["customer_id"].duplicated().sum()),
        "credit_score_out_of_range": int((~h["credit_score"].between(300, 900)).sum()),
        "utilization_out_of_range": int((~h["credit_utilization_ratio"].between(0, 1)).sum()),
        "decision_before_application": int((l["decision_date"] < l["application_date"]).sum()),
        "default_rate_disbursed": float(l["loan_default"].dropna().mean()),
        "customers_without_applications": int((~c["customer_id"].isin(l["customer_id"])).sum()),
        "shared_emails": int(c["email"].duplicated().sum()),
    }
    problems = (
        sum(report["duplicate_pks"].values())
        + sum(report["orphan_fks"].values())
        + report["credit_history_not_1to1"]
        + report["credit_score_out_of_range"]
        + report["utilization_out_of_range"]
        + report["decision_before_application"]
    )
    report["integrity_ok"] = problems == 0
    return report


def load_to_postgres(dbname: str = "credora") -> None:
    """Create schema and bulk-load CSVs with psql (requires psql on PATH)."""
    for script in ("sql/schema.sql", "sql/load_data.sql"):
        subprocess.run(
            ["psql", "-d", dbname, "-v", "ON_ERROR_STOP=1", "-f", script],
            cwd=ROOT, check=True, env=os.environ,
        )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--postgres", metavar="DBNAME", help="also load into this PostgreSQL database")
    args = ap.parse_args()
    rep = validate(load_raw())
    for k, v in rep.items():
        print(f"{k}: {v}")
    if args.postgres:
        load_to_postgres(args.postgres)
    sys.exit(0 if rep["integrity_ok"] else 1)
