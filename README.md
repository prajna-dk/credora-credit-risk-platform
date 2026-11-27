<div align="center">

# 📊 Credora — Credit Risk & Loan Approval Analytics Platform

**End-to-end retail-lending risk analytics: governed SQL data model → default-prediction ML → calibrated 0–100 risk score → interactive decision dashboard.**

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![PostgreSQL](https://img.shields.io/badge/PostgreSQL-14%2B-4169E1?logo=postgresql&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-XGBoost%20%7C%20SHAP-F7931E?logo=scikitlearn&logoColor=white)
![Streamlit](https://img.shields.io/badge/Dashboard-Streamlit-FF4B4B?logo=streamlit&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green)

</div>

---

## Why this project exists

Credora Finance (a fictional Indian retail lender) decides loans on a single bureau score plus individual judgement: decisions are inconsistent, there is no forward-looking default estimate, and leadership only sees problems in hindsight. This platform closes those four gaps for a book of **5,000 customers, 7,500 loan applications and ~40,000 transactions**:

| Gap | What this repo delivers |
|---|---|
| Fragmented data | One relational model joining customers, bureau, applications and transactions with enforced PK/FK/CHECK constraints |
| Inconsistent approvals | A calibrated **P(default)** and **0–100 risk score** (Low / Medium / High) for every applicant |
| No forward-looking risk | A leakage-controlled, cross-validated default model with explainability (SHAP + feature importance) |
| No early warning | A Streamlit dashboard: KPIs, trends, geography and a filterable high-risk watchlist |

> The platform is **decision support** — it gives underwriters a defensible second opinion; it does not replace them.

## Headline results

| | |
|---|---|
| Portfolio | 3,403 disbursed loans · **46.4 %** approval rate (decided apps) · **23.4 %** observed default rate · ≈ ₹441 cr disbursed |
| Champion model | Calibrated Logistic Regression, chosen on cross-validated ROC-AUC (test set never used for selection) |
| Held-out ROC-AUC | **0.71** (CV 0.74) &nbsp;·&nbsp; recall 0.65 &nbsp;·&nbsp; precision 0.37 |
| Calibration | mean predicted PD 22.3 % vs 23.4 % observed |
| Risk bands (test loans) | Low **12 %** → Medium **33 %** → High **48 %** observed default rate |
| Top drivers | debt-to-income · credit score · loan-to-income · income · recent late payments |

> **Honest note:** the PRD aspired to ROC-AUC ≥ 0.80. On this data the ceiling is ≈ 0.72–0.74 — all four algorithms land within 0.02 AUC of each other and the best single feature reaches only 0.68. Hitting 0.80 would need post-decision leakage, which is explicitly excluded. Full reasoning in the [model card](models/model_card.md).

<p align="center">
  <img src="reports/figures/roc_curves.png" width="380" alt="ROC curves"/>
  <img src="reports/figures/shap_summary.png" width="440" alt="SHAP summary"/>
</p>

## Architecture

```mermaid
flowchart LR
    A[(4 CSV datasets)] --> B[PostgreSQL<br/>schema + constraints + indexes]
    A --> C[Feature engineering<br/>join on customer_id<br/>txns → customer grain]
    C --> D[Modelling<br/>LogReg · Tree · RF · XGBoost<br/>5-fold CV · calibration]
    D --> E[Risk score<br/>round&#40;P×100&#41; → Low/Med/High]
    E --> F[scored_customers<br/>CSV + SQL table]
    B --> G[10 analytical SQL queries]
    F --> H[Streamlit dashboard<br/>8 components + filters]
    B --> H
```

## Quick start

**Prerequisites:** Python 3.10+ · (optional) PostgreSQL 14+ for the SQL layer.

```bash
git clone https://github.com/<your-username>/credora-credit-risk-platform.git
cd credora-credit-risk-platform

python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt                         # or requirements-lock.txt for exact versions

python -m src.pipeline        # validate → train 4 models → score all applications & customers  (~2–3 min)
streamlit run dashboard/app.py
```

`python -m src.pipeline` is fully re-runnable and deterministic (seed 42): it regenerates `models/default_model.pkl`, everything in `reports/` and `datasets/processed/`.

<details>
<summary><b>Run individual stages / use <code>make</code></b></summary>

```bash
python -m src.data_load       # integrity report only (PKs, FKs, ranges)
python -m src.train           # train, tune, evaluate, save model + reports
python -m src.risk_score      # score applications and customers
pytest -q                     # tests

make setup | validate | pipeline | test | dashboard | db | analysis
```
</details>

### SQL layer (PostgreSQL)

```bash
createdb credora
psql -d credora -v ON_ERROR_STOP=1 -f sql/schema.sql      # tables, constraints, indexes
psql -d credora -v ON_ERROR_STOP=1 -f sql/load_data.sql   # \copy the 4 CSVs (run from repo root)
psql -d credora -f sql/analysis.sql                       # the 10 analytical queries
psql -d credora -f sql/load_scores.sql                    # load model output into scored_customers
```

Or simply `make db`. Verified on PostgreSQL 16: all 5,000 / 5,000 / 7,500 / 40,079 rows load with every constraint enforced.

| # | Query | # | Query |
|---|---|---|---|
| 7.1 | Credit-score bands | 7.6 | Loan-amount distribution by type |
| 7.2 | Monthly approval trend | 7.7 | Monthly approval stats + value |
| 7.3 | Income × employment segmentation | 7.8 | Risk categorisation (score + utilisation) |
| 7.4 | Rule-based high-risk list | 7.9 | 6-month transaction behaviour |
| 7.5 | Default rate by loan type | 7.10 | Default rate by risk driver |

## Repository layout

```
credora-credit-risk-platform/
├── datasets/                 # raw data (customers, credit_history, loan_applications, transactions)
│   └── processed/            #   generated scores (git-ignored)
├── sql/
│   ├── schema.sql            # DDL, constraints, indexes, scored_customers table
│   ├── load_data.sql         # bulk \copy of the CSVs
│   ├── analysis.sql          # 10 analytical queries
│   └── load_scores.sql       # model output → scored_customers
├── notebooks/                # executed, in order:
│   ├── 01_eda.ipynb
│   ├── 02_feature_engineering.ipynb
│   ├── 03_modeling.ipynb
│   └── 04_risk_scoring.ipynb
├── src/
│   ├── config.py             # paths, seeds, risk bands, excluded columns
│   ├── data_load.py          # load + integrity validation (+ optional Postgres load)
│   ├── features.py           # feature engineering
│   ├── train.py              # tuning, comparison, calibration, SHAP, artefacts
│   ├── risk_score.py         # P(default) → 0–100 score → Low/Med/High
│   └── pipeline.py           # one-command end-to-end run
├── models/
│   ├── default_model.pkl     # champion pipeline + threshold
│   └── model_card.md
├── reports/                  # metrics.json, model_comparison.csv, importances, figures/
├── dashboard/app.py          # Streamlit dashboard
├── documentation/
│   ├── PRD.docx              # original product requirements
│   └── data_dictionary.md
├── tests/                    # pytest suite
├── .github/workflows/        # CI (tests + pipeline) and SQL load check
├── Makefile · requirements.txt · requirements-lock.txt · LICENSE
```

## Method in brief

* **Population:** disbursed loans only — the only rows with an observed outcome (3,403; 23.4 % default).
* **Features (36):** demographics, bureau, application, and 6-month transaction aggregates. Transactions are aggregated **to customer grain before joining**, so the join never duplicates application rows (asserted in tests).
* **Leakage control:** `approval_status`, `approved_amount`, `decision_date`, `disbursed_flag` are excluded. PII and protected attributes (gender, marital status, city/state) are excluded from the model.
* **Evaluation:** 80/20 stratified split; 5-fold stratified CV for tuning and champion selection; test set touched once for reporting.
* **Calibration:** sigmoid calibration so `risk_score = round(P × 100)` is a real probability, not an artefact of class weighting.
* **Bands:** Low ≤ 20 · Medium 21–40 · High > 40 (tuned from the PRD's 33/66 starting point, which leaves High nearly empty at a 23 % base rate; thresholds live in `src/config.py`).
* **Explainability:** ranked importances + SHAP; full write-up in the [model card](models/model_card.md).

## Dashboard

All 8 PRD components, with sidebar filters (loan type · state · risk category · application month):

1. Approval rate (KPI + trend) 2. Default rate by loan type 3. Customer risk distribution (donut) 4. Credit-score trends 5. Geographic distribution 6. Monthly applications 7. Approval vs rejection trends 8. Filterable high-risk watchlist (CSV download)

Contact details (name, e-mail, phone) are never shown.

## PRD success metrics — status

| Target | Status |
|---|---|
| ROC-AUC ≥ 0.80 | ❌ 0.71 — data-limited (see above) |
| Recall ≥ 0.70 | ❌ 0.65 on test (≥ 0.70 on out-of-fold train) |
| 0 orphan FKs, constraints enforced | ✅ |
| All 10 SQL queries run | ✅ verified on PostgreSQL 16 |
| 8 dashboard components, filterable | ✅ |
| Feature importance + model card | ✅ |
| Re-runs end-to-end, reproducible | ✅ `python -m src.pipeline` |

## Known limitations

* **Temporal leakage risk:** the bureau snapshot (30 Jun 2024) and transaction window (Jan–Jun 2024) post-date most applications (from Jul 2022). Production use needs point-in-time features.
* **Reject-inference gap:** the model never saw rejected applicants; their scores (and those of the 1,096 customers with no application, flagged `scored_basis = reference_profile`) are extrapolations.
* **Fairness:** age, employment type and income remain as features and can act as proxies; no formal bias audit yet.
* **Data:** credit history is one snapshot per customer, so "credit-score trends" are shown across applicant cohorts.
* The June 2024 approval-rate dip is mostly applications still *Under Review*, not a policy change.

## Roadmap

Real-time scoring API (FastAPI) · drift monitoring & scheduled retraining · fair-lending review · bureau time-series features · champion–challenger registry · collections-prioritisation model.

## Data

The CSVs describe a **fictional lender and appear to be synthetic**; any names, e-mails and phone numbers do not belong to real people. If you replace them with real data, remove the PII columns from the committed files (see [`documentation/data_dictionary.md`](documentation/data_dictionary.md)). Full column definitions and quirks (e.g. two shared e-mail addresses, so `email` is not `UNIQUE`) are documented there.

## License

[MIT](LICENSE) © 2026 — add your name in `LICENSE`.

---
<sub>Built from the Credora Finance PRD (`documentation/PRD.docx`) — project code CRDA-RISK-2024.</sub>
