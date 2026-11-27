# Data Dictionary

Four CSVs in `datasets/`, all joined on `customer_id`. Loaded into PostgreSQL by `sql/schema.sql` + `sql/load_data.sql`.

```
customers (1) ──(1) credit_history
    │
    ├──(N) loan_applications   ← ML target: loan_default
    └──(N) transactions
```

## `customers.csv` — 5,000 rows · PK `customer_id`

| Column | Type | Description |
|---|---|---|
| customer_id | VARCHAR (PK) | e.g. `CUST100001` |
| first_name, last_name | VARCHAR | Name *(PII — never used for modelling)* |
| gender | VARCHAR | Male / Female / Other *(excluded from model)* |
| date_of_birth | DATE | *(PII — excluded)* |
| age | INT | Years, 21–74 in this extract |
| marital_status | VARCHAR | Single / Married / Divorced / Widowed *(excluded from model)* |
| dependents | INT | 0–6 |
| education | VARCHAR | Highest education level |
| employment_type | VARCHAR | Salaried / Self-Employed / Business Owner / Retired / Unemployed |
| occupation | VARCHAR | Job title |
| annual_income | NUMERIC | INR per year |
| city, state | VARCHAR | 20 cities / 13 states *(excluded from model; used in dashboard)* |
| residence_type | VARCHAR | Owned / Rented / Mortgaged / Family Owned |
| years_at_residence | INT | |
| email, phone | VARCHAR | *(PII — excluded)* |
| kyc_status | VARCHAR | Verified / Pending / Rejected |
| customer_since | DATE | Relationship start |

## `credit_history.csv` — 5,000 rows · PK `credit_id` · FK `customer_id` (1:1)

One bureau snapshot per customer, all dated **2024-06-30**.

| Column | Type | Description |
|---|---|---|
| credit_id | VARCHAR (PK) | |
| customer_id | VARCHAR (FK, unique) | |
| as_of_date | DATE | Snapshot date |
| credit_score | INT | 300–900 |
| num_open_accounts | INT | |
| num_credit_inquiries_6m | INT | Hard inquiries, last 6 months |
| credit_utilization_ratio | NUMERIC | 0–1 |
| num_late_payments_30d / _90d | INT | Payments 30+ / 90+ days late |
| num_defaults_prior | INT | Prior recorded defaults |
| bankruptcies | INT | |
| total_credit_limit | NUMERIC | INR |
| total_outstanding_debt | NUMERIC | INR |
| oldest_account_age_months | INT | |

## `loan_applications.csv` — 7,500 rows · PK `application_id` · FK `customer_id` (N:1)

Applications span **2022-07-01 → 2024-06-29**.

| Column | Type | Description |
|---|---|---|
| application_id | VARCHAR (PK) | e.g. `APP800001` |
| customer_id | VARCHAR (FK) | |
| application_date | DATE | |
| loan_type | VARCHAR | Personal / Home / Auto / Education / Business / Gold |
| loan_purpose | VARCHAR | |
| requested_amount | NUMERIC | INR |
| loan_term_months | INT | |
| interest_rate | NUMERIC | Offered annual rate, % |
| applicant_monthly_income | NUMERIC | Declared at application, INR |
| existing_emi | NUMERIC | Existing monthly obligations, INR |
| debt_to_income_ratio | NUMERIC | (existing + new EMI) / monthly income |
| collateral_flag | INT | 1 = collateral offered |
| approval_status | VARCHAR | Approved / Rejected / Under Review — **post-decision, excluded from model** |
| approved_amount | NUMERIC | **Post-decision, excluded** |
| decision_date | DATE | NULL for *Under Review* (173 rows) — **excluded** |
| disbursed_flag | INT | 1 = disbursed (= every *Approved* row) — **excluded** |
| **loan_default** | INT (**target**) | 1 = defaulted, 0 = repaid; **NULL for non-disbursed** (4,097 rows) |

## `transactions.csv` — 40,079 rows · PK `transaction_id` · FK `customer_id` (N:1)

Covers **2024-01-01 → 2024-06-29** only (last six months).

| Column | Type | Description |
|---|---|---|
| transaction_id | VARCHAR (PK) | |
| customer_id | VARCHAR (FK) | |
| transaction_date | DATE | |
| transaction_type | VARCHAR | Credit / Debit |
| category | VARCHAR | Salary, Shopping, Utilities, EMI, Dining, Travel, ATM, Transfer, Investment, Insurance, Refund |
| channel | VARCHAR | UPI / Debit Card / Credit Card / Net Banking / ATM / Branch |
| amount | NUMERIC | INR, ≥ 0 |
| balance_after | NUMERIC | Account balance after the transaction |

## Engineered features (`src/features.py`)

| Feature | Definition |
|---|---|
| tenure_years | (2024-06-30 − customer_since) in years |
| debt_to_limit | total_outstanding_debt / total_credit_limit |
| loan_to_income | requested_amount / annual_income |
| txn_count, txn_inflow, txn_outflow | Per-customer 6-month aggregates |
| txn_net_cashflow | inflow − outflow |
| txn_emi_outflow | Sum of debits with category = EMI |
| txn_avg_balance | Mean `balance_after` |
| txn_inflow_outflow_ratio | inflow / outflow |

## Data notes & known quirks

* **Referential integrity is clean**: 0 duplicate PKs, 0 orphan FKs, credit_history is strictly 1:1.
* **Two e-mail addresses are shared by different customers** (distinct IDs/phones/cities). The schema therefore does *not* declare `email UNIQUE`.
* **1,096 customers (21.9%) have no loan application.**
* **Approval rate dips in June 2024** mostly because applications are still *Under Review* (right-censoring), not because of a policy change.
* Bureau data is a **single snapshot**, so "credit score trends" can only be shown across applicant cohorts, not per-customer history.
