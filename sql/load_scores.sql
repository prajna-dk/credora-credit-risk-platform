-- =====================================================================
-- Load model output into scored_customers (run from repo root, AFTER
-- `python -m src.pipeline` has produced datasets/processed/scored_customers.csv)
--   psql -d credora -f sql/load_scores.sql
-- =====================================================================
TRUNCATE scored_customers;

CREATE TEMP TABLE stage_scores (
    customer_id VARCHAR(12), default_probability NUMERIC, n_applications SMALLINT,
    scored_basis VARCHAR(30), risk_score SMALLINT, risk_category VARCHAR(12),
    city TEXT, state TEXT, employment_type TEXT, annual_income NUMERIC,
    credit_score INT, credit_utilization_ratio NUMERIC,
    num_late_payments_90d INT, num_defaults_prior INT
);
\copy stage_scores FROM 'datasets/processed/scored_customers.csv' CSV HEADER

INSERT INTO scored_customers (customer_id, default_probability, risk_score, risk_category, n_applications, scored_basis)
SELECT customer_id, default_probability, risk_score, risk_category, n_applications, scored_basis
FROM stage_scores;

-- Sanity check: risk mix
SELECT risk_category, COUNT(*) AS customers, ROUND(AVG(risk_score),1) AS avg_score
FROM scored_customers GROUP BY risk_category ORDER BY MIN(risk_score);
