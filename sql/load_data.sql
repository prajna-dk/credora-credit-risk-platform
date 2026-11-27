-- =====================================================================
-- Bulk load the four CSVs (run from the repository root, AFTER schema.sql)
--   psql -d credora -f sql/schema.sql
--   psql -d credora -f sql/load_data.sql
-- Order matters: customers is the parent of every other table.
-- =====================================================================
\copy customers         FROM 'datasets/customers.csv'         CSV HEADER
\copy credit_history    FROM 'datasets/credit_history.csv'    CSV HEADER
\copy loan_applications FROM 'datasets/loan_applications.csv' CSV HEADER
\copy transactions      FROM 'datasets/transactions.csv'      CSV HEADER
