.PHONY: setup validate pipeline test dashboard db analysis clean
PY ?= python

setup:        ## install dependencies
	$(PY) -m pip install -r requirements.txt

validate:     ## check data integrity (PKs, FKs, ranges)
	$(PY) -m src.data_load

pipeline:     ## raw CSV -> validated -> trained model -> scored output
	$(PY) -m src.pipeline

test:
	$(PY) -m pytest -q

dashboard:    ## launch the Streamlit dashboard
	streamlit run dashboard/app.py

db:           ## create PostgreSQL db `credora`, load schema + data + scores (needs psql)
	createdb credora || true
	psql -d credora -v ON_ERROR_STOP=1 -f sql/schema.sql
	psql -d credora -v ON_ERROR_STOP=1 -f sql/load_data.sql
	psql -d credora -v ON_ERROR_STOP=1 -f sql/load_scores.sql

analysis:     ## run the 10 analytical queries
	psql -d credora -f sql/analysis.sql

clean:
	rm -rf datasets/processed .pytest_cache
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
