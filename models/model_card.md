# Model Card — Credora Loan-Default Model

| | |
|---|---|
| **Model** | Calibrated Logistic Regression (L2, class-balanced, sigmoid-calibrated) |
| **Artefact** | `models/default_model.pkl` (dict: `pipeline`, `threshold`, `features`, `model_name`) |
| **Task** | Binary classification — P(default) for a loan *before* disbursal |
| **Training code** | `src/train.py` (seed 42; `python -m src.pipeline` reproduces everything below) |
| **Version** | 1.0 |

## Intended use
Decision *support* for underwriters and risk managers: a default-probability estimate and a 0–100 risk score alongside — never instead of — human judgement. **Not** for automated approval, pricing or credit-line assignment.

## Data
* **Training population:** the 3,403 *disbursed* loans (the only ones with an observed outcome); 23.4 % defaulted.
* **Split:** 80 / 20 stratified (2,722 train / 681 test), `random_state=42`.
* **Features (36 = 32 numeric + 4 categorical, one-hot):** demographics (age, dependents, education, employment, residence, tenure, income), bureau (score, utilisation, late payments, prior defaults, inquiries, limits, debt-to-limit…), application (amount, rate, term, DTI, collateral, loan-to-income, loan type) and 6-month transaction aggregates (inflow, outflow, EMI outflow, net cash-flow, avg balance…).
* **Excluded — leakage:** `approval_status`, `approved_amount`, `decision_date`, `disbursed_flag`.
* **Excluded — PII:** names, e-mail, phone, date of birth, IDs.
* **Excluded — protected attributes / proxies:** gender, marital status, city, state.

## Method
1. Median imputation (numeric) / `"Unknown"` (categorical) / one-hot / scaling — all inside the sklearn pipeline, fit on training folds only.
2. Four algorithms compared — Logistic Regression, Decision Tree, Random Forest, XGBoost — each tuned by `RandomizedSearchCV` (≤20 draws, 5-fold stratified CV, ROC-AUC).
3. **Champion chosen on cross-validated ROC-AUC (train set only)**; the test set never influenced selection.
4. Champion wrapped in `CalibratedClassifierCV` (sigmoid, 5-fold) so probabilities are real probabilities — required because `risk_score = round(P × 100)`. Mean predicted P(default) on test is 22.3 % vs 23.4 % observed.
5. Decision threshold (0.22) = highest-F1 threshold with recall ≥ 0.70 on *out-of-fold training* predictions.

## Results

| Model | CV ROC-AUC | Test ROC-AUC | Test recall | Test precision | Test F1 |
|---|---|---|---|---|---|
| **Logistic Regression** (champion) | **0.743** | **0.709** | 0.648† | 0.371† | 0.471† |
| Random Forest | 0.728 | 0.690 | 0.654 | 0.368 | 0.471 |
| XGBoost | 0.728 | 0.694 | 0.660 | 0.365 | 0.470 |
| Decision Tree | 0.708 | 0.702 | 0.742 | 0.320 | 0.447 |

*† after calibration, threshold 0.22; others use their own tuned thresholds. Full output: `reports/metrics.json`.*

Champion, held-out test set (n = 681): accuracy 0.661 · precision 0.371 · **recall 0.648** · F1 0.471 · **ROC-AUC 0.709** · Brier 0.161.
Confusion matrix: TN 347 · FP 175 · FN 56 · TP 103 (`reports/figures/confusion_matrix.png`).

### Against the PRD targets

| PRD target | Result | Met? |
|---|---|---|
| ROC-AUC ≥ 0.80 | 0.709 | ❌ |
| Recall on defaulters ≥ 0.70 | 0.648 (≥ 0.70 on out-of-fold train data; did not carry to test) | ❌ |

**Why the gap — and why we did not "fix" it.** Every algorithm lands within ~0.02 AUC of the others; the strongest single feature (DTI) reaches only ~0.68 AUC, and an XGBoost on all features cross-validates at ≈0.72. The signal in this dataset caps out around 0.72–0.74. Reaching 0.80 would require post-decision leakage, which is deliberately excluded. We report the honest number.

### Risk score bands (held-out test loans)

`risk_score = round(P(default) × 100)`. Bands: **Low ≤ 20 · Medium 21–40 · High > 40** (the PRD's 33/66 is a starting point; with a ~23 % base rate it leaves the High band nearly empty, so thresholds were tuned as the PRD allows).

| Band | Test loans | Observed default rate |
|---|---|---|
| Low Risk | 373 | 12.3 % |
| Medium Risk | 229 | 32.8 % |
| High Risk | 79 | 48.1 % |

Bands are monotonic and clearly separated, which is the practically useful property of this model: it **ranks** risk well enough to triage, even though it is not a sharp classifier.

## Explainability
Top drivers (consistent across champion coefficients, RF impurity and SHAP): **debt-to-income ratio**, **credit score**, **loan-to-income**, income, recent late payments, employment type, 6-month transaction outflow, loan term. Tables: `reports/feature_importance.csv`, `reports/shap_importance.csv`; plot: `reports/figures/shap_summary.png` (SHAP computed on the best tree model, Random Forest, because the champion is linear).

## Limitations & risks
* **Weak-to-moderate discrimination (AUC ≈ 0.71).** Treat the score as a triage aid.
* **Temporal leakage risk.** The bureau snapshot (2024-06-30) and the transaction window (Jan–Jun 2024) are *later* than most application dates (from Jul 2022). Features may therefore partly reflect post-origination behaviour; a production system must use point-in-time features.
* **Reject-inference gap.** The model only saw disbursed loans. Scores for rejected/under-review applicants and for customers with no application (scored on a "reference profile", flagged `scored_basis`) are extrapolations.
* **In-sample scoring.** `scored_*.csv` scores every row with the final model, including the 80 % it was trained on; use the held-out numbers above for performance claims.
* **Fairness.** Gender, marital status and geography are excluded, but **age, employment type and income remain** (per PRD) and can act as proxies. No formal fair-lending / bias audit has been done — PRD lists it as a future enhancement.
* **Small data.** 3,403 labelled loans; metrics on 681 test rows carry real sampling noise (±~0.03 AUC).
* **Synthetic data.** Findings describe this dataset, not any real lender.

## Maintenance
Retrain with `python -m src.pipeline`. Re-check calibration and band default rates whenever the data or portfolio mix changes.
