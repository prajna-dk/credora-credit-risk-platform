"""Train, tune, compare and persist the loan-default model.

Protocol (per PRD section 13):
  * disbursed loans only (target observed), 80/20 stratified split
  * 5-fold stratified CV on the TRAIN set for tuning and champion selection
  * the 20% test set is used once, for the final report
  * decision threshold chosen on out-of-fold TRAIN predictions (recall target)
"""
from __future__ import annotations

import json
import warnings

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, brier_score_loss, confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import (RandomizedSearchCV, StratifiedKFold, cross_val_predict,
                                     train_test_split)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from .config import (CV_FOLDS, FIGURES_DIR, MODELS_DIR, RANDOM_STATE, REPORTS_DIR, TEST_SIZE)
from .data_load import load_raw
from .features import CATEGORICAL, FEATURES, NUMERIC, build_modelling_set

warnings.filterwarnings("ignore")
RECALL_TARGET = 0.70


def make_preprocessor(scale: bool) -> ColumnTransformer:
    num_steps = [("impute", SimpleImputer(strategy="median"))]
    if scale:
        num_steps.append(("scale", StandardScaler()))
    return ColumnTransformer([
        ("num", Pipeline(num_steps), NUMERIC),
        ("cat", Pipeline([
            ("impute", SimpleImputer(strategy="constant", fill_value="Unknown")),
            ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]), CATEGORICAL),
    ])


def candidate_models(pos_weight: float) -> dict[str, tuple[Pipeline, dict]]:
    """Name -> (pipeline, param distribution for randomized search)."""
    rs = RANDOM_STATE
    return {
        "Logistic Regression": (
            Pipeline([("prep", make_preprocessor(True)),
                      ("clf", LogisticRegression(max_iter=2000, class_weight="balanced", random_state=rs))]),
            {"clf__C": [0.01, 0.03, 0.1, 0.3, 1, 3, 10]},
        ),
        "Decision Tree": (
            Pipeline([("prep", make_preprocessor(False)),
                      ("clf", DecisionTreeClassifier(class_weight="balanced", random_state=rs))]),
            {"clf__max_depth": [3, 4, 5, 6, 8], "clf__min_samples_leaf": [10, 20, 40, 80]},
        ),
        "Random Forest": (
            Pipeline([("prep", make_preprocessor(False)),
                      ("clf", RandomForestClassifier(class_weight="balanced_subsample", n_jobs=-1, random_state=rs))]),
            {"clf__n_estimators": [200, 400], "clf__max_depth": [4, 6, 8, None],
             "clf__min_samples_leaf": [3, 5, 10, 20], "clf__max_features": ["sqrt", 0.3]},
        ),
        "XGBoost": (
            Pipeline([("prep", make_preprocessor(False)),
                      ("clf", XGBClassifier(scale_pos_weight=pos_weight, eval_metric="logloss",
                                            n_jobs=-1, random_state=rs, tree_method="hist"))]),
            {"clf__n_estimators": [150, 300, 500], "clf__max_depth": [2, 3, 4, 5],
             "clf__learning_rate": [0.02, 0.05, 0.1], "clf__subsample": [0.7, 0.9, 1.0],
             "clf__colsample_bytree": [0.6, 0.8, 1.0], "clf__min_child_weight": [1, 5, 10]},
        ),
    }


def pick_threshold(y_true: np.ndarray, proba: np.ndarray) -> float:
    """Highest-F1 threshold subject to recall >= RECALL_TARGET (fallback: best F1)."""
    best_t, best_f1, fallback_t, fallback_f1 = 0.5, -1.0, 0.5, -1.0
    for t in np.arange(0.05, 0.95, 0.01):
        pred = (proba >= t).astype(int)
        f1 = f1_score(y_true, pred, zero_division=0)
        if f1 > fallback_f1:
            fallback_t, fallback_f1 = t, f1
        if recall_score(y_true, pred) >= RECALL_TARGET and f1 > best_f1:
            best_t, best_f1 = t, f1
    return float(best_t if best_f1 >= 0 else fallback_t)


def evaluate(y_true, proba, threshold) -> dict:
    pred = (proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred).ravel()
    return {
        "threshold": round(float(threshold), 3),
        "accuracy": round(accuracy_score(y_true, pred), 4),
        "precision": round(precision_score(y_true, pred, zero_division=0), 4),
        "recall": round(recall_score(y_true, pred), 4),
        "f1": round(f1_score(y_true, pred), 4),
        "roc_auc": round(roc_auc_score(y_true, proba), 4),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


def feature_names(pipe: Pipeline) -> list[str]:
    return list(pipe.named_steps["prep"].get_feature_names_out())


def importance_table(pipe: Pipeline) -> pd.DataFrame:
    clf = pipe.named_steps["clf"]
    names = feature_names(pipe)
    if hasattr(clf, "feature_importances_"):
        vals = clf.feature_importances_
    else:
        vals = np.abs(clf.coef_[0])
    df = pd.DataFrame({"feature": names, "importance": vals})
    df["feature"] = df["feature"].str.replace(r"^(num|cat)__", "", regex=True)
    return df.sort_values("importance", ascending=False).reset_index(drop=True)


def shap_summary(pipe: Pipeline, X_sample: pd.DataFrame, path) -> pd.DataFrame | None:
    """Mean |SHAP| ranking for tree models; returns None if SHAP is unavailable."""
    try:
        import shap
    except ImportError:
        return None
    clf = pipe.named_steps["clf"]
    if not hasattr(clf, "feature_importances_"):
        return None
    Xt = pipe.named_steps["prep"].transform(X_sample)
    names = [n.split("__", 1)[1] for n in feature_names(pipe)]
    sv = shap.TreeExplainer(clf).shap_values(Xt)
    if isinstance(sv, list):
        sv = sv[1]
    elif getattr(sv, "ndim", 2) == 3:
        sv = sv[:, :, 1]
    shap.summary_plot(sv, Xt, feature_names=names, show=False, max_display=15)
    plt.tight_layout(); plt.savefig(path, dpi=130, bbox_inches="tight"); plt.close()
    return (pd.DataFrame({"feature": names, "mean_abs_shap": np.abs(sv).mean(axis=0)})
            .sort_values("mean_abs_shap", ascending=False).reset_index(drop=True))


def main() -> dict:
    for d in (MODELS_DIR, REPORTS_DIR, FIGURES_DIR):
        d.mkdir(parents=True, exist_ok=True)

    X, y, meta = build_modelling_set(load_raw())
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE)
    pos_weight = float((y_tr == 0).sum() / (y_tr == 1).sum())
    cv = StratifiedKFold(CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    print(f"Modelling set: {len(X)} disbursed loans | default rate {y.mean():.3f} | "
          f"train {len(X_tr)} / test {len(X_te)}")

    fitted, rows = {}, []
    for name, (pipe, grid) in candidate_models(pos_weight).items():
        search = RandomizedSearchCV(pipe, grid, n_iter=min(20, int(np.prod([len(v) for v in grid.values()]))),
                                    scoring="roc_auc", cv=cv, random_state=RANDOM_STATE, n_jobs=-1, refit=True)
        search.fit(X_tr, y_tr)
        best = search.best_estimator_
        oof = cross_val_predict(best, X_tr, y_tr, cv=cv, method="predict_proba")[:, 1]
        thr = pick_threshold(y_tr.values, oof)
        test_metrics = evaluate(y_te.values, best.predict_proba(X_te)[:, 1], thr)
        fitted[name] = (best, thr)
        rows.append({"model": name, "cv_roc_auc": round(float(search.best_score_), 4),
                     "best_params": {k.replace("clf__", ""): v for k, v in search.best_params_.items()},
                     **test_metrics})
        print(f"{name:20s} CV-AUC {search.best_score_:.4f} | test AUC {test_metrics['roc_auc']:.4f} "
              f"recall {test_metrics['recall']:.3f} precision {test_metrics['precision']:.3f} thr {thr:.2f}")

    results = pd.DataFrame(rows)
    # Champion chosen on CROSS-VALIDATION AUC only -> the test set never influences selection.
    champion_name = results.sort_values("cv_roc_auc", ascending=False).iloc[0]["model"]
    champion, _ = fitted[champion_name]           # raw tuned pipeline (used for importances)
    print(f"Champion (by CV ROC-AUC): {champion_name}")

    # class_weight / scale_pos_weight distort probabilities, and risk_score = P*100 needs
    # real probabilities -> calibrate the champion (sigmoid, 5-fold, train set only), then
    # re-pick the decision threshold on out-of-fold calibrated train predictions.
    calibrated = CalibratedClassifierCV(clone(champion), method="sigmoid", cv=cv)
    calibrated.fit(X_tr, y_tr)
    oof_cal = cross_val_predict(CalibratedClassifierCV(clone(champion), method="sigmoid", cv=cv),
                                X_tr, y_tr, cv=cv, method="predict_proba")[:, 1]
    thr = pick_threshold(y_tr.values, oof_cal)

    # --- artefacts -------------------------------------------------------
    joblib.dump({"pipeline": calibrated, "threshold": thr, "features": FEATURES,
                 "model_name": champion_name}, MODELS_DIR / "default_model.pkl")

    imp = importance_table(champion)          # champion (|coef| if linear, impurity/gain if tree)
    imp.to_csv(REPORTS_DIR / "feature_importance.csv", index=False)
    # Explainability on the best TREE model too (PRD 13.6: feature_importances_ + SHAP).
    tree_names = ["Random Forest", "XGBoost", "Decision Tree"]
    tree_best = results[results["model"].isin(tree_names)].sort_values("cv_roc_auc", ascending=False).iloc[0]["model"]
    tree_pipe = fitted[tree_best][0]
    importance_table(tree_pipe).to_csv(REPORTS_DIR / "feature_importance_tree.csv", index=False)
    shap_df = shap_summary(tree_pipe, X_te, FIGURES_DIR / "shap_summary.png")
    if shap_df is not None:
        shap_df.to_csv(REPORTS_DIR / "shap_importance.csv", index=False)
    print(f"Explainability (SHAP) computed on best tree model: {tree_best}")

    proba_te = calibrated.predict_proba(X_te)[:, 1]
    champ_metrics = evaluate(y_te.values, proba_te, thr)
    champ_metrics["brier_score"] = round(float(brier_score_loss(y_te, proba_te)), 4)
    champ_metrics["mean_predicted_pd"] = round(float(proba_te.mean()), 4)
    champ_metrics["observed_default_rate_test"] = round(float(y_te.mean()), 4)

    sns.set_theme(style="whitegrid")
    fig, ax = plt.subplots(figsize=(6, 5))
    for name, (m, _) in fitted.items():
        fpr, tpr, _ = roc_curve(y_te, m.predict_proba(X_te)[:, 1])
        ax.plot(fpr, tpr, label=f"{name} (AUC {roc_auc_score(y_te, m.predict_proba(X_te)[:, 1]):.3f})")
    ax.plot([0, 1], [0, 1], "k--", lw=0.8)
    ax.set(xlabel="False positive rate", ylabel="True positive rate", title="ROC curves (held-out test set)")
    ax.legend(loc="lower right"); fig.tight_layout(); fig.savefig(FIGURES_DIR / "roc_curves.png", dpi=130); plt.close(fig)

    cm = np.array([[champ_metrics["confusion_matrix"]["tn"], champ_metrics["confusion_matrix"]["fp"]],
                   [champ_metrics["confusion_matrix"]["fn"], champ_metrics["confusion_matrix"]["tp"]]])
    fig, ax = plt.subplots(figsize=(4.6, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax,
                xticklabels=["Pred: repay", "Pred: default"], yticklabels=["Actual: repay", "Actual: default"])
    ax.set_title(f"{champion_name} - confusion matrix (thr={thr:.2f})")
    fig.tight_layout(); fig.savefig(FIGURES_DIR / "confusion_matrix.png", dpi=130); plt.close(fig)

    top = imp.head(15).iloc[::-1]
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.barh(top["feature"], top["importance"], color="#1f4e79")
    ax.set(title=f"{champion_name} - top 15 feature importances", xlabel="importance")
    fig.tight_layout(); fig.savefig(FIGURES_DIR / "feature_importance.png", dpi=130); plt.close(fig)

    summary = {
        "n_disbursed_loans": int(len(X)), "default_rate": round(float(y.mean()), 4),
        "n_train": int(len(X_tr)), "n_test": int(len(X_te)),
        "champion": champion_name, "explainability_model": tree_best, "champion_test_metrics": champ_metrics,
        "all_models": json.loads(results.to_json(orient="records")),
    }
    (REPORTS_DIR / "metrics.json").write_text(json.dumps(summary, indent=2))
    results.drop(columns=["confusion_matrix", "best_params"]).to_csv(REPORTS_DIR / "model_comparison.csv", index=False)
    return summary


if __name__ == "__main__":
    main()
