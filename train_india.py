"""Group 2. Select the family, settings and decision cutoff using Indian training patients."""
import json
import warnings

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, balanced_accuracy_score, brier_score_loss,
                             confusion_matrix, log_loss, roc_auc_score)
from sklearn.model_selection import ParameterGrid, StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

from clean_data import FEATURES, digest, paths


def candidates():
    yield "Prevalence", DummyClassifier(strategy="prior"), {}
    yield "Original_L2", LogisticRegression(max_iter=1000), {}
    for name, penalty in [("Unpenalized_LR", None), ("L1_LR", "l1"), ("L2_LR", "l2"),
                          ("Elastic_net_LR", "elasticnet")]:
        grid = {"C": [0.1, 1.0, 10.0]} if penalty else {}
        if penalty == "elasticnet":
            grid["l1_ratio"] = [0.25, 0.75]
        yield name, LogisticRegression(penalty=penalty, solver="saga", max_iter=3000, random_state=42), grid
    yield "Decision_tree", DecisionTreeClassifier(random_state=42), {
        "max_depth": [3, 6], "min_samples_leaf": [40, 100]}
    yield "Random_forest", RandomForestClassifier(n_estimators=150, random_state=42, n_jobs=-1), {
        "max_depth": [4, 6], "min_samples_leaf": [10, 40]}
    yield "Gradient_boosting", GradientBoostingClassifier(random_state=42, min_samples_leaf=40), {
        "n_estimators": [75, 100], "max_depth": [1, 2], "learning_rate": [0.05, 0.1]}


def pipeline(model):
    age = make_pipeline(FunctionTransformer(np.clip, kw_args={"a_min": 20, "a_max": 80}),
                        StandardScaler())
    prep = ColumnTransformer([("age", age, ["AGE"]),
                              ("gender", OneHotEncoder(categories=[["F", "M"]], drop="first",
                                                       sparse_output=False), ["GENDER"]),
                              ("history", "passthrough", ["DM", "HTN"])])
    return make_pipeline(prep, model)


def evaluate(y, p, cutoff):
    called = p >= cutoff
    tn, fp, fn, tp = confusion_matrix(y, called, labels=[0, 1]).ravel()
    return dict(cutoff=cutoff, TN=tn, FP=fp, FN=fn, TP=tp, accuracy=(tp+tn)/len(y),
                sensitivity=tp/(tp+fn), specificity=tn/(tn+fp),
                balanced_accuracy=balanced_accuracy_score(y, called), ROC_AUC=roc_auc_score(y, p),
                average_precision=average_precision_score(y, p), Brier=brier_score_loss(y, p),
                log_loss=log_loss(y, p))


def tune(family, base, grid, x, y, folds, trials, logged, partition):
    best_fit = None
    for settings in ParameterGrid(grid):
        estimator = pipeline(clone(base).set_params(**settings))
        with warnings.catch_warnings(record=True) as recorded:
            warnings.simplefilter("always")
            p = cross_val_predict(estimator, x, y, cv=folds, method="predict_proba")[:, 1]
        logged.extend(f"{family} {settings} {w.message}" for w in recorded)
        cuts = [0.50] if family == "Prevalence" else np.arange(1, 100)/100
        # Each patient has exactly one prediction from a fold that omitted that patient.
        def rank_cut(c):
            calls = p >= c
            ba = (calls[y == 1].mean() + (~calls[y == 0]).mean())/2
            return (-ba, round(abs(c-0.5), 3), c)
        minus_ba, _, cutoff = min(rank_cut(c) for c in cuts)
        loss = log_loss(y, p)
        key = loss
        row = dict(family=family, settings=json.dumps(settings), cutoff=float(cutoff),
                   oof_balanced_accuracy=-minus_ba, oof_log_loss=loss)
        trials.append(dict(partition=partition, **row))
        if best_fit is None or key < best_fit[0]:
            best_fit = key, row, estimator
    return best_fit


def main():
    args = paths(__doc__)
    clean = args.run_dir / "01_clean"
    out = args.run_dir / "02_train"
    if out.exists():
        raise FileExistsError(f"{out} exists. Use a fresh run directory.")
    source = clean / "india.csv"
    cohort_hash = digest(source)
    if cohort_hash != json.loads((clean/"audit.json").read_text())["cohort_sha256"]:
        raise ValueError("The cleaned cohort has changed since stage 1.")
    df = pd.read_csv(source, dtype={"patient_id": str})
    if not df.patient_id.is_unique or set(df.split) != {"train", "internal_validation"}:
        raise ValueError("Check patient IDs and split labels.")
    train = df.loc[df.split.eq("train")].reset_index(drop=True)
    x, y = train[FEATURES], train.CAD.astype(int).to_numpy()
    if len(set(y)) != 2 or np.bincount(y).min() < 5:
        raise ValueError("Five-fold stratification needs at least five training patients per class.")
    folds = list(StratifiedKFold(5, shuffle=True, random_state=42).split(x, y))
    out.mkdir(parents=True)
    roster = train[["patient_id"]].copy()
    for i, (_, held) in enumerate(folds, 1):
        roster.loc[held, "held_out_fold"] = i
    roster.to_csv(out/"training_folds.csv", index=False)
    trials, best, logged, outer_records = [], {}, [], []
    for family, base, grid in candidates():
        print("Comparing", family, flush=True)
        outer_scores = []
        for i, (learn, held) in enumerate(folds, 1):
            inner = StratifiedKFold(3, shuffle=True, random_state=42)
            _, rule, estimator = tune(family, base, grid, x.iloc[learn], y[learn],
                                      inner, trials, logged, f"outer_{i}")
            with warnings.catch_warnings(record=True) as recorded:
                warnings.simplefilter("always")
                estimator.fit(x.iloc[learn], y[learn])
            logged.extend(f"{family} outer {i}: {w.message}" for w in recorded)
            prob = estimator.predict_proba(x.iloc[held])[:, 1]
            score = balanced_accuracy_score(y[held], prob >= rule["cutoff"])
            outer_scores.append(score)
            outer_records.append(dict(fold=i, **rule, outer_balanced_accuracy=score))
        inner = StratifiedKFold(3, shuffle=True, random_state=42)
        loss, rule, estimator = tune(family, base, grid, x, y, inner, trials, logged, "all_training")
        key = (-float(np.mean(outer_scores)), loss)
        rule.update(mean_outer_BA=-key[0], sd_outer_BA=float(np.std(outer_scores, ddof=1)))
        best[family] = key, rule, estimator
    pd.DataFrame(outer_records).to_csv(out/"outer_validation.csv", index=False)
    primary = min(best, key=lambda f: best[f][0])
    pd.DataFrame(trials).to_csv(out/"training_search.csv", index=False)
    fitted = {}
    for family, (_, row, estimator) in best.items():
        with warnings.catch_warnings(record=True) as recorded:
            warnings.simplefilter("always")
            fitted[family] = estimator.fit(x, y)
        logged.extend(f"{family} final fit: {w.message}" for w in recorded)
    model_file = out/"primary.joblib"
    joblib.dump(fitted[primary], model_file)
    lock = dict(primary=primary, cutoff=best[primary][1]["cutoff"],
                sklearn=sklearn.__version__, model_sha256=digest(model_file),
                india_cohort_sha256=cohort_hash, features=FEATURES, seed=42,
                family_settings={f: m.steps[-1][1].get_params() for f, m in fitted.items()})
    (out/"lock.json").write_text(json.dumps(lock, indent=2))
    (out/"fit_warnings.txt").write_text("\n".join(logged), encoding="utf8")
    valid = df.loc[df.split.eq("internal_validation")]
    predictions = valid[["patient_id", "CAD"]].copy()
    rows = []
    for family, model in fitted.items():
        p = model.predict_proba(valid[FEATURES])[:, 1]
        predictions[family] = p
        rows.append({"family": family, **best[family][1], **evaluate(valid.CAD, p, best[family][1]["cutoff"])})
        if family == "Original_L2":
            rows.append({"family": "Original_L2_default", **evaluate(valid.CAD, p, 0.5)})
    table = pd.DataFrame(rows)
    table.to_csv(out/"internal_comparison.csv", index=False)
    predictions.to_csv(out/"internal_predictions.csv", index=False)
    print("Locked primary:", primary, "cutoff:", lock["cutoff"])
    print(table[["family", "cutoff", "balanced_accuracy", "ROC_AUC", "Brier"]].to_string(index=False))
    print(out)


if __name__ == "__main__":
    main()
